# -*- coding: utf-8 -*-
"""Compare four document vectors on the test split (6 237 apps the student never trained on):

  A        production vector: Name + Description, Qwen3-Embedding-0.6B (Workers AI), no instruction
  C_base   raw full document (name + description + tools), Qwen3-Embedding-0.6B, no training
  S        Haiku summary, Qwen3-Embedding-0.6B (teacher)
  Student  raw full document, Qwen3-Embedding-0.6B + LoRA distilled into the S space

Similarity: triplet accuracy and pair ROC-AUC on the 462 Opus-judged eval triplets, paired bootstrap CIs.
Clustering (fixed in advance, clustering-v2 PROTOCOL §2): UMAP 20d cosine, n_neighbors 15, min_dist 0 ->
KMeans n_init 20 -> spherical refine in the full space; k = 100 (thesis Q29) and k = 50; seeds 42..46.
Cluster metrics: pairwise precision/recall/F1 on the judged pairs, NMI with the platform category,
stability (mean ARI between seeds), silhouette (cosine, full space), largest cluster share.

Output: results.json, cache/labels_<vec>_k<k>_s<seed>.npy
"""
import io, json, re, sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, silhouette_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CV2 = ROOT / "experiments/clustering-v2/cache"
CACHE = HERE / "cache"
SEEDS, KS, BOOT = (42, 43, 44, 45, 46), (100, 50), 2000


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


is_test = np.load(CV2 / "split_is_test.npy")
idx = np.flatnonzero(is_test)
pos_of = {g: p for p, g in enumerate(idx)}
z = np.load(CACHE / "emb_base_c_test.npz")
assert np.array_equal(z["idx"], idx)
V = {
    "A": unit(np.load(CV2 / "emb_prod_a.f16.npy")[idx]),
    "C_base": unit(z["emb"]),
    "S": unit(np.load(CV2 / "emb_0.6b_s_instr.f16.npy")[idx]),
    "Student": unit(np.load(CV2 / "distill_out/emb_student_0.6B_c_1024.f16.npy")[idx]),
}

# platform category (weak external label): normalise spelling, drop empty / Other
ids = (CV2 / "ids.txt").read_text().split("\n")
cat_by_id = {}
for line in io.open(ROOT / "data/snapshot-2026-12-04/app_families.jsonl", encoding="utf-8"):
    r = json.loads(line)
    cat_by_id[r["id"]] = r.get("category")
norm = lambda c: re.sub(r"[^a-z]+", " ", (c or "").lower().replace("&", " and ")).strip()
cats = np.array([norm(cat_by_id.get(ids[g])) for g in idx])
has_cat = (cats != "") & (cats != "other")

trip = [t for t in (json.loads(l) for l in open(CV2 / "triplets_eval.jsonl")) if t.get("consistent")]
T = np.array([[pos_of[t["anchor"]], pos_of[t["pos"]], pos_of[t["neg"]]] for t in trip])
rng = np.random.default_rng(2026)
boot = rng.integers(0, len(T), size=(BOOT, len(T)))


def sims(X):
    a, p, n = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    return (a * p).sum(1), (a * n).sum(1)


def refine(X, lab, iters=100):
    lab = lab.copy()
    for _ in range(iters):
        ks = np.unique(lab)
        C = np.stack([X[lab == k].mean(0) for k in ks])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        new = ks[np.argmax(X @ C.T, axis=1)]
        if np.array_equal(new, lab):
            break
        lab = new
    return np.unique(lab, return_inverse=True)[1]


res = {"n_apps": int(len(idx)), "n_triplets": int(len(T)), "n_with_category": int(has_cat.sum()),
       "n_categories": int(len(set(cats[has_cat]))), "similarity": {}, "paired_diff": {}, "clustering": {}}

# ---- similarity: triplet accuracy + pair ROC-AUC ----
hit = {}
for name, X in V.items():
    sp, sn = sims(X)
    hit[name] = (sp > sn).astype(float)
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s = np.r_[sp, sn]
    aucs = [roc_auc_score(y, np.r_[sp[b], sn[b]]) for b in boot[:500]]
    res["similarity"][name] = {"triplet_acc": round(hit[name].mean(), 3),
                               "triplet_acc_ci95": [round(float(q), 3) for q in np.percentile(hit[name][boot].mean(1), [2.5, 97.5])],
                               "pair_roc_auc": round(roc_auc_score(y, s), 3),
                               "pair_roc_auc_ci95": [round(float(q), 3) for q in np.percentile(aucs, [2.5, 97.5])]}
    print(name, res["similarity"][name], flush=True)
for a, b in [("Student", "C_base"), ("S", "C_base"), ("Student", "S"), ("C_base", "A"), ("S", "A")]:
    d = hit[a] - hit[b]
    res["paired_diff"][f"{a}-{b}"] = {"diff": round(d.mean(), 3),
                                      "ci95": [round(float(q), 3) for q in np.percentile(d[boot].mean(1), [2.5, 97.5])]}
print(res["paired_diff"], flush=True)

# ---- clustering ----
labels = {}
for name, X in V.items():
    for k in KS:
        runs = []
        for seed in SEEDS:
            f = CACHE / f"labels_{name}_k{k}_s{seed}.npy"
            if f.exists():
                lab = np.load(f)
            else:
                Z = umap.UMAP(n_components=20, metric="cosine", n_neighbors=15, min_dist=0.0, random_state=seed).fit_transform(X)
                lab = refine(X, KMeans(k, n_init=20, random_state=seed).fit_predict(Z))
                np.save(f, lab)
            labels[(name, k, seed)] = lab
            same_p = lab[T[:, 0]] == lab[T[:, 1]]
            same_n = lab[T[:, 0]] == lab[T[:, 2]]
            tp, fp, fn = same_p.sum(), same_n.sum(), (~same_p).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / len(T)
            runs.append({"pair_precision": prec, "pair_recall": rec, "pair_f1": 2 * prec * rec / max(prec + rec, 1e-9),
                         "nmi_category": normalized_mutual_info_score(cats[has_cat], lab[has_cat]),
                         "silhouette": silhouette_score(X, lab, metric="cosine", sample_size=3000, random_state=seed),
                         "largest_share": np.bincount(lab).max() / len(lab), "n_clusters": len(np.unique(lab))})
        stab = [adjusted_rand_score(labels[(name, k, s1)], labels[(name, k, s2)]) for s1, s2 in combinations(SEEDS, 2)]
        agg = {m: [round(float(np.mean([r[m] for r in runs])), 3), round(float(np.std([r[m] for r in runs])), 3)] for m in runs[0]}
        agg["stability_ari"] = [round(float(np.mean(stab)), 3), round(float(np.std(stab)), 3)]
        res["clustering"][f"{name}_k{k}"] = agg
        print(name, k, agg, flush=True)

res["agreement_ari_k100_s42"] = {f"{a}~{b}": round(adjusted_rand_score(labels[(a, 100, 42)], labels[(b, 100, 42)]), 3)
                                 for a, b in combinations(V, 2)}
print(res["agreement_ari_k100_s42"], flush=True)
json.dump(res, open(HERE / "results.json", "w"), indent=1, ensure_ascii=False)
print("saved", HERE / "results.json")
