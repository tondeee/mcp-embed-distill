# -*- coding: utf-8 -*-
"""Extra baselines and error analysis for the course report (no GPU training, cached vectors only).

1. LiveMCPBench: BM25 on A and C (k1 = 1.2, b = 0.75, tokens [a-z0-9]+), closed and open pool, paired bootstrap
   with the same resamples as 04_livemcpbench.py (seed 2026). Cached embedding metrics are recomputed and checked
   against results_livemcpbench.json first.
2. Linear baseline A -> S: ridge regression on the train split, lambda chosen on a 10% train holdout by mean cosine.
3. Triplet accuracy split by whether Opus chose the candidate nearer in S (pos_is_near).
4. Per-task wins / losses of the student on LiveMCPBench Recall@5 with examples.
5. Share of documents C longer than the 1 024-token window (Qwen3 tokenizer).
6. Optional (--timing): student encoding time per document on this machine.

Usage: python 06_baselines_errors.py [--timing]
Output: results_extra.json
"""
import importlib.util, json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CV2 = HERE.parent / "clustering-v2"
spec = importlib.util.spec_from_file_location("lmb", HERE / "04_livemcpbench.py")
lmb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lmb)

unit = lambda X: (X.astype(np.float32) / np.linalg.norm(X.astype(np.float32), axis=1, keepdims=True))
r3 = lambda x: round(float(x), 3)

Q, G = lmb.labels()
NSRV = len(lmb.servers)
z = np.load(HERE / "cache/livemcpbench_emb.npz")
te = np.load(CV2 / "cache/split_is_test.npy")
idx = np.flatnonzero(te)
raw = [json.loads(l) for l in open(CV2 / "colab_distill/raw.jsonl")]
assert [r["i"] for r in raw] == list(range(len(raw))) and np.array_equal(np.array([r["test"] for r in raw]), te)
test_raw = [raw[i] for i in idx]

A_all = unit(np.load(CV2 / "cache/emb_prod_a.f16.npy"))
S_all = unit(np.load(CV2 / "cache/emb_0.6b_s_instr.f16.npy"))
DIST = {"A": A_all[idx], "C_base": unit(np.load(HERE / "cache/emb_base_c_test.npz")["emb"]), "S": S_all[idx],
        "Student": unit(np.load(CV2 / "cache/distill_out/emb_student_0.6B_c_1024.f16.npy"))[idx]}
ref = json.load(open(HERE / "results_livemcpbench.json"))

rng = np.random.default_rng(2026)
boot = rng.integers(0, len(G), size=(2000, len(G)))


def agg(rows):
    out = {}
    for m in ("recall@5", "hit@5", "mrr", "ndcg@10"):
        v = np.array([r[m] for r in rows])
        out[m] = [r3(v.mean())] + [r3(q) for q in np.percentile(v[boot].mean(1), [2.5, 97.5])]
    return out


def pdiff(ra, rb, m="recall@5"):
    d = np.array([r[m] for r in ra]) - np.array([r[m] for r in rb])
    return [r3(d.mean())] + [r3(q) for q in np.percentile(d[boot].mean(1), [2.5, 97.5])]


tok = lambda s: re.findall(r"[a-z0-9]+", s.lower().replace("_", " "))


def bm25(docs, qs, k1=1.2, b=0.75):
    D = [Counter(tok(d)) for d in docs]
    L = np.array([sum(c.values()) for c in D], dtype=np.float32)
    avg, N = L.mean(), len(D)
    df = Counter()
    for c in D:
        df.update(c.keys())
    idf = {t: np.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    inv = defaultdict(list)
    for j, c in enumerate(D):
        for t, f in c.items():
            inv[t].append((j, f))
    S = np.zeros((len(qs), N), np.float32)
    for i, q in enumerate(qs):
        for t in set(tok(q)):
            for j, f in inv.get(t, ()):
                S[i, j] += idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * L[j] / avg))
    return S


res = {"livemcpbench": {}, "notes": "BM25 k1=1.2 b=0.75; ridge lambda chosen on 10% train holdout"}
per = {}
# 1. embeddings from cache (check) + BM25
for pool in ("closed", "open"):
    for n in ("A", "C_base", "S", "Student"):
        D = unit(z["D_" + n]) if pool == "closed" else np.vstack([unit(z["D_" + n]), DIST[n]])
        per[(pool, n)] = lmb.metrics(unit(z["Q_base"]) @ D.T, G)
        got, want = agg(per[(pool, n)])["recall@5"][0], ref[pool][n]["recall@5"][0]
        assert abs(got - want) < 0.002, (pool, n, got, want)
    for n, fld, rk in (("BM25_A", 0, "a"), ("BM25_C", 1, "c")):
        docs = [d[fld] for d in lmb.DOCS] + ([r[rk] for r in test_raw] if pool == "open" else [])
        per[(pool, n)] = lmb.metrics(bm25(docs, Q), G)

# 2. ridge A -> S
tr_idx = np.flatnonzero(~te)
hold = np.random.default_rng(0).permutation(tr_idx)
hv, fit = hold[: len(hold) // 10], hold[len(hold) // 10:]
X, Y = A_all[fit], S_all[fit]
XtX, XtY = X.T @ X, X.T @ Y
lam_cos = {}
for lam in (0.1, 1.0, 10.0, 100.0):
    W = np.linalg.solve(XtX + lam * np.eye(X.shape[1]), XtY)
    lam_cos[lam] = r3((unit(A_all[hv] @ W) * S_all[hv]).sum(1).mean())
lam = max(lam_cos, key=lam_cos.get)
X, Y = A_all[tr_idx], S_all[tr_idx]
W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
R_all = unit(A_all @ W)
DIST["Ridge"] = R_all[idx]
for pool in ("closed", "open"):
    D = unit(unit(z["D_A"]) @ W) if pool == "closed" else np.vstack([unit(unit(z["D_A"]) @ W), DIST["Ridge"]])
    per[(pool, "Ridge")] = lmb.metrics(unit(z["Q_base"]) @ D.T, G)
res["ridge"] = {"lambda_holdout_cos": {str(k): v for k, v in lam_cos.items()}, "lambda": lam,
                "cos_to_S_test": r3((R_all[idx] * S_all[idx]).sum(1).mean())}

for pool in ("closed", "open"):
    res["livemcpbench"][pool] = {n: agg(per[(pool, n)]) for n in ("BM25_A", "BM25_C", "Ridge")}
    res["livemcpbench"][pool]["paired_diff"] = {
        f"{a}-{b}": {m: pdiff(per[(pool, a)], per[(pool, b)], m) for m in ("recall@5", "mrr")}
        for a, b in (("Student", "BM25_C"), ("BM25_C", "A"), ("S", "BM25_C"), ("Student", "Ridge"))}

# 3. triplets split by pos_is_near
pos = {g: p for p, g in enumerate(idx)}
trip = [t for t in (json.loads(l) for l in open(CV2 / "cache/triplets_eval.jsonl")) if t.get("consistent")]
T = np.array([[pos[t["anchor"]], pos[t["pos"]], pos[t["neg"]]] for t in trip])
near = np.array([t["pos_is_near"] for t in trip])
H = {n: (X[T[:, 0]] * X[T[:, 1]]).sum(1) > (X[T[:, 0]] * X[T[:, 2]]).sum(1) for n, X in DIST.items()}
res["triplets"] = {"n": len(trip), "acc_all": {n: r3(h.mean()) for n, h in H.items()},
                   "near": {"n": int(near.sum()), **{n: r3(h[near].mean()) for n, h in H.items()}},
                   "far": {"n": int((~near).sum()), **{n: r3(h[~near].mean()) for n, h in H.items()}}}

# 4. per-task wins/losses (Recall@5) and examples
names = [s["name"] for s in lmb.servers]
r5 = lambda pool, n: np.array([r["recall@5"] for r in per[(pool, n)]])
res["per_task"] = {}
for pool in ("closed", "open"):
    res["per_task"][pool] = {}
    for b in ("A", "C_base", "BM25_C"):
        d = r5(pool, "Student") - r5(pool, b)
        res["per_task"][pool][f"Student_vs_{b}"] = {"win": int((d > 0).sum()), "loss": int((d < 0).sum()), "tie": int((d == 0).sum())}


def top(pool, n, i, k=3):
    if n.startswith("BM25"):
        return None
    D = unit(z["D_" + n]) if pool == "closed" else np.vstack([unit(z["D_" + n]), DIST[n]])
    rank = np.argsort(-(unit(z["Q_base"][i:i + 1]) @ D.T)[0])[:k]
    return [names[j] if j < NSRV else "catalog:" + test_raw[j - NSRV]["a"].split("\n")[0][6:] for j in rank]


d = r5("open", "Student") - r5("open", "A")
ex = []
for i in list(np.argsort(-d, kind="stable")[:4]) + list(np.argsort(d, kind="stable")[:4]):
    gold = sorted({names[s] for g in G[i] for s in g})
    ex.append({"task": Q[i][:220], "diff_recall@5": r3(d[i]), "gold": gold[:6],
               "student_top3": top("open", "Student", i), "A_top3": top("open", "A", i)})
res["examples_open_student_vs_A"] = ex

# 5. truncation of C at 1 024 tokens
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
lens = np.array([len(x) for x in tk([r["c"] for r in raw], add_special_tokens=False)["input_ids"]])
res["c_tokens"] = {"n": len(lens), "median": int(np.median(lens)), "over_1024": int((lens > 1024).sum()),
                   "share_over_1024": r3((lens > 1024).mean())}

# 6. timing
if "--timing" in sys.argv:
    import torch
    from peft import PeftModel
    from sentence_transformers import SentenceTransformer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev, model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = 1024
    m.tokenizer.padding_side = "left"
    m[0].auto_model = PeftModel.from_pretrained(m[0].auto_model, str(HERE / "models/student_0.6B_c_1024")).merge_and_unload()
    sample = [lmb.INSTR + r["c"] for r in test_raw[:200]]
    m.encode(sample[:8], batch_size=8)
    t0 = time.time()
    m.encode(sample, batch_size=8, normalize_embeddings=True)
    t1 = time.time()
    m.encode([sample[0]], batch_size=1)
    t2 = time.time()
    res["timing"] = {"device": dev, "n_docs": len(sample), "sec_per_doc_batch8": round((t1 - t0) / len(sample), 3),
                     "sec_single_doc": round(t2 - t1, 3)}

json.dump(res, open(HERE / "results_extra.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k != "examples_open_student_vs_A"}, ensure_ascii=False, indent=1))
for e in ex:
    print(e)
