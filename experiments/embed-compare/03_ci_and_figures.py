# -*- coding: utf-8 -*-
"""Bootstrap CIs for pair F1 of the k=100 clusterings (resample triplets, F1 averaged over the 5 seeds),
then three figures for the report (Ukrainian labels, 300 DPI):
  fig_ec_1_metrics.png    triplet accuracy, pair ROC-AUC, pair F1 with 95% CI per vector
  fig_ec_2_umap.png       UMAP 2D per vector, three largest platform categories coloured, the rest grey
  fig_ec_3_agreement.png  ARI between the k=100 clusterings of the four vectors (seed 42)
Reads cache/ and results.json from 02_compare.py; writes ci_pair_f1 into results.json.
"""
import json, re, io
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from matplotlib.ticker import FuncFormatter
COMMA = FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",") if v % 1 else f"{v:.1f}".replace(".", ","))
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CV2 = ROOT / "experiments/clustering-v2/cache"
CACHE = HERE / "cache"
FIG = ROOT / "figures/embed-compare"
FIG.mkdir(parents=True, exist_ok=True)
NAMES = ["A", "C_base", "S", "Student"]
LABEL = {"A": "A: назва + опис", "C_base": "C: повний документ,\nбез навчання", "S": "S: резюме LLM", "Student": "Учень: повний\nдокумент + LoRA"}
SEEDS, BOOT = (42, 43, 44, 45, 46), 2000
BLUE, GREY, INK, INK2 = "#257de0", "#c9c9c9", "#1f1f1f", "#6b6b6b"
CAT_COLORS = ["#257de0", "#f47230", "#00b894"]  # first three categorical slots: validated all-pairs
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

res = json.load(open(HERE / "results.json"))
is_test = np.load(CV2 / "split_is_test.npy")
idx = np.flatnonzero(is_test)
pos_of = {g: p for p, g in enumerate(idx)}
trip = [t for t in (json.loads(l) for l in open(CV2 / "triplets_eval.jsonl")) if t.get("consistent")]
T = np.array([[pos_of[t["anchor"]], pos_of[t["pos"]], pos_of[t["neg"]]] for t in trip])
boot = np.random.default_rng(2026).integers(0, len(T), size=(BOOT, len(T)))


def f1(sp, sn):
    tp, fp = sp.sum(-1), sn.sum(-1)
    prec, rec = tp / np.maximum(tp + fp, 1), tp / sp.shape[-1]
    return 2 * prec * rec / np.maximum(prec + rec, 1e-9)


F1B = {}
for n in NAMES:
    vals = []
    for s in SEEDS:
        lab = np.load(CACHE / f"labels_{n}_k100_s{s}.npy")
        sp, sn = lab[T[:, 0]] == lab[T[:, 1]], lab[T[:, 0]] == lab[T[:, 2]]
        vals.append(f1(sp[boot], sn[boot]))
    F1B[n] = np.mean(vals, axis=0)
ci = {n: [round(float(q), 3) for q in np.percentile(F1B[n], [2.5, 97.5])] for n in NAMES}
diff = {f"{a}-{b}": {"diff": round(float(np.mean(F1B[a] - F1B[b])), 3),
                     "ci95": [round(float(q), 3) for q in np.percentile(F1B[a] - F1B[b], [2.5, 97.5])]}
        for a, b in [("Student", "C_base"), ("S", "C_base"), ("Student", "S"), ("C_base", "A"), ("S", "A")]}
res["ci_pair_f1_k100"] = {"per_vector": ci, "paired_diff": diff}
json.dump(res, open(HERE / "results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res["ci_pair_f1_k100"], indent=1))

# ---- fig 1: metrics with CI ----
panels = [("Точність на трійках", lambda n: (res["similarity"][n]["triplet_acc"], res["similarity"][n]["triplet_acc_ci95"])),
          ("ROC-AUC на парах", lambda n: (res["similarity"][n]["pair_roc_auc"], res["similarity"][n]["pair_roc_auc_ci95"])),
          ("F1 кластерів на парах, k = 100", lambda n: (res["clustering"][f"{n}_k100"]["pair_f1"][0], ci[n]))]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
y = np.arange(len(NAMES))[::-1]
for ax, (title, get) in zip(axes, panels):
    for yi, n in zip(y, NAMES):
        v, (lo, hi) = get(n)
        ax.plot([lo, hi], [yi, yi], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(v, yi, "o", ms=8, color=BLUE, mec="white", mew=2)
        ax.text(hi + 0.006, yi, f"{v:.3f}".replace(".", ","), va="center", color=INK, fontsize=8)
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    lo_all = min(get(n)[1][0] for n in NAMES)
    hi_all = max(get(n)[1][1] for n in NAMES)
    ax.set_xlim(lo_all - 0.02, hi_all + 0.05)
    ax.xaxis.set_major_formatter(COMMA)
axes[0].set_yticks(y, [LABEL[n] for n in NAMES])
fig.tight_layout()
fig.savefig(FIG / "fig_ec_1_metrics.png", dpi=300)
plt.close(fig)

# ---- fig 2: UMAP 2D ----
ids = (CV2 / "ids.txt").read_text().split("\n")
cat_by_id = {json.loads(l)["id"]: json.loads(l).get("category") for l in io.open(ROOT / "data/snapshot-2026-12-04/app_families.jsonl", encoding="utf-8")}
norm = lambda c: re.sub(r"[^a-z]+", " ", (c or "").lower().replace("&", " and ")).strip()
cats = np.array([norm(cat_by_id.get(ids[g])) for g in idx])
valid = (cats != "") & (cats != "other")
top3 = [c for c, _ in sorted(((c, (cats == c).sum()) for c in set(cats[valid])), key=lambda x: -x[1])[:3]]
z = np.load(CACHE / "emb_base_c_test.npz")
V = {"A": np.load(CV2 / "emb_prod_a.f16.npy")[idx], "C_base": z["emb"], "S": np.load(CV2 / "emb_0.6b_s_instr.f16.npy")[idx],
     "Student": np.load(CV2 / "distill_out/emb_student_0.6B_c_1024.f16.npy")[idx]}
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
for ax, n in zip(axes, NAMES):
    f = CACHE / f"umap2d_{n}.npy"
    if f.exists():
        P = np.load(f)
    else:
        X = V[n].astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        P = umap.UMAP(n_components=2, metric="cosine", n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(X)
        np.save(f, P)
    rest = ~np.isin(cats, top3)
    ax.scatter(P[rest, 0], P[rest, 1], s=1.5, c=GREY, lw=0, rasterized=True)
    for c, col in zip(top3, CAT_COLORS):
        m = cats == c
        ax.scatter(P[m, 0], P[m, 1], s=2.5, c=col, lw=0, rasterized=True)
    ax.set_title(LABEL[n].replace("\n", " "), color=INK, fontsize=9, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=col, label=c.capitalize()) for c, col in zip(top3, CAT_COLORS)]
handles.append(plt.Line2D([], [], marker="o", ls="", ms=6, color=GREY, label="Інші категорії"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "fig_ec_2_umap.png", dpi=300)
plt.close(fig)
print("top3 categories", top3, [(cats == c).sum() for c in top3])

# ---- fig 3: agreement heatmap ----
L = {n: np.load(CACHE / f"labels_{n}_k100_s42.npy") for n in NAMES}
M = np.array([[adjusted_rand_score(L[a], L[b]) for b in NAMES] for a in NAMES])
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(5.0, 3.9))
im = ax.imshow(M, cmap=cmap, vmin=0.3, vmax=1)
short = {"A": "A", "C_base": "C", "S": "S", "Student": "Учень"}
ax.set_xticks(range(4), [short[n] for n in NAMES]); ax.set_yticks(range(4), [short[n] for n in NAMES])
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=9,
                color="white" if M[i, j] > 0.62 else INK)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.outline.set_visible(False)
cb.ax.yaxis.set_major_formatter(COMMA)
cb.set_label("ARI між розбиттями", color=INK)
fig.tight_layout()
fig.savefig(FIG / "fig_ec_3_agreement.png", dpi=300)
plt.close(fig)
print("figures ->", FIG)
