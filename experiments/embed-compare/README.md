# embed-compare: four document vectors, similarity + clustering (2026-12-13)

Test split of the ai-app-tracker distillation corpus (6 237 apps; the student never trained on them), 462 Opus-judged eval triplets.
Vectors: A = Name+Description (production); C_base = raw full doc, Qwen3-Embedding-0.6B untrained; S = Haiku summary (teacher); Student = raw full doc + distilled LoRA.

- `00_parity_student.py`: local MPS + Colab adapter reproduces the Colab student vectors (cos min 0.9998, 40 docs). So C_base vs Student differs only by the LoRA.
- `01_embed_base_c.py`: C_base vectors (30 min on M4). Raw corpus: `ai-app-tracker/outputs/colab_distill.zip` -> `raw.jsonl`.
- `02_compare.py`: metrics -> `results.json`; clustering fixed in advance (clustering-v2 PROTOCOL §2), k 100 and 50, seeds 42..46.

| | A | C_base | S | Student |
|---|---|---|---|---|
| Triplet accuracy | 0.708 | 0.751 | 0.807 | 0.810 |
| Pair ROC-AUC | 0.630 | 0.679 | 0.701 | 0.697 |
| Pair F1, k=100 (mean of 5 seeds) | 0.550 | 0.571 | 0.599 | 0.595 |
| NMI with platform category, k=100 | 0.338 | 0.350 | 0.361 | 0.358 |
| Stability ARI between seeds, k=100 | 0.691 | 0.746 | 0.805 | 0.776 |

Paired bootstrap (2 000) on triplet accuracy: Student − C_base +0.058 [0.026; 0.093]; S − C_base +0.056 [0.019; 0.093]; Student − S +0.002 [−0.032; 0.037].
Pair F1 k=100, paired bootstrap over triplets (F1 averaged over 5 seeds): Student − C_base +0.024 [0.0002; 0.049]; S − C_base +0.028 [−0.0003; 0.056]; Student − S −0.004 [−0.027; 0.020]; S − A +0.050 [0.018; 0.081].
`03_ci_and_figures.py` -> `figures/embed-compare/fig_ec_1_metrics.png`, `fig_ec_2_umap.png`, `fig_ec_3_agreement.png`.
Not done yet: silhouette is not comparable across vector spaces; query→server retrieval is not tested here.

## Query -> server retrieval, LiveMCPBench (`04_livemcpbench.py`, `results_livemcpbench.json`)

94 tasks (1 of 95 has no mappable tool), 70 real servers, 1.62 requirement groups per task. LLM summaries of the 70 server docs: same prompt and model as the teacher (`claude -p`, Haiku 5.5, $0.048 total). Queries: one fixed instruction; Student main = queries through the base model (the student was trained into the base/teacher space), Student_q_lora = queries through the LoRA encoder. Open pool = 70 servers + 6 237 test-split catalog apps as distractors (any catalog app counts as wrong, so functional duplicates in the catalog make open-pool numbers a lower bound).

| Recall@5 [95% CI] | A | C_base | S | Student | Student_q_lora |
|---|---|---|---|---|---|
| closed (70) | 0.670 | 0.695 | 0.736 | 0.739 | 0.745 |
| open (70 + 6 237) | 0.232 | 0.296 | 0.426 | 0.397 | 0.411 |

Open pool, paired diffs Recall@5: Student − C_base +0.101 [0.021; 0.181]; S − C_base +0.129 [0.053; 0.209]; Student − S −0.028 [−0.073; 0.012]; Student − A +0.165 [0.101; 0.234]. Closed pool: Student − C_base +0.044 [0.002; 0.098]; Student − S +0.004 [−0.027; 0.032].
Not done: LLM-judge check of top-ranked distractors (false negatives), MCP-Atlas second benchmark.
