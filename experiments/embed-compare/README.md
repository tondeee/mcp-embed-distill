# embed-compare: four document vectors, similarity, clustering and retrieval

Test split of the catalog snapshot (6 237 apps; the student never trained on them), 462 Opus-judged eval triplets.
Vectors: A = Name + Description, no instruction (baseline catalog vector); C_base = name, description and tools, Qwen3-Embedding-0.6B untrained; S = Haiku summary (teacher); Student = same document as C_base + distilled LoRA.

Triplets: for each anchor one candidate comes from its S-space neighbours of rank 1–10 and one from rank 10–50; Opus reads the raw documents in both orders, 462 of 500 anchors give the same verdict. The S-nearer candidate wins in 80.7% of triplets, so triplet metrics favour S and the student. LiveMCPBench below does not depend on S.

- `00_parity_student.py`: local adapter reproduces the Colab student vectors (cos min 0.9998, 40 docs), so C_base vs Student differs only by the LoRA.
- `01_embed_base_c.py`: C_base vectors.
- `02_compare.py`: metrics -> `results.json`; clustering fixed before the comparison: UMAP 20d cosine, n_neighbors 15, min_dist 0 -> KMeans (n_init 20) -> spherical refine, k 100 and 50, seeds 42..46.

| | A | C_base | S | Student |
|---|---|---|---|---|
| Triplet accuracy | 0.708 | 0.751 | 0.807 | 0.810 |
| Pair ROC-AUC | 0.630 | 0.679 | 0.701 | 0.697 |
| Pair F1, k=100 (mean of 5 seeds) | 0.550 | 0.571 | 0.599 | 0.595 |
| Pair F1, k=50 (mean of 5 seeds) | 0.569 | 0.581 | 0.583 | 0.572 |
| NMI with platform category, k=100 | 0.338 | 0.350 | 0.361 | 0.358 |
| Stability ARI between seeds, k=100 | 0.691 | 0.746 | 0.805 | 0.776 |

Paired bootstrap (2 000) on triplet accuracy: Student − C_base +0.058 [0.026; 0.093]; S − C_base +0.056 [0.019; 0.093]; Student − S +0.002 [−0.032; 0.037].
Pair F1 k=100, paired bootstrap over triplets (F1 averaged over 5 seeds, partitions fixed): Student − C_base +0.024 [0.0002; 0.049]; S − C_base +0.028 [−0.0003; 0.056]; Student − S −0.004 [−0.027; 0.020]; S − A +0.050 [0.018; 0.081].
`03_ci_and_figures.py` -> `figures/embed-compare/fig_ec_1_metrics.png`, `fig_ec_2_umap.png`, `fig_ec_3_agreement.png` (ARI for seed 42).

## Query -> server retrieval, LiveMCPBench (`04_livemcpbench.py`, `results_livemcpbench.json`)

94 tasks (1 of 95 has no mappable tool), 70 real servers. Servers that share a required tool name form one group; 1.62 groups per task; Recall@5 = share of a task's groups found in the top 5, macro-averaged over tasks. LLM summaries of the 70 server docs: same prompt and model as the teacher. Queries: one fixed instruction; Student main = queries through the base model (the student was trained into the base/teacher space), Student_q_lora = queries through the LoRA encoder. Open pool = 70 servers + 6 237 test-split catalog apps as distractors. Any catalog app counts as wrong, so open-pool numbers are a lower bound; at least 7 of the 70 servers have a same-name app in the snapshot (2 in test, 5 in train).

| Recall@5 | A | C_base | S | Student | Student_q_lora |
|---|---|---|---|---|---|
| closed (70) | 0.670 | 0.695 | 0.736 | 0.739 | 0.745 |
| open (70 + 6 237) | 0.232 | 0.296 | 0.426 | 0.397 | 0.411 |

Open pool, paired diffs Recall@5 [95% CI]: Student − C_base +0.101 [0.021; 0.181]; S − C_base +0.129 [0.053; 0.209]; Student − S −0.028 [−0.073; 0.012]; Student − A +0.165 [0.101; 0.234]. Closed pool: Student − C_base +0.044 [0.002; 0.098]; Student − A +0.069 [0.005; 0.135]; Student − S +0.004 [−0.027; 0.032].

## Baselines and error analysis (`06_baselines_errors.py`, `results_extra.json`)

Cached vectors only; embedding metrics are recomputed and checked against `results_livemcpbench.json` first.

| Recall@5 | BM25 on A | BM25 on C | Ridge A→S |
|---|---|---|---|
| closed (70) | 0.394 | 0.644 | 0.679 |
| open (70 + 6 237) | 0.108 | 0.236 | 0.275 |

BM25: k1 = 1.2, b = 0.75, tokens `[a-z0-9]+`. Ridge: lambda = 0.1 chosen on a 10% train holdout by mean cosine to S (test cosine 0.932). Paired diffs Recall@5 [95% CI]: Student − BM25_C +0.096 [0.019; 0.177] closed, +0.161 [0.051; 0.262] open; Student − Ridge +0.122 [0.064; 0.186] open.

Triplets split by Opus choice: nearer-in-S candidate chosen (373): A 0.745, C 0.858, S 1.000, Student 0.909; farther-in-S chosen (89): A 0.551, C 0.303, S 0.000, Student 0.393. Open pool per task, Student vs A: 23 wins, 2 losses, 69 ties. Documents C longer than 1 024 Qwen3 tokens: 32.2% (median 555). Student encoding on Apple M4 (MPS, fp16): 0.33 s/doc in batches of 8, 0.46 s for one document.
