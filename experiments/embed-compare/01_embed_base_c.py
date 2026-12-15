# -*- coding: utf-8 -*-
"""Base Qwen3-Embedding-0.6B (no LoRA) on the raw full document (field c: name + description + tools),
same instruction, max_len and pooling as the distilled student (colab distill.py). Only test-split rows
(the student never trained on them) plus every eval-triplet row.

Input : raw.jsonl from the catalog snapshot export (not included) (rows aligned with clustering-v2/cache)
Output: cache/emb_base_c_test.npz  (idx, emb float16), resumable via cache/emb_base_c_test.partial.npz
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
RAW = Path(sys.argv[1])
INSTR = "Instruct: Identify the main function and domain of this MCP app\nQuery:"
MAXLEN, BS = 1024, 8
OUT, PART = CACHE / "emb_base_c_test.npz", CACHE / "emb_base_c_test.partial.npz"

rows = [json.loads(l) for l in open(RAW)]
trip = [json.loads(l) for l in open(HERE.parent / "clustering-v2/cache/triplets_eval.jsonl")]
need = {r["i"] for r in rows if r["test"]} | {t[k] for t in trip if t.get("consistent") for k in ("anchor", "pos", "neg")}
texts = {i: INSTR + rows[i]["c"] for i in need}

m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps", model_kwargs={"torch_dtype": torch.float16})
m.max_seq_length = MAXLEN
m.tokenizer.padding_side = "left"

done = {}
if PART.exists():
    z = np.load(PART)
    done = dict(zip(z["idx"].tolist(), z["emb"]))
order = sorted((i for i in need if i not in done), key=lambda i: len(texts[i]))
print(f"need {len(need)}, done {len(done)}, todo {len(order)}", flush=True)


def save(path):
    idx = np.array(sorted(done))
    np.savez(path, idx=idx, emb=np.stack([done[i] for i in idx]).astype(np.float16))


t0 = time.time()
for b in range(0, len(order), BS):
    ids = order[b:b + BS]
    with torch.no_grad():
        E = m.encode([texts[i] for i in ids], batch_size=BS, normalize_embeddings=True, convert_to_numpy=True)
    for i, e in zip(ids, E):
        done[i] = e
    if (b // BS) % 50 == 0:
        save(PART)
        el = time.time() - t0
        print(f"{b + len(ids)}/{len(order)}  {el / 60:.1f} min  ETA {el / (b + len(ids)) * (len(order) - b - len(ids)) / 60:.1f} min", flush=True)
save(OUT)
if PART.exists():
    os.remove(PART)
print("done", OUT, flush=True)
