# -*- coding: utf-8 -*-
"""Parity check: the local MPS pipeline used in 01_embed_base_c.py, with the Colab LoRA adapter loaded,
must reproduce the Colab student vectors. If cos is ~1, C_base differs from Student only by the LoRA.
Args: raw.jsonl, adapter dir (student_0.6B_c_1024)."""
import json, sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer

RAW, ADAPTER = Path(sys.argv[1]), sys.argv[2]
CV2 = Path(__file__).resolve().parents[1] / "clustering-v2/cache"
INSTR = "Instruct: Identify the main function and domain of this MCP app\nQuery:"
rows = [json.loads(l) for l in open(RAW)]
test = [r["i"] for r in rows if r["test"]]
pick = list(np.random.default_rng(0).choice(test, 40, replace=False))

m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps", model_kwargs={"torch_dtype": torch.float16})
m.max_seq_length = 1024
m.tokenizer.padding_side = "left"
m[0].auto_model = PeftModel.from_pretrained(m[0].auto_model, ADAPTER).merge_and_unload()
E = m.encode([INSTR + rows[i]["c"] for i in pick], batch_size=8, normalize_embeddings=True)
R = np.load(CV2 / "distill_out/emb_student_0.6B_c_1024.f16.npy")[pick].astype(np.float32)
R /= np.linalg.norm(R, axis=1, keepdims=True)
c = (E * R).sum(1)
print(f"cos local vs colab student: min {c.min():.4f}  mean {c.mean():.4f}")
