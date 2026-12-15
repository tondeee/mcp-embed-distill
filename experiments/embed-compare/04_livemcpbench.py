# -*- coding: utf-8 -*-
"""Query -> server retrieval on LiveMCPBench (arXiv 2508.01780, HF ICIP/LiveMCPBench, Apache-2.0).

Server docs use the clustering-v2 templates: A = Name + Description; C = A + "Tools:" + "- name: description".
Four document vectors, all Qwen3-Embedding-0.6B (local MPS fp16, max_len 1024, last-token pooling):
  A        name + description, no instruction (baseline catalog vector)
  C_base   INSTR + C, untrained
  S        INSTR + summary_text(LLM summary of C), summary prompt/model = teacher (clustering-v2 summary_v1, Haiku 5.5)
  Student  INSTR + C, with the distilled LoRA adapter
Queries: one fixed instruction for every method (Qwen3 card: instruction on the query side only).
Labels: each tool named in "Annotator Metadata.Tools" -> the set of servers that expose a tool of that name
(a requirement group; any server in the group satisfies it). Tasks with no mappable tool are dropped.
Metrics per task: Hit@k (any group satisfied), Recall@k (share of groups satisfied), MRR (first satisfied), nDCG@10
(gain 1 per group, first server of a group counts). Pools: closed (70 servers) and open (70 + 6 237 test-split
apps of our catalog as distractors). Paired bootstrap over tasks, 2 000 resamples.

Usage: python 04_livemcpbench.py summaries   # LLM summaries via `claude -p` (cached)
       python 04_livemcpbench.py run <raw.jsonl> <adapter_dir>
"""
import json, re, subprocess, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE / "external/livemcpbench"
CV2 = HERE.parent / "clustering-v2"
CACHE = HERE / "cache"
INSTR = "Instruct: Identify the main function and domain of this MCP app\nQuery:"
QINSTR = "Instruct: Given a user task, retrieve the MCP server whose tools can perform it\nQuery:"
SUMMARY_PROMPT = (CV2 / "prompts/summary_v1.txt").read_text(encoding="utf-8")
SUMMARY_MODEL, SUMMARY_EFFORT = "claude-haiku-5-5", "low"
SUMM = EXT / "summaries.jsonl"
KS = (1, 3, 5, 10)
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["apps"],
          "properties": {"apps": {"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["id", "user_job", "domain", "objects", "actions", "keywords"],
              "properties": {"id": {"type": "string"}, "user_job": {"type": "string"}, "domain": {"type": "string"},
                             "objects": {"type": "array", "items": {"type": "string"}},
                             "actions": {"type": "array", "items": {"type": "string"}},
                             "keywords": {"type": "array", "items": {"type": "string"}}}}}}}

servers = json.load(open(EXT / "tools.json"))
tasks = json.load(open(EXT / "tasks.json"))


def doc(srv):
    tools = []
    for v in srv["tools"].values():
        for t in v["tools"]:
            tools.append((t["name"].strip(), (t.get("description") or "").strip()))
    a = f"Name: {srv['name']}\nDescription: {(srv.get('description') or '').strip()}".rstrip()
    c = "\n".join([a, "Tools:"] + [f"- {n}: {d}" if d else f"- {n}" for n, d in tools]) if tools else a
    return a, c


DOCS = [doc(s) for s in servers]
NAMES = [s["name"] for s in servers]


def summary_text(s):
    return (f"Job: {s['user_job']}\nDomain: {s['domain']}\nObjects: {', '.join(s['objects'])}\n"
            f"Actions: {', '.join(s['actions'])}\nKeywords: {', '.join(s['keywords'])}")


def summaries():
    have = {json.loads(l)["id"] for l in open(SUMM)} if SUMM.exists() else set()
    todo = [i for i in range(len(servers)) if str(i) not in have]
    for b in range(0, len(todo), 10):
        batch = todo[b:b + 10]
        payload = json.dumps([{"id": str(i), "text": DOCS[i][1][:30000]} for i in batch], ensure_ascii=False)
        cmd = ["claude", "-p", "--model", SUMMARY_MODEL, "--effort", SUMMARY_EFFORT, "--system-prompt", SUMMARY_PROMPT,
               "--tools", "", "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(SCHEMA)]
        p = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=900)
        out = json.loads(p.stdout)
        apps = out["structured_output"]["apps"]
        with open(SUMM, "a") as f:
            for a in apps:
                if a["id"] in {str(i) for i in batch}:
                    f.write(json.dumps(a, ensure_ascii=False) + "\n")
        print(f"batch {b // 10}: {len(apps)} summaries, cost {out.get('total_cost_usd')}", flush=True)


def labels():
    tool2srv = defaultdict(set)
    for si, s in enumerate(servers):
        for v in s["tools"].values():
            for t in v["tools"]:
                tool2srv[t["name"].strip()].add(si)
    Q, G = [], []
    for t in tasks:
        names = [re.sub(r"^\s*\d+[\.\)]\s*", "", l).strip() for l in t["Annotator Metadata"]["Tools"].split("\n") if l.strip()]
        groups = []
        for n in names:
            g = frozenset(tool2srv.get(n, ()))
            if g and g not in groups:
                groups.append(g)
        if groups:
            Q.append(t["Question"])
            G.append(groups)
    return Q, G


def scores(rank, groups, k):
    top = rank[:k]
    sat = [any(s in g for s in top) for g in groups]
    return float(any(sat)), float(np.mean(sat))


def metrics(S, G):
    """S: (n_tasks, n_docs) similarity; doc ids >= 70 are distractors (never relevant)."""
    rows = []
    for i, groups in enumerate(G):
        rank = np.argsort(-S[i])
        r = {}
        for k in KS:
            r[f"hit@{k}"], r[f"recall@{k}"] = scores(rank, groups, k)
        pos = {d: p for p, d in enumerate(rank[:1000])}
        firsts = sorted(min((pos.get(s, 10**6) for s in g)) for g in groups)
        r["mrr"] = 1.0 / (firsts[0] + 1) if firsts[0] < 10**6 else 0.0
        dcg = sum(1 / np.log2(p + 2) for p in firsts if p < 10)
        idcg = sum(1 / np.log2(p + 2) for p in range(min(len(groups), 10)))
        r["ndcg@10"] = dcg / idcg
        rows.append(r)
    return rows


def run(raw_path, adapter):
    import torch
    from peft import PeftModel
    from sentence_transformers import SentenceTransformer

    Q, G = labels()
    summ = {int(json.loads(l)["id"]): summary_text(json.loads(l)) for l in open(SUMM)}
    assert len(summ) == len(servers), f"{len(servers) - len(summ)} summaries missing"

    def model(lora=False):
        m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps", model_kwargs={"torch_dtype": torch.float16})
        m.max_seq_length = 1024
        m.tokenizer.padding_side = "left"
        if lora:
            m[0].auto_model = PeftModel.from_pretrained(m[0].auto_model, adapter).merge_and_unload()
        return m

    enc = lambda m, xs: m.encode(xs, batch_size=8, normalize_embeddings=True, convert_to_numpy=True)
    base = model()
    Qe = enc(base, [QINSTR + q for q in Q])
    D = {"A": enc(base, [a for a, _ in DOCS]), "C_base": enc(base, [INSTR + c for _, c in DOCS]),
         "S": enc(base, [INSTR + summ[i] for i in range(len(servers))])}
    stud = model(lora=True)
    Qs = enc(stud, [QINSTR + q for q in Q])
    D["Student"] = enc(stud, [INSTR + c for _, c in DOCS])
    D["Student_q_lora"] = D["Student"]
    # main: queries through the base model, because the student was trained into the base model's (teacher) space;
    # Student_q_lora: queries through the LoRA encoder too (sensitivity check)
    QE = {"A": Qe, "C_base": Qe, "S": Qe, "Student": Qe, "Student_q_lora": Qs}

    # open pool: 6 237 test-split apps of our catalog, same four representations
    idx = np.flatnonzero(np.load(CV2 / "cache/split_is_test.npy"))
    unit = lambda X: (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    DIST = {"A": unit(np.load(CV2 / "cache/emb_prod_a.f16.npy")[idx]),
            "C_base": unit(np.load(CACHE / "emb_base_c_test.npz")["emb"]),
            "S": unit(np.load(CV2 / "cache/emb_0.6b_s_instr.f16.npy")[idx]),
            "Student": unit(np.load(CV2 / "cache/distill_out/emb_student_0.6B_c_1024.f16.npy")[idx])}
    DIST["Student_q_lora"] = DIST["Student"]
    np.savez(CACHE / "livemcpbench_emb.npz", **{f"D_{k}": v for k, v in D.items() if k != "Student_q_lora"}, Q_base=Qe, Q_student=Qs)

    rng = np.random.default_rng(2026)
    boot = rng.integers(0, len(G), size=(2000, len(G)))
    res = {"n_tasks": len(G), "n_servers": len(servers), "groups_per_task": float(np.mean([len(g) for g in G])),
           "n_distractors": int(len(idx)), "query_instruction": QINSTR}
    per = {}
    for pool in ("closed", "open"):
        res[pool] = {}
        for name in D:
            docs = D[name] if pool == "closed" else np.vstack([D[name], DIST[name]])
            rows = metrics(QE[name] @ docs.T, G)
            per[(pool, name)] = rows
            agg = {}
            for m in rows[0]:
                v = np.array([r[m] for r in rows])
                agg[m] = [round(float(v.mean()), 3)] + [round(float(q), 3) for q in np.percentile(v[boot].mean(1), [2.5, 97.5])]
            res[pool][name] = agg
            print(pool, name, {m: x[0] for m, x in agg.items()}, flush=True)
        res[pool]["paired_diff"] = {}
        for a, b in [("Student", "C_base"), ("S", "C_base"), ("Student", "S"), ("C_base", "A"), ("S", "A"), ("Student", "A")]:
            out = {}
            for m in ("recall@5", "hit@5", "mrr", "ndcg@10"):
                d = np.array([r[m] for r in per[(pool, a)]]) - np.array([r[m] for r in per[(pool, b)]])
                out[m] = [round(float(d.mean()), 3)] + [round(float(q), 3) for q in np.percentile(d[boot].mean(1), [2.5, 97.5])]
            res[pool]["paired_diff"][f"{a}-{b}"] = out
        print(pool, json.dumps(res[pool]["paired_diff"]), flush=True)
    json.dump(res, open(HERE / "results_livemcpbench.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    if sys.argv[1] == "summaries":
        summaries()
    else:
        run(sys.argv[2], sys.argv[3])
