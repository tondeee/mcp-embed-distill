# -*- coding: utf-8 -*-
"""Distil Haiku-summary vectors into a raw-document embedder (Colab GPU). Config: LoRA r=32 on all linear layers, 2 epochs, LR 1e-4, micro-batch 8 x accumulation 4.


Student : Qwen3-Embedding-{MODEL} + LoRA (r=32, all linear layers), input = INSTR + raw doc (FIELD=c: name+description+tools).
Teacher : fixed vectors of the Haiku summary (TEACHER file, default target_S.f16.npy = Qwen3-0.6B base model space).
Loss    : (1 - cos(s_i, t_i))
          + KL( softmax(t_i·Bank/τ) || softmax(s_i·Bank/τ) )   Bank = all train-split teacher vectors (soft targets, so
                                                                 near-competitors are NOT pushed apart)
          + MSE(S Sᵀ, T Tᵀ) inside the micro-batch              (relational, Jasper/Stella 2412.19048)
Train on TRAIN-split apps only; eval = 462 Opus triplets (all TEST-split) every half epoch; LoRA checkpoint at each eval.
fp32 master weights + fp16 autocast (T4 has no bf16); left padding, last-token pooling (Qwen3 default).
Outputs: student_<tag>/ (best LoRA), emb_student_<tag>.f16.npy (all apps), distill_<tag>.json
Env: MODEL=0.6B|4B FIELD=c|a MAXLEN EPOCHS LR MB ACC TEACHER
"""
import json, math, os, random, time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer

MODEL = os.environ.get("MODEL", "0.6B")
FIELD = os.environ.get("FIELD", "c")
MAXLEN = int(os.environ.get("MAXLEN", 1024))
EPOCHS = float(os.environ.get("EPOCHS", 2))
LR = float(os.environ.get("LR", 1e-4))
MB, ACC = int(os.environ.get("MB", 8)), int(os.environ.get("ACC", 4))
TEACHER = os.environ.get("TEACHER", "target_S.f16.npy")
TAU, W_KL, W_REL = 0.05, 1.0, 1.0
TAG = f"{MODEL}_{FIELD}_{MAXLEN}"
OUT = os.environ.get("OUTDIR", ".")  # put on Google Drive so a Colab disconnect loses nothing
os.makedirs(OUT, exist_ok=True)
CK = os.path.join(OUT, f"student_{TAG}")          # best adapter
LAST = os.path.join(OUT, f"last_{TAG}")           # latest adapter + step, for resume
INSTR = "Instruct: Identify the main function and domain of this MCP app\nQuery:"
random.seed(0); torch.manual_seed(0)
dev = "cuda"
use_bf16 = torch.cuda.get_device_capability()[0] >= 8  # T4 (7.5) only emulates bf16 -> use fp16 there
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

rows = [json.loads(l) for l in open("raw.jsonl")]
texts = [INSTR + r[FIELD] for r in rows]
train = [r["i"] for r in rows if not r["test"]]
teacher = np.load(TEACHER).astype(np.float32)
teacher /= np.linalg.norm(teacher, axis=1, keepdims=True)
T_all = torch.tensor(teacher, device=dev)
bank = T_all[torch.tensor(train, device=dev)]                     # (25k, d) fixed negatives/soft targets
trip = np.array(json.load(open("triplets_eval.json")))
need = sorted(set(trip.flatten().tolist()))

m = SentenceTransformer(f"Qwen/Qwen3-Embedding-{MODEL}", device=dev)   # fp32 master weights
m.max_seq_length = MAXLEN
m.tokenizer.padding_side = "left"
d_student = m.get_embedding_dimension()
proj = None
if d_student != teacher.shape[1]:                                  # 4B (2560-d) -> teacher space (1024-d)
    proj = torch.nn.Linear(d_student, teacher.shape[1], bias=False).to(dev)


def student_vec(E):
    return F.normalize(proj(E) if proj is not None else E, dim=-1)


def embed(idx, bs=32):
    m.eval()
    out = np.zeros((len(texts), teacher.shape[1]), np.float32)
    order = sorted(idx, key=lambda i: len(texts[i]))
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
        for b in range(0, len(order), bs):
            ids = order[b:b + bs]
            f = m.tokenize([texts[i] for i in ids])
            f = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in f.items()}
            out[ids] = student_vec(m(f)["sentence_embedding"].float()).cpu().numpy()
    return out


def trip_acc(X):
    a, p, n = trip.T
    return round(float(((X[a] * X[p]).sum(1) > (X[a] * X[n]).sum(1)).mean()), 3)


res = {"config": {"MODEL": MODEL, "FIELD": FIELD, "MAXLEN": MAXLEN, "EPOCHS": EPOCHS, "LR": LR, "MB": MB, "ACC": ACC,
                  "TEACHER": TEACHER, "amp": str(amp_dtype)},
       "teacher": trip_acc(teacher)}
if proj is None and not os.environ.get("SKIP_BEFORE"):
    res["student_before"] = trip_acc(embed(need))
print(res, flush=True)

tm = get_peft_model(m[0].auto_model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
m[0].auto_model = tm
tm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
tm.enable_input_require_grads()
tm.print_trainable_parameters()
params = [p for p in tm.parameters() if p.requires_grad] + (list(proj.parameters()) if proj is not None else [])
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
steps_per_epoch = len(train) // (MB * ACC)
total = int(steps_per_epoch * EPOCHS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total, pct_start=0.05, anneal_strategy="cos")
scaler = torch.amp.GradScaler(enabled=not use_bf16)
eval_every = max(1, steps_per_epoch // 2)  # half epoch, as in the run (distill.log: EVAL at 389, 778)
best, step, t0 = -1.0, 0, time.time()
if os.path.exists(os.path.join(LAST, "state.json")):   # resume after a disconnect
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(tm, load_file(os.path.join(LAST, "adapter_model.safetensors")))
    st = json.load(open(os.path.join(LAST, "state.json")))
    step, best = st["step"], st["best"]
    res.update(st.get("res", {}))
    if proj is not None and os.path.exists(os.path.join(LAST, "proj.pt")):
        proj.load_state_dict(torch.load(os.path.join(LAST, "proj.pt")))
    for _ in range(step):
        sched.step()
    print(f"RESUMED at step {step}, best {best}", flush=True)
order = []
while step < total:
    if not order:
        order = train[:]; random.shuffle(order)
    m.train()
    for _ in range(ACC):
        idx = [order.pop() for _ in range(min(MB, len(order)))] or random.sample(train, MB)
        f = m.tokenize([texts[i] for i in idx])
        f = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in f.items()}
        with torch.autocast("cuda", dtype=amp_dtype):
            s = student_vec(m(f)["sentence_embedding"].float())
        t = T_all[torch.tensor(idx, device=dev)]
        l_cos = (1 - (s * t).sum(1)).mean()
        l_kl = F.kl_div(F.log_softmax(s @ bank.T / TAU, 1), F.softmax(t @ bank.T / TAU, 1), reduction="batchmean")
        l_rel = F.mse_loss(s @ s.T, t @ t.T)
        loss = (l_cos + W_KL * l_kl + W_REL * l_rel) / ACC
        scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
    step += 1
    if step % 25 == 0:
        el = time.time() - t0
        print(f"step {step}/{total} cos {l_cos.item():.3f} kl {l_kl.item():.3f} rel {l_rel.item():.4f} "
              f"{el / 60:.1f} min, ETA {el / step * (total - step) / 60:.0f} min", flush=True)
    if step % eval_every == 0 or step == total:
        tm.gradient_checkpointing_disable()
        acc = trip_acc(embed(need))
        tm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        res[f"step_{step}"] = acc
        print(f"EVAL step {step}: triplet acc {acc} (teacher {res['teacher']})", flush=True)
        if acc > best:
            best = acc
            tm.save_pretrained(CK)
            if proj is not None:
                torch.save(proj.state_dict(), os.path.join(CK, "proj.pt"))
        tm.save_pretrained(LAST)
        if proj is not None:
            torch.save(proj.state_dict(), os.path.join(LAST, "proj.pt"))
        json.dump({"step": step, "best": best, "res": {k: v for k, v in res.items() if k.startswith("step_")}},
                  open(os.path.join(LAST, "state.json"), "w"))
        json.dump(res, open(os.path.join(OUT, f"distill_{TAG}.json"), "w"), indent=1)

# final embeddings with the BEST checkpoint
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
set_peft_model_state_dict(tm, load_file(os.path.join(CK, "adapter_model.safetensors")))
if proj is not None:
    proj.load_state_dict(torch.load(os.path.join(CK, "proj.pt")))
tm.gradient_checkpointing_disable()
E = embed(list(range(len(texts))))
np.save(os.path.join(OUT, f"emb_student_{TAG}.f16.npy"), E.astype(np.float16))
test = [r["i"] for r in rows if r["test"]]
res.update({"best": best, "cos_student_teacher_test": round(float((E[test] * teacher[test]).sum(1).mean()), 3),
            "minutes": round((time.time() - t0) / 60, 1)})
json.dump(res, open(os.path.join(OUT, f"distill_{TAG}.json"), "w"), indent=1)
print("DONE", res, flush=True)
