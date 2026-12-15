# -*- coding: utf-8 -*-
"""MVP: модуль функціонального подання MCP-застосунків (Streamlit, локально).

Вкладки:
  Пошук за запитом   запит користувача -> топ-10 застосунків каталогу (31 185) для вибраного подання (A / S / Учень)
  Новий застосунок   назва + опис + інструменти -> вектор учня без виклику LLM -> схожі застосунки і найближча група каталогу
  Оцінювання         таблиці й рисунки з experiments/embed-compare (results*.json, figures/embed-compare)

Запуск: streamlit run experiments/embed-compare/mvp/app.py
"""
import io, json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
EC = ROOT / "experiments/embed-compare"
CV2 = ROOT / "experiments/clustering-v2/cache"
FIG = ROOT / "figures/embed-compare"
ADAPTER = EC / "models/student_0.6B_c_1024"
INSTR = "Instruct: Identify the main function and domain of this MCP app\nQuery:"
QINSTR = "Instruct: Given a user task, retrieve the MCP server whose tools can perform it\nQuery:"
VEC = {"Учень": "distill_out/emb_student_0.6B_c_1024.f16.npy",
       "S: LLM-резюме": "emb_0.6b_s_instr.f16.npy",
       "A: назва й опис": "emb_prod_a.f16.npy"}

st.set_page_config(page_title="Пошук і групування MCP-застосунків", layout="wide")


@st.cache_resource
def catalog():
    ids = (CV2 / "ids.txt").read_text().split("\n")
    fam = {}
    for l in io.open(ROOT / "data/snapshot-2026-12-04/app_families.jsonl", encoding="utf-8"):
        r = json.loads(l)
        fam[r["id"]] = r
    # LLM-assigned catalog categories (clustering-v2 step 23): 0 = Other, k = k100_final_cats[k - 1]
    final = json.load(open(CV2 / "k100_final_cats.json"))
    assign = json.load(open(CV2 / "k100_assign.json"))
    cat = lambda v: "Other" if v == 0 else final[v - 1]["name"]
    rows = [{"id": i, "name": fam[i]["name"], "description": fam[i].get("description") or "",
             "category": cat(assign[str(n)])} for n, i in enumerate(ids)]
    return pd.DataFrame(rows), np.array([assign[str(n)] for n in range(len(ids))])


@st.cache_resource
def vectors(file):
    X = np.load(CV2 / file).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


@st.cache_resource
def encoders():
    import torch
    from peft import PeftModel
    from sentence_transformers import SentenceTransformer

    DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    def load(lora):
        m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=DEV, model_kwargs={"torch_dtype": torch.float16})
        m.max_seq_length = 1024
        m.tokenizer.padding_side = "left"
        if lora:
            m[0].auto_model = PeftModel.from_pretrained(m[0].auto_model, str(ADAPTER)).merge_and_unload()
        return m
    return load(False), load(True)


def top(X, q, k=10):
    s = X @ q
    i = np.argsort(-s)[:k]
    return i, s[i]


def show(df, idx, sc):
    out = df.iloc[idx][["name", "category", "description"]].copy()
    out.columns = ["назва", "група каталогу", "опис"]
    out.insert(0, "схожість", [f"{x:.3f}".replace(".", ",") for x in sc])
    out["опис"] = out["опис"].str.slice(0, 160)
    st.dataframe(out, hide_index=True, width="stretch")


df, lab = catalog()
st.title("Пошук і групування MCP-застосунків")
st.caption(f"Каталог Claude + ChatGPT, зріз 2026-12-04: {len(df):,} застосунків".replace(",", " "))
t1, t2, t3 = st.tabs(["Пошук за запитом", "Новий застосунок", "Оцінювання"])

with t1:
    q = st.text_input("Задача користувача", "send an invoice to a client and track whether it was paid")
    rep = st.radio("Подання документа", list(VEC), horizontal=True)
    if q:
        base, _ = encoders()
        qv = base.encode([QINSTR + q], normalize_embeddings=True)[0]
        i, s = top(vectors(VEC[rep]), qv)
        show(df, i, s)

with t2:
    name = st.text_input("Назва", "Ledgerly")
    desc = st.text_area("Опис", "Ledgerly connects your accounting books to Claude.")
    tl = st.text_area("Інструменти (по одному в рядку: назва: опис)", "create_invoice: Create and send an invoice\nlist_overdue_invoices: List unpaid invoices past due\nrecord_payment: Mark an invoice as paid")
    if st.button("Побудувати вектор"):
        _, stud = encoders()
        lines = [f"- {x.strip()}" for x in tl.split("\n") if x.strip()]
        doc = "\n".join([f"Name: {name}\nDescription: {desc}"] + (["Tools:"] + lines if lines else []))
        v = stud.encode([INSTR + doc], normalize_embeddings=True)[0]
        X = vectors(VEC["Учень"])
        cs = [c for c in np.unique(lab) if c != 0]
        C = np.stack([X[lab == c].mean(0) for c in cs])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        c = cs[int(np.argmax(C @ v))]
        st.markdown(f"**Група каталогу (найближчий центроїд у просторі учня):** {df[lab == c].iloc[0]['category']}")
        i, s = top(X, v)
        show(df, i, s)

with t3:
    r1 = json.load(open(EC / "results.json"))
    r2 = json.load(open(EC / "results_livemcpbench.json"))
    names = ["A", "C_base", "S", "Student"]
    LBL = {"A": "A: назва й опис", "C_base": "C: документ з інструментами", "S": "S: LLM-резюме", "Student": "Учень"}
    idx = [LBL[n] for n in names]
    fmt = lambda x: f"{x:.3f}".replace(".", ",")
    st.subheader("Схожість і кластеризація (6 237 застосунків, 462 трійки)")
    st.dataframe(pd.DataFrame({
        "точність на трійках": [r1["similarity"][n]["triplet_acc"] for n in names],
        "ROC-AUC на парах": [r1["similarity"][n]["pair_roc_auc"] for n in names],
        "F1 кластерів, k=100": [r1["clustering"][f"{n}_k100"]["pair_f1"][0] for n in names],
        "NMI з категоріями": [r1["clustering"][f"{n}_k100"]["nmi_category"][0] for n in names]}, index=idx).style.format(fmt))
    st.subheader("Пошук сервера за запитом, LiveMCPBench (94 задачі)")
    SET = {"closed": "70 серверів", "open": "+ 6 237 застосунків"}
    MET = {"recall@5": "Recall@5", "mrr": "MRR"}
    r3 = json.load(open(EC / "results_extra.json"))["livemcpbench"]
    BASE = {"BM25_A": "BM25 на A", "BM25_C": "BM25 на C", "Ridge": "A→S лінійне"}
    rows = {f"{SET[p]}: {MET[m]}": [r3[p][b][m][0] for b in BASE] + [r2[p][n][m][0] for n in names] for p in SET for m in MET}
    st.dataframe(pd.DataFrame(rows, index=list(BASE.values()) + idx).style.format(fmt))
    for f in ("fig_ec_1_metrics.png", "fig_ec_2_umap.png", "fig_ec_3_agreement.png"):
        st.image(str(FIG / f), width="stretch")
