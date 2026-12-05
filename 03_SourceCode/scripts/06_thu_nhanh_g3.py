"""Task 31 bước 1 — thử nhanh Δ Macro-F1 trên val bằng ``run_contexts`` (task 30), seed 317, LightGBM.

Chạy sau 05_enrich_b5.py (e_nhom, e_hq) và 05_thu_nhanh_lam_giau.py (U3, U4, U5):
    $env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/06_thu_nhanh_g3.py

Raw (cột nền cho LightGBM, vì LightGBM không nhận văn bản thô):
- ``txt_score``: xác suất lớp dương của TF-IDF+LR (công thức baseline task 26), OOF theo fold trên train,
  val chấm bằng mô hình fit toàn train. Dòng sinh U5 chấm bằng mô hình của fold chứa dòng gốc.
- Tầng 2 thêm 6 cột meta S1 hợp lệ của ``preprocess`` (TIER2_META_NUM_COLS).
Đây là thử nhanh (1 seed) theo CHI_TIET task 31; G3 chính thức (5 seed + CI, đối chứng) thuộc task 38.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import seed  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.enrich import run_contexts  # noqa: E402
from src.paths import ENRICHED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import TIER2_META_NUM_COLS, preprocess  # noqa: E402

SEED = seed()
OUT = RESULTS / "h1_nang_cao" / "thu_nhanh"
E = ENRICHED_DATA


def text_lr():
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])


def txt_score(tr, va, extra, target, pos):
    """OOF trên train; val từ mô hình toàn train; extra (dòng sinh) từ mô hình fold của dòng gốc."""
    t_tr, t_va = preprocess(tr)["text_clean"], preprocess(va)["text_clean"]
    oof = np.zeros(len(tr))
    ex = {k: np.zeros(len(v)) for k, v in extra.items()}
    ex_t = {k: preprocess(v)["text_clean"] for k, v in extra.items()}
    for f in sorted(tr["fold"].unique()):
        m = text_lr().fit(t_tr[tr["fold"] != f], tr.loc[tr["fold"] != f, target])
        j = list(m.classes_).index(pos)
        oof[(tr["fold"] == f).to_numpy()] = m.predict_proba(t_tr[tr["fold"] == f])[:, j]
        for k, v in extra.items():
            r = (v["fold"] == f).to_numpy()
            if r.any():
                ex[k][r] = m.predict_proba(ex_t[k][r])[:, j]
    m = text_lr().fit(t_tr, tr[target])
    return oof, m.predict_proba(t_va)[:, list(m.classes_).index(pos)], ex


def lgbm(s):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1)


def spec(df, cols, split_col="split"):
    return {"train": df[df[split_col] == "train"], "val": df[df[split_col] == "val"], "cols": cols}


train, val = load_split("train"), load_split("val")
e_nhom, e_hq = pd.read_parquet(E / "e_nhom.parquet"), pd.read_parquet(E / "e_hq.parquet")
u3, u4 = pd.read_parquet(E / "u3_lm_style.parquet"), pd.read_parquet(E / "u4_sem_context.parquet")
aug = {k: pd.read_parquet(E / f"u5_aug_{k}.parquet") for k in ["eda", "bt"]}
NHOM_COLS = [c for c in e_nhom.columns if c not in ("split", "review_id")]
NHOM_T1 = [c for c in NHOM_COLS if c not in ("rating_dev", "iqr_rating_flag", "cluster_fake_rate_km", "cluster_fake_rate_gmm")]
HQ_COLS = [c for c in e_hq.columns if c not in ("split", "review_id")]
U3_COLS = [c for c in u3.columns if c not in ("split", "review_id")]
U4_COLS = [c for c in u4.columns if c not in ("split", "review_id")]
results, extra_info = [], {}

# ------------------------------------------------------------------ Tầng 1 (mọi dòng, AI vs Người)
tr1, va1 = train.copy(), val.copy()
tr1["txt_score"], va1["txt_score"], _ = txt_score(tr1, va1, {}, "y_t1", "AI")
r1 = run_contexts({"train_df": tr1, "val_df": va1, "base_cols": ["txt_score"], "target_col": "y_t1"},
                  {"Raw": None, "+U1 E_Nhóm (bỏ cột rating/nhãn)": spec(e_nhom, NHOM_T1),
                   "+U3 E_LM_Style": spec(u3, U3_COLS)},
                  lgbm, seeds=[SEED], tang="T1", nguoi="Lên", buoc="B5 - thử nhanh H1")
r1["summary"]["tang"] = "T1"
results.append(r1["summary"])

# ------------------------------------------------------------------ Tầng 2 (S1, Giả vs Thật)
tr2 = train[train["source"] == "S1"].reset_index(drop=True)
va2 = val[val["source"] == "S1"].reset_index(drop=True)
oof, vs, ex = txt_score(tr2, va2, aug, "y_t2", "Gia")
tr2["txt_score"], va2["txt_score"] = oof, vs
for d in (tr2, va2):
    d[TIER2_META_NUM_COLS] = preprocess(d)[TIER2_META_NUM_COLS].to_numpy()
extras = {}
for k, a in aug.items():
    a = a.copy()
    a["txt_score"] = ex[k]
    a[TIER2_META_NUM_COLS] = preprocess(a)[TIER2_META_NUM_COLS].to_numpy()
    extras[k] = a
# Đối chứng nhân bản (PRE_REG §3.3.2): chép nguyên văn đúng số dòng gốc đã qua G2 của từng phương pháp
dup = {k: tr2.set_index("review_id").loc[a["source_review_id"]].reset_index() for k, a in extras.items()}
base2 = {"train_df": tr2, "val_df": va2, "base_cols": ["txt_score", *TIER2_META_NUM_COLS], "target_col": "y_t2"}
ctx2 = {"Raw": None, "+U1 E_Nhóm": spec(e_nhom, NHOM_COLS), "+U2 E_HQ": spec(e_hq, HQ_COLS),
        "+U4 E_Sem_Context": spec(u4, U4_COLS)}
for k in extras:
    ctx2[f"+U5 {k} (dọc)"] = {"train": None, "val": None, "cols": [], "extra_train_df": extras[k]}
    ctx2[f"Nhân bản đối chứng {k}"] = {"train": None, "val": None, "cols": [], "extra_train_df": dup[k]}
r2 = run_contexts(base2, ctx2, lgbm, seeds=[SEED], tang="T2", nguoi="Lên", buoc="B5 - thử nhanh H1")
r2["summary"]["tang"] = "T2"
results.append(r2["summary"])

bang = pd.concat(results, ignore_index=True)
bang = bang[["tang", "context", "macro_f1_mean", "delta_vs_ref", "ci_low", "ci_high", "significant", "fpr_mean"]]
bang.to_csv(OUT / "g3_thu_nhanh_seed317.csv", index=False, encoding="utf-8")
(OUT / "g3_thu_nhanh_meta.json").write_text(json.dumps({
    "seed": SEED, "model": "LGBMClassifier(n_estimators=300, lr=0.05, num_leaves=31, subsample=0.8, colsample=0.8)",
    "raw_t1": ["txt_score"], "raw_t2": ["txt_score", *TIER2_META_NUM_COLS],
    "n_dong_sinh": {k: len(v) for k, v in extras.items()}, "bootstrap": "run_contexts: B=2000, seed=317, ghép cặp"},
    ensure_ascii=False, indent=2), encoding="utf-8")
print(bang.to_string())
