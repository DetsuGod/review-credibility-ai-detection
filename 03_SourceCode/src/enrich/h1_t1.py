"""Dữ liệu Tầng 1 dùng chung cho hồ sơ U1 (giống hệt Raw/U1 của task 31 và task 38)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import seed
from src.data.split import load_split
from src.paths import ENRICHED_DATA
from src.serve.preprocess import preprocess

DROP_T1 = ("rating_dev", "iqr_rating_flag", "cluster_fake_rate_km", "cluster_fake_rate_gmm")


def text_lr():
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed()))])


def lgbm(s: int):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1)


def t1_frames():
    """(train, val, U1_COLS): có ``txt_score`` (OOF trên train, mô hình toàn train cho val) và cột U1 Tầng 1."""
    tr, va = load_split("train"), load_split("val")
    t_tr, t_va = preprocess(tr)["text_clean"], preprocess(va)["text_clean"]
    oof = np.zeros(len(tr))
    for f in sorted(tr["fold"].unique()):
        m = text_lr().fit(t_tr[tr["fold"] != f], tr.loc[tr["fold"] != f, "y_t1"])
        oof[(tr["fold"] == f).to_numpy()] = m.predict_proba(t_tr[tr["fold"] == f])[:, list(m.classes_).index("AI")]
    m = text_lr().fit(t_tr, tr["y_t1"])
    tr, va = tr.copy(), va.copy()
    tr["txt_score"], va["txt_score"] = oof, m.predict_proba(t_va)[:, list(m.classes_).index("AI")]
    e = pd.read_parquet(ENRICHED_DATA / "e_nhom.parquet").drop(columns="split")
    cols = [c for c in e.columns if c != "review_id" and c not in DROP_T1]
    tr = tr.merge(e[["review_id", *cols]], on="review_id", how="left", validate="1:1")
    va = va.merge(e[["review_id", *cols]], on="review_id", how="left", validate="1:1")
    assert not tr[cols].isna().any().any() and not va[cols].isna().any().any()
    return tr, va, cols


def fit_predict(tr, va, cols, s: int) -> np.ndarray:
    """Xác suất AI trên val của LightGBM fit trên ``cols``."""
    m = lgbm(s).fit(tr[cols], tr["y_t1"])
    return m.predict_proba(va[cols])[:, list(m.classes_).index("AI")]
