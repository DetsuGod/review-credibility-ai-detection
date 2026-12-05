"""Audit rò lối tắt (bảng ``s_leak``, task 10, plan mục 3.4 bước 5).

Với từng đặc điểm đơn lẻ, huấn luyện Logistic Regression **chỉ trên đặc điểm đó**
(k-fold, dự đoán ngoài fold) để đoán một đích; ghi AUC. AUC gần 1 nghĩa là mô hình
có thể đạt điểm cao chỉ nhờ đặc điểm này, không cần đọc nội dung -> lối tắt nguy hiểm.

Ba đích:
- ``y_t1`` (AI / Người) trên toàn bộ dữ liệu — Tầng 1;
- ``source`` (S1 / S2) — nếu đặc điểm đoán được nguồn thì nó cũng là lối tắt cho Tầng 1
  vì lớp AI chỉ đến từ S2;
- ``y_t2`` (Thật / Giả) chỉ trong S1 — Tầng 2 (NGUON.md rủi ro 3, 4: ngày, độ dài).

AUC báo cáo = max(AUC, 1 − AUC), kèm chiều (đặc điểm tăng thì nghiêng về lớp nào).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CURLY = re.compile("[‘’“”]")
HTML_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\d+);")


def leak_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Đặc điểm đơn lẻ cần kiểm. Số -> 1 cột; chuỗi -> one-hot (biến phân loại)."""
    text = df["text"].astype(str)
    n_words = text.str.split().str.len()
    date = pd.to_datetime(df["review_date"], errors="coerce")
    return {
        "thieu_vp": df["vp"].isna().astype(int),
        "category": df["category_raw"].fillna("(trong)").astype(str),
        "dau_cau_cuoi": text.str.strip().str[-1:].isin(list(".!?")).astype(int),
        "do_dai_tu_log": np.log1p(n_words),
        "html_entity": text.str.contains(HTML_ENTITY).astype(int),
        "nhay_cong": text.str.contains(CURLY).astype(int),
        "hai_khoang_trang": text.str.contains("  ", regex=False).astype(int),
        "xuong_dong": text.str.contains("\n", regex=False).astype(int),
        "rating": df["rating"].astype(float),
        "thieu_tieu_de": df["review_title"].isna().astype(int),
        "thieu_helpful_photos": df["n_helpful"].isna().astype(int),
        "so_helpful_log": np.log1p(pd.to_numeric(df["n_helpful"], errors="coerce").fillna(0)),
        "so_anh": pd.to_numeric(df["n_photos"], errors="coerce").fillna(0),
        "quy_dang": date.dt.to_period("Q").astype(str).where(date.notna(), "(trong)"),
    }


def leak_features_v1(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Đặc điểm cho v1-opspam (task 10): OpSpam không có metadata nên chỉ còn đặc điểm
    văn bản và các cột mô tả nguồn (lĩnh vực, cực tính, khách sạn/danh mục)."""
    text = df["text"].astype(str)
    n_words = text.str.split().str.len()
    n_sent = text.str.count(r"[.!?]+(?:\s|$)").clip(lower=1)
    return {
        "domain": df["domain"].astype(str),
        "polarity": df["polarity"].fillna("(trong)").astype(str),
        "entity": df["entity"].fillna("(trong)").astype(str),
        "do_dai_tu_log": np.log1p(n_words),
        "so_cau_log": np.log1p(n_sent),
        "tu_moi_cau": n_words / n_sent,
        "dau_cau_cuoi": text.str.strip().str[-1:].isin(list(".!?")).astype(int),
        "xuong_dong": text.str.contains("\n", regex=False).astype(int),
        "hai_khoang_trang": text.str.contains("  ", regex=False).astype(int),
        "html_entity": text.str.contains(HTML_ENTITY).astype(int),
        "nhay_cong": text.str.contains(CURLY).astype(int),
        "ty_le_chu_hoa": text.str.count(r"[A-Z]") / text.str.len().clip(lower=1),
        "dau_cham_than": text.str.count("!") / n_sent,
    }


def _is_categorical(x: pd.Series) -> bool:
    """Chuỗi -> one-hot. Không so ``dtype == object``: pandas 3 mặc định dtype ``str``."""
    return not pd.api.types.is_numeric_dtype(x)


def univariate_auc(x: pd.Series, y: pd.Series, folds: int, seed: int) -> float:
    """AUC ngoài fold của LR một biến (one-hot nếu x là chuỗi)."""
    if x.nunique() <= 1:
        return 0.5
    X = pd.get_dummies(x).to_numpy(float) if _is_categorical(x) else x.to_numpy(float).reshape(-1, 1)
    if X.shape[1] == 1:
        X = (X - X.mean()) / (X.std() or 1.0)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def _risk(auc: float) -> str:
    return "nguy_hiem" if auc >= 0.8 else ("can_chu_y" if auc >= 0.65 else "thap")


TARGETS = {
    "y_t1": ("Tầng 1: AI vs Người", None, "y_t1", "AI"),
    "source": ("Nguồn S1 vs S2", None, "source", "S2"),
    "y_t2": ("Tầng 2: Giả vs Thật (chỉ S1)", "S1", "y_t2", "Gia"),
}


def s_leak_table(df: pd.DataFrame, folds: int = 5, seed: int = 317, features=None) -> pd.DataFrame:
    """``features``: hàm sinh đặc điểm (mặc định ``leak_features`` của v0; v1 dùng ``leak_features_v1``)."""
    features = features or leak_features
    rows = []
    for target, (desc, only_source, col, pos) in TARGETS.items():
        d = df if only_source is None else df[df["source"] == only_source]
        d = d[d[col].notna()]
        y = (d[col] == pos).astype(int).reset_index(drop=True)
        feats = features(d.reset_index(drop=True))
        for name, x in feats.items():
            auc_raw = univariate_auc(x, y, folds, seed)
            auc = max(auc_raw, 1 - auc_raw)
            row = {"dich": target, "mo_ta_dich": desc, "lop_duong": pos, "n": len(y),
                   "dac_diem": name, "so_gia_tri": int(x.nunique()),
                   "auc": round(auc, 4), "chieu": "+" if auc_raw >= 0.5 else "-",
                   "muc_rui_ro": _risk(auc)}
            if not _is_categorical(x):
                row["tb_lop_duong"] = round(float(x[y == 1].mean()), 4)
                row["tb_lop_con_lai"] = round(float(x[y == 0].mean()), 4)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["ghi_chu"] = np.where(out["so_gia_tri"] <= 1, "hang_so_trong_tap_nay", "")
    return out.sort_values(["dich", "auc"], ascending=[True, False], kind="mergesort").reset_index(drop=True)
