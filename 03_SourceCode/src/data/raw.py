"""Đọc và mô tả 2 nguồn thô S1, S2 (task 2).

S1: He, Hollenbeck, Proserpio et al. — github.com/bretthollenbeck/fake-reviews-data
    (MIT), file ``public_reviews_dataset_cleaned.csv`` (bản cập nhật 03/2026).
S2: Salminen et al. (2022), OSF tyue9 (CC-BY 4.0), file ``fake reviews dataset.csv``.

Chỉ đọc file thô, không chỉnh sửa. Nhãn Thật/Giả của S1 chỉ dựng từ **bằng chứng
trực tiếp** (sản phẩm bị bắt gặp thuê review trên Facebook + ngày đăng + số sao),
không dùng các cột do mô hình phân loại (fake_review_product, reviewer_classified_*,
reviewer_labeled_*). Hàm ``s1_direct_label`` dùng để đếm ở task 2; luật cuối chốt
ở task 10 (build_dataset).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.paths import RAW_DATA

RAW_FILES = {
    "S1": "public_reviews_dataset_cleaned.csv",
    "S2": "fake reviews dataset.csv",
}

# Cột S1 sinh từ mô hình phân loại của tác giả: KHÔNG dùng làm nhãn hay đặc trưng.
S1_MODEL_DERIVED_COLS = [
    "fake_review_product",
    "reviewer_classified_fake",
    "reviewer_classified_honest",
    "reviewer_labeled_fake",
    "reviewer_labeled_honest",
]


def raw_path(source: str) -> Path:
    return RAW_DATA / RAW_FILES[source]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def load_raw(source: str) -> pd.DataFrame:
    """Đọc nguyên trạng một nguồn thô (không lọc, không đổi tên cột)."""
    path = raw_path(source)
    if source == "S1":
        return pd.read_csv(path, low_memory=False, encoding="utf-8")
    if source == "S2":
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    raise KeyError(source)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng mô tả từng cột: kiểu, số ô trống (NaN hoặc chuỗi rỗng), số giá trị khác nhau."""
    rows = []
    for c in df.columns:
        s = df[c]
        empty = int(s.isna().sum() + (s.astype(str).str.strip() == "").sum() * (not pd.api.types.is_numeric_dtype(s)))
        first = s.dropna()
        rows.append({"cot": c, "kieu": str(s.dtype), "o_trong": empty,
                     "ty_le_trong": round(empty / len(df), 4),
                     "so_gia_tri_khac": int(s.nunique()),
                     "vi_du": str(first.iloc[0])[:50] if len(first) else ""})
    return pd.DataFrame(rows)


def s1_direct_label(df: pd.DataFrame, strict_real: bool = False) -> pd.Series:
    """Nhãn S1 từ bằng chứng trực tiếp (task 2 đề xuất, task 10 dùng).

    - "Gia":  sản phẩm có ngày bắt đầu chiến dịch thuê review (quan sát trên Facebook),
              review đăng từ ngày đó trở đi, 5 sao.
    - "That": sản phẩm không bị bắt gặp thuê review, 5 sao, đăng trong cùng khoảng
              thời gian với lớp Giả (tránh lối tắt theo ngày và theo số sao).
              ``strict_real=True``: loại thêm sản phẩm có ``fake_review_product`` = True
              (cột mô hình chỉ dùng để loại bớt, không dùng để gán nhãn).
    - NA:     còn lại (bỏ).
    """
    d = pd.to_datetime(df["review_date"])
    start = pd.to_datetime(df["fake_review_campaign_start_date"])
    five = df["review_rating"] == 5
    campaign = start.notna()
    fake = campaign & (d >= start) & five
    lo, hi = d[fake].min(), d[fake].max()
    real = ~campaign & five & d.between(lo, hi)
    if strict_real:
        real &= ~df["fake_review_product"].astype(bool)
    out = pd.Series(pd.NA, index=df.index, dtype="object")
    out[fake] = "Gia"
    out[real] = "That"
    return out
