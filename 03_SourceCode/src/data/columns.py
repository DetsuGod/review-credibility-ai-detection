"""Vai trò từng cột của lược đồ v1-opspam và v1-deception và cổng chặn rò rỉ ở đầu vào mô hình (task 12).

File split (``04_Data/processed/v1_opspam/*.parquet``) giữ đủ cột vì code cần chúng để lọc nguồn,
chia nhóm, lấy nhãn. Mô hình thì chỉ được thấy cột có vai trò ``dau_vao``. Mọi chỗ đưa dữ liệu vào
mô hình (baseline, pipeline, demo) gọi ``model_input(df)`` thay vì tự chọn cột.

Vai trò:
- ``dau_vao``: đặc trưng mô hình được dùng.
- ``nhan``: nhãn hoặc nhãn gốc; dùng làm đích, cấm làm đặc trưng.
- ``cam``: đặc trưng lộ nguồn/nhãn (theo ``s_leak`` task 10 và EDA task 12); cấm.
- ``ky_thuat``: khoá, nhóm, fold, phiên bản; chỉ để chia tập, nối, truy vết; cấm làm đặc trưng.
- ``phan_tich``: được dùng để lọc/tách nhóm khi đánh giá (vd. ``polarity``), không làm đặc trưng.
"""
from __future__ import annotations

import pandas as pd

# cột -> (vai trò, lý do)
COLUMN_ROLES: dict[str, tuple[str, str]] = {
    "text": ("dau_vao", "Nội dung review, đầu vào duy nhất của cả hai tầng"),
    "y_t1": ("nhan", "Nhãn Tầng 1 AI/Nguoi"),
    "y_t2": ("nhan", "Nhãn Tầng 2 That/Gia (chỉ S1)"),
    "y_3lop": ("nhan", "Nhãn 3 lớp"),
    "label_raw": ("nhan", "Nhãn gốc của nguồn (truthful/deceptive, CG/OR)"),
    "source": ("cam", "S1/S2: lớp AI chỉ ở S2 nên dùng là học nguồn (s_leak AUC 1,0)"),
    "benchmark": ("cam", "Trùng nghĩa với nguồn"),
    "domain": ("cam", "hotel/product: lộ nguồn (s_leak AUC 1,0). Deception: hotel/restaurant/doctor, dùng để tách kết quả theo lĩnh vực, không làm đặc trưng"),
    "data_version": ("ky_thuat", "Phiên bản dữ liệu, hằng số"),
    "writer_type": ("cam", "Suy ra từ nhãn (turker/employee = Giả, gpt2 = AI): trùng 100% với nhãn, như cột source MTurk/TripAdvisor/Web của OpSpam gốc"),
    "entity": ("cam", "Khách sạn/danh mục: lộ nguồn; chia tập theo khách sạn nên test là khách sạn chưa thấy. Deception: chỉ có ở dòng OpSpam"),
    "category_raw": ("cam", "Danh mục S2, S1 trống: lộ nguồn"),
    "rating": ("cam", "OpSpam không có rating: thiếu = S1"),
    "polarity": ("phan_tich", "OpSpam có pos/neg, S2 trống: lộ nguồn; chỉ dùng để tách kết quả và bootstrap phân tầng"),
    "ott_fold": ("ky_thuat", "Fold gốc Ott 2011, dùng để chia tập"),
    "cluster_dup_id": ("ky_thuat", "Cụm gần trùng S2, dùng để gom nhóm"),
    "group_id": ("ky_thuat", "Nhóm chia tập và bootstrap"),
    "fold": ("ky_thuat", "Fold OOF, chỉ trong train"),
    "review_id": ("ky_thuat", "Khoá dòng"),
    "opspam_review_id": ("ky_thuat", "Chỉ ở Deception: review_id bên v1-opspam của dòng trùng OpSpam, để loại phần trùng khi đánh giá chéo"),
}

MODEL_INPUT_COLS: tuple[str, ...] = tuple(c for c, (r, _) in COLUMN_ROLES.items() if r == "dau_vao")
FORBIDDEN_COLS: tuple[str, ...] = tuple(c for c, (r, _) in COLUMN_ROLES.items() if r != "dau_vao")


def model_input(df: pd.DataFrame, cols: tuple[str, ...] = MODEL_INPUT_COLS) -> pd.DataFrame:
    """Chỉ trả về các cột được phép đưa vào mô hình. Cột lạ hoặc cột cấm trong ``cols`` -> lỗi."""
    bad = [c for c in cols if c not in MODEL_INPUT_COLS]
    if bad:
        raise ValueError(f"Cột không được phép làm đầu vào mô hình: {bad} (xem src/data/columns.py)")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Thiếu cột: {missing}")
    return df.loc[:, list(cols)].copy()


def unknown_columns(df: pd.DataFrame) -> list[str]:
    """Cột trong df chưa có vai trò -> cần bổ sung vào COLUMN_ROLES trước khi dùng."""
    return [c for c in df.columns if c not in COLUMN_ROLES]
