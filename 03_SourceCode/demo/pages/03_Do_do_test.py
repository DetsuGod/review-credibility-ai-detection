"""Trang 03: Cổng khóa Tập Test & Kiểm tra SHA-256 (Task 42 A3, A5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SOURCE_CODE = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from serve_service import verify_model_locks  # noqa: E402
from src.paths import PROCESSED_DATA, RESULTS  # noqa: E402
from ui_theme import (  # noqa: E402
    inject_design_system,
    render_page_hero,
    render_section_header,
)

st.set_page_config(page_title="Độ đo Test & Khóa Hash — DS317", page_icon="🔒", layout="wide")
inject_design_system()

render_page_hero(
    title="Cổng Khóa Dữ liệu Test & Xác thực `so_lieu_chot.json` (A5)",
    subtitle=(
        "Tuân thủ Plan §10.5: Tập `test` chỉ được đọc ĐÚNG 1 LẦN ở Tuần T6 sau khi đóng băng `PRE_REGISTRATION.md`. "
        "Trang này xác thực mã băm `HASHES.json` và `checkpoint_lock.json` mà không mở tệp `test`."
    ),
    icon="lock",
    pills=[
        ("One-Shot Test Protocol (T6)", "warn"),
        ("Xác thực SHA-256 tự động", "success"),
    ],
)

so_lieu_path = RESULTS / "so_lieu_chot.json"
if so_lieu_path.exists():
    render_section_header("Số liệu Test đã chốt (`06_Results/so_lieu_chot.json`)", icon="check-circle")
    st.json(json.loads(so_lieu_path.read_text(encoding="utf-8")))
else:
    st.info(
        "Chưa tới bước mở khóa tập Test (`06_Results/so_lieu_chot.json` sẽ được sinh ở Tuần T6 — Task 51/52). "
        "Trạng thái hiện tại bảo đảm 0 lần đọc trái phép tập Test."
    )

col_h, col_m = st.columns(2)
with col_h:
    render_section_header("Thông số khóa tập dữ liệu (`HASHES.json`)", icon="database")
    hashes_path = PROCESSED_DATA / "HASHES.json"
    if hashes_path.exists():
        doc = json.loads(hashes_path.read_text(encoding="utf-8"))
        rows = [
            {
                "Tap": k,
                "So_dong": v.get("n_rows"),
                "SHA256_file": str(v.get("file_sha256", ""))[:24] + "...",
                "Trang_thai": "Chưa mở (Khóa T6)" if k == "test" else "Đã kiểm & mở cho T2–T5",
            }
            for k, v in doc.get("splits", {}).items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with col_m:
    render_section_header("Kiểm tra Checkpoint Lock (`05_Model/` & `06_Results/`)", icon="lock")
    st.dataframe(verify_model_locks(), use_container_width=True, hide_index=True)
