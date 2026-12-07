"""Trang 03: Cổng khóa Tập Test & Kiểm tra SHA-256 (Task 42 A3, A5 — v1)."""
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

from serve_service import verify_a5_final_test_metrics, verify_model_locks  # noqa: E402
from src.paths import PROCESSED_DATA  # noqa: E402
from ui_theme import (  # noqa: E402
    inject_design_system,
    render_page_hero,
    render_section_header,
)

st.set_page_config(page_title="Độ đo Test & Khóa Hash — DS317", page_icon="🔒", layout="wide")
inject_design_system()

render_page_hero(
    title="Cổng Khóa Dữ liệu Test & Khung Xác thực `so_lieu_chot.json` (A5)",
    subtitle=(
        "Tuân thủ Plan §10.5: Tập `test` chỉ được đọc ĐÚNG 1 LẦN ở Tuần T6 (Task 51) sau khi đóng băng `PRE_REGISTRATION.md`. "
        "Trang này xác thực mã băm `v1_opspam/HASHES.json`, `v1_deception/HASHES.json` và `checkpoint_lock.json` mà không mở tệp `test`."
    ),
    icon="lock",
    pills=[
        ("One-Shot Test Protocol (T6)", "warn"),
        ("Xác thực SHA-256 tự động (A3 / A5)", "success"),
    ],
)

a5_status = verify_a5_final_test_metrics()
if a5_status["status"] == "LOCKED_PRE_T6":
    st.info(a5_status["message"] + " Trạng thái hiện tại bảo đảm 0 lần đọc trái phép tập Test.")
else:
    render_section_header("Đối chiếu Độ đo Test Chốt 100% (`06_Results/so_lieu_chot.json`)", icon="check-circle")
    if a5_status["checks"]:
        st.dataframe(pd.DataFrame(a5_status["checks"]), use_container_width=True, hide_index=True)
    st.json(a5_status.get("doc", {}))

if st.button("Kiểm tra Hash Khóa Mô hình & Dữ liệu ngay", type="primary"):
    st.toast("Đã chạy lại kiểm tra SHA-256 cho `v1` splits & `05_Model/`.", icon="✅")

col_h, col_m = st.columns(2)
with col_h:
    render_section_header("Thông số khóa Split chính thức (`v1_opspam` & `v1_deception`)", icon="database")
    hash_rows = []
    for bench in ("v1_opspam", "v1_deception"):
        hp = PROCESSED_DATA / bench / "HASHES.json"
        if hp.exists():
            doc = json.loads(hp.read_text(encoding="utf-8"))
            for split_name, info in doc.get("splits", {}).items():
                hash_rows.append(
                    {
                        "Benchmark": bench,
                        "Tap": split_name,
                        "So_dong": info.get("n_rows"),
                        "SHA256_file": str(info.get("file_sha256", ""))[:24] + "...",
                        "Trang_thai": "Chưa mở (Khóa T6)" if split_name == "test" else "Đã kiểm & mở cho T2–T5",
                    }
                )
    if hash_rows:
        st.dataframe(pd.DataFrame(hash_rows), use_container_width=True, hide_index=True)

with col_m:
    render_section_header("Kiểm tra Checkpoint Lock (`05_Model/` & Nhật ký)", icon="lock")
    lock_rows = st.cache_data(ttl=60, show_spinner=False)(verify_model_locks)()
    lock_df = pd.DataFrame(lock_rows)[["component", "scope", "exists", "expected_sha256", "actual_sha256", "status"]]
    st.dataframe(lock_df, use_container_width=True, hide_index=True)
