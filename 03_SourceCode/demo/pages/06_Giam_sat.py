"""Trang 06: Giám sát Drift PSI & Cảnh báo (Bước 8 — Khánh, Task 46)."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

SOURCE_CODE = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from ui_theme import inject_design_system, render_page_hero, render_section_header  # noqa: E402

st.set_page_config(page_title="Giám sát Drift PSI — DS317", page_icon="🚨", layout="wide")
inject_design_system()

render_page_hero(
    title="Giám sát Mô hình, PSI Phân phối & Chế độ Lỗi (Task 46 — Bước 8)",
    subtitle=(
        "Khung trang dành cho Tuần T5 (Khánh): giám sát PSI từng đặc trưng & xác suất p_AI / p_Gia theo lô ngày, "
        "cảnh báo ngưỡng 0,10 / 0,25 và kích hoạt quy trình Champion–Challenger."
    ),
    icon="activity",
    pills=[("Chờ tích hợp kế hoạch Bước 8 (T5)", "warn"), ("Hàm PSI có sẵn tại Page 04 Tab 2", "info")],
)

render_section_header("Liên kết nhanh tới mô-đun PSI trực tiếp", icon="alert-triangle")
st.info(
    "Trong lúc chờ Task 46, chọn trang **`04 BI KPI va CLDL`** ở thanh điều hướng bên trái (Tab 2) "
    "để chấm thử PSI lô mới vs `train`."
)
