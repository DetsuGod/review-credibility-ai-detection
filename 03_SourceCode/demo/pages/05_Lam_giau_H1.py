"""Trang 05: Đánh giá Làm giàu H1 (A8 — Kiệt / Lên, Task 50)."""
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

from src.paths import RESULTS  # noqa: E402
from ui_theme import inject_design_system, render_page_hero, render_section_header  # noqa: E402

st.set_page_config(page_title="Làm giàu H1 — DS317", page_icon="🧪", layout="wide")
inject_design_system()

render_page_hero(
    title="Đánh giá Làm giàu Dữ liệu H1 & 4 Cổng Kiểm định G1–G4 (A8)",
    subtitle=(
        "Khung trang dành cho Task 50 (Kiệt / Lên): đối chiếu thực nghiệm 2×2 (H0–H3 / D0–D3), "
        "kiểm định đối chứng xáo trộn & nhân bản và trạng thái cổng G1–G4."
    ),
    icon="database",
    pills=[("Chờ dữ liệu Task 37 & Task 38", "warn")],
)

render_section_header("Trạng thái đầu vào Hướng 1 (`06_Results/h1_nang_cao/`)", icon="layers")
st.info(
    f"Đã sẵn sàng kết nối báo cáo tại `06_Results/h1_nang_cao/` (hiện có: "
    f"{[p.name for p in sorted((RESULTS / 'h1_nang_cao').glob('*')) if p.name != '.gitkeep']})."
)
