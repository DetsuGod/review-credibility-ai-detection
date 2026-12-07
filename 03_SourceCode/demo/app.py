"""DS317 Group 4 — Executive Gateway & Shared Streamlit Application (ui-ux-pro-max)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SOURCE_CODE = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from serve_service import verify_model_locks  # noqa: E402
from src.paths import ROOT  # noqa: E402
from src.quality.bi_metrics import compute_current_kpis  # noqa: E402
from ui_theme import (  # noqa: E402
    PALETTE,
    icon_svg,
    inject_design_system,
    render_page_hero,
    render_section_header,
)

st.set_page_config(
    page_title="DS317 Review Guard BI — Trust & Safety Console",
    page_icon="🛡️",
    layout="wide",
)
inject_design_system()

locks = verify_model_locks()
local_locks = [r for r in locks if r["scope"] == "local_ready"]
local_ok = sum(1 for r in local_locks if r["sha_verified"])

# --------------------------------------------------------------------------- Sidebar: Trust Signals
with st.sidebar:
    st.markdown(
        f'<div class="rg-sidebar-brand">'
        f'{icon_svg("shield", 20, "var(--primary-color, #2563EB)")}'
        f'<span class="rg-brand-title">DS317 Review Guard</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Workspace: `{ROOT.name}` · Chuẩn `v1-opspam` / `v1-deception` (`test` locked)")
    st.markdown(
        f'<span class="rg-pill rg-pill-success">{icon_svg("lock", 13, PALETTE["success"])} '
        f"Local SHA-256 Verified: {local_ok}/{len(local_locks)}</span>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- Hero Banner
render_page_hero(
    title="Hệ thống Kiểm duyệt Review 2 Tầng & BI Giám sát CLDL",
    subtitle=(
        "Bảng điều hành Trust & Safety dùng chung chuẩn train-serve (`src.serve.preprocess`), "
        "xác thực khóa trọng số SHA-256 (`05_Model/`) và kho độ đo CLDL/KPI Delta Medallion."
    ),
    icon="shield",
    pills=[
        ("Chuẩn train-serve 100% (`v1`)", "info"),
        (f"Checkpoint Local SHA-256: {local_ok}/{len(local_locks)} hợp lệ", "success" if local_ok == len(local_locks) else "warn"),
        ("Tuyệt đối không đọc test trước T6", "warn"),
    ],
)

# --------------------------------------------------------------------------- Top KPI Strip (5 cards)
render_section_header("Chỉ số KPI Tổng quan (Hiện tại vs Mục tiêu Mục 12.4)", icon="chart-bar")
kpis = compute_current_kpis()
cols = st.columns(5)
for col, k in zip(cols, kpis):
    with col:
        badge = "Đạt" if k.status == "Dat" else ("Cảnh báo" if k.status == "Canh bao" else "Chưa đạt")
        st.metric(
            label=f"{k.kpi_id}: {k.title}",
            value=k.current_display,
            delta=f"{k.delta_display} · {badge}",
            delta_color="normal" if k.status == "Dat" else "inverse",
        )
        st.caption(f"Mục tiêu: {k.target_display}")

# --------------------------------------------------------------------------- Architecture & Page Directory Grid
render_section_header("Điều hướng Không gian làm việc (Giai đoạn A — B)", icon="layers")

workspace_pages = [
    (
        "pages/01_Du_doan.py",
        "01 · Dự đoán 1 Review (A1–A4)",
        "search",
        "Nhập review thuần văn bản v1 (+ polarity tùy chọn), chấm Tầng 1->Tầng 2, chỉnh τ₁/τ₂ và xem n-gram + PsyLing giải thích.",
        "Sẵn sàng (`v1` Local + chờ T41)",
        "success",
    ),
    (
        "pages/02_Lo_kiem_duyet.py",
        "02 · Lô & Hàng đợi kiểm duyệt (A1, A6)",
        "sliders",
        "Chấm hàng loạt từ CSV hoặc mẫu `v1_opspam`/`v1_deception` val, xếp hạng hàng đợi vùng xám và ước lượng tố oan.",
        "Sẵn sàng (`TwoTierPipeline` v1)",
        "success",
    ),
    (
        "pages/03_Do_do_test.py",
        "03 · Cổng khóa Test & A5",
        "lock",
        "Kiểm tra toàn vẹn `v1_opspam`/`v1_deception` HASHES.json, checkpoint SHA-256 và khung đối chiếu `so_lieu_chot.json` T6.",
        "Khung A5 sẵn sàng (Khóa trước T6)",
        "info",
    ),
    (
        "pages/04_BI_KPI_va_CLDL.py",
        "04 · Dashboard BI v1: KPI & CLDL (A7)",
        "chart-bar",
        "Theo dõi 6 khía cạnh CLDL V0->V2, AccTEMPO M1, 10 lô giả lập và chấm trực tiếp score_quality + PSI trên lô mới.",
        "Hoạt động (Task 43)",
        "success",
    ),
    (
        "pages/05_Lam_giau_H1.py",
        "05 · Đánh giá Làm giàu H1 (A8)",
        "database",
        "Đối chiếu Raw vs +E1/+E2 và trạng thái 4 cổng kiểm định G1–G4 (chờ kết quả Task 37/38 từ Kiệt & Lên).",
        "Khung chờ T4–T5",
        "warn",
    ),
    (
        "pages/06_Giam_sat.py",
        "06 · Giám sát Drift PSI & Lỗi (Bước 8)",
        "activity",
        "Theo dõi trôi phân phối PSI từng đặc trưng/xác suất theo lô ngày và cảnh báo 4+ chế độ lỗi.",
        "Khung chờ Task 46",
        "warn",
    ),
]

for row_start in (0, 3):
    row_cols = st.columns(3)
    for col, (target_page, title, icon_name, desc, status_text, tone) in zip(
        row_cols, workspace_pages[row_start : row_start + 3]
    ):
        with col:
            pill_cls = f"rg-pill-{tone}"
            st.markdown(
                f'<div class="rg-card">'
                f'<div class="rg-card-title">'
                f'{icon_svg(icon_name, 18, "var(--primary-color, #2563EB)")}<span>{title}</span></div>'
                f'<p class="rg-card-desc">'
                f"{desc}</p>"
                f'<span class="rg-pill {pill_cls}">{status_text}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.page_link(target_page, label=f"Mở {title.split('·')[1].strip()}")

# --------------------------------------------------------------------------- Checkpoint Integrity Table
render_section_header("Xác thực SHA-256 các mô hình nạp phục vụ Demo (Tiêu chí A3)", icon="check-circle")
lock_df = pd.DataFrame(locks)[["component", "scope", "path_rel", "exists", "expected_sha256", "actual_sha256", "status"]]
st.dataframe(lock_df, use_container_width=True, hide_index=True)
