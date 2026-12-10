"""DS317 Group 4 — Executive Gateway & Shared Streamlit Application (ui-ux-pro-max, Task 42 + Task 43 v1)."""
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

from serve_service import verify_a5_final_test_metrics, verify_model_locks  # noqa: E402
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
    layout="wide",
)
inject_design_system()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_locks() -> list[dict]:
    return verify_model_locks()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_a5_summary() -> dict:
    return verify_a5_final_test_metrics()


locks = _cached_locks()
local_locks = [r for r in locks if r["scope"] == "local_ready"]
local_ok = sum(1 for r in local_locks if r["sha_verified"])
a5_info = _cached_a5_summary()
a5_verified = a5_info.get("status") == "VERIFIED"
sys05_test = (
    a5_info.get("doc", {}).get("full_pipeline_3class_v1_opspam_test", {}).get("SYS-05")
    if a5_verified
    else None
)

# --------------------------------------------------------------------------- Sidebar: Trust Signals
with st.sidebar:
    st.markdown(
        f'<div class="rg-sidebar-brand">'
        f'{icon_svg("shield", 20, "var(--primary-color, #2563EB)")}'
        f'<span class="rg-brand-title">DS317 Review Guard</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Workspace: `{ROOT.name}` · Benchmarks: `v1_opspam` & `v1_deception` "
        + ("(`test` chốt A5)" if a5_verified else "(`test` locked)")
    )
    st.markdown(
        f'<span class="rg-pill rg-pill-success" role="status" aria-atomic="true">{icon_svg("lock", 13, PALETTE["success"])} '
        f"Local SHA-256: {local_ok}/{len(local_locks)} hợp lệ</span>",
        unsafe_allow_html=True,
    )
    if a5_verified and sys05_test:
        st.markdown(
            f'<div style="margin-top:8px;"><span class="rg-pill rg-pill-success">'
            f'{icon_svg("check-circle", 13, PALETTE["success"])} '
            f"Test A5: F1 {sys05_test['Macro_F1']:.4f} · FPR {sys05_test['FPR_to_oan']*100:.2f}%</span></div>",
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------- Hero Banner
hero_pills = [
    ("Bản v1 · Chuẩn train-serve 100% (A2)", "info"),
    (f"Checkpoint Local SHA-256: {local_ok}/{len(local_locks)} hợp lệ (A3)", "success" if local_ok == len(local_locks) else "warn"),
    (
        f"Test chốt A5 (SYS-05): F1={sys05_test['Macro_F1']:.4f} · FPR={sys05_test['FPR_to_oan']*100:.2f}% (Khớp 100%)"
        if (a5_verified and sys05_test)
        else "Tuyệt đối không đọc test trước T6",
        "success" if a5_verified else "warn",
    ),
]
render_page_hero(
    title="Hệ thống Kiểm duyệt Review 2 Tầng & BI Giám sát CLDL (Bản v1 — Giai đoạn B)",
    subtitle=(
        "Bảng điều hành Trust & Safety dùng chung chuẩn train-serve (`src.serve.preprocess`), "
        "tích hợp kết quả chấm `test` chính thức 1 lần (`SYS-05: C5-M2_cal`, khớp 100% `so_lieu_chot.json`), "
        "theo dõi 5 KPI `PRE_REGISTRATION v1` (`KPI-03 <= 10%`) và giám sát CLDL theo 5 chiều mới trên `v1_opspam` & `v1_deception`."
    ),
    icon="shield",
    pills=hero_pills,
)

# --------------------------------------------------------------------------- Top KPI Strip (5 cards)
render_section_header("Chỉ số KPI Tổng quan `v1_opspam` (Hiện tại vs Mục tiêu §12.4 / PRE_REGISTRATION)", icon="chart-bar")
kpis = compute_current_kpis(benchmark="v1_opspam")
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
        "Sẵn sàng (`v1` A1–A4)",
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
        "03 · Độ đo Test Chính thức (A5, A8)",
        "lock",
        "Tái tính trực tiếp từ 11 tệp dự đoán test khớp 100% `so_lieu_chot.json`, kiểm SHA-256 và mô phỏng ngưỡng τ₁/τ₂.",
        "Đạt A5 — Khớp 100% (Task 51/52)" if a5_verified else "Khung A5 sẵn sàng (Khóa trước T6)",
        "success" if a5_verified else "info",
    ),
    (
        "pages/04_BI_KPI_va_CLDL.py",
        "04 · Dashboard BI v1: KPI & CLDL 5 Chiều (A7)",
        "chart-bar",
        "5 KPI v1 (`KPI-03 <= 10%`), CLDL `V0->V2`, tải CSV chấm 6 khía cạnh & PSI trước/sau đủ 4 cải thiện của Lên (Task 43 + 48).",
        "Đạt A7 (Task 43 + 48)",
        "success",
    ),
    (
        "pages/05_Lam_giau_H1.py",
        "05 · Làm giàu: Bước 5 & Hướng 1 (A8)",
        "database",
        "D0–D3 trên 6 họ mô hình và 6 cụm C0–C5, trạng thái 4 cổng G1–G4 và đối chứng (`v1`), chọn 1 review xem làm giàu đổi dự đoán ra sao.",
        "Sẵn sàng (Task 53, số val)",
        "success",
    ),
    (
        "pages/06_Giam_sat.py",
        "06 · Giám sát Drift PSI & Lỗi (Bước 8)",
        "activity",
        "Giám sát PSI/JSD/KS theo lô giả lập, khách sạn, lĩnh vực & xác suất `p_AI`/`p_Gia`, 6 chế độ lỗi + cơ chế Retrain.",
        "Đạt Bước 8 (Task 46)",
        "success",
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

# --------------------------------------------------------------------------- Checkpoint Integrity Table & A1-A9 Checklist
render_section_header("Xác thực SHA-256 các mô hình nạp phục vụ Demo (Tiêu chí A3)", icon="check-circle")
lock_df = pd.DataFrame(locks)[["component", "scope", "path_rel", "exists", "expected_sha256", "actual_sha256", "status"]]
st.dataframe(lock_df, use_container_width=True, hide_index=True)

with st.expander("Bảng kiểm Đạt Chuẩn Demo A1–A9 & Kịch bản trình chiếu ≤ 3 phút (Task 52)", expanded=False):
    a1_a9_rows = [
        {"Ma": "A1", "Tieu_chi": "Nhập 1 review (text + polarity) & tải CSV theo lô", "Trang": "Trang 01 & 02", "Thoi_luong": "25s", "Trang_thai": "Đạt"},
        {"Ma": "A2", "Tieu_chi": "Tiền xử lý train=serve 100% (500 dòng pytest)", "Trang": "src.serve.preprocess", "Thoi_luong": "—", "Trang_thai": "Đạt"},
        {"Ma": "A3", "Tieu_chi": "Nạp checkpoint thật có kiểm SHA-256 (05_Model/)", "Trang": "Trang chủ, 01, 02", "Thoi_luong": "10s", "Trang_thai": "Đạt"},
        {"Ma": "A4", "Tieu_chi": "Nhãn, p_AI, p_Gia, hành động, top n-gram & PsyLing", "Trang": "Trang 01", "Thoi_luong": "20s", "Trang_thai": "Đạt"},
        {"Ma": "A5", "Tieu_chi": "Độ đo Test tái tính khớp 100% so_lieu_chot.json + nút hash", "Trang": "Trang 03", "Thoi_luong": "30s", "Trang_thai": "Đạt (54/54)" if a5_verified else "Chờ T6"},
        {"Ma": "A6", "Tieu_chi": "Hàng đợi vùng xám ưu tiên kèm lý do & số tố oan dự kiến", "Trang": "Trang 02", "Thoi_luong": "20s", "Trang_thai": "Đạt"},
        {"Ma": "A7", "Tieu_chi": "BI CLDL 6 khía cạnh + PSI + trước/sau 4 cải thiện Lên", "Trang": "Trang 04", "Thoi_luong": "25s", "Trang_thai": "Đạt (T43+48)"},
        {"Ma": "A8", "Tieu_chi": "Thanh trượt τ₁/τ₂, xuất CSV, Trang Làm giàu (T53) & Giám sát (T46)", "Trang": "Trang 01–06", "Thoi_luong": "15s", "Trang_thai": "Đạt"},
        {"Ma": "A9", "Tieu_chi": "Trọn lượt demo ≤ 3 phút (st.cache_resource/data); video dự phòng T59", "Trang": "Toàn app", "Thoi_luong": "≤ 145s", "Trang_thai": "Đạt"},
    ]
    st.dataframe(pd.DataFrame(a1_a9_rows), use_container_width=True, hide_index=True)
