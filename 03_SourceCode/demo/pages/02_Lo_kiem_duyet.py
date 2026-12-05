"""Trang 02: Chấm Lô & Hàng đợi Kiểm duyệt Ưu tiên (Task 42 A1, A6)."""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SOURCE_CODE = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from serve_service import load_serving_models, score_batch_queue  # noqa: E402
from src.quality.bi_metrics import load_reference_val_sample  # noqa: E402
from ui_theme import (  # noqa: E402
    PALETTE,
    inject_design_system,
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="Lô & Hàng đợi Kiểm duyệt — DS317", page_icon="📦", layout="wide")
inject_design_system()


@st.cache_resource(show_spinner="Đang nạp mô hình phục vụ theo lô...")
def _cached_models(tier2_family: str):
    return load_serving_models(tier2_family)


render_page_hero(
    title="Chấm Lô CSV & Hàng đợi Kiểm duyệt Ưu tiên (A1, A6)",
    subtitle=(
        "Chấm hàng loạt qua `TwoTierPipeline`, điều chỉnh thanh trượt vùng xám `(τ₁, τ₂, margin)` để cân bằng "
        "kích thước hàng đợi kiểm duyệt và ước lượng số ca tố oan."
    ),
    icon="sliders",
    pills=[
        ("Tải CSV lô hoặc mẫu val (không chạm test)", "info"),
        ("Xếp hạng hàng đợi theo mức độ bất định", "warn"),
        ("Xuất CSV báo cáo kiểm duyệt", "success"),
    ],
)

with st.sidebar:
    render_section_header("Tham số Ngưỡng & Mô hình", icon="sliders")
    t2_choice = st.selectbox(
        "Mô hình Tầng 2:",
        options=["lgbm_optuna", "inductive_attr"],
        format_func=lambda k: (
            "PP #2b Hybrid LGBM Optuna#50" if k == "lgbm_optuna" else "PP #6 Inductive Attr-Attn DL"
        ),
    )
    tau1 = st.slider("Ngưỡng τ₁ (AI vs Người)", 0.10, 0.90, 0.50, 0.02)
    margin_t1 = st.slider("Vùng xám T1 (`margin_t1`)", 0.00, 0.25, 0.08, 0.01)
    tau2 = st.slider("Ngưỡng τ₂ (Giả vs Thật)", 0.10, 0.90, 0.50, 0.02)
    margin_t2 = st.slider("Vùng xám T2 (`margin_t2`)", 0.00, 0.25, 0.10, 0.01)

c_src, c_n = st.columns([2, 1])
with c_src:
    batch_source = st.radio(
        "Nguồn lô đầu vào:",
        ["Mẫu khóa từ tập val (an toàn, có nhãn đối chiếu tố oan)", "Tải lên tệp CSV theo lô"],
        horizontal=True,
    )
with c_n:
    n_rows = st.slider("Số dòng lấy từ `val`:", 100, 1000, 300, 50)

batch_df = None
if batch_source == "Tải lên tệp CSV theo lô":
    up = st.file_uploader("Tải tệp CSV chứa cột `text` (tùy chọn `review_title, n_helpful, n_photos`)", type=["csv"])
    if up is not None:
        batch_df = pd.read_csv(up)
else:
    batch_df = load_reference_val_sample(n_rows=int(n_rows), seed=317)

if batch_df is not None and len(batch_df) > 0:
    models = _cached_models(t2_choice)
    res = score_batch_queue(
        batch_df, models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
    )
    s = res["summary"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng kích thước lô", f"{s['total']:,}", delta=f"Fallback text: {s['fallback_count']}")
    k2.metric("Hàng đợi (Vùng xám)", f"{s['queued']:,}", delta=f"{s['queue_rate']:.1%} lô")
    k3.metric("Chặn AI / Chặn Giả", f"{s['block_ai']:,} / {s['block_fake']:,}", delta="Tự động gắn cờ")
    k4.metric("Cho phép đăng", f"{s['allow']:,}", delta=f"{s['allow']/max(s['total'],1):.1%} lô")
    k5.metric(
        "Tố oan thực tế / Ước lượng",
        f"{s['actual_fpr']:.1%}" if s["actual_fpr"] is not None else "Chờ nhãn",
        delta=s["est_fp_note"],
        delta_color="inverse" if (s["actual_fpr"] is not None and s["actual_fpr"] > 0.15) else "normal",
    )

    col_chart, col_tbl = st.columns([0.9, 1.4], gap="large")
    scored_df = res["scored"]

    with col_chart:
        render_section_header("Phân bố quyết định hành động trên lô", icon="chart-bar")
        act_counts = scored_df["action_code"].value_counts().reset_index()
        act_counts.columns = ["Hanh_dong", "So_luong"]
        chart_act = (
            alt.Chart(act_counts)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Hanh_dong:N", title="Mã hành động"),
                y=alt.Y("So_luong:Q", title="Số lượng review"),
                color=alt.Color(
                    "Hanh_dong:N",
                    scale=alt.Scale(
                        domain=["allow", "queue", "block_fake", "block_ai"],
                        range=[PALETTE["success"], PALETTE["accent"], PALETTE["danger"], "#F97316"],
                    ),
                ),
                tooltip=["Hanh_dong", "So_luong"],
            )
            .properties(height=280)
        )
        st.altair_chart(style_altair(chart_act), use_container_width=True)

    with col_tbl:
        render_section_header("Danh sách ưu tiên kiểm duyệt thủ công (Tiêu chí A6)", icon="alert-triangle")
        show_cols = [
            c
            for c in ["review_id", "y_pred", "action_code", "p_ai", "p_gia", "t2_branch", "priority_score", "moderation_reason", "text_preview"]
            if c in res["queue"].columns
        ]
        st.dataframe(res["queue"][show_cols].head(50), use_container_width=True, hide_index=True)

        csv_bytes = scored_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Tải xuống kết quả chấm lô (CSV)",
            data=csv_bytes,
            file_name="ds317_batch_moderation_scored.csv",
            mime="text/csv",
        )
