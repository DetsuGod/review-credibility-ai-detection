"""Trang 02: Chấm Lô & Hàng đợi Kiểm duyệt Ưu tiên (Task 42 A1, A6, v1)."""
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

from serve_service import (  # noqa: E402
    get_default_thresholds,
    load_serving_models,
    load_v1_val_sample,
    score_batch_queue,
)
from ui_theme import (  # noqa: E402
    PALETTE,
    inject_design_system,
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="Lô & Hàng đợi Kiểm duyệt — DS317", page_icon="📦", layout="wide")
inject_design_system()

_THRESH = get_default_thresholds()


@st.cache_resource(show_spinner="Đang nạp & xác thực SHA-256 mô hình phục vụ theo lô...")
def _cached_models(tier1_family: str, tier2_family: str):
    return load_serving_models(tier1_family=tier1_family, tier2_family=tier2_family, verify_sha=True)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_val_sample(benchmark: str, n_rows: int) -> pd.DataFrame:
    return load_v1_val_sample(benchmark=benchmark, n_rows=n_rows, seed=317)


render_page_hero(
    title="Chấm Lô CSV & Hàng đợi Kiểm duyệt Ưu tiên (`v1`, A1 & A6)",
    subtitle=(
        "Chấm hàng loạt qua `TwoTierPipeline` thuần văn bản (`v1`), điều chỉnh ngưỡng `(τ₁, τ₂, margin)` "
        "để theo dõi kích thước hàng đợi vùng xám và ước lượng số ca tố oan."
    ),
    icon="sliders",
    pills=[
        ("Mẫu `v1_opspam/val` hoặc `v1_deception/val` (khóa `test`)", "info"),
        ("Xếp hạng hàng đợi theo mức độ bất định", "warn"),
        ("Xuất CSV báo cáo kiểm duyệt", "success"),
    ],
)

with st.sidebar:
    render_section_header("Tham số Ngưỡng & Mô hình v1", icon="sliders")
    t1_choice = st.selectbox(
        "Mô hình Tầng 1:",
        options=["t1_lightgbm_v1", "t1_linear_svc_v1", "t1_nbsvm_v1", "t1_tfidf_lr_v1"],
        format_func=lambda k: {
            "t1_lightgbm_v1": "LightGBM SVD128+Stylometry (SOTA Local)",
            "t1_linear_svc_v1": "Calibrated LinearSVC (Task 24)",
            "t1_nbsvm_v1": "NBSVM (Salminen 2022)",
            "t1_tfidf_lr_v1": "TF-IDF + LR (Baseline v1)",
        }[k],
    )
    t2_choice = st.selectbox(
        "Mô hình Tầng 2:",
        options=["auto", "v1_opspam_pp2a_hybrid_svc", "v1_opspam_pp2b_hybrid_lgbm", "v1_tfidf_lr_v1"],
        format_func=lambda k: {
            "auto": "Tự động chọn tốt nhất trên đĩa",
            "v1_opspam_pp2a_hybrid_svc": "PP #2a Hybrid SVC (Task 32)",
            "v1_opspam_pp2b_hybrid_lgbm": "PP #2b Hybrid LGBM (Task 32)",
            "v1_tfidf_lr_v1": "TF-IDF + LR (Baseline v1)",
        }[k],
    )
    tau1 = st.slider("Ngưỡng τ₁ (AI vs Người)", 0.10, 0.90, float(_THRESH["tau1"]), 0.01)
    margin_t1 = st.slider("Vùng xám T1 (`margin_t1`)", 0.00, 0.25, float(_THRESH["margin_t1"]), 0.01)
    tau2 = st.slider("Ngưỡng τ₂ (Giả vs Thật)", 0.10, 0.90, float(_THRESH["tau2"]), 0.01)
    margin_t2 = st.slider("Vùng xám T2 (`margin_t2`)", 0.00, 0.25, float(_THRESH["margin_t2"]), 0.01)

c_src, c_n = st.columns([2.2, 1])
with c_src:
    batch_source = st.radio(
        "Nguồn lô đầu vào:",
        [
            "Mẫu khóa `v1_opspam/val` (có nhãn đối chiếu tố oan)",
            "Mẫu khóa `v1_deception/val` (đa lĩnh vực hotel/restaurant/doctor)",
            "Tải lên tệp CSV theo lô",
        ],
        horizontal=True,
    )
with c_n:
    n_rows = st.slider("Số dòng lấy từ `val`:", 50, 1000, 300, 50)

batch_df = None
if batch_source == "Tải lên tệp CSV theo lô":
    up = st.file_uploader("Tải tệp CSV chứa cột `text` (tùy chọn `review_id, polarity`)", type=["csv"])
    if up is not None:
        batch_df = pd.read_csv(up)
elif "v1_deception" in batch_source:
    batch_df = _cached_val_sample(benchmark="v1_deception", n_rows=int(n_rows))
else:
    batch_df = _cached_val_sample(benchmark="v1_opspam", n_rows=int(n_rows))

if batch_df is not None and len(batch_df) > 0:
    models = _cached_models(t1_choice, t2_choice)
    res = score_batch_queue(
        batch_df, models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
    )
    s = res["summary"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng kích thước lô", f"{s['total']:,}", delta=f"Nhánh text_only: {s['fallback_count']}")
    k2.metric("Hàng đợi (Vùng xám)", f"{s['queued']:,}", delta=f"{s['queue_rate']:.1%} lô")
    k3.metric("Chặn AI / Chặn Giả", f"{s['block_ai']:,} / {s['block_fake']:,}", delta="Tự động gắn cờ")
    k4.metric("Cho phép đăng", f"{s['allow']:,}", delta=f"{s['allow']/max(s['total'],1):.1%} lô")
    k5.metric(
        "Tố oan thực tế / Ước lượng",
        f"{s['actual_fpr']:.1%}" if s["actual_fpr"] is not None else "Chờ hậu kiểm",
        delta=s["est_fp_note"],
        delta_color="inverse" if (s["actual_fpr"] is not None and s["actual_fpr"] > 0.10) else "normal",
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
            for c in [
                "review_id",
                "y_pred",
                "action_code",
                "p_ai",
                "p_gia",
                "polarity",
                "domain",
                "priority_score",
                "moderation_reason",
                "text_preview",
            ]
            if c in res["queue"].columns
        ]
        st.dataframe(res["queue"][show_cols].head(50), use_container_width=True, hide_index=True)

        csv_bytes = scored_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Tải xuống kết quả chấm lô (CSV)",
            data=csv_bytes,
            file_name="ds317_v1_batch_moderation_scored.csv",
            mime="text/csv",
        )
