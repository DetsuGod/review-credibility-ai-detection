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
    render_intro_box,
    render_page_hero,
    render_section_header,
    render_sidebar_navigation,
    style_altair,
)

st.set_page_config(page_title="02 · Lô Kiểm Duyệt & Hàng Đợi | DS317 Review Guard", page_icon="📦", layout="wide")
inject_design_system()
render_sidebar_navigation("pages/02_Lo_kiem_duyet.py")

_THRESH = get_default_thresholds()


@st.cache_resource(show_spinner="Đang nạp và xác thực SHA-256 mô hình chấm theo lô...")
def _cached_models(tier1_family: str, tier2_family: str, _cache_v: int = 4):
    return load_serving_models(tier1_family=tier1_family, tier2_family=tier2_family, verify_sha=True)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_val_sample(benchmark: str, n_rows: int) -> pd.DataFrame:
    return load_v1_val_sample(benchmark=benchmark, n_rows=n_rows, seed=317)


render_page_hero(
    title="Chấm Điểm Theo Lô & Hàng Đợi Kiểm Duyệt Ưu Tiên",
    subtitle=(
        "Phân loại tự động hàng trăm bài đánh giá cùng lúc từ tệp CSV hoặc dữ liệu kiểm chứng, "
        "tự động tách các bài nằm ở vùng xám lưỡng lự vào hàng đợi kiểm duyệt và ước lượng tỷ lệ tố oan."
    ),
    icon="sliders",
    pills=[
        ("Dữ liệu kiểm chứng chuẩn (không mở Test)", "info"),
        ("Tự động xếp hạng mức độ cần duyệt trước", "warn"),
        ("Hỗ trợ xuất báo cáo kết quả CSV", "success"),
    ],
)
render_intro_box(
    what_it_shows=(
        "Trang này giúp kiểm duyệt viên xử lý hàng loạt bài viết cùng lúc thay vì kiểm tra từng bài. "
        "Những bài có độ tin cậy cao sẽ được hệ thống xử lý tự động; chỉ những ca mấp mé ngưỡng quyết định mới xếp vào danh sách chờ người duyệt."
    ),
    takeaway="Hãy thử kéo thanh trượt Biên vùng xám bên trái để thấy sự đánh đổi trực tiếp giữa khối lượng hàng đợi và tỷ lệ tố oan khách thật.",
)

with st.sidebar:
    render_section_header("Tham Số Mô Hình & Ngưỡng", icon="sliders")
    t1_choice = st.selectbox(
        "Mô hình Tầng 1 (Phát hiện AI):",
        options=[
            "t1_lightgbm_v1",
            "t1_deberta_v3_ce_v1",
            "t1_deberta_cocodet_v1",
            "t1_linear_svc_v1",
            "t1_nbsvm_v1",
            "t1_tfidf_lr_v1",
        ],
        format_func=lambda k: {
            "t1_lightgbm_v1": "LightGBM Kết hợp Stylometry (Nhanh trên máy)",
            "t1_deberta_v3_ce_v1": "DeBERTa-v3-base + CE (Transformer)",
            "t1_deberta_cocodet_v1": "DeBERTa-v3-base + CoCoDet (Transformer)",
            "t1_linear_svc_v1": "LinearSVC Hiệu chuẩn",
            "t1_nbsvm_v1": "NBSVM (Salminen 2022)",
            "t1_tfidf_lr_v1": "TF-IDF + Logistic Regression (Cơ bản)",
        }[k],
    )
    t2_choice = st.selectbox(
        "Mô hình Tầng 2 (Phát hiện Giả mạo):",
        options=[
            "auto",
            "v1_opspam_pp2a_hybrid_svc",
            "v1_opspam_pp2b_hybrid_lgbm",
            "v1_deception_pp2a_hybrid_svc",
            "v1_deception_pp2b_hybrid_lgbm",
            "v1_tfidf_lr_v1",
        ],
        format_func=lambda k: {
            "auto": "Tự động chọn tốt nhất sẵn có trên máy",
            "v1_opspam_pp2a_hybrid_svc": "Hybrid SVC · Khách sạn (OpSpam)",
            "v1_opspam_pp2b_hybrid_lgbm": "Hybrid LightGBM · Khách sạn (OpSpam)",
            "v1_deception_pp2a_hybrid_svc": "Hybrid SVC · Đa lĩnh vực (Deception)",
            "v1_deception_pp2b_hybrid_lgbm": "Hybrid LightGBM · Đa lĩnh vực (Deception)",
            "v1_tfidf_lr_v1": "TF-IDF + Logistic Regression (Cơ bản dự phòng)",
        }[k],
    )
    tau1 = st.slider("Ngưỡng cảnh báo AI (Tầng 1)", 0.10, 0.90, float(_THRESH["tau1"]), 0.01)
    margin_t1 = st.slider("Biên vùng xám Tầng 1 (±)", 0.00, 0.25, float(_THRESH["margin_t1"]), 0.01)
    tau2 = st.slider("Ngưỡng nghi ngờ Giả (Tầng 2)", 0.10, 0.90, float(_THRESH["tau2"]), 0.01)
    margin_t2 = st.slider("Biên vùng xám Tầng 2 (±)", 0.00, 0.25, float(_THRESH["margin_t2"]), 0.01)

c_src, c_n = st.columns([2.2, 1])
with c_src:
    batch_source = st.radio(
        "Chọn nguồn dữ liệu để chấm lô:",
        [
            "Mẫu kiểm chứng Khách sạn OpSpam (có nhãn đối chiếu)",
            "Mẫu kiểm chứng Đa lĩnh vực Deception (Khách sạn / Nhà hàng / Bác sĩ)",
            "Tải lên tệp CSV của bạn",
        ],
        horizontal=True,
    )
with c_n:
    n_rows = st.slider("Số lượng bài lấy mẫu:", 50, 1000, 300, 50)

batch_df = None
if batch_source == "Tải lên tệp CSV của bạn":
    up = st.file_uploader("Tải lên tệp CSV có cột nội dung text (tùy chọn review_id, polarity)", type=["csv"])
    if up is not None:
        batch_df = pd.read_csv(up)
elif "Deception" in batch_source:
    batch_df = _cached_val_sample(benchmark="v1_deception", n_rows=int(n_rows))
else:
    batch_df = _cached_val_sample(benchmark="v1_opspam", n_rows=int(n_rows))

if batch_df is not None and len(batch_df) > 0:
    if t1_choice.startswith("t1_deberta"):
        st.info(
            "Đang dùng mô hình Transformer DeBERTa-v3 trên CPU để chấm theo lô — thời gian xử lý sẽ lâu hơn LightGBM "
            "(khoảng vài chục giây tùy số lượng bài)."
        )
    models = _cached_models(t1_choice, t2_choice)
    t1_disp = str(models["tier1_label"]).split("(")[0].strip()
    t2_disp = str(models["tier2_label"]).split("·")[0].strip()
    t1_ckpt = str(models.get("t1_checkpoint", ""))
    t2_ckpt = str(models.get("t2_checkpoint", ""))
    t1_seed = models.get("t1_seed", 317)
    t2_seed = models.get("t2_seed", 317)
    with st.sidebar:
        st.caption(f"Checkpoint đang chạy · T1: {t1_ckpt} (Seed {t1_seed}) · T2: {t2_ckpt} (Seed {t2_seed})")
    st.caption(
        f"Mô hình & Checkpoint đang chạy trực tiếp: "
        f"Tầng 1: {t1_disp} ({t1_ckpt}, Seed {t1_seed}) · "
        f"Tầng 2: {t2_disp} ({t2_ckpt}, Seed {t2_seed}) · "
        f"Seed lấy mẫu kiểm chứng: 317"
    )
    res = score_batch_queue(
        batch_df, models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
    )
    s = res["summary"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng số bài trong lô", f"{s['total']:,}", delta=f"Tầng 2 thuần text: {s['fallback_count']} bài")
    k2.metric("Chờ duyệt lại (Vùng xám)", f"{s['queued']:,}", delta=f"Chiếm {s['queue_rate']:.1%} tổng lô")
    k3.metric("Chặn AI / Chặn Giả", f"{s['block_ai']:,} / {s['block_fake']:,}", delta="Tự động gắn cờ")
    k4.metric("Cho phép đăng ngay", f"{s['allow']:,}", delta=f"Chiếm {s['allow']/max(s['total'],1):.1%} tổng lô")
    k5.metric(
        "Tỷ lệ tố oan thực / dự kiến",
        f"{s['actual_fpr']:.1%}" if s["actual_fpr"] is not None else "Chờ hậu kiểm",
        delta=s["est_fp_note"],
        delta_color="inverse" if (s["actual_fpr"] is not None and s["actual_fpr"] > 0.10) else "normal",
    )

    col_chart, col_tbl = st.columns([0.9, 1.4], gap="large")
    scored_df = res["scored"]
    act_labels = {
        "allow": "Cho phép đăng",
        "queue": "Chờ duyệt (Vùng xám)",
        "block_fake": "Chặn đánh giá giả",
        "block_ai": "Chặn nội dung AI",
    }

    with col_chart:
        render_section_header("Phân Bố Quyết Định Xử Lý Trên Toàn Lô", icon="chart-bar")
        act_counts = scored_df["action_code"].value_counts().reset_index()
        act_counts.columns = ["Ma_hanh_dong", "So_luong"]
        act_counts["Hanh_dong"] = act_counts["Ma_hanh_dong"].map(act_labels).fillna(act_counts["Ma_hanh_dong"])
        chart_act = (
            alt.Chart(act_counts)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Hanh_dong:N", title="Nhóm quyết định", axis=alt.Axis(labelAngle=-15)),
                y=alt.Y("So_luong:Q", title="Số lượng đánh giá"),
                color=alt.Color(
                    "Hanh_dong:N",
                    title="Quyết định",
                    scale=alt.Scale(
                        domain=["Cho phép đăng", "Chờ duyệt (Vùng xám)", "Chặn đánh giá giả", "Chặn nội dung AI"],
                        range=[PALETTE["success"], PALETTE["accent"], PALETTE["danger"], "#F97316"],
                    ),
                ),
                tooltip=["Hanh_dong", "So_luong"],
            )
            .properties(height=280)
        )
        st.altair_chart(style_altair(chart_act), width="stretch")

    with col_tbl:
        render_section_header("Danh Sách Hàng Đợi Ưu Tiên Kiểm Duyệt Thủ Công", icon="alert-triangle")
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
        q_view = res["queue"][show_cols].head(50).copy()
        if "action_code" in q_view.columns:
            q_view["action_code"] = q_view["action_code"].map(act_labels).fillna(q_view["action_code"])
        if "y_pred" in q_view.columns:
            q_view["y_pred"] = q_view["y_pred"].map(
                {"Human_Authentic": "Khách thật", "Human_Fake": "Giả mạo", "AI_Generated": "Do AI viết"}
            ).fillna(q_view["y_pred"])
        q_view = q_view.rename(
            columns={
                "review_id": "Mã đánh giá",
                "y_pred": "Dự đoán",
                "action_code": "Quyết định",
                "p_ai": "Xác suất AI",
                "p_gia": "Xác suất Giả",
                "polarity": "Cảm xúc",
                "domain": "Lĩnh vực",
                "priority_score": "Độ ưu tiên",
                "moderation_reason": "Lý do phân loại",
                "text_preview": "Trích đoạn nội dung",
            }
        )
        st.dataframe(q_view.round(4), width="stretch", hide_index=True)

        csv_bytes = scored_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Tải Xuống Kết Quả Chấm Điểm Toàn Lô (CSV)",
            data=csv_bytes,
            file_name="ds317_v1_batch_moderation_scored.csv",
            mime="text/csv",
        )
