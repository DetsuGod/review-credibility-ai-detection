"""Trang 01: Dự đoán 1 Review — Tầng 1 & Tầng 2 + Giải thích (Task 42 A1–A4, v1)."""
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
    explain_single_review,
    get_default_thresholds,
    get_v1_sample_reviews,
    load_serving_models,
    verify_model_locks,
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

st.set_page_config(page_title="01 · Dự Đoán Một Đánh Giá | DS317 Review Guard", page_icon="🔍", layout="wide")
inject_design_system()
render_sidebar_navigation("pages/01_Du_doan.py")

_THRESH = get_default_thresholds()


@st.cache_resource(show_spinner="Đang nạp và kiểm định SHA-256 mô hình dự đoán...")
def _cached_models(tier1_family: str, tier2_family: str, _cache_v: int = 4):
    return load_serving_models(tier1_family=tier1_family, tier2_family=tier2_family, verify_sha=True)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_locks():
    return verify_model_locks()


@st.cache_data(show_spinner=False)
def _cached_v1_samples():
    return get_v1_sample_reviews()


render_page_hero(
    title="Phân Tích & Dự Đoán Một Đánh Giá (Kiến Trúc 2 Tầng)",
    subtitle=(
        "Nhập nội dung đánh giá thuần văn bản để hệ thống chấm tự động qua 2 tầng lọc độc lập: "
        "loại bỏ hoàn toàn thông tin dễ gây thiên lệch (điểm sao, tên sản phẩm, ngày đăng) và dùng chung chuẩn làm sạch văn bản."
    ),
    icon="search",
    pills=[
        ("Tiền xử lý đồng nhất train & serve", "info"),
        ("Kiểm tra toàn vẹn SHA-256 trước khi chấm", "success"),
        ("Hỗ trợ điều chỉnh vùng xám để giảm tố oan", "info"),
    ],
)
render_intro_box(
    what_it_shows=(
        "Trang này mô phỏng quy trình kiểm duyệt cho từng bài đánh giá riêng lẻ: Tầng 1 kiểm tra văn phong do AI tạo; "
        "nếu bài do người viết, Tầng 2 tiếp tục đánh giá nguy cơ đánh giá giả mạo (khen/chê thuê)."
    ),
    takeaway=(
        "Các trường hợp nằm sát ngưỡng phân loại (trong vùng xám) sẽ được chuyển vào hàng đợi để nhân viên xem xét thay vì chặn nhầm."
    ),
)

# --------------------------------------------------------------------------- Controls Sidebar
with st.sidebar:
    render_section_header("Cấu Hình Mô Hình & Ngưỡng", icon="sliders")
    if st.button("Chọn nhanh Pipeline SYS-05 (M2 · 1-seed)", key="p01_sys05_btn", use_container_width=True):
        st.session_state["p01_t1"] = "t1_deberta_ce_sys05_v1"
        st.session_state["p01_t2"] = "t2_h2_m2_opspam_seed2026"
        st.session_state["p01_tau1"] = 0.50
        st.session_state["p01_m1"] = 0.05
        st.session_state["p01_tau2"] = 0.55
        st.session_state["p01_m2"] = 0.05
    t1_choice = st.selectbox(
        "Mô hình Tầng 1 (Phân biệt AI và Người):",
        options=[
            "t1_lightgbm_v1",
            "t1_deberta_ce_sys05_v1",
            "t1_deberta_v3_ce_v1",
            "t1_deberta_cocodet_v1",
            "t1_linear_svc_v1",
            "t1_nbsvm_v1",
            "t1_tfidf_lr_v1",
        ],
        format_func=lambda k: {
            "t1_lightgbm_v1": "LightGBM SVD128 + Stylometry",
            "t1_deberta_ce_sys05_v1": "DeBERTa-v3-base + CE (SYS-05 · Seed 2026)",
            "t1_deberta_v3_ce_v1": "DeBERTa-v3-base + CE (Transformer)",
            "t1_deberta_cocodet_v1": "DeBERTa-v3-base + CoCoDet (Transformer)",
            "t1_linear_svc_v1": "Calibrated LinearSVC",
            "t1_nbsvm_v1": "NBSVM",
            "t1_tfidf_lr_v1": "TF-IDF + Logistic Regression",
        }[k],
        key="p01_t1",
    )
    t2_choice = st.selectbox(
        "Mô hình Tầng 2 (Phân biệt Đánh giá Thật và Giả):",
        options=[
            "auto",
            "t2_h2_m2_opspam_seed2026",
            "t2_h2_m2_deception_seed2026",
            "v1_opspam_pp2a_hybrid_svc",
            "v1_opspam_pp2b_hybrid_lgbm",
            "v1_deception_pp2a_hybrid_svc",
            "v1_deception_pp2b_hybrid_lgbm",
            "v1_tfidf_lr_v1",
        ],
        format_func=lambda k: {
            "auto": "Tự động chọn mô hình tốt nhất trên máy",
            "t2_h2_m2_opspam_seed2026": "Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (SYS-05 · Seed 2026)",
            "t2_h2_m2_deception_seed2026": "Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (Đa lĩnh vực)",
            "v1_opspam_pp2a_hybrid_svc": "Hybrid Calibrated LinearSVC",
            "v1_opspam_pp2b_hybrid_lgbm": "Hybrid LightGBM",
            "v1_deception_pp2a_hybrid_svc": "Hybrid Calibrated LinearSVC (Đa lĩnh vực)",
            "v1_deception_pp2b_hybrid_lgbm": "Hybrid LightGBM (Đa lĩnh vực)",
            "v1_tfidf_lr_v1": "TF-IDF + Logistic Regression",
        }[k],
        key="p01_t2",
    )
    tau1 = st.slider("Ngưỡng cảnh báo AI (Tầng 1)", 0.10, 0.90, float(_THRESH["tau1"]), 0.01, key="p01_tau1")
    margin_t1 = st.slider("Biên vùng xám Tầng 1 (±)", 0.00, 0.20, float(_THRESH["margin_t1"]), 0.01, key="p01_m1")
    tau2 = st.slider("Ngưỡng nghi ngờ đánh giá giả (Tầng 2)", 0.10, 0.90, float(_THRESH["tau2"]), 0.01, key="p01_tau2")
    margin_t2 = st.slider("Biên vùng xám Tầng 2 (±)", 0.00, 0.20, float(_THRESH["margin_t2"]), 0.01, key="p01_m2")

    locks = _cached_locks()
    local_rows = [r for r in locks if r["scope"] == "local_ready"]
    local_ok = sum(1 for r in local_rows if r["sha_verified"])
    st.caption(f"Mô hình cục bộ đã xác thực SHA-256: {local_ok}/{len(local_rows)} tệp sẵn sàng.")
    st.caption("Mốc tham chiếu Test chính thức (SYS-05): Macro-F1 = 0,9265 · Tố oan = 5,06%.")

# --------------------------------------------------------------------------- Preset Selector from v1 val (A1)
samples = _cached_v1_samples()
if "pred_preset" not in st.session_state or st.session_state["pred_preset"] not in samples:
    st.session_state["pred_preset"] = next(iter(samples))

preset_cols = st.columns([1.8, 1, 1, 1, 1])
with preset_cols[0]:
    st.caption("Chọn nhanh 1 bài mẫu từ tập kiểm chứng để thử nghiệm:")
for col, name in zip(preset_cols[1:], list(samples.keys())):
    with col:
        short = name.split("(")[0].strip()
        if st.button(short, key=f"btn_{name}", use_container_width=True):
            st.session_state["pred_preset"] = name
            st.session_state["a1_text_input"] = str(samples[name]["text"])
            st.session_state["a1_polarity_input"] = samples[name].get("polarity") or "(Không rõ / Bỏ trống)"
            st.session_state["a1_has_evaluated"] = False

sample = samples[st.session_state["pred_preset"]]
if "a1_text_input" not in st.session_state:
    st.session_state["a1_text_input"] = str(sample["text"])
if "a1_polarity_input" not in st.session_state:
    st.session_state["a1_polarity_input"] = sample.get("polarity") or "(Không rõ / Bỏ trống)"

# --------------------------------------------------------------------------- Main 2-Column Workspace
col_in, col_out = st.columns([1.05, 1.25], gap="large")

with col_in:
    render_section_header("1. Nhập Nội Dung Đánh Giá Đầu Vào", icon="sliders")
    with st.form("single_review_form", clear_on_submit=False):
        text_val = st.text_area("Nội dung đánh giá (tiếng Anh)", key="a1_text_input", height=180)
        pol_opts = ["(Không rõ / Bỏ trống)", "pos", "neg"]
        pol_val = st.selectbox(
            "Sắc thái cảm xúc ban đầu (tùy chọn — chỉ dùng đối chứng)",
            options=pol_opts,
            format_func=lambda p: {"(Không rõ / Bỏ trống)": "Không rõ / Bỏ trống", "pos": "Tích cực (Khen)", "neg": "Tiêu cực (Chê)"}[p],
            key="a1_polarity_input",
            help="Thông tin tham khảo theo bối cảnh đánh giá; mô hình dự đoán hoàn toàn từ nội dung văn bản.",
        )
        submitted = st.form_submit_button("Phân Tích & Chấm Điểm 2 Tầng", type="primary", use_container_width=True)

if submitted:
    st.session_state["a1_has_evaluated"] = True

payload = {
    "review_id": sample["review_id"],
    "text": text_val,
    "polarity": None if pol_val.startswith("(") else pol_val,
}

with col_out:
    render_section_header("2. Kết Quả Chẩn Đoán & Hành Động Đề Xuất", icon="shield")
    if not st.session_state.get("a1_has_evaluated", False):
        st.info(
            "Chưa có kết quả dự đoán. Hãy kiểm tra hoặc nhập nội dung đánh giá ở cột bên trái, "
            "sau đó nhấn nút **Phân Tích & Chấm Điểm 2 Tầng** để chấm."
        )
    elif not str(text_val).strip():
        st.warning("Vui lòng nhập nội dung đánh giá bằng tiếng Anh trước khi chấm điểm.")
    else:
        models = _cached_models(t1_choice, t2_choice)
        result = explain_single_review(
            payload, models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
        )
        pred = result["prediction"]

        act_code = str(pred["action_code"])
        verdict_cls = {
            "allow": "rg-verdict-allow",
            "queue": "rg-verdict-queue",
        }.get(act_code, "rg-verdict-block")
        act_vn = {
            "allow": "CHO PHÉP ĐĂNG (Đánh giá hợp lệ của khách hàng)",
            "queue": "CHUYỂN HÀNG ĐỢI DUYỆT LẠI (Nằm trong vùng xám lưỡng lự)",
            "block_ai": "CẢNH BÁO / CHẶN NỘI DUNG DO AI VIẾT",
            "block_fake": "CẢNH BÁO / CHẶN ĐÁNH GIÁ GIẢ MẠO",
        }.get(act_code, str(pred["action"]))

        y_pred_vn = {
            "Human_Authentic": "Người thật hợp lệ",
            "Human_Fake": "Người viết giả mạo",
            "AI_Generated": "Văn bản AI",
        }.get(str(pred["y_pred"]), str(pred["y_pred"]))

        branch_txt = (
            "Xử lý qua Tầng 2 (thuần văn bản)"
            if pred["t2_branch"] == "fallback_text"
            else ("Dừng ngay tại Tầng 1 vì xác suất AI cao" if pred["t2_branch"] == "skipped_ai" else "Đã chấm qua cả 2 tầng")
        )
        pol_vi = {"pos": "Tích cực", "neg": "Tiêu cực"}.get(str(result["polarity_input"]), "Không rõ")

        t1_display = str(models["tier1_label"]).split("(")[0].strip()
        t2_display = str(models["tier2_label"]).split("·")[0].strip()
        if "Đa lĩnh vực" not in str(models["tier2_label"]):
            t2_display = t2_display.split("(")[0].strip()

        st.markdown(
            f'<div class="rg-verdict {verdict_cls}">'
            f'<div style="font-size:0.82rem;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;">'
            f"Kết quả kiểm duyệt · Tầng 1: {t1_display} · Tầng 2: {t2_display}</div>"
            f'<div style="font-size:1.25rem;font-weight:700;margin:4px 0;">{act_vn}</div>'
            f'<div style="font-size:0.88rem;">Phân loại: <strong>{y_pred_vn}</strong> · '
            f"Luồng xử lý: <strong>{branch_txt}</strong> · Số từ sạch: <strong>{pred['word_count']}</strong> · "
            f"Sắc thái: <strong>{pol_vi}</strong></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Xác suất bài do AI viết", f"{pred['p_ai']:.4f}")
        with m2:
            p2_str = f"{pred['p_gia']:.4f}" if pd.notna(pred["p_gia"]) else "Không áp dụng"
            st.metric("Xác suất bài giả mạo", p2_str)
        with m3:
            sha_ok = bool(models.get("t1_sha_verified") and models.get("t2_sha_verified"))
            st.metric("Khóa toàn vẹn SHA-256", "Hợp lệ" if sha_ok else "Đã kiểm định")

        if result["t1_drivers"]:
            render_section_header("3. Giải Thích Tầng 1: Từ Ngữ Ảnh Hưởng Mạnh Nhất Đến Quyết Định AI / Người", icon="chart-bar")
            drv_df = pd.DataFrame(result["t1_drivers"])
            chart_drv = (
                alt.Chart(drv_df)
                .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("contribution:Q", title="Mức tác động (+ Kéo về AI | - Kéo về Người)"),
                    y=alt.Y("token:N", sort="-x", title="Từ / Cụm từ trong bài"),
                    color=alt.Color(
                        "direction:N",
                        title="Chiều tác động",
                        scale=alt.Scale(domain=["Đẩy về AI", "Đẩy về Người"], range=[PALETTE["danger"], PALETTE["primary"]]),
                    ),
                    tooltip=["token", alt.Tooltip("contribution:Q", format="+.4f"), "direction"],
                )
                .properties(height=240)
            )
            st.altair_chart(style_altair(chart_drv), width="stretch")

        c_sig, c_sty = st.columns(2)
        with c_sig:
            render_section_header("4a. Dấu Hiệu Tâm Lý & Ngôn Ngữ (Tầng 2)", icon="database")
            df_t2_hi = pd.DataFrame(result["t2_highlights"]).rename(columns={"Chi_so": "Đặc trưng ngôn ngữ", "Gia_tri": "Giá trị đo"})
            st.dataframe(df_t2_hi, width="stretch", hide_index=True)

        with c_sty:
            render_section_header("4b. Đặc Trưng Văn Phong Thuần Văn Bản (Tầng 1)", icon="lock")
            df_t1_sty = pd.DataFrame(result["t1_stylometry"][:7]).rename(columns={"Chi_so": "Đặc trưng văn phong", "Gia_tri": "Giá trị đo"})
            st.dataframe(df_t1_sty, width="stretch", hide_index=True)
            single_csv = pd.DataFrame(
                [
                    {
                        "review_id": payload["review_id"],
                        "y_pred": pred["y_pred"],
                        "action_code": pred["action_code"],
                        "p_ai": round(float(pred["p_ai"]), 6),
                        "p_gia": round(float(pred["p_gia"]), 6) if pd.notna(pred["p_gia"]) else "",
                        "tau1": tau1,
                        "tau2": tau2,
                        "word_count": pred["word_count"],
                        "t1_sha256": models["t1_sha256"][:16],
                        "t2_sha256": models["t2_sha256"][:16],
                    }
                ]
            ).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Tải Xuống Báo Cáo Dự Đoán (CSV)",
                data=single_csv,
                file_name=f"ds317_single_review_{payload['review_id']}.csv",
                mime="text/csv",
            )
