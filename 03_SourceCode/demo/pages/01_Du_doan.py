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
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="Dự đoán 1 Review — DS317", page_icon="🔍", layout="wide")
inject_design_system()

_THRESH = get_default_thresholds()


@st.cache_resource(show_spinner="Đang nạp & xác thực SHA-256 mô hình v1...")
def _cached_models(tier1_family: str, tier2_family: str):
    return load_serving_models(tier1_family=tier1_family, tier2_family=tier2_family, verify_sha=True)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_locks():
    return verify_model_locks()


@st.cache_data(show_spinner=False)
def _cached_v1_samples():
    return get_v1_sample_reviews()


render_page_hero(
    title="Phân tích & Dự đoán Đơn lẻ 2 Tầng (`v1`, A1–A4)",
    subtitle=(
        "Giao diện `v1` thuần văn bản theo chốt 06/12/2026: chỉ nhận nội dung `text` (+ `polarity` tùy chọn), "
        "loại bỏ hoàn toàn biến rò rỉ (`rating, vp, tiêu đề, sản phẩm`), tiền xử lý thống nhất qua `src.serve.preprocess`."
    ),
    icon="search",
    pills=[
        ("Chuẩn train-serve 100% (`src.serve.preprocess`)", "info"),
        ("Xác thực SHA-256 (`05_Model/`)", "success"),
        ("Ngưỡng OOF Task 35 (τ₁, τ₂ & vùng xám)", "info"),
    ],
)

# --------------------------------------------------------------------------- Controls Sidebar
with st.sidebar:
    render_section_header("Cấu hình Mô hình v1 & Ngưỡng", icon="sliders")
    t1_choice = st.selectbox(
        "Mô hình Tầng 1 (`AI vs Người`):",
        options=["t1_lightgbm_v1", "t1_linear_svc_v1", "t1_nbsvm_v1", "t1_tfidf_lr_v1"],
        format_func=lambda k: {
            "t1_lightgbm_v1": "LightGBM SVD128+Stylometry (Task 24 SOTA)",
            "t1_linear_svc_v1": "Calibrated LinearSVC (Task 24)",
            "t1_nbsvm_v1": "NBSVM (Salminen 2022)",
            "t1_tfidf_lr_v1": "TF-IDF + LR (Task 13 Baseline v1)",
        }[k],
    )
    t2_choice = st.selectbox(
        "Mô hình Tầng 2 (`Thật vs Giả`):",
        options=["auto", "v1_opspam_pp2a_hybrid_svc", "v1_opspam_pp2b_hybrid_lgbm", "v1_tfidf_lr_v1"],
        format_func=lambda k: {
            "auto": "Tự động chọn tốt nhất sẵn có trên đĩa",
            "v1_opspam_pp2a_hybrid_svc": "PP #2a Hybrid Calibrated SVC (Task 32)",
            "v1_opspam_pp2b_hybrid_lgbm": "PP #2b Hybrid LightGBM (Task 32)",
            "v1_tfidf_lr_v1": "TF-IDF + LR (Baseline v1 fallback)",
        }[k],
    )
    tau1 = st.slider("Ngưỡng τ₁ (Tầng 1: AI vs Người)", 0.10, 0.90, float(_THRESH["tau1"]), 0.01)
    margin_t1 = st.slider("Biên vùng xám T1 (`± margin_t1`)", 0.00, 0.20, float(_THRESH["margin_t1"]), 0.01)
    tau2 = st.slider("Ngưỡng τ₂ (Tầng 2: Giả vs Thật)", 0.10, 0.90, float(_THRESH["tau2"]), 0.01)
    margin_t2 = st.slider("Biên vùng xám T2 (`± margin_t2`)", 0.00, 0.20, float(_THRESH["margin_t2"]), 0.01)

    locks = _cached_locks()
    local_rows = [r for r in locks if r["scope"] == "local_ready"]
    local_ok = sum(1 for r in local_rows if r["sha_verified"])
    st.caption(f"Checkpoint local hợp lệ SHA-256: {local_ok}/{len(local_rows)}")
    st.caption("Primary Test chốt (Task 51): `SYS-05 C5(M2_cal)` — `Macro-F1 = 0.92651`, `FPR = 5.06%`.")

# --------------------------------------------------------------------------- Preset Selector from v1 val (A1)
samples = _cached_v1_samples()
if "pred_preset" not in st.session_state or st.session_state["pred_preset"] not in samples:
    st.session_state["pred_preset"] = next(iter(samples))

preset_cols = st.columns([1.8, 1, 1, 1, 1])
with preset_cols[0]:
    st.caption("Nạp nhanh mẫu từ `val` mới (`v1_opspam` / `v1_deception`):")
for col, name in zip(preset_cols[1:], list(samples.keys())):
    with col:
        short = name.split("(")[0].strip()
        if st.button(short, key=f"btn_{name}", use_container_width=True):
            st.session_state["pred_preset"] = name
            st.session_state["a1_text_input"] = str(samples[name]["text"])
            st.session_state["a1_polarity_input"] = samples[name].get("polarity") or "(Không rõ / Bỏ trống)"

sample = samples[st.session_state["pred_preset"]]
if "a1_text_input" not in st.session_state:
    st.session_state["a1_text_input"] = str(sample["text"])
if "a1_polarity_input" not in st.session_state:
    st.session_state["a1_polarity_input"] = sample.get("polarity") or "(Không rõ / Bỏ trống)"

# --------------------------------------------------------------------------- Main 2-Column Workspace
col_in, col_out = st.columns([1.05, 1.25], gap="large")

with col_in:
    render_section_header("1. Nhập Review đầu vào (`v1`, Tiêu chí A1)", icon="sliders")
    with st.form("single_review_form", clear_on_submit=False):
        text_val = st.text_area("Nội dung review (`text`)", key="a1_text_input", height=180)
        pol_opts = ["(Không rõ / Bỏ trống)", "pos", "neg"]
        pol_val = st.selectbox(
            "Cực tính cảm xúc tùy chọn (`polarity`)",
            options=pol_opts,
            key="a1_polarity_input",
            help="Trường thông tin ngữ cảnh theo chuẩn v1 (mô hình thuần văn bản không dùng rating/VP/tiêu đề/sản phẩm).",
        )
        submitted = st.form_submit_button("Phân tích & Chấm điểm 2 Tầng", type="primary", use_container_width=True)

    st.caption(
        f"Mẫu đang nạp: `{sample['review_id']}` · Nguồn `{sample.get('source', 'N/A')}` · "
        f"Lĩnh vực `{sample.get('domain', 'hotel')}` · Nhãn tham chiếu val: `{sample.get('y_3lop_ref', 'N/A')}`"
    )

payload = {
    "review_id": sample["review_id"],
    "text": text_val,
    "polarity": None if pol_val.startswith("(") else pol_val,
}

models = _cached_models(t1_choice, t2_choice)
result = explain_single_review(
    payload, models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
)
pred = result["prediction"]

with col_out:
    render_section_header("2. Kết quả & Quyết định Kiểm duyệt (A3–A4)", icon="shield")

    act_code = str(pred["action_code"])
    verdict_cls = {
        "allow": "rg-verdict-allow",
        "queue": "rg-verdict-queue",
    }.get(act_code, "rg-verdict-block")
    act_vn = {
        "allow": "CHO PHÉP ĐĂNG (Human Authentic)",
        "queue": "CHUYỂN HÀNG ĐỢI KIỂM DUYỆT (Vùng xám)",
        "block_ai": "CHẶN / GẮN CỜ NỘI DUNG AI",
        "block_fake": "CHẶN / GẮN CỜ REVIEW GIẢ",
    }.get(act_code, str(pred["action"]))

    branch_txt = (
        "text_only (`g2_text`)"
        if pred["t2_branch"] == "fallback_text"
        else ("skipped_ai (dừng tại Tầng 1)" if pred["t2_branch"] == "skipped_ai" else str(pred["t2_branch"]))
    )

    st.markdown(
        f'<div class="rg-verdict {verdict_cls}">'
        f'<div style="font-size:0.82rem;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;">'
        f"Hành động đề xuất · T1: {models['tier1_label']} · T2: {models['tier2_label']}</div>"
        f'<div style="font-size:1.28rem;font-weight:700;margin:4px 0;">{act_vn}</div>'
        f'<div style="font-size:0.86rem;">Nhãn 3 lớp: <code>{pred["y_pred"]}</code> · '
        f"Định tuyến T2: <code>{branch_txt}</code> · Số từ sạch: <code>{pred['word_count']}</code> · "
        f"Polarity: <code>{result['polarity_input'] or 'không rõ'}</code></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Xác suất AI (`p_AI`)", f"{pred['p_ai']:.4f}", delta=f"vs τ₁={tau1:.2f}")
    with m2:
        p2_str = f"{pred['p_gia']:.4f}" if pd.notna(pred["p_gia"]) else "N/A"
        d2_str = f"vs τ₂={tau2:.2f}" if pd.notna(pred["p_gia"]) else "Dừng ở T1"
        st.metric("Xác suất Giả (`p_Gia`)", p2_str, delta=d2_str)
    with m3:
        sha_ok = bool(models.get("t1_sha_verified") and models.get("t2_sha_verified"))
        st.metric("Khóa SHA-256 T1/T2", "Hợp lệ" if sha_ok else "Kiểm tra", delta=f"T1: {models['t1_sha256'][:10]}...")

    if result["t1_drivers"]:
        render_section_header("3. Giải thích Tầng 1: Top N-gram tác động đến p_AI", icon="chart-bar")
        drv_df = pd.DataFrame(result["t1_drivers"])
        chart_drv = (
            alt.Chart(drv_df)
            .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
            .encode(
                x=alt.X("contribution:Q", title="Đóng góp log-odds (+ Đẩy về AI | - Đẩy về Người)"),
                y=alt.Y("token:N", sort="-x", title="Từ / Cụm n-gram"),
                color=alt.Color(
                    "direction:N",
                    title="Chiều tác động",
                    scale=alt.Scale(domain=["Đẩy về AI", "Đẩy về Người"], range=[PALETTE["danger"], PALETTE["primary"]]),
                ),
                tooltip=["token", alt.Tooltip("contribution:Q", format="+.4f"), "direction"],
            )
            .properties(height=240)
        )
        st.altair_chart(style_altair(chart_drv), use_container_width=True)

    c_sig, c_sty = st.columns(2)
    with c_sig:
        render_section_header("4a. Đặc trưng Tâm lý-Ngôn ngữ T2 (`text_only`)", icon="database")
        st.dataframe(pd.DataFrame(result["t2_highlights"]), use_container_width=True, hide_index=True)

    with c_sty:
        render_section_header("4b. Đặc trưng Văn phong Thuần Text T1", icon="lock")
        st.dataframe(pd.DataFrame(result["t1_stylometry"][:7]), use_container_width=True, hide_index=True)
        st.caption(
            f"SHA-256 T1=`{models['t1_sha256'][:16]}...` | T2=`{models['t2_sha256'][:16]}...` · "
            "Chống rò rỉ tuyệt đối A2 (`src.serve.preprocess`)."
        )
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
            "Tải báo cáo kết quả dự đoán (CSV — A8)",
            data=single_csv,
            file_name=f"ds317_single_review_{payload['review_id']}.csv",
            mime="text/csv",
        )
