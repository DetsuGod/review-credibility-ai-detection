"""Trang 01: Dự đoán 1 Review — Tầng 1 & Tầng 2 + Giải thích (Task 42 A1–A4)."""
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
    SAMPLE_REVIEWS,
    explain_single_review,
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


@st.cache_resource(show_spinner="Đang nạp mô hình khóa SHA-256...")
def _cached_models(tier2_family: str):
    return load_serving_models(tier2_family)


render_page_hero(
    title="Phân tích & Dự đoán Đơn lẻ 2 Tầng (A1–A4)",
    subtitle=(
        "Áp dụng đúng `src.serve.preprocess` (loại bỏ `vp, rating, product_id, category_raw, review_date` chống rò rỉ), "
        "tự động fallback sang nhánh `text_only` khi thiếu metadata và giải thích lý do ở cả hai tầng."
    ),
    icon="search",
    pills=[
        ("Tiền xử lý chuẩn train-serve", "info"),
        ("Checkpoint khóa SHA-256", "success"),
        ("Tùy chỉnh ngưỡng τ₁, τ₂ & vùng xám", "info"),
    ],
)

# --------------------------------------------------------------------------- Controls Sidebar
with st.sidebar:
    render_section_header("Cấu hình mô hình & Ngưỡng (A8)", icon="sliders")
    t2_choice = st.selectbox(
        "Mô hình Tầng 2 (`Thật vs Giả`):",
        options=["lgbm_optuna", "inductive_attr"],
        format_func=lambda k: (
            "PP #2b Hybrid LGBM Optuna#50" if k == "lgbm_optuna" else "PP #6 Inductive Attr-Attn DL (Top-1)"
        ),
    )
    tau1 = st.slider("Ngưỡng τ₁ (Tầng 1: AI vs Người)", 0.10, 0.90, 0.50, 0.02)
    margin_t1 = st.slider("Biên vùng xám T1 (`± margin_t1`)", 0.00, 0.20, 0.05, 0.01)
    tau2 = st.slider("Ngưỡng τ₂ (Tầng 2: Giả vs Thật)", 0.10, 0.90, 0.50, 0.02)
    margin_t2 = st.slider("Biên vùng xám T2 (`± margin_t2`)", 0.00, 0.20, 0.08, 0.01)

    locks = verify_model_locks()
    all_ok = all(r["sha_verified"] for r in locks)
    st.caption(f"Khóa checkpoint SHA-256: {'Hợp lệ 5/5' if all_ok else 'Kiểm tra bảng lock'}")

# --------------------------------------------------------------------------- Preset Selector (A1)
if "pred_preset" not in st.session_state:
    st.session_state["pred_preset"] = next(iter(SAMPLE_REVIEWS))

preset_cols = st.columns([2, 1, 1, 1, 1])
with preset_cols[0]:
    st.caption("Nạp nhanh mẫu kiểm thử đại diện:")
for col, name in zip(preset_cols[1:], list(SAMPLE_REVIEWS.keys())):
    with col:
        short = name.split("(")[0].strip()
        if st.button(short, key=f"btn_{short}", use_container_width=True):
            st.session_state["pred_preset"] = name

sample = SAMPLE_REVIEWS[st.session_state["pred_preset"]]

# --------------------------------------------------------------------------- Main 2-Column Workspace
col_in, col_out = st.columns([1.05, 1.25], gap="large")

with col_in:
    render_section_header("1. Nhập thông tin Review (Tiêu chí A1)", icon="sliders")
    with st.form("single_review_form", clear_on_submit=False):
        text_val = st.text_area("Nội dung review (`text`)", value=str(sample["text"]), height=140)
        title_val = st.text_input("Tiêu đề review (`review_title`)", value=str(sample.get("review_title") or ""))

        c1, c2, c3 = st.columns(3)
        with c1:
            rating_val = st.selectbox("Số sao (`rating`)", [5, 4, 3, 2, 1], index=0)
            vp_val = st.selectbox("Verified Purchase (`vp`)", ["(Trống / Không dùng)", "Y", "N"], index=2 if sample.get("vp") == "N" else 0)
        with c2:
            helpful_raw = "" if pd.isna(sample.get("n_helpful")) else str(int(sample["n_helpful"]))
            helpful_val = st.text_input("Lượt hữu ích (`n_helpful`)", value=helpful_raw, help="Để trống để thử fallback text_only")
            photos_raw = "" if pd.isna(sample.get("n_photos")) else str(int(sample["n_photos"]))
            photos_val = st.text_input("Số ảnh (`n_photos`)", value=photos_raw)
        with c3:
            prod_val = st.text_input("Mã sản phẩm (`product_id`)", value=str(sample.get("product_id") or ""))
            cat_val = st.text_input("Danh mục (`category_raw`)", value=str(sample.get("category_raw") or ""))

        submitted = st.form_submit_button("Phân tích & Chấm điểm 2 Tầng", type="primary", use_container_width=True)

payload = {
    "review_id": sample["review_id"],
    "text": text_val,
    "review_title": title_val if title_val.strip() else None,
    "rating": rating_val,
    "vp": None if vp_val.startswith("(") else vp_val,
    "n_helpful": float(helpful_val) if helpful_val.strip() else None,
    "n_photos": float(photos_val) if photos_val.strip() else None,
    "product_id": prod_val if prod_val.strip() else None,
    "category_raw": cat_val if cat_val.strip() else None,
}

models = _cached_models(t2_choice)
result = explain_single_review(
    payload, models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
)
pred = result["prediction"]

with col_out:
    render_section_header("2. Kết quả & Quyết định Kiểm duyệt (A4)", icon="shield")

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
        "text_meta (có metadata S1)"
        if pred["t2_branch"] == "meta"
        else ("fallback_text (thiếu metadata -> nhánh thuần văn bản)" if pred["t2_branch"] == "fallback_text" else "skipped_ai (dừng tại Tầng 1)")
    )

    st.markdown(
        f'<div class="rg-verdict {verdict_cls}">'
        f'<div style="font-size:0.82rem;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;">'
        f"Hành động đề xuất · {models['tier2_label']}</div>"
        f'<div style="font-size:1.28rem;font-weight:700;margin:4px 0;">{act_vn}</div>'
        f'<div style="font-size:0.86rem;">Nhãn 3 lớp: <code>{pred["y_pred"]}</code> · '
        f"Định tuyến T2: <code>{branch_txt}</code> · Số từ sạch: <code>{pred['word_count']}</code></div>"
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
        st.metric("Biến rò đã loại bỏ", f"{len(result['stripped_leak_cols'])} cột", delta="A2 Clean")

    if result["t1_drivers"]:
        render_section_header("3. Giải thích Tầng 1: Top N-gram ảnh hưởng đến p_AI", icon="chart-bar")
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
            .properties(height=250)
        )
        st.altair_chart(style_altair(chart_drv), use_container_width=True)

    c_sig, c_meta = st.columns([1.25, 0.95])
    with c_sig:
        render_section_header("4. Đặc trưng tâm lý-ngôn ngữ & Metadata T2", icon="database")
        st.dataframe(pd.DataFrame(result["t2_highlights"]), use_container_width=True, hide_index=True)

    with c_meta:
        render_section_header("Trạng thái Tiền xử lý & Attention", icon="lock")
        if result["branch_weights"] is not None:
            bw_df = pd.DataFrame(
                [{"Nhanh": k, "Trong_so": v} for k, v in result["branch_weights"].items()]
            )
            chart_bw = (
                alt.Chart(bw_df)
                .mark_bar(color=PALETTE["primary"], cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Nhanh:N", title="Nhánh PP #6"),
                    y=alt.Y("Trong_so:Q", title="Trọng số chú ý", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["Nhanh", alt.Tooltip("Trong_so:Q", format=".3f")],
                )
                .properties(height=180)
            )
            st.altair_chart(style_altair(chart_bw), use_container_width=True)
        st.caption(
            f"Đã loại bỏ tuyệt đối `{result['stripped_leak_cols'] or ['(Không có cột cấm)']}` khỏi đầu vào mô hình."
        )
