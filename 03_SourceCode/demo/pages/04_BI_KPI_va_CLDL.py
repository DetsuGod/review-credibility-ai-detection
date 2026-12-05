"""Trang 04: Dashboard BI v1 — Thẻ KPI & Giám sát CLDL (Task 43, ui-ux-pro-max)."""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

SOURCE_CODE = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from src.quality.bi_metrics import (  # noqa: E402
    DIMENSIONS,
    compute_current_kpis,
    evaluate_live_batch,
    load_cldl_reference_bundle,
    load_kpi_definitions,
    load_reference_val_sample,
    olap_rollup_non_additive,
)
from ui_theme import (  # noqa: E402
    PALETTE,
    icon_svg,
    inject_design_system,
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="BI KPI & CLDL — DS317", page_icon="📈", layout="wide")
inject_design_system()

VERSION_COLOR_SCALE = alt.Scale(
    domain=["V0", "V1", "V2"],
    range=["#94A3B8", "#60A5FA", "#2563EB"],
)


@st.cache_data(show_spinner=False)
def _cached_reference_bundle():
    return load_cldl_reference_bundle()


@st.cache_data(show_spinner="Đang chấm 6 khía cạnh CLDL & PSI bằng hàm src.quality...")
def _cached_val_batch_eval(n_rows: int, batch_id: int | None):
    sample_df = load_reference_val_sample(n_rows=n_rows, seed=317, batch_id=batch_id)
    return evaluate_live_batch(sample_df, near_dup=False)


# --------------------------------------------------------------------------- Hero
render_page_hero(
    title="Dashboard BI v1 — Hệ thống KPI & Giám sát Chất lượng Dữ liệu (CLDL)",
    subtitle=(
        "Bố cục chữ Z tối đa 9 thành phần/màn hình (Notebook GV C5 §9) · "
        "Kết nối trực tiếp `src.quality.score_quality`, `summarize`, `psi` của Lên & kho KPI Bước 2."
    ),
    icon="chart-bar",
    pills=[
        ("Bố cục Z-Pattern <= 9 thành phần", "info"),
        ("Non-additive OLAP SUM/SUM", "success"),
        ("Chỉ đọc train/val (không mở test)", "warn"),
    ],
)

bundle = _cached_reference_bundle()
kpi_cards = compute_current_kpis()

# --------------------------------------------------------------------------- Row 1: 5 KPI Cards (Plan §12.4)
render_section_header("1. Hệ thống 5 Thẻ KPI (Hiện tại vs Mục tiêu §12.4)", icon="activity")
kpi_cols = st.columns(5)
for col, card in zip(kpi_cols, kpi_cards):
    with col:
        tag = "Đạt" if card.status == "Dat" else ("Cảnh báo" if card.status == "Canh bao" else "Chưa đạt")
        st.metric(
            label=f"{card.kpi_id}: {card.title}",
            value=card.current_display,
            delta=f"{card.delta_display} · {tag}",
            delta_color="normal" if card.status == "Dat" else "inverse",
        )
        st.caption(f"Mục tiêu: {card.target_display}")
        st.caption(card.context_note)

st.divider()

# --------------------------------------------------------------------------- Tabs (tối đa 4 thành phần dưới hàng KPI => tổng <= 9 thành phần)
tab_overview, tab_live, tab_schema = st.tabs(
    [
        "Báo cáo 6 Khía cạnh V0–V2 & Lô giả lập",
        "Chấm CLDL & PSI Lô Trực tiếp (A7)",
        "Kho KPI, Star Schema & Quy tắc CLDL",
    ]
)

with tab_overview:
    col_ver, col_imp = st.columns(2)

    with col_ver:
        render_section_header("2. Điểm 6 khía cạnh theo phiên bản (V0 -> V1 -> V2)", icon="chart-bar")
        ver_df = bundle["by_version"].copy()
        ver_long = ver_df.melt(id_vars="phien_ban", value_vars=DIMENSIONS, var_name="Khia_canh", value_name="Diem")
        bars_ver = (
            alt.Chart(ver_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Khia_canh:N", title="Khía cạnh CLDL", axis=alt.Axis(labelAngle=-18)),
                y=alt.Y("Diem:Q", title="Điểm trung bình hạt [0; 1]", scale=alt.Scale(domain=[0, 1.05])),
                color=alt.Color("phien_ban:N", title="Phiên bản", scale=VERSION_COLOR_SCALE),
                xOffset="phien_ban:N",
                tooltip=["phien_ban", "Khia_canh", alt.Tooltip("Diem:Q", format=".4f")],
            )
        )
        gate_rule = (
            alt.Chart(pd.DataFrame({"y": [0.95]}))
            .mark_rule(strokeDash=[5, 4], color=PALETTE["accent"], strokeWidth=1.6)
            .encode(y="y:Q")
        )
        st.altair_chart(style_altair((bars_ver + gate_rule).properties(height=310)), use_container_width=True)
        st.caption(
            "Vạch nét đứt = ngưỡng Quality Gate `0,95`. `Timeliness = 0,000` phản ánh giới hạn lớp AI sinh bởi GPT-2 (2019)."
        )

    with col_imp:
        render_section_header("3. Bước nhảy AccTEMPO M1 & Chống rò s_leak (V0 -> V2)", icon="shield")
        m1_df = bundle["acctempo_m1"].copy()
        sleak_map = bundle["summary_json"].get("acctempo_s_leak", {})
        m1_df["s_leak"] = m1_df["version"].map(lambda v: float(sleak_map.get(v, np.nan)))
        m1_long = m1_df.melt(
            id_vars="version", value_vars=["M1", "s_leak"], var_name="Chi_so", value_name="Gia_tri"
        )
        chart_m1 = (
            alt.Chart(m1_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("version:N", title="Phiên bản dữ liệu"),
                y=alt.Y("Gia_tri:Q", title="Điểm [0; 1]", scale=alt.Scale(domain=[0, 1.05])),
                color=alt.Color(
                    "Chi_so:N",
                    title="Chỉ số AccTEMPO",
                    scale=alt.Scale(domain=["M1", "s_leak"], range=["#2563EB", "#F59E0B"]),
                ),
                xOffset="Chi_so:N",
                tooltip=["version", "Chi_so", alt.Tooltip("Gia_tri:Q", format=".4f")],
            )
            .properties(height=310)
        )
        st.altair_chart(style_altair(chart_m1), use_container_width=True)
        v0_m1 = m1_df.loc[m1_df["version"] == "V0", "M1"].iloc[0]
        v2_m1 = m1_df.loc[m1_df["version"] == "V2", "M1"].iloc[0]
        st.caption(f"Định tuyến 2 tầng + khử trùng đưa `AccTEMPO M1` từ `{v0_m1:.3f}` lên `{v2_m1:.3f}` (`s_leak = 0,500`).")

    render_section_header("4. Diễn biến 6 khía cạnh theo 10 lô giả lập (0..9)", icon="activity")
    sel_ver = st.radio("Chọn phiên bản hiển thị trên trục lô:", ["V2 (Sau cổng CLDL)", "V0 (Thô)"], horizontal=True)
    ver_code = "V2" if sel_ver.startswith("V2") else "V0"
    batch_df = bundle["by_batch"].copy()
    batch_sub = batch_df[batch_df["phien_ban"] == ver_code].copy()
    batch_long = batch_sub.melt(
        id_vars=["lo", "phien_ban"], value_vars=DIMENSIONS, var_name="Khia_canh", value_name="Diem"
    ).dropna(subset=["Diem"])
    chart_batch = (
        alt.Chart(batch_long)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("lo:O", title="Lô giả lập chia theo review_id (Lô 0–4: S1 | Lô 5–9: S2)"),
            y=alt.Y("Diem:Q", title="Điểm CLDL", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("Khia_canh:N", title="Khía cạnh"),
            strokeDash=alt.StrokeDash("Khia_canh:N", title="Khía cạnh"),
            tooltip=["lo", "Khia_canh", alt.Tooltip("Diem:Q", format=".4f")],
        )
        .properties(height=300)
    )
    st.altair_chart(style_altair(chart_batch), use_container_width=True)
    st.caption(
        "Lưu ý bắt buộc: Trục hoành là 10 lô giả lập chia theo thứ tự `review_id` vì `04_Data` không có trục thời gian nạp chung."
    )

    col_src, col_lbl = st.columns(2)
    with col_src:
        render_section_header("5. Điểm CLDL theo Nguồn (S1 vs S2)", icon="database")
        st.dataframe(bundle["by_source"].round(4), use_container_width=True, hide_index=True)
    with col_lbl:
        render_section_header("6. Điểm CLDL theo Nhãn chi tiết", icon="database")
        st.dataframe(bundle["by_label"].round(4), use_container_width=True, hide_index=True)

with tab_live:
    render_section_header("Chấm trực tiếp score_quality & PSI so với tập train (Tiêu chí A7)", icon="sliders")
    mode_col, size_col, batch_col = st.columns([2, 1, 1])
    with mode_col:
        input_mode = st.radio(
            "Nguồn dữ liệu lô:",
            ["Lô mẫu khóa từ tập val (an toàn, không mở test)", "Tải lên CSV lô mới"],
            horizontal=True,
        )
    with size_col:
        n_sample = st.slider("Số dòng mẫu (`val`):", min_value=200, max_value=1500, value=600, step=100)
    with batch_col:
        batch_opt = st.selectbox(
            "Lọc lô giả lập (`val`):",
            options=[-1, *list(range(10))],
            format_func=lambda x: "Ngẫu nhiên (S1+S2)" if x == -1 else f"Lô {x}",
        )

    live_res = None
    if input_mode == "Tải lên CSV lô mới":
        up = st.file_uploader(
            "Chọn tệp CSV (cột bắt buộc: `review_id, source, text, rating, label_raw`)",
            type=["csv"],
        )
        if up is not None:
            try:
                up_df = pd.read_csv(up)
                live_res = evaluate_live_batch(up_df, near_dup=False)
            except Exception as exc:
                st.error(f"Không thể chấm tệp tải lên: {exc}")
    else:
        chosen_batch = None if batch_opt == -1 else int(batch_opt)
        live_res = _cached_val_batch_eval(int(n_sample), chosen_batch)

    if live_res is not None:
        gate = live_res["overall_gate"]
        active_dq = live_res["active_dq_score"]
        max_psi = live_res["max_psi"]
        if gate == "PASS":
            st.success(f"Quality Gate: PASS · Số dòng: {live_res['n_rows']:,} · DQ vận hành: {active_dq:.4f} · Max PSI: {max_psi:.4f}")
        elif gate == "WARN":
            st.warning(f"Quality Gate: WARN · Số dòng: {live_res['n_rows']:,} · DQ vận hành: {active_dq:.4f} · Max PSI: {max_psi:.4f}")
        else:
            st.error(f"Quality Gate: QUARANTINE · Số dòng: {live_res['n_rows']:,} · DQ vận hành: {active_dq:.4f} · Max PSI: {max_psi:.4f}")

        c_left, c_right = st.columns(2)
        with c_left:
            render_section_header("Trước / Sau cải thiện (normalize_text + harmonize_category)", icon="chart-bar")
            comp_df = live_res["comparison"].copy()
            comp_long = comp_df.melt(
                id_vars="dimension", value_vars=["before_clean", "after_clean"], var_name="Trang_thai", value_name="Diem"
            ).dropna(subset=["Diem"])
            chart_ba = (
                alt.Chart(comp_long)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("dimension:N", title="Khía cạnh", axis=alt.Axis(labelAngle=-18)),
                    y=alt.Y("Diem:Q", title="Điểm", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color(
                        "Trang_thai:N",
                        title="Trạng thái",
                        scale=alt.Scale(domain=["before_clean", "after_clean"], range=["#94A3B8", "#10B981"]),
                    ),
                    xOffset="Trang_thai:N",
                    tooltip=["dimension", "Trang_thai", alt.Tooltip("Diem:Q", format=".4f")],
                )
                .properties(height=280)
            )
            st.altair_chart(style_altair(chart_ba), use_container_width=True)
            st.dataframe(comp_df.round(4), use_container_width=True, hide_index=True)

        with c_right:
            render_section_header("PSI lô mới vs tập train & Điểm theo nguồn", icon="alert-triangle")
            st.dataframe(live_res["psi_table"].round(4), use_container_width=True, hide_index=True)
            st.dataframe(live_res["by_source"].round(4), use_container_width=True, hide_index=True)

with tab_schema:
    render_section_header("Kho định nghĩa 5 KPI (`KPI.csv` — Bước 2)", icon="database")
    st.dataframe(load_kpi_definitions(), use_container_width=True, hide_index=True)

    render_section_header("Minh họa truy vấn OLAP độ đo không cộng được (`STAR_SCHEMA_DDL.sql`)", icon="layers")
    demo_fact = pd.DataFrame(
        {
            "batch_date": ["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02"],
            "is_tp_fake": [80, 10, 40, 20],
            "is_fn_fake": [20, 0, 10, 5],
            "is_fp_authentic": [5, 2, 4, 1],
            "is_tn_authentic": [45, 8, 36, 9],
            "is_queued": [15, 2, 10, 4],
        }
    )
    rolled = olap_rollup_non_additive(demo_fact, group_col="batch_date")
    st.dataframe(rolled.round(4), use_container_width=True, hide_index=True)
    st.caption("Quy tắc OLAP C5 §4.3: Luôn tính `SUM(TP) / (SUM(TP) + SUM(FN))`, cấm `AVG(tỷ lệ)`.")

    with st.expander("Xem đủ 21 quy tắc chất lượng (`QUALITY_RULES.csv`)"):
        st.dataframe(bundle["rules"], use_container_width=True, hide_index=True)
