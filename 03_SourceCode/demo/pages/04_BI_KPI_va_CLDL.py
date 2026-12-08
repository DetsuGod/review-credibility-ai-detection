"""Trang 04: Dashboard BI v1 — Thẻ KPI & Giám sát CLDL 5 Chiều Mới (Task 43, ui-ux-pro-max)."""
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
    BENCHMARK_LABELS,
    BI_DIMENSIONS,
    DIMENSIONS,
    VALID_BENCHMARKS,
    build_olap_sample_fact,
    build_sample_upload_csv,
    build_star_schema_v1_mapping,
    compute_cldl_by_dimension,
    compute_current_kpis,
    evaluate_live_batch,
    load_cldl_reference_bundle,
    load_kpi_definitions,
    load_model_performance_by_dimensions,
    load_reference_val_sample,
    olap_rollup_non_additive,
)
from ui_theme import (  # noqa: E402
    PALETTE,
    inject_design_system,
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="BI KPI & CLDL v1 — DS317", layout="wide")
inject_design_system()

VERSION_COLOR_SCALE = alt.Scale(
    domain=["V0", "V1", "V2"],
    range=["#94A3B8", "#60A5FA", "#1E40AF"],
)


@st.cache_data(show_spinner=False)
def _cached_reference_bundle(benchmark: str):
    return load_cldl_reference_bundle(benchmark=benchmark)


@st.cache_data(show_spinner=False)
def _cached_val_dimension_profile(benchmark: str) -> dict[str, pd.DataFrame]:
    val_sample = load_reference_val_sample(n_rows=7000, seed=317, benchmark=benchmark)
    res = evaluate_live_batch(val_sample, near_dup=False, benchmark=benchmark)
    return res["by_dimensions"]


@st.cache_data(show_spinner="Đang chấm 6 khía cạnh CLDL, 4 cải thiện & PSI bằng hàm src.quality...")
def _cached_val_batch_eval(benchmark: str, n_rows: int, batch_id: int | None, near_dup: bool):
    sample_df = load_reference_val_sample(n_rows=n_rows, seed=317, batch_id=batch_id, benchmark=benchmark)
    return evaluate_live_batch(sample_df, near_dup=near_dup, benchmark=benchmark, apply_four_improvements=True)


@st.cache_data(show_spinner=False)
def _cached_sample_upload_csv(benchmark: str) -> bytes:
    df_sample = build_sample_upload_csv(benchmark=benchmark, n_rows=120, seed=317)
    return df_sample.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------- Hero
render_page_hero(
    title="Dashboard BI v1 — Hệ thống KPI & Giám sát CLDL 5 Chiều Mới",
    subtitle=(
        "Bố cục chữ Z Data-Dense (<= 9 thành phần/màn hình, ui-ux-pro-max) · "
        "Theo dõi KPI `PRE_REGISTRATION v1` (`KPI-03 <= 10%`) và giám sát CLDL trên `v1_opspam` & `v1_deception` "
        "theo 5 chiều: `domain`, `entity`, `polarity`, `source`, `label_raw`."
    ),
    icon="chart-bar",
    pills=[
        ("Bố cục Z-Pattern <= 9 thành phần", "info"),
        ("OLAP SUM/SUM & 5 Chiều Mới", "success"),
        ("Chỉ đọc train/val (không mở test)", "warn"),
    ],
)

bench = st.radio(
    "Chọn benchmark hiển thị (đo tách biệt tuyệt đối, không gộp train):",
    options=list(VALID_BENCHMARKS),
    format_func=lambda b: BENCHMARK_LABELS[b],
    horizontal=True,
)

bundle = _cached_reference_bundle(bench)
kpi_cards = compute_current_kpis(benchmark=bench)

# --------------------------------------------------------------------------- Row 1: 5 KPI Cards (PRE_REGISTRATION v1 + Plan §12.4)
render_section_header(f"1. Hệ thống 5 Thẻ KPI `{bench}` (Hiện tại vs Mục tiêu PRE_REGISTRATION v1)", icon="activity")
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

# --------------------------------------------------------------------------- 3 Tabs keeping each screen compact (<= 9 elements)
tab_overview, tab_live, tab_schema = st.tabs(
    [
        "CLDL V0–V2, AccTEMPO & 5 Chiều Mới",
        "Chấm CLDL & PSI Lô Trực tiếp (A7)",
        "Kho KPI v1, Star Schema & OLAP SUM/SUM",
    ]
)

with tab_overview:
    col_ver, col_imp = st.columns(2)

    with col_ver:
        render_section_header(f"2. Điểm 6 khía cạnh V0 -> V1 -> V2 (`{bench}`)", icon="chart-bar")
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
        st.altair_chart(style_altair((bars_ver + gate_rule).properties(height=295)), use_container_width=True)
        st.caption(
            "Đường nét đứt = ngưỡng Quality Gate `0.95`. `Timeliness = 0.000` do nguồn OpSpam (2011), Deception (2013), GPT-2 (2019) cũ hơn chu kỳ LLM 2 năm."
        )

    with col_imp:
        render_section_header(f"3. Bước nhảy AccTEMPO M1 & Chống rò s_leak (`{bench}`)", icon="shield")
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
                    scale=alt.Scale(domain=["M1", "s_leak"], range=[PALETTE["primary"], PALETTE["accent"]]),
                ),
                xOffset="Chi_so:N",
                tooltip=["version", "Chi_so", alt.Tooltip("Gia_tri:Q", format=".4f")],
            )
            .properties(height=295)
        )
        st.altair_chart(style_altair(chart_m1), use_container_width=True)
        v0_m1 = float(m1_df.loc[m1_df["version"] == "V0", "M1"].iloc[0])
        v2_m1 = float(m1_df.loc[m1_df["version"] == "V2", "M1"].iloc[0])
        st.caption(
            f"Cổng `model_input()` thuần văn bản đưa `AccTEMPO M1` Tầng 2 từ `{v0_m1:.3f}` lên `{v2_m1:.3f}` (`s_leak = 0.500`)."
        )

    render_section_header(f"4. Diễn biến 6 khía cạnh qua 10 lô giả lập 0..9 (`{bench}`)", icon="activity")
    sel_ver = st.radio("Phiên bản trên trục lô:", ["V2 (Sau cổng CLDL)", "V0 (Thô)"], horizontal=True)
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
            x=alt.X("lo:O", title="Lô giả lập chia theo thứ tự review_id (0..9)"),
            y=alt.Y("Diem:Q", title="Điểm CLDL", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("Khia_canh:N", title="Khía cạnh"),
            strokeDash=alt.StrokeDash("Khia_canh:N", title="Khía cạnh"),
            tooltip=["lo", "Khia_canh", alt.Tooltip("Diem:Q", format=".4f")],
        )
        .properties(height=275)
    )
    st.altair_chart(style_altair(chart_batch), use_container_width=True)
    with st.expander("Bảng số liệu 10 lô giả lập (A11y Fallback Table)"):
        st.dataframe(batch_sub.round(4), use_container_width=True, hide_index=True)

    # ----------------------------------------------------------------------- 5 New Dimensions Breakdown (Task 43 v1)
    render_section_header(
        f"5. Phân tích BI theo 5 Chiều Mới (`domain · entity · polarity · source · label_raw` — `{bench}`)",
        icon="filter",
    )
    dim_choice = st.radio(
        "Chọn chiều cắt BI mới (Task 43):",
        options=[c for c, _ in BI_DIMENSIONS],
        format_func=lambda k: dict(BI_DIMENSIONS)[k],
        horizontal=True,
    )

    dim_cldl_map = _cached_val_dimension_profile(bench)
    dim_cldl_df = dim_cldl_map.get(dim_choice, pd.DataFrame())
    model_slices = load_model_performance_by_dimensions(bench)

    c_dim_dq, c_dim_model = st.columns([1.15, 0.85])
    with c_dim_dq:
        if not dim_cldl_df.empty:
            plot_dq = dim_cldl_df.head(12).copy()
            dq_bar = (
                alt.Chart(plot_dq)
                .mark_bar(color=PALETTE["primary"], cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("DQ_5dim_van_hanh:Q", title="Điểm DQ 5 khía cạnh vận hành [0; 1]", scale=alt.Scale(domain=[0, 1.05])),
                    y=alt.Y(f"{dim_choice}:N", sort="-x", title=dict(BI_DIMENSIONS)[dim_choice]),
                    tooltip=[dim_choice, "so_dong", alt.Tooltip("DQ_5dim_van_hanh:Q", format=".4f"), alt.Tooltip("Completeness:Q", format=".4f")],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair(dq_bar), use_container_width=True)
            st.dataframe(dim_cldl_df.round(4), use_container_width=True, hide_index=True)
        else:
            st.info(f"Không có dữ liệu chiều `{dim_choice}` trên lô mẫu.")

    with c_dim_model:
        if dim_choice == "domain":
            st.caption("**Hiệu năng mô hình T2 `v1` theo lĩnh vực (`domain`):**")
            st.dataframe(model_slices["by_domain"].round(4), use_container_width=True, hide_index=True)
        elif dim_choice == "polarity":
            st.caption("**Tách lỗi T2 `v1` theo cực tính (`polarity` — `S2` thiếu gốc):**")
            st.dataframe(model_slices["by_polarity"].round(4), use_container_width=True, hide_index=True)
        elif dim_choice == "entity" and not model_slices["by_entity"].empty:
            st.caption("**Độ ổn định theo khách sạn chưa từng gặp (`val ott_fold=1`):**")
            st.dataframe(model_slices["by_entity"].round(4), use_container_width=True, hide_index=True)
        elif dim_choice == "source":
            st.caption("**Điểm CLDL chính thức Bước 4 theo nguồn (`b4_cldl`):**")
            st.dataframe(bundle["by_source"].round(4), use_container_width=True, hide_index=True)
        else:
            st.caption("**Điểm CLDL chính thức Bước 4 theo nhãn / lớp (`b4_cldl`):**")
            st.dataframe(bundle["by_label"].round(4), use_container_width=True, hide_index=True)

with tab_live:
    render_section_header(f"Chấm trực tiếp CLDL, PSI & 4 Cải thiện của Lên (`{bench}` — Demo A7)", icon="sliders")
    mode_col, size_col, batch_col, sample_col = st.columns([1.8, 1.0, 1.0, 1.1])
    with mode_col:
        input_mode = st.radio(
            "Nguồn dữ liệu lô:",
            ["Tải lên CSV lô mới", f"Lô mẫu khóa từ `val` ({bench})"],
            horizontal=True,
        )
    with size_col:
        n_sample = st.slider("Số dòng mẫu (`val`):", min_value=200, max_value=1500, value=500, step=100)
    with batch_col:
        batch_opt = st.selectbox(
            "Lọc lô giả lập (`val`):",
            options=[-1, *list(range(10))],
            format_func=lambda x: "Ngẫu nhiên" if x == -1 else f"Lô {x}",
        )
    with sample_col:
        st.download_button(
            label="Tải CSV mẫu có nhiễu (A7)",
            data=_cached_sample_upload_csv(bench),
            file_name=f"a7_sample_{bench}_noisy.csv",
            mime="text/csv",
            use_container_width=True,
        )

    apply_near_dup = st.checkbox(
        "Bật bước + (3) Khử gần trùng (5-gram Jaccard >= 0.90) trong bộ 4 cải thiện của Lên",
        value=True,
    )

    live_res = None
    if input_mode == "Tải lên CSV lô mới":
        up = st.file_uploader(
            "Chọn tệp CSV lô mới (bắt buộc: `review_id, source, text, label_raw`; tùy chọn: `rating, category_raw, domain, entity, polarity`)",
            type=["csv"],
        )
        if up is not None:
            try:
                up_df = pd.read_csv(up)
                live_res = evaluate_live_batch(
                    up_df,
                    near_dup=bool(apply_near_dup),
                    benchmark=bench,
                    apply_four_improvements=True,
                )
            except Exception as exc:
                st.error(f"Không thể chấm tệp tải lên: {exc}")
        else:
            st.info(
                "Tải tệp `.csv` lên ở trên hoặc bấm **Tải CSV mẫu có nhiễu (A7)** rồi tải lại để xem 6 khía cạnh CLDL, PSI và diễn biến qua **4 cải thiện cộng dồn của Lên** (hiện đang hiển thị bản xem trước lô mẫu `val`)."
            )
            chosen_batch = None if batch_opt == -1 else int(batch_opt)
            live_res = _cached_val_batch_eval(bench, int(n_sample), chosen_batch, bool(apply_near_dup))
    else:
        chosen_batch = None if batch_opt == -1 else int(batch_opt)
        live_res = _cached_val_batch_eval(bench, int(n_sample), chosen_batch, bool(apply_near_dup))

    if live_res is not None:
        gate = live_res["overall_gate"]
        active_dq = live_res["active_dq_score"]
        max_psi = live_res["max_psi"]
        n_before = live_res["n_rows"]
        n_after = live_res.get("n_rows_after", n_before)
        gate_msg = (
            f"Quality Gate: {gate} · Benchmark: {bench} · Số dòng: {n_before:,} -> {n_after:,} (sau 4 bước) · "
            f"DQ vận hành: {active_dq:.4f} · Max PSI: {max_psi:.4f}"
        )
        if gate == "PASS":
            st.success(gate_msg)
        elif gate == "WARN":
            st.warning(gate_msg)
        else:
            st.error(gate_msg)

        counts = live_res.get("improvement_summary", {})
        if counts:
            st.caption(
                f"Tóm tắt 4 bước cải thiện: chuẩn hoá **{counts.get('n_text_normalized', 0)}** văn bản & "
                f"**{counts.get('n_category_harmonized', 0)}** danh mục `_5` · "
                f"loại **{counts.get('n_exact_removed', 0)}** trùng chính xác + "
                f"**{counts.get('n_near_removed', 0)}** gần trùng · "
                f"điền **{counts.get('n_polarity_imputed', 0)}** dòng khuyết `polarity` ({counts.get('impute_method', '')})."
            )

        c_left, c_right = st.columns(2)
        with c_left:
            render_section_header("Trước (V0) / Sau đủ 4 cải thiện của Lên", icon="chart-bar")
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
                        scale=alt.Scale(domain=["before_clean", "after_clean"], range=["#94A3B8", PALETTE["success"]]),
                    ),
                    xOffset="Trang_thai:N",
                    tooltip=["dimension", "Trang_thai", alt.Tooltip("Diem:Q", format=".4f")],
                )
                .properties(height=265)
            )
            st.altair_chart(style_altair(chart_ba), use_container_width=True)
            st.dataframe(comp_df.round(4), use_container_width=True, hide_index=True)

        with c_right:
            render_section_header("PSI lô tải lên vs `train` & 5 Chiều Mới", icon="alert-triangle")
            st.dataframe(live_res["psi_table"].round(4), use_container_width=True, hide_index=True)
            live_dim = st.selectbox(
                "Xem bảng CLDL lô trực tiếp theo chiều:",
                options=[c for c, _ in BI_DIMENSIONS],
                format_func=lambda k: dict(BI_DIMENSIONS)[k],
            )
            st.dataframe(live_res["by_dimensions"][live_dim].round(4), use_container_width=True, hide_index=True)

        step_df = live_res.get("stepwise_improvements", pd.DataFrame())
        if isinstance(step_df, pd.DataFrame) and not step_df.empty:
            with st.expander("Chi tiết cộng dồn từng bước V0 -> +(1) -> +(2) -> +(3) -> +(4) & Tải lô đã làm sạch", expanded=True):
                st.dataframe(step_df.round(4), use_container_width=True, hide_index=True)
                cleaned_out = live_res.get("cleaned_batch_df")
                if isinstance(cleaned_out, pd.DataFrame) and not cleaned_out.empty:
                    st.download_button(
                        label="Tải xuống CSV lô đã áp đủ 4 bước làm sạch",
                        data=cleaned_out.to_csv(index=False).encode("utf-8"),
                        file_name=f"a7_cleaned_{bench}.csv",
                        mime="text/csv",
                    )

with tab_schema:
    render_section_header("Kho định nghĩa 5 KPI `v1` (`06_Results/b2_kien_truc_bi/KPI.csv`)", icon="database")
    st.dataframe(load_kpi_definitions(), use_container_width=True, hide_index=True)

    render_section_header("Minh họa truy vấn OLAP độ đo không cộng được (`SUM / SUM` theo chiều mới)", icon="layers")
    olap_dim = st.selectbox(
        "Chiều GROUP BY trong `fact_review_moderation`:",
        options=["domain", "entity", "polarity", "source", "label_raw", "batch_date"],
        format_func=lambda c: dict(BI_DIMENSIONS).get(c, "Ngày chấm lô (batch_date)"),
    )
    sample_fact = build_olap_sample_fact(benchmark=bench)
    rolled = olap_rollup_non_additive(sample_fact, group_col=olap_dim)
    st.dataframe(rolled.round(4), use_container_width=True, hide_index=True)
    st.caption("Quy tắc OLAP C5 §4.3: Luôn cộng dồn tử/mẫu số `SUM(TP) / (SUM(TP) + SUM(FN))`, tuyệt đối không lấy `AVG(tỷ lệ)`.")

    with st.expander("Sơ đồ ánh xạ Star Schema v1 (Decision 06/12/2026)"):
        st.dataframe(build_star_schema_v1_mapping(), use_container_width=True, hide_index=True)

    with st.expander("Xem đủ 25 quy tắc CLDL `v1` (`QUALITY_RULES.csv`, Q-01..Q-25)"):
        st.dataframe(bundle["rules"], use_container_width=True, hide_index=True)
