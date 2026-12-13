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

from serve_service import load_eda_summary_bundle  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.quality.bi_metrics import (  # noqa: E402
    BENCHMARK_LABELS,
    BI_DIMENSIONS,
    DIMENSIONS,
    VALID_BENCHMARKS,
    build_olap_sample_fact,
    build_sample_upload_csv,
    build_star_schema_v1_mapping,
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
    clean_task_refs_df,
    inject_design_system,
    render_intro_box,
    render_page_hero,
    render_section_header,
    render_sidebar_navigation,
    style_altair,
)

st.set_page_config(page_title="04 · Bảng KPI & Chất Lượng Dữ Liệu | DS317 Review Guard", layout="wide")
inject_design_system()
render_sidebar_navigation("pages/04_BI_KPI_va_CLDL.py")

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


@st.cache_data(show_spinner="Đang chấm 6 khía cạnh chất lượng dữ liệu, 4 bước cải thiện và chỉ số PSI...")
def _cached_val_batch_eval(benchmark: str, n_rows: int, batch_id: int | None, near_dup: bool):
    sample_df = load_reference_val_sample(n_rows=n_rows, seed=317, batch_id=batch_id, benchmark=benchmark)
    return evaluate_live_batch(sample_df, near_dup=near_dup, benchmark=benchmark, apply_four_improvements=True)


@st.cache_data(show_spinner=False)
def _cached_sample_upload_csv(benchmark: str) -> bytes:
    df_sample = build_sample_upload_csv(benchmark=benchmark, n_rows=120, seed=317)
    return df_sample.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def _cached_eda_bundle() -> dict:
    return load_eda_summary_bundle()


# --------------------------------------------------------------------------- Hero
render_page_hero(
    title="Bảng Chỉ Số KPI, Chất Lượng Dữ Liệu & Khám Phá Dữ Liệu Gốc",
    subtitle=(
        "Giám sát sức khỏe dữ liệu đầu vào qua 6 khía cạnh chuẩn và 5 chiều phân tích đa góc độ "
        "(lĩnh vực, địa điểm, cảm xúc, nguồn thu thập, nhãn gốc) trên hai bộ chuẩn tách biệt."
    ),
    icon="chart-bar",
    pills=[
        ("Bố cục gọn gàng dễ theo dõi", "info"),
        ("Tổng hợp OLAP chuẩn cộng tử / cộng mẫu", "success"),
        ("Chỉ dùng tập Train / Val — Giữ an toàn Test", "warn"),
    ],
)
render_intro_box(
    what_it_shows=(
        "Trang này trả lời hai câu hỏi: (1) Dữ liệu đưa vào mô hình đã được làm sạch qua 4 bước tốt tới đâu, và "
        "(2) Khi cắt theo từng khách sạn, lĩnh vực hoặc cảm xúc tích cực/tiêu cực thì chất lượng dữ liệu có đồng đều không?"
    ),
    takeaway=(
        "Cổng làm sạch thuần văn bản đã đưa độ tinh khiết tín hiệu (AccTEMPO M1) lên mức chuẩn và triệt tiêu hoàn toàn rò rỉ nhãn (s_leak = 0,50)."
    ),
)

bench = st.radio(
    "Chọn bộ dữ liệu hiển thị (đo tách biệt tuyệt đối, không trộn lẫn):",
    options=list(VALID_BENCHMARKS),
    format_func=lambda b: BENCHMARK_LABELS[b],
    horizontal=True,
)

bundle = _cached_reference_bundle(bench)
kpi_cards = compute_current_kpis(benchmark=bench)

# --------------------------------------------------------------------------- Row 1: 5 KPI Cards
render_section_header(f"1. Năm Thẻ KPI Trọng Tâm ({BENCHMARK_LABELS[bench].split('·')[0].strip()})", icon="activity")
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

# --------------------------------------------------------------------------- 4 Structured Tabs
tab_overview, tab_live, tab_schema, tab_eda = st.tabs(
    [
        "1 · Chất Lượng Dữ Liệu & 5 Chiều Phân Tích",
        "2 · Chấm Lô Trực Tiếp & 4 Bước Làm Sạch",
        "3 · Kho KPI, Star Schema & OLAP",
        "4 · Khám Phá Dữ Liệu Gốc (EDA)",
    ]
)

with tab_overview:
    col_ver, col_imp = st.columns(2)

    with col_ver:
        render_section_header("2. Điểm 6 Khía Cạnh Chất Lượng Qua Từng Bước Làm Sạch (V0 → V2)", icon="chart-bar")
        ver_df = bundle["by_version"].copy()
        ver_long = ver_df.melt(id_vars="phien_ban", value_vars=DIMENSIONS, var_name="Khía cạnh", value_name="Điểm")
        bars_ver = (
            alt.Chart(ver_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "Khía cạnh:N",
                    title="Khía cạnh chất lượng dữ liệu",
                    sort=DIMENSIONS,
                    axis=alt.Axis(labelAngle=-25, labelOverlap=False, labelLimit=250, labelAlign="right"),
                ),
                y=alt.Y("Điểm:Q", title="Điểm trung bình [0; 1]", scale=alt.Scale(domain=[0, 1.05])),
                color=alt.Color("phien_ban:N", title="Phiên bản", scale=VERSION_COLOR_SCALE),
                xOffset="phien_ban:N",
                tooltip=["phien_ban", "Khía cạnh", alt.Tooltip("Điểm:Q", format=".4f")],
            )
        )
        gate_rule = (
            alt.Chart(pd.DataFrame({"y": [0.95]}))
            .mark_rule(strokeDash=[5, 4], color=PALETTE["accent"], strokeWidth=1.6)
            .encode(y="y:Q")
        )
        st.altair_chart(style_altair((bars_ver + gate_rule).properties(height=320)), width="stretch")
        st.caption(
            "Đường nét đứt = ngưỡng chất lượng 0,95. Riêng khía cạnh Tính kịp thời (Timeliness) bằng 0 do bộ OpSpam (2011), Deception (2013) và GPT-2 (2019) là dữ liệu lịch sử."
        )

    with col_imp:
        render_section_header("3. Bước Nhảy Tín Hiệu Sạch & Chỉ Số Chống Rò Rỉ", icon="shield")
        m1_df = bundle["acctempo_m1"].copy()
        sleak_map = bundle["summary_json"].get("acctempo_s_leak", {})
        m1_df["Chi_so_chong_ro"] = m1_df["version"].map(lambda v: float(sleak_map.get(v, np.nan)))
        m1_long = m1_df.melt(
            id_vars="version", value_vars=["M1", "Chi_so_chong_ro"], var_name="Chỉ số", value_name="Giá trị"
        )
        m1_long["Chỉ số"] = m1_long["Chỉ số"].map(
            {"M1": "Độ sạch tín hiệu (AccTEMPO M1)", "Chi_so_chong_ro": "An toàn không rò nhãn (chuẩn 0,50)"}
        )
        chart_m1 = (
            alt.Chart(m1_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "version:N",
                    title="Phiên bản dữ liệu (Thô → Sau lọc)",
                    axis=alt.Axis(labelAngle=0, labelOverlap=False),
                ),
                y=alt.Y("Giá trị:Q", title="Điểm [0; 1]", scale=alt.Scale(domain=[0, 1.05])),
                color=alt.Color(
                    "Chỉ số:N",
                    title="Chỉ số đo",
                    scale=alt.Scale(range=[PALETTE["primary"], PALETTE["accent"]]),
                    legend=alt.Legend(orient="top", columns=1, direction="vertical", labelLimit=380),
                ),
                xOffset="Chỉ số:N",
                tooltip=["version", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".4f")],
            )
            .properties(height=340)
        )
        st.altair_chart(style_altair(chart_m1), width="stretch")
        v0_m1 = float(m1_df.loc[m1_df["version"] == "V0", "M1"].iloc[0])
        v2_m1 = float(m1_df.loc[m1_df["version"] == "V2", "M1"].iloc[0])
        st.caption(
            f"Chỉ giữ nội dung văn bản giúp điểm sạch tín hiệu Tầng 2 tăng từ {v0_m1:.3f} lên {v2_m1:.3f}; chỉ số an toàn rò rỉ đạt 0,500 (tương đương đoán ngẫu nhiên, không còn dấu vết nguồn)."
        )

    render_section_header("4. Diễn Biến 6 Khía Cạnh Chất Lượng Qua 10 Lô Liên Tiếp", icon="activity")
    sel_ver = st.radio("Chọn phiên bản hiển thị trên biểu đồ lô:", ["V2 (Sau làm sạch)", "V0 (Dữ liệu thô)"], horizontal=True)
    ver_code = "V2" if sel_ver.startswith("V2") else "V0"
    batch_df = bundle["by_batch"].copy()
    batch_sub = batch_df[batch_df["phien_ban"] == ver_code].copy()
    batch_long = batch_sub.melt(
        id_vars=["lo", "phien_ban"], value_vars=DIMENSIONS, var_name="Khía cạnh", value_name="Điểm"
    ).dropna(subset=["Điểm"])
    chart_batch = (
        alt.Chart(batch_long)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("lo:O", title="Số thứ tự lô (0..9)"),
            y=alt.Y("Điểm:Q", title="Điểm chất lượng", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("Khía cạnh:N", title="Khía cạnh"),
            strokeDash=alt.StrokeDash("Khía cạnh:N", title="Khía cạnh"),
            tooltip=["lo", "Khía cạnh", alt.Tooltip("Điểm:Q", format=".4f")],
        )
        .properties(height=275)
    )
    st.altair_chart(style_altair(chart_batch), width="stretch")
    with st.expander("Xem bảng số liệu chi tiết 10 lô"):
        st.dataframe(batch_sub.round(4), width="stretch", hide_index=True)

    # ----------------------------------------------------------------------- 5 New Dimensions Breakdown
    render_section_header("5. Phân Tích Chất Lượng & Hiệu Năng Mô Hình Theo 5 Chiều Dữ Liệu", icon="filter")
    dim_choice = st.radio(
        "Chọn góc nhìn phân tích:",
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
                    x=alt.X("DQ_5dim_van_hanh:Q", title="Điểm chất lượng dữ liệu 5 chiều [0; 1]", scale=alt.Scale(domain=[0, 1.05])),
                    y=alt.Y(f"{dim_choice}:N", sort="-x", title=dict(BI_DIMENSIONS)[dim_choice]),
                    tooltip=[dim_choice, "so_dong", alt.Tooltip("DQ_5dim_van_hanh:Q", format=".4f"), alt.Tooltip("Completeness:Q", format=".4f")],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair(dq_bar), width="stretch")
            st.dataframe(dim_cldl_df.round(4), width="stretch", hide_index=True)
        else:
            st.info(f"Không có dữ liệu theo góc nhìn này trên lô mẫu.")

    with c_dim_model:
        if dim_choice == "domain":
            st.caption("Hiệu năng Tầng 2 chia theo lĩnh vực đánh giá:")
            st.dataframe(model_slices["by_domain"].round(4), width="stretch", hide_index=True)
        elif dim_choice == "polarity":
            st.caption("Phân tách lỗi Tầng 2 theo cảm xúc Khen / Chê:")
            st.dataframe(model_slices["by_polarity"].round(4), width="stretch", hide_index=True)
        elif dim_choice == "entity" and not model_slices["by_entity"].empty:
            st.caption("Độ ổn định trên các khách sạn chưa từng xuất hiện khi huấn luyện:")
            st.dataframe(model_slices["by_entity"].round(4), width="stretch", hide_index=True)
        elif dim_choice == "source":
            st.caption("Chất lượng dữ liệu theo nguồn thu thập:")
            st.dataframe(bundle["by_source"].round(4), width="stretch", hide_index=True)
        else:
            st.caption("Chất lượng dữ liệu theo nhóm nhãn gốc:")
            st.dataframe(bundle["by_label"].round(4), width="stretch", hide_index=True)

with tab_live:
    render_section_header("Kiểm Tra Chất Lượng, Độ Trôi PSI & 4 Bước Làm Sạch Dữ Liệu Trực Tiếp", icon="sliders")
    mode_col, size_col, batch_col, sample_col = st.columns([1.8, 1.0, 1.0, 1.1])
    with mode_col:
        input_mode = st.radio(
            "Nguồn dữ liệu kiểm tra:",
            ["Tải lên tệp CSV lô mới", "Dùng mẫu từ tập kiểm chứng trên máy"],
            horizontal=True,
        )
    with size_col:
        n_sample = st.slider("Số dòng lấy mẫu kiểm tra:", min_value=200, max_value=1500, value=500, step=100)
    with batch_col:
        batch_opt = st.selectbox(
            "Lọc theo lô giả lập:",
            options=[-1, *list(range(10))],
            format_func=lambda x: "Ngẫu nhiên" if x == -1 else f"Lô {x}",
        )
    with sample_col:
        st.download_button(
            label="Tải CSV mẫu có nhiễu để thử nghiệm",
            data=_cached_sample_upload_csv(bench),
            file_name=f"a7_sample_{bench}_noisy.csv",
            mime="text/csv",
            use_container_width=True,
        )

    apply_near_dup = st.checkbox(
        "Bật bước (3) Khử các bài gần trùng lặp (ngưỡng giống nhau >= 90%) trong 4 bước làm sạch",
        value=True,
    )

    live_res = None
    if input_mode == "Tải lên tệp CSV lô mới":
        up = st.file_uploader(
            "Chọn tệp CSV (cần có cột: review_id, source, text, label_raw; tùy chọn: domain, entity, polarity)",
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
                "Hãy tải lên tệp CSV hoặc bấm nút Tải CSV mẫu có nhiễu ở góc phải rồi tải lại để xem quy trình làm sạch qua 4 bước (hiện đang xem trước trên mẫu sẵn có)."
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
        gate_vi = {"PASS": "ĐẠT CHUẨN", "WARN": "CẢNH BÁO", "QUARANTINE": "CÁCH LY KIỂM TRA"}.get(gate, gate)
        gate_msg = (
            f"Cổng chất lượng: {gate_vi} · Số dòng sạch: từ {n_before:,} → {n_after:,} · "
            f"Điểm chất lượng: {active_dq:.4f} · Độ lệch lớn nhất (PSI): {max_psi:.4f}"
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
                f"Kết quả 4 bước làm sạch: chuẩn hóa {counts.get('n_text_normalized', 0)} văn bản & "
                f"{counts.get('n_category_harmonized', 0)} tên danh mục; loại {counts.get('n_exact_removed', 0)} dòng trùng hệt + "
                f"{counts.get('n_near_removed', 0)} dòng gần trùng; suy đoán bổ sung {counts.get('n_polarity_imputed', 0)} dòng thiếu cảm xúc."
            )

        c_left, c_right = st.columns(2)
        with c_left:
            render_section_header("So Sánh Trước Và Sau 4 Bước Làm Sạch Dữ Liệu", icon="chart-bar")
            comp_df = live_res["comparison"].copy()
            comp_long = comp_df.melt(
                id_vars="dimension", value_vars=["before_clean", "after_clean"], var_name="Trạng thái", value_name="Điểm"
            ).dropna(subset=["Điểm"])
            comp_long["Trạng thái"] = comp_long["Trạng thái"].map({"before_clean": "Trước làm sạch", "after_clean": "Sau 4 bước"})
            chart_ba = (
                alt.Chart(comp_long)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        "dimension:N",
                        title="Khía cạnh",
                        sort=DIMENSIONS,
                        axis=alt.Axis(labelAngle=-25, labelOverlap=False, labelLimit=250, labelAlign="right"),
                    ),
                    y=alt.Y("Điểm:Q", title="Điểm", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color(
                        "Trạng thái:N",
                        title="Trạng thái",
                        scale=alt.Scale(domain=["Trước làm sạch", "Sau 4 bước"], range=["#94A3B8", PALETTE["success"]]),
                        legend=alt.Legend(orient="top", direction="horizontal", labelLimit=240),
                    ),
                    xOffset="Trạng thái:N",
                    tooltip=["dimension", "Trạng thái", alt.Tooltip("Điểm:Q", format=".4f")],
                )
                .properties(height=310)
            )
            st.altair_chart(style_altair(chart_ba), width="stretch")
            st.dataframe(comp_df.round(4), width="stretch", hide_index=True)

        with c_right:
            render_section_header("Độ Trôi Phân Phối (PSI) So Với Dữ Liệu Gốc", icon="alert-triangle")
            st.dataframe(live_res["psi_table"].round(4), width="stretch", hide_index=True)
            live_dim = st.selectbox(
                "Xem bảng chất lượng lô theo chiều:",
                options=[c for c, _ in BI_DIMENSIONS],
                format_func=lambda k: dict(BI_DIMENSIONS)[k],
            )
            st.dataframe(live_res["by_dimensions"][live_dim].round(4), width="stretch", hide_index=True)

        step_df = live_res.get("stepwise_improvements", pd.DataFrame())
        if isinstance(step_df, pd.DataFrame) and not step_df.empty:
            with st.expander("Chi tiết cộng dồn từng bước làm sạch và tải xuống dữ liệu sạch", expanded=True):
                st.dataframe(step_df.round(4), width="stretch", hide_index=True)
                cleaned_out = live_res.get("cleaned_batch_df")
                if isinstance(cleaned_out, pd.DataFrame) and not cleaned_out.empty:
                    st.download_button(
                        label="Tải Xuống Tệp CSV Đã Làm Sạch Hoàn Chỉnh",
                        data=cleaned_out.to_csv(index=False).encode("utf-8"),
                        file_name=f"a7_cleaned_{bench}.csv",
                        mime="text/csv",
                    )

with tab_schema:
    render_section_header("Danh Mục 5 Chỉ Số KPI Nghiệp Vụ & Công Thức Đo", icon="database")
    st.dataframe(load_kpi_definitions(), width="stretch", hide_index=True)

    render_section_header("Minh Họa Tính Chỉ Số Tổng Hợp OLAP (Cộng Tử & Cộng Mẫu Trước Khi Chia)", icon="layers")
    olap_dim = st.selectbox(
        "Nhóm số liệu theo chiều:",
        options=["domain", "entity", "polarity", "source", "label_raw", "batch_date"],
        format_func=lambda c: dict(BI_DIMENSIONS).get(c, "Ngày chấm lô"),
    )
    sample_fact = build_olap_sample_fact(benchmark=bench)
    rolled = olap_rollup_non_additive(sample_fact, group_col=olap_dim)
    st.dataframe(rolled.round(4), width="stretch", hide_index=True)
    st.caption("Quy tắc kho dữ liệu: các tỷ lệ như Recall hay FPR không cộng trung bình cộng giản đơn, mà phải cộng dồn tổng số ca đúng rồi mới chia tổng mẫu số.")

    star_img = RESULTS / "b2_kien_truc_bi" / "star_schema.png"
    with st.expander("Sơ Đồ Kho Dữ Liệu Hình Sao (Star Schema) Cho Bài Toán Kiểm Duyệt"):
        if star_img.exists():
            st.image(str(star_img), caption="Thiết kế bảng Fact và 5 bảng chiều dữ liệu hỗ trợ phân tích đa chiều", width="stretch")
        st.dataframe(build_star_schema_v1_mapping(), width="stretch", hide_index=True)

    with st.expander("Danh Sách Đầy Đủ 25 Quy Tắc Kiểm Tra Chất Lượng Dữ Liệu (Q-01..Q-25)"):
        st.dataframe(clean_task_refs_df(bundle["rules"]), width="stretch", hide_index=True)

with tab_eda:
    render_section_header("Khám Phá Dữ Liệu Gốc (EDA) Trên Hai Bộ Dữ Liệu (Chỉ Tính Từ Train)", icon="search")
    eda = _cached_eda_bundle()
    op_sum = eda.get("opspam_summary", {})
    dec_sum = eda.get("deception_summary", {})
    if not op_sum and not dec_sum:
        st.info("Chưa tìm thấy báo cáo EDA trên máy.")
    else:
        st.caption(
            "Các phát hiện khám phá dữ liệu gốc giúp lý giải vì sao hệ thống phải tách 2 tầng và chỉ dùng nội dung văn bản (tránh học vẹt độ dài sản phẩm hay tên khách sạn)."
        )
        e1 = op_sum.get("eda_01", {})
        split_tot = e1.get("tong", {})
        s1_sp = e1.get("s1_theo_split", {})
        split_rows = [
            {"Tập": "Train (Huấn luyện)", "OpSpam + S2 Tổng": split_tot.get("train", 0), "Khách sạn S1 trong đó": s1_sp.get("train", 0), "Deception Đa lĩnh vực": 1701},
            {"Tập": "Val (Kiểm chứng)", "OpSpam + S2 Tổng": split_tot.get("val", 0), "Khách sạn S1 trong đó": s1_sp.get("val", 0), "Deception Đa lĩnh vực": 566},
            {"Tập": "Test (Đóng băng 1 lần)", "OpSpam + S2 Tổng": split_tot.get("test", 0), "Khách sạn S1 trong đó": s1_sp.get("test", 0), "Deception Đa lĩnh vực": 565},
        ]
        c_eda1, c_eda2 = st.columns(2)
        with c_eda1:
            render_section_header("Quy Mô Dữ Liệu Theo Từng Tập Split", icon="database")
            st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)

            e3_tbl = op_sum.get("eda_03", {}).get("theo_tang", {})
            len_rows = [
                {"Nhóm bài": {"Human_Authentic": "Khách thật (S1)", "Human_Fake": "Người giả (S1)", "AI_Generated": "Do AI viết (S2)", "S2_OR": "Khách hàng sản phẩm (S2)"}.get(k, k),
                 "Trung vị số từ": v.get("median"), "Trung bình": v.get("mean"), "Mức 95% (P95)": round(v.get("p95", 0), 1)}
                for k, v in e3_tbl.items()
            ]
            render_section_header("Phát Hiện Lệch Độ Dài Giữa Khách Sạn & Sản Phẩm", icon="alert-triangle")
            st.dataframe(pd.DataFrame(len_rows), width="stretch", hide_index=True)
            st.caption("Bài đánh giá khách sạn (~130 từ) dài hơn gấp 3 lần bài đánh giá sản phẩm (~35–43 từ). Vì vậy Tầng 1 chỉ được huấn luyện trên cùng miền sản phẩm S2 để tránh ăn gian theo độ dài.")

        with c_eda2:
            render_section_header("Từ Khóa Phân Biệt Thật / Giả Trên Tập Train (Log-Odds)", icon="filter")
            top_fake = ", ".join(x["tu"] for x in op_sum.get("eda_04", {}).get("top_gia", [])[:10])
            top_real = ", ".join(x["tu"] for x in op_sum.get("eda_04", {}).get("top_that", [])[:10])
            st.markdown(
                f"- **Nhóm từ thường gặp trong bài GIẢ MẠO:** {top_fake} *(người viết thuê hay kể bản thân 'my', nhắc tên khách sạn và tính từ chung 'luxury')*\n"
                f"- **Nhóm từ thường gặp trong bài KHÁCH THẬT:** {top_real} *(khách ở thật tả cụ thể vị trí 'location', 'floor', 'street', 'walk')*"
            )
            render_section_header("Tín Hiệu Tâm Lý Học Theo Lĩnh Vực (Deception)", icon="activity")
            sig_dec = dec_sum.get("fig03", {}).get("tin_hieu", {})
            sig_rows = []
            for dom, feats in sig_dec.items():
                for fname, vals in feats.items():
                    sig_rows.append(
                        {
                            "Lĩnh vực": {"hotel": "Khách sạn", "restaurant": "Nhà hàng", "doctor": "Bác sĩ"}.get(dom, dom),
                            "Tín hiệu": fname,
                            "Bài Giả (/100 từ)": vals.get("Gia"),
                            "Bài Thật (/100 từ)": vals.get("That"),
                        }
                    )
            if sig_rows:
                st.dataframe(pd.DataFrame(sig_rows), width="stretch", hide_index=True)

        op_dir = eda["opspam_dir"]
        dec_dir = eda["deception_dir"]
        imgs = [
            (op_dir / "eda_05_ott_signals.png", "Tín hiệu tâm lý-ngôn ngữ Ott 2011 (OpSpam Train)"),
            (op_dir / "eda_04_log_odds.png", "Biểu đồ từ ngữ nghiêng về Thật và Giả"),
            (dec_dir / "eda_d05_writers.png", "Phân bố 3 nhóm người viết trên Deception (Khách thật · Turker · Nhân viên)"),
        ]
        avail_imgs = [(p, cap) for p, cap in imgs if p.exists()]
        if avail_imgs:
            with st.expander("Xem các biểu đồ trực quan từ bước Khám phá Dữ liệu Gốc (EDA)"):
                cols_img = st.columns(len(avail_imgs))
                for c_img, (p_img, cap_img) in zip(cols_img, avail_imgs):
                    c_img.image(str(p_img), caption=cap_img, width="stretch")
