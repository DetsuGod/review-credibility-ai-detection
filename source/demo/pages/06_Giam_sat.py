"""Trang 06: Giám sát Mô hình, PSI Phân phối, 6 Chế độ Lỗi & Cơ chế Retrain (Task 46 — Bước 8, v1)."""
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

from serve_service import load_task45_error_analysis  # noqa: E402
from src.quality.bi_metrics import BENCHMARK_LABELS, VALID_BENCHMARKS, load_safe_split_df  # noqa: E402
from src.quality.dq import simulated_batches  # noqa: E402
from src.quality.monitoring import (  # noqa: E402
    B8_DIR,
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    build_drift_probe_csv,
    evaluate_monitoring_batch,
    get_failure_modes_table,
    get_monitoring_plan_table,
    get_retraining_policy_table,
    psi_badge_text,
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

st.set_page_config(page_title="06 · Giám Sát Mô Hình & Độ Trôi | DS317 Review Guard", layout="wide")
inject_design_system()
render_sidebar_navigation("pages/06_Giam_sat.py")

ALERT_COLORS = {
    "GREEN": PALETTE["success"],
    "YELLOW": PALETTE["warning"],
    "RED": PALETTE["danger"],
    "NOT_MEASURABLE": "#94A3B8",
}


@st.cache_data(show_spinner=False)
def _cached_val_split(benchmark: str) -> pd.DataFrame:
    return load_safe_split_df("val", benchmark=benchmark)


@st.cache_data(show_spinner="Đang tính độ lệch phân phối (PSI, JSD, KS) so với tập huấn luyện...")
def _cached_slice_eval(benchmark: str, slice_mode: str, slice_key: str, score_live: bool):
    val_df = _cached_val_split(benchmark)
    if slice_mode == "batch":
        b_id = int(slice_key)
        batches = simulated_batches(val_df, n=10)
        cur = val_df[batches == b_id].reset_index(drop=True)
        return evaluate_monitoring_batch(cur, benchmark=benchmark, scope_type="batch", score_t2_live=score_live)
    if slice_mode == "entity":
        cur = val_df[(val_df["source"] == "S1") & (val_df["entity"].astype(str) == slice_key)].reset_index(drop=True)
        return evaluate_monitoring_batch(cur, benchmark=benchmark, scope_type="entity", score_t2_live=score_live)
    cur = val_df[val_df["domain"].astype(str) == slice_key].reset_index(drop=True)
    return evaluate_monitoring_batch(cur, benchmark=benchmark, scope_type="domain", score_t2_live=score_live)


@st.cache_data(show_spinner=False)
def _cached_probe_csv(benchmark: str) -> bytes:
    df_p = build_drift_probe_csv(benchmark=benchmark, scenario="short_caps_shift", seed=317)
    return df_p.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def _cached_err45() -> dict:
    return load_task45_error_analysis()


def _style_psi_table(df_show: pd.DataFrame):
    def _color_level(val: str) -> str:
        if val == "RED":
            return f"background-color: {PALETTE['danger_bg']}; color: {PALETTE['danger']}; font-weight: 700;"
        if val == "YELLOW":
            return f"background-color: {PALETTE['warning_bg']}; color: {PALETTE['warning']}; font-weight: 700;"
        if val == "GREEN":
            return f"background-color: {PALETTE['success_bg']}; color: {PALETTE['success']}; font-weight: 600;"
        return ""

    return df_show.style.map(_color_level, subset=["alert_level"])


# --------------------------------------------------------------------------- Hero & Top Controls
render_page_hero(
    title="Giám Sát Độ Trôi Dữ Liệu, Chế Độ Lỗi & Phân Tích Điểm Mù Mô Hình",
    subtitle=(
        "Theo dõi độ ổn định phân phối (PSI, JSD, KS) theo từng lô, từng khách sạn, từng lĩnh vực và xác suất dự đoán, "
        "kèm cảnh báo đa tầng (0,10 cảnh báo / 0,25 kích hoạt huấn luyện lại) và hồ sơ phân tích nguyên nhân lỗi chi tiết."
    ),
    icon="activity",
    pills=[
        ("Ngưỡng PSI: < 0,10 Ổn định | 0,10–0,25 Cảnh báo | >= 0,25 Báo động", "info"),
        ("Quy tắc an toàn chống kích hoạt nhầm theo khách sạn lẻ", "success"),
        ("Chỉ dùng tập Train / Val — Giữ an toàn Test", "warn"),
    ],
)
render_intro_box(
    what_it_shows=(
        "Sau khi đưa mô hình vào chạy thực tế, văn phong khách hàng hoặc lĩnh vực có thể thay đổi theo thời gian. "
        "Trang này giúp phát hiện sớm dấu hiệu trôi dữ liệu (PSI), xem 6 kịch bản sự cố vận hành và hiểu rõ mô hình hay sai ở tình huống nào."
    ),
    takeaway=(
        "Phát hiện quan trọng từ phân tích lỗi: bài đánh giá tiêu cực ngắn và bài giả do nhân viên chuyên ngành viết (employee) là hai điểm mù khó nhất."
    ),
)

bench = st.radio(
    "Chọn bộ dữ liệu giám sát (tách biệt hoàn toàn):",
    options=list(VALID_BENCHMARKS),
    format_func=lambda b: BENCHMARK_LABELS[b],
    horizontal=True,
)

c_mode, c_pick, c_opt, c_dl = st.columns([1.8, 1.3, 1.2, 1.1])
val_df = _cached_val_split(bench)

_MODE_LABELS = {
    "Lô tải lên CSV": "Tải lên tệp CSV kiểm tra",
    "Theo Lô giả lập 0..9 (`val`)": "Theo 10 lô (tập kiểm chứng)",
    "Theo Khách sạn / Lĩnh vực (`val`)": "Theo Khách sạn / Lĩnh vực (kiểm chứng)",
}
with c_mode:
    src_mode = st.radio(
        "Trục theo dõi phân phối dữ liệu:",
        ["Lô tải lên CSV", "Theo Lô giả lập 0..9 (`val`)", "Theo Khách sạn / Lĩnh vực (`val`)"],
        format_func=lambda m: _MODE_LABELS.get(m, m),
        horizontal=True,
    )

with c_pick:
    if src_mode.startswith("Theo Lô"):
        chosen_batch = st.selectbox("Chọn lô kiểm chứng:", options=[str(i) for i in range(10)], format_func=lambda k: f"Lô {k}")
        chosen_group = ""
    elif src_mode.startswith("Theo Khách sạn"):
        if bench == "v1_opspam":
            opts = sorted(val_df.loc[val_df["source"] == "S1", "entity"].dropna().astype(str).unique().tolist())
            chosen_group = st.selectbox("Chọn khách sạn chưa từng thấy:", options=opts)
        else:
            opts = sorted(val_df["domain"].dropna().astype(str).unique().tolist())
            chosen_group = st.selectbox("Chọn lĩnh vực đánh giá:", options=opts)
        chosen_batch = "0"
    else:
        st.caption("Kéo thả tệp CSV có cột văn bản text (tùy chọn kèm xác suất p_AI, p_Gia) ở dưới.")
        chosen_batch, chosen_group = "0", ""

with c_opt:
    score_live = st.checkbox("Chấm trực tiếp xác suất giả mạo Tầng 2 (nếu có mô hình trên máy)", value=True)

with c_dl:
    st.download_button(
        label="Tải CSV mẫu gây trôi phân phối",
        data=_cached_probe_csv(bench),
        file_name=f"t46_drift_probe_{bench}.csv",
        mime="text/csv",
        use_container_width=True,
    )

tab_live, tab_plan, tab_errors = st.tabs(
    [
        "1 · Đo Độ Trôi PSI Trực Tiếp & Cảnh Báo",
        "2 · Kế Hoạch Giám Sát, 6 Chế Độ Lỗi & Huấn Luyện Lại",
        "3 · Phân Tích Nguyên Nhân Lỗi & Điểm Mù Mô Hình",
    ]
)

with tab_live:
    mon_res = None
    if src_mode == "Lô tải lên CSV":
        up = st.file_uploader(
            "Tải lên tệp CSV cần kiểm tra trôi phân phối (bắt buộc có cột text; tùy chọn p_AI, p_Gia)",
            type=["csv"],
        )
        if up is not None:
            try:
                up_df = pd.read_csv(up)
                if "text" not in up_df.columns:
                    st.error("Tệp CSV tải lên đang thiếu cột text bắt buộc.")
                else:
                    mon_res = evaluate_monitoring_batch(
                        up_df,
                        benchmark=bench,
                        scope_type="upload",
                        score_t2_live=bool(score_live),
                    )
            except Exception as exc:
                st.error(f"Không thể phân tích tệp CSV: {exc}")
        else:
            st.info(
                "Chưa tải tệp CSV — bạn có thể bấm Tải CSV mẫu gây trôi phân phối ở góc phải để thử nghiệm báo động đỏ, hoặc xem trước Lô 0 từ tập kiểm chứng."
            )
            mon_res = _cached_slice_eval(bench, "batch", "0", bool(score_live))
    elif src_mode.startswith("Theo Lô"):
        mon_res = _cached_slice_eval(bench, "batch", chosen_batch, bool(score_live))
    else:
        s_mode = "entity" if bench == "v1_opspam" else "domain"
        mon_res = _cached_slice_eval(bench, s_mode, chosen_group, bool(score_live))

    if mon_res is not None:
        verdict = mon_res["verdict"]
        lvl = verdict["level"]
        max_psi = mon_res["max_psi"]
        n_red = mon_res["n_red"]
        n_yellow = mon_res["n_yellow"]

        # 4 Light Summary Cards (uses .rg-card CSS from ui_theme.py; preserves len(st.metric)==0 contract)
        pill_tone = "danger" if lvl == "RED" else ("warn" if lvl == "YELLOW" else "success")
        cards_html = "".join(
            [
                f'<div class="rg-card" style="flex:1;min-width:170px;">'
                f'<div class="rg-card-title"><span>Cỡ lô kiểm tra</span></div>'
                f'<div style="font-size:1.35rem;font-weight:700;font-family:\'Fira Code\',monospace;">{mon_res["n_cur"]:,}</div>'
                f'<p class="rg-card-desc">Tham chiếu: {mon_res["ref_note"]}</p></div>',
                f'<div class="rg-card" style="flex:1;min-width:170px;">'
                f'<div class="rg-card-title"><span>Max PSI đo được</span></div>'
                f'<div style="font-size:1.35rem;font-weight:700;font-family:\'Fira Code\',monospace;">{max_psi:.4f}</div>'
                f'<p class="rg-card-desc">Ngưỡng: Warn 0.10 · Alert 0.25</p></div>',
                f'<div class="rg-card" style="flex:1;min-width:170px;">'
                f'<div class="rg-card-title"><span>Chỉ số vượt ngưỡng</span></div>'
                f'<div style="font-size:1.35rem;font-weight:700;font-family:\'Fira Code\',monospace;">{n_red} Đỏ / {n_yellow} Vàng</div>'
                f'<p class="rg-card-desc">{mon_res["score_note"] or "Đã kiểm đặc trưng + xác suất"}</p></div>',
                f'<div class="rg-card" style="flex:1;min-width:190px;">'
                f'<div class="rg-card-title"><span>Cổng Giám sát Bước 8</span></div>'
                f'<div style="margin:0.35rem 0;"><span class="rg-pill rg-pill-{pill_tone}">{psi_badge_text(lvl)}</span></div>'
                f'<p class="rg-card-desc">{verdict["c10_note"]}</p></div>',
            ]
        )
        st.markdown(f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:0.75rem;">{cards_html}</div>', unsafe_allow_html=True)

        if lvl == "RED":
            st.error(f"**{verdict['title']}**\n\nHành động gợi ý: {verdict['action']}")
        elif lvl == "YELLOW":
            st.warning(f"**{verdict['title']}**\n\nHành động gợi ý: {verdict['action']}")
        else:
            st.success(f"**{verdict['title']}**\n\nHành động gợi ý: {verdict['action']}")

        drift_df = mon_res["drift_table"].copy()
        c_chart, c_dist = st.columns([1.15, 0.85])

        with c_chart:
            render_section_header("Biểu đồ PSI từng đặc trưng & phân phối xác suất", icon="chart-bar")
            plot_df = drift_df.dropna(subset=["psi"]).sort_values("psi", ascending=False).copy()
            bars = (
                alt.Chart(plot_df)
                .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("psi:Q", title="Population Stability Index (PSI)"),
                    y=alt.Y("feature:N", sort="-x", title="Chỉ số giám sát"),
                    color=alt.Color(
                        "alert_level:N",
                        title="Ngưỡng cảnh báo",
                        scale=alt.Scale(
                            domain=["GREEN", "YELLOW", "RED", "NOT_MEASURABLE"],
                            range=[ALERT_COLORS["GREEN"], ALERT_COLORS["YELLOW"], ALERT_COLORS["RED"], ALERT_COLORS["NOT_MEASURABLE"]],
                        ),
                    ),
                    tooltip=["feature", "nhom", alt.Tooltip("psi:Q", format=".4f"), alt.Tooltip("jsd:Q", format=".4f"), "status_vi"],
                )
            )
            r_warn = alt.Chart(pd.DataFrame({"x": [PSI_WARN_THRESHOLD]})).mark_rule(color=PALETTE["warning"], strokeDash=[5, 4], strokeWidth=1.5).encode(x="x:Q")
            r_alert = alt.Chart(pd.DataFrame({"x": [PSI_ALERT_THRESHOLD]})).mark_rule(color=PALETTE["danger"], strokeDash=[2, 3], strokeWidth=1.7).encode(x="x:Q")
            st.altair_chart(style_altair((bars + r_warn + r_alert).properties(height=280)), width="stretch")

        with c_dist:
            render_section_header("Đối Chiếu Phân Phối Giữa Tập Huấn Luyện Và Lô Hiện Tại", icon="layers")
            ref_feats = mon_res["ref_features"]
            cur_feats = mon_res["cur_features"]
            avail_cols = [c for c in ["word_count", "char_len", "upper_word_ratio", "digit_ratio", "pron_1sg_ratio", "p_Gia"] if c in cur_feats.columns and c in ref_feats.columns]
            col_vi_map = {
                "word_count": "Số từ trong bài",
                "char_len": "Số ký tự trong bài",
                "upper_word_ratio": "Tỷ lệ chữ viết hoa",
                "digit_ratio": "Tỷ lệ chữ số",
                "pron_1sg_ratio": "Tỷ lệ đại từ ngôi thứ nhất",
                "p_Gia": "Xác suất đánh giá giả (p_Gia)",
            }
            cmp_col = st.selectbox("Chọn chỉ số xem phân phối chồng lớp:", options=avail_cols, format_func=lambda x: col_vi_map.get(x, x))
            s_ref = ref_feats[cmp_col].dropna().astype(float)
            s_cur = cur_feats[cmp_col].dropna().astype(float)
            hi = float(np.quantile(s_ref, 0.99)) if cmp_col != "p_Gia" else 1.0
            lo = 0.0
            edges = np.linspace(lo, max(hi, 1e-3), 13)
            h_r, _ = np.histogram(np.clip(s_ref, lo, hi), bins=edges)
            h_c, _ = np.histogram(np.clip(s_cur, lo, hi), bins=edges)
            mids = [f"{edges[i]:.2f}" if hi <= 1.5 else f"{edges[i]:.0f}" for i in range(len(h_r))]
            hist_df = pd.DataFrame(
                {
                    "Moc_bin": mids * 2,
                    "Ty_trong": list(h_r / max(h_r.sum(), 1)) + list(h_c / max(h_c.sum(), 1)),
                    "Tap": ["Tập chuẩn (Train)"] * len(mids) + ["Lô đang kiểm tra"] * len(mids),
                }
            )
            hist_chart = (
                alt.Chart(hist_df)
                .mark_bar(opacity=0.8)
                .encode(
                    x=alt.X("Moc_bin:N", title=col_vi_map.get(cmp_col, cmp_col), axis=alt.Axis(labelAngle=-20)),
                    y=alt.Y("Ty_trong:Q", title="Tỷ trọng phân phối"),
                    color=alt.Color("Tap:N", title="Nhóm dữ liệu", scale=alt.Scale(domain=["Tập chuẩn (Train)", "Lô đang kiểm tra"], range=["#94A3B8", PALETTE["primary"]])),
                    xOffset="Tap:N",
                    tooltip=["Moc_bin", "Tap", alt.Tooltip("Ty_trong:Q", format=".4f")],
                )
                .properties(height=230)
            )
            st.altair_chart(style_altair(hist_chart), width="stretch")

        render_section_header("Bảng Chỉ Số Độ Trôi Chi Tiết & Hành Động Gợi Ý", icon="filter")
        show_cols = ["feature", "mo_ta", "nhom", "n_cur", "ref_mean", "cur_mean", "psi", "jsd", "ks_stat", "alert_level", "status_vi", "hanh_dong"]
        view_df = drift_df[show_cols].copy()
        for nc in ("ref_mean", "cur_mean", "psi", "jsd", "ks_stat"):
            view_df[nc] = view_df[nc].round(4)
        st.dataframe(_style_psi_table(view_df), width="stretch", hide_index=True)

with tab_plan:
    render_section_header("1. Kế Hoạch Giám Sát Dài Hạn Theo Chỉ Số & Tần Suất", icon="shield")
    plan_view = get_monitoring_plan_table().rename(
        columns={
            "Ma_CHI_SO": "Mã",
            "Chi_so_Giam_sat": "Chỉ số giám sát",
            "Nguong_Canh_bao": "Ngưỡng cảnh báo",
            "Tan_suat_Truc_do": "Tần suất đo",
            "Hanh_dong_Khac_phuc": "Hành động xử lý",
        }
    )
    st.dataframe(plan_view, width="stretch", hide_index=True)

    render_section_header("2. Danh Mục 6 Chế Độ Lỗi Vận Hành & Cách Khắc Phục", icon="alert-triangle")
    fm_view = get_failure_modes_table().rename(
        columns={
            "Ma_Che_do": "Mã",
            "Ten_Che_do_Loi": "Tên chế độ lỗi",
            "Nguon_Yeu_cau": "Nhóm kiểm soát",
            "Dau_hieu_Nhan_biet_v1": "Dấu hiệu nhận biết",
            "Hanh_dong_Khac_phuc": "Cách khắc phục",
        }
    )
    st.dataframe(fm_view, width="stretch", hide_index=True)

    render_section_header("3. Chính Sách Huấn Luyện Lại Mô Hình", icon="activity")
    rt_view = get_retraining_policy_table().rename(
        columns={
            "Co_che": "Cơ chế",
            "Tan_suat_Thoi_luong": "Tần suất / Thời lượng",
            "Dieu_kien_Kich_hoat_Thay_the": "Điều kiện kích hoạt",
            "Quy_trinh_Thuc_thi": "Quy trình thực thi",
        }
    )
    st.dataframe(rt_view, width="stretch", hide_index=True)

    bh_csv = B8_DIR / "t46_batch_and_hotel_psi.csv"
    sc_csv = B8_DIR / "t46_prediction_score_drift.csv"
    if bh_csv.exists() and sc_csv.exists():
        render_section_header("4. Kết Quả Đo Độ Trôi Thực Tế Trên Các Lô, Khách Sạn & Xác Suất Dự Đoán", icon="database")
        st.caption("PSI theo 10 lô giả lập, 4 khách sạn OpSpam và 3 lĩnh vực Deception:")
        bh_view = pd.read_csv(bh_csv).round(4).rename(
            columns={
                "axis_type": "Nhóm trục",
                "benchmark": "Bộ dữ liệu",
                "slice_name": "Lát cắt",
                "n_cur": "Số mẫu",
                "psi_word_count": "PSI số từ",
                "psi_char_len": "PSI ký tự",
                "psi_upper_word_ratio": "PSI chữ hoa",
                "psi_digit_ratio": "PSI chữ số",
                "psi_pron_1sg_ratio": "PSI ngôi 1",
                "max_psi": "Max PSI",
                "n_red": "Số biến Đỏ",
                "n_yellow": "Số biến Vàng",
                "verdict_level": "Mức cảnh báo",
            }
        )
        st.dataframe(bh_view, width="stretch", hide_index=True)

        st.caption("PSI của xác suất dự đoán từ Tầng 1 và Tầng 2 trên tập kiểm chứng và mẫu gây trôi:")
        sc_view = pd.read_csv(sc_csv)[["score_type", "benchmark", "slice", "n_cur", "psi", "jsd", "ks_stat", "alert_level"]].round(4).rename(
            columns={
                "score_type": "Loại xác suất",
                "benchmark": "Bộ dữ liệu",
                "slice": "Lát cắt",
                "n_cur": "Số mẫu",
                "psi": "PSI",
                "jsd": "JSD",
                "ks_stat": "KS",
                "alert_level": "Mức cảnh báo",
            }
        )
        st.dataframe(sc_view, width="stretch", hide_index=True)

with tab_errors:
    render_section_header("Phân Tích Lỗi Chuyên Sâu, Hồ Sơ 4 Góc & Điểm Mù Mô Hình (Tập Kiểm Chứng)", icon="alert-triangle")
    err45 = _cached_err45()
    if not err45.get("available"):
        st.info("Chưa có dữ liệu phân tích lỗi trên máy.")
    else:
        st.caption(
            "Tổng hợp phát hiện giải thích vì sao hệ thống vẫn tố oan một số ít khách thật hoặc bỏ sót vài bài giả tinh vi — "
            "giúp đội vận hành biết rõ trường hợp nào nên ưu tiên đẩy sang người duyệt."
        )
        llm_prof = err45["llm_profiles"]
        llm_slices = err45["llm_slices"]
        llm_gz = err45["llm_greyzone"]
        t1_shap = err45["t1_shap"]
        llm_err50 = err45["llm_errors50"]

        if not llm_prof.empty:
            render_section_header("A. Hồ Sơ 4 Nhóm Kết Quả (Vì Sao Đoán Đúng / Tố Oan / Bỏ Sót Ở Mô Hình Chính M2)", icon="layers")
            m2_prof = llm_prof[llm_prof["model"] == "H2_M2_cal_toof"].copy()
            m2_prof["Góc dự đoán"] = m2_prof["quadrant"].map(
                {
                    "TP": "Bắt đúng Giả (TP)",
                    "TN": "Xác nhận đúng Thật (TN)",
                    "FP": "Tố oan Khách thật (FP)",
                    "FN": "Bỏ sót Bài giả (FN)",
                }
            ).fillna(m2_prof["quadrant"])
            show_prof = m2_prof[
                ["benchmark", "Góc dự đoán", "n", "median_p", "median_char_len", "median_rate_1st_sg", "median_rate_digits", "median_rate_superlative", "median_rate_contrast"]
            ].rename(
                columns={
                    "benchmark": "Bộ dữ liệu",
                    "n": "Số ca",
                    "median_p": "Trung vị xác suất Giả",
                    "median_char_len": "Độ dài (ký tự)",
                    "median_rate_1st_sg": "Ngôi 1 (/100 từ)",
                    "median_rate_digits": "Chữ số cụ thể (/100 từ)",
                    "median_rate_superlative": "Từ tột bậc (/100 từ)",
                    "median_rate_contrast": "Từ tương phản (/100 từ)",
                }
            )
            st.dataframe(show_prof.round(3), width="stretch", hide_index=True)
            st.caption(
                "Quy luật rõ rệt: nhóm khách thật bị tố oan (FP) thường viết giàu cảm xúc nhưng thiếu chữ số cụ thể (trung vị 0,000); "
                "ngược lại, nhóm bài giả lọt lưới (FN) viết tiết chế, hầu như không dùng từ khen chê tột bậc (0,000) và khéo cài thêm con số giống người thật."
            )

        c_sl, c_gz = st.columns(2)
        with c_sl:
            if not llm_slices.empty:
                render_section_header("B. Điểm Mù Theo Nhóm Người Viết & Lát Cắt Khó Nhất", icon="filter")
                writer_sub = llm_slices[(llm_slices["slice_col"] == "writer_type") & (llm_slices["model"].isin(["Qwen3B_M0_at05", "H2_M2_cal_toof"]))].copy()
                if not writer_sub.empty:
                    writer_sub["Nhóm người viết"] = writer_sub["slice_val"].map(
                        {
                            "employee": "Nhân viên chuyên ngành viết giả (Điểm mù!)",
                            "turker": "Người viết thuê phổ thông (MTurk)",
                            "turker_or_employee": "Người viết giả đa miền (Nhà hàng/Bác sĩ)",
                            "customer": "Khách hàng thật (Cả 3 lĩnh vực)",
                        }
                    ).fillna(writer_sub["slice_val"])
                    st.dataframe(
                        writer_sub[["Nhóm người viết", "model", "n", "error_rate", "macro_f1", "fpr"]].rename(
                            columns={"model": "Mô hình", "n": "Số bài", "error_rate": "Tỷ lệ sai", "macro_f1": "Macro-F1", "fpr": "Tỷ lệ tố oan"}
                        ).round(4),
                        width="stretch",
                        hide_index=True,
                    )
                st.caption("Bài giả do nhân viên có kinh nghiệm viết (employee) có tỷ lệ lọt lưới 19,6% — cao gấp 4,5 lần bài giả thông thường.")
        with c_gz:
            if not llm_gz.empty:
                render_section_header("C. Hiệu Quả Của Hàng Đợi Vùng Xám Trong Chặn Lỗi", icon="shield")
                gz_sub = llm_gz[llm_gz["model"] == "H2_M2_cal_toof"][
                    ["benchmark", "margin", "queue_rate", "errors_caught_in_gz", "pct_errors_caught", "auto_macro_f1", "auto_fpr"]
                ].rename(
                    columns={
                        "benchmark": "Bộ dữ liệu",
                        "margin": "Biên vùng xám (±)",
                        "queue_rate": "Tỷ lệ đưa vào hàng đợi",
                        "errors_caught_in_gz": "Số ca lỗi giữ lại được",
                        "pct_errors_caught": "% Lỗi được chặn lại",
                        "auto_macro_f1": "Macro-F1 phần tự động",
                        "auto_fpr": "Tố oan phần tự động",
                    }
                )
                st.dataframe(gz_sub.round(4), width="stretch", hide_index=True)

        c_sh, c_er = st.columns(2)
        with c_sh:
            if not t1_shap.empty:
                render_section_header("D. Đặc Trưng Văn Phong Tầng 1 Tác Động Mạnh Nhất (TreeSHAP)", icon="chart-bar")
                st.dataframe(t1_shap.head(10).round(4), width="stretch", hide_index=True)
        with c_er:
            if not llm_err50.empty:
                render_section_header("E. Phân Nhóm 50 Ca Dự Đoán Sai Tiêu Biểu (LLM Hướng 2)", icon="alert-triangle")
                rc_counts = llm_err50["root_cause"].value_counts().reset_index()
                rc_counts.columns = ["Nhóm nguyên nhân lỗi", "Số ca trong 50 mẫu"]
                st.dataframe(rc_counts, width="stretch", hide_index=True)

        err_imgs = [(p, lbl) for lbl, p in err45.get("images", {}).items() if p.exists()]
        if err_imgs:
            with st.expander("Xem các biểu đồ phân tích lỗi và độ quan trọng đặc trưng"):
                e_cols = st.columns(2)
                lbl_map_img = {
                    "t1_shap": "Mức độ tác động đặc trưng Tầng 1 (TreeSHAP)",
                    "t1_confusion": "Ma trận nhầm lẫn & Phân rã lỗi Tầng 1 / Pipeline",
                    "llm_confusion": "Ma trận nhầm lẫn & Lát cắt Tầng 2 LLM Hướng 2",
                    "llm_causes": "Hồ sơ nguyên nhân sai TP/FN/FP/TN (Tầng 2 LLM)",
                }
                for idx, (p_img, k_img) in enumerate(err_imgs):
                    e_cols[idx % 2].image(str(p_img), caption=lbl_map_img.get(k_img, k_img), width="stretch")
