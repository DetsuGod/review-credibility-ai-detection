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
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="Giám sát Drift PSI — DS317", layout="wide")
inject_design_system()

ALERT_COLORS = {
    "GREEN": PALETTE["success"],
    "YELLOW": PALETTE["warning"],
    "RED": PALETTE["danger"],
    "NOT_MEASURABLE": "#94A3B8",
}


@st.cache_data(show_spinner=False)
def _cached_val_split(benchmark: str) -> pd.DataFrame:
    return load_safe_split_df("val", benchmark=benchmark)


@st.cache_data(show_spinner="Đang tính PSI / JSD / KS so với tập `train`...")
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
    title="Giám sát Mô hình, PSI Phân phối & 6 Chế độ Lỗi (Bước 8 — Task 46)",
    subtitle=(
        "Thay PSI theo ngày (S1 không có timestamp) bằng **PSI theo lô giả lập (`0..9`), từng khách sạn (`entity`), "
        "từng lĩnh vực (`domain`) và xác suất `p_AI`/`p_Gia`** — kèm cảnh báo phân cấp `0.10 / 0.25` và quy tắc **`C10 §9 Lỗi 7`**."
    ),
    icon="activity",
    pills=[
        ("Ngưỡng PSI: <0.10 | 0.10-0.25 | >=0.25", "info"),
        ("Tích hợp C10 §9 Lỗi 7 & Lệch lĩnh vực", "success"),
        ("Chỉ đọc train/val (không mở test)", "warn"),
    ],
)

bench = st.radio(
    "Chọn benchmark giám sát (tách biệt tuyệt đối):",
    options=list(VALID_BENCHMARKS),
    format_func=lambda b: BENCHMARK_LABELS[b],
    horizontal=True,
)

c_mode, c_pick, c_opt, c_dl = st.columns([1.8, 1.3, 1.2, 1.1])
val_df = _cached_val_split(bench)

with c_mode:
    src_mode = st.radio(
        "Trục giám sát lô dữ liệu:",
        ["Lô tải lên CSV", "Theo Lô giả lập 0..9 (`val`)", "Theo Khách sạn / Lĩnh vực (`val`)"],
        horizontal=True,
    )

with c_pick:
    if src_mode.startswith("Theo Lô"):
        chosen_batch = st.selectbox("Chọn Lô giả lập (`val`):", options=[str(i) for i in range(10)], format_func=lambda k: f"Lô {k}")
        chosen_group = ""
    elif src_mode.startswith("Theo Khách sạn"):
        if bench == "v1_opspam":
            opts = sorted(val_df.loc[val_df["source"] == "S1", "entity"].dropna().astype(str).unique().tolist())
            chosen_group = st.selectbox("Chọn Khách sạn chưa gặp (`entity`, Ott fold 1):", options=opts)
        else:
            opts = sorted(val_df["domain"].dropna().astype(str).unique().tolist())
            chosen_group = st.selectbox("Chọn Lĩnh vực (`domain`, Deception):", options=opts)
        chosen_batch = "0"
    else:
        st.caption("Kéo thả CSV có cột `text` (và `rating`, `p_AI`, `p_Gia` nếu có) ở dưới.")
        chosen_batch, chosen_group = "0", ""

with c_opt:
    score_live = st.checkbox("Chấm live `p_Gia` (PP #2a 5-seed nếu có checkpoint)", value=True)

with c_dl:
    st.download_button(
        label="Tải CSV mẫu trôi (Probe)",
        data=_cached_probe_csv(bench),
        file_name=f"t46_drift_probe_{bench}.csv",
        mime="text/csv",
        use_container_width=True,
    )

tab_live, tab_plan = st.tabs(
    [
        "Đo PSI / JSD / KS Lô trực tiếp & Cảnh báo",
        "Kế hoạch Bước 8 (§11.1), 6 Chế độ lỗi (§11.2) & Số liệu `v1`",
    ]
)

with tab_live:
    mon_res = None
    if src_mode == "Lô tải lên CSV":
        up = st.file_uploader(
            "Tải lên tệp CSV cần kiểm tra trôi phân phối (`text` bắt buộc; `rating`, `p_AI`, `p_Gia` tùy chọn)",
            type=["csv"],
        )
        if up is not None:
            try:
                up_df = pd.read_csv(up)
                if "text" not in up_df.columns:
                    st.error("Tệp CSV tải lên thiếu cột `text` bắt buộc.")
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
                "Chưa tải tệp CSV — có thể bấm **Tải CSV mẫu trôi (Probe)** để thử kịch bản báo động PSI hoặc xem bản xem trước **Lô giả lập 0** từ `val`."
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
            st.altair_chart(style_altair((bars + r_warn + r_alert).properties(height=280)), use_container_width=True)

        with c_dist:
            render_section_header("Đối chiếu phân phối `train` vs Lô hiện tại", icon="layers")
            ref_feats = mon_res["ref_features"]
            cur_feats = mon_res["cur_features"]
            avail_cols = [c for c in ["word_count", "char_len", "upper_word_ratio", "digit_ratio", "pron_1sg_ratio", "p_Gia"] if c in cur_feats.columns and c in ref_feats.columns]
            cmp_col = st.selectbox("Chọn biến xem histogram chồng lớp:", options=avail_cols)
            s_ref = ref_feats[cmp_col].dropna().astype(float)
            s_cur = cur_feats[cmp_col].dropna().astype(float)
            # Clip at 99th pct of ref for crisp readability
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
                    "Tap": ["Tham chiếu train"] * len(mids) + ["Lô hiện tại"] * len(mids),
                }
            )
            hist_chart = (
                alt.Chart(hist_df)
                .mark_bar(opacity=0.8)
                .encode(
                    x=alt.X("Moc_bin:N", title=cmp_col, axis=alt.Axis(labelAngle=-20)),
                    y=alt.Y("Ty_trong:Q", title="Tỷ trọng phân phối"),
                    color=alt.Color("Tap:N", scale=alt.Scale(domain=["Tham chiếu train", "Lô hiện tại"], range=["#94A3B8", PALETTE["primary"]])),
                    xOffset="Tap:N",
                    tooltip=["Moc_bin", "Tap", alt.Tooltip("Ty_trong:Q", format=".4f")],
                )
                .properties(height=230)
            )
            st.altair_chart(style_altair(hist_chart), use_container_width=True)

        render_section_header("Bảng chỉ số Trôi phân phối chi tiết (PSI · JSD · KS-test & Hành động)", icon="filter")
        show_cols = ["feature", "mo_ta", "nhom", "n_cur", "ref_mean", "cur_mean", "psi", "jsd", "ks_stat", "alert_level", "status_vi", "hanh_dong"]
        view_df = drift_df[show_cols].copy()
        for nc in ("ref_mean", "cur_mean", "psi", "jsd", "ks_stat"):
            view_df[nc] = view_df[nc].round(4)
        st.dataframe(_style_psi_table(view_df), use_container_width=True, hide_index=True)

with tab_plan:
    render_section_header("1. Kế hoạch Giám sát (§11.1 — Đồng bộ Đổi dữ liệu T2 & PRE_REGISTRATION v1)", icon="shield")
    st.dataframe(get_monitoring_plan_table(), use_container_width=True, hide_index=True)

    render_section_header("2. Danh mục 6 Chế độ Lỗi & Hành động Khắc phục (§11.2 + Lệch lĩnh vực)", icon="alert-triangle")
    st.dataframe(get_failure_modes_table(), use_container_width=True, hide_index=True)

    render_section_header("3. Cơ chế Huấn luyện lại (Định kỳ · Kích hoạt · Champion–Challenger)", icon="activity")
    st.dataframe(get_retraining_policy_table(), use_container_width=True, hide_index=True)

    bh_csv = B8_DIR / "t46_batch_and_hotel_psi.csv"
    sc_csv = B8_DIR / "t46_prediction_score_drift.csv"
    if bh_csv.exists() and sc_csv.exists():
        render_section_header("4. Ảnh chụp số liệu PSI thực đo trên `v1` (`06_Results/b8_giam_sat/`)", icon="database")
        c_b1, c_b2 = st.columns(2)
        with c_b1:
            st.caption("**PSI theo 10 lô giả lập, 4 khách sạn OpSpam & 3 lĩnh vực Deception:**")
            st.dataframe(pd.read_csv(bh_csv).round(4), use_container_width=True, hide_index=True)
        with c_b2:
            st.caption("**PSI điểm dự đoán `p_AI` (T1) & `p_Gia` (T2 `PP #2a`) trên `val` & probe:**")
            sc_view = pd.read_csv(sc_csv)[["score_type", "benchmark", "slice", "n_cur", "psi", "jsd", "ks_stat", "alert_level"]]
            st.dataframe(sc_view.round(4), use_container_width=True, hide_index=True)
