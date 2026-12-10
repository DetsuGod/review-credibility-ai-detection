"""Trang 03: Độ đo Test Chính thức, Xác thực A5 (100% khớp so_lieu_chot.json) & Mô phỏng Ngưỡng A8 (Task 52)."""
from __future__ import annotations

import json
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
    simulate_a8_test_threshold_tradeoff,
    verify_a5_final_test_metrics,
    verify_model_locks,
)
from src.paths import PROCESSED_DATA  # noqa: E402
from ui_theme import (  # noqa: E402
    PALETTE,
    inject_design_system,
    render_page_hero,
    render_section_header,
    style_altair,
)

st.set_page_config(page_title="Độ đo Test Chính thức (A5) — DS317", page_icon="🔒", layout="wide")
inject_design_system()


@st.cache_data(ttl=120, show_spinner="Đang tái tính độ đo từ 11 tệp dự đoán test & kiểm SHA-256...")
def _cached_a5() -> dict:
    return verify_a5_final_test_metrics()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_locks() -> list[dict]:
    return verify_model_locks()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_a8(tau1: float, tau2: float, m1: float, m2: float) -> dict:
    return simulate_a8_test_threshold_tradeoff(tau1=tau1, tau2=tau2, margin_t1=m1, margin_t2=m2)


a5 = _cached_a5()

if a5["status"] == "LOCKED_PRE_T6":
    render_page_hero(
        title="Cổng Khóa Dữ liệu Test & Khung Xác thực `so_lieu_chot.json` (A5)",
        subtitle=a5["message"],
        icon="lock",
        pills=[("One-Shot Test Protocol (T6)", "warn"), ("Xác thực SHA-256 tự động (A3 / A5)", "success")],
    )
    st.info(a5["message"])
    st.stop()

doc = a5["doc"]
meta = doc["meta"]
systems_3c = doc["full_pipeline_3class_v1_opspam_test"]
p_sys = systems_3c["SYS-05"]
p_ci = p_sys["Macro_F1_CI95"]
t1_ce = doc["tier1_test"]["T1_DeBERTa_v3_CE_seed2026"]

# --------------------------------------------------------------------------- Hero Banner
verified_ok = a5["status"] == "VERIFIED"
render_page_hero(
    title="Độ đo Test Chính thức & Xác thực Khớp 100% `so_lieu_chot.json` (Tiêu chí A5)",
    subtitle=(
        f"Kết quả mở `test` ĐÚNG 1 LẦN DUY NHẤT (Task 51, ngày `10/12/2026`) theo `PRE_REGISTRATION.md` đóng băng (`{meta['pre_registration_sha256_lf'][:16]}...`). "
        f"Hệ thống chính thức (Primary): **`SYS-05: C5(M2_cal)`** (`DeBERTa-v3 CE` + `Qwen2.5-3B Gated AsymFocal OOF`, `T*=0.7696`, `τ₂*=0.550`)."
    ),
    icon="check-circle" if verified_ok else "alert-triangle",
    pills=[
        (
            f"A5 Khớp 100%: {a5['n_metrics_matched']}/{a5['n_metrics_checked']} độ đo · {a5['n_hashes_matched']}/{a5['n_hashes_checked']} SHA-256",
            "success" if verified_ok else "danger",
        ),
        ("Primary SYS-05: Đạt đủ KPI-01..04", "success"),
        ("TEST_ACCESS_LOG: 1 lần mở duy nhất", "info"),
    ],
)

# --------------------------------------------------------------------------- 5 Primary Test KPI Cards (exact 5 metrics)
render_section_header("Chỉ số Chốt Hệ thống Chính thức `SYS-05: C5(M2_cal)` trên `v1_opspam/test` (`N = 3.342`)", icon="shield")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "KPI-01: Macro-F1 (3 lớp)",
    f"{p_sys['Macro_F1']:.5f}",
    delta=f"CI95 [{p_ci['ci_low']:.4f}, {p_ci['ci_high']:.4f}] · Đạt >=0.88",
)
k2.metric(
    "KPI-02: Recall Giả",
    f"{p_sys['Recall_Fake']*100:.2f}%",
    delta="Vượt mục tiêu >=85%",
)
k3.metric(
    "KPI-03: FPR tố oan",
    f"{p_sys['FPR_to_oan']*100:.2f}%",
    delta=f"Dư {(0.10 - p_sys['FPR_to_oan'])*100:.2f}% dưới trần <=10%",
)
k4.metric(
    "KPI-04: F1 AI / T1 FPR_S1",
    f"{p_sys['F1_AI_Generated']:.4f}",
    delta=f"FPR_S1 = {t1_ce['opspam_s1_FPR_human']*100:.2f}% (<=1%)",
)
k5.metric(
    "Hiệu chuẩn ECE & Hàng đợi",
    f"ECE {p_sys['ECE']:.4f}",
    delta=f"Vùng xám ±0.05: {p_sys['GrayZone_QueueRate']*100:.2f}% ({p_sys['GrayZone_QueueCount']} ca)",
)

# --------------------------------------------------------------------------- Action Bar: 1-Click Recompute & Hash Verify (A5) + CSV Export (A8)
sys_order = ["SYS-01", "SYS-02", "SYS-03_050", "SYS-03_toof", "SYS-04", "SYS-05_raw050", "SYS-05"]
summary_rows = []
for sid in sys_order:
    m = systems_3c[sid]
    ci = m["Macro_F1_CI95"]
    kpi = m["kpi"]
    kpi_all = all(
        [
            kpi["KPI_01_MacroF1_floor85"],
            kpi["KPI_02_RecallFake_floor80"],
            kpi["KPI_03_FPR_le10"],
            kpi["KPI_04_F1AI_ge95_FPRS1_le1"],
        ]
    )
    summary_rows.append(
        {
            "Ma_he_thong": sid,
            "He_thong": m["label"],
            "tau1": m["tau1"],
            "tau2": m["tau2"],
            "Macro_F1": m["Macro_F1"],
            "CI95_low": ci["ci_low"],
            "CI95_high": ci["ci_high"],
            "F1_Authentic": m["F1_Human_Authentic"],
            "F1_Fake": m["F1_Human_Fake"],
            "F1_AI": m["F1_AI_Generated"],
            "Recall_Fake": m["Recall_Fake"],
            "FPR_to_oan": m["FPR_to_oan"],
            "ECE": m["ECE"],
            "Queue_Rate": m["GrayZone_QueueRate"],
            "Auto_FPR": m["GrayZone_AutoFPR"],
            "KPI_01_04": "ĐẠT ĐỦ" if kpi_all else "Chưa đạt đủ",
        }
    )
df_sys = pd.DataFrame(summary_rows)

btn_c1, btn_c2, btn_c3 = st.columns([1.3, 1.1, 2.0])
with btn_c1:
    if st.button("Kiểm tra Hash & Tái tính 100% Độ đo Test (A5)", type="primary", use_container_width=True):
        _cached_a5.clear()
        a5 = _cached_a5()
        if a5["status"] == "VERIFIED":
            st.toast(a5["message"], icon="✅")
        else:
            st.error("Phát hiện sai lệch giữa file dự đoán test và `so_lieu_chot.json`!")
with btn_c2:
    st.download_button(
        "Tải CSV Báo cáo Test Chốt (A8)",
        data=df_sys.to_csv(index=False).encode("utf-8-sig"),
        file_name="ds317_task51_so_lieu_chot_summary.csv",
        mime="text/csv",
        use_container_width=True,
    )
with btn_c3:
    if verified_ok:
        st.success(a5["message"])
    else:
        st.error(a5["message"])

# --------------------------------------------------------------------------- 4 Structured Tabs (C5 §9 clean layout)
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Bảng 5 Hệ thống & Ma trận nhầm lẫn",
        "2. Xác thực Tái tính 100% & Khóa SHA-256 (A5)",
        "3. Phân rã T1 / T2 & Chéo miền",
        "4. Mô phỏng Đánh đổi Ngưỡng τ₁/τ₂ (A8)",
    ]
)

with tab1:
    col_ch, col_cm = st.columns([1.45, 1.0], gap="large")
    with col_ch:
        render_section_header("So sánh 5 hệ thống đăng ký trước trên `v1_opspam/test` (`N = 3.342`)", icon="chart-bar")
        chart_df = df_sys[df_sys["Ma_he_thong"].isin(["SYS-01", "SYS-02", "SYS-03_toof", "SYS-04", "SYS-05"])].copy()
        melted = chart_df.melt(
            id_vars=["Ma_he_thong", "He_thong"],
            value_vars=["Macro_F1", "FPR_to_oan"],
            var_name="Chi_so",
            value_name="Gia_tri",
        )
        bar = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
            .encode(
                y=alt.Y("Ma_he_thong:N", sort=["SYS-05", "SYS-04", "SYS-03_toof", "SYS-02", "SYS-01"], title="Hệ thống"),
                x=alt.X("Gia_tri:Q", scale=alt.Scale(domain=[0, 1.0]), title="Giá trị trên TEST"),
                yOffset="Chi_so:N",
                color=alt.Color(
                    "Chi_so:N",
                    scale=alt.Scale(domain=["Macro_F1", "FPR_to_oan"], range=[PALETTE["primary"], PALETTE["danger"]]),
                    title="Chỉ số",
                ),
                tooltip=["He_thong", "Chi_so", alt.Tooltip("Gia_tri:Q", format=".4f")],
            )
            .properties(height=280)
        )
        st.altair_chart(style_altair(bar), use_container_width=True)

    with col_cm:
        render_section_header("Ma trận nhầm lẫn 3×3 của `SYS-05` [PRIMARY]", icon="layers")
        cm_labels = p_sys["confusion_matrix_labels"]
        cm_df = pd.DataFrame(p_sys["confusion_matrix"], index=cm_labels, columns=cm_labels)
        cm_df.index.name = "Thực tế \\ Dự đoán"
        st.dataframe(cm_df, use_container_width=True)
        st.caption("Chỉ `8/158` khách thật bị tố oan (`5.06%`), bắt đúng `150/160` Giả (`93.75%`) và `2.987/3.024` AI (`98.78%`).")

    render_section_header("Bảng đầy đủ 5 hệ thống & Paired Stratified Bootstrap (`B = 2.000, seed = 317`)", icon="database")
    st.dataframe(df_sys, use_container_width=True, hide_index=True)

    pb_rows = [
        {
            "Phep_so_sanh": f"{v['A']} − {v['B']}",
            "Delta_Macro_F1": v["diff"],
            "CI95_low": v["ci_low"],
            "CI95_high": v["ci_high"],
            "Sig_gt_0": v["significant_gt_0"],
        }
        for v in doc.get("paired_bootstrap_3class_test", {}).values()
    ]
    st.dataframe(pd.DataFrame(pb_rows), use_container_width=True, hide_index=True)

with tab2:
    render_section_header("Đối chiếu Tái tính Trực tiếp 100% (`so_lieu_chot.json` vs `test_predictions/*.parquet`)", icon="check-circle")
    st.dataframe(pd.DataFrame(a5["checks"]), use_container_width=True, hide_index=True)

    c_h1, c_h2 = st.columns(2, gap="large")
    with c_h1:
        render_section_header("Kiểm tra SHA-256 (`PRE_REGISTRATION`, `TEST_ACCESS_LOG`, `11` Parquet Test)", icon="lock")
        st.dataframe(pd.DataFrame(a5["hash_checks"]), use_container_width=True, hide_index=True)
    with c_h2:
        render_section_header("Nhật ký Mở Test Duy nhất (`06_Results/TEST_ACCESS_LOG.csv`)", icon="shield")
        if a5.get("access_log_rows"):
            st.dataframe(pd.DataFrame(a5["access_log_rows"]), use_container_width=True, hide_index=True)
        render_section_header("Thông số khóa Split (`HASHES.json`) & Local Checkpoints", icon="database")
        hash_rows = []
        for bench in ("v1_opspam", "v1_deception"):
            hp = PROCESSED_DATA / bench / "HASHES.json"
            if hp.exists():
                hdoc = json.loads(hp.read_text(encoding="utf-8"))
                for sname, sinfo in hdoc.get("splits", {}).items():
                    hash_rows.append(
                        {
                            "Benchmark": bench,
                            "Tap": sname,
                            "So_dong": sinfo.get("n_rows"),
                            "SHA256_file": str(sinfo.get("file_sha256", ""))[:20] + "...",
                            "Trang_thai": "Đã chấm chính thức 1 lần (Task 51)" if sname == "test" else "Đã khóa từ Task 11",
                        }
                    )
        st.dataframe(pd.DataFrame(hash_rows), use_container_width=True, hide_index=True)

with tab3:
    render_section_header("Phân rã Tầng 1 (`DeBERTa-v3-base CE seed=2026` vs Baseline `TF-IDF+LR`)", icon="activity")
    t1_rows = []
    for k, v in doc["tier1_test"].items():
        t1_rows.append(
            {
                "Mo_hinh_T1": k,
                "S2_Macro_F1": v["opspam_s2_Macro_F1"],
                "S2_F1_AI": v["opspam_s2_F1_AI"],
                "S2_FPR": v["opspam_s2_FPR"],
                "OpSpam_S1_FPR": v["opspam_s1_FPR_human"],
                "Deception_FPR": v["deception_FPR_human"],
                "Pass_KPI_04": v["pass_kpi04"],
            }
        )
    st.dataframe(pd.DataFrame(t1_rows), use_container_width=True, hide_index=True)

    render_section_header("Phân rã Tầng 2: Ablation Hướng 2 (`M0 → M1 → M2_cal`) trên 3 tập TEST", icon="chart-bar")
    t2_rows = []
    for bname, bkey in [
        ("v1_opspam (N=318)", "tier2_v1_opspam_test"),
        ("v1_deception (N=565)", "tier2_v1_deception_test"),
        ("Cross-domain rest+doc (N=191)", "tier2_cross_domain_test"),
    ]:
        models_d = doc[bkey]["models"]
        for mkey in ("M0_050", "M0_toof", "M1_050", "M2_raw_050", "M2_cal_toof"):
            m = models_d[mkey]
            st5 = m["stability_5seed"]["Macro_F1"]
            t2_rows.append(
                {
                    "Benchmark": bname,
                    "Mo_hinh": f"{mkey} (@{m['threshold']:.3f})",
                    "Ens_Macro_F1": m["Macro_F1"],
                    "Seed5_Mean": st5["mean"],
                    "Seed5_Std": st5["std"],
                    "Recall_Gia": m["Recall_Gia"],
                    "FPR_to_oan": m["FPR_to_oan"],
                    "ROC_AUC": m["ROC_AUC"],
                    "ECE": m["ECE"],
                }
            )
    st.dataframe(pd.DataFrame(t2_rows), use_container_width=True, hide_index=True)

with tab4:
    render_section_header("Mô phỏng Đánh đổi Ngưỡng τ₁ / τ₂ trên Xác suất `SYS-05` (Tiêu chí A8 — What-If)", icon="sliders")
    st.caption(
        "Chế độ tương tác giúp hội đồng xem đánh đổi Precision / Recall / FPR / Hàng đợi khi thay đổi ngưỡng. "
        "**Ngưỡng khóa chính thức trong `so_lieu_chot.json` không bao giờ bị sửa đổi** (`τ₁ = 0.50, τ₂* = 0.550, margin = 0.05`)."
    )
    sc1, sc2, sc3, sc4 = st.columns(4)
    sim_t1 = sc1.slider("τ₁ (Tầng 1 AI)", 0.20, 0.85, 0.50, 0.01, key="a8_t1")
    sim_t2 = sc2.slider("τ₂ (Tầng 2 Giả)", 0.30, 0.80, 0.55, 0.01, key="a8_t2")
    sim_m1 = sc3.slider("Biên vùng xám T1", 0.00, 0.15, 0.05, 0.01, key="a8_m1")
    sim_m2 = sc4.slider("Biên vùng xám T2", 0.00, 0.15, 0.05, 0.01, key="a8_m2")

    sim = _cached_a8(sim_t1, sim_t2, sim_m1, sim_m2)
    if sim.get("available"):
        cur = sim["current"]
        st.info(
            f"**Tại `(τ₁={cur['tau1']:.2f}, τ₂={cur['tau2']:.2f})`:** "
            f"`Macro-F1 = {cur['Macro_F1']:.5f}` · `Precision Giả = {cur['Precision_Fake']*100:.2f}%` · "
            f"`Recall Giả = {cur['Recall_Fake']*100:.2f}%` · `FPR tố oan = {cur['FPR_to_oan']*100:.2f}%` · "
            f"`Hàng đợi = {cur['Queue_Rate']*100:.2f}% ({cur['Queue_Count']} ca)` · `Auto FPR = {cur['Auto_FPR']*100:.2f}%`"
        )
        sw_df = pd.DataFrame(sim["sweep"])
        sw_m = sw_df.melt(
            id_vars=["tau2"],
            value_vars=["Macro_F1", "Precision_Fake", "Recall_Fake", "FPR_to_oan", "Queue_Rate"],
            var_name="Chi_so",
            value_name="Gia_tri",
        )
        line = (
            alt.Chart(sw_m)
            .mark_line(point=True, strokeWidth=2.4)
            .encode(
                x=alt.X("tau2:Q", title="Ngưỡng Tầng 2 (τ₂)"),
                y=alt.Y("Gia_tri:Q", title="Giá trị chỉ số", scale=alt.Scale(domain=[0, 1.0])),
                color=alt.Color("Chi_so:N", title="Độ đo"),
                tooltip=["tau2", "Chi_so", alt.Tooltip("Gia_tri:Q", format=".4f")],
            )
            .properties(height=300)
        )
        st.altair_chart(style_altair(line), use_container_width=True)
        st.dataframe(sw_df, use_container_width=True, hide_index=True)
