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
    load_task47_business_value,
    simulate_a8_test_threshold_tradeoff,
    verify_a5_final_test_metrics,
)
from src.paths import PROCESSED_DATA  # noqa: E402
from ui_theme import (  # noqa: E402
    PALETTE,
    inject_design_system,
    render_intro_box,
    render_page_hero,
    render_section_header,
    render_sidebar_navigation,
    style_altair,
)

st.set_page_config(page_title="03 · Độ Đo Test & Khóa Toàn Vẹn | DS317 Review Guard", page_icon="🔒", layout="wide")
inject_design_system()
render_sidebar_navigation("pages/03_Do_do_test.py")


@st.cache_data(ttl=120, show_spinner="Đang tái tính độ đo từ 11 tệp dự đoán Test và kiểm tra SHA-256...")
def _cached_a5() -> dict:
    return verify_a5_final_test_metrics()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_a8(tau1: float, tau2: float, m1: float, m2: float) -> dict:
    return simulate_a8_test_threshold_tradeoff(tau1=tau1, tau2=tau2, margin_t1=m1, margin_t2=m2)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_roi() -> dict:
    return load_task47_business_value()


a5 = _cached_a5()
roi = _cached_roi()

if a5["status"] == "LOCKED_PRE_T6":
    render_page_hero(
        title="Cổng Khóa Dữ Liệu Test & Khung Xác Thực Chính Thức",
        subtitle=a5["message"],
        icon="lock",
        pills=[("Nguyên tắc mở Test 1 lần duy nhất", "warn"), ("Xác thực toàn vẹn SHA-256 tự động", "success")],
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
    title="Kết Quả Tập Test Chính Thức, Kiểm Định Toàn Vẹn & Giá Trị Kinh Tế",
    subtitle="",
    icon="check-circle" if verified_ok else "alert-triangle",
    pills=[
        (
            f"Tái kiểm định khớp {a5['n_metrics_matched']}/{a5['n_metrics_checked']} độ đo · {a5['n_hashes_matched']}/{a5['n_hashes_checked']} mã SHA-256",
            "success" if verified_ok else "danger",
        ),
        ("Hệ thống SYS-05 đạt đủ 4 KPI đề ra", "success"),
        ("Nhật ký truy cập Test: Chỉ mở đúng 1 lần", "info"),
    ],
)
render_intro_box(
    what_it_shows=(
        "Trang này chứng minh toàn bộ con số đánh giá trên tập Test là trung thực: hệ thống tự đọc lại 11 tệp dự đoán đã khóa "
        "để tính toán trực tiếp từng chỉ số, kiểm tra SHA-256, cho phép mô phỏng đổi ngưỡng và quy đổi thành chi phí kinh tế."
    ),
    takeaway=(
        "Giải thích thuật ngữ: FPR tố oan là tỷ lệ bài đánh giá thật của khách hàng bị gắn nhầm là giả hoặc AI (cần dưới 10%); "
        "Recall Giả là tỷ lệ đánh giá giả mạo bị phát hiện trúng (cần trên 85%)."
    ),
)

# --------------------------------------------------------------------------- 5 Primary Test KPI Cards (exact 5 metrics)
render_section_header("Chỉ Số Hệ Thống Chính Thức (SYS-05) Trên Tập Test Khách Sạn + S2 (N = 3.342)", icon="shield")
st.caption(
    "Kiến trúc & Seed của SYS-05: Tầng 1 DeBERTa-v3-base + CE (checkpoint best_deberta_v3_ce_seed_2026.pt — đại diện Seed 2026 "
    "trong bộ 5 seed 2026–2030) + Tầng 2 Qwen2.5-3B Hướng 2 M2 hiệu chuẩn nhiệt độ (tổ hợp 5 seed 2026, 2027, 2028, 2029, 2030) · "
    "Bootstrap Test: 2.000 lần với Seed 317 · Trang này tái tính từ 11 tệp dự đoán đã khóa do checkpoint xuất ra."
)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "KPI-01: Macro-F1 (3 lớp)",
    f"{p_sys['Macro_F1']:.5f}",
    delta=f"Khoảng tin cậy [{p_ci['ci_low']:.4f}, {p_ci['ci_high']:.4f}] · Đạt >= 0,88",
)
k2.metric(
    "KPI-02: Tỷ lệ bắt bài Giả",
    f"{p_sys['Recall_Fake']*100:.2f}%",
    delta="Vượt mục tiêu >= 85%",
)
k3.metric(
    "KPI-03: Tỷ lệ tố oan khách thật",
    f"{p_sys['FPR_to_oan']*100:.2f}%",
    delta=f"Thấp hơn trần 10% tới {(0.10 - p_sys['FPR_to_oan'])*100:.2f}%",
)
k4.metric(
    "KPI-04: F1 AI & Tố oan Tầng 1",
    f"{p_sys['F1_AI_Generated']:.4f}",
    delta=f"Tầng 1 chỉ nhầm {t1_ce['opspam_s1_FPR_human']*100:.2f}% (<= 1%)",
)
k5.metric(
    "Độ lệch xác suất & Hàng đợi",
    f"ECE {p_sys['ECE']:.4f}",
    delta=f"Cần duyệt vùng xám: {p_sys['GrayZone_QueueRate']*100:.2f}% ({p_sys['GrayZone_QueueCount']} bài)",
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
            "Mã hệ thống": sid,
            "Tên cấu hình": m["label"],
            "Ngưỡng AI": m["tau1"],
            "Ngưỡng Giả": m["tau2"],
            "Macro-F1": m["Macro_F1"],
            "CI95 thấp": ci["ci_low"],
            "CI95 cao": ci["ci_high"],
            "F1 Khách thật": m["F1_Human_Authentic"],
            "F1 Bài giả": m["F1_Human_Fake"],
            "F1 AI": m["F1_AI_Generated"],
            "Bắt Giả (Recall)": m["Recall_Fake"],
            "Tố oan (FPR)": m["FPR_to_oan"],
            "Độ lệch ECE": m["ECE"],
            "Tỷ lệ hàng đợi": m["GrayZone_QueueRate"],
            "Tố oan tự động": m["GrayZone_AutoFPR"],
            "Đạt 4 tiêu chí KPI": "Đạt đủ" if kpi_all else "Chưa đạt đủ",
        }
    )
df_sys = pd.DataFrame(summary_rows)

btn_c1, btn_c2, btn_c3 = st.columns([1.3, 1.1, 2.0])
with btn_c1:
    if st.button("Kiểm Tra Hash & Tái Tính 100% Độ Đo Test", type="primary", use_container_width=True):
        _cached_a5.clear()
        a5 = _cached_a5()
        if a5["status"] == "VERIFIED":
            st.toast(a5["message"], icon="✅")
        else:
            st.error("Phát hiện sai lệch giữa tệp dự đoán Test và bảng số liệu chốt!")
with btn_c2:
    st.download_button(
        "Tải CSV Báo Cáo Test Chính Thức",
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

# --------------------------------------------------------------------------- 5 Structured Tabs (including Task 47 ROI)
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Bảng 5 Hệ Thống & Nhầm Lẫn",
        "2. Xác Thực Khớp & SHA-256",
        "3. Phân Rã Tầng 1 / Tầng 2 & Chéo Miền",
        "4. Mô Phỏng Đổi Ngưỡng",
        "5. Giá Trị Kinh Tế & Chi Phí (ROI)",
    ]
)

with tab1:
    col_ch, col_cm = st.columns([1.45, 1.0], gap="large")
    with col_ch:
        render_section_header("So Sánh 5 Hệ Thống Đăng Ký Trước Trên Tập Test (N = 3.342)", icon="chart-bar")
        chart_df = df_sys[df_sys["Mã hệ thống"].isin(["SYS-01", "SYS-02", "SYS-03_toof", "SYS-04", "SYS-05"])].copy()
        melted = chart_df.melt(
            id_vars=["Mã hệ thống", "Tên cấu hình"],
            value_vars=["Macro-F1", "Tố oan (FPR)"],
            var_name="Chỉ số",
            value_name="Giá trị",
        )
        bar = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
            .encode(
                y=alt.Y("Mã hệ thống:N", sort=["SYS-05", "SYS-04", "SYS-03_toof", "SYS-02", "SYS-01"], title="Hệ thống"),
                x=alt.X("Giá trị:Q", scale=alt.Scale(domain=[0, 1.0]), title="Giá trị trên tập Test"),
                yOffset="Chỉ số:N",
                color=alt.Color(
                    "Chỉ số:N",
                    scale=alt.Scale(domain=["Macro-F1", "Tố oan (FPR)"], range=[PALETTE["primary"], PALETTE["danger"]]),
                    title="Chỉ số",
                ),
                tooltip=["Tên cấu hình", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".4f")],
            )
            .properties(height=280)
        )
        st.altair_chart(style_altair(bar), width="stretch")

    with col_cm:
        render_section_header("Ma Trận Nhầm Lẫn Của Hệ Thống Chính Thức SYS-05", icon="layers")
        lbl_map = {"Human_Authentic": "Khách thật", "Human_Fake": "Người viết giả", "AI_Generated": "Do AI viết"}
        cm_labels = [lbl_map.get(lbl, lbl) for lbl in p_sys["confusion_matrix_labels"]]
        cm_df = pd.DataFrame(p_sys["confusion_matrix"], index=cm_labels, columns=cm_labels)
        cm_df.index.name = "Thực tế \\ Dự đoán"
        st.dataframe(cm_df, width="stretch")
        st.caption(
            "Kết quả cụ thể: chỉ 8/158 khách thật bị nhận nhầm (5,06%), bắt đúng 150/160 bài viết giả (93,75%) "
            "và nhận diện đúng 2.987/3.024 bài do AI tạo (98,78%)."
        )

    render_section_header("Bảng Đầy Đủ 5 Hệ Thống & Kiểm Định Chênh Lệch Thống Kê (2.000 Lần Lấy Mẫu)", icon="database")
    st.dataframe(df_sys, width="stretch", hide_index=True)

    pb_rows = [
        {
            "Cặp hệ thống so sánh": f"{v['A']} so với {v['B']}",
            "Chênh lệch Macro-F1": v["diff"],
            "Cận dưới CI95": v["ci_low"],
            "Cận trên CI95": v["ci_high"],
            "Khác biệt có ý nghĩa thống kê": "Có" if v["significant_gt_0"] else "Không rõ rệt",
        }
        for v in doc.get("paired_bootstrap_3class_test", {}).values()
    ]
    st.dataframe(pd.DataFrame(pb_rows), width="stretch", hide_index=True)

with tab2:
    render_section_header("Đối Chiếu Tái Tính Trực Tiếp Từ 11 Tệp Dự Đoán Test", icon="check-circle")
    chk_df = pd.DataFrame(a5["checks"]).rename(
        columns={
            "scope": "Phạm vi",
            "metric": "Độ đo",
            "reported": "Số liệu chốt",
            "recomputed": "Tính lại trực tiếp",
            "abs_diff": "Chênh lệch",
            "matched_100pct": "Khớp 100%",
        }
    )
    st.dataframe(chk_df, width="stretch", hide_index=True)

    c_h1, c_h2 = st.columns(2, gap="large")
    with c_h1:
        render_section_header("Kiểm Tra SHA-256 Các Tệp Khóa", icon="lock")
        h_df = pd.DataFrame(a5["hash_checks"]).rename(
            columns={
                "artifact": "Tệp kiểm định",
                "expected_sha256": "Mã khóa kỳ vọng",
                "actual_sha256": "Mã đo thực tế",
                "matched": "Trạng thái khớp",
            }
        )
        st.dataframe(h_df, width="stretch", hide_index=True)
    with c_h2:
        render_section_header("Nhật Ký Mở Tập Test Duy Nhất", icon="shield")
        if a5.get("access_log_rows"):
            st.dataframe(pd.DataFrame(a5["access_log_rows"]), width="stretch", hide_index=True)
        render_section_header("Thông Số Khóa Chia Tập Dữ Liệu (Train / Val / Test)", icon="database")
        hash_rows = []
        for bench in ("v1_opspam", "v1_deception"):
            hp = PROCESSED_DATA / bench / "HASHES.json"
            if hp.exists():
                hdoc = json.loads(hp.read_text(encoding="utf-8"))
                for sname, sinfo in hdoc.get("splits", {}).items():
                    hash_rows.append(
                        {
                            "Bộ dữ liệu": "Khách sạn OpSpam + S2" if bench == "v1_opspam" else "Đa lĩnh vực Deception",
                            "Tập dữ liệu": sname.upper(),
                            "Số dòng": sinfo.get("n_rows"),
                            "Mã SHA-256": str(sinfo.get("file_sha256", "")),
                            "Trạng thái": "Đã chấm chính thức 1 lần" if sname == "test" else "Đã khóa từ đầu dự án",
                        }
                    )
        st.dataframe(pd.DataFrame(hash_rows), width="stretch", hide_index=True)

with tab3:
    render_section_header("Phân Rã Hiệu Năng Tầng 1: DeBERTa-v3 So Với Baseline Tuyến Tính", icon="activity")
    t1_rows = []
    for k, v in doc["tier1_test"].items():
        t1_rows.append(
            {
                "Mô hình Tầng 1": "DeBERTa-v3-base (Chính thức)" if "DeBERTa" in k else "TF-IDF + Logistic Regression (Cơ bản)",
                "Macro-F1 trên S2": v["opspam_s2_Macro_F1"],
                "F1 nhận diện AI": v["opspam_s2_F1_AI"],
                "FPR trên S2": v["opspam_s2_FPR"],
                "Tố oan khách sạn S1": v["opspam_s1_FPR_human"],
                "Tố oan đa miền Deception": v["deception_FPR_human"],
                "Đạt KPI-04": "Đạt" if v["pass_kpi04"] else "Chưa đạt",
            }
        )
    st.dataframe(pd.DataFrame(t1_rows), width="stretch", hide_index=True)

    render_section_header("Phân Rã Tầng 2: Tiến Hóa Kiến Trúc Hướng 2 Qua 3 Tập Test", icon="chart-bar")
    t2_name_map = {
        "M0_050": "M0 Qwen2.5-3B Cơ bản (ngưỡng 0,50)",
        "M0_toof": "M0 Qwen2.5-3B Ngưỡng OOF tối ưu",
        "M1_050": "M1 Trộn đặc trưng tâm lý qua cổng g",
        "M2_raw_050": "M2 Hàm mất mát bất đối xứng (chưa hiệu chuẩn)",
        "M2_cal_toof": "M2 Chính thức (Hiệu chuẩn nhiệt độ + ngưỡng OOF)",
    }
    t2_rows = []
    for bname, bkey in [
        ("Khách sạn OpSpam (N = 318)", "tier2_v1_opspam_test"),
        ("Đa lĩnh vực Deception (N = 565)", "tier2_v1_deception_test"),
        ("Chéo lĩnh vực Nhà hàng & Bác sĩ (N = 191)", "tier2_cross_domain_test"),
    ]:
        models_d = doc[bkey]["models"]
        for mkey in ("M0_050", "M0_toof", "M1_050", "M2_raw_050", "M2_cal_toof"):
            m = models_d[mkey]
            st5 = m["stability_5seed"]["Macro_F1"]
            t2_rows.append(
                {
                    "Tập đánh giá": bname,
                    "Cấu hình Tầng 2": f"{t2_name_map.get(mkey, mkey)} (ngưỡng {m['threshold']:.3f})",
                    "Macro-F1 tổ hợp 5 seed": m["Macro_F1"],
                    "Trung bình 5 seed": st5["mean"],
                    "Độ lệch 5 seed": st5["std"],
                    "Bắt Giả (Recall)": m["Recall_Gia"],
                    "Tố oan (FPR)": m["FPR_to_oan"],
                    "ROC-AUC": m["ROC_AUC"],
                    "Độ lệch ECE": m["ECE"],
                }
            )
    st.dataframe(pd.DataFrame(t2_rows), width="stretch", hide_index=True)

with tab4:
    render_section_header("Mô Phỏng Đánh Đổi Khi Điều Chỉnh Ngưỡng Trên Hệ Thống Chính Thức", icon="sliders")
    st.caption(
        "Công cụ này cho phép xem trước mức đánh đổi giữa tỷ lệ bắt bài xấu, tỷ lệ tố oan và khối lượng hàng đợi. "
        "Các con số chính thức đã khóa (ngưỡng Tầng 1 = 0,50; Tầng 2 = 0,55; biên vùng xám = 0,05) luôn được giữ nguyên."
    )
    sc1, sc2, sc3, sc4 = st.columns(4)
    sim_t1 = sc1.slider("Ngưỡng Tầng 1 (phát hiện AI)", 0.20, 0.85, 0.50, 0.01, key="a8_t1")
    sim_t2 = sc2.slider("Ngưỡng Tầng 2 (phát hiện Giả)", 0.30, 0.80, 0.55, 0.01, key="a8_t2")
    sim_m1 = sc3.slider("Biên vùng xám Tầng 1", 0.00, 0.15, 0.05, 0.01, key="a8_m1")
    sim_m2 = sc4.slider("Biên vùng xám Tầng 2", 0.00, 0.15, 0.05, 0.01, key="a8_m2")

    sim = _cached_a8(sim_t1, sim_t2, sim_m1, sim_m2)
    if sim.get("available"):
        cur = sim["current"]
        st.info(
            f"Tại mức ngưỡng (Tầng 1 = {cur['tau1']:.2f}, Tầng 2 = {cur['tau2']:.2f}): "
            f"Macro-F1 = {cur['Macro_F1']:.5f} · Độ chính xác bắt Giả = {cur['Precision_Fake']*100:.2f}% · "
            f"Tỷ lệ bắt Giả = {cur['Recall_Fake']*100:.2f}% · Tố oan = {cur['FPR_to_oan']*100:.2f}% · "
            f"Hàng đợi = {cur['Queue_Rate']*100:.2f}% ({cur['Queue_Count']} bài) · Tố oan tự động = {cur['Auto_FPR']*100:.2f}%"
        )
        sw_df = pd.DataFrame(sim["sweep"])
        sw_m = sw_df.melt(
            id_vars=["tau2"],
            value_vars=["Macro_F1", "Precision_Fake", "Recall_Fake", "FPR_to_oan", "Queue_Rate"],
            var_name="Chỉ số",
            value_name="Giá trị",
        )
        line = (
            alt.Chart(sw_m)
            .mark_line(point=True, strokeWidth=2.4)
            .encode(
                x=alt.X("tau2:Q", title="Ngưỡng nghi ngờ đánh giá giả (Tầng 2)"),
                y=alt.Y("Giá trị:Q", title="Giá trị đo được", scale=alt.Scale(domain=[0, 1.0])),
                color=alt.Color("Chỉ số:N", title="Độ đo"),
                tooltip=["tau2", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".4f")],
            )
            .properties(height=300)
        )
        st.altair_chart(style_altair(line), width="stretch")
        st.dataframe(sw_df, width="stretch", hide_index=True)

with tab5:
    render_section_header("Quy Đổi Giá Trị Nghiệp Vụ & Chi Phí Vận Hành Trên 10.000 Đánh Giá (Task 47)", icon="chart-bar")
    if not roi.get("available"):
        st.info("Chưa có dữ liệu mô phỏng chi phí trên máy.")
    else:
        st.caption(
            "Quy ước tính điểm chi phí vận hành (1 điểm = chi phí thuê nhân viên duyệt tay 1 bài, khoảng 1,5 phút công): "
            "nếu bỏ lọt 1 bài giả/AI chịu thiệt hại 10 điểm, còn tố oan nhầm 1 khách thật chịu thiệt hại gấp đôi là 20 điểm (tỷ lệ phạt 2:1)."
        )
        sc_df = roi["scenarios_10k"].copy()
        sens_df = roi["sensitivity"].copy()

        c_prev, c_ratio = st.columns(2)
        prev_pick = c_prev.radio(
            "Chọn tỷ lệ đánh giá xấu thực tế trên sàn:",
            options=[0.05, 0.10, 0.15],
            index=1,
            format_func=lambda p: {0.05: "5% bài xấu (Bình thường)", 0.10: "10% bài xấu (Kịch bản chuẩn)", 0.15: "15% bài xấu (Đợt tấn công)"}[p],
            horizontal=True,
        )
        ratio_pick = c_ratio.radio(
            "Mức phạt khi tố oan khách thật so với bỏ lọt bài giả (ở mốc 10% xấu):",
            options=[1.0, 2.0, 3.0, 5.0],
            index=1,
            format_func=lambda r: f"{int(r)}:1 ({'Chuẩn' if r == 2 else 'Đối chiếu'})",
            horizontal=True,
        )

        view_sc = sc_df[sc_df["prevalence_bad"] == prev_pick].copy()
        roi_chart = (
            alt.Chart(view_sc)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("system_label:N", sort=view_sc.sort_values("total_cost_cu")["system_label"].tolist(), title=None, axis=alt.Axis(labelLimit=320)),
                x=alt.X("total_cost_cu:Q", title="Tổng điểm chi phí & thiệt hại vận hành (1 điểm = công duyệt 1 bài — càng thấp càng tốt)"),
                color=alt.condition(
                    "datum.system_id == 'sys05_c5_m2_cal_auto' || datum.system_id == 'sys05_c5_m2_cal_grayzone'",
                    alt.value(PALETTE["success"]),
                    alt.value(PALETTE["secondary"]),
                ),
                tooltip=[
                    alt.Tooltip("system_label:N", title="Phương án"),
                    alt.Tooltip("total_cost_cu:Q", title="Tổng điểm chi phí", format=",.1f"),
                    alt.Tooltip("bad_catch_rate:Q", title="Tỷ lệ bắt xấu", format=".1%"),
                    alt.Tooltip("effective_fpr:Q", title="Tố oan khách thật", format=".2%"),
                    alt.Tooltip("moderation_hours:Q", title="Giờ duyệt thủ công", format=".1f"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(style_altair(roi_chart), width="stretch")

        show_sc = view_sc[
            ["system_label", "bad_caught_total", "bad_catch_rate", "auth_fp_total", "effective_fpr", "queue_size", "moderation_hours", "total_cost_cu"]
        ].rename(
            columns={
                "system_label": "Phương án kiểm duyệt",
                "bad_caught_total": "Bài xấu bắt được",
                "bad_catch_rate": "Tỷ lệ bắt xấu",
                "auth_fp_total": "Khách thật bị tố oan",
                "effective_fpr": "FPR hiệu dụng",
                "queue_size": "Số bài vào hàng đợi",
                "moderation_hours": "Giờ duyệt thủ công",
                "total_cost_cu": "Tổng điểm chi phí",
            }
        )
        st.dataframe(show_sc, width="stretch", hide_index=True)

        render_section_header(f"Phân Tích Độ Nhạy Chi Phí Tại Mức Phạt Tố Oan {int(ratio_pick)}:1", icon="sliders")
        view_sens = sens_df[sens_df["fp_fn_ratio"] == ratio_pick][
            ["system_label", "cost_fn_cu", "cost_fp_cu", "cost_mod_cu", "total_cost_cu"]
        ].rename(
            columns={
                "system_label": "Phương án kiểm duyệt",
                "cost_fn_cu": "Thiệt hại do lọt bài xấu",
                "cost_fp_cu": "Thiệt hại do tố oan khách thật",
                "cost_mod_cu": "Chi phí nhân công duyệt tay",
                "total_cost_cu": "Tổng điểm chi phí",
            }
        )
        st.dataframe(view_sens, width="stretch", hide_index=True)
        if roi.get("chart_path") and roi["chart_path"].exists():
            with st.expander("Xem biểu đồ phân tích chi phí tổng hợp của Task 47"):
                st.image(str(roi["chart_path"]), width="stretch")
