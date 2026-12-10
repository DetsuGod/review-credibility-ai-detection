"""Trang 05: Làm giàu — Bước 5 (D0–D3) và Hướng 1 (Raw vs có làm giàu, 4 cổng) — Task 53 (Lên)."""
from __future__ import annotations

import html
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

import lam_giau_data as ld
from ui_theme import (
    PALETTE,
    inject_design_system,
    render_page_hero,
    render_section_header,
    style_altair,
)

from src.data.split import load_split
from src.paths import PROCESSED_DATA

st.set_page_config(page_title="Làm giàu — DS317", layout="wide")
inject_design_system()


@st.cache_data(show_spinner=False)
def _per_tier() -> pd.DataFrame:
    return ld.load_per_tier()


@st.cache_data(show_spinner=False)
def _clusters() -> pd.DataFrame:
    return ld.load_clusters()


@st.cache_data(show_spinner=False)
def _gates() -> pd.DataFrame:
    return ld.load_gate_table()


@st.cache_data(show_spinner=False)
def _contrasts() -> pd.DataFrame:
    return ld.load_g3_contrasts()


@st.cache_data(show_spinner=False)
def _reviews() -> pd.DataFrame | None:
    return ld.load_review_predictions()


@st.cache_data(show_spinner="Đang nạp văn bản val (không mở test)...")
def _val_text() -> dict[str, str]:
    texts: dict[str, str] = {}
    for v in ("v1_opspam", "v1_deception"):
        df = load_split("val", processed_dir=PROCESSED_DATA / v, verify=True)
        texts.update(dict(zip(df["review_id"].astype(str), df["text"].astype(str))))
    return texts


def _pct(x: float) -> str:
    return f"{x:.2%}".replace(".", ",")


def _f(x: float, nd: int = 4, sign: bool = False) -> str:
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",")


# --------------------------------------------------------------------------- Hero
so_lieu = ld.load_so_lieu_chot()
render_page_hero(
    title="Làm giàu dữ liệu: Bước 5 (D0–D3) và Hướng 1 (4 cổng G1–G4)",
    subtitle=(
        "Phần Cơ bản: 4 ngữ cảnh làm giàu D0–D3 trên 6 họ mô hình × 5 seed (task 37, bàn giao task 54). "
        "Phần Hướng 1: Raw so với có làm giàu, trạng thái 4 cổng và đối chứng (task 31 bản v1). "
        "Cuối trang: chọn 1 review để xem đặc trưng làm giàu và dự đoán thay đổi ra sao."
    ),
    icon="database",
    pills=[
        ("Chốt Cơ bản: D0 Raw", "success"),
        ("Hướng 1 đã đóng → Hướng 2", "info"),
        ("Đã có so_lieu_chot.json" if so_lieu else "Số val — chờ so_lieu_chot.json (task 51)",
         "success" if so_lieu else "warn"),
    ],
)
if so_lieu is None:
    st.info(
        "Mọi số trên trang là số **val/OOF**. `06_Results/so_lieu_chot.json` sẽ có sau task 51 "
        "(mở test đúng 1 lần); khi đó trang Độ đo test đối chiếu số test chính thức."
    )
else:
    with st.expander("Nội dung `so_lieu_chot.json` (task 51)"):
        st.json(so_lieu)

tab_b5, tab_h1, tab_tt = st.tabs(["1 · Bước 5 (D0–D3)", "2 · Hướng 1 và 4 cổng", "3 · Xem từng review"])

# =========================================================================== 1. Bước 5
with tab_b5:
    render_section_header("Diễn giải nghiệp vụ (Kiệt, task 54)", icon="check-circle")
    st.markdown(ld.load_handoff_text())

    render_section_header("Δ Macro-F1 so với D0 theo tầng và họ mô hình (5 seed, CI95 bootstrap)", icon="chart-bar")
    pt = _per_tier()
    c1, c2 = st.columns([1, 2])
    scope_sel = c1.selectbox("Phạm vi", list(ld.SCOPE_LABELS), format_func=ld.SCOPE_LABELS.get, key="b5_scope")
    sub = pt[pt["scope"] == scope_sel]
    models = list(dict.fromkeys(sub["model_label"]))
    model_sel = c2.multiselect("Họ mô hình", models, default=models, key="b5_models")
    sub = sub[sub["model_label"].isin(model_sel)]
    enr = sub[sub["context"] != "D0_Raw"].copy()
    enr["Ý nghĩa"] = enr["Sig_gt_0"].map({True: "CI95 > 0", False: "Chưa vượt nhiễu"})

    if not enr.empty:
        base = alt.Chart(enr).encode(
            y=alt.Y("model_label:N", title=None, sort=models, axis=alt.Axis(labelLimit=320)),
            yOffset=alt.YOffset("context_label:N"),
        )
        bars = base.mark_bar().encode(
            x=alt.X("Delta_vs_D0_5seed:Q", title="Δ Macro-F1 so với D0"),
            color=alt.Color("context_label:N", title="Ngữ cảnh",
                            scale=alt.Scale(range=[PALETTE["secondary"], PALETTE["accent"], PALETTE["primary_dark"]])),
            opacity=alt.condition("datum.Sig_gt_0", alt.value(1.0), alt.value(0.45)),
            tooltip=[
                alt.Tooltip("model_label:N", title="Mô hình"),
                alt.Tooltip("context_label:N", title="Ngữ cảnh"),
                alt.Tooltip("Macro_F1_mean:Q", title="Macro-F1", format=".4f"),
                alt.Tooltip("Delta_vs_D0_5seed:Q", title="Δ", format="+.4f"),
                alt.Tooltip("CI95_low:Q", title="CI95 thấp", format="+.4f"),
                alt.Tooltip("CI95_high:Q", title="CI95 cao", format="+.4f"),
                alt.Tooltip("Ý nghĩa:N"),
            ],
        )
        err = base.mark_rule(color=PALETTE["ink"]).encode(x="CI95_low:Q", x2="CI95_high:Q")
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=PALETTE["danger"], strokeDash=[4, 3]).encode(x="x:Q")
        st.altair_chart(style_altair((bars + err + zero).properties(height=40 * len(model_sel) * enr["context"].nunique() + 60)),
                        use_container_width=True)
        st.caption("Thanh đậm: cận dưới CI95 > 0. Thanh nhạt: chưa vượt nhiễu. Vạch đỏ: Δ = 0.")

    show = sub[["model_label", "context_label", "n_enrich_cols", "Macro_F1_mean", "Macro_F1_std", "FPR_mean",
                "Delta_vs_D0_5seed", "CI95_low", "CI95_high", "Sig_gt_0", "Chosen_over_D0"]].rename(columns={
        "model_label": "Mô hình", "context_label": "Ngữ cảnh", "n_enrich_cols": "Số cột thêm",
        "Macro_F1_mean": "Macro-F1 (TB 5 seed)", "Macro_F1_std": "Độ lệch", "FPR_mean": "FPR",
        "Delta_vs_D0_5seed": "Δ vs D0", "CI95_low": "CI95 thấp", "CI95_high": "CI95 cao",
        "Sig_gt_0": "CI95 > 0", "Chosen_over_D0": "Chọn thay D0"})
    st.dataframe(show, use_container_width=True, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in
                                ["Macro-F1 (TB 5 seed)", "Độ lệch", "FPR", "Δ vs D0", "CI95 thấp", "CI95 cao"]})

    render_section_header("6 cụm pipeline 2 tầng C0–C5 × D0–D3 (val 3 lớp, N = 3.343)", icon="layers")
    cl = _clusters()
    best = cl[(cl["context"] == "D0_Raw")].sort_values("Macro_F1_3c_mean", ascending=False).iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cụm chốt (D0 Raw)", best["cluster_key"].split("_")[0])
    k2.metric("Macro-F1 3 lớp", _f(best["Macro_F1_3c_mean"]))
    k3.metric("Recall Giả", _pct(best["Recall_Fake_mean"]))
    k4.metric("FPR tố oan", _pct(best["FPR_to_oan_mean"]), help="KPI-03: ≤ 10%")
    st.caption(f"{best['cluster_label']}")

    ctx_order = [c for c in ld.CONTEXT_LABELS.values() if c in set(cl["context_label"])]
    piv = cl.pivot_table(index="cluster_label", columns="context_label", values="Macro_F1_3c_mean").reindex(
        columns=ctx_order).rename_axis(index="Cụm", columns=None)
    fpr = cl.pivot_table(index="cluster_label", columns="context_label", values="FPR_to_oan_mean").reindex(
        columns=ctx_order).rename_axis(index="Cụm", columns=None)
    st.markdown("**Macro-F1 3 lớp theo cụm × ngữ cảnh** (đậm hơn = cao hơn)")
    st.dataframe(piv.style.background_gradient(cmap="Blues", axis=None).format("{:.4f}"),
                 use_container_width=True)
    st.markdown("**FPR tố oan theo cụm × ngữ cảnh** (đỏ = vượt KPI-03 10%)")
    st.dataframe(
        fpr.style.format("{:.2%}").map(
            lambda v: f"color:{PALETTE['danger']};font-weight:600" if v > 0.10 else f"color:{PALETTE['success']}"),
        use_container_width=True,
    )
    with st.expander("Bảng đầy đủ C0–C5 và biểu đồ của task 37"):
        st.dataframe(cl.drop(columns=["context_label"]), use_container_width=True, hide_index=True)
        if ld.IMAGES["clusters"].exists():
            st.image(str(ld.IMAGES["clusters"]), use_container_width=True)

# =========================================================================== 2. Hướng 1
with tab_h1:
    render_section_header("Trạng thái 4 cổng của từng ứng viên làm giàu (task 31, bản v1)", icon="shield")
    st.caption(
        "G1: probe rò nhãn/miền (chặn khi AUC ≥ 0,90). G2: chất lượng dòng sinh (chỉ ứng viên dọc U5). "
        "G3: thử nhanh **1 seed (317)**, đạt khi cận dưới CI95 > 0. G4: PSI train→val < 0,10 (chỉ ứng viên ngang). "
        "Kết luận chính thức của Hướng 1 thuộc task 36 / PRE_REGISTRATION §4.1, không do trang này tính."
    )
    gt = _gates()
    gt = gt.assign(g4_psi_lon_nhat=gt["g4_psi_lon_nhat"].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}"))
    gshow = gt[["ma", "tang", "g1", "g1_auc_lon_nhat", "g2", "g4", "g4_psi_lon_nhat", "macro_f1_val",
                "delta_vs_raw", "ci95", "doi_chung", "delta_doi_chung_vs_raw", "e_hon_doi_chung",
                "ket_luan_thu_nhanh"]].rename(columns={
        "ma": "Ứng viên", "tang": "Tầng", "g1": "G1", "g1_auc_lon_nhat": "AUC probe", "g2": "G2", "g4": "G4",
        "g4_psi_lon_nhat": "PSI lớn nhất", "macro_f1_val": "Macro-F1", "delta_vs_raw": "Δ vs Raw",
        "ci95": "CI95 (G3)", "doi_chung": "Đối chứng", "delta_doi_chung_vs_raw": "Δ đối chứng",
        "e_hon_doi_chung": "Hơn đối chứng", "ket_luan_thu_nhanh": "Kết luận thử nhanh"})

    def _tone(v: object) -> str:
        s = str(v)
        if s.startswith(("CHẶN", "TRƯỢT", "Trượt")):
            return f"background-color:{PALETTE['danger_bg']};color:{PALETTE['danger']}"
        if s.startswith(("ĐẠT", "Qua")):
            return f"background-color:{PALETTE['success_bg']};color:{PALETTE['success']}"
        if s.startswith("cần giải thích"):
            return f"background-color:{PALETTE['warning_bg']};color:{PALETTE['warning']}"
        return ""

    st.dataframe(
        gshow.style.map(_tone, subset=["G1", "G2", "G4", "Kết luận thử nhanh"]).format(
            {"AUC probe": "{:.4f}","Macro-F1": "{:.4f}", "Δ vs Raw": "{:+.4f}",
             "Δ đối chứng": "{:+.4f}"}, na_rep="—"),
        use_container_width=True, hide_index=True,
    )
    n_pass = int((gt["ket_luan_thu_nhanh"] == "Qua thử nhanh 1 seed").sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Ứng viên × phạm vi", len(gt))
    m2.metric("Qua đủ cổng (thử nhanh)", n_pass)
    m3.metric("Tầng 2 qua đủ cổng", int(((gt["ket_luan_thu_nhanh"] == "Qua thử nhanh 1 seed")
                                          & gt["tang"].str.startswith("T2")).sum()))
    _ct_all = _contrasts()
    _r = _ct_all[_ct_all["context"].str.startswith("U1 bỏ 2 cột độ dài")].iloc[0]
    u1_nolen = f"{_f(_r['delta_vs_raw'], sign=True)} [{_f(_r['ci_low'], sign=True)}; {_f(_r['ci_high'], sign=True)}]"
    _abl = ld.load_t49_ablation()
    abl_cluster = _f(_abl.loc["E_Nhom_cluster_only", "Delta_F1"], sign=True)
    abl_len = _f(_abl.loc["E_Nhom_len_only", "Delta_F1"], sign=True)
    st.markdown(
        f"- **U1 Tầng 1** là ứng viên duy nhất qua thử nhanh. Phần lợi đến từ 2 cột độ dài: task 31 (1 seed, "
        f"LightGBM) bỏ `len_log`, `iqr_len_flag` thì Δ còn {u1_nolen}, CI95 chứa 0; task 49 (HistGBDT) chỉ 4 cột "
        f"cụm/ngoại lai cho Δ {abl_cluster}, chỉ 2 cột độ dài cho Δ {abl_len}.\n"
        "- **U1 Tầng 2:** PSI lớn do 2 cột `cluster_fake_rate_*`. Task 37 thay E_Nhóm bằng 6 cột liên tục sạch "
        "và ghi rõ lý do loại 2 cột này. G1 chỉ trượt trên **Deception** (probe lĩnh vực); trên OpSpam G1 đạt.\n"
        "- **U3** tăng mạnh nhưng bị G1 chặn: đặc trưng mô hình ngôn ngữ đoán thẳng được nhãn AI/Người.\n"
        "- **U5** (tăng cường dọc) không hơn bản nhân bản đối chứng; dịch ngược còn trượt G2."
    )

    render_section_header("Raw so với có làm giàu: Δ của ứng viên và bản đối chứng (seed 317)", icon="activity")
    ct = _contrasts()
    ct = ct.assign(lbl=ct["tang"] + " · " + ct["context"])
    order = list(dict.fromkeys(ct["lbl"]))
    pts = alt.Chart(ct).mark_point(filled=True, size=70).encode(
        y=alt.Y("lbl:N", title=None, sort=order, axis=alt.Axis(labelLimit=360)),
        x=alt.X("delta_vs_raw:Q", title="Δ Macro-F1 so với Raw"),
        color=alt.Color("loai:N", title=None,
                        scale=alt.Scale(domain=["Ứng viên", "Đối chứng"], range=[PALETTE["primary"], "#94A3B8"])),
        tooltip=[alt.Tooltip("lbl:N", title="Ngữ cảnh"), alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".4f"),
                 alt.Tooltip("delta_vs_raw:Q", title="Δ", format="+.4f"),
                 alt.Tooltip("ci_low:Q", title="CI95 thấp", format="+.4f"),
                 alt.Tooltip("ci_high:Q", title="CI95 cao", format="+.4f")],
    )
    rules = alt.Chart(ct).mark_rule().encode(
        y=alt.Y("lbl:N", sort=order), x="ci_low:Q", x2="ci_high:Q",
        color=alt.Color("loai:N", scale=alt.Scale(domain=["Ứng viên", "Đối chứng"], range=[PALETTE["primary"], "#94A3B8"]),
                        legend=None),
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=PALETTE["danger"], strokeDash=[4, 3]).encode(x="x:Q")
    st.altair_chart(style_altair((rules + pts + zero).properties(height=26 * len(order) + 40)), use_container_width=True)

    render_section_header("Chuyển tiếp Hướng 1 → Hướng 2 (task 37, 40.1, 49)", icon="layers")
    h12 = ld.load_h1_vs_h2()
    st.dataframe(
        h12.rename(columns={"pillar": "Trụ cột", "scope": "Phạm vi", "model": "Mô hình",
                            "delta_5seed_F1": "Δ Macro-F1 (5 seed)", "CI95_gt_0_5seed": "CI95 > 0",
                            "FPR_val": "FPR val", "ECE_val": "ECE val", "mechanism_note": "Cơ chế"}),
        use_container_width=True, hide_index=True,
        column_config={"Δ Macro-F1 (5 seed)": st.column_config.NumberColumn(format="%+.4f")},
    )
    i1, i2 = st.columns(2)
    for col, key, cap in ((i1, "h1_mechanism", "Cơ chế Hướng 1 (task 49)"), (i2, "h2_gate", "Cổng g Hướng 2 (task 49)")):
        if ld.IMAGES[key].exists():
            with col.expander(cap):
                st.image(str(ld.IMAGES[key]), use_container_width=True)

# =========================================================================== 3. Tương tác
with tab_tt:
    rv = _reviews()
    meta = ld.load_review_meta()
    if rv is None:
        st.warning("Chưa có `demo_task53/t53_du_doan_tung_review_val.parquet`. "
                   "Chạy `python 03_SourceCode/scripts/16_task53_tuong_tac_lam_giau_v1.py`.")
        st.stop()

    render_section_header("Chọn 1 review val: đặc trưng làm giàu và dự đoán thay đổi ra sao", icon="search")
    st.caption(
        "Mô hình minh họa: **HistGBDT trên TF-IDF-SVD(128)** của task 37 (họ duy nhất mà làm giàu có Δ CI95 > 0 ở "
        f"Tầng 1), seed {meta.get('seed', 2026)}, ngưỡng 0,5. Hệ chốt (C5, D0 Raw) không dùng làm giàu, nên đây là "
        "minh họa cơ chế, không phải dự đoán của hệ thống. Macro-F1 tính lại khớp task 37 "
        f"(lệch tối đa {meta.get('lech_toi_da_vs_t37', float('nan')):.1e})."
    )

    c1, c2 = st.columns([1, 1])
    scope = c1.selectbox("Phạm vi", list(ld.SCOPE_LABELS), format_func=ld.SCOPE_LABELS.get, key="tt_scope")
    loai = c2.radio("Lọc review", ["Sửa đúng", "Làm sai", "Đổi dự đoán", "Tất cả"], horizontal=True, key="tt_loai")

    sv = rv[rv["scope"] == scope].copy()
    sv["loai_doi"] = sv.apply(ld.change_type, axis=1)
    ctx_lbl = ld.CONTEXT_LABELS[sv["ctx_lam_giau"].iloc[0]]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Review val", f"{len(sv):,}".replace(",", "."))
    s2.metric(f"Đổi dự đoán (D0 → {ctx_lbl})", int(sv["doi_du_doan"].sum()))
    s3.metric("Sửa đúng", int((sv["loai_doi"] == "Sửa đúng").sum()))
    s4.metric("Làm sai", int((sv["loai_doi"] == "Làm sai").sum()))

    if loai == "Đổi dự đoán":
        pool = sv[sv["doi_du_doan"]]
    elif loai == "Tất cả":
        pool = sv
    else:
        pool = sv[sv["loai_doi"] == loai]
    pool = pool.assign(dp=(pool["p_lam_giau"] - pool["p_D0"]).abs()).sort_values("dp", ascending=False)
    if pool.empty:
        st.info("Không có review nào thuộc nhóm này.")
        st.stop()

    texts = _val_text()
    pos_vi = ld.LABEL_VI.get(sv["pos_label"].iloc[0], sv["pos_label"].iloc[0])

    pool_idx = pool.set_index("review_id")

    def _opt(rid: str) -> str:
        r = pool_idx.loc[rid]
        t = texts.get(str(rid), "")
        t = (t[:70] + "…") if len(t) > 70 else t
        return f"{rid} · {ld.LABEL_VI.get(r['y_true'], r['y_true'])} · {r['p_D0']:.2f}→{r['p_lam_giau']:.2f} · {t}"

    rid = st.selectbox(f"Review (xếp theo mức đổi xác suất {pos_vi}, {len(pool)} review)",
                       pool["review_id"].tolist(), format_func=_opt, key="tt_rid")
    row = pool.loc[pool["review_id"] == rid].iloc[0]

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Văn bản** (nhãn thật: **{ld.LABEL_VI.get(row['y_true'], row['y_true'])}**)")
        st.markdown(
            f'<div class="rg-card" style="white-space:pre-wrap;max-height:260px;overflow:auto;">'
            f"{html.escape(texts.get(str(rid), '(không tìm thấy văn bản)'))}</div>",
            unsafe_allow_html=True,
        )
    with right:
        lbl = lambda p: pos_vi if p >= 0.5 else ld.LABEL_VI.get(
            {"AI": "Nguoi", "Gia": "That"}.get(row["pos_label"], ""), "")
        st.metric(f"D0 Raw · P({pos_vi})", _f(row["p_D0"], 3), help="Chỉ văn bản")
        st.metric(f"{ctx_lbl} · P({pos_vi})", _f(row["p_lam_giau"], 3),
                  delta=_f(row["p_lam_giau"] - row["p_D0"], 3, sign=True), delta_color="off")
        verdict = {"Sửa đúng": ("success", "Làm giàu sửa đúng review này"),
                   "Làm sai": ("danger", "Làm giàu làm sai review này"),
                   "Không đổi": ("info", "Dự đoán không đổi")}[row["loai_doi"]]
        st.markdown(
            f'<span class="rg-pill rg-pill-{verdict[0]}">{verdict[1]}</span> '
            f"&nbsp;D0: **{lbl(row['p_D0'])}** → {ctx_lbl}: **{lbl(row['p_lam_giau'])}**",
            unsafe_allow_html=True,
        )

    fr = ld.feature_rows(row)
    st.markdown("**Đặc trưng làm giàu của review này** (phân vị so với train cùng phạm vi)")
    bar = alt.Chart(fr).mark_bar().encode(
        y=alt.Y("Cột:N", sort=list(ld.FEATURE_INFO), title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("Phân vị so với train:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Nhóm:N", scale=alt.Scale(domain=["E_Nhóm", "E_HQ"],
                                                  range=[PALETTE["secondary"], PALETTE["accent"]])),
        tooltip=["Cột", "Ý nghĩa", alt.Tooltip("Giá trị:Q", format=".4f"),
                 alt.Tooltip("Phân vị so với train:Q", format=".1%")],
    )
    mid = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color="#94A3B8", strokeDash=[3, 3]).encode(x="x:Q")
    g1, g2 = st.columns([3, 2])
    g1.altair_chart(style_altair((bar + mid).properties(height=42 * len(fr) + 60)), use_container_width=True)
    g2.dataframe(fr, use_container_width=True, hide_index=True,
                 column_config={"Giá trị": st.column_config.NumberColumn(format="%.4f"),
                                "Phân vị so với train": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Phân vị gần 0 hoặc 1 nghĩa là review nằm ở rìa phân phối train cho cột đó, ví dụ `len_log` "
               "phân vị thấp là review rất ngắn so với train.")
