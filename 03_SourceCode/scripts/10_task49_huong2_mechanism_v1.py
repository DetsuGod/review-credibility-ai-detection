"""Task 49 (v1 Dot 2): Bo sung kiem chung co che Full Huong 2 (M0 -> M1 -> M2).

Doc cac bang CSV val da khoa tu Task 40.1 (`06_Results/h1_nang_cao/huong2_full/`),
tuyet doi khong mo `test.parquet`. Xuat bang doi chieu Huong 1 vs Huong 2 va bieu do
3-panel `t49_huong2_gate_and_slices.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
H2_DIR = ROOT / "06_Results" / "h1_nang_cao" / "huong2_full"
OUT_DIR = ROOT / "06_Results" / "h1_nang_cao" / "phan_tich_vi_sao"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation = pd.read_csv(H2_DIR / "t40_1_ablation_m0_m1_m2_summary.csv")
    boot = pd.read_csv(H2_DIR / "t40_1_paired_bootstrap_m0_m1_m2.csv")
    slices = pd.read_csv(H2_DIR / "t40_1_slice_6cells_and_cross_domain.csv")
    gates = pd.read_csv(H2_DIR / "t40_1_gate_distribution_stats.csv")
    c5 = pd.read_csv(H2_DIR / "t40_1_c5_2tier_cluster_comparison.csv")
    c5_boot = pd.read_csv(H2_DIR / "t40_1_c5_paired_bootstrap.csv")

    # 1. Unified H1 vs H2 mechanism comparison CSV
    rows = [
        {
            "pillar": "Huong 1 (Late Fusion bang — Task 37)",
            "scope": "T2_v1_opspam",
            "model": "Qwen3B + D3 (E_Nhom + E_HQ)",
            "delta_5seed_F1": 0.0063,
            "CI95_gt_0_5seed": False,
            "FPR_val": 0.0755,
            "ECE_val": np.nan,
            "mechanism_note": "Logit LLM ap dao 25x; chi sua +2 ca neg|ngan, 4/6 o bat dong",
        },
        {
            "pillar": "Huong 1 (Late Fusion bang — Task 37)",
            "scope": "T2_v1_deception",
            "model": "Qwen3B + D3 (E_Nhom + E_HQ)",
            "delta_5seed_F1": -0.0056,
            "CI95_gt_0_5seed": False,
            "FPR_val": np.nan,
            "ECE_val": np.nan,
            "mechanism_note": "Logit LLM ap dao 364x; lo rong -2 ca, probe domain=0.9875",
        },
    ]

    def _boot_row(bm: str, cmp: str) -> pd.Series:
        return boot[(boot["benchmark"] == bm) & (boot["comparison"] == cmp)].iloc[0]

    def _ab_row(bm: str, cid: str) -> pd.Series:
        return ablation[(ablation["benchmark"] == bm) & (ablation["config_id"] == cid)].iloc[0]

    for bm, cid, cmp, note in [
        ("v1_opspam", "M1_raw05", "M1_vs_M0_at05", "Thang 5/5 seed, giam std 6.6x; cong g=0.6194 (Gia 0.6143 vs That 0.6245)"),
        ("v1_opspam", "M2_cal_toof", "M2cal_vs_M0_at05", "Ep FPR 5-seed 11.82%->8.30% (Ens 8.81%), ECE 0.0319 tot nhat do an"),
        ("v1_deception", "M1_raw05", "M1_vs_M0_at05", "Thang 4/5 seed; cong g tach Gia 0.6122 vs That 0.6282 (>2.2 std)"),
        ("cross_domain", "M2_raw05", "M2raw_vs_M0_at05", "Vuot M0 CI95>0 (+0.0351); cat FPR doctor 45.0%->30.0% (M2cal: 27.5%)"),
    ]:
        ab = _ab_row(bm, cid)
        bt = _boot_row(bm, cmp)
        rows.append(
            {
                "pillar": "Huong 2 (Deep Gated Fusion — Task 40.1)",
                "scope": bm,
                "model": cid,
                "delta_5seed_F1": round(float(bt["delta_5seed_mean"]), 5),
                "CI95_gt_0_5seed": bool(bt["Sig_gt_0_5seed"]),
                "FPR_val": round(float(ab["FPR_to_oan_mean"]), 5),
                "ECE_val": round(float(ab["ECE_mean"]), 5),
                "mechanism_note": note,
            }
        )

    for cmp_id, c5_id, note in [
        ("C5_M1_vs_M0_05", "C5_M1_05", "C5 2 tang (N=3343): CI95>0 (+0.01211), std giam 6.3x, FPR 9.81%<=10%"),
        ("C5_M2cal_vs_M0_05", "C5_M2_cal_toof", "C5 2 tang (N=3343): CI95>0 (+0.00965), Ens 0.90733 (T37Proto 0.8682), FPR 8.81%"),
    ]:
        cb = c5_boot[c5_boot["comparison"] == cmp_id].iloc[0]
        cr = c5[c5["c5_id"] == c5_id].iloc[0]
        rows.append(
            {
                "pillar": "Huong 2 (Pipeline 2 tang C5 — Task 40.1)",
                "scope": "C5_3class_N3343",
                "model": c5_id,
                "delta_5seed_F1": round(float(cb["delta_5seed"]), 5),
                "CI95_gt_0_5seed": bool(cb["Sig_gt_0_5seed"]),
                "FPR_val": round(float(cr["FPR_to_oan_mean"]), 5),
                "ECE_val": np.nan,
                "mechanism_note": note,
            }
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "t49_huong2_mechanism_summary.csv", index=False)

    # 2. 3-panel publication chart
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=180)
    fig.suptitle(
        "Task 49 (Dot 2) — Co che Full Huong 2 (M0 -> M1 -> M2): Phan hoa cong g, 6 o polarity x do dai & Cheo mien",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Gate g separation (Gia vs That across 3 benchmarks for M1)
    ax = axes[0]
    bms = ["v1_opspam", "v1_deception", "cross_domain"]
    bm_labels = ["v1_opspam\n(N=319)", "v1_deception\n(N=566)", "Cross-domain\n(Rest+Doc, N=191)"]
    x = np.arange(len(bms))
    w = 0.34
    g_gia = [float(gates[(gates["benchmark"] == b) & (gates["variant"] == "M1") & (gates["group_type"] == "y_true") & (gates["group_value"] == "Gia")]["mean"].iloc[0]) for b in bms]
    s_gia = [float(gates[(gates["benchmark"] == b) & (gates["variant"] == "M1") & (gates["group_type"] == "y_true") & (gates["group_value"] == "Gia")]["std"].iloc[0]) for b in bms]
    g_that = [float(gates[(gates["benchmark"] == b) & (gates["variant"] == "M1") & (gates["group_type"] == "y_true") & (gates["group_value"] == "That")]["mean"].iloc[0]) for b in bms]
    s_that = [float(gates[(gates["benchmark"] == b) & (gates["variant"] == "M1") & (gates["group_type"] == "y_true") & (gates["group_value"] == "That")]["std"].iloc[0]) for b in bms]

    b1 = ax.bar(x - w / 2, g_gia, w, yerr=s_gia, capsize=3, color="#E07A5F", edgecolor="#333333", linewidth=0.7, label="Nhan Gia (g thap -> tang 12 tin hieu Ott)")
    b2 = ax.bar(x + w / 2, g_that, w, yerr=s_that, capsize=3, color="#3D5A80", edgecolor="#333333", linewidth=0.7, label="Nhan That (g cao -> tang ngu nghia LLM)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0115, f"{h:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.585, 0.652)
    ax.set_xticks(x)
    ax.set_xticklabels(bm_labels)
    ax.set_ylabel("Gia tri cong g (M1, TB +- Std)")
    ax.set_title("A. Cong g tu phan hoa Gia vs That\n(~62% LLM + ~38% 12 dac trung Ott)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower center", fontsize=7.8, framealpha=0.92)

    # Panel B: Delta F1 (M1-M0 & M2cal-M0) across 6 OpSpam cells + Cross-domain pos|ngan
    ax = axes[1]
    cell_specs = [
        ("v1_opspam", "neg|dai", "OpSpam\nneg|dai"),
        ("v1_opspam", "pos|ngan", "OpSpam\npos|ngan"),
        ("v1_opspam", "neg|trung_binh", "OpSpam\nneg|tb"),
        ("v1_opspam", "pos|trung_binh", "OpSpam\npos|tb"),
        ("v1_opspam", "neg|ngan", "OpSpam\nneg|ngan"),
        ("v1_opspam", "pos|dai", "OpSpam\npos|dai"),
        ("cross_domain", "pos|ngan", "Cross\npos|ngan"),
    ]
    d_m1, d_m2, labels_b = [], [], []
    for bm, sv, lbl in cell_specs:
        r = slices[(slices["benchmark"] == bm) & (slices["slice_type"] == "polarity_x_len") & (slices["slice_value"] == sv)].iloc[0]
        d_m1.append(float(r["delta_M1_M0_05"]))
        d_m2.append(float(r["delta_M2cal_M0_05"]))
        labels_b.append(lbl)
    y_pos = np.arange(len(labels_b))
    h_bar = 0.36
    ax.barh(y_pos + h_bar / 2, d_m1, h_bar, color="#2A9D8F", edgecolor="#333333", linewidth=0.6, label="Delta(M1 - M0@0.50)")
    ax.barh(y_pos - h_bar / 2, d_m2, h_bar, color="#E9C46A", edgecolor="#333333", linewidth=0.6, label="Delta(M2_cal - M0@0.50)")
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    for i, (v1, v2) in enumerate(zip(d_m1, d_m2)):
        ax.text(v1 + (0.002 if v1 >= 0 else -0.002), i + h_bar / 2, f"{v1:+.3f}", va="center", ha="left" if v1 >= 0 else "right", fontsize=7.6)
        ax.text(v2 + (0.002 if v2 >= 0 else -0.002), i - h_bar / 2, f"{v2:+.3f}", va="center", ha="left" if v2 >= 0 else "right", fontsize=7.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=8.3)
    ax.set_xlim(-0.055, 0.095)
    ax.set_xlabel("Delta Macro-F1 (Ensemble)")
    ax.set_title("B. Loi o dau theo o polarity x do dai\n(Bat manh o neg|dai & pos|ngan cheo mien)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.95)

    # Panel C: FPR reduction across Cross-domain (Doctor, Restaurant) & C5 2-tier
    ax = axes[2]
    cats = ["Cross: doctor\n(n=111)", "Cross: restaurant\n(n=80)", "Pipeline C5\n(3 lop, N=3.343)"]
    doc = slices[(slices["benchmark"] == "cross_domain") & (slices["slice_type"] == "domain") & (slices["slice_value"] == "doctor")].iloc[0]
    res = slices[(slices["benchmark"] == "cross_domain") & (slices["slice_type"] == "domain") & (slices["slice_value"] == "restaurant")].iloc[0]
    c5_m0 = c5[c5["c5_id"] == "C5_M0_05"].iloc[0]
    c5_m1 = c5[c5["c5_id"] == "C5_M1_05"].iloc[0]
    c5_m2 = c5[c5["c5_id"] == "C5_M2_cal_toof"].iloc[0]

    fpr_m0 = [float(doc["M0_05_FPR"]) * 100, float(res["M0_05_FPR"]) * 100, float(c5_m0["Ens_FPR_to_oan"]) * 100]
    fpr_m1 = [float(doc["M1_05_FPR"]) * 100, float(res["M1_05_FPR"]) * 100, float(c5_m1["Ens_FPR_to_oan"]) * 100]
    fpr_m2 = [float(doc["M2_cal_FPR"]) * 100, float(res["M2_cal_FPR"]) * 100, float(c5_m2["Ens_FPR_to_oan"]) * 100]

    xc = np.arange(len(cats))
    wc = 0.25
    r0 = ax.bar(xc - wc, fpr_m0, wc, color="#8D99AE", edgecolor="#333333", linewidth=0.6, label="M0 (Qwen3B CE)")
    r1 = ax.bar(xc, fpr_m1, wc, color="#2A9D8F", edgecolor="#333333", linewidth=0.6, label="M1 (Gated + CE)")
    r2 = ax.bar(xc + wc, fpr_m2, wc, color="#E76F51", edgecolor="#333333", linewidth=0.6, label="M2 (+ AsymFocal + OOF)")
    ax.axhline(10.0, color="#B00020", linestyle="--", linewidth=1.1, label="Tran KPI-03 (<= 10%)")
    for bars in (r0, r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 52)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("FPR to oan (%) — Thap hon tot hon")
    ax.set_title("C. Cat giam FPR to oan cheo mien & C5\n(Doctor giam -17.5 diem %; C5 dat 8.8%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = OUT_DIR / "t49_huong2_gate_and_slices.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    # Update t49_summary.json cleanly
    sum_path = OUT_DIR / "t49_summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    summary["version"] = "v1_full_h1_and_h2"
    summary["huong2_dot2"] = {
        "m1_opspam_5seed_delta": round(float(_boot_row("v1_opspam", "M1_vs_M0_at05")["delta_5seed_mean"]), 5),
        "m1_opspam_5seed_sig": bool(_boot_row("v1_opspam", "M1_vs_M0_at05")["Sig_gt_0_5seed"]),
        "m2_cross_5seed_delta": round(float(_boot_row("cross_domain", "M2raw_vs_M0_at05")["delta_5seed_mean"]), 5),
        "m2_cross_5seed_sig": bool(_boot_row("cross_domain", "M2raw_vs_M0_at05")["Sig_gt_0_5seed"]),
        "c5_m1_5seed_delta": round(float(c5_boot[c5_boot["comparison"] == "C5_M1_vs_M0_05"].iloc[0]["delta_5seed"]), 5),
        "c5_m2cal_5seed_delta": round(float(c5_boot[c5_boot["comparison"] == "C5_M2cal_vs_M0_05"].iloc[0]["delta_5seed"]), 5),
        "doctor_fpr_m0_to_m2cal": [round(float(doc["M0_05_FPR"]), 4), round(float(doc["M2_cal_FPR"]), 4)],
        "gate_m1_gia_vs_that_deception": [g_gia[1], g_that[1]],
    }
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE: saved {out_png.name}, t49_huong2_mechanism_summary.csv, updated t49_summary.json")


if __name__ == "__main__":
    main()
