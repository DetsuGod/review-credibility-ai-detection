"""Task 46 (v1) — Step 8 Monitoring Plan, Failure Modes, Retraining Policy & PSI Empirical Audit.

Usage (from repository root):
    python 03_SourceCode/scripts/16_task46_b8_giam_sat_v1.py

Strictly inspects ONLY `train` (OOF reference) and `val` splits (NEVER opens `test.parquet`):
1. Exports official Step 8 Governance tables (`t46_monitoring_plan.csv`, `t46_failure_modes.csv`,
   `t46_retraining_policy.csv`) synced with Plan §11.1–11.2, Decision `06/12/2026`, and `PRE_REGISTRATION v1`.
2. Measures PSI, JSD, and KS-statistic across:
   - `train` vs `val` feature drift (`v1_opspam` all/S1/S2 & `v1_deception`),
   - 10 simulated batches (`0..9`), 4 unseen OpSpam hotels (`hilton`, `james`, `monaco`, `sofitel`),
     and 3 Deception domains (`hotel`, `restaurant`, `doctor`),
   - Prediction score distributions (`p_AI` from Task 13 T1 OOF/val; `p_Gia` from Task 32/39 T2 OOF/val + live probe).
3. Renders high-res visualizations under `06_Results/b8_giam_sat/`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.logger import get_logger  # noqa: E402
from src.paths import MODEL, RESULTS  # noqa: E402
from src.quality.bi_metrics import load_safe_split_df  # noqa: E402
from src.quality.dq import simulated_batches  # noqa: E402
from src.quality.monitoring import (  # noqa: E402
    B8_DIR,
    MONITORED_NUMERIC_FEATURES,
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    build_drift_probe_csv,
    compute_drift_metrics,
    evaluate_monitoring_batch,
    get_failure_modes_table,
    get_monitoring_plan_table,
    get_retraining_policy_table,
)

B8_DIR.mkdir(parents=True, exist_ok=True)
logger = get_logger("task46_b8_v1")


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _collect_train_val_and_cross_domain_drift() -> pd.DataFrame:
    op_tr = load_safe_split_df("train", benchmark="v1_opspam")
    op_va = load_safe_split_df("val", benchmark="v1_opspam")
    dec_tr = load_safe_split_df("train", benchmark="v1_deception")
    dec_va = load_safe_split_df("val", benchmark="v1_deception")

    comparisons = [
        ("opspam_all_train_vs_val", "v1_opspam", op_tr, op_va, "batch"),
        ("opspam_S1_train_vs_val", "v1_opspam", op_tr[op_tr["source"] == "S1"], op_va[op_va["source"] == "S1"], "entity"),
        ("opspam_S2_train_vs_val", "v1_opspam", op_tr[op_tr["source"] == "S2"], op_va[op_va["source"] == "S2"], "batch"),
        ("deception_train_vs_val", "v1_deception", dec_tr, dec_va, "domain"),
        (
            "cross_domain_opspamS1_vs_decNonHotel",
            "v1_deception",
            op_tr[op_tr["source"] == "S1"],
            dec_va[dec_va["domain"].isin(["doctor", "restaurant"])],
            "domain",
        ),
    ]

    out_parts: list[pd.DataFrame] = []
    for comp_id, bench, ref_d, cur_d, scope in comparisons:
        res = evaluate_monitoring_batch(cur_d, benchmark=bench, ref_df=ref_d, scope_type=scope, score_t2_live=False)
        tbl = res["drift_table"].copy()
        tbl.insert(0, "comparison_id", comp_id)
        tbl.insert(1, "benchmark", bench)
        tbl["verdict_level"] = res["verdict"]["level"]
        out_parts.append(tbl)
    return pd.concat(out_parts, ignore_index=True)


def _collect_batch_hotel_domain_psi() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    # 1. Simulated batches 0..9 on v1_opspam val and v1_deception val (replacing timestamp axis)
    for bench in ("v1_opspam", "v1_deception"):
        ref_tr = load_safe_split_df("train", benchmark=bench)
        cur_va = load_safe_split_df("val", benchmark=bench)
        batches = simulated_batches(cur_va, n=10)
        for b_id in range(10):
            sub = cur_va[batches == b_id]
            res = evaluate_monitoring_batch(sub, benchmark=bench, ref_df=ref_tr, scope_type="batch")
            dt = res["drift_table"].set_index("feature")
            rows.append(
                {
                    "axis_type": "simulated_batch",
                    "benchmark": bench,
                    "slice_name": f"lo_{b_id}",
                    "n_cur": int(len(sub)),
                    "psi_word_count": float(dt.loc["word_count", "psi"]),
                    "psi_char_len": float(dt.loc["char_len", "psi"]),
                    "psi_upper_word_ratio": float(dt.loc["upper_word_ratio", "psi"]),
                    "psi_digit_ratio": float(dt.loc["digit_ratio", "psi"]),
                    "psi_pron_1sg_ratio": float(dt.loc["pron_1sg_ratio", "psi"]),
                    "max_psi": float(res["max_psi"]),
                    "n_red": int(res["n_red"]),
                    "n_yellow": int(res["n_yellow"]),
                    "verdict_level": res["verdict"]["level"],
                }
            )

    # 2. Unseen OpSpam val hotels (Ott fold 1: hilton, james, monaco, sofitel) vs S1 train
    op_tr_s1 = load_safe_split_df("train", benchmark="v1_opspam")
    op_tr_s1 = op_tr_s1[op_tr_s1["source"] == "S1"]
    op_va = load_safe_split_df("val", benchmark="v1_opspam")
    op_va_s1 = op_va[op_va["source"] == "S1"]
    for ent in sorted(op_va_s1["entity"].dropna().astype(str).unique()):
        sub = op_va_s1[op_va_s1["entity"].astype(str) == ent]
        res = evaluate_monitoring_batch(sub, benchmark="v1_opspam", ref_df=op_tr_s1, scope_type="entity")
        dt = res["drift_table"].set_index("feature")
        rows.append(
            {
                "axis_type": "hotel_entity",
                "benchmark": "v1_opspam",
                "slice_name": ent,
                "n_cur": int(len(sub)),
                "psi_word_count": float(dt.loc["word_count", "psi"]),
                "psi_char_len": float(dt.loc["char_len", "psi"]),
                "psi_upper_word_ratio": float(dt.loc["upper_word_ratio", "psi"]),
                "psi_digit_ratio": float(dt.loc["digit_ratio", "psi"]),
                "psi_pron_1sg_ratio": float(dt.loc["pron_1sg_ratio", "psi"]),
                "max_psi": float(res["max_psi"]),
                "n_red": int(res["n_red"]),
                "n_yellow": int(res["n_yellow"]),
                "verdict_level": res["verdict"]["level"],
            }
        )

    # 3. Deception val domains (hotel, restaurant, doctor) vs train
    dec_tr = load_safe_split_df("train", benchmark="v1_deception")
    dec_va = load_safe_split_df("val", benchmark="v1_deception")
    for dom in sorted(dec_va["domain"].dropna().astype(str).unique()):
        sub = dec_va[dec_va["domain"].astype(str) == dom]
        res = evaluate_monitoring_batch(sub, benchmark="v1_deception", ref_df=dec_tr, scope_type="domain")
        dt = res["drift_table"].set_index("feature")
        rows.append(
            {
                "axis_type": "domain_slice",
                "benchmark": "v1_deception",
                "slice_name": dom,
                "n_cur": int(len(sub)),
                "psi_word_count": float(dt.loc["word_count", "psi"]),
                "psi_char_len": float(dt.loc["char_len", "psi"]),
                "psi_upper_word_ratio": float(dt.loc["upper_word_ratio", "psi"]),
                "psi_digit_ratio": float(dt.loc["digit_ratio", "psi"]),
                "psi_pron_1sg_ratio": float(dt.loc["pron_1sg_ratio", "psi"]),
                "max_psi": float(res["max_psi"]),
                "n_red": int(res["n_red"]),
                "n_yellow": int(res["n_yellow"]),
                "verdict_level": res["verdict"]["level"],
            }
        )

    return pd.DataFrame(rows)


def _collect_prediction_score_drift() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    dist_cache: dict[str, np.ndarray] = {}

    # --- Tier 1 (`p_AI`, Task 13 v1 S2 OOF vs val slices) ---
    id13 = RESULTS / "b6_mo_hinh" / "id13_outputs"
    p_t1_oof = pd.read_parquet(id13 / "oof_tier1_baseline_v1_opspam_s2.parquet")["p"].astype(float)
    t1_val_all = pd.read_parquet(id13 / "val_tier1_baseline_v1_opspam_all.parquet")
    t1_dec = pd.read_parquet(id13 / "val_tier1_fpr_v1_deception.parquet")
    dist_cache["t1_s2_oof"] = p_t1_oof.to_numpy()
    dist_cache["t1_s2_val"] = t1_val_all.loc[t1_val_all["source"] == "S2", "p"].astype(float).to_numpy()
    dist_cache["t1_s1_val"] = t1_val_all.loc[t1_val_all["source"] == "S1", "p"].astype(float).to_numpy()
    dist_cache["t1_dec_doctor"] = t1_dec.loc[t1_dec["domain"] == "doctor", "p"].astype(float).to_numpy()

    for label, sub_s in [
        ("T1 S2 val vs S2 OOF", t1_val_all.loc[t1_val_all["source"] == "S2", "p"]),
        ("T1 OpSpam S1 val vs S2 OOF (nguon Nguoi thuan)", t1_val_all.loc[t1_val_all["source"] == "S1", "p"]),
        ("T1 Deception all val vs S2 OOF (lech linh vuc)", t1_dec["p"]),
        ("T1 Deception doctor vs S2 OOF", t1_dec.loc[t1_dec["domain"] == "doctor", "p"]),
    ]:
        m = compute_drift_metrics(p_t1_oof, sub_s.astype(float), numeric=True, bins=10)
        rows.append({"score_type": "p_AI (T1_LR_v1)", "benchmark": "v1_opspam/deception", "slice": label, **m})

    # --- Tier 2 (`p_Gia`, Task 32/39 PP #2a OOF vs val + hotels + domains + probe) ---
    id32 = RESULTS / "b6_mo_hinh" / "id32_outputs" / "local_parquets"
    id39 = RESULTS / "b6_mo_hinh" / "id39_outputs" / "local_parquets"

    for bench, group_col in [("v1_opspam", "entity"), ("v1_deception", "domain")]:
        oof_p = pd.read_parquet(id32 / f"oof_{bench}_pp2a_hybrid_svc.parquet")["p"].astype(float)
        val_df = pd.read_parquet(id39 / f"val_{bench}_pp2a_hybrid_svc_5seed_mean.parquet")
        dist_cache[f"t2_{bench}_oof"] = oof_p.to_numpy()
        dist_cache[f"t2_{bench}_val"] = val_df["p"].astype(float).to_numpy()

        m_all = compute_drift_metrics(oof_p, val_df["p"].astype(float), numeric=True, bins=10)
        rows.append({"score_type": "p_Gia (PP2a_HybridSVC)", "benchmark": bench, "slice": f"{bench}_val_all", **m_all})

        for gval in sorted(val_df[group_col].dropna().astype(str).unique()):
            sub = val_df.loc[val_df[group_col].astype(str) == gval, "p"].astype(float)
            mg = compute_drift_metrics(oof_p, sub, numeric=True, bins=10)
            rows.append({"score_type": "p_Gia (PP2a_HybridSVC)", "benchmark": bench, "slice": f"{group_col}={gval}", **mg})
            if bench == "v1_deception" and gval == "doctor":
                dist_cache["t2_dec_doctor"] = sub.to_numpy()

        # Simulate realistic covariate shift probe (`short_caps_shift` derived from val) and score live
        ckpt = MODEL / "tier2" / "stability_5seed" / f"v1_{bench}_pp2a_hybrid_svc_seed2028.joblib"
        if ckpt.exists():
            clf = joblib.load(ckpt)
            probe_df = build_drift_probe_csv(benchmark=bench, scenario="short_caps_shift", seed=317)
            p_probe = pd.Series(clf.predict_proba(probe_df)[:, 1].astype(float))
            dist_cache[f"t2_{bench}_probe"] = p_probe.to_numpy()
            mp = compute_drift_metrics(oof_p, p_probe, numeric=True, bins=10)
            rows.append({"score_type": "p_Gia (PP2a_HybridSVC)", "benchmark": bench, "slice": "probe_short_caps_shift", **mp})

    return pd.DataFrame(rows), dist_cache


def _plot_figures(batch_hotel_df: pd.DataFrame, score_df: pd.DataFrame, dist_cache: dict[str, np.ndarray]) -> None:
    # Figure 1: Simulated Batches (0..9) + Unseen Hotels (entity) + Domains PSI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.1), dpi=155)

    b_op = batch_hotel_df[(batch_hotel_df["axis_type"] == "simulated_batch") & (batch_hotel_df["benchmark"] == "v1_opspam")].copy()
    x1 = np.arange(len(b_op))
    ax1.plot(x1, b_op["psi_word_count"], marker="o", linewidth=2.0, color="#2563EB", label="PSI word_count (OpSpam)")
    ax1.plot(x1, b_op["psi_upper_word_ratio"], marker="s", linewidth=2.0, linestyle="--", color="#0D9488", label="PSI upper_word_ratio")
    ax1.axhline(PSI_WARN_THRESHOLD, color="#D97706", linestyle="--", linewidth=1.2, label="Ngưỡng Cảnh báo (0.10)")
    ax1.axhline(PSI_ALERT_THRESHOLD, color="#DC2626", linestyle=":", linewidth=1.3, label="Ngưỡng Báo động (0.25)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(b_op["slice_name"], fontsize=8.5)
    ax1.set_ylabel("PSI so với tập train")
    ax1.set_title("A. PSI theo 10 Lô giả lập 0..9 (v1_opspam val)\n(lo_0 gom S1 -> tang tu nhien do khac nguon)", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, loc="upper right")

    ent_dom = batch_hotel_df[batch_hotel_df["axis_type"].isin(["hotel_entity", "domain_slice"])].copy()
    labels_2 = [f"Op:{r['slice_name']}" if r["axis_type"] == "hotel_entity" else f"Dec:{r['slice_name']}" for _, r in ent_dom.iterrows()]
    x2 = np.arange(len(ent_dom))
    ax2.bar(x2 - 0.18, ent_dom["psi_word_count"], width=0.36, color="#3B82F6", label="PSI word_count")
    ax2.bar(x2 + 0.18, ent_dom["psi_upper_word_ratio"], width=0.36, color="#F59E0B", label="PSI upper_word_ratio")
    ax2.axhline(PSI_WARN_THRESHOLD, color="#D97706", linestyle="--", linewidth=1.2, label="Warn (0.10)")
    ax2.axhline(PSI_ALERT_THRESHOLD, color="#DC2626", linestyle=":", linewidth=1.3, label="Alert (0.25)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_2, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("PSI")
    ax2.set_title("B. PSI theo Khách sạn chưa gặp & Lĩnh vực (T2 Đổi dữ liệu)\n(Kiem che do loi Domain Shift & C10 Loi 7)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(B8_DIR / "t46_psi_batches_and_hotels.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Score Distribution (`p_Gia`) & Score PSI across slices + drift probe
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), dpi=155)

    bins = np.linspace(0.0, 1.0, 11)
    ax1.hist(dist_cache["t2_v1_opspam_oof"], bins=bins, density=True, alpha=0.35, color="#2563EB", label="OpSpam Train OOF (PP #2a)")
    ax1.hist(dist_cache["t2_v1_opspam_val"], bins=bins, density=True, histtype="step", linewidth=2.2, color="#059669", label="OpSpam Val (N=319)")
    if "t2_dec_doctor" in dist_cache:
        ax1.hist(dist_cache["t2_dec_doctor"], bins=bins, density=True, histtype="step", linewidth=2.2, linestyle="--", color="#D97706", label="Deception Doctor Val (Domain Shift)")
    if "t2_v1_opspam_probe" in dist_cache:
        ax1.hist(dist_cache["t2_v1_opspam_probe"], bins=bins, density=True, histtype="step", linewidth=2.2, linestyle=":", color="#DC2626", label="Mo phong Troi Ngan + ALL CAPS")
    ax1.set_xlabel("Xác suất Tầng 2 p_Gia")
    ax1.set_ylabel("Mật độ")
    ax1.set_title("A. So khớp phân phối p_Gia: OOF vs Val vs Lệch miền & Probe", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8)

    t2_sc = score_df[score_df["score_type"] == "p_Gia (PP2a_HybridSVC)"].copy()
    t2_sc["short_lbl"] = t2_sc["benchmark"].str.replace("v1_", "") + ":" + t2_sc["slice"].str.replace("_val_all", "all").str.replace("entity=", "").str.replace("domain=", "")
    x_s = np.arange(len(t2_sc))
    colors_s = ["#DC2626" if v >= PSI_ALERT_THRESHOLD else ("#D97706" if v >= PSI_WARN_THRESHOLD else "#10B981") for v in t2_sc["psi"]]
    ax2.barh(x_s, t2_sc["psi"], color=colors_s, alpha=0.9)
    ax2.axvline(PSI_WARN_THRESHOLD, color="#D97706", linestyle="--", linewidth=1.2, label="Warn (0.10)")
    ax2.axvline(PSI_ALERT_THRESHOLD, color="#DC2626", linestyle=":", linewidth=1.3, label="Retrain Trigger (0.25)")
    ax2.set_yticks(x_s)
    ax2.set_yticklabels(t2_sc["short_lbl"], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("PSI(p_Gia vs OOF train)")
    ax2.set_title("B. PSI Điểm Dự đoán p_Gia theo Thực thể, Miền & Probe", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(B8_DIR / "t46_score_distribution_and_alerts.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    logger.info("Starting Task 46 Step 8 Empirical Drift & Governance generation (train/val ONLY).")
    plan_df = get_monitoring_plan_table()
    fm_df = get_failure_modes_table()
    retrain_df = get_retraining_policy_table()

    plan_df.to_csv(B8_DIR / "t46_monitoring_plan.csv", index=False, encoding="utf-8")
    fm_df.to_csv(B8_DIR / "t46_failure_modes.csv", index=False, encoding="utf-8")
    retrain_df.to_csv(B8_DIR / "t46_retraining_policy.csv", index=False, encoding="utf-8")

    tv_df = _collect_train_val_and_cross_domain_drift()
    tv_df.to_csv(B8_DIR / "t46_train_vs_val_drift.csv", index=False, encoding="utf-8")

    bh_df = _collect_batch_hotel_domain_psi()
    bh_df.to_csv(B8_DIR / "t46_batch_and_hotel_psi.csv", index=False, encoding="utf-8")

    sc_df, dist_cache = _collect_prediction_score_drift()
    sc_df.to_csv(B8_DIR / "t46_prediction_score_drift.csv", index=False, encoding="utf-8")

    _plot_figures(bh_df, sc_df, dist_cache)

    summary = {
        "task": "Task 46 v1 — Step 8 Model Monitoring Plan, Failure Modes, Retraining & Empirical PSI",
        "strict_val_only": True,
        "thresholds": {"psi_warn": PSI_WARN_THRESHOLD, "psi_alert_retrain": PSI_ALERT_THRESHOLD},
        "counts": {
            "monitoring_metrics": int(len(plan_df)),
            "failure_modes": int(len(fm_df)),
            "retraining_policies": int(len(retrain_df)),
            "simulated_batches_checked": int((bh_df["axis_type"] == "simulated_batch").sum()),
            "hotels_checked": int((bh_df["axis_type"] == "hotel_entity").sum()),
            "domains_checked": int((bh_df["axis_type"] == "domain_slice").sum()),
        },
        "highlights": {
            "opspam_s2_max_feature_psi": float(tv_df.loc[tv_df["comparison_id"] == "opspam_S2_train_vs_val", "psi"].max()),
            "opspam_s1_max_feature_psi": float(tv_df.loc[tv_df["comparison_id"] == "opspam_S1_train_vs_val", "psi"].max()),
            "deception_max_feature_psi": float(tv_df.loc[tv_df["comparison_id"] == "deception_train_vs_val", "psi"].max()),
            "cross_domain_max_feature_psi": float(tv_df.loc[tv_df["comparison_id"] == "cross_domain_opspamS1_vs_decNonHotel", "psi"].max()),
        },
    }
    (B8_DIR / "t46_monitoring_summary.json").write_text(
        json.dumps(_clean_json(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    logger.info("Task 46 artifacts written to %s", B8_DIR)


if __name__ == "__main__":
    main()
