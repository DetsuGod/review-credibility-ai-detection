"""Task 39 (ban v1): Kiem dinh on dinh 5 seed (`2026..2030`) cho Top-2 Tang 2 ML/DL tren `v1_opspam` & `v1_deception`.

Tuan thu `KE_HOACH_DOI_DU_LIEU_T2.md`, `CHI_TIET_CONG_VIEC_THEO_ID.md` [39], `PRE_REGISTRATION.md`:
- Doc dung danh sach Top-2 + sieu tham so da tinh chinh tu Task 32 (`tier2_task32_v1_summary.json`) cho tung benchmark doc lap:
  - `v1_opspam` (959 train -> 319 val): Top-1 `PP #2a Hybrid CalibLinearSVC`, Top-2 `PP #6 Inductive Attr-Attn DL`.
  - `v1_deception` (1,701 train -> 566 val): Top-1 `PP #2a Hybrid CalibLinearSVC`, Top-2 `PP #6 Inductive Attr-Attn DL`.
- 100% thuan van ban (`feature_mode="text_only"`, qua `src.serve.preprocess.preprocess`), khong dung `polarity` lam dac trung.
- Chay du 5 seed `[2026, 2027, 2028, 2029, 2030]`, bao cao `mean +- std`, `[min, max]` cua Macro-F1 & F1 tung lop, ensemble trung binh xac suat 5 seed + bootstrap phan tang CI95 (`B=2000, seed=317`) vs Task 14 `TF-IDF+LR(text_only)`.
- Luu checkpoint `.joblib` & `.parquet` cuc bo (khong commit len Git), khoa SHA-256 20 checkpoint vao `stability_5seed_lock.json`, ghi log 4 dong `T39_v1_*` vao `06_Results/nhat_ky_thuc_nghiem.csv`.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed as default_seed, stability_seeds  # noqa: E402
from src.eval import bootstrap_ci, evaluate, log_run  # noqa: E402
from src.eval.baseline_t2 import build_tfidf_lr_text  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.tier2 import (  # noqa: E402
    AspectCNNLSTMClassifier,
    HybridCalibratedSVCClassifier,
    HybridLGBMClassifier,
    InductiveAttrClassifier,
    MultiViewStackingClassifier,
    PosAttBiLSTMClassifier,
    load_v1_tier2_split,
    make_prediction_frame,
    sha256_file,
)
from src.models.tier2.repro_v1 import _attach_eval_cols, _extract_metrics, _predict_gia_proba, _subgroup_breakdown  # noqa: E402
from src.models.tier2.tune_v1 import _build_multiview_stacker_meta_builder  # noqa: E402
from src.paths import MODEL, RESULTS  # noqa: E402

DEFAULT_SEED = default_seed()
STABILITY_SEEDS = stability_seeds()
OUT_DIR = RESULTS / "b6_mo_hinh" / "id39_outputs"
PARQUET_DIR = OUT_DIR / "local_parquets"
CKPT_DIR = MODEL / "tier2" / "stability_5seed"
LOCK_PATH = MODEL / "tier2" / "stability_5seed_lock.json"
T32_SUMMARY_PATH = RESULTS / "b6_mo_hinh" / "id32_outputs" / "tier2_task32_v1_summary.json"
NOTEBOOK_REL = "03_SourceCode/notebooks/ID_39_t2_mldl_5seed.ipynb"
logger = get_logger("task39_5seed_v1")


def set_global_seed(seed_value: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically before each run."""
    import torch

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)


def summarize_stability_records(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into `mean`, `std` (ddof=1), `min`, `max` table per candidate.

    Supports both multi-benchmark (`benchmark` column present) and unit-test DataFrames without `benchmark`.
    """
    metric_cols = [
        ("Macro-F1", "MacroF1"),
        ("F1_That", "F1_That"),
        ("F1_Gia", "F1_Gia"),
        ("Balanced Acc", "BalAcc"),
        ("PR-AUC", "PR_AUC"),
        ("ROC-AUC", "ROC_AUC"),
        ("FPR_to_oan", "FPR"),
        ("ECE", "ECE"),
    ]
    group_cols = ["candidate_id", "model_label", "feature_mode"]
    if "benchmark" in per_seed_df.columns:
        group_cols = ["benchmark", *group_cols]

    rows: list[dict[str, Any]] = []
    for keys, grp in per_seed_df.groupby(group_cols, sort=False):
        if "benchmark" in per_seed_df.columns:
            bench_val, candidate_id, model_label, feature_mode = keys
            row: dict[str, Any] = {"benchmark": bench_val}
        else:
            candidate_id, model_label, feature_mode = keys
            row = {}

        row.update(
            {
                "candidate_id": candidate_id,
                "model_label": model_label,
                "feature_mode": feature_mode,
                "n_seeds": int(len(grp)),
                "seeds": ",".join(str(int(s)) for s in grp["seed"].tolist()),
            }
        )
        for col_in, prefix in metric_cols:
            vals = grp[col_in].to_numpy(dtype=float)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            min_v = float(np.min(vals))
            max_v = float(np.max(vals))
            row[f"{prefix}_mean"] = mean_v
            row[f"{prefix}_std"] = std_v
            row[f"{prefix}_min"] = min_v
            row[f"{prefix}_max"] = max_v
            row[f"{prefix}_fmt"] = f"{mean_v:.4f} +- {std_v:.4f} [{min_v:.4f}, {max_v:.4f}]"

        ordered = grp.sort_values(["Macro-F1", "seed"]).reset_index(drop=True)
        rep = ordered.iloc[len(ordered) // 2]
        row["rep_seed"] = int(rep["seed"])
        row["rep_MacroF1"] = float(rep["Macro-F1"])
        row["rep_ckpt_sha256"] = str(rep["checkpoint_sha256"])
        rows.append(row)
    return pd.DataFrame(rows)


def _build_tuned_model(model_key: str, params: dict[str, Any], seed_val: int) -> Any:
    """Instantiate exact Optuna-tuned pure-text model for a given stability seed."""
    if model_key == "pp2a_hybrid_svc":
        cw = None if params.get("class_weight") in (None, "None") else str(params["class_weight"])
        return HybridCalibratedSVCClassifier(
            feature_mode="text_only",
            C=float(params["C"]),
            dense_weight=float(params["dense_weight"]),
            class_weight=cw,
            max_iter=5000,
            cal_cv=int(params["cal_cv"]),
            cal_method=str(params["cal_method"]),
            word_ngram_max=int(params["word_ngram_max"]),
            word_min_df=int(params["word_min_df"]),
            char_min_df=int(params["char_min_df"]),
            seed=seed_val,
        )
    if model_key == "pp6_inductive_attr":
        return InductiveAttrClassifier(
            feature_mode="text_only",
            lex_svd_dim=int(params["lex_svd_dim"]),
            hidden_dim=int(params["hidden_dim"]),
            dropout=float(params["dropout"]),
            lr=float(params["lr"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            focal_gamma=float(params["focal_gamma"]),
            pos_weight=float(params["pos_weight"]),
            weight_decay=float(params["weight_decay"]),
            seed=seed_val,
        )
    if model_key == "pp2b_hybrid_lgbm":
        return HybridLGBMClassifier(feature_mode="text_only", lgbm_params=params, svd_word_k=64, svd_char_k=32, seed=seed_val)
    if model_key == "pp4_multiview_stacking":
        fam, mp = _build_multiview_stacker_meta_builder(params, seed_val)
        return MultiViewStackingClassifier(feature_mode="text_only", svd_dim=48, dl_epochs=12, meta_type=fam, meta_params=mp, seed=seed_val)
    if model_key == "pp3_posatt_bilstm":
        return PosAttBiLSTMClassifier(
            feature_mode="text_only",
            max_len=int(params["max_len"]),
            embed_dim=int(params["embed_dim"]),
            lstm_hidden=int(params["lstm_hidden"]),
            proj_dim=int(params["proj_dim"]),
            local_window=int(params["local_window"]),
            dropout=float(params["dropout"]),
            lr=float(params["lr"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            pos_weight=float(params["pos_weight"]),
            seed=seed_val,
        )
    if model_key == "pp5_aspect_cnn_lstm":
        return AspectCNNLSTMClassifier(
            feature_mode="text_only",
            max_len=int(params["max_len"]),
            embed_dim=int(params["embed_dim"]),
            dropout=float(params["dropout"]),
            lr=float(params["lr"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            pos_weight=float(params["pos_weight"]),
            seed=seed_val,
        )
    raise ValueError(f"Unsupported model_key={model_key!r}")


def _plot_5seed_diagnostics(per_seed_df: pd.DataFrame, summary_df: pd.DataFrame, baselines: dict[str, float]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=140)
    benches = [("v1_opspam", axes[0, 0], "v1_opspam (N=319)"), ("v1_deception", axes[0, 1], "v1_deception (N=566)")]

    for bench, ax, title in benches:
        sub_s = summary_df[summary_df["benchmark"] == bench].reset_index(drop=True)
        labels = [f"Top-{i+1}\n{r['model_label'].split(':')[0]}" for i, (_, r) in enumerate(sub_s.iterrows())]
        x = np.arange(len(sub_s))
        for i, (_, sr) in enumerate(sub_s.iterrows()):
            pts = per_seed_df.loc[
                (per_seed_df["benchmark"] == bench) & (per_seed_df["model_key"] == sr["model_key"]),
                "Macro-F1",
            ].to_numpy()
            jitter = np.linspace(-0.08, 0.08, len(pts))
            ax.scatter(np.full_like(pts, i, dtype=float) + jitter, pts, s=46, alpha=0.85, color="#1D4ED8", zorder=3)
        ax.errorbar(
            x,
            sub_s["MacroF1_mean"],
            yerr=sub_s["MacroF1_std"],
            fmt="D",
            color="#DC2626",
            capsize=6,
            markersize=7,
            lw=2,
            label="Mean +- Std (5 seeds)",
            zorder=4,
        )
        ax.scatter(x, sub_s["ens_MacroF1"], marker="*", s=180, color="#059669", zorder=5, label="5-seed Ensemble")
        ax.axhline(baselines[bench], ls="--", lw=1.3, color="#475569", label=f"Task 14 T2 LR ({baselines[bench]:.4f})")
        ax.set_xticks(x, labels)
        ax.set_ylim(0.74, 0.92)
        ax.set_ylabel("Macro-F1 (Val)")
        ax.set_title(f"{title}: 5-Seed Stability (2026-2030)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5, loc="lower left")

    # Panel C: FPR_to_oan comparison
    ax_c = axes[1, 0]
    c_labels = [f"{r['benchmark'].replace('v1_', '')}\n{r['model_key'].split('_')[0]}" for _, r in summary_df.iterrows()]
    xc = np.arange(len(summary_df))
    ax_c.bar(xc, summary_df["FPR_mean"] * 100.0, yerr=summary_df["FPR_std"] * 100.0, capsize=4, color=["#1E40AF", "#2563EB", "#D97706", "#F59E0B"])
    ax_c.axhline(10.0, ls="--", color="#DC2626", lw=1.2, label="KPI-03 (<= 10%, alpha=0.10)")
    ax_c.set_xticks(xc, c_labels)
    ax_c.set_ylabel("FPR To oan (%)")
    ax_c.set_title("5-Seed Mean FPR (That -> Gia) vs KPI-03")
    ax_c.grid(axis="y", alpha=0.25)
    ax_c.legend(fontsize=8.5)

    # Panel D: F1_Gia vs F1_That stability across seeds
    ax_d = axes[1, 1]
    w = 0.35
    b_gia = ax_d.bar(xc - w / 2, summary_df["F1_Gia_mean"], width=w, yerr=summary_df["F1_Gia_std"], capsize=3, color="#0F766E", label="F1_Gia (mean+-std)")
    b_that = ax_d.bar(xc + w / 2, summary_df["F1_That_mean"], width=w, yerr=summary_df["F1_That_std"], capsize=3, color="#B45309", label="F1_That (mean+-std)")
    ax_d.set_xticks(xc, c_labels)
    ax_d.set_ylim(0.65, 0.96)
    ax_d.set_ylabel("Class F1 (Val)")
    ax_d.set_title("Per-Class F1 Stability (Gia vs That)")
    ax_d.grid(axis="y", alpha=0.25)
    ax_d.legend(fontsize=8.5)
    for b in list(b_gia) + list(b_that):
        ax_d.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "t39_v1_5seed_stability.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)
    return fig_path


def run_five_seed_stability_v1(
    seeds: list[int] | None = None,
    write_logs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run 5-seed (`2026..2030`) stability for Top-2 ML/DL models on `v1_opspam` and `v1_deception`."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    used_seeds = list(seeds or STABILITY_SEEDS)
    t32_doc = json.loads(T32_SUMMARY_PATH.read_text(encoding="utf-8"))

    bench_configs = [
        ("v1_opspam", "v1-opspam", ["entity", "y_t2", "polarity"]),
        ("v1_deception", "v1-deception", ["domain", "y_t2", "polarity"]),
    ]

    per_seed_rows: list[dict[str, Any]] = []
    ens_rows: list[dict[str, Any]] = []
    lock_doc: dict[str, Any] = {}
    baselines: dict[str, float] = {}
    summary_json: dict[str, Any] = {"seeds": used_seeds, "source_task32": "06_Results/b6_mo_hinh/id32_outputs/tier2_task32_v1_summary.json", "benchmarks": {}}

    for benchmark, phien_ban, strata_cols in bench_configs:
        _, pre_tr, meta_tr = load_v1_tier2_split(benchmark, "train")
        _, pre_va, meta_va = load_v1_tier2_split(benchmark, "val")
        assert len(set(pre_tr["review_id"]) & set(pre_va["review_id"])) == 0

        x_tr = pre_tr["text_clean"].reset_index(drop=True)
        x_va = pre_va["text_clean"].reset_index(drop=True)
        y_tr_str = pre_tr["y_t2"].to_numpy()

        # Recompute Task 14 reference baseline (TF-IDF+LR text_only) for exact paired bootstrap
        t14_pipe = build_tfidf_lr_text(None, DEFAULT_SEED).fit(x_tr, y_tr_str)
        t14_gi = list(t14_pipe.classes_).index("Gia")
        p_t14_va = np.asarray(t14_pipe.predict_proba(x_va)[:, t14_gi], dtype=float)
        df_t14_va = _attach_eval_cols(make_prediction_frame(pre_va, p_t14_va), pre_va)
        ev_t14 = evaluate(df_t14_va, pos_label="Gia", neg_label="That")
        baselines[benchmark] = float(ev_t14["Macro-F1"])

        top2_list = t32_doc[benchmark]["top2_for_task39"]
        bench_doc: dict[str, Any] = {
            "phien_ban_du_lieu": phien_ban,
            "train_sha256": meta_tr["sha256"],
            "val_sha256": meta_va["sha256"],
            "n_train": int(len(pre_tr)),
            "n_val": int(len(pre_va)),
            "baseline_t14_macro_f1": float(ev_t14["Macro-F1"]),
            "candidates": {},
        }

        for item in top2_list:
            rank = int(item["rank"])
            model_key = str(item["model_key"])
            label = str(item["label"])
            best_params = dict(item["best_params"])
            cand_id = f"{benchmark}_{model_key}_text_only"

            seed_probs: list[np.ndarray] = []
            for s in used_seeds:
                set_global_seed(s)
                t0 = time.perf_counter()
                clf = _build_tuned_model(model_key, best_params, s)
                clf.fit(x_tr, y_tr_str)
                p_val = _predict_gia_proba(clf, x_va)
                elapsed = time.perf_counter() - t0

                ckpt_path = CKPT_DIR / f"v1_{benchmark}_{model_key}_seed{s}.joblib"
                joblib.dump(clf, ckpt_path)
                ckpt_sha = sha256_file(ckpt_path)

                pred_df = _attach_eval_cols(make_prediction_frame(pre_va, p_val), pre_va)
                pred_df.to_parquet(PARQUET_DIR / f"val_{benchmark}_{model_key}_seed{s}.parquet", index=False)
                ev = evaluate(pred_df, pos_label="Gia", neg_label="That")

                row = {
                    "benchmark": benchmark,
                    "rank_t32": rank,
                    "candidate_id": cand_id,
                    "model_key": model_key,
                    "model_label": f"Top-{rank}: {label}",
                    "feature_mode": "text_only",
                    "seed": int(s),
                    "Macro-F1": float(ev["Macro-F1"]),
                    "F1_That": float(ev["f1_tung_lop"]["That"]),
                    "F1_Gia": float(ev["f1_tung_lop"]["Gia"]),
                    "Balanced Acc": float(ev["Balanced Acc"]),
                    "PR-AUC": float(ev["PR-AUC"]),
                    "ROC-AUC": float(ev["ROC-AUC"]),
                    "FPR_to_oan": float(ev["FPR_to_oan"]),
                    "ECE": float(ev["ECE"]),
                    "S_perf": float(ev["S_perf"]),
                    "elapsed_sec": round(elapsed, 2),
                    "checkpoint_sha256": ckpt_sha,
                    "checkpoint_rel": f"05_Model/tier2/stability_5seed/{ckpt_path.name}",
                }
                per_seed_rows.append(row)
                seed_probs.append(p_val)
                lock_doc[f"{benchmark}_{model_key}_seed{s}"] = {
                    "benchmark": benchmark,
                    "rank_t32": rank,
                    "model_key": model_key,
                    "feature_mode": "text_only",
                    "seed": int(s),
                    "checkpoint_file": row["checkpoint_rel"],
                    "checkpoint_sha256": ckpt_sha,
                    "val_MacroF1": round(row["Macro-F1"], 6),
                }
                logger.info(
                    "[%s | Top-%d %s | seed=%d] F1=%.4f (That=%.4f, Gia=%.4f) PR=%.4f FPR=%.2f%% in %.1fs",
                    benchmark, rank, model_key, s, row["Macro-F1"], row["F1_That"], row["F1_Gia"], row["PR-AUC"], row["FPR_to_oan"] * 100.0, elapsed
                )

            p_ens = np.mean(np.vstack(seed_probs), axis=0)
            ens_df = _attach_eval_cols(make_prediction_frame(pre_va, p_ens), pre_va)
            ens_df.to_parquet(PARQUET_DIR / f"val_{benchmark}_{model_key}_5seed_mean.parquet", index=False)
            ev_ens = evaluate(ens_df, pos_label="Gia", neg_label="That")
            ci_ens = bootstrap_ci(ens_df, metric="macro_f1", n_boot=2000, strata_col=strata_cols, pos_label="Gia", seed=DEFAULT_SEED)
            boot_f1 = bootstrap_ci(ens_df, df_t14_va, metric="macro_f1", n_boot=2000, strata_col=strata_cols, pos_label="Gia", seed=DEFAULT_SEED)
            boot_fpr = bootstrap_ci(ens_df, df_t14_va, metric="fpr_to_oan", n_boot=2000, strata_col=strata_cols, pos_label="Gia", seed=DEFAULT_SEED)

            ens_rows.append(
                {
                    "benchmark": benchmark,
                    "rank_t32": rank,
                    "candidate_id": cand_id,
                    "model_key": model_key,
                    "model_label": f"Top-{rank}: {label}",
                    "feature_mode": "text_only",
                    "ens_MacroF1": float(ev_ens["Macro-F1"]),
                    "ens_F1_That": float(ev_ens["f1_tung_lop"]["That"]),
                    "ens_F1_Gia": float(ev_ens["f1_tung_lop"]["Gia"]),
                    "ens_BalAcc": float(ev_ens["Balanced Acc"]),
                    "ens_PR_AUC": float(ev_ens["PR-AUC"]),
                    "ens_ROC_AUC": float(ev_ens["ROC-AUC"]),
                    "ens_FPR": float(ev_ens["FPR_to_oan"]),
                    "ens_ECE": float(ev_ens["ECE"]),
                    "ens_CI95_low": float(ci_ens["ci_low"]),
                    "ens_CI95_high": float(ci_ens["ci_high"]),
                    "dMacroF1_vs_T14": float(boot_f1["diff"]),
                    "CI95_low": float(boot_f1["ci_low"]),
                    "CI95_high": float(boot_f1["ci_high"]),
                    "Sig_vs_T14": bool(boot_f1["significant"]),
                    "dFPR_vs_T14": float(boot_fpr["diff"]),
                }
            )
            bench_doc["candidates"][model_key] = {
                "rank_t32": rank,
                "label": label,
                "best_params": best_params,
                "ensemble_val": _extract_metrics(ev_ens),
                "ensemble_vs_t14": {
                    "diff_macro_f1": float(boot_f1["diff"]),
                    "ci_low": float(boot_f1["ci_low"]),
                    "ci_high": float(boot_f1["ci_high"]),
                    "significant": bool(boot_f1["significant"]),
                    "diff_fpr": float(boot_fpr["diff"]),
                },
                "by_domain_ens": _subgroup_breakdown(ens_df, "domain"),
                "by_polarity_ens": _subgroup_breakdown(ens_df, "polarity"),
            }
            logger.info(
                "[%s | Top-%d %s | 5-seed ENS] F1=%.4f dT14=%+.4f [%.4f, %.4f] Sig=%s FPR=%.2f%%",
                benchmark, rank, model_key, ev_ens["Macro-F1"], boot_f1["diff"], boot_f1["ci_low"], boot_f1["ci_high"], boot_f1["significant"], ev_ens["FPR_to_oan"] * 100.0
            )
        summary_json["benchmarks"][benchmark] = bench_doc

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(OUT_DIR / "t39_v1_per_seed_metrics.csv", index=False)
    per_seed_df.to_csv(OUT_DIR / "t39_per_seed_metrics.csv", index=False)

    agg_df = summarize_stability_records(per_seed_df)
    ens_df_all = pd.DataFrame(ens_rows)
    merged_summary = agg_df.merge(
        ens_df_all, on=["benchmark", "candidate_id", "model_label", "feature_mode"], how="left"
    )
    merged_summary.to_csv(OUT_DIR / "t39_v1_stability_summary.csv", index=False)
    merged_summary.to_csv(OUT_DIR / "t39_stability_summary.csv", index=False)

    for _, r in merged_summary.iterrows():
        b = str(r["benchmark"])
        mk = str(r["model_key"])
        summary_json["benchmarks"][b]["candidates"][mk]["stability_summary"] = {
            "MacroF1_mean": float(r["MacroF1_mean"]),
            "MacroF1_std": float(r["MacroF1_std"]),
            "MacroF1_min": float(r["MacroF1_min"]),
            "MacroF1_max": float(r["MacroF1_max"]),
            "F1_Gia_mean": float(r["F1_Gia_mean"]),
            "F1_Gia_std": float(r["F1_Gia_std"]),
            "F1_That_mean": float(r["F1_That_mean"]),
            "F1_That_std": float(r["F1_That_std"]),
            "PR_AUC_mean": float(r["PR_AUC_mean"]),
            "FPR_mean": float(r["FPR_mean"]),
            "ECE_mean": float(r["ECE_mean"]),
            "rep_seed": int(r["rep_seed"]),
            "rep_MacroF1": float(r["rep_MacroF1"]),
            "rep_ckpt_sha256": str(r["rep_ckpt_sha256"]),
        }

    fig_path = _plot_5seed_diagnostics(per_seed_df, merged_summary, baselines)
    sum_json_path = OUT_DIR / "t39_v1_summary.json"
    sum_json_path.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    LOCK_PATH.write_text(json.dumps(lock_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if write_logs:
        art_str = "; ".join(
            [
                (OUT_DIR / "t39_v1_stability_summary.csv").relative_to(RESULTS.parent).as_posix(),
                fig_path.relative_to(RESULTS.parent).as_posix(),
            ]
        )
        for _, r in merged_summary.iterrows():
            b = str(r["benchmark"])
            mk = str(r["model_key"])
            bdoc = summary_json["benchmarks"][b]
            hp = {
                "feature_mode": "text_only",
                "stability_seeds": used_seeds,
                "rep_seed": int(r["rep_seed"]),
                **bdoc["candidates"][mk]["best_params"],
            }
            log_run(
                run_id=f"T39_{b}_{mk}_5seed_val",
                nguoi="Khanh",
                buoc="39",
                tang="T2",
                mo_hinh=f"{r['model_label']} (5seed 2026-2030, text_only)",
                phien_ban_du_lieu=bdoc["phien_ban_du_lieu"],
                hash_du_lieu=bdoc["val_sha256"],
                tap_danh_gia="val",
                macro_f1=float(r["MacroF1_mean"]),
                f1_tung_lop={"Gia": float(r["F1_Gia_mean"]), "That": float(r["F1_That_mean"])},
                notebook=NOTEBOOK_REL,
                duong_dan_artifact=art_str,
                sieu_tham_so=hp,
                seed=int(r["rep_seed"]),
                checkpoint_sha256=str(r["rep_ckpt_sha256"]),
                ghi_chu=f"5-seed mean+-std={r['MacroF1_mean']:.4f}+-{r['MacroF1_std']:.4f} [{r['MacroF1_min']:.4f},{r['MacroF1_max']:.4f}]; ensF1={r['ens_MacroF1']:.4f}; dT14={r['dMacroF1_vs_T14']:+.4f} Sig={bool(r['Sig_vs_T14'])}; FPR={r['FPR_mean']:.4f}",
                upsert=True,
            )

    return per_seed_df, merged_summary, summary_json


if __name__ == "__main__":
    run_five_seed_stability_v1(write_logs=True)
