"""Task 39: Five-seed stability evaluation (`2026..2030`) for Top-2 Tier-2 ML/DL candidates on S1.

Selected candidates from Task 32 (`06_Results/b6_mo_hinh/ID_32_t2_tai_lap_va_optuna.md`) per PRE_REGISTRATION.md:
1. Top-1: PP #6 Inductive Attr-Attn DL (`InductiveAttrClassifier` — best Val Macro-F1=0.65506, PR-AUC=0.86931).
2. Top-2: PP #2b Hybrid LightGBM Optuna#50 (`HybridLGBMClassifier` — Val Macro-F1=0.64786, PR-AUC=0.86178).

Both candidates are evaluated across ALL 5 stability seeds (`stability_seeds()` -> [2026, 2027, 2028, 2029, 2030]) on
both feature regimes (`text_meta` primary and `text_only` fallback for `TwoTierPipeline`), strictly on locked
`train (S1) -> val (S1)` (never touching `test`).

Usage (from ds317-nhom4 root):
    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/05_t2_mldl_5seed.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed as default_seed, stability_seeds  # noqa: E402
from src.eval import bootstrap_ci, evaluate, log_run  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.tier2 import (  # noqa: E402
    HybridLGBMClassifier,
    InductiveAttrClassifier,
    load_locked_s1_split,
    sha256_file,
)
from src.paths import MODEL, RESULTS  # noqa: E402

DEFAULT_SEED = default_seed()
STABILITY_SEEDS = stability_seeds()
OUT_DIR = RESULTS / "b6_mo_hinh" / "id39_outputs"
CKPT_DIR = MODEL / "tier2" / "stability_5seed"
LOCK_PATH = MODEL / "tier2" / "stability_5seed_lock.json"
SCRIPT_REL = "03_SourceCode/scripts/05_t2_mldl_5seed.py"
NOTEBOOK_REL = "03_SourceCode/notebooks/ID_39_t2_mldl_5seed.ipynb"
logger = get_logger("task39_5seed")

# Exact Optuna#50 hyperparameters locked in Task 32 (`t2_hybrid_lgbm_optuna_{text,meta}.joblib`)
OPTUNA_LGBM_PARAMS: dict[str, dict[str, Any]] = {
    "text_only": {
        "n_estimators": 250,
        "learning_rate": 0.046284325810938984,
        "num_leaves": 43,
        "max_depth": 8,
        "min_child_samples": 125,
        "subsample": 0.9151532849539133,
        "colsample_bytree": 0.823842965363773,
        "reg_alpha": 0.1386032898460618,
        "reg_lambda": 0.19592484031089105,
        "scale_pos_weight": 0.3660625555269818,
    },
    "text_meta": {
        "n_estimators": 200,
        "learning_rate": 0.03569577828718998,
        "num_leaves": 57,
        "max_depth": 6,
        "min_child_samples": 103,
        "subsample": 0.684119080105064,
        "colsample_bytree": 0.8417339089181193,
        "reg_alpha": 0.17943857859866177,
        "reg_lambda": 0.019176451981187625,
        "scale_pos_weight": 0.36706877765282275,
    },
}

# Exact Task 32 config locked in `t2_inductive_attr_attn_{text,meta}.joblib`
INDUCTIVE_ATTR_PARAMS: dict[str, Any] = {
    "lex_svd_dim": 64,
    "hidden_dim": 96,
    "dropout": 0.35,
    "lr": 1e-3,
    "batch_size": 256,
    "epochs": 14,
    "focal_gamma": 1.0,
    "pos_weight": 0.45,
}


def set_global_seed(seed_value: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically before each run."""
    import torch

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)


def make_prediction_frame(pre_df: pd.DataFrame, p_gia: np.ndarray) -> pd.DataFrame:
    """Construct canonical prediction DataFrame compatible with `src.eval.evaluate`."""
    p_arr = np.clip(np.asarray(p_gia, dtype=float), 0.0, 1.0)
    return pd.DataFrame(
        {
            "review_id": pre_df["review_id"].to_numpy(),
            "group_id": pre_df["group_id"].to_numpy(),
            "y_true": pre_df["y_t2"].to_numpy(),
            "p": p_arr,
            "y_pred": np.where(p_arr >= 0.5, "Gia", "That"),
        }
    )


def summarize_stability_records(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into `mean`, `std` (ddof=1), `min`, `max` table per candidate."""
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
    rows: list[dict[str, Any]] = []
    for (candidate_id, model_label, feature_mode), grp in per_seed_df.groupby(
        ["candidate_id", "model_label", "feature_mode"], sort=False
    ):
        row: dict[str, Any] = {
            "candidate_id": candidate_id,
            "model_label": model_label,
            "feature_mode": feature_mode,
            "n_seeds": int(len(grp)),
            "seeds": ",".join(str(int(s)) for s in grp["seed"].tolist()),
        }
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
            row[f"{prefix}_fmt"] = f"{mean_v:.5f} +- {std_v:.5f} [{min_v:.5f}, {max_v:.5f}]"
        # Pick median Macro-F1 seed as representative checkpoint
        ordered = grp.sort_values("Macro-F1").reset_index(drop=True)
        rep = ordered.iloc[len(ordered) // 2]
        row["rep_seed"] = int(rep["seed"])
        row["rep_MacroF1"] = float(rep["Macro-F1"])
        row["rep_ckpt_sha256"] = str(rep["checkpoint_sha256"])
        rows.append(row)
    return pd.DataFrame(rows)


def _candidate_specs() -> list[tuple[str, str, str, Callable[[int], Any], dict[str, Any]]]:
    specs: list[tuple[str, str, str, Callable[[int], Any], dict[str, Any]]] = []
    for mode in ("text_meta", "text_only"):
        specs.append(
            (
                f"pp6_inductive_attr_{mode}",
                "Top-1: PP #6 Inductive Attr-Attn DL",
                mode,
                lambda s, m=mode: InductiveAttrClassifier(feature_mode=m, seed=s, **INDUCTIVE_ATTR_PARAMS),
                dict(INDUCTIVE_ATTR_PARAMS),
            )
        )
    for mode in ("text_meta", "text_only"):
        lgb_p = OPTUNA_LGBM_PARAMS[mode]
        specs.append(
            (
                f"pp2b_lgbm_optuna_{mode}",
                "Top-2: PP #2b Hybrid LGBM Optuna#50",
                mode,
                lambda s, m=mode, p=lgb_p: HybridLGBMClassifier(
                    feature_mode=m, lgbm_params=p, svd_word_k=64, svd_char_k=32, seed=s
                ),
                {"svd_word_k": 64, "svd_char_k": 32, **lgb_p},
            )
        )
    return specs


def run_five_seed_stability(
    seeds: list[int] | None = None,
    write_logs: bool = True,
    resume_existing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute 5-seed training on `train (S1)` and evaluation on `val (S1)` for Top-2 ML/DL models."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    used_seeds = list(seeds or STABILITY_SEEDS)

    t_start = time.perf_counter()
    _, pre_tr, meta_tr = load_locked_s1_split("train")
    _, pre_va, meta_va = load_locked_s1_split("val")
    logger.info(
        "Loaded locked S1 splits: train=%d (sha=%s...), val=%d (sha=%s...)",
        len(pre_tr),
        meta_tr["sha256"][:10],
        len(pre_va),
        meta_va["sha256"][:10],
    )

    prev_times: dict[tuple[str, int], float] = {}
    prev_csv = OUT_DIR / "t39_per_seed_metrics.csv"
    if resume_existing and prev_csv.exists():
        for _, pr in pd.read_csv(prev_csv).iterrows():
            prev_times[(str(pr["candidate_id"]), int(pr["seed"]))] = float(pr.get("elapsed_sec", 0.0))

    per_seed_rows: list[dict[str, Any]] = []
    ensemble_probs: dict[str, list[np.ndarray]] = {}
    lock_entries: dict[str, Any] = {}

    for cand_id, model_label, mode, builder, hparams in _candidate_specs():
        ensemble_probs[cand_id] = []
        for s in used_seeds:
            ckpt_path = CKPT_DIR / f"{cand_id}_seed{s}.joblib"
            pred_path = OUT_DIR / f"val_{cand_id}_seed{s}.parquet"

            if resume_existing and ckpt_path.exists() and pred_path.exists():
                p_val = pd.read_parquet(pred_path)["p"].to_numpy(dtype=float)
                elapsed = prev_times.get((cand_id, int(s)), 0.0)
            else:
                set_global_seed(s)
                t0 = time.perf_counter()
                clf = builder(s)
                clf.fit(pre_tr, pre_tr["y_t2"])
                p_val = clf.predict_proba(pre_va)[:, 1]
                elapsed = time.perf_counter() - t0
                joblib.dump(clf, ckpt_path)
                make_prediction_frame(pre_va, p_val).to_parquet(pred_path, index=False)

            ensemble_probs[cand_id].append(p_val)
            ckpt_sha = sha256_file(ckpt_path)
            ev = evaluate(pred_path, pos_label="Gia", neg_label="That")

            row = {
                "candidate_id": cand_id,
                "model_label": model_label,
                "feature_mode": mode,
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
                "val_pred_rel": f"06_Results/b6_mo_hinh/id39_outputs/{pred_path.name}",
            }
            per_seed_rows.append(row)
            lock_entries[f"{cand_id}_seed{s}"] = {
                "candidate_id": cand_id,
                "feature_mode": mode,
                "seed": int(s),
                "checkpoint_file": row["checkpoint_rel"],
                "checkpoint_sha256": ckpt_sha,
                "val_MacroF1": round(row["Macro-F1"], 6),
            }
            logger.info(
                "[%s | seed=%d] Macro-F1=%.5f (That=%.5f, Gia=%.5f) PR-AUC=%.5f FPR=%.4f in %.1fs",
                cand_id,
                s,
                row["Macro-F1"],
                row["F1_That"],
                row["F1_Gia"],
                row["PR-AUC"],
                row["FPR_to_oan"],
                elapsed,
            )

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(OUT_DIR / "t39_per_seed_metrics.csv", index=False)

    summary_df = summarize_stability_records(per_seed_df)

    # Evaluate 5-seed probability-averaged ensemble + paired bootstrap vs Task 14 baselines (when present)
    t14_text_path = RESULTS / "b6_mo_hinh" / "id14_outputs" / "val_tier2_tfidf_text.parquet"
    t14_meta_path = RESULTS / "b6_mo_hinh" / "id14_outputs" / "val_tier2_tfidf_meta.parquet"
    ens_rows: list[dict[str, Any]] = []
    for cand_id, model_label, mode, _, hparams in _candidate_specs():
        p_ens = np.mean(np.vstack(ensemble_probs[cand_id]), axis=0)
        ens_path = OUT_DIR / f"val_{cand_id}_5seed_mean.parquet"
        make_prediction_frame(pre_va, p_ens).to_parquet(ens_path, index=False)
        ev_ens = evaluate(ens_path, pos_label="Gia", neg_label="That")

        b_path = t14_meta_path if mode == "text_meta" else t14_text_path
        ci_note = "N/A (baseline parquet absent)"
        d_f1 = np.nan
        ci_lo = np.nan
        ci_hi = np.nan
        sig = None
        d_fpr = np.nan
        if b_path.exists():
            boot_f1 = bootstrap_ci(
                ens_path, b_path, metric="macro_f1", n_boot=2000, seed=DEFAULT_SEED, pos_label="Gia"
            )
            boot_fpr = bootstrap_ci(
                ens_path, b_path, metric="fpr_to_oan", n_boot=2000, seed=DEFAULT_SEED, pos_label="Gia"
            )
            d_f1 = float(boot_f1["diff"])
            ci_lo = float(boot_f1["ci_low"])
            ci_hi = float(boot_f1["ci_high"])
            sig = bool(boot_f1["significant"])
            d_fpr = float(boot_fpr["diff"])
            ci_note = f"dF1={d_f1:+.5f} [{ci_lo:+.4f}, {ci_hi:+.4f}] Sig={sig}; dFPR={d_fpr:+.4f}"

        ens_rows.append(
            {
                "candidate_id": cand_id,
                "model_label": model_label,
                "feature_mode": mode,
                "ens_MacroF1": float(ev_ens["Macro-F1"]),
                "ens_F1_That": float(ev_ens["f1_tung_lop"]["That"]),
                "ens_F1_Gia": float(ev_ens["f1_tung_lop"]["Gia"]),
                "ens_BalAcc": float(ev_ens["Balanced Acc"]),
                "ens_PR_AUC": float(ev_ens["PR-AUC"]),
                "ens_ROC_AUC": float(ev_ens["ROC-AUC"]),
                "ens_FPR": float(ev_ens["FPR_to_oan"]),
                "ens_ECE": float(ev_ens["ECE"]),
                "dMacroF1_vs_T14": d_f1,
                "CI95_low": ci_lo,
                "CI95_high": ci_hi,
                "Sig_vs_T14": sig,
                "dFPR_vs_T14": d_fpr,
            }
        )
        logger.info(
            "[%s | 5-seed ensemble] Macro-F1=%.5f PR-AUC=%.5f | %s",
            cand_id, ev_ens["Macro-F1"], ev_ens["PR-AUC"], ci_note,
        )

    ens_df = pd.DataFrame(ens_rows)
    merged_summary = summary_df.merge(
        ens_df, on=["candidate_id", "model_label", "feature_mode"], how="left"
    )
    merged_summary.to_csv(OUT_DIR / "t39_stability_summary.csv", index=False)

    LOCK_PATH.write_text(json.dumps(lock_entries, indent=2, ensure_ascii=False), encoding="utf-8")

    # Log 1 representative summary row per candidate to official 17-col log
    if write_logs:
        spec_hparams = {cid: hp for cid, _, _, _, hp in _candidate_specs()}
        for _, r in merged_summary.iterrows():
            cid = str(r["candidate_id"])
            rep_s = int(r["rep_seed"])
            log_run(
                run_id=f"T39_{cid}_5seed_val",
                nguoi="Khanh",
                buoc="39",
                tang="T2",
                mo_hinh=f"{r['model_label']} ({r['feature_mode']}, 5seed 2026-2030)",
                phien_ban_du_lieu="split_t11",
                hash_du_lieu=meta_va["sha256"],
                seed=rep_s,
                sieu_tham_so={"stability_seeds": used_seeds, "rep_seed": rep_s, **spec_hparams[cid]},
                tap_danh_gia="val",
                macro_f1=float(r["MacroF1_mean"]),
                f1_tung_lop={"Gia": float(r["F1_Gia_mean"]), "That": float(r["F1_That_mean"])},
                notebook=NOTEBOOK_REL,
                checkpoint_sha256=str(r["rep_ckpt_sha256"]),
                ghi_chu=(
                    f"5-seed mean+-std={r['MacroF1_mean']:.5f}+-{r['MacroF1_std']:.5f} "
                    f"[{r['MacroF1_min']:.5f},{r['MacroF1_max']:.5f}]; "
                    f"ensF1={r['ens_MacroF1']:.5f}; FPR={r['FPR_mean']:.4f}"
                ),
                duong_dan_artifact="06_Results/b6_mo_hinh/id39_outputs/t39_stability_summary.csv",
                upsert=True,
            )

    logger.info("Completed Task 39 5-seed stability in %.1fs.", time.perf_counter() - t_start)
    return per_seed_df, merged_summary, ens_df


if __name__ == "__main__":
    run_five_seed_stability()
