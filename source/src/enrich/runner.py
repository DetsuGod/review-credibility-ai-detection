"""Shared 4-context enrichment experiment runner (Task 30, Plan §8.2 & §9)."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.enrich.features import TIER1_FORBIDDEN_ENRICH_COLS
from src.eval import bootstrap_ci, evaluate, log_run


def _default_stability_seeds() -> list[int]:
    try:
        seeds_cfg = load_config("seeds")
        vals = seeds_cfg.get("stability")
        if isinstance(vals, list) and vals:
            return [int(s) for s in vals]
    except FileNotFoundError:
        pass
    return [2026, 2027, 2028, 2029, 2030]


def _align_features(
    base_df: pd.DataFrame,
    enrich_df: pd.DataFrame | None,
    base_cols: Sequence[str],
    enrich_cols: Sequence[str],
) -> pd.DataFrame:
    """Merge base features with optional enrichment columns by review_id (or index)."""
    X = base_df[list(base_cols)].copy().reset_index(drop=True)
    if enrich_df is None or not enrich_cols:
        return X

    cols = list(enrich_cols)
    if "review_id" in base_df.columns and "review_id" in enrich_df.columns:
        merged = base_df[["review_id"]].merge(enrich_df[["review_id"] + cols], on="review_id", how="left")
        extra = merged[cols].reset_index(drop=True)
    else:
        if len(base_df) != len(enrich_df):
            raise ValueError("Enrichment DataFrame length mismatch with base DataFrame.")
        extra = enrich_df[cols].reset_index(drop=True)

    for c in cols:
        X[c] = extra[c].to_numpy()
    return X


def _predict_pos_proba(est: Any, X: pd.DataFrame, pos_label: Any) -> np.ndarray:
    probs = np.asarray(est.predict_proba(X), dtype=float)
    if probs.ndim == 1:
        return np.clip(probs, 0.0, 1.0)
    classes = list(getattr(est, "classes_", []))
    idx = classes.index(pos_label) if pos_label in classes else (1 if probs.shape[1] > 1 else 0)
    return np.clip(probs[:, idx], 0.0, 1.0)


def run_contexts(
    base: Mapping[str, Any],
    enrich_sets: Mapping[str, Mapping[str, Any] | None],
    model: Callable[[int], Any],
    seeds: Sequence[int] | None = None,
    *,
    tang: str = "T2",
    buoc: str = "B5 - Lam giau",
    nguoi: str = "Kiet",
    phien_ban_du_lieu: str = "v1-opspam",
    hash_du_lieu: str = "",
    notebook: str = "",
    duong_dan_artifact: str = "",
    log_path: str | Path | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run 4-context enrichment comparison (e.g. D0..D3 or H0..H3) across multiple seeds.

    Parameters
    ----------
    base:
        Mapping containing ``train_df``, ``val_df``, ``base_cols``, ``target_col``,
        and optionally ``pos_label`` (default ``"Gia"`` for T2 or ``"AI"`` for T1),
        ``neg_label``, and ``group_col`` (default ``"group_id"``).
    enrich_sets:
        Ordered mapping ``{context_name: context_spec}`` where ``context_spec`` is either
        ``None`` (for Raw baseline, the first entry is treated as reference) or a mapping with
        ``train`` (DataFrame), ``val`` (DataFrame), ``cols`` (list of column names), and
        optional ``extra_train_df`` (for vertical augmentation rows added only to train).
    model:
        Factory ``model(seed)`` returning an unfitted estimator with ``fit(X, y)`` & ``predict_proba(X)``.
    seeds:
        Sequence of integer seeds (defaults to ``configs/seeds.yaml`` ``stability``).
    """
    train_df: pd.DataFrame = base["train_df"]
    val_df: pd.DataFrame = base["val_df"]
    base_cols: list[str] = list(base["base_cols"])
    target_col: str = base["target_col"]
    pos_label = base.get("pos_label", "AI" if tang == "T1" else "Gia")
    neg_label = base.get("neg_label", "Nguoi" if tang == "T1" else "That")
    group_col = base.get("group_col", "group_id")
    strata_col = base.get("strata_col")

    seed_list = list(_default_stability_seeds() if seeds is None else seeds)
    if not seed_list:
        raise ValueError("seeds must be non-empty.")

    context_names = list(enrich_sets.keys())
    if not context_names:
        raise ValueError("enrich_sets must be non-empty.")
    ref_context = context_names[0]

    if tang == "T1":
        for ctx_name, spec in enrich_sets.items():
            if spec is not None:
                e_cols_check = list(spec.get("cols", []))
                forbidden = sorted(set(e_cols_check) & TIER1_FORBIDDEN_ENRICH_COLS)
                if forbidden:
                    raise ValueError(
                        f"Tier-1 context '{ctx_name}' cannot use metadata/rating enrichment columns: {forbidden}"
                    )

    per_run_records: list[dict[str, Any]] = []
    val_preds_by_ctx_seed: dict[tuple[str, int], pd.DataFrame] = {}

    for ctx_name, spec in enrich_sets.items():
        if spec is None:
            e_train, e_val, e_cols, extra_tr = None, None, [], None
        else:
            e_train = spec.get("train")
            e_val = spec.get("val")
            e_cols = list(spec.get("cols", []))
            extra_tr = spec.get("extra_train_df")

        tr_df_ctx = pd.concat([train_df, extra_tr], ignore_index=True) if extra_tr is not None else train_df
        X_train = _align_features(tr_df_ctx, e_train, base_cols, e_cols)
        y_train = tr_df_ctx[target_col].to_numpy()
        X_val = _align_features(val_df, e_val, base_cols, e_cols)
        y_val = val_df[target_col].to_numpy()

        for s in seed_list:
            est = model(int(s))
            est.fit(X_train, y_train)
            p_val = _predict_pos_proba(est, X_val, pos_label)

            pred_df = pd.DataFrame(
                {
                    "review_id": val_df["review_id"].to_numpy()
                    if "review_id" in val_df.columns
                    else np.arange(len(val_df)),
                    "y_true": y_val,
                    "p": p_val,
                }
            )
            if strata_col is not None:
                s_cols = [strata_col] if isinstance(strata_col, str) else list(strata_col)
                for sc in s_cols:
                    if sc in val_df.columns:
                        pred_df[sc] = val_df[sc].to_numpy()
            elif group_col in val_df.columns:
                pred_df["group_id"] = val_df[group_col].to_numpy()

            val_preds_by_ctx_seed[(ctx_name, int(s))] = pred_df
            metrics_res = evaluate(pred_df, pos_label=pos_label, neg_label=neg_label)

            per_run_records.append(
                {
                    "context": ctx_name,
                    "seed": int(s),
                    "n_features": X_train.shape[1],
                    "n_train": len(X_train),
                    "macro_f1": float(metrics_res["Macro-F1"]),
                    "balanced_acc": float(metrics_res["Balanced Acc"]),
                    "fpr_to_oan": float(metrics_res["FPR_to_oan"]),
                    "roc_auc": float(metrics_res["ROC-AUC"]),
                    "pr_auc": float(metrics_res["PR-AUC"]),
                    "f1_tung_lop": metrics_res["f1_tung_lop"],
                }
            )

            if log_path is not None:
                log_run(
                    run_id=f"{ctx_name}_{tang}_s{s}",
                    nguoi=nguoi,
                    buoc=buoc,
                    tang=tang,
                    mo_hinh=getattr(est, "__class__", type(est)).__name__,
                    phien_ban_du_lieu=phien_ban_du_lieu,
                    hash_du_lieu=hash_du_lieu,
                    seed=int(s),
                    sieu_tham_so=json.dumps({"context": ctx_name, "n_features": X_train.shape[1]}, ensure_ascii=False),
                    tap_danh_gia="val",
                    macro_f1=float(metrics_res["Macro-F1"]),
                    f1_tung_lop=metrics_res["f1_tung_lop"],
                    notebook=notebook,
                    duong_dan_artifact=duong_dan_artifact,
                    ghi_chu=f"FPR={metrics_res['FPR_to_oan']:.4f}; PR_AUC={metrics_res['PR-AUC']:.4f}",
                    log_path=log_path,
                )

    per_run_df = pd.DataFrame(per_run_records)

    # Aggregate across seeds and run paired bootstrap against reference context (seed=seed_list[0]).
    ref_seed = int(seed_list[0])
    ref_pred_df = val_preds_by_ctx_seed[(ref_context, ref_seed)]
    summary_rows: list[dict[str, Any]] = []
    for ctx_name in context_names:
        sub = per_run_df[per_run_df["context"] == ctx_name]
        mean_f1 = float(sub["macro_f1"].mean())
        std_f1 = float(sub["macro_f1"].std(ddof=1)) if len(sub) > 1 else 0.0
        ref_mean = float(per_run_df[per_run_df["context"] == ref_context]["macro_f1"].mean())
        delta = mean_f1 - ref_mean

        if ctx_name == ref_context:
            ci_low, ci_high, sig = 0.0, 0.0, False
        else:
            cand_pred_df = val_preds_by_ctx_seed[(ctx_name, ref_seed)]
            boot = bootstrap_ci(
                cand_pred_df,
                ref_pred_df,
                pos_label=pos_label,
                strata_col=strata_col,
                n_boot=n_boot,
                seed=317,
            )
            ci_low = float(boot["ci_low"])
            ci_high = float(boot["ci_high"])
            sig = bool(boot["significant"])

        summary_rows.append(
            {
                "context": ctx_name,
                "n_seeds": len(sub),
                "macro_f1_mean": mean_f1,
                "macro_f1_std": std_f1,
                "delta_vs_ref": delta,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "significant": sig,
                "fpr_mean": float(sub["fpr_to_oan"].mean()),
            }
        )

    return {
        "per_run": per_run_df,
        "summary": pd.DataFrame(summary_rows),
        "ref_context": ref_context,
    }
