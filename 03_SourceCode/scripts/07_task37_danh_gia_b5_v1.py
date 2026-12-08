"""Task 37 (v1) — Evaluate 4 basic enrichment contexts (D0-D3) across 6 model families x 5 seeds.

Strict v1 rules (Plan §8.2, PRE_REGISTRATION.md §4, CHI_TIET_CONG_VIEC_THEO_ID.md [37]):
- NEVER opens test.parquet (only train and val via load_split(..., verify=True)).
- E_Nhom uses ONLY the 6 clean continuous columns (CLUSTER_CONTINUOUS_COLS) locked by Task 36
  (excluding cluster_fake_rate_* which failed G4 PSI = 3.95-6.37).
- E_HQ uses the 3 pure-text OOF polarity columns (pol_prob_oof, pol_conf_oof, pol_entropy_oof),
  strictly Tier-2 only.
- Evaluates 3 independent scopes:
  1. T1_S2_v1_opspam (N_train=28,259, N_val=6,057): D0_Raw, D1_E_Nhom.
  2. T2_v1_opspam (N_train=959, N_val=319, primary benchmark): D0_Raw, D1_E_Nhom, D2_E_HQ, D3_E_Nhom_E_HQ.
  3. T2_v1_deception (N_train=1,701, N_val=566, separate multi-domain benchmark): D0_Raw..D3_E_Nhom_E_HQ.
- Evaluates 6 models (1 Baseline + 5 families) on identical splits & 5 seeds [2026..2030]:
  M0: Baseline TF-IDF + LogisticRegression (Pipeline A)
  M1: ML Linear CalibratedLinearSVC (TF-IDF + scaled E)
  M2: ML GBDT LightGBM on [TF-IDF-SVD(128) + E] (Pipeline B)
  M3: DL MLPClassifier(128, 64) on StandardScaler([TF-IDF-SVD(128) + E])
  M4: Transformer OOF Stacking (shallow LightGBM on [logit(p_DeBERTa_OOF) + E], Pipeline C1)
  M5: SOTA #1 OOF Stacking (shallow LightGBM on [logit(p_CoCoDet/Qwen3B_OOF) + E], Pipeline C2)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.config import load_config
from src.data.split import load_split
from src.enrich.features import CLUSTER_CONTINUOUS_COLS, TIER1_FORBIDDEN_ENRICH_COLS
from src.eval import evaluate, make_strata_key, paired_bootstrap_diff
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS, ROOT
from src.serve.preprocess import preprocess_text_series

warnings.filterwarnings("ignore", category=UserWarning)

E_NHOM_CLEAN_COLS = list(CLUSTER_CONTINUOUS_COLS)
E_HQ_COLS = ["pol_prob_oof", "pol_conf_oof", "pol_entropy_oof"]
OOF_DIR = ENRICHED_DATA / "oof_inputs"
OUT_DIR = RESULTS / "b5_phan_tich_lam_giau" / "raw_vs_enriched"
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 317


def _load_stability_seeds() -> list[int]:
    cfg = load_config("seeds")
    vals = cfg.get("stability")
    if isinstance(vals, list) and len(vals) == 5:
        return [int(x) for x in vals]
    return [2026, 2027, 2028, 2029, 2030]


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _load_oof_series(path: Path, ref_ids: pd.Series) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing required OOF/Val parquet: {path}")
    df = pd.read_parquet(path)[["review_id", "p"]].drop_duplicates(subset=["review_id"])
    merged = pd.DataFrame({"review_id": ref_ids.to_numpy()}).merge(df, on="review_id", how="left")
    if merged["p"].isna().any():
        n_miss = int(merged["p"].isna().sum())
        raise ValueError(f"Missing {n_miss} review_id matches in {path.name}")
    return _prob_to_logit(merged["p"].to_numpy(dtype=float))


def _align_enrich(base_df: pd.DataFrame, enrich_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    sub = enrich_df[["review_id"] + cols].drop_duplicates(subset=["review_id"])
    merged = base_df[["review_id"]].merge(sub, on="review_id", how="left")
    arr = merged[cols].to_numpy(dtype=float)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"NaN/Inf detected after aligning enrichment columns {cols}")
    return arr


def _macro_f1_bin(y_bin: np.ndarray, p: np.ndarray) -> float:
    yp = (p >= 0.5).astype(int)
    tp = int(((y_bin == 1) & (yp == 1)).sum())
    fp = int(((y_bin == 0) & (yp == 1)).sum())
    fn = int(((y_bin == 1) & (yp == 0)).sum())
    tn = int(((y_bin == 0) & (yp == 0)).sum())
    f1_1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_0 = (2.0 * tn) / (2.0 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    return 0.5 * (f1_1 + f1_0)


def _make_pred_df(val_df: pd.DataFrame, y_val: np.ndarray, p_val: np.ndarray, strata_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "review_id": val_df["review_id"].to_numpy(),
            "y_true": y_val,
            "p": np.clip(np.asarray(p_val, dtype=float), 0.0, 1.0),
        }
    )
    for c in strata_cols:
        if c in val_df.columns:
            df[c] = val_df[c].astype(str).to_numpy()
    if "group_id" in val_df.columns:
        df["group_id"] = val_df["group_id"].to_numpy()
    return df


def _fit_predict_one(
    model_key: str,
    seed: int,
    X_tr_tfidf: sparse.csr_matrix,
    X_va_tfidf: sparse.csr_matrix,
    X_tr_svd: np.ndarray,
    X_va_svd: np.ndarray,
    oof_m4_tr: np.ndarray,
    oof_m4_va: np.ndarray,
    oof_m5_tr: np.ndarray,
    oof_m5_va: np.ndarray,
    E_tr: np.ndarray | None,
    E_va: np.ndarray | None,
    y_tr_bin: np.ndarray,
) -> np.ndarray:
    if E_tr is not None and E_va is not None:
        sc_e = StandardScaler()
        E_tr_s = sc_e.fit_transform(E_tr)
        E_va_s = sc_e.transform(E_va)
    else:
        E_tr_s, E_va_s = None, None

    if model_key == "M0_Baseline_LR":
        if E_tr_s is not None:
            X_tr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(E_tr_s)], format="csr")
            X_va = sparse.hstack([X_va_tfidf, sparse.csr_matrix(E_va_s)], format="csr")
        else:
            X_tr, X_va = X_tr_tfidf, X_va_tfidf
        clf = LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs", random_state=seed)
        clf.fit(X_tr, y_tr_bin)
        return clf.predict_proba(X_va)[:, 1]

    if model_key == "M1_ML_CalibSVC":
        if E_tr_s is not None:
            X_tr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(0.05 * E_tr_s)], format="csr")
            X_va = sparse.hstack([X_va_tfidf, sparse.csr_matrix(0.05 * E_va_s)], format="csr")
        else:
            X_tr, X_va = X_tr_tfidf, X_va_tfidf
        base_svc = LinearSVC(C=1.0, random_state=seed, max_iter=3000)
        clf = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        clf.fit(X_tr, y_tr_bin)
        return clf.predict_proba(X_va)[:, 1]

    if model_key == "M2_ML_LightGBM":
        if E_tr is not None and E_va is not None:
            X_tr = np.ascontiguousarray(np.hstack([X_tr_svd, E_tr]), dtype=np.float32)
            X_va = np.ascontiguousarray(np.hstack([X_va_svd, E_va]), dtype=np.float32)
        else:
            X_tr = np.ascontiguousarray(X_tr_svd, dtype=np.float32)
            X_va = np.ascontiguousarray(X_va_svd, dtype=np.float32)
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr_bin)
        return clf.predict_proba(X_va)[:, 1]

    if model_key == "M3_DL_MLP":
        if E_tr is not None and E_va is not None:
            X_tr_raw = np.hstack([X_tr_svd, E_tr])
            X_va_raw = np.hstack([X_va_svd, E_va])
        else:
            X_tr_raw, X_va_raw = X_tr_svd, X_va_svd
        sc_all = StandardScaler()
        X_tr = sc_all.fit_transform(X_tr_raw)
        X_va = sc_all.transform(X_va_raw)
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-3,
            batch_size=min(64, max(16, len(y_tr_bin) // 10)),
            learning_rate_init=1e-3,
            max_iter=120,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr_bin)
        return clf.predict_proba(X_va)[:, 1]

    if model_key in ("M4_Transf_DeBERTa_OOF", "M5_SOTA_Top1_OOF"):
        logit_tr = oof_m4_tr if model_key == "M4_Transf_DeBERTa_OOF" else oof_m5_tr
        logit_va = oof_m4_va if model_key == "M4_Transf_DeBERTa_OOF" else oof_m5_va
        if E_tr_s is not None and E_va_s is not None:
            X_tr = np.column_stack([logit_tr, E_tr_s])
            X_va = np.column_stack([logit_va, E_va_s])
        else:
            X_tr = logit_tr.reshape(-1, 1)
            X_va = logit_va.reshape(-1, 1)
        clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs", random_state=seed)
        clf.fit(X_tr, y_tr_bin)
        return clf.predict_proba(X_va)[:, 1]

    raise ValueError(f"Unknown model_key: {model_key}")


def _run_scope(
    scope_name: str,
    tang: str,
    data_version: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    e_nhom_all: pd.DataFrame,
    e_hq_all: pd.DataFrame,
    oof_m4_files: tuple[Path, Path],
    oof_m5_files: tuple[Path, Path],
    m5_label: str,
    target_col: str,
    pos_label: str,
    neg_label: str,
    strata_cols: list[str],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    t_scope0 = time.perf_counter()
    print(f"\n=== Running scope {scope_name} ({tang}, N_train={len(train_df)}, N_val={len(val_df)}) ===", flush=True)

    tr_txt = preprocess_text_series(train_df["text"])
    va_txt = preprocess_text_series(val_df["text"])
    y_tr = train_df[target_col].to_numpy()
    y_va = val_df[target_col].to_numpy()
    y_tr_bin = (y_tr == pos_label).astype(int)

    # Fit TF-IDF & SVD(128) strictly on train
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    X_tr_tfidf = vec.fit_transform(tr_txt)
    X_va_tfidf = vec.transform(va_txt)
    n_comp = min(128, X_tr_tfidf.shape[1] - 1, len(train_df) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=317)
    X_tr_svd = svd.fit_transform(X_tr_tfidf)
    X_va_svd = svd.transform(X_va_tfidf)

    # Load aligned OOF/Val logits for M4 & M5
    oof_m4_tr = _load_oof_series(oof_m4_files[0], train_df["review_id"])
    oof_m4_va = _load_oof_series(oof_m4_files[1], val_df["review_id"])
    oof_m5_tr = _load_oof_series(oof_m5_files[0], train_df["review_id"])
    oof_m5_va = _load_oof_series(oof_m5_files[1], val_df["review_id"])

    # Align E_Nhom (6 clean continuous cols) & E_HQ (T2 only)
    en_tr_df = e_nhom_all[(e_nhom_all["pham_vi"] == scope_name) & (e_nhom_all["split"] == "train")]
    en_va_df = e_nhom_all[(e_nhom_all["pham_vi"] == scope_name) & (e_nhom_all["split"] == "val")]
    E_nhom_tr = _align_enrich(train_df, en_tr_df, E_NHOM_CLEAN_COLS)
    E_nhom_va = _align_enrich(val_df, en_va_df, E_NHOM_CLEAN_COLS)

    contexts: dict[str, tuple[np.ndarray | None, np.ndarray | None, list[str]]] = {
        "D0_Raw": (None, None, []),
        "D1_E_Nhom": (E_nhom_tr, E_nhom_va, E_NHOM_CLEAN_COLS),
    }
    if tang == "T2":
        hq_tr_df = e_hq_all[(e_hq_all["pham_vi"] == scope_name) & (e_hq_all["split"] == "train")]
        hq_va_df = e_hq_all[(e_hq_all["pham_vi"] == scope_name) & (e_hq_all["split"] == "val")]
        E_hq_tr = _align_enrich(train_df, hq_tr_df, E_HQ_COLS)
        E_hq_va = _align_enrich(val_df, hq_va_df, E_HQ_COLS)
        contexts["D2_E_HQ"] = (E_hq_tr, E_hq_va, E_HQ_COLS)
        contexts["D3_E_Nhom_E_HQ"] = (
            np.hstack([E_nhom_tr, E_hq_tr]),
            np.hstack([E_nhom_va, E_hq_va]),
            E_NHOM_CLEAN_COLS + E_HQ_COLS,
        )
    else:
        for ctx_name, (_, _, cols) in contexts.items():
            forb = sorted(set(cols) & TIER1_FORBIDDEN_ENRICH_COLS)
            if forb:
                raise ValueError(f"Tier-1 forbidden enrichment columns in {ctx_name}: {forb}")

    models = [
        ("M0_Baseline_LR", "Baseline: TF-IDF + LR"),
        ("M1_ML_CalibSVC", "ML Linear: CalibLinearSVC"),
        ("M2_ML_LightGBM", "ML GBDT: HistGBDT (SVD128)"),
        ("M3_DL_MLP", "DL: MLP (128-64, SVD128)"),
        ("M4_Transf_DeBERTa_OOF", "Transformer: DeBERTa-v3 OOF Stack"),
        ("M5_SOTA_Top1_OOF", m5_label),
    ]

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    y_va_bin = (y_va == pos_label).astype(int)
    strata_arr = make_strata_key(val_df, strata_cols)

    for m_key, m_label in models:
        t_m0 = time.perf_counter()
        d0_ens_p: np.ndarray | None = None

        for ctx_name, (E_tr, E_va, e_cols) in contexts.items():
            seed_metrics: list[dict[str, float]] = []
            seed_probs: list[np.ndarray] = []

            for s in seeds:
                p_va = _fit_predict_one(
                    m_key, s,
                    X_tr_tfidf, X_va_tfidf,
                    X_tr_svd, X_va_svd,
                    oof_m4_tr, oof_m4_va,
                    oof_m5_tr, oof_m5_va,
                    E_tr, E_va,
                    y_tr_bin,
                )
                seed_probs.append(p_va)
                pred_df = _make_pred_df(val_df, y_va, p_va, strata_cols)
                ev = evaluate(pred_df, pos_label=pos_label, neg_label=neg_label)
                f1_map = ev["f1_tung_lop"]
                f1_pos = float(f1_map.get(pos_label, np.nan))
                f1_neg = float(f1_map.get(neg_label, np.nan))
                recall_pos = float(ev["Recall"])
                rec = {
                    "scope": scope_name,
                    "tang": tang,
                    "data_version": data_version,
                    "model_key": m_key,
                    "model_label": m_label,
                    "context": ctx_name,
                    "n_enrich_cols": len(e_cols),
                    "seed": s,
                    "Macro_F1": float(ev["Macro-F1"]),
                    "F1_pos": f1_pos,
                    "F1_neg": f1_neg,
                    "Recall_pos": recall_pos,
                    "FPR": float(ev["FPR_to_oan"]),
                    "ROC_AUC": float(ev["ROC-AUC"]),
                    "PR_AUC": float(ev["PR-AUC"]),
                    "ECE": float(ev["ECE"]),
                }
                per_seed_rows.append(rec)
                seed_metrics.append(rec)

            # 5-seed ensemble prediction for paired bootstrap
            p_ens = np.mean(np.vstack(seed_probs), axis=0)
            ens_df = _make_pred_df(val_df, y_va, p_ens, strata_cols)
            if ctx_name == "D0_Raw":
                d0_ens_p = p_ens
            ev_ens = evaluate(ens_df, pos_label=pos_label, neg_label=neg_label)

            f1_vals = [r["Macro_F1"] for r in seed_metrics]
            fpr_vals = [r["FPR"] for r in seed_metrics]
            rec_vals = [r["Recall_pos"] for r in seed_metrics]
            auc_vals = [r["ROC_AUC"] for r in seed_metrics]
            ece_vals = [r["ECE"] for r in seed_metrics]

            if ctx_name == "D0_Raw":
                delta_mean = 0.0
                ci_lo, ci_hi, sig = 0.0, 0.0, False
                delta_ens = 0.0
            else:
                d0_f1_mean = [
                    r["Macro_F1"]
                    for r in per_seed_rows
                    if r["scope"] == scope_name and r["model_key"] == m_key and r["context"] == "D0_Raw"
                ]
                delta_mean = float(np.mean(f1_vals) - np.mean(d0_f1_mean))
                boot = paired_bootstrap_diff(
                    y_va_bin,
                    p_ens,
                    d0_ens_p,
                    metric=_macro_f1_bin,
                    n_boot=BOOTSTRAP_B,
                    strata=strata_arr,
                    seed=BOOTSTRAP_SEED,
                )
                delta_ens = float(boot["diff"])
                ci_lo = float(boot["ci_low"])
                ci_hi = float(boot["ci_high"])
                sig = bool(ci_lo > 0.0)

            summary_rows.append(
                {
                    "scope": scope_name,
                    "tang": tang,
                    "data_version": data_version,
                    "model_key": m_key,
                    "model_label": m_label,
                    "context": ctx_name,
                    "n_enrich_cols": len(e_cols),
                    "Macro_F1_mean": float(np.mean(f1_vals)),
                    "Macro_F1_std": float(np.std(f1_vals, ddof=1)),
                    "Macro_F1_min": float(np.min(f1_vals)),
                    "Macro_F1_max": float(np.max(f1_vals)),
                    "Ens_Macro_F1": float(ev_ens["Macro-F1"]),
                    "Recall_pos_mean": float(np.mean(rec_vals)),
                    "FPR_mean": float(np.mean(fpr_vals)),
                    "FPR_std": float(np.std(fpr_vals, ddof=1)),
                    "ROC_AUC_mean": float(np.mean(auc_vals)),
                    "ECE_mean": float(np.mean(ece_vals)),
                    "Delta_vs_D0_5seed": delta_mean,
                    "Delta_vs_D0_ens": delta_ens,
                    "CI95_low": ci_lo,
                    "CI95_high": ci_hi,
                    "Sig_gt_0": sig,
                    "Chosen_over_D0": bool(sig and delta_mean > 0.0),
                }
            )
        dt_m = time.perf_counter() - t_m0
        m_sub = [r for r in summary_rows if r["scope"] == scope_name and r["model_key"] == m_key]
        brief = " | ".join(
            f"{r['context']}={r['Macro_F1_mean']:.4f}" + (f" (d={r['Delta_vs_D0_5seed']:+.4f}, sig={r['Sig_gt_0']})" if r["context"] != "D0_Raw" else "")
            for r in m_sub
        )
        print(f"  [{m_key:22s}] ({dt_m:5.1f}s) {brief}", flush=True)

    # Best (Model*, Context*) decision for this scope
    sc_df = pd.DataFrame([r for r in summary_rows if r["scope"] == scope_name])
    # Filter to valid contexts: D0_Raw is always eligible; D1..D3 eligible only if Sig_gt_0 == True
    eligible = sc_df[(sc_df["context"] == "D0_Raw") | (sc_df["Chosen_over_D0"])]
    best_row = eligible.sort_values(["Macro_F1_mean", "Ens_Macro_F1", "ROC_AUC_mean"], ascending=False).iloc[0]
    decision = {
        "scope": scope_name,
        "tang": tang,
        "data_version": data_version,
        "best_model_key": str(best_row["model_key"]),
        "best_model_label": str(best_row["model_label"]),
        "best_context": str(best_row["context"]),
        "best_Macro_F1_5seed": float(best_row["Macro_F1_mean"]),
        "best_Macro_F1_std": float(best_row["Macro_F1_std"]),
        "best_FPR_mean": float(best_row["FPR_mean"]),
        "best_Delta_vs_D0": float(best_row["Delta_vs_D0_5seed"]),
        "best_CI95": f"[{best_row['CI95_low']:+.4f}, {best_row['CI95_high']:+.4f}]",
        "any_enrichment_sig_count": int(sc_df["Chosen_over_D0"].sum()),
        "total_enriched_tests": int((sc_df["context"] != "D0_Raw").sum()),
        "elapsed_sec": round(time.perf_counter() - t_scope0, 2),
    }
    return per_seed_rows, summary_rows, decision


def _plot_summary(sum_df: pd.DataFrame, out_path: Path) -> None:
    scopes = [
        ("T1_S2_v1_opspam", "Tầng 1 — S2 (v1-opspam, N_val=6.057)", ["D0_Raw", "D1_E_Nhom"]),
        ("T2_v1_opspam", "Tầng 2 — OpSpam Chính (N_val=319)", ["D0_Raw", "D1_E_Nhom", "D2_E_HQ", "D3_E_Nhom_E_HQ"]),
        ("T2_v1_deception", "Tầng 2 — Deception Đa miền (N_val=566)", ["D0_Raw", "D1_E_Nhom", "D2_E_HQ", "D3_E_Nhom_E_HQ"]),
    ]
    colors = {
        "D0_Raw": "#4C78A8",
        "D1_E_Nhom": "#F58518",
        "D2_E_HQ": "#54A24B",
        "D3_E_Nhom_E_HQ": "#E45756",
    }
    ctx_labels = {
        "D0_Raw": "D0 Raw",
        "D1_E_Nhom": "D1 +E_Nhóm (6 cột)",
        "D2_E_HQ": "D2 +E_HQ",
        "D3_E_Nhom_E_HQ": "D3 +E_Nhóm+E_HQ",
    }
    short_m = {
        "M0_Baseline_LR": "M0\nLR",
        "M1_ML_CalibSVC": "M1\nCalibSVC",
        "M2_ML_LightGBM": "M2\nLightGBM",
        "M3_DL_MLP": "M3\nMLP (DL)",
        "M4_Transf_DeBERTa_OOF": "M4\nDeBERTa\nOOF",
        "M5_SOTA_Top1_OOF": "M5\nSOTA #1\nOOF",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), dpi=160)
    for ax, (sc, title, ctxs) in zip(axes, scopes):
        sub = sum_df[sum_df["scope"] == sc]
        m_keys = list(short_m.keys())
        x = np.arange(len(m_keys))
        w = 0.78 / len(ctxs)
        for i, ctx in enumerate(ctxs):
            vals = []
            errs = []
            sigs = []
            for mk in m_keys:
                row = sub[(sub["model_key"] == mk) & (sub["context"] == ctx)].iloc[0]
                vals.append(row["Macro_F1_mean"])
                errs.append(row["Macro_F1_std"])
                sigs.append(bool(row["Sig_gt_0"]))
            offset = (i - (len(ctxs) - 1) / 2.0) * w
            bars = ax.bar(x + offset, vals, width=w * 0.92, yerr=errs, capsize=2.5,
                          color=colors[ctx], label=ctx_labels[ctx], alpha=0.92, edgecolor="#222222", linewidth=0.5)
            for b, is_sig in zip(bars, sigs):
                if is_sig:
                    ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.008, "*",
                            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#B22222")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([short_m[k] for k in m_keys], fontsize=8.5)
        ax.set_ylabel("Macro-F1 (5-seed mean ± std)", fontsize=9.5)
        ymin = 0.88 if sc == "T1_S2_v1_opspam" else 0.70
        ax.set_ylim(ymin, 1.005 if sc == "T1_S2_v1_opspam" else 0.96)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

    fig.suptitle("Task 37 (v1) — So sánh 4 ngữ cảnh Bước 5 (D0–D3) trên 6 họ mô hình × 5 seed (2026–2030)  [* = CI95 > 0]",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = _load_stability_seeds()

    # Load v1 splits safely (NEVER load test!)
    op_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    op_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    dec_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)
    dec_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)

    # Split v1_opspam into T1 (S2) and T2 (S1)
    t1_tr = op_tr[op_tr["source"] == "S2"].copy().reset_index(drop=True)
    t1_va = op_va[op_va["source"] == "S2"].copy().reset_index(drop=True)
    t2_op_tr = op_tr[op_tr["source"] == "S1"].copy().reset_index(drop=True)
    t2_op_va = op_va[op_va["source"] == "S1"].copy().reset_index(drop=True)

    # Load E_Nhom & E_HQ
    e_nhom_all = pd.read_parquet(ENRICHED_DATA / "e_nhom.parquet")
    e_hq_all = pd.read_parquet(ENRICHED_DATA / "e_hq.parquet")

    all_per_seed: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []

    # 1. T1 S2 (v1_opspam)
    ps1, sm1, dec1 = _run_scope(
        scope_name="T1_S2_v1_opspam",
        tang="T1",
        data_version="v1-opspam",
        train_df=t1_tr,
        val_df=t1_va,
        e_nhom_all=e_nhom_all,
        e_hq_all=e_hq_all,
        oof_m4_files=(OOF_DIR / "oof_t1_deberta_v3_ce.parquet", OOF_DIR / "val_t1_deberta_v3_ce_s2.parquet"),
        oof_m5_files=(OOF_DIR / "oof_t1_deberta_cocodet.parquet", OOF_DIR / "val_t1_deberta_cocodet_s2.parquet"),
        m5_label="SOTA #1 T1: DeBERTa-CoCoDet OOF Stack",
        target_col="y_t1",
        pos_label="AI",
        neg_label="Nguoi",
        strata_cols=["category_raw", "y_t1"] if "category_raw" in t1_va.columns else ["y_t1"],
        seeds=seeds,
    )
    all_per_seed.extend(ps1)
    all_summary.extend(sm1)
    decisions.append(dec1)

    # 2. T2 OpSpam (primary benchmark)
    ps2, sm2, dec2 = _run_scope(
        scope_name="T2_v1_opspam",
        tang="T2",
        data_version="v1-opspam",
        train_df=t2_op_tr,
        val_df=t2_op_va,
        e_nhom_all=e_nhom_all,
        e_hq_all=e_hq_all,
        oof_m4_files=(OOF_DIR / "oof_t2_deberta_v3_opspam.parquet", OOF_DIR / "val_t2_deberta_v3_opspam.parquet"),
        oof_m5_files=(OOF_DIR / "oof_t2_qwen3b_opspam.parquet", OOF_DIR / "val_t2_qwen3b_opspam.parquet"),
        m5_label="LLM SOTA #1: Qwen2.5-3B OOF Stack",
        target_col="y_t2",
        pos_label="Gia",
        neg_label="That",
        strata_cols=["entity", "y_t2", "polarity"],
        seeds=seeds,
    )
    all_per_seed.extend(ps2)
    all_summary.extend(sm2)
    decisions.append(dec2)

    # 3. T2 Deception (separate multi-domain benchmark)
    ps3, sm3, dec3 = _run_scope(
        scope_name="T2_v1_deception",
        tang="T2",
        data_version="v1-deception",
        train_df=dec_tr,
        val_df=dec_va,
        e_nhom_all=e_nhom_all,
        e_hq_all=e_hq_all,
        oof_m4_files=(OOF_DIR / "oof_t2_deberta_v3_deception.parquet", OOF_DIR / "val_t2_deberta_v3_deception.parquet"),
        oof_m5_files=(OOF_DIR / "oof_t2_qwen3b_deception.parquet", OOF_DIR / "val_t2_qwen3b_deception.parquet"),
        m5_label="LLM SOTA #1: Qwen2.5-3B OOF Stack",
        target_col="y_t2",
        pos_label="Gia",
        neg_label="That",
        strata_cols=["domain", "y_t2", "polarity"],
        seeds=seeds,
    )
    all_per_seed.extend(ps3)
    all_summary.extend(sm3)
    decisions.append(dec3)

    # Save outputs
    per_seed_df = pd.DataFrame(all_per_seed)
    sum_df = pd.DataFrame(all_summary)
    dec_df = pd.DataFrame(decisions)

    per_seed_df.to_csv(OUT_DIR / "t37_v1_per_seed.csv", index=False)
    sum_df.to_csv(OUT_DIR / "t37_v1_summary.csv", index=False)
    dec_df.to_csv(OUT_DIR / "t37_v1_best_decision.csv", index=False)
    _plot_summary(sum_df, OUT_DIR / "t37_v1_comparison_chart.png")

    meta = {
        "task": 37,
        "version": "v1",
        "seeds": seeds,
        "bootstrap_B": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "e_nhom_cols": E_NHOM_CLEAN_COLS,
        "e_hq_cols": E_HQ_COLS,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "decisions": decisions,
        "n_per_seed_runs": int(len(per_seed_df)),
        "n_summary_rows": int(len(sum_df)),
    }
    (OUT_DIR / "t37_v1_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== DONE Task 37 v1 in {meta['total_elapsed_sec']:.1f}s ({len(per_seed_df)} runs) ===", flush=True)
    for d in decisions:
        print(
            f"  DECISION {d['scope']:16s}: {d['best_model_key']} + {d['best_context']} "
            f"Macro-F1={d['best_Macro_F1_5seed']:.4f}±{d['best_Macro_F1_std']:.4f} "
            f"FPR={d['best_FPR_mean']:.2%} (sig enriched={d['any_enrichment_sig_count']}/{d['total_enriched_tests']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
