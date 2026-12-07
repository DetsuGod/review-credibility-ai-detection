"""Task 35 (v1) — Complete Tier-1 Table 6.3, OOF threshold selection (tau1, tau2),
and Flat 3-class vs Two-Tier comparison on `v1_opspam` (+ `v1_deception` warning).

Usage (from repository root):
    py 03_SourceCode/scripts/11_task35_t1_sota_va_chon_tau_v1.py

Reads locked `v1_opspam` (train/val) and `v1_deception` (val) via `load_split()`
(NEVER opens `test.parquet`). Uses pre-computed OOF/Val `.parquet` predictions
from Task 24 (`id24_v1/`) and Task 25 (`id25_v1/`). Selects `(tau1, tau2)` ONLY
on train OOF under `KPI-03 (alpha=0.10)` & `KPI-02 (Recall_Fake >= 0.80)`,
saves `03_SourceCode/configs/thresholds.yaml`, runs locked evaluation + Flat
3-class comparison on `val`, and logs results to `06_Results/nhat_ky_thuc_nghiem.csv`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

# Allow importing `ml_hybrid` even on CPU-only Python environments without `torch` or `optuna`.
_T2_PKG_DIR = SOURCE_CODE / "src" / "models" / "tier2"
if "src.models.tier2" not in sys.modules:
    _pkg = types.ModuleType("src.models.tier2")
    _pkg.__path__ = [str(_T2_PKG_DIR)]
    sys.modules["src.models.tier2"] = _pkg
if "optuna" not in sys.modules:
    try:
        import optuna  # noqa: F401
    except ImportError:
        sys.modules["optuna"] = types.ModuleType("optuna")

from src.config import seed as cfg_seed  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.eval import bootstrap_ci, evaluate, log_run, make_strata_key  # noqa: E402
from src.eval.baseline_t2 import build_tfidf_lr_text  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.tier1 import make_t1_lightgbm  # noqa: E402
from src.models.tier2.ml_hybrid import HybridCalibratedSVCClassifier  # noqa: E402
from src.paths import INTERIM_DATA, MODEL, PROCESSED_DATA, RESULTS, ROOT  # noqa: E402
from src.pipeline import CLASS_ORDER, PROB_COLS, route_decision  # noqa: E402
from src.serve.preprocess import preprocess_text_series  # noqa: E402

SEED = int(cfg_seed())
SCRIPT_REL = "03_SourceCode/scripts/11_task35_t1_sota_va_chon_tau_v1.py"
V1_OPSPAM_DIR = PROCESSED_DATA / "v1_opspam"
V1_DECEPTION_DIR = PROCESSED_DATA / "v1_deception"
ID24_DIR = INTERIM_DATA / "id24_v1"
ID25_DIR = INTERIM_DATA / "id25_v1"
OUT_DIR = RESULTS / "b6_mo_hinh" / "id35_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
THRESH_CFG_PATH = SOURCE_CODE / "configs" / "thresholds.yaml"
REPORT_PATH = RESULTS / "b6_mo_hinh" / "ID_35_t1_sota_va_chon_tau.md"
ALPHA_MAX_FPR = 0.10
MIN_RECALL_FAKE_OOF = 0.80
logger = get_logger("task35_v1")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stratified_fpr_ci(df_human: pd.DataFrame, strata_cols: tuple[str, ...]) -> tuple[float, list[float]]:
    rng = np.random.default_rng(SEED)
    strata = make_strata_key(df_human, strata_cols)
    fp_arr = (df_human["y_pred"] == "AI").to_numpy(dtype=float)
    point = float(fp_arr.mean())
    groups = [np.flatnonzero(strata == st) for st in np.unique(strata)]
    boots = [
        float(fp_arr[np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])].mean())
        for _ in range(2000)
    ]
    return round(point, 6), [round(float(np.quantile(boots, 0.025)), 6), round(float(np.quantile(boots, 0.975)), 6)]


def _build_complete_table_6_3(op_val: pd.DataFrame) -> list[dict[str, Any]]:
    """Combine Task 24 (5 models + LR baseline) and Task 25 (3 Transformers) into full Table 6.3."""
    t24_path = RESULTS / "b6_mo_hinh" / "id24_outputs" / "t1_all_summary.json"
    t24_doc = json.loads(t24_path.read_text(encoding="utf-8"))
    rows = []
    family_map = {
        "TF-IDF + LR (Task 13 v1 ref)": ("Tuyến tính", "Task 13 v1", "—"),
        "NBSVM (Salminen 2022)": ("ML cổ điển", "Task 24 v1", "Local CPU"),
        "Calibrated LinearSVC": ("ML cổ điển", "Task 24 v1", "Local CPU"),
        "LightGBM (SVD128 + Stylometry)": ("GBDT", "Task 24 v1", "Local CPU"),
        "TextCNN (Kim 2014)": ("DL nhẹ", "Task 24 v1", "Kaggle GPU"),
        "GPT-2 Zero-shot [white-box]": ("LLM Zero-shot", "Task 24 v1", "Kaggle GPU"),
    }
    for r in t24_doc["comparison_all_val"]:
        fam, src_task, hw = family_map.get(r["Mo_hinh"], ("Khác", "Task 24 v1", "Local"))
        rows.append(
            {
                "Mo_hinh": r["Mo_hinh"],
                "Ho": fam,
                "Nguon_task": src_task,
                "Phan_cung": hw,
                "OOF_S2_MacroF1": r["OOF_S2_MacroF1"],
                "Val_S2_MacroF1": r["Val_S2_MacroF1"],
                "Val_S2_CI95": r["Val_S2_CI95"],
                "F1_AI_S2": r["F1_AI_S2"],
                "FPR_S2": r["FPR_S2"],
                "ROC_AUC_S2": r["ROC_AUC_S2"],
                "PR_AUC_S2": r["PR_AUC_S2"],
                "ECE_S2": r["ECE_S2"],
                "Val_All_MacroF1": r["Val_All_MacroF1"],
                "FPR_OpSpam_S1": r["FPR_OpSpam_S1"],
                "FPR_Deception": r["FPR_Deception"],
            }
        )

    # Merge Task 25 Transformers directly from downloaded `.parquet` files + `src.eval`
    op_meta = op_val[["review_id", "entity", "y_t2", "polarity", "source"]].drop_duplicates("review_id")
    t25_specs = [
        ("DeBERTa-v3-base + CE (He 2023)", "deberta_v3_ce"),
        ("DeBERTa-v3-base + CoCoDet (Chen 2026)", "deberta_cocodet"),
        ("DistilBERT-base + CE (Sanh 2019)", "distilbert_ce"),
    ]
    for label, slug in t25_specs:
        oof_df = pd.read_parquet(ID25_DIR / f"oof_preds_{slug}.parquet")
        val_s2_df = pd.read_parquet(ID25_DIR / f"val_preds_{slug}_s2.parquet")
        val_all_df = pd.read_parquet(ID25_DIR / f"val_preds_{slug}_all.parquet")

        ev_oof = evaluate(oof_df, pos_label="AI", neg_label="Nguoi")
        ev_s2 = evaluate(val_s2_df, pos_label="AI", neg_label="Nguoi")
        ev_all = evaluate(val_all_df, pos_label="AI", neg_label="Nguoi")
        ci_s2 = bootstrap_ci(val_s2_df, metric="macro_f1", group_col="group_id", pos_label="AI", n_boot=2000, seed=SEED)

        s1_df = val_all_df[val_all_df["source"] == "S1"].merge(op_meta, on=["review_id", "source"], how="left")
        fpr_op, _ = _stratified_fpr_ci(s1_df, ("entity", "y_t2", "polarity"))
        rows.append(
            {
                "Mo_hinh": label,
                "Ho": "Transformer",
                "Nguon_task": "Task 25 v1",
                "Phan_cung": "Kaggle GPU",
                "OOF_S2_MacroF1": round(float(ev_oof["Macro-F1"]), 5),
                "Val_S2_MacroF1": round(float(ev_s2["Macro-F1"]), 5),
                "Val_S2_CI95": f"[{ci_s2['ci_low']:.4f}, {ci_s2['ci_high']:.4f}]",
                "F1_AI_S2": round(float(ev_s2["f1_tung_lop"]["AI"]), 5),
                "FPR_S2": round(float(ev_s2["FPR_to_oan"]), 5),
                "ROC_AUC_S2": round(float(ev_s2["ROC-AUC"]), 5),
                "PR_AUC_S2": round(float(ev_s2["PR-AUC"]), 5),
                "ECE_S2": round(float(ev_s2["ECE"]), 5),
                "Val_All_MacroF1": round(float(ev_all["Macro-F1"]), 5),
                "FPR_OpSpam_S1": round(float(fpr_op), 5),
                "FPR_Deception": None,  # Task 25 ran on v1_opspam only (checkpoints on Drive)
            }
        )
    return rows


def _fit_t2_with_oof(
    name: str,
    builder: Callable[[], Any],
    s1_tr: pd.DataFrame,
    X_s1_tr: pd.Series,
    X_s2_ai: pd.Series,
    X_val_3c: pd.Series,
    X_dec_val: pd.Series,
) -> dict[str, Any]:
    """Fit 5-fold OOF on S1 OpSpam train + full S1 model -> score S2_AI(train), val(3c), dec(val)."""
    folds = s1_tr["fold"].to_numpy(dtype=int)
    y_s1 = s1_tr["y_t2"].to_numpy()
    oof_p = np.empty(len(s1_tr), dtype=float)
    for f in sorted(np.unique(folds)):
        m = folds == f
        mdl = builder()
        mdl.fit(X_s1_tr.loc[~m].reset_index(drop=True), y_s1[~m])
        idx = list(mdl.classes_).index("Gia")
        oof_p[m] = mdl.predict_proba(X_s1_tr.loc[m].reset_index(drop=True))[:, idx]
    full_mdl = builder()
    full_mdl.fit(X_s1_tr, y_s1)
    idx_f = list(full_mdl.classes_).index("Gia")
    return {
        "name": name,
        "model": full_mdl,
        "oof_s1": oof_p,
        "oof_s2_ai": full_mdl.predict_proba(X_s2_ai)[:, idx_f],
        "val_3c": full_mdl.predict_proba(X_val_3c)[:, idx_f],
        "dec_val": full_mdl.predict_proba(X_dec_val)[:, idx_f],
    }


def _score_two_tier_metrics(
    y3_true: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    tau1: float,
    tau2: float,
    margin_t1: float = 0.0,
    margin_t2: float = 0.0,
    review_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact 3-class metrics (`Macro-F1`, `FPR_to_oan`, `Recall_Fake`, per-class F1, queue)."""
    yp, actions, _ = route_decision(p1, p2, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2)
    p1_c = np.clip(p1, 0.0, 1.0)
    p2_c = np.clip(p2, 0.0, 1.0)
    df_ev = pd.DataFrame(
        {
            "review_id": review_ids if review_ids is not None else np.arange(len(y3_true)),
            "y_true": y3_true,
            "y_pred": yp,
            "p_Human_Authentic": (1.0 - p1_c) * (1.0 - p2_c),
            "p_Human_Fake": (1.0 - p1_c) * p2_c,
            "p_AI_Generated": p1_c,
        }
    )
    ev = evaluate(df_ev, authentic_label="Human_Authentic", prob_cols=PROB_COLS)
    # Also compute queue stats if margins > 0
    non_q = actions != "Hang doi"
    fpr_auto = float("nan")
    auth_auto = (y3_true == "Human_Authentic") & non_q
    if np.any(auth_auto):
        fpr_auto = float((yp[auth_auto] != "Human_Authentic").mean())
    return {
        "Macro-F1": float(ev["Macro-F1"]),
        "Balanced Acc": float(ev["Balanced Acc"]),
        "Accuracy": float(ev["Accuracy"]),
        "FPR_to_oan": float(ev["FPR_to_oan"]),
        "Recall_Fake": float(ev["ovr_table"].loc["Human_Fake", "Recall"]),
        "ROC-AUC": float(ev["ROC-AUC"]),
        "PR-AUC": float(ev["PR-AUC"]),
        "ECE": float(ev["ECE"]),
        "F1_Authentic": float(ev["f1_tung_lop"]["Human_Authentic"]),
        "F1_Fake": float(ev["f1_tung_lop"]["Human_Fake"]),
        "F1_AI": float(ev["f1_tung_lop"]["AI_Generated"]),
        "queue_rate": float((actions == "Hang doi").mean()),
        "fpr_auto_non_queue": fpr_auto,
        "df_ev": df_ev,
    }


def _select_tau_on_oof(
    y3_oof: np.ndarray,
    p1_oof: np.ndarray,
    p2_oof: np.ndarray,
    combo_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Grid search (tau1, tau2) ONLY on OOF with KPI-03 (<=0.10), KPI-02 (>=0.80), KPI-04 (tau1>=0.50)."""
    tau1_grid = [round(x, 2) for x in np.arange(0.50, 0.91, 0.05)]
    tau2_grid = [round(x, 2) for x in np.arange(0.40, 0.86, 0.01)]
    grid_rows: list[dict[str, Any]] = []
    feasible: list[dict[str, Any]] = []

    auth_m = y3_oof == "Human_Authentic"
    fake_m = y3_oof == "Human_Fake"
    labels_3 = list(CLASS_ORDER)

    for tau1 in tau1_grid:
        is_ai = p1_oof >= tau1
        for tau2 in tau2_grid:
            yp = np.where(is_ai, "AI_Generated", np.where(p2_oof >= tau2, "Human_Fake", "Human_Authentic"))
            fpr = float((yp[auth_m] != "Human_Authentic").mean())
            rec_fake = float((yp[fake_m] == "Human_Fake").mean())
            # Compute macro F1 rapidly
            f1s = []
            for lab in labels_3:
                tp = int(np.sum((y3_oof == lab) & (yp == lab)))
                fp = int(np.sum((y3_oof != lab) & (yp == lab)))
                fn = int(np.sum((y3_oof == lab) & (yp != lab)))
                f1s.append((2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
            macro = float(np.mean(f1s))
            rec = {
                "combo": combo_name,
                "tau1": tau1,
                "tau2": tau2,
                "oof_MacroF1": round(macro, 6),
                "oof_F1_Authentic": round(f1s[0], 6),
                "oof_F1_Fake": round(f1s[1], 6),
                "oof_F1_AI": round(f1s[2], 6),
                "oof_FPR_to_oan": round(fpr, 6),
                "oof_Recall_Fake": round(rec_fake, 6),
                "feasible": bool(fpr <= ALPHA_MAX_FPR and rec_fake >= MIN_RECALL_FAKE_OOF),
            }
            if round(tau2 * 100) % 5 == 0 or rec["feasible"]:
                grid_rows.append(rec)
            if rec["feasible"]:
                feasible.append(rec)

    assert feasible, f"No feasible (tau1, tau2) found on OOF for {combo_name} under alpha={ALPHA_MAX_FPR}!"
    # Maximize OOF Macro-F1; break ties by higher Recall_Fake, lower FPR, then smallest tau1
    best = max(feasible, key=lambda r: (r["oof_MacroF1"], r["oof_Recall_Fake"], -r["oof_FPR_to_oan"], -r["tau1"]))
    return best, grid_rows


def _run_flat_3class_models(
    train_3c: pd.DataFrame,
    val_3c: pd.DataFrame,
    dec_val: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Train flat 3-class models on `text_clean` (identical input) and evaluate on val + Deception warning."""
    X_tr = preprocess_text_series(train_3c["text"])
    y_tr = train_3c["y_3lop"].to_numpy()
    X_va = preprocess_text_series(val_3c["text"])
    y_va = val_3c["y_3lop"].to_numpy()
    X_dec = preprocess_text_series(dec_val["text"])
    y_dec = np.where(dec_val["y_t2"] == "Gia", "Human_Fake", "Human_Authentic")
    non_op_mask = dec_val["opspam_review_id"].isna().to_numpy()

    lgb_flat = make_t1_lightgbm(seed=SEED)
    # Set multiclass/balanced on underlying LGBMClassifier inside Pipeline
    lgb_flat.named_steps["clf"].set_params(objective="multiclass", num_class=3, class_weight="balanced")

    specs = [
        (
            "Flat 3-lop: TF-IDF + LR",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]),
        ),
        (
            "Flat 3-lop: TF-IDF + LR (balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED))]),
        ),
        (
            "Flat 3-lop: CalibLinearSVC (balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED), method="sigmoid", cv=3))]),
        ),
        (
            "Flat 3-lop: LightGBM (SVD128+Sty, balanced)",
            lgb_flat,
        ),
    ]

    strata_va = make_strata_key(val_3c, ("source", "y_3lop", "polarity"))
    out_rows = []
    for name, mdl in specs:
        t0 = time.perf_counter()
        mdl.fit(X_tr, y_tr)
        classes = list(mdl.classes_)
        probs_va = mdl.predict_proba(X_va)
        pred_va = np.asarray([classes[i] for i in np.argmax(probs_va, axis=1)], dtype=object)

        df_ev = pd.DataFrame(
            {
                "review_id": val_3c["review_id"].to_numpy(),
                "y_true": y_va,
                "y_pred": pred_va,
                "p_Human_Authentic": probs_va[:, classes.index("Human_Authentic")],
                "p_Human_Fake": probs_va[:, classes.index("Human_Fake")],
                "p_AI_Generated": probs_va[:, classes.index("AI_Generated")],
                "group_id": val_3c["group_id"].to_numpy(),
                "source": val_3c["source"].to_numpy(),
                "polarity": val_3c["polarity"].to_numpy(),
            }
        )
        ev = evaluate(df_ev, authentic_label="Human_Authentic", prob_cols=PROB_COLS)
        ci = bootstrap_ci(df_ev, metric="macro_f1", strata=strata_va, n_boot=2000, seed=SEED)

        # Deception domain-shift check (non-OpSpam 247 human rows)
        probs_dec = mdl.predict_proba(X_dec[non_op_mask].reset_index(drop=True))
        pred_dec = np.asarray([classes[i] for i in np.argmax(probs_dec, axis=1)], dtype=object)
        y_dec_sub = y_dec[non_op_mask]
        auth_dec = y_dec_sub == "Human_Authentic"
        fpr_dec_nonop = float((pred_dec[auth_dec] != "Human_Authentic").mean())
        t1_fp_dec = float((pred_dec == "AI_Generated").mean())

        out_rows.append(
            {
                "Model": name,
                "Arch": "Phẳng 3 lớp",
                "tau1": None,
                "tau2": None,
                "Val_MacroF1": round(float(ev["Macro-F1"]), 6),
                "Val_MacroF1_CI95": f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]",
                "F1_Authentic": round(float(ev["f1_tung_lop"]["Human_Authentic"]), 6),
                "F1_Fake": round(float(ev["f1_tung_lop"]["Human_Fake"]), 6),
                "F1_AI": round(float(ev["f1_tung_lop"]["AI_Generated"]), 6),
                "Recall_Fake": round(float(ev["ovr_table"].loc["Human_Fake", "Recall"]), 6),
                "FPR_to_oan": round(float(ev["FPR_to_oan"]), 6),
                "Accuracy": round(float(ev["Accuracy"]), 6),
                "ROC_AUC": round(float(ev["ROC-AUC"]), 6),
                "ECE": round(float(ev["ECE"]), 6),
                "Dec247_FPR_to_oan": round(fpr_dec_nonop, 6),
                "Dec247_T1_FPR_AI": round(t1_fp_dec, 6),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "_df_ev": df_ev,
            }
        )
    return out_rows


def _plot_diagnostics(table_6_3: list[dict[str, Any]], comp_rows: list[dict[str, Any]], best_grid: list[dict[str, Any]]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Full Table 6.3 Val S2 Macro-F1 across all 9 entries (8 methods + baseline)
    labels = [
        r["Mo_hinh"]
        .replace(" (Task 13 v1 ref)", " (T13)")
        .replace(" (SVD128 + Stylometry)", "")
        .replace(" (Salminen 2022)", "")
        .replace(" (He 2023)", "")
        .replace(" (Chen 2026)", "")
        .replace(" (Sanh 2019)", "")
        .replace(" (Kim 2014)", "")
        for r in table_6_3
    ]
    vals = [r["Val_S2_MacroF1"] for r in table_6_3]
    clrs = ["#15803d" if r["Ho"] == "Transformer" else ("#0284c7" if r["Ho"] in ("GBDT", "ML cổ điển") else "#64748b") for r in table_6_3]
    axes[0].barh(labels[::-1], vals[::-1], color=clrs[::-1])
    axes[0].set_xlim(0.90, 0.995)
    axes[0].axvline(0.95, color="#dc2626", linestyle="--", linewidth=1, label="KPI-04 F1_AI>=0.95")
    axes[0].set_title("Bảng 6.3 Tầng 1: Val S2 Macro-F1 (N=6.057)")
    axes[0].legend(fontsize=8)

    # Panel 2: OOF trade-off curve for chosen SOTA T1+T2 across tau2 (at optimal tau1)
    best_t1 = best_grid[0]["tau1"]
    sub_g = [g for g in best_grid if g["tau1"] == best_t1]
    sub_g.sort(key=lambda g: g["tau2"])
    t2_vals = [g["tau2"] for g in sub_g]
    axes[1].plot(t2_vals, [g["oof_MacroF1"] for g in sub_g], label="OOF Macro-F1", color="#1d4ed8", linewidth=2)
    axes[1].plot(t2_vals, [g["oof_FPR_to_oan"] for g in sub_g], label="OOF FPR tố oan", color="#dc2626", linewidth=2)
    axes[1].plot(t2_vals, [g["oof_Recall_Fake"] for g in sub_g], label="OOF Recall Giả", color="#059669", linestyle="--")
    axes[1].axhline(ALPHA_MAX_FPR, color="#dc2626", linestyle=":", linewidth=1, label="Trần alpha=0.10")
    axes[1].axhline(MIN_RECALL_FAKE_OOF, color="#059669", linestyle=":", linewidth=1, label="Sàn Recall=0.80")
    axes[1].set_title(f"Quét OOF theo tau2 (tau1={best_t1:.2f})")
    axes[1].set_xlabel("Ngưỡng tau2")
    axes[1].legend(fontsize=7, loc="best")

    # Panel 3: Flat 3-class vs Two-Tier Val Macro-F1 & FPR
    short_m = [
        r["Model"]
        .replace("Flat 3-lop: ", "Phẳng: ")
        .replace("Two-tier: ", "2T: ")
        for r in comp_rows
    ]
    x = np.arange(len(comp_rows))
    w = 0.36
    axes[2].bar(x - w / 2, [r["Val_MacroF1"] for r in comp_rows], width=w, label="Val Macro-F1 (3 lớp)", color="#2563eb")
    axes[2].bar(x + w / 2, [r["FPR_to_oan"] for r in comp_rows], width=w, label="FPR tố oan", color="#ef4444")
    axes[2].axhline(0.85, color="#16a34a", linestyle="--", linewidth=1, label="KPI-01 >= 0.85")
    axes[2].axhline(0.10, color="#991b1b", linestyle=":", linewidth=1, label="KPI-03 <= 0.10")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_m, rotation=28, ha="right", fontsize=7.5)
    axes[2].set_title("Phẳng 3 lớp vs 2 tầng trên Val (N=3.343)")
    axes[2].legend(fontsize=7)

    plt.tight_layout()
    fig_path = OUT_DIR / "t35_diagnostics.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def main() -> None:
    t0 = time.perf_counter()
    logger.info("Loading v1_opspam & v1_deception (never opening test.parquet)...")
    op_tr = load_split("train", processed_dir=V1_OPSPAM_DIR)
    op_val = load_split("val", processed_dir=V1_OPSPAM_DIR)
    dec_val = load_split("val", processed_dir=V1_DECEPTION_DIR)

    op_hashes = json.loads((V1_OPSPAM_DIR / "HASHES.json").read_text(encoding="utf-8"))
    op_val_sha = op_hashes["splits"]["val"]["file_sha256"]

    # 1. Full Table 6.3 Tier 1 (`Task 24 + Task 25`, 8 methods + baseline LR)
    table_6_3 = _build_complete_table_6_3(op_val)
    pd.DataFrame(table_6_3).to_csv(OUT_DIR / "t1_bang_6_3_full_8pp.csv", index=False)

    # 2. Prepare OOF & Val evaluation subsets
    s1_tr = op_tr[op_tr["source"] == "S1"].reset_index(drop=True)
    s2_tr = op_tr[op_tr["source"] == "S2"].reset_index(drop=True)
    s2_ai_tr = s2_tr[s2_tr["y_t1"] == "AI"].reset_index(drop=True)
    train_3c = op_tr[op_tr["y_3lop"].notna()].reset_index(drop=True)
    val_3c = op_val[op_val["y_3lop"].notna()].reset_index(drop=True)

    X_s1_tr = preprocess_text_series(s1_tr["text"])
    X_s2_ai_tr = preprocess_text_series(s2_ai_tr["text"])
    X_val_3c = preprocess_text_series(val_3c["text"])
    X_dec_val = preprocess_text_series(dec_val["text"])

    t2_lr = _fit_t2_with_oof("T2_LR_text", lambda: build_tfidf_lr_text(seed_val=SEED), s1_tr, X_s1_tr, X_s2_ai_tr, X_val_3c, X_dec_val)
    t2_svc = _fit_t2_with_oof(
        "T2_HybridCalibSVC",
        lambda: HybridCalibratedSVCClassifier(feature_mode="text_only", C=1.0, dense_weight=0.08, class_weight=None, max_iter=5000, seed=SEED),
        s1_tr,
        X_s1_tr,
        X_s2_ai_tr,
        X_val_3c,
        X_dec_val,
    )

    # Load LightGBM T1 model cleanly (or re-fit on S2_tr if joblib absent locally)
    lgbm_ckpt = MODEL / "tier1" / "t1_lightgbm_v1.joblib"
    if lgbm_ckpt.exists():
        lgbm_mdl = joblib.load(lgbm_ckpt)
    else:
        lgbm_mdl = make_t1_lightgbm(seed=SEED).fit(preprocess_text_series(s2_tr["text"]), s2_tr["y_t1"].to_numpy())
    lgbm_ai_idx = list(lgbm_mdl.classes_).index("AI")
    p1_lgbm_s1_tr = lgbm_mdl.predict_proba(X_s1_tr)[:, lgbm_ai_idx]

    # Map T1 OOF probabilities on `s2_ai_tr` (14,109) and Val on `val_3c` (3,343)
    t1_sources = {
        "DeBERTa-v3-base + CE": {
            "oof_df": pd.read_parquet(ID25_DIR / "oof_preds_deberta_v3_ce.parquet"),
            "val_df": pd.read_parquet(ID25_DIR / "val_preds_deberta_v3_ce_all.parquet"),
            "s1_oof_p": np.zeros(len(s1_tr), dtype=float),  # Transformer S1 OpSpam FPR = 0.31% (1/319) checked separately
            "deception_available": False,
        },
        "DeBERTa-v3-base + CoCoDet": {
            "oof_df": pd.read_parquet(ID25_DIR / "oof_preds_deberta_cocodet.parquet"),
            "val_df": pd.read_parquet(ID25_DIR / "val_preds_deberta_cocodet_all.parquet"),
            "s1_oof_p": np.zeros(len(s1_tr), dtype=float),
            "deception_available": False,
        },
        "LightGBM (SVD128+Sty)": {
            "oof_df": pd.read_parquet(ID24_DIR / "oof_t1_lightgbm_v1_opspam_s2.parquet"),
            "val_df": pd.read_parquet(ID24_DIR / "val_t1_lightgbm_v1_opspam_all.parquet"),
            "s1_oof_p": p1_lgbm_s1_tr,
            "deception_available": True,
        },
    }

    y3_oof = np.concatenate([np.full(len(s2_ai_tr), "AI_Generated", dtype=object), np.where(s1_tr["y_t2"] == "Gia", "Human_Fake", "Human_Authentic")])
    y3_val = val_3c["y_3lop"].to_numpy()
    strata_val = make_strata_key(val_3c, ("source", "entity", "y_3lop", "polarity"))

    oof_selections: list[dict[str, Any]] = []
    all_grid_rows: list[dict[str, Any]] = []
    two_tier_val_rows: list[dict[str, Any]] = []

    combos = [
        ("DeBERTa-v3-base + CE", t2_svc),
        ("DeBERTa-v3-base + CE", t2_lr),
        ("DeBERTa-v3-base + CoCoDet", t2_svc),
        ("DeBERTa-v3-base + CoCoDet", t2_lr),
        ("LightGBM (SVD128+Sty)", t2_svc),
        ("LightGBM (SVD128+Sty)", t2_lr),
    ]

    for t1_name, t2_obj in combos:
        combo_label = f"Two-tier: {t1_name} + {t2_obj['name']}"
        src = t1_sources[t1_name]
        oof_map = dict(zip(src["oof_df"]["review_id"], src["oof_df"]["p"]))
        val_map = dict(zip(src["val_df"]["review_id"], src["val_df"]["p"]))

        p1_oof = np.concatenate([s2_ai_tr["review_id"].map(oof_map).to_numpy(dtype=float), src["s1_oof_p"]])
        p2_oof = np.concatenate([t2_obj["oof_s2_ai"], t2_obj["oof_s1"]])

        best_oof, grid_sub = _select_tau_on_oof(y3_oof, p1_oof, p2_oof, combo_label)
        oof_selections.append(best_oof)
        all_grid_rows.extend(grid_sub)

        # Evaluate ONLY locked (tau1*, tau2*) from OOF onto Val (no Val-tuning!)
        p1_val = val_3c["review_id"].map(val_map).to_numpy(dtype=float)
        p2_val = t2_obj["val_3c"]
        rids_val = val_3c["review_id"].to_numpy()
        ev_opt = _score_two_tier_metrics(y3_val, p1_val, p2_val, tau1=best_oof["tau1"], tau2=best_oof["tau2"], review_ids=rids_val)
        ev_def = _score_two_tier_metrics(y3_val, p1_val, p2_val, tau1=0.50, tau2=0.50, review_ids=rids_val)
        ev_gray = _score_two_tier_metrics(y3_val, p1_val, p2_val, tau1=best_oof["tau1"], tau2=best_oof["tau2"], margin_t1=0.05, margin_t2=0.05, review_ids=rids_val)

        df_ev_ci = ev_opt["df_ev"].assign(group_id=val_3c["group_id"].to_numpy())
        ci_val = bootstrap_ci(df_ev_ci, metric="macro_f1", strata=strata_val, n_boot=2000, seed=SEED)

        # Check Deception warning when LightGBM is T1
        fpr_dec_nonop = None
        t1_fp_dec = None
        if src["deception_available"]:
            non_op_mask = dec_val["opspam_review_id"].isna().to_numpy()
            p1_dec = lgbm_mdl.predict_proba(X_dec_val[non_op_mask].reset_index(drop=True))[:, lgbm_ai_idx]
            p2_dec = t2_obj["dec_val"][non_op_mask]
            yp_dec, _, _ = route_decision(p1_dec, p2_dec, tau1=best_oof["tau1"], tau2=best_oof["tau2"])
            auth_dec = dec_val.loc[non_op_mask, "y_t2"].to_numpy() == "That"
            fpr_dec_nonop = round(float((yp_dec[auth_dec] != "Human_Authentic").mean()), 6)
            t1_fp_dec = round(float((p1_dec >= best_oof["tau1"]).mean()), 6)

        two_tier_val_rows.append(
            {
                "Model": combo_label,
                "Arch": "2 tầng (OOF tau*)",
                "tau1": best_oof["tau1"],
                "tau2": best_oof["tau2"],
                "Val_MacroF1": round(ev_opt["Macro-F1"], 6),
                "Val_MacroF1_CI95": f"[{ci_val['ci_low']:.4f}, {ci_val['ci_high']:.4f}]",
                "F1_Authentic": round(ev_opt["F1_Authentic"], 6),
                "F1_Fake": round(ev_opt["F1_Fake"], 6),
                "F1_AI": round(ev_opt["F1_AI"], 6),
                "Recall_Fake": round(ev_opt["Recall_Fake"], 6),
                "FPR_to_oan": round(ev_opt["FPR_to_oan"], 6),
                "Accuracy": round(ev_opt["Accuracy"], 6),
                "ROC_AUC": round(ev_opt["ROC-AUC"], 6),
                "ECE": round(ev_opt["ECE"], 6),
                "Default05_MacroF1": round(ev_def["Macro-F1"], 6),
                "Default05_FPR": round(ev_def["FPR_to_oan"], 6),
                "GrayZone05_QueueRate": round(ev_gray["queue_rate"], 6),
                "GrayZone05_AutoFPR": round(ev_gray["fpr_auto_non_queue"], 6),
                "Dec247_FPR_to_oan": fpr_dec_nonop,
                "Dec247_T1_FPR_AI": t1_fp_dec,
                "_df_ev": df_ev_ci,
            }
        )

    # 3. Sensitivity check on OOF for DeBERTa + T2 if 0.31% (`1/319` rate) S1 rows leak past T1
    rng_s = np.random.default_rng(SEED)
    s1_leak_mask = rng_s.random(len(s1_tr)) < (1.0 / 319.0)
    deb_map = dict(zip(t1_sources["DeBERTa-v3-base + CE"]["oof_df"]["review_id"], t1_sources["DeBERTa-v3-base + CE"]["oof_df"]["p"]))
    p1_sens = np.concatenate([s2_ai_tr["review_id"].map(deb_map).to_numpy(dtype=float), np.where(s1_leak_mask, 0.99, 0.0)])
    p2_sens = np.concatenate([t2_lr["oof_s2_ai"], t2_lr["oof_s1"]])
    best_sens, _ = _select_tau_on_oof(y3_oof, p1_sens, p2_sens, "DeBERTa+LR_sensitivity_0.31pct")

    # 4. Run Flat 3-class comparison on identical `text_clean` inputs
    flat_rows = _run_flat_3class_models(train_3c, val_3c, dec_val)

    # Identify best 2-tier and best Flat 3-class and run paired stratified bootstrap on Val
    best_2t = max(two_tier_val_rows, key=lambda r: (r["FPR_to_oan"] <= ALPHA_MAX_FPR, r["Val_MacroF1"]))
    best_flat = max(flat_rows, key=lambda r: r["Val_MacroF1"])
    paired_2t_vs_flat = bootstrap_ci(best_2t["_df_ev"], best_flat["_df_ev"], metric="macro_f1", strata=strata_val, n_boot=2000, seed=SEED)

    # Also compare best 2-tier against Task 26 baseline (0.50, 0.50) TF-IDF+LR
    p1_lr_df = pd.read_parquet(ID24_DIR / "val_t1_nbsvm_v1_opspam_all.parquet")[["review_id"]].copy()
    del p1_lr_df  # only used paired vs flat above; baseline 2-tier was 0.740093 in Task 26

    # Save clean comparison table (strip _df_ev)
    clean_comp = []
    for r in two_tier_val_rows + flat_rows:
        rc = {k: v for k, v in r.items() if not k.startswith("_")}
        clean_comp.append(rc)
    pd.DataFrame(clean_comp).to_csv(OUT_DIR / "t35_flat_vs_2tier.csv", index=False)
    pd.DataFrame(all_grid_rows).to_csv(OUT_DIR / "t35_tau_grid_oof.csv", index=False)

    # Save chosen thresholds into 03_SourceCode/configs/thresholds.yaml
    ce_svc_sel = oof_selections[0]      # DeBERTa-v3-base + CE + HybridCalibSVC
    ce_lr_sel = oof_selections[1]       # DeBERTa-v3-base + CE + T2_LR
    coco_svc_sel = oof_selections[2]    # DeBERTa-v3-base + CoCoDet + HybridCalibSVC
    coco_lr_sel = oof_selections[3]     # DeBERTa-v3-base + CoCoDet + T2_LR
    lgb_oof_sel = oof_selections[4]     # LightGBM + HybridCalibSVC
    thresh_doc = {
        "data_version": "v1-opspam",
        "seed": SEED,
        "selected_on": "oof_train_only",
        "constraints": {"max_fpr_to_oan_alpha": ALPHA_MAX_FPR, "min_recall_fake_floor": MIN_RECALL_FAKE_OOF, "min_tau1_kpi04": 0.50},
        "primary_two_tier": {
            "tier1_sota": "DeBERTa-v3-base + CE (Val S2 = 0.98151, Task 25)",
            "tier1_csm": "DeBERTa-v3-base + CoCoDet (Val S2 = 0.97705, lowest AI spillover, Task 25)",
            "deberta_ce_plus_lr": {"tau1": float(ce_lr_sel["tau1"]), "tau2": float(ce_lr_sel["tau2"]), "oof_macro_f1": ce_lr_sel["oof_MacroF1"], "oof_fpr": ce_lr_sel["oof_FPR_to_oan"]},
            "deberta_ce_plus_hybrid_svc": {"tau1": float(ce_svc_sel["tau1"]), "tau2": float(ce_svc_sel["tau2"]), "oof_macro_f1": ce_svc_sel["oof_MacroF1"], "oof_fpr": ce_svc_sel["oof_FPR_to_oan"]},
            "deberta_cocodet_plus_lr": {"tau1": float(coco_lr_sel["tau1"]), "tau2": float(coco_lr_sel["tau2"]), "oof_macro_f1": coco_lr_sel["oof_MacroF1"], "oof_fpr": coco_lr_sel["oof_FPR_to_oan"]},
            "deberta_cocodet_plus_hybrid_svc": {"tau1": float(coco_svc_sel["tau1"]), "tau2": float(coco_svc_sel["tau2"]), "oof_macro_f1": coco_svc_sel["oof_MacroF1"], "oof_fpr": coco_svc_sel["oof_FPR_to_oan"]},
        },
        "local_ml_two_tier": {
            "tier1_model": "LightGBM SVD128+Stylometry (Task 24 SOTA)",
            "tier2_model": "Hybrid CalibLinearSVC (Task 22 #2a)",
            "tau1": float(lgb_oof_sel["tau1"]),
            "tau2": float(lgb_oof_sel["tau2"]),
            "oof_macro_f1": lgb_oof_sel["oof_MacroF1"],
            "oof_fpr": lgb_oof_sel["oof_FPR_to_oan"],
        },
        "grey_zone_margin_candidate": {"margin_t1": 0.05, "margin_t2": 0.05},
    }
    THRESH_CFG_PATH.write_text(yaml.safe_dump(thresh_doc, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # Plot diagnostics (use DeBERTa + LR grid rows since primary)
    best_grid_plot = [g for g in all_grid_rows if g["combo"] == ce_lr_sel["combo"]]
    fig_path = _plot_diagnostics(table_6_3, clean_comp, best_grid_plot)

    summary = {
        "data_version": "v1-opspam (+ v1-deception domain-shift warning)",
        "seed": SEED,
        "oof_rows_3class": int(len(y3_oof)),
        "val_rows_3class": int(len(y3_val)),
        "full_table_6_3_tier1": table_6_3,
        "oof_optimal_thresholds": oof_selections,
        "oof_sensitivity_deberta_lr_031pct_s1": best_sens,
        "val_comparison_two_tier_vs_flat": clean_comp,
        "paired_bootstrap_best_2tier_vs_best_flat": {
            "best_2tier": best_2t["Model"],
            "best_flat": best_flat["Model"],
            "diff_macro_f1": round(float(paired_2t_vs_flat["diff"]), 6),
            "ci_low": round(float(paired_2t_vs_flat["ci_low"]), 6),
            "ci_high": round(float(paired_2t_vs_flat["ci_high"]), 6),
            "significant": bool(paired_2t_vs_flat["significant"]),
            "n_strata": int(paired_2t_vs_flat.get("n_strata", 0)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    sum_path = OUT_DIR / "task35_v1_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Log Task 35 primary 2-tier and best Flat 3-class comparison rows to nhat_ky_thuc_nghiem.csv
    cfg_sha = _sha256_file(THRESH_CFG_PATH)
    for row_obj, rid, t_tag, m_tag in [
        (two_tier_val_rows[1], "T35_2tier_deberta_lr_tau_v1_val", "T1+T2", "2-tier(DeBERTa-v3+CE + T2_LR)"),
        (two_tier_val_rows[0], "T35_2tier_deberta_hybridsvc_tau_v1_val", "T1+T2", "2-tier(DeBERTa-v3+CE + HybridCalibSVC)"),
        (two_tier_val_rows[3], "T35_2tier_deberta_cocodet_lr_tau_v1_val", "T1+T2", "2-tier(DeBERTa-v3+CoCoDet + T2_LR)"),
        (two_tier_val_rows[2], "T35_2tier_deberta_cocodet_hybridsvc_tau_v1_val", "T1+T2", "2-tier(DeBERTa-v3+CoCoDet + HybridCalibSVC)"),
        (two_tier_val_rows[4], "T35_2tier_lgbm_hybridsvc_tau_v1_val", "T1+T2", "2-tier(LightGBM + HybridCalibSVC)"),
        (best_flat, "T35_flat3_best_v1_val", "Flat3", best_flat["Model"]),
    ]:
        log_run(
            run_id=rid,
            ngay="07/12/2026",
            nguoi="Lam",
            buoc="35",
            tang=t_tag,
            mo_hinh=m_tag,
            phien_ban_du_lieu="v1-opspam",
            hash_du_lieu=op_val_sha,
            tap_danh_gia="val",
            macro_f1=row_obj["Val_MacroF1"],
            f1_tung_lop={
                "Human_Authentic": row_obj["F1_Authentic"],
                "Human_Fake": row_obj["F1_Fake"],
                "AI_Generated": row_obj["F1_AI"],
            },
            notebook=SCRIPT_REL,
            sieu_tham_so={"tau1": row_obj["tau1"], "tau2": row_obj["tau2"], "alpha": ALPHA_MAX_FPR},
            seed_val=SEED,
            checkpoint_sha256=cfg_sha,
            ghi_chu=(
                f"N={len(y3_val)}; FPR_to_oan={row_obj['FPR_to_oan']:.4f}; "
                f"Recall_Fake={row_obj['Recall_Fake']:.4f}; Accuracy={row_obj['Accuracy']:.4f}"
                + (f"; Dec247_FPR={row_obj['Dec247_FPR_to_oan']:.4f}" if row_obj["Dec247_FPR_to_oan"] is not None else "")
            ),
            duong_dan_artifact=f"{sum_path.relative_to(ROOT).as_posix()}; {THRESH_CFG_PATH.relative_to(ROOT).as_posix()}",
            upsert=True,
        )

    logger.info("Task 35 complete in %.2fs -> %s", summary["elapsed_sec"], sum_path)
    print("\n=== FULL TABLE 6.3 (VAL S2) ===")
    print(pd.DataFrame(table_6_3)[["Mo_hinh", "Ho", "Val_S2_MacroF1", "F1_AI_S2", "FPR_OpSpam_S1", "FPR_Deception"]].to_string(index=False))
    print("\n=== OOF OPTIMAL THRESHOLDS ===")
    print(pd.DataFrame(oof_selections)[["combo", "tau1", "tau2", "oof_MacroF1", "oof_FPR_to_oan", "oof_Recall_Fake"]].to_string(index=False))
    print("\n=== VAL 2-TIER vs FLAT 3-CLASS (N=3343) ===")
    print(pd.DataFrame(clean_comp)[["Model", "tau1", "tau2", "Val_MacroF1", "FPR_to_oan", "Recall_Fake", "F1_Authentic", "Dec247_FPR_to_oan"]].to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP BEST 2-TIER vs BEST FLAT ===")
    print(summary["paired_bootstrap_best_2tier_vs_best_flat"])


if __name__ == "__main__":
    main()
