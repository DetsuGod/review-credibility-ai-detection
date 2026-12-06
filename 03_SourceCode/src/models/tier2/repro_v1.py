"""Task 22 (ban v1): Chot Bang 6.2, Phieu tai lap & Doi chieu ML/DL tren `v1_opspam` va `v1_deception`.

Tuan thu quyet dinh `05-06/12/2026` (`KE_HOACH_DOI_DU_LIEU_T2.md`, `CHI_TIET_CONG_VIEC_THEO_ID.md`, Plan §6 & §15):
- Do doc lap 2 benchmark `v1_opspam` (S1) va `v1_deception`, tuyet doi khong gop de train, khong mo `test.parquet`.
- Thuan van ban 100% (`feature_mode="text_only"`, qua `src.serve.preprocess.preprocess`), khong dung metadata S1 hay `polarity`
  lam dac trung dau vao (`polarity` chi dung de phan tang bootstrap & tach loi).
- Chay 5-fold OOF (theo cot `fold`) + fit toan `train` -> cham `val` cho 6 mo hinh ML/DL:
  `#2a HybridCalibratedSVC`, `#2b HybridLGBM`, `#3 PosAttBiLSTM`, `#4 MultiViewStacking`,
  `#5 AspectCNNLSTM`, `#6 InductiveAttr` (rut gon thuan van ban + Focal BCE).
- So sanh bootstrap phan tang CI95 (`B=2000, seed=317`) voi baseline Task 14 `TF-IDF+LR(text_only)`.
- Kiem chung doi chieu 4-fold OTT `train+val` (`folds [1,2,4,5]`) va cheo linh vuc (`v1_opspam -> v1_deception` ngoai OpSpam).
- Ghi `.json`, `.csv`, `.png` vao `06_Results/b6_mo_hinh/id22_outputs/` (khong commit `.parquet` vao Git; luu local trong
  `local_parquets/` de dong bo Drive) va log vao `06_Results/nhat_ky_thuc_nghiem.csv` qua `src.eval.log_run`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn import metrics as skm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .aspect_cnn_lstm import AspectCNNLSTMClassifier
from .attr_temporal_inductive import InductiveAttrClassifier
from .data_utils import ensure_repo_imports, load_v1_tier2_split, make_prediction_frame, sha256_file
from .ml_hybrid import HybridCalibratedSVCClassifier, HybridLGBMClassifier
from .multiview_stacking import MultiViewStackingClassifier
from .posatt_bilstm import PosAttBiLSTMClassifier

ensure_repo_imports()
from src.config import seed as cfg_seed  # noqa: E402
from src.eval import average_precision, bootstrap_ci, evaluate, log_run  # noqa: E402
from src.eval.baseline_t2 import build_tfidf_lr_text  # noqa: E402
from src.paths import PROCESSED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import preprocess  # noqa: E402

SEED = cfg_seed()
OUT_DIR = RESULTS / "b6_mo_hinh" / "id22_outputs"
PARQUET_DIR = OUT_DIR / "local_parquets"
CKPT_DIR = OUT_DIR / "local_checkpoints"
NB_PATH = "03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb"


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _extract_metrics(ev: dict[str, Any]) -> dict[str, Any]:
    return {
        "Accuracy": _safe_float(ev["Accuracy"]),
        "Precision": _safe_float(ev["Precision"]),
        "Recall": _safe_float(ev["Recall"]),
        "F1_Gia": _safe_float(ev["f1_tung_lop"]["Gia"]),
        "F1_That": _safe_float(ev["f1_tung_lop"]["That"]),
        "Macro-F1": _safe_float(ev["Macro-F1"]),
        "Balanced Acc": _safe_float(ev["Balanced Acc"]),
        "MCC": _safe_float(ev["MCC"]),
        "Kappa": _safe_float(ev["Kappa"]),
        "ROC-AUC": _safe_float(ev["ROC-AUC"]),
        "PR-AUC": _safe_float(ev["PR-AUC"]),
        "FPR_to_oan": _safe_float(ev["FPR_to_oan"]),
        "Brier": _safe_float(ev["Brier"]),
        "ECE": _safe_float(ev["ECE"]),
        "S_perf": _safe_float(ev["S_perf"]),
        "tp_fp_fn_tn": [int(x) for x in ev["tp_fp_fn_tn"]],
    }


def _model_specs(n_that: int, n_gia: int) -> list[tuple[str, str, str, Callable[[], Any], bool]]:
    """Tra ve danh sach `(key, short_label, paper_family, builder, needs_folds)` dong nhat 2 benchmark."""
    pos_w = float(n_that) / float(max(n_gia, 1))
    use_bal = abs(pos_w - 1.0) > 0.08
    cw = "balanced" if use_bal else None
    pw = pos_w if use_bal else None

    return [
        (
            "pp2a_hybrid_svc",
            "PP #2a: Hybrid CalibLinearSVC",
            "Ott 2011 / Jindal-Liu / SpLite (ML)",
            lambda: HybridCalibratedSVCClassifier(
                feature_mode="text_only",
                C=1.0,
                dense_weight=0.08,
                class_weight=cw,
                max_iter=5000,
                seed=SEED,
            ),
            False,
        ),
        (
            "pp2b_hybrid_lgbm",
            "PP #2b: Hybrid LightGBM",
            "Ott 2011 / SpLite (GBDT)",
            lambda: HybridLGBMClassifier(
                feature_mode="text_only",
                lgbm_params={
                    "n_estimators": 250,
                    "learning_rate": 0.05,
                    "num_leaves": 23,
                    "min_child_samples": 20,
                    "class_weight": cw,
                },
                svd_word_k=64,
                svd_char_k=32,
                seed=SEED,
            ),
            False,
        ),
        (
            "pp3_posatt_bilstm",
            "PP #3: PosAtt-BiLSTM",
            "Chen et al., J. Big Data 2025 (DL+Attn)",
            lambda: PosAttBiLSTMClassifier(
                feature_mode="text_only",
                max_len=160,
                embed_dim=64,
                lstm_hidden=48,
                proj_dim=48,
                local_window=30,
                dropout=0.4,
                lr=2e-3,
                batch_size=128,
                epochs=15,
                pos_weight=pw,
                seed=SEED,
            ),
            False,
        ),
        (
            "pp4_multiview_stacking",
            "PP #4: Multi-View + Stacking",
            "Melleng et al., RANLP 2023 (DL+Ensemble)",
            lambda: MultiViewStackingClassifier(
                feature_mode="text_only",
                svd_dim=48,
                dl_epochs=10,
                meta_type="lr",
                meta_params={"class_weight": cw, "C": 1.0},
                seed=SEED,
            ),
            True,
        ),
        (
            "pp5_aspect_cnn_lstm",
            "PP #5: Aspect-CNN-LSTM",
            "Bathla et al., NCAA 2022 (DL)",
            lambda: AspectCNNLSTMClassifier(
                feature_mode="text_only",
                max_len=160,
                embed_dim=64,
                dropout=0.25,
                lr=2e-3,
                batch_size=128,
                epochs=15,
                pos_weight=pw,
                seed=SEED,
            ),
            False,
        ),
        (
            "pp6_inductive_attr",
            "PP #6: Inductive Attr-Attn",
            "Jain & Jain 2026 text-only subset (DL)",
            lambda: InductiveAttrClassifier(
                feature_mode="text_only",
                lex_svd_dim=64,
                hidden_dim=64,
                dropout=0.3,
                lr=1.5e-3,
                batch_size=128,
                epochs=16,
                focal_gamma=1.0,
                pos_weight=pw,
                seed=SEED,
            ),
            False,
        ),
    ]


def _fit_model(clf: Any, texts: pd.Series, y: np.ndarray, folds: np.ndarray | None, needs_folds: bool) -> Any:
    if needs_folds:
        return clf.fit(texts, y, groups_or_folds=folds)
    return clf.fit(texts, y)


def _predict_gia_proba(clf: Any, texts: pd.Series) -> np.ndarray:
    probs = clf.predict_proba(texts)
    gia_idx = list(clf.classes_).index("Gia")
    return np.asarray(probs[:, gia_idx], dtype=float)


def _attach_eval_cols(pred_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    out = pred_df.copy()
    out["y_t2"] = meta_df["y_t2"].to_numpy()
    for c in ("entity", "domain", "polarity", "writer_type", "ott_fold"):
        if c in meta_df.columns:
            out[c] = meta_df[c].to_numpy()
    return out


def _subgroup_breakdown(pred_df: pd.DataFrame, col: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if col not in pred_df.columns:
        return out
    for key, sub in pred_df.groupby(col, dropna=False):
        ev = evaluate(sub, pos_label="Gia", neg_label="That")
        out[str(key)] = {
            "n": int(len(sub)),
            "Macro-F1": _safe_float(ev["Macro-F1"]),
            "F1_Gia": _safe_float(ev["f1_tung_lop"]["Gia"]),
            "F1_That": _safe_float(ev["f1_tung_lop"]["That"]),
            "ROC-AUC": _safe_float(ev["ROC-AUC"]),
            "FPR": _safe_float(ev["FPR_to_oan"]),
        }
    return out


def _run_benchmark(
    benchmark: str,
    phien_ban: str,
    strata_cols: list[str],
    verbose: bool = True,
) -> dict[str, Any]:
    raw_tr, pre_tr, meta_tr = load_v1_tier2_split(benchmark, "train")
    raw_va, pre_va, meta_va = load_v1_tier2_split(benchmark, "val")

    assert len(set(pre_tr["review_id"]) & set(pre_va["review_id"])) == 0, f"Overlap in {benchmark}"
    x_tr = pre_tr["text_clean"]
    x_va = pre_va["text_clean"]
    y_tr = pre_tr["y_t2"].to_numpy()
    y_va = pre_va["y_t2"].to_numpy()
    folds = pre_tr["fold"].to_numpy(dtype=int)

    n_gia = int((y_tr == "Gia").sum())
    n_that = int((y_tr == "That").sum())

    # Fit exact Task 14 reference baseline (TF-IDF+LR text_only) for paired bootstrap CI95
    t14_pipe = build_tfidf_lr_text(None, SEED)
    t14_pipe.fit(x_tr, y_tr)
    t14_gi = list(t14_pipe.classes_).index("Gia")
    p_t14_va = np.asarray(t14_pipe.predict_proba(x_va)[:, t14_gi], dtype=float)
    df_t14_va = _attach_eval_cols(make_prediction_frame(pre_va, p_t14_va), pre_va)
    ev_t14_va = _extract_metrics(evaluate(df_t14_va, pos_label="Gia", neg_label="That"))

    results: dict[str, Any] = {
        "benchmark": benchmark,
        "phien_ban_du_lieu": phien_ban,
        "train_sha256": meta_tr["sha256"],
        "val_sha256": meta_va["sha256"],
        "n_train": int(len(pre_tr)),
        "n_val": int(len(pre_va)),
        "train_class_counts": {"Gia": n_gia, "That": n_that},
        "val_class_counts": {"Gia": int((y_va == "Gia").sum()), "That": int((y_va == "That").sum())},
        "baseline_t14_text_val": ev_t14_va,
        "models": {},
        "_fitted_models": {},
        "_val_frames": {"t14_baseline": df_t14_va},
    }

    specs = _model_specs(n_that=n_that, n_gia=n_gia)
    for m_key, m_label, m_paper, builder, needs_folds in specs:
        t0 = time.perf_counter()
        oof_p = np.zeros(len(pre_tr), dtype=float)
        for k in sorted(np.unique(folds)):
            tr_m = folds != k
            va_m = folds == k
            clf_k = builder()
            _fit_model(clf_k, x_tr[tr_m].reset_index(drop=True), y_tr[tr_m], folds[tr_m], needs_folds)
            oof_p[va_m] = _predict_gia_proba(clf_k, x_tr[va_m].reset_index(drop=True))

        oof_df = _attach_eval_cols(make_prediction_frame(pre_tr, oof_p, extra_fold=True), pre_tr)
        oof_pq = PARQUET_DIR / f"oof_{benchmark}_{m_key}.parquet"
        oof_df.to_parquet(oof_pq, index=False)

        clf_full = builder()
        _fit_model(clf_full, x_tr.reset_index(drop=True), y_tr, folds, needs_folds)
        val_p = _predict_gia_proba(clf_full, x_va.reset_index(drop=True))
        val_df = _attach_eval_cols(make_prediction_frame(pre_va, val_p), pre_va)
        val_pq = PARQUET_DIR / f"val_{benchmark}_{m_key}.parquet"
        val_df.to_parquet(val_pq, index=False)

        ckpt_path = CKPT_DIR / f"{benchmark}_{m_key}.joblib"
        joblib.dump(clf_full, ckpt_path)
        ckpt_sha = sha256_file(ckpt_path)

        ev_oof = _extract_metrics(evaluate(oof_df, pos_label="Gia", neg_label="That"))
        ev_val = _extract_metrics(evaluate(val_df, pos_label="Gia", neg_label="That"))

        ci_single = bootstrap_ci(
            val_df,
            metric="macro_f1",
            n_boot=2000,
            strata_col=strata_cols,
            pos_label="Gia",
            seed=SEED,
        )
        ci_vs_t14 = bootstrap_ci(
            val_df,
            df_t14_va,
            metric="macro_f1",
            n_boot=2000,
            strata_col=strata_cols,
            pos_label="Gia",
            seed=SEED,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        results["models"][m_key] = {
            "label": m_label,
            "paper": m_paper,
            "elapsed_s": elapsed,
            "checkpoint_sha256": ckpt_sha,
            "oof": ev_oof,
            "val": ev_val,
            "ci95_val_single": {
                "estimate": _safe_float(ci_single["estimate"]),
                "ci_low": _safe_float(ci_single["ci_low"]),
                "ci_high": _safe_float(ci_single["ci_high"]),
                "se": _safe_float(ci_single["se"]),
                "n_strata": int(ci_single["n_strata"]),
            },
            "ci95_vs_t14": {
                "diff": _safe_float(ci_vs_t14["diff"]),
                "ci_low": _safe_float(ci_vs_t14["ci_low"]),
                "ci_high": _safe_float(ci_vs_t14["ci_high"]),
                "se": _safe_float(ci_vs_t14["se"]),
                "significant": bool(ci_vs_t14["significant"]),
                "n_strata": int(ci_vs_t14["n_strata"]),
            },
            "by_polarity_val": _subgroup_breakdown(val_df, "polarity"),
            "by_domain_val": _subgroup_breakdown(val_df, "domain") if "domain" in val_df.columns else {},
        }
        results["_fitted_models"][m_key] = clf_full
        results["_val_frames"][m_key] = val_df

        if verbose:
            print(
                f"[{benchmark}] {m_key:22s} | OOF={ev_oof['Macro-F1']:.4f} | Val={ev_val['Macro-F1']:.4f} "
                f"(dT14={ci_vs_t14['diff']:+.4f}, sig={ci_vs_t14['significant']}) | "
                f"FPR={ev_val['FPR_to_oan']*100:.2f}% | {elapsed:.1f}s",
                flush=True,
            )

    return results


def _run_ott_4fold_cv(verbose: bool = True) -> dict[str, Any]:
    """Doi chieu 4-fold theo `ott_fold` trong `v1_opspam` `train + val` (folds 1,2,4,5; khong cham test fold 3)."""
    _, pre_tr, _ = load_v1_tier2_split("v1_opspam", "train")
    _, pre_va, _ = load_v1_tier2_split("v1_opspam", "val")
    s1 = pd.concat([pre_tr, pre_va], ignore_index=True)
    ott_folds = s1["ott_fold"].to_numpy(dtype=int)
    assert 3 not in set(ott_folds), "Must NEVER include test ott_fold 3"

    x_all = s1["text_clean"]
    y_all = s1["y_t2"].to_numpy()
    specs = _model_specs(n_that=int((y_all == "That").sum()), n_gia=int((y_all == "Gia").sum()))

    out: dict[str, Any] = {
        "ott_folds_used": sorted(int(f) for f in np.unique(ott_folds)),
        "n_rows": int(len(s1)),
        "models": {},
    }
    for m_key, m_label, _, builder, needs_folds in specs:
        fold_f1, fold_acc = [], []
        for f_id in out["ott_folds_used"]:
            tr_m = ott_folds != f_id
            va_m = ott_folds == f_id
            clf = builder()
            inner_f = s1.loc[tr_m, "fold"].to_numpy(dtype=int) if "fold" in s1.columns else ott_folds[tr_m]
            _fit_model(clf, x_all[tr_m].reset_index(drop=True), y_all[tr_m], inner_f, needs_folds)
            p = _predict_gia_proba(clf, x_all[va_m].reset_index(drop=True))
            yp = np.where(p >= 0.5, "Gia", "That")
            fold_f1.append(float(skm.f1_score(y_all[va_m], yp, labels=["That", "Gia"], average="macro")))
            fold_acc.append(float(skm.accuracy_score(y_all[va_m], yp)))
        out["models"][m_key] = {
            "label": m_label,
            "per_fold_macro_f1": fold_f1,
            "mean_macro_f1": float(np.mean(fold_f1)),
            "std_macro_f1": float(np.std(fold_f1, ddof=1)),
            "mean_accuracy": float(np.mean(fold_acc)),
        }
        if verbose:
            print(f"[OTT 4-fold train+val] {m_key:22s}: mean Macro-F1={np.mean(fold_f1):.4f} +- {np.std(fold_f1, ddof=1):.4f}", flush=True)
    return out


def _run_cross_domain(op_fitted: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    """Train tren `v1_opspam` -> cham tren phan ngoai OpSpam cua `v1_deception` val (N=247, 0 dong trung)."""
    raw_dec_va, pre_dec_va, _ = load_v1_tier2_split("v1_deception", "val")
    non_op_mask = raw_dec_va["opspam_review_id"].isna().to_numpy()
    non_op = pre_dec_va.loc[non_op_mask].copy().reset_index(drop=True)
    x_cd = non_op["text_clean"]

    rest_doc_mask = non_op["domain"].isin(["restaurant", "doctor"]).to_numpy()
    out: dict[str, Any] = {
        "n_non_opspam_val": int(len(non_op)),
        "n_restaurant_doctor_val": int(rest_doc_mask.sum()),
        "models": {},
    }
    for m_key, clf in op_fitted.items():
        p = _predict_gia_proba(clf, x_cd)
        pred_df = _attach_eval_cols(make_prediction_frame(non_op, p), non_op)
        ev_all = _extract_metrics(evaluate(pred_df, pos_label="Gia", neg_label="That"))
        ev_rd = _extract_metrics(evaluate(pred_df.loc[rest_doc_mask], pos_label="Gia", neg_label="That"))
        by_dom = _subgroup_breakdown(pred_df, "domain")
        out["models"][m_key] = {
            "non_opspam_all_247": {
                "Macro-F1": ev_all["Macro-F1"],
                "Accuracy": ev_all["Accuracy"],
                "ROC-AUC": ev_all["ROC-AUC"],
                "PR-AUC": ev_all["PR-AUC"],
                "FPR_to_oan": ev_all["FPR_to_oan"],
            },
            "restaurant_doctor_191": {
                "Macro-F1": ev_rd["Macro-F1"],
                "Accuracy": ev_rd["Accuracy"],
                "ROC-AUC": ev_rd["ROC-AUC"],
                "PR-AUC": ev_rd["PR-AUC"],
                "FPR_to_oan": ev_rd["FPR_to_oan"],
            },
            "by_domain": by_dom,
        }
        if verbose:
            print(
                f"[Cross-domain OpSpam->Deception non-OpSpam] {m_key:22s}: "
                f"N=247 F1={ev_all['Macro-F1']:.4f} AUC={ev_all['ROC-AUC']:.4f} | "
                f"Rest={by_dom['restaurant']['Macro-F1']:.4f} Doc={by_dom['doctor']['Macro-F1']:.4f}",
                flush=True,
            )
    return out


def _plot_diagnostics(res_op: dict[str, Any], res_dec: dict[str, Any], cross_dom: dict[str, Any]) -> Path:
    keys = [
        "pp2a_hybrid_svc",
        "pp2b_hybrid_lgbm",
        "pp3_posatt_bilstm",
        "pp4_multiview_stacking",
        "pp5_aspect_cnn_lstm",
        "pp6_inductive_attr",
    ]
    short_names = ["T14 LR", "PP#2a\nSVC", "PP#2b\nLGBM", "PP#3\nPosAtt", "PP#4\nMultiView", "PP#5\nCNN-LSTM", "PP#6\nAttrAttn"]

    op_f1 = [res_op["baseline_t14_text_val"]["Macro-F1"]] + [res_op["models"][k]["val"]["Macro-F1"] for k in keys]
    dec_f1 = [res_dec["baseline_t14_text_val"]["Macro-F1"]] + [res_dec["models"][k]["val"]["Macro-F1"] for k in keys]

    op_fpr = [res_op["baseline_t14_text_val"]["FPR_to_oan"] * 100] + [res_op["models"][k]["val"]["FPR_to_oan"] * 100 for k in keys]
    dec_fpr = [res_dec["baseline_t14_text_val"]["FPR_to_oan"] * 100] + [res_dec["models"][k]["val"]["FPR_to_oan"] * 100 for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    x = np.arange(len(short_names))
    w = 0.36

    ax0 = axes[0, 0]
    b1 = ax0.bar(x - w / 2, op_f1, width=w, color="#1E40AF", label="v1_opspam val (N=319)")
    b2 = ax0.bar(x + w / 2, dec_f1, width=w, color="#D97706", label="v1_deception val (N=566)")
    ax0.set_xticks(x, short_names)
    ax0.set_ylim(0, 1.05)
    ax0.set_ylabel("Macro-F1")
    ax0.set_title("Task 22 ML/DL Val Macro-F1 vs Task 14 Baseline")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax1 = axes[0, 1]
    ax1.bar(x - w / 2, op_fpr, width=w, color="#1E40AF", label="v1_opspam FPR")
    ax1.bar(x + w / 2, dec_fpr, width=w, color="#D97706", label="v1_deception FPR")
    ax1.axhline(15.0, color="#DC2626", ls="--", lw=1.2, label="KPI-03 Target (<= 15%)")
    ax1.set_xticks(x, short_names)
    ax1.set_ylabel("FPR to oan (%)")
    ax1.set_title("FPR To oan (That -> Gia) on Val")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    ax2 = axes[1, 0]
    from src.eval import roc_points
    for lbl, df_v, col in [
        ("OpSpam T14 LR", res_op["_val_frames"]["t14_baseline"], "#94A3B8"),
        ("OpSpam PP#2a SVC", res_op["_val_frames"]["pp2a_hybrid_svc"], "#1E40AF"),
        ("OpSpam PP#4 MultiView", res_op["_val_frames"]["pp4_multiview_stacking"], "#059669"),
        ("Deception PP#2a SVC", res_dec["_val_frames"]["pp2a_hybrid_svc"], "#D97706"),
        ("Deception PP#4 MultiView", res_dec["_val_frames"]["pp4_multiview_stacking"], "#DC2626"),
    ]:
        yt01 = (df_v["y_true"] == "Gia").astype(int).to_numpy()
        p = df_v["p"].to_numpy(dtype=float)
        fpr_arr, tpr_arr, _ = roc_points(yt01, p)
        auc_v = skm.roc_auc_score(yt01, p)
        ax2.plot(fpr_arr, tpr_arr, lw=1.7, color=col, label=f"{lbl} (AUC={auc_v:.3f})")
    ax2.plot([0, 1], [0, 1], "--", color="#CBD5E1", lw=1)
    ax2.set_title("ROC Curves on v1_opspam & v1_deception (Val)")
    ax2.set_xlabel("False Positive Rate (That -> Gia)")
    ax2.set_ylabel("True Positive Rate (Gia)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)

    ax3 = axes[1, 1]
    cd_f1 = [cross_dom["models"][k]["non_opspam_all_247"]["Macro-F1"] for k in keys]
    rest_f1 = [cross_dom["models"][k]["by_domain"]["restaurant"]["Macro-F1"] for k in keys]
    doc_f1 = [cross_dom["models"][k]["by_domain"]["doctor"]["Macro-F1"] for k in keys]
    xk = np.arange(len(keys))
    w3 = 0.26
    ax3.bar(xk - w3, cd_f1, width=w3, color="#475569", label="Non-OpSpam All (N=247)")
    ax3.bar(xk, rest_f1, width=w3, color="#059669", label="Restaurant (N=80)")
    ax3.bar(xk + w3, doc_f1, width=w3, color="#2563EB", label="Doctor (N=111)")
    ax3.set_xticks(xk, short_names[1:])
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Macro-F1")
    ax3.set_title("Cross-Domain Transfer (Train v1_opspam -> Val Non-OpSpam)")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "t22_v1_diagnostics.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)
    return fig_path


def _save_csv_tables(
    res_op: dict[str, Any],
    res_dec: dict[str, Any],
    ott_cv: dict[str, Any],
    cross_dom: dict[str, Any],
) -> None:
    bench_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    for res in (res_op, res_dec):
        b = res["benchmark"]
        t14 = res["baseline_t14_text_val"]
        bench_rows.append(
            {
                "benchmark": b,
                "model_key": "t14_tfidf_lr_ref",
                "model_label": "Task 14 Baseline: TF-IDF+LR(text_only)",
                "split": "val",
                "Macro-F1": t14["Macro-F1"],
                "F1_Gia": t14["F1_Gia"],
                "F1_That": t14["F1_That"],
                "Accuracy": t14["Accuracy"],
                "Balanced Acc": t14["Balanced Acc"],
                "ROC-AUC": t14["ROC-AUC"],
                "PR-AUC": t14["PR-AUC"],
                "FPR_to_oan": t14["FPR_to_oan"],
                "ECE": t14["ECE"],
                "elapsed_s": 0.0,
            }
        )
        for m_key, m_doc in res["models"].items():
            for sp in ("oof", "val"):
                mm = m_doc[sp]
                bench_rows.append(
                    {
                        "benchmark": b,
                        "model_key": m_key,
                        "model_label": m_doc["label"],
                        "split": sp,
                        "Macro-F1": mm["Macro-F1"],
                        "F1_Gia": mm["F1_Gia"],
                        "F1_That": mm["F1_That"],
                        "Accuracy": mm["Accuracy"],
                        "Balanced Acc": mm["Balanced Acc"],
                        "ROC-AUC": mm["ROC-AUC"],
                        "PR-AUC": mm["PR-AUC"],
                        "FPR_to_oan": mm["FPR_to_oan"],
                        "ECE": mm["ECE"],
                        "elapsed_s": m_doc["elapsed_s"],
                    }
                )
            cs = m_doc["ci95_val_single"]
            cv = m_doc["ci95_vs_t14"]
            boot_rows.append(
                {
                    "benchmark": b,
                    "model_key": m_key,
                    "model_label": m_doc["label"],
                    "val_macro_f1": cs["estimate"],
                    "ci_low": cs["ci_low"],
                    "ci_high": cs["ci_high"],
                    "delta_vs_t14": cv["diff"],
                    "delta_ci_low": cv["ci_low"],
                    "delta_ci_high": cv["ci_high"],
                    "significant_vs_t14": cv["significant"],
                    "n_strata": cs["n_strata"],
                }
            )

    pd.DataFrame(bench_rows).to_csv(OUT_DIR / "t22_v1_benchmark_summary.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "t22_v1_bootstrap_vs_t14.csv", index=False)

    cd_rows: list[dict[str, Any]] = []
    for m_key, m_cd in cross_dom["models"].items():
        ott_m = ott_cv["models"][m_key]
        cd_rows.append(
            {
                "model_key": m_key,
                "label": ott_m["label"],
                "ott_4fold_mean_f1": ott_m["mean_macro_f1"],
                "ott_4fold_std_f1": ott_m["std_macro_f1"],
                "cd_non_opspam_247_f1": m_cd["non_opspam_all_247"]["Macro-F1"],
                "cd_non_opspam_247_auc": m_cd["non_opspam_all_247"]["ROC-AUC"],
                "cd_non_opspam_247_fpr": m_cd["non_opspam_all_247"]["FPR_to_oan"],
                "cd_rest_doc_191_f1": m_cd["restaurant_doctor_191"]["Macro-F1"],
                "cd_rest_doc_191_auc": m_cd["restaurant_doctor_191"]["ROC-AUC"],
                "cd_restaurant_80_f1": m_cd["by_domain"]["restaurant"]["Macro-F1"],
                "cd_doctor_111_f1": m_cd["by_domain"]["doctor"]["Macro-F1"],
                "cd_hotel_emp_56_f1": m_cd["by_domain"]["hotel"]["Macro-F1"],
            }
        )
    pd.DataFrame(cd_rows).to_csv(OUT_DIR / "t22_v1_cross_domain_and_ott4fold.csv", index=False)


def run_task22_v1(write_log: bool = True, verbose: bool = True) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    res_op = _run_benchmark("v1_opspam", "v1-opspam", ["entity", "y_t2", "polarity"], verbose=verbose)
    res_dec = _run_benchmark("v1_deception", "v1-deception", ["domain", "y_t2", "polarity"], verbose=verbose)
    ott_cv = _run_ott_4fold_cv(verbose=verbose)
    cross_dom = _run_cross_domain(res_op["_fitted_models"], verbose=verbose)
    fig_path = _plot_diagnostics(res_op, res_dec, cross_dom)
    _save_csv_tables(res_op, res_dec, ott_cv, cross_dom)

    for res in (res_op, res_dec):
        for k in list(res.keys()):
            if k.startswith("_"):
                del res[k]

    summary = {
        "seed": int(SEED),
        "v1_opspam": res_op,
        "v1_deception": res_dec,
        "ott_4fold_trainval_cv": ott_cv,
        "cross_domain_opspam_to_deception_non_opspam": cross_dom,
    }
    sum_path = OUT_DIR / "tier2_task22_v1_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    if write_log:
        art_str = f"{sum_path.relative_to(RESULTS.parent).as_posix()}; {fig_path.relative_to(RESULTS.parent).as_posix()}"
        for res in (res_op, res_dec):
            b = res["benchmark"]
            pb = res["phien_ban_du_lieu"]
            for m_key, m_doc in res["models"].items():
                hp = {"feature_mode": "text_only", "model_key": m_key, "seed": int(SEED), "time_s": m_doc["elapsed_s"]}
                for split_k, h_sha, n_cnt in [
                    ("oof", res["train_sha256"], res["n_train"]),
                    ("val", res["val_sha256"], res["n_val"]),
                ]:
                    mm = m_doc[split_k]
                    log_run(
                        run_id=f"T22_{b}_{m_key}_{split_k}",
                        nguoi="Khanh",
                        buoc="22",
                        tang="T2",
                        mo_hinh=m_doc["label"],
                        phien_ban_du_lieu=pb,
                        hash_du_lieu=h_sha,
                        tap_danh_gia=split_k,
                        macro_f1=mm["Macro-F1"],
                        f1_tung_lop={"Gia": mm["F1_Gia"], "That": mm["F1_That"]},
                        notebook=NB_PATH,
                        duong_dan_artifact=art_str,
                        sieu_tham_so=hp,
                        seed=SEED,
                        checkpoint_sha256=m_doc["checkpoint_sha256"],
                        ghi_chu=f"N={n_cnt}; FPR={mm['FPR_to_oan']:.4f}; PR_AUC={mm['PR-AUC']:.4f}; ECE={mm['ECE']:.4f}; dT14={m_doc['ci95_vs_t14']['diff']:+.4f}",
                        upsert=True,
                    )

    return summary


if __name__ == "__main__":
    run_task22_v1(write_log=True, verbose=True)
