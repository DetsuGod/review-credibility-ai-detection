"""Task 32 (ban v1): Hoan tat tai lap + Tinh chinh Optuna 50 luot tren `v1_opspam` va `v1_deception`.

Tuan thu day du quyet dinh `05-06/12/2026` (`KE_HOACH_DOI_DU_LIEU_T2.md`, `CHI_TIET_CONG_VIEC_THEO_ID.md` [32], Plan §6.1 & §10.4):
- Hai benchmark doc lap: `v1_opspam` (959 train / 319 val) va `v1_deception` (1.701 train / 566 val); tuyet doi khong gop train va khong mo `test.parquet`.
- Thuan van ban 100% (`feature_mode="text_only"`, qua `src.serve.preprocess.preprocess`), khong dung `polarity` hay metadata S1 lam dac trung dau vao.
- Optuna `TPESampler(seed=317)`: 50 trials cho `#2a HybridCalibratedSVC`, `#2b HybridLGBM`, `#4 MultiViewStacking`, `#6 InductiveAttr`; cong them search tinh chinh cho `#3 PosAttBiLSTM` (12 trials) & `#5 AspectCNNLSTM` (20 trials) + ablation Early-MLP vs Late Fusion.
- Luu toan bo bang trial `.csv`, chay 5-fold OOF (cot `fold`) + full-train -> `val`, quet nguong `t*_oof` tren OOF, bootstrap CI95 (`B=2000, seed=317`) vs Task 14 `v1`.
- Chay 4-fold `ott_fold` trong `train+val` OpSpam (`folds [1,2,4,5], N=1.278`, ghi ro khac thiet lap 80/20 vi fold 3 giu lam test) va thi nghiem cheo linh vuc (`train v1_opspam -> val restaurant+doctor N=191`, khong cham phan hotel).
- Khoa SHA-256 vao `05_Model/tier2/checkpoint_lock.json`, chon Top-2 moi benchmark ban giao Task 39, khong commit `.parquet`/`.joblib` len Git.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn import metrics as skm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .aspect_cnn_lstm import AspectCNNLSTMClassifier
from .attr_temporal_inductive import InductiveAttrClassifier, run_optuna_inductive_attr
from .data_utils import ensure_repo_imports, load_v1_tier2_split, make_prediction_frame, sha256_file
from .ml_hybrid import (
    HybridCalibratedSVCClassifier,
    HybridFeatureEncoder,
    HybridLGBMClassifier,
    _to_binary,
    run_optuna_hybrid_lgbm,
    run_optuna_hybrid_svc,
)
from .multiview_stacking import (
    MultiViewCNN1D,
    MultiViewMLP,
    MultiViewSVDExtractor,
    MultiViewStackingClassifier,
    fit_torch_view_classifier,
    run_optuna_stacking_meta,
)
from .posatt_bilstm import PosAttBiLSTMClassifier
from .repro_v1 import (
    _attach_eval_cols,
    _extract_metrics,
    _predict_gia_proba,
    _subgroup_breakdown,
)

ensure_repo_imports()
from src.config import seed as cfg_seed  # noqa: E402
from src.eval import bootstrap_ci, evaluate, log_run  # noqa: E402
from src.eval.baseline_t2 import build_tfidf_lr_text  # noqa: E402
from src.paths import MODEL, RESULTS  # noqa: E402

SEED = cfg_seed()
OUT_DIR = RESULTS / "b6_mo_hinh" / "id32_outputs"
PARQUET_DIR = OUT_DIR / "local_parquets"
CKPT_DIR = MODEL / "tier2"
LOCK_PATH = CKPT_DIR / "checkpoint_lock.json"
NB_PATH = "03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb"


def _scan_oof_threshold(oof_df: pd.DataFrame) -> dict[str, Any]:
    """Chon nguong `t*` toi uu Macro-F1 thuan tren OOF (khong nhin val)."""
    yt = oof_df["y_true"].to_numpy()
    p = oof_df["p"].to_numpy(dtype=float)
    best_t = 0.50
    best_f1 = -1.0
    for t in np.linspace(0.25, 0.75, 51):
        yp = np.where(p >= t, "Gia", "That")
        f1 = float(skm.f1_score(yt, yp, labels=["That", "Gia"], average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(round(float(t), 4))
    return {"t_star_oof": best_t, "oof_f1_at_t_star": float(best_f1)}


def _eval_val_at_threshold(val_df: pd.DataFrame, threshold: float) -> dict[str, float]:
    yt = val_df["y_true"].to_numpy()
    p = val_df["p"].to_numpy(dtype=float)
    yp = np.where(p >= threshold, "Gia", "That")
    f1 = float(skm.f1_score(yt, yp, labels=["That", "Gia"], average="macro", zero_division=0))
    bal = float(skm.balanced_accuracy_score(yt, yp))
    that_mask = yt == "That"
    fpr = float(np.mean(yp[that_mask] == "Gia")) if that_mask.any() else 0.0
    return {"val_macro_f1_at_t_star": f1, "val_bal_acc_at_t_star": bal, "val_fpr_at_t_star": fpr}


def _optuna_seq_dl(
    model_kind: str,
    x_tr: pd.Series,
    y_tr_bin: np.ndarray,
    x_va: pd.Series,
    y_va_bin: np.ndarray,
    n_trials: int,
    pos_ratio: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Chay Optuna TPE (seed=317) nhe cho #3 PosAttBiLSTM hoac #5 AspectCNNLSTM tren CPU."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_tr_str = np.where(y_tr_bin == 1, "Gia", "That")
    rows: list[dict[str, Any]] = []
    min_pw = 0.75 if abs(pos_ratio - 1.0) <= 0.08 else 0.55
    max_pw = 1.30 if abs(pos_ratio - 1.0) <= 0.08 else 1.50

    def objective(trial: optuna.Trial) -> float:
        embed_dim = trial.suggest_categorical("embed_dim", [48, 64, 96])
        dropout = trial.suggest_float("dropout", 0.20, 0.45)
        lr = trial.suggest_float("lr", 8e-4, 3.5e-3, log=True)
        epochs = trial.suggest_int("epochs", 10, 18, step=2)
        pos_weight = trial.suggest_float("pos_weight", min_pw, max_pw)
        batch_size = trial.suggest_categorical("batch_size", [64, 128])
        max_len = trial.suggest_categorical("max_len", [128, 160])

        if model_kind == "posatt":
            lstm_hidden = trial.suggest_categorical("lstm_hidden", [48, 64])
            proj_dim = trial.suggest_categorical("proj_dim", [48, 64])
            local_window = trial.suggest_categorical("local_window", [20, 30])
            clf = PosAttBiLSTMClassifier(
                feature_mode="text_only",
                max_len=max_len,
                embed_dim=embed_dim,
                lstm_hidden=lstm_hidden,
                proj_dim=proj_dim,
                local_window=local_window,
                dropout=dropout,
                lr=lr,
                batch_size=batch_size,
                epochs=epochs,
                pos_weight=pos_weight,
                seed=SEED,
            )
            extra = {"lstm_hidden": lstm_hidden, "proj_dim": proj_dim, "local_window": local_window}
        else:
            clf = AspectCNNLSTMClassifier(
                feature_mode="text_only",
                max_len=max_len,
                embed_dim=embed_dim,
                dropout=dropout,
                lr=lr,
                batch_size=batch_size,
                epochs=epochs,
                pos_weight=pos_weight,
                seed=SEED,
            )
            extra = {}

        clf.fit(x_tr, y_tr_str)
        p_val = _predict_gia_proba(clf, x_va)
        yp = (p_val >= 0.5).astype(int)
        macro_f1 = float(skm.f1_score(y_va_bin, yp, average="macro", zero_division=0))
        bal_acc = float(skm.balanced_accuracy_score(y_va_bin, yp))
        roc_auc = float(skm.roc_auc_score(y_va_bin, p_val))
        pr_auc = float(skm.average_precision_score(y_va_bin, p_val))
        tn, fp, _, _ = skm.confusion_matrix(y_va_bin, yp).ravel()
        fpr = float(fp / max(fp + tn, 1))
        rows.append(
            {
                "trial": int(trial.number),
                "macro_f1": macro_f1,
                "balanced_acc": bal_acc,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "fpr_to_oan": fpr,
                "max_len": max_len,
                "embed_dim": embed_dim,
                "dropout": dropout,
                "lr": lr,
                "epochs": epochs,
                "pos_weight": pos_weight,
                "batch_size": batch_size,
                **extra,
            }
        )
        return macro_f1

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_trial.params), pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)


def _evaluate_oof_and_val(
    builder: Callable[[], Any],
    benchmark: str,
    model_key: str,
    model_label: str,
    paper: str,
    best_params: dict[str, Any],
    pre_tr: pd.DataFrame,
    pre_va: pd.DataFrame,
    df_t14_va: pd.DataFrame,
    strata_cols: list[str],
    search_elapsed_s: float,
    n_trials: int,
    extra_notes: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, pd.DataFrame]:
    t0 = time.perf_counter()
    x_tr = pre_tr["text_clean"]
    x_va = pre_va["text_clean"]
    y_tr = pre_tr["y_t2"].to_numpy()
    folds = pre_tr["fold"].to_numpy(dtype=int)

    oof_p = np.zeros(len(pre_tr), dtype=float)
    for f_id in sorted(np.unique(folds)):
        va_m = folds == f_id
        tr_m = ~va_m
        clf_f = builder()
        clf_f.fit(x_tr.loc[tr_m].reset_index(drop=True), y_tr[tr_m])
        oof_p[va_m] = _predict_gia_proba(clf_f, x_tr.loc[va_m].reset_index(drop=True))

    oof_df = _attach_eval_cols(make_prediction_frame(pre_tr, oof_p, extra_fold=True), pre_tr)
    oof_df.to_parquet(PARQUET_DIR / f"oof_{benchmark}_{model_key}.parquet", index=False)

    clf_full = builder()
    clf_full.fit(x_tr.reset_index(drop=True), y_tr)
    val_p = _predict_gia_proba(clf_full, x_va.reset_index(drop=True))
    val_df = _attach_eval_cols(make_prediction_frame(pre_va, val_p), pre_va)
    val_df.to_parquet(PARQUET_DIR / f"val_{benchmark}_{model_key}.parquet", index=False)

    ckpt_path = CKPT_DIR / f"v1_{benchmark}_{model_key}.joblib"
    joblib.dump(clf_full, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    ev_oof = _extract_metrics(evaluate(oof_df, pos_label="Gia", neg_label="That"))
    ev_val = _extract_metrics(evaluate(val_df, pos_label="Gia", neg_label="That"))
    t_star_info = _scan_oof_threshold(oof_df)
    val_t_star = _eval_val_at_threshold(val_df, t_star_info["t_star_oof"])

    ci_single = bootstrap_ci(val_df, metric="macro_f1", n_boot=2000, strata_col=strata_cols, pos_label="Gia", seed=SEED)
    ci_vs_t14 = bootstrap_ci(
        val_df,
        df_t14_va,
        metric="macro_f1",
        n_boot=2000,
        strata_col=strata_cols,
        pos_label="Gia",
        seed=SEED,
    )

    refit_elapsed = time.perf_counter() - t0
    doc: dict[str, Any] = {
        "label": model_label,
        "paper": paper,
        "n_trials": int(n_trials),
        "best_params": best_params,
        "search_elapsed_s": round(float(search_elapsed_s), 2),
        "refit_elapsed_s": round(float(refit_elapsed), 2),
        "checkpoint_file": f"05_Model/tier2/{ckpt_path.name}",
        "checkpoint_sha256": ckpt_sha,
        "oof": ev_oof,
        "val": ev_val,
        "oof_threshold_scan": {**t_star_info, **val_t_star},
        "ci95_val_single": {
            "estimate": float(ci_single["estimate"]),
            "ci_low": float(ci_single["ci_low"]),
            "ci_high": float(ci_single["ci_high"]),
            "n_strata": int(ci_single["n_strata"]),
        },
        "ci95_vs_t14": {
            "diff": float(ci_vs_t14["diff"]),
            "ci_low": float(ci_vs_t14["ci_low"]),
            "ci_high": float(ci_vs_t14["ci_high"]),
            "significant": bool(ci_vs_t14["significant"]),
            "n_strata": int(ci_vs_t14["n_strata"]),
        },
        "by_polarity_val": _subgroup_breakdown(val_df, "polarity"),
        "by_domain_val": _subgroup_breakdown(val_df, "domain"),
    }
    if extra_notes:
        doc["extra"] = extra_notes
    return doc, clf_full, val_df


def _build_multiview_stacker_meta_builder(
    best_p: dict[str, Any],
    seed_val: int,
) -> tuple[str, dict[str, Any]]:
    fam = str(best_p["meta_family"])
    if fam == "lr":
        cw = None if best_p["lr_cw"] in (None, "None") else best_p["lr_cw"]
        return "lr", {"C": float(best_p["lr_C"]), "class_weight": cw}
    if fam == "rf":
        cw = None if best_p["rf_cw"] in (None, "None") else best_p["rf_cw"]
        return "rf", {
            "n_estimators": int(best_p["rf_n_estimators"]),
            "max_depth": int(best_p["rf_max_depth"]),
            "min_samples_leaf": int(best_p["rf_min_samples_leaf"]),
            "class_weight": cw,
        }
    return "lgbm", {
        "n_estimators": int(best_p["lgb_n_estimators"]),
        "learning_rate": float(best_p["lgb_lr"]),
        "num_leaves": int(best_p["lgb_num_leaves"]),
        "min_child_samples": int(best_p["lgb_min_child_samples"]),
        "scale_pos_weight": float(best_p["lgb_scale_pos_weight"]),
        "reg_lambda": float(best_p["lgb_reg_lambda"]),
        "subsample": 0.85,
        "subsample_freq": 1,
    }


def _run_benchmark_t32(
    benchmark: str,
    phien_ban: str,
    strata_cols: list[str],
    verbose: bool = True,
) -> dict[str, Any]:
    _, pre_tr, meta_tr = load_v1_tier2_split(benchmark, "train")
    _, pre_va, meta_va = load_v1_tier2_split(benchmark, "val")
    assert len(set(pre_tr["review_id"]) & set(pre_va["review_id"])) == 0

    x_tr = pre_tr["text_clean"].reset_index(drop=True)
    x_va = pre_va["text_clean"].reset_index(drop=True)
    y_tr_str = pre_tr["y_t2"].to_numpy()
    y_va_str = pre_va["y_t2"].to_numpy()
    y_tr_bin = _to_binary(y_tr_str)
    y_va_bin = _to_binary(y_va_str)
    folds = pre_tr["fold"].to_numpy(dtype=int)

    n_gia = int((y_tr_bin == 1).sum())
    n_that = int((y_tr_bin == 0).sum())
    pos_ratio = float(n_that) / float(max(n_gia, 1))
    is_balanced = abs(pos_ratio - 1.0) <= 0.08

    # Task 14 reference baseline (TF-IDF + LR text_only)
    t14_pipe = build_tfidf_lr_text(None, SEED).fit(x_tr, y_tr_str)
    t14_gi = list(t14_pipe.classes_).index("Gia")
    p_t14_va = np.asarray(t14_pipe.predict_proba(x_va)[:, t14_gi], dtype=float)
    df_t14_va = _attach_eval_cols(make_prediction_frame(pre_va, p_t14_va), pre_va)
    ev_t14_va = _extract_metrics(evaluate(df_t14_va, pos_label="Gia", neg_label="That"))

    res: dict[str, Any] = {
        "benchmark": benchmark,
        "phien_ban_du_lieu": phien_ban,
        "train_sha256": meta_tr["sha256"],
        "val_sha256": meta_va["sha256"],
        "n_train": int(len(pre_tr)),
        "n_val": int(len(pre_va)),
        "train_class_counts": {"Gia": n_gia, "That": n_that},
        "val_class_counts": {"Gia": int((y_va_bin == 1).sum()), "That": int((y_va_bin == 0).sum())},
        "baseline_t14_text_val": ev_t14_va,
        "models": {},
        "_fitted_models": {},
        "_val_frames": {"t14_baseline": df_t14_va},
        "_builders": {},
    }

    # 1. PP #2a Hybrid CalibLinearSVC — Optuna 50 trials
    t0 = time.perf_counter()
    study_svc, trials_svc = run_optuna_hybrid_svc(
        x_tr, y_tr_bin, x_va, y_va_bin, n_trials=50, seed=SEED, allow_balanced_cw=(not is_balanced)
    )
    trials_svc.to_csv(OUT_DIR / f"optuna_trials_v1_{benchmark}_pp2a_svc.csv", index=False)
    bp_svc = dict(study_svc.best_trial.params)
    t_svc_search = time.perf_counter() - t0
    if "class_weight" not in bp_svc:
        bp_svc["class_weight"] = None

    def make_pp2a(s: int = SEED, params: dict[str, Any] = bp_svc) -> HybridCalibratedSVCClassifier:
        return HybridCalibratedSVCClassifier(
            feature_mode="text_only",
            C=float(params["C"]),
            dense_weight=float(params["dense_weight"]),
            class_weight=None if params.get("class_weight") in (None, "None") else str(params["class_weight"]),
            max_iter=5000,
            cal_cv=int(params["cal_cv"]),
            cal_method=str(params["cal_method"]),
            word_ngram_max=int(params["word_ngram_max"]),
            word_min_df=int(params["word_min_df"]),
            char_min_df=int(params["char_min_df"]),
            seed=s,
        )

    doc_2a, clf_2a, vf_2a = _evaluate_oof_and_val(
        lambda: make_pp2a(SEED), benchmark, "pp2a_hybrid_svc", "PP #2a: Hybrid CalibLinearSVC",
        "Ott 2011 / Jindal-Liu / SpLite (ML)", bp_svc, pre_tr, pre_va, df_t14_va, strata_cols, t_svc_search, 50
    )
    res["models"]["pp2a_hybrid_svc"] = doc_2a
    res["_fitted_models"]["pp2a_hybrid_svc"] = clf_2a
    res["_val_frames"]["pp2a_hybrid_svc"] = vf_2a
    res["_builders"]["pp2a_hybrid_svc"] = make_pp2a
    if verbose:
        print(f"[{benchmark}] #2a SVC Optuna#50 best={study_svc.best_value:.4f} | OOF={doc_2a['oof']['Macro-F1']:.4f} | Val={doc_2a['val']['Macro-F1']:.4f}", flush=True)

    # 2. PP #2b Hybrid LightGBM — Optuna 50 trials
    t0 = time.perf_counter()
    enc_lgb = HybridFeatureEncoder(feature_mode="text_only", svd_word_components=64, svd_char_components=32, seed=SEED)
    F_tr = enc_lgb.fit_transform(x_tr)["dense"]
    F_va = enc_lgb.transform(x_va)["dense"]
    min_spw = 0.65 if is_balanced else 0.40
    max_spw = 1.45 if is_balanced else 1.15
    study_lgb, trials_lgb = run_optuna_hybrid_lgbm(
        F_tr, y_tr_bin, F_va, y_va_bin, n_trials=50, seed=SEED,
        min_scale_pos_weight=min_spw, max_scale_pos_weight=max_spw,
    )
    trials_lgb.to_csv(OUT_DIR / f"optuna_trials_v1_{benchmark}_pp2b_lgbm.csv", index=False)
    bp_lgb = dict(study_lgb.best_trial.params)
    t_lgb_search = time.perf_counter() - t0

    def make_pp2b(s: int = SEED, params: dict[str, Any] = bp_lgb) -> HybridLGBMClassifier:
        return HybridLGBMClassifier(feature_mode="text_only", lgbm_params=params, svd_word_k=64, svd_char_k=32, seed=s)

    doc_2b, clf_2b, vf_2b = _evaluate_oof_and_val(
        lambda: make_pp2b(SEED), benchmark, "pp2b_hybrid_lgbm", "PP #2b: Hybrid LightGBM",
        "Ott 2011 / SpLite (GBDT)", bp_lgb, pre_tr, pre_va, df_t14_va, strata_cols, t_lgb_search, 50
    )
    res["models"]["pp2b_hybrid_lgbm"] = doc_2b
    res["_fitted_models"]["pp2b_hybrid_lgbm"] = clf_2b
    res["_val_frames"]["pp2b_hybrid_lgbm"] = vf_2b
    res["_builders"]["pp2b_hybrid_lgbm"] = make_pp2b
    if verbose:
        print(f"[{benchmark}] #2b LGBM Optuna#50 best={study_lgb.best_value:.4f} | OOF={doc_2b['oof']['Macro-F1']:.4f} | Val={doc_2b['val']['Macro-F1']:.4f}", flush=True)

    # Calibrated spw=1.0 reference on imbalanced v1_deception
    if not is_balanced:
        bp_cal = {**bp_lgb, "scale_pos_weight": 1.0}
        doc_2b_cal, clf_2b_cal, vf_2b_cal = _evaluate_oof_and_val(
            lambda: HybridLGBMClassifier(feature_mode="text_only", lgbm_params=bp_cal, svd_word_k=64, svd_char_k=32, seed=SEED),
            benchmark, "pp2b_lgbm_cal", "PP #2b: Hybrid LGBM Calibrated (spw=1.0)",
            "Ott 2011 / SpLite (GBDT Calibration Ref)", bp_cal, pre_tr, pre_va, df_t14_va, strata_cols, 0.0, 1
        )
        res["cal_ref_pp2b_lgbm"] = doc_2b_cal
        if verbose:
            print(f"[{benchmark}] #2b LGBM Cal(spw=1.0) Val={doc_2b_cal['val']['Macro-F1']:.4f} ECE={doc_2b_cal['val']['ECE']:.4f} Val@t*={doc_2b_cal['oof_threshold_scan']['val_macro_f1_at_t_star']:.4f}", flush=True)

    # 3. PP #4 Multi-View + Stacking — 5-fold base OOF + Optuna 50 trials + Early-MLP ablation
    t0 = time.perf_counter()
    n_cols = 6  # MLP + CNN1D + 4 view LRs
    meta_oof = np.zeros((len(pre_tr), n_cols), dtype=np.float32)
    cw_view = None
    for f_id in sorted(np.unique(folds)):
        va_m = folds == f_id
        tr_m = ~va_m
        ext_f = MultiViewSVDExtractor(feature_mode="text_only", svd_dim=48, seed=SEED)
        vw_tr = ext_f.fit_transform(x_tr.loc[tr_m].reset_index(drop=True))
        vw_va = ext_f.transform(x_tr.loc[va_m].reset_index(drop=True))
        vnames = list(vw_tr.keys())
        X_tr_e = np.hstack([vw_tr[k] for k in vnames]).astype(np.float32)
        X_va_e = np.hstack([vw_va[k] for k in vnames]).astype(np.float32)
        _, meta_oof[va_m, 0] = fit_torch_view_classifier(MultiViewMLP, X_tr_e, y_tr_bin[tr_m], X_va_e, epochs=12, seed=SEED + int(f_id))
        _, meta_oof[va_m, 1] = fit_torch_view_classifier(MultiViewCNN1D, X_tr_e, y_tr_bin[tr_m], X_va_e, epochs=12, seed=SEED + int(f_id))
        for j, vn in enumerate(vnames, start=2):
            lr_v = LogisticRegression(C=0.5, class_weight=cw_view, max_iter=1000, random_state=SEED).fit(vw_tr[vn], y_tr_bin[tr_m])
            meta_oof[va_m, j] = lr_v.predict_proba(vw_va[vn])[:, 1]

    ext_full = MultiViewSVDExtractor(feature_mode="text_only", svd_dim=48, seed=SEED)
    vw_full_tr = ext_full.fit_transform(x_tr)
    vw_full_va = ext_full.transform(x_va)
    vnames_full = list(vw_full_tr.keys())
    X_full_tr = np.hstack([vw_full_tr[k] for k in vnames_full]).astype(np.float32)
    X_full_va = np.hstack([vw_full_va[k] for k in vnames_full]).astype(np.float32)
    _, p_early_mlp = fit_torch_view_classifier(MultiViewMLP, X_full_tr, y_tr_bin, X_full_va, epochs=12, seed=SEED)
    _, p_early_cnn = fit_torch_view_classifier(MultiViewCNN1D, X_full_tr, y_tr_bin, X_full_va, epochs=12, seed=SEED)
    meta_val = np.zeros((len(pre_va), n_cols), dtype=np.float32)
    meta_val[:, 0] = p_early_mlp
    meta_val[:, 1] = p_early_cnn
    for j, vn in enumerate(vnames_full, start=2):
        lr_v = LogisticRegression(C=0.5, class_weight=cw_view, max_iter=1000, random_state=SEED).fit(vw_full_tr[vn], y_tr_bin)
        meta_val[:, j] = lr_v.predict_proba(vw_full_va[vn])[:, 1]

    early_df = _attach_eval_cols(make_prediction_frame(pre_va, p_early_mlp), pre_va)
    early_ev = _extract_metrics(evaluate(early_df, pos_label="Gia", neg_label="That"))

    study_mv, trials_mv = run_optuna_stacking_meta(meta_oof, y_tr_bin, meta_val, y_va_bin, n_trials=50, seed=SEED)
    trials_mv.to_csv(OUT_DIR / f"optuna_trials_v1_{benchmark}_pp4_stacking.csv", index=False)
    bp_mv = dict(study_mv.best_trial.params)
    t_mv_search = time.perf_counter() - t0
    mv_fam, mv_mparams = _build_multiview_stacker_meta_builder(bp_mv, SEED)

    def make_pp4(s: int = SEED, fam: str = mv_fam, mp: dict[str, Any] = mv_mparams) -> MultiViewStackingClassifier:
        return MultiViewStackingClassifier(feature_mode="text_only", svd_dim=48, dl_epochs=12, meta_type=fam, meta_params=mp, seed=s)

    # Custom OOF/Val evaluation reusing precomputed fold meta_oof/meta_val so inner fold OOF stays 100% clean
    t_ref = time.perf_counter()
    stack_oof = np.zeros(len(pre_tr), dtype=float)
    for f_id in sorted(np.unique(folds)):
        va_m = folds == f_id
        tr_m = ~va_m
        clf_m = MultiViewStackingClassifier(feature_mode="text_only", svd_dim=48, dl_epochs=12, meta_type=mv_fam, meta_params=mv_mparams, seed=SEED)
        m_f = clf_m._build_meta_clf().fit(meta_oof[tr_m], y_tr_bin[tr_m])
        stack_oof[va_m] = m_f.predict_proba(meta_oof[va_m])[:, 1]
    clf_4 = make_pp4(SEED).fit(x_tr, y_tr_str, groups_or_folds=folds)
    p4_val = _predict_gia_proba(clf_4, x_va)

    oof4_df = _attach_eval_cols(make_prediction_frame(pre_tr, stack_oof, extra_fold=True), pre_tr)
    val4_df = _attach_eval_cols(make_prediction_frame(pre_va, p4_val), pre_va)
    oof4_df.to_parquet(PARQUET_DIR / f"oof_{benchmark}_pp4_multiview_stacking.parquet", index=False)
    val4_df.to_parquet(PARQUET_DIR / f"val_{benchmark}_pp4_multiview_stacking.parquet", index=False)
    ckpt4 = CKPT_DIR / f"v1_{benchmark}_pp4_multiview_stacking.joblib"
    joblib.dump(clf_4, ckpt4)
    sha4 = sha256_file(ckpt4)
    ev4_oof = _extract_metrics(evaluate(oof4_df, pos_label="Gia", neg_label="That"))
    ev4_val = _extract_metrics(evaluate(val4_df, pos_label="Gia", neg_label="That"))
    ts4 = _scan_oof_threshold(oof4_df)
    vs4 = _eval_val_at_threshold(val4_df, ts4["t_star_oof"])
    ci4_s = bootstrap_ci(val4_df, metric="macro_f1", n_boot=2000, strata_col=strata_cols, pos_label="Gia", seed=SEED)
    ci4_v = bootstrap_ci(val4_df, df_t14_va, metric="macro_f1", n_boot=2000, strata_col=strata_cols, pos_label="Gia", seed=SEED)
    doc_4 = {
        "label": "PP #4: Multi-View + Stacking",
        "paper": "Melleng et al., RANLP 2023 (DL+Ensemble)",
        "n_trials": 50,
        "best_params": bp_mv,
        "search_elapsed_s": round(float(t_mv_search), 2),
        "refit_elapsed_s": round(float(time.perf_counter() - t_ref), 2),
        "checkpoint_file": f"05_Model/tier2/{ckpt4.name}",
        "checkpoint_sha256": sha4,
        "oof": ev4_oof,
        "val": ev4_val,
        "oof_threshold_scan": {**ts4, **vs4},
        "ci95_val_single": {"estimate": float(ci4_s["estimate"]), "ci_low": float(ci4_s["ci_low"]), "ci_high": float(ci4_s["ci_high"]), "n_strata": int(ci4_s["n_strata"])},
        "ci95_vs_t14": {"diff": float(ci4_v["diff"]), "ci_low": float(ci4_v["ci_low"]), "ci_high": float(ci4_v["ci_high"]), "significant": bool(ci4_v["significant"]), "n_strata": int(ci4_v["n_strata"])},
        "by_polarity_val": _subgroup_breakdown(val4_df, "polarity"),
        "by_domain_val": _subgroup_breakdown(val4_df, "domain"),
        "extra": {"early_mlp_val_macro_f1": early_ev["Macro-F1"], "early_mlp_val_pr_auc": early_ev["PR-AUC"]},
    }
    res["models"]["pp4_multiview_stacking"] = doc_4
    res["_fitted_models"]["pp4_multiview_stacking"] = clf_4
    res["_val_frames"]["pp4_multiview_stacking"] = val4_df
    res["_builders"]["pp4_multiview_stacking"] = make_pp4
    if verbose:
        print(f"[{benchmark}] #4 MultiView Optuna#50 fam={mv_fam} Val={ev4_val['Macro-F1']:.4f} (EarlyMLP={early_ev['Macro-F1']:.4f})", flush=True)

    # 4. PP #6 Inductive Attr-Attn DL — Optuna 50 trials
    t0 = time.perf_counter()
    min_pw6 = 0.70 if is_balanced else 0.50
    max_pw6 = 1.40 if is_balanced else 1.25
    study_6, trials_6 = run_optuna_inductive_attr(
        x_tr, y_tr_bin, x_va, y_va_bin, n_trials=50, seed=SEED, min_pos_weight=min_pw6, max_pos_weight=max_pw6
    )
    trials_6.to_csv(OUT_DIR / f"optuna_trials_v1_{benchmark}_pp6_attr.csv", index=False)
    bp_6 = dict(study_6.best_trial.params)
    t_6_search = time.perf_counter() - t0

    def make_pp6(s: int = SEED, params: dict[str, Any] = bp_6) -> InductiveAttrClassifier:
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
            seed=s,
        )

    doc_6, clf_6, vf_6 = _evaluate_oof_and_val(
        lambda: make_pp6(SEED), benchmark, "pp6_inductive_attr", "PP #6: Inductive Attr-Attn",
        "Jain & Jain 2026 text-only subset (DL)", bp_6, pre_tr, pre_va, df_t14_va, strata_cols, t_6_search, 50
    )
    bw = clf_6.model.last_branch_weights_.mean(dim=0).detach().cpu().numpy()
    doc_6["extra"] = {"mean_branch_weights": {"Lexical": round(float(bw[0]), 4), "PsyLing": round(float(bw[1]), 4)}}
    res["models"]["pp6_inductive_attr"] = doc_6
    res["_fitted_models"]["pp6_inductive_attr"] = clf_6
    res["_val_frames"]["pp6_inductive_attr"] = vf_6
    res["_builders"]["pp6_inductive_attr"] = make_pp6
    if verbose:
        print(f"[{benchmark}] #6 AttrAttn Optuna#50 best={study_6.best_value:.4f} | OOF={doc_6['oof']['Macro-F1']:.4f} | Val={doc_6['val']['Macro-F1']:.4f} w=({bw[0]:.3f},{bw[1]:.3f})", flush=True)

    # 5. PP #3 PosAtt-BiLSTM — Optuna 12 trials CPU + full 5-fold OOF
    t0 = time.perf_counter()
    bp_3, trials_3 = _optuna_seq_dl("posatt", x_tr, y_tr_bin, x_va, y_va_bin, n_trials=12, pos_ratio=pos_ratio)
    trials_3.to_csv(OUT_DIR / f"optuna_trials_v1_{benchmark}_pp3_posatt.csv", index=False)
    t_3_search = time.perf_counter() - t0

    def make_pp3(s: int = SEED, params: dict[str, Any] = bp_3) -> PosAttBiLSTMClassifier:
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
            seed=s,
        )

    doc_3, clf_3, vf_3 = _evaluate_oof_and_val(
        lambda: make_pp3(SEED), benchmark, "pp3_posatt_bilstm", "PP #3: PosAtt-BiLSTM",
        "Chen et al., J. Big Data 2025 (DL+Attn)", bp_3, pre_tr, pre_va, df_t14_va, strata_cols, t_3_search, 12
    )
    inv_v = {idx: w for w, idx in clf_3.vocab.stoi.items()}
    s_ids, s_meta = clf_3._prep_arrays(x_va.iloc[:1], fit=False)
    with torch.no_grad():
        _ = clf_3.model(torch.from_numpy(s_ids).to(clf_3.device), torch.from_numpy(s_meta).to(clf_3.device) if s_meta is not None else None)
    w_ham = clf_3.model.ham.last_token_weights_[0].cpu().numpy()
    tok_pairs = sorted([(inv_v.get(int(tid), "<UNK>"), round(float(wt), 4)) for tid, wt in zip(s_ids[0], w_ham) if int(tid) != 0], key=lambda kv: -kv[1])[:8]
    doc_3["extra"] = {"sample_ham_top_tokens": tok_pairs}
    res["models"]["pp3_posatt_bilstm"] = doc_3
    res["_fitted_models"]["pp3_posatt_bilstm"] = clf_3
    res["_val_frames"]["pp3_posatt_bilstm"] = vf_3
    res["_builders"]["pp3_posatt_bilstm"] = make_pp3
    if verbose:
        print(f"[{benchmark}] #3 PosAtt Optuna#12 | OOF={doc_3['oof']['Macro-F1']:.4f} | Val={doc_3['val']['Macro-F1']:.4f}", flush=True)

    # 6. PP #5 Aspect-CNN-LSTM — Optuna 20 trials CPU + full 5-fold OOF
    t0 = time.perf_counter()
    bp_5, trials_5 = _optuna_seq_dl("aspect", x_tr, y_tr_bin, x_va, y_va_bin, n_trials=20, pos_ratio=pos_ratio)
    trials_5.to_csv(OUT_DIR / f"optuna_trials_v1_{benchmark}_pp5_cnn_lstm.csv", index=False)
    t_5_search = time.perf_counter() - t0

    def make_pp5(s: int = SEED, params: dict[str, Any] = bp_5) -> AspectCNNLSTMClassifier:
        return AspectCNNLSTMClassifier(
            feature_mode="text_only",
            max_len=int(params["max_len"]),
            embed_dim=int(params["embed_dim"]),
            dropout=float(params["dropout"]),
            lr=float(params["lr"]),
            batch_size=int(params["batch_size"]),
            epochs=int(params["epochs"]),
            pos_weight=float(params["pos_weight"]),
            seed=s,
        )

    doc_5, clf_5, vf_5 = _evaluate_oof_and_val(
        lambda: make_pp5(SEED), benchmark, "pp5_aspect_cnn_lstm", "PP #5: Aspect-CNN-LSTM",
        "Bathla et al., NCAA 2022 (DL)", bp_5, pre_tr, pre_va, df_t14_va, strata_cols, t_5_search, 20
    )
    res["models"]["pp5_aspect_cnn_lstm"] = doc_5
    res["_fitted_models"]["pp5_aspect_cnn_lstm"] = clf_5
    res["_val_frames"]["pp5_aspect_cnn_lstm"] = vf_5
    res["_builders"]["pp5_aspect_cnn_lstm"] = make_pp5
    if verbose:
        print(f"[{benchmark}] #5 AspectCNN Optuna#20 | OOF={doc_5['oof']['Macro-F1']:.4f} | Val={doc_5['val']['Macro-F1']:.4f}", flush=True)

    # Top-2 ranking on val per PRE_REGISTRATION
    ranked = sorted(
        res["models"].items(),
        key=lambda kv: (kv[1]["val"]["Macro-F1"], kv[1]["oof"]["Macro-F1"], kv[1]["val"]["PR-AUC"]),
        reverse=True,
    )
    res["top2_for_task39"] = [
        {"rank": i + 1, "model_key": k, "label": d["label"], "val_macro_f1": d["val"]["Macro-F1"], "best_params": d["best_params"]}
        for i, (k, d) in enumerate(ranked[:2])
    ]
    return res


def _run_ott_4fold_tuned(builders: dict[str, Callable[[], Any]], verbose: bool = True) -> dict[str, Any]:
    """Chay 4-fold theo `ott_fold` trong train+val cua v1_opspam (bo fold 3 test)."""
    raw_tr, pre_tr, _ = load_v1_tier2_split("v1_opspam", "train")
    raw_va, pre_va, _ = load_v1_tier2_split("v1_opspam", "val")
    s1 = pd.concat(
        [
            pre_tr.assign(ott_fold=raw_tr["ott_fold"].to_numpy()),
            pre_va.assign(ott_fold=raw_va["ott_fold"].to_numpy()),
        ],
        ignore_index=True,
    )
    ott_folds = s1["ott_fold"].to_numpy(dtype=int)
    x_all = s1["text_clean"].reset_index(drop=True)
    y_all = s1["y_t2"].to_numpy()
    used_folds = sorted(int(v) for v in np.unique(ott_folds))

    out: dict[str, Any] = {
        "ott_folds_used": used_folds,
        "excluded_test_ott_fold": 3,
        "n_rows": int(len(s1)),
        "note": "Do ott_fold=3 giu lam test, tap train+val gom 4 fold Ott (folds [1,2,4,5]), moi vong train ~959 mau thay vi 80/20 toan cuc.",
        "models": {},
    }
    for m_key, make_fn in builders.items():
        fold_f1: list[float] = []
        fold_acc: list[float] = []
        for f_id in used_folds:
            tr_m = ott_folds != f_id
            va_m = ott_folds == f_id
            clf = make_fn()
            if m_key == "pp4_multiview_stacking":
                if "entity" in s1.columns and s1.loc[tr_m, "entity"].notna().all():
                    inner_f = (pd.factorize(s1.loc[tr_m, "entity"])[0] % 5).astype(int)
                else:
                    inner_f = s1.loc[tr_m, "fold"].fillna(ott_folds[tr_m]).to_numpy(dtype=int)
                clf.fit(x_all.loc[tr_m].reset_index(drop=True), y_all[tr_m], groups_or_folds=inner_f)
            else:
                clf.fit(x_all.loc[tr_m].reset_index(drop=True), y_all[tr_m])
            p = _predict_gia_proba(clf, x_all.loc[va_m].reset_index(drop=True))
            yp = np.where(p >= 0.5, "Gia", "That")
            fold_f1.append(float(skm.f1_score(y_all[va_m], yp, labels=["That", "Gia"], average="macro")))
            fold_acc.append(float(skm.accuracy_score(y_all[va_m], yp)))
        out["models"][m_key] = {
            "per_fold_macro_f1": fold_f1,
            "mean_macro_f1": float(np.mean(fold_f1)),
            "std_macro_f1": float(np.std(fold_f1, ddof=1)),
            "min_macro_f1": float(np.min(fold_f1)),
            "max_macro_f1": float(np.max(fold_f1)),
            "mean_accuracy": float(np.mean(fold_acc)),
        }
        if verbose:
            print(f"[T32 OTT 4-fold] {m_key:22s}: mean={np.mean(fold_f1):.4f} +- {np.std(fold_f1, ddof=1):.4f}", flush=True)
    return out


def _run_cross_domain_rest_doc(op_fitted: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    """Theo Task [32]: train tren v1_opspam train -> cham rieng phan restaurant + doctor (N=191) cua v1_deception val."""
    raw_dec_va, pre_dec_va, _ = load_v1_tier2_split("v1_deception", "val")
    non_op_rd = (raw_dec_va["opspam_review_id"].isna() & raw_dec_va["domain"].isin(["restaurant", "doctor"])).to_numpy()
    sub_df = pre_dec_va.loc[non_op_rd].copy().reset_index(drop=True)
    x_cd = sub_df["text_clean"]

    out: dict[str, Any] = {
        "protocol": "Train tren v1_opspam train (N=959) -> cham restaurant+doctor (N=191) cua v1_deception val; khong cham phan hotel.",
        "n_eval": int(len(sub_df)),
        "models": {},
    }
    for m_key, clf in op_fitted.items():
        p = _predict_gia_proba(clf, x_cd)
        pred_df = _attach_eval_cols(make_prediction_frame(sub_df, p), sub_df)
        ev_rd = _extract_metrics(evaluate(pred_df, pos_label="Gia", neg_label="That"))
        by_dom = _subgroup_breakdown(pred_df, "domain")
        out["models"][m_key] = {"combined_rest_doc_191": ev_rd, "by_domain": by_dom}
        if verbose:
            print(
                f"[T32 Cross-Domain Rest+Doc N=191] {m_key:22s}: F1={ev_rd['Macro-F1']:.4f} AUC={ev_rd['ROC-AUC']:.4f} FPR={ev_rd['FPR_to_oan']:.2%} | Rest={by_dom['restaurant']['Macro-F1']:.4f} Doc={by_dom['doctor']['Macro-F1']:.4f}",
                flush=True,
            )
    return out


def _save_outputs_and_charts(res_op: dict[str, Any], res_dec: dict[str, Any], ott4: dict[str, Any], cd: dict[str, Any]) -> list[Path]:
    keys = ["pp2a_hybrid_svc", "pp2b_hybrid_lgbm", "pp3_posatt_bilstm", "pp4_multiview_stacking", "pp5_aspect_cnn_lstm", "pp6_inductive_attr"]

    # Summary CSV (compatible with Task 32 v1 AND bi_metrics fallback schema)
    rows_val: list[dict[str, Any]] = []
    rows_boot: list[dict[str, Any]] = []
    for res in (res_op, res_dec):
        b = res["benchmark"]
        t14 = res["baseline_t14_text_val"]
        rows_val.append(
            {
                "benchmark": b,
                "model_key": "t14_tfidf_lr_ref",
                "model_label": "Task 14 Baseline: TF-IDF+LR(text_only)",
                "OOF_MacroF1": np.nan,
                "Val_MacroF1": t14["Macro-F1"],
                "Val_BalAcc": t14["Balanced Acc"],
                "Val_PR_AUC": t14["PR-AUC"],
                "Val_ROC_AUC": t14["ROC-AUC"],
                "Val_FPR": t14["FPR_to_oan"],
                "Val_ECE": t14["ECE"],
                "OOF_t_star": 0.50,
                "Val_F1_at_t_star": t14["Macro-F1"],
                "Val_FPR_at_t_star": t14["FPR_to_oan"],
                "n_trials": 0,
            }
        )
        for mk in keys:
            md = res["models"][mk]
            ts = md["oof_threshold_scan"]
            rows_val.append(
                {
                    "benchmark": b,
                    "model_key": mk,
                    "model_label": md["label"],
                    "OOF_MacroF1": md["oof"]["Macro-F1"],
                    "Val_MacroF1": md["val"]["Macro-F1"],
                    "Val_BalAcc": md["val"]["Balanced Acc"],
                    "Val_PR_AUC": md["val"]["PR-AUC"],
                    "Val_ROC_AUC": md["val"]["ROC-AUC"],
                    "Val_FPR": md["val"]["FPR_to_oan"],
                    "Val_ECE": md["val"]["ECE"],
                    "OOF_t_star": ts["t_star_oof"],
                    "Val_F1_at_t_star": ts["val_macro_f1_at_t_star"],
                    "Val_FPR_at_t_star": ts["val_fpr_at_t_star"],
                    "n_trials": md["n_trials"],
                }
            )
            cs = md["ci95_val_single"]
            cv = md["ci95_vs_t14"]
            rows_boot.append(
                {
                    "benchmark": b,
                    "model_key": mk,
                    "model_label": md["label"],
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
        if "cal_ref_pp2b_lgbm" in res:
            md = res["cal_ref_pp2b_lgbm"]
            ts = md["oof_threshold_scan"]
            rows_val.append(
                {
                    "benchmark": b,
                    "model_key": "pp2b_lgbm_cal",
                    "model_label": md["label"],
                    "OOF_MacroF1": md["oof"]["Macro-F1"],
                    "Val_MacroF1": md["val"]["Macro-F1"],
                    "Val_BalAcc": md["val"]["Balanced Acc"],
                    "Val_PR_AUC": md["val"]["PR-AUC"],
                    "Val_ROC_AUC": md["val"]["ROC-AUC"],
                    "Val_FPR": md["val"]["FPR_to_oan"],
                    "Val_ECE": md["val"]["ECE"],
                    "OOF_t_star": ts["t_star_oof"],
                    "Val_F1_at_t_star": ts["val_macro_f1_at_t_star"],
                    "Val_FPR_at_t_star": ts["val_fpr_at_t_star"],
                    "n_trials": 1,
                }
            )

    val_df_csv = pd.DataFrame(rows_val)
    val_df_csv.to_csv(OUT_DIR / "t32_v1_val_summary.csv", index=False)
    val_df_csv.to_csv(OUT_DIR / "t32_val_summary.csv", index=False)
    pd.DataFrame(rows_boot).to_csv(OUT_DIR / "t32_v1_bootstrap_vs_t14.csv", index=False)

    rows_cd = []
    for mk in keys:
        om = ott4["models"][mk]
        cm = cd["models"][mk]
        rows_cd.append(
            {
                "model_key": mk,
                "ott_4fold_mean_f1": om["mean_macro_f1"],
                "ott_4fold_std_f1": om["std_macro_f1"],
                "ott_4fold_min_f1": om["min_macro_f1"],
                "ott_4fold_max_f1": om["max_macro_f1"],
                "cd_rest_doc_191_f1": cm["combined_rest_doc_191"]["Macro-F1"],
                "cd_rest_doc_191_auc": cm["combined_rest_doc_191"]["ROC-AUC"],
                "cd_rest_doc_191_fpr": cm["combined_rest_doc_191"]["FPR_to_oan"],
                "cd_restaurant_80_f1": cm["by_domain"]["restaurant"]["Macro-F1"],
                "cd_doctor_111_f1": cm["by_domain"]["doctor"]["Macro-F1"],
            }
        )
    pd.DataFrame(rows_cd).to_csv(OUT_DIR / "t32_v1_ott4fold_and_cross_domain.csv", index=False)

    # Chart 1: Model Comparison (Val Macro-F1 & FPR across both benchmarks)
    short = ["T14 LR", "#2a\nSVC", "#2b\nLGBM", "#3\nPosAtt", "#4\nMultiView", "#5\nCNN-LSTM", "#6\nAttrAttn"]
    x = np.arange(len(short))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=140)
    op_f1 = [res_op["baseline_t14_text_val"]["Macro-F1"]] + [res_op["models"][k]["val"]["Macro-F1"] for k in keys]
    dec_f1 = [res_dec["baseline_t14_text_val"]["Macro-F1"]] + [res_dec["models"][k]["val"]["Macro-F1"] for k in keys]
    op_fpr = [res_op["baseline_t14_text_val"]["FPR_to_oan"] * 100] + [res_op["models"][k]["val"]["FPR_to_oan"] * 100 for k in keys]
    dec_fpr = [res_dec["baseline_t14_text_val"]["FPR_to_oan"] * 100] + [res_dec["models"][k]["val"]["FPR_to_oan"] * 100 for k in keys]

    b1 = axes[0].bar(x - w / 2, op_f1, width=w, color="#1E40AF", label="v1_opspam (N=319)")
    b2 = axes[0].bar(x + w / 2, dec_f1, width=w, color="#D97706", label="v1_deception (N=566)")
    axes[0].set_xticks(x, short)
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_ylabel("Macro-F1 (Val)")
    axes[0].set_title("Task 32 Optuna-Tuned ML/DL Macro-F1 vs Task 14 (text_only)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    axes[1].bar(x - w / 2, op_fpr, width=w, color="#1E40AF", label="v1_opspam FPR (%)")
    axes[1].bar(x + w / 2, dec_fpr, width=w, color="#D97706", label="v1_deception FPR (%)")
    axes[1].axhline(10.0, color="#DC2626", ls="--", lw=1.2, label="KPI-03 (<= 10%, alpha=0.10)")
    axes[1].set_xticks(x, short)
    axes[1].set_ylabel("FPR To oan (%)")
    axes[1].set_title("FPR To oan on Val (threshold=0.50)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    plt.tight_layout()
    fig1 = OUT_DIR / "t32_v1_model_comparison.png"
    fig.savefig(fig1, dpi=140)
    plt.close(fig)

    # Chart 2: Optuna 50-trial trajectories for #2a, #2b, #4, #6 on both benchmarks
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=140)
    specs_p = [
        ("pp2a_svc", "PP #2a Hybrid CalibLinearSVC (50 trials)"),
        ("pp2b_lgbm", "PP #2b Hybrid LightGBM (50 trials)"),
        ("pp4_stacking", "PP #4 Multi-View Stacking (50 trials)"),
        ("pp6_attr", "PP #6 Inductive Attr-Attn DL (50 trials)"),
    ]
    for ax, (suf, title) in zip(axes.ravel(), specs_p):
        for bench, col, lbl in [("v1_opspam", "#1E40AF", "v1_opspam"), ("v1_deception", "#D97706", "v1_deception")]:
            df_t = pd.read_csv(OUT_DIR / f"optuna_trials_v1_{bench}_{suf}.csv")
            best_so_far = df_t["macro_f1"].cummax()
            ax.plot(df_t["trial"], best_so_far, lw=2.0, color=col, label=f"{lbl} (best={df_t['macro_f1'].max():.4f})")
            ax.scatter(df_t["trial"], df_t["macro_f1"], s=14, alpha=0.35, color=col)
        ax.set_title(title)
        ax.set_xlabel("Optuna Trial (TPESampler seed=317)")
        ax.set_ylabel("Val Macro-F1")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig2 = OUT_DIR / "t32_v1_optuna_diagnostics.png"
    fig.savefig(fig2, dpi=140)
    plt.close(fig)
    return [fig1, fig2]


def run_task32_v1(write_log: bool = True, verbose: bool = True) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    res_op = _run_benchmark_t32("v1_opspam", "v1-opspam", ["entity", "y_t2", "polarity"], verbose=verbose)
    res_dec = _run_benchmark_t32("v1_deception", "v1-deception", ["domain", "y_t2", "polarity"], verbose=verbose)
    ott4 = _run_ott_4fold_tuned(res_op["_builders"], verbose=verbose)
    cd = _run_cross_domain_rest_doc(res_op["_fitted_models"], verbose=verbose)
    figs = _save_outputs_and_charts(res_op, res_dec, ott4, cd)

    for r in (res_op, res_dec):
        for k in list(r.keys()):
            if k.startswith("_"):
                del r[k]

    summary = {
        "seed": int(SEED),
        "v1_opspam": res_op,
        "v1_deception": res_dec,
        "ott_4fold_trainval_cv": ott4,
        "cross_domain_opspam_to_rest_doc": cd,
    }
    sum_path = OUT_DIR / "tier2_task32_v1_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    # Preserve any legacy keys in checkpoint_lock.json while adding v1 entries cleanly
    lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8")) if LOCK_PATH.exists() else {}
    for res in (res_op, res_dec):
        b = res["benchmark"]
        for mk, md in res["models"].items():
            lock_doc[f"t32_{b}_{mk}"] = {
                "tang": "T2",
                "benchmark": b,
                "method": mk,
                "feature_mode": "text_only",
                "seed": int(SEED),
                "checkpoint_file": md["checkpoint_file"],
                "checkpoint_sha256": md["checkpoint_sha256"],
                "oof_MacroF1": round(float(md["oof"]["Macro-F1"]), 6),
                "val_MacroF1": round(float(md["val"]["Macro-F1"]), 6),
                "val_PR_AUC": round(float(md["val"]["PR-AUC"]), 6),
                "val_FPR": round(float(md["val"]["FPR_to_oan"]), 6),
            }
        if "cal_ref_pp2b_lgbm" in res:
            md = res["cal_ref_pp2b_lgbm"]
            lock_doc[f"t32_{b}_pp2b_lgbm_cal"] = {
                "tang": "T2",
                "benchmark": b,
                "method": "pp2b_lgbm_cal",
                "feature_mode": "text_only",
                "seed": int(SEED),
                "checkpoint_file": md["checkpoint_file"],
                "checkpoint_sha256": md["checkpoint_sha256"],
                "oof_MacroF1": round(float(md["oof"]["Macro-F1"]), 6),
                "val_MacroF1": round(float(md["val"]["Macro-F1"]), 6),
                "val_PR_AUC": round(float(md["val"]["PR-AUC"]), 6),
                "val_FPR": round(float(md["val"]["FPR_to_oan"]), 6),
            }
    LOCK_PATH.write_text(json.dumps(lock_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if write_log:
        art_str = "; ".join([sum_path.relative_to(RESULTS.parent).as_posix(), *[f.relative_to(RESULTS.parent).as_posix() for f in figs]])
        for res in (res_op, res_dec):
            b = res["benchmark"]
            pb = res["phien_ban_du_lieu"]
            all_items = list(res["models"].items())
            if "cal_ref_pp2b_lgbm" in res:
                all_items.append(("pp2b_lgbm_cal", res["cal_ref_pp2b_lgbm"]))
            for mk, md in all_items:
                hp = {"feature_mode": "text_only", "n_trials": md["n_trials"], **md["best_params"]}
                for split_k, h_sha, n_cnt in [("oof", res["train_sha256"], res["n_train"]), ("val", res["val_sha256"], res["n_val"])]:
                    mm = md[split_k]
                    ts = md["oof_threshold_scan"]
                    log_run(
                        run_id=f"T32_{b}_{mk}_{split_k}",
                        nguoi="Khanh",
                        buoc="32",
                        tang="T2",
                        mo_hinh=md["label"],
                        phien_ban_du_lieu=pb,
                        hash_du_lieu=h_sha,
                        tap_danh_gia=split_k,
                        macro_f1=mm["Macro-F1"],
                        f1_tung_lop={"Gia": mm["F1_Gia"], "That": mm["F1_That"]},
                        notebook=NB_PATH,
                        duong_dan_artifact=art_str,
                        sieu_tham_so=hp,
                        seed=SEED,
                        checkpoint_sha256=md["checkpoint_sha256"],
                        ghi_chu=f"N={n_cnt}; FPR={mm['FPR_to_oan']:.4f}; PR_AUC={mm['PR-AUC']:.4f}; ECE={mm['ECE']:.4f}; dT14={md['ci95_vs_t14']['diff']:+.4f}; t*={ts['t_star_oof']:.2f}->F1={ts['val_macro_f1_at_t_star']:.4f}",
                        upsert=True,
                    )
    return summary


if __name__ == "__main__":
    run_task32_v1(write_log=True, verbose=True)
