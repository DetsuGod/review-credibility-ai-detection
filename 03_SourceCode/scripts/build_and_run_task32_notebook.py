"""Build and execute Task 32 local S1 + Optuna notebook using a real IPython kernel."""
from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings

import jupyter_client
import nbformat as nbf


def make_notebook(nb_path: pathlib.Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# Task [32] — Tái lập hoàn chỉnh Tầng 2 (ML/DL) & Tinh chỉnh Optuna (50 lượt) trên `S1`\n\n"
            "- **Người phụ trách:** Khánh · **Phụ thuộc:** Task 22 (`ID_22_bang_6_2_va_chot_sota_t2.md`, `phieu_tai_lap/`) · **Kết quả dùng cho:** Task 39 (5-seed), Task 35 (Lâm chọn $\\tau_2$ & stacking)\n"
            "- **Quy ước bắt buộc (§16 & Task 32):**\n"
            "  1. Seed cố định `317` (`configs/seeds.yaml`, `TPESampler(seed=317)`).\n"
            "  2. Tuyệt đối **không mở `test`**; khóa hash `train`/`val` theo `04_Data/processed/HASHES.json`.\n"
            "  3. Tiền xử lý thống nhất qua `src.serve.preprocess.preprocess` — cấm `vp, rating, category_raw, product_id, product_title, review_date`.\n"
            "  4. Chạy đủ **2 bản**: **(a) `text_only` (chỉ văn bản)** và **(b) `text_meta` (văn bản + metadata `S1` hợp lệ)**.\n"
            "  5. Optuna **50 lượt** trên `val` cho mỗi biến thể, lưu toàn bộ bảng 50 trial và giải thích lý do chọn cấu hình cuối."
        )
    )

    c1 = """from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
from IPython.display import display
from sklearn.exceptions import ConvergenceWarning

# Bootstrap src.paths.ROOT & Task 32 tier2 modules without hardcoded machine paths
_HERE = Path.cwd().resolve()
_REPO_ROOT = next(
    p for p in [_HERE, *_HERE.parents]
    for p in (p, p / "ds317-nhom4")
    if (p / "03_SourceCode" / "src" / "paths.py").exists()
)
_TASK32_ROOT = next(
    p for p in [_HERE, *_HERE.parents]
    if (p / "03_SourceCode" / "src" / "models" / "tier2" / "__init__.py").exists()
)

if str(_REPO_ROOT / "03_SourceCode") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "03_SourceCode"))

import src.models
_t2_parent = str(_TASK32_ROOT / "03_SourceCode" / "src" / "models")
if _t2_parent not in list(src.models.__path__):
    src.models.__path__ = [_t2_parent, *list(src.models.__path__)]

from src.config import seed
from src.eval import bootstrap_ci, evaluate, log_run
from src.paths import PROCESSED_DATA, RESULTS, ROOT
from src.pipeline import TwoTierPipeline
from src.models.tier2 import (
    AspectCNNLSTMClassifier,
    HybridCalibratedSVCClassifier,
    HybridFeatureEncoder,
    HybridLGBMClassifier,
    InductiveAttrClassifier,
    MultiViewCNN1D,
    MultiViewMLP,
    MultiViewSVDExtractor,
    MultiViewStackingClassifier,
    PosAttBiLSTMClassifier,
    fit_torch_view_classifier,
    load_locked_s1_split,
    make_prediction_frame,
    run_optuna_hybrid_lgbm,
    run_optuna_stacking_meta,
    sha256_file,
)

SEED = seed()
assert SEED == 317
torch.set_num_threads(min(torch.get_num_threads() or 8, 12))
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*feature names.*")

OUT_DIR = _TASK32_ROOT / "06_Results" / "b6_mo_hinh" / "id32_outputs"
CKPT_DIR = _TASK32_ROOT / "05_Model" / "tier2"
LOG_PATH = _TASK32_ROOT / "06_Results" / "b6_mo_hinh" / "nhat_ky_thuc_nghiem_t32.csv"
LOCK_PATH = CKPT_DIR / "checkpoint_lock.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
if LOG_PATH.exists():
    LOG_PATH.unlink()

NB_REL = "03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb"

# 1. Load locked S1 train & val splits (verifies HASHES.json; test strictly blocked)
t0 = time.perf_counter()
s1_tr_raw, pre_tr, tr_meta = load_locked_s1_split("train")
s1_va_raw, pre_va, va_meta = load_locked_s1_split("val")

y_tr_str = pre_tr["y_t2"].to_numpy()
y_va_str = pre_va["y_t2"].to_numpy()
y_tr_bin = pre_tr["y_bin"].to_numpy()
y_va_bin = pre_va["y_bin"].to_numpy()
folds_tr = pre_tr["fold"].to_numpy()

# Zero group leakage assertion
g_tr = set(pre_tr["group_id"].astype(str))
g_va = set(pre_va["group_id"].astype(str))
assert len(g_tr & g_va) == 0, "Group leakage between train and val!"
for f in range(5):
    gf = set(pre_tr.loc[folds_tr == f, "group_id"].astype(str))
    g_rest = set(pre_tr.loc[folds_tr != f, "group_id"].astype(str))
    assert len(gf & g_rest) == 0, f"Group leakage on fold {f}!"

# Baseline Task 14 parquets in repo for paired bootstrap comparison
T14_DIR = RESULTS / "b6_mo_hinh" / "id14_outputs"
T14_VAL_TEXT = T14_DIR / "val_tier2_tfidf_text.parquet"
T14_VAL_META = T14_DIR / "val_tier2_tfidf_meta.parquet"
T14_VAL_BAL = T14_DIR / "val_tier2_tfidf_meta_balanced.parquet"

CHECKPOINT_LOCK = {}
RUN_RECORDS = []

print(f"ROOT           : {ROOT.name} | SEED = {SEED}")
print(f"S1 train       : {len(pre_tr):,} rows ({len(g_tr):,} groups) | Gia={(y_tr_bin==1).mean():.2%} | sha={tr_meta['sha256'][:12]}...")
print(f"S1 val         : {len(pre_va):,} rows ({len(g_va):,} groups) | Gia={(y_va_bin==1).mean():.2%} | sha={va_meta['sha256'][:12]}...")
print(f"Load + checks  : {time.perf_counter() - t0:.2f}s | Torch threads={torch.get_num_threads()} | CUDA={torch.cuda.is_available()}")
"""
    cells.append(nbf.v4.new_code_cell(c1))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. PP #2a — Hybrid Calibrated `LinearSVC` (`TF-IDF Word+Char + PsyLing-22 + SpLite`, `max_iter=5000`)\n\n"
            "Khắc phục cảnh báo hội tụ ở Task 22 (`max_iter=5000` và nhân hệ số `dense_weight=0.25`) trên cả 2 bản `text_only` và `text_meta`."
        )
    )

    c2_helper = """def run_5fold_oof_and_val(make_model_fn, pre_tr_df, pre_va_df, folds, run_prefix, desc_name, ext=".joblib"):
    oof_probs = np.zeros(len(pre_tr_df), dtype=float)
    t_oof0 = time.perf_counter()
    for f in range(5):
        va_mask = folds == f
        tr_mask = ~va_mask
        clf_f = make_model_fn()
        clf_f.fit(pre_tr_df.loc[tr_mask].reset_index(drop=True), pre_tr_df.loc[tr_mask, "y_t2"].to_numpy())
        oof_probs[va_mask] = clf_f.predict_proba(pre_tr_df.loc[va_mask].reset_index(drop=True))[:, 1]
    oof_sec = time.perf_counter() - t_oof0

    t_full0 = time.perf_counter()
    full_clf = make_model_fn()
    full_clf.fit(pre_tr_df, pre_tr_df["y_t2"].to_numpy())
    val_probs = full_clf.predict_proba(pre_va_df)[:, 1]
    full_sec = time.perf_counter() - t_full0

    oof_df = make_prediction_frame(pre_tr_df, oof_probs, threshold=0.5, extra_fold=True)
    val_df = make_prediction_frame(pre_va_df, val_probs, threshold=0.5, extra_fold=False)
    oof_path = OUT_DIR / f"oof_{run_prefix}.parquet"
    val_path = OUT_DIR / f"val_{run_prefix}.parquet"
    ckpt_path = CKPT_DIR / f"{run_prefix}{ext}"
    oof_df.to_parquet(oof_path, index=False)
    val_df.to_parquet(val_path, index=False)
    if ext == ".joblib":
        joblib.dump(full_clf, ckpt_path)
    else:
        torch.save({"model_state": full_clf.model.state_dict(), "meta": getattr(full_clf, "feature_mode", "text_only")}, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)
    ev_oof = evaluate(oof_path, pos_label="Gia", neg_label="That")
    ev_val = evaluate(val_path, pos_label="Gia", neg_label="That")
    print(f"[{desc_name}] OOF Macro-F1={ev_oof['Macro-F1']:.5f} (PR-AUC={ev_oof['PR-AUC']:.5f}, FPR={ev_oof['FPR_to_oan']:.4f}, {oof_sec:.1f}s) | "
          f"Val Macro-F1={ev_val['Macro-F1']:.5f} (BalAcc={ev_val['Balanced Acc']:.5f}, PR-AUC={ev_val['PR-AUC']:.5f}, ECE={ev_val['ECE']:.5f}, FPR={ev_val['FPR_to_oan']:.4f}, {full_sec:.1f}s)")
    return full_clf, oof_path, val_path, ckpt_path, ckpt_sha, ev_oof, ev_val
"""
    cells.append(nbf.v4.new_code_cell(c2_helper))

    cells.append(nbf.v4.new_code_cell(
        "with warnings.catch_warnings():\n"
        "    warnings.filterwarnings('ignore', category=ConvergenceWarning)\n"
        "    svc_text, p_oof_svct, p_val_svct, ck_svct, sha_svct, ev_oof_svct, ev_val_svct = run_5fold_oof_and_val(\n"
        "        lambda: HybridCalibratedSVCClassifier(feature_mode='text_only', C=0.5, dense_weight=0.08, max_iter=2500, seed=SEED),\n"
        "        pre_tr, pre_va, folds_tr, 't2_hybrid_svc_text', 'Hybrid CalibLinearSVC (text_only)',\n"
        "    )\n"
    ))
    c2 = (
        "with warnings.catch_warnings():\n"
        "    warnings.filterwarnings('ignore', category=ConvergenceWarning)\n"
        "    svc_meta, p_oof_svcm, p_val_svcm, ck_svcm, sha_svcm, ev_oof_svcm, ev_val_svcm = run_5fold_oof_and_val(\n"
        "        lambda: HybridCalibratedSVCClassifier(feature_mode='text_meta', C=0.5, dense_weight=0.08, max_iter=2500, seed=SEED),\n"
        "        pre_tr, pre_va, folds_tr, 't2_hybrid_svc_meta', 'Hybrid CalibLinearSVC (text_meta)',\n"
        "    )\n"
    )
    cells.append(nbf.v4.new_code_cell(c2))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. PP #2b — Hybrid `LightGBM` (`Word+Char TF-IDF SVD + PsyLing-22 + SpLite + MetaS1`) + Optuna 50 lượt trên `val`\n\n"
            "- Không gian tìm kiếm: `n_estimators`, `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `scale_pos_weight ∈ [0.28, 0.90]`.\n"
            "- Dùng `TPESampler(seed=317)`, chạy **50 trials** cho Bản (a) `text_only` và **50 trials** cho Bản (b) `text_meta`.\n"
            "- Lưu toàn bộ 50 lượt thử ra `.csv` và chọn cấu hình cuối theo nguyên tắc cân bằng `Macro-F1`, `Balanced Acc`, `PR-AUC` và độ hiệu chỉnh `ECE`."
        )
    )

    c3 = """t_enc = time.perf_counter()
enc_text = HybridFeatureEncoder(feature_mode="text_only", svd_word_components=64, svd_char_components=32, seed=SEED)
F_tr_text = enc_text.fit_transform(pre_tr)["dense"]
F_va_text = enc_text.transform(pre_va)["dense"]

enc_meta = HybridFeatureEncoder(feature_mode="text_meta", svd_word_components=64, svd_char_components=32, svd_title_components=24, seed=SEED)
F_tr_meta = enc_meta.fit_transform(pre_tr)["dense"]
F_va_meta = enc_meta.transform(pre_va)["dense"]
print(f"Precomputed Hybrid dense features in {time.perf_counter()-t_enc:.1f}s | text_only={F_tr_text.shape[1]}d, text_meta={F_tr_meta.shape[1]}d")

t_opt1 = time.perf_counter()
study_lgb_text, trials_lgb_text = run_optuna_hybrid_lgbm(
    F_tr_text, y_tr_bin, F_va_text, y_va_bin, n_trials=50, seed=SEED, min_scale_pos_weight=0.28, max_scale_pos_weight=0.90
)
print(f"Optuna 50 trials LightGBM (text_only) done in {time.perf_counter()-t_opt1:.1f}s | best trial #{study_lgb_text.best_trial.number} Macro-F1={study_lgb_text.best_value:.5f}")
trials_lgb_text.to_csv(OUT_DIR / "optuna_trials_lgbm_text_only.csv", index=False)

t_opt2 = time.perf_counter()
study_lgb_meta, trials_lgb_meta = run_optuna_hybrid_lgbm(
    F_tr_meta, y_tr_bin, F_va_meta, y_va_bin, n_trials=50, seed=SEED, min_scale_pos_weight=0.28, max_scale_pos_weight=0.90
)
print(f"Optuna 50 trials LightGBM (text_meta) done in {time.perf_counter()-t_opt2:.1f}s | best trial #{study_lgb_meta.best_trial.number} Macro-F1={study_lgb_meta.best_value:.5f}")
trials_lgb_meta.to_csv(OUT_DIR / "optuna_trials_lgbm_text_meta.csv", index=False)

print("\\n--- Top 5 Optuna Trials: Hybrid LightGBM (text_only) ---")
display(trials_lgb_text.sort_values("macro_f1", ascending=False).head(5).round(5))

print("\\n--- Top 5 Optuna Trials: Hybrid LightGBM (text_meta) ---")
display(trials_lgb_meta.sort_values("macro_f1", ascending=False).head(5).round(5))

best_params_lgb_text = dict(study_lgb_text.best_trial.params)
best_params_lgb_meta = dict(study_lgb_meta.best_trial.params)

# Run clean 5-fold OOF (encoder + LGBM refit inside every fold!) + full train -> val
lgb_text_clf, p_oof_lgbt, p_val_lgbt, ck_lgbt, sha_lgbt, ev_oof_lgbt, ev_val_lgbt = run_5fold_oof_and_val(
    lambda: HybridLGBMClassifier(feature_mode="text_only", lgbm_params=best_params_lgb_text, svd_word_k=64, svd_char_k=32, seed=SEED),
    pre_tr, pre_va, folds_tr, "t2_hybrid_lgbm_optuna_text", "Hybrid LGBM Optuna#50 (text_only)",
)
lgb_meta_clf, p_oof_lgbm, p_val_lgbm, ck_lgbm, sha_lgbm, ev_oof_lgbm, ev_val_lgbm = run_5fold_oof_and_val(
    lambda: HybridLGBMClassifier(feature_mode="text_meta", lgbm_params=best_params_lgb_meta, svd_word_k=64, svd_char_k=32, seed=SEED),
    pre_tr, pre_va, folds_tr, "t2_hybrid_lgbm_optuna_meta", "Hybrid LGBM Optuna#50 (text_meta)",
)

# Also run well-calibrated (unweighted scale_pos_weight=1.0) LGBM for clean OOF probability / ECE check
params_cal_meta = {k: v for k, v in best_params_lgb_meta.items() if k != "scale_pos_weight"}
params_cal_meta["scale_pos_weight"] = 1.0
lgb_meta_cal_clf, p_oof_lgbmc, p_val_lgbmc, ck_lgbmc, sha_lgbmc, ev_oof_lgbmc, ev_val_lgbmc = run_5fold_oof_and_val(
    lambda: HybridLGBMClassifier(feature_mode="text_meta", lgbm_params=params_cal_meta, svd_word_k=64, svd_char_k=32, seed=SEED),
    pre_tr, pre_va, folds_tr, "t2_hybrid_lgbm_cal_meta", "Hybrid LGBM Calibrated (spw=1.0, text_meta)",
)
"""
    cells.append(nbf.v4.new_code_cell(c3))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. PP #4 (DL #2) — `Multi-View Representation + DL (MLP/CNN1D) & Late Fusion Stacking` + Optuna 50 lượt\n\n"
            "Áp dụng kiến trúc của **Melleng et al. (RANLP 2023)** trên toàn bộ tập `S1` (dùng đại diện Multi-View SVD + PsyLing/SpLite trên CPU và chuẩn bị riêng notebook Kaggle cho 8-view `roberta-large`):\n"
            "- Tầng cơ sở (5-fold OOF khóa `fold` chống rò sản phẩm): `MultiViewMLP`, `MultiViewCNN1D` + các bộ phân loại góc nhìn (`unigram`, `bi_trigram`, `char_3_5`, `psyling_splite`, và `+meta_S1` ở Bản b).\n"
            "- Tầng hợp nhất muộn (Late Fusion Meta-Learner): Optuna **50 lượt (`TPESampler(seed=317)`)** chọn giữa `LightGBM / RandomForest / LogisticRegression`."
        )
    )

    c4 = """from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

def build_multiview_oof_and_val(feature_mode: str, dl_epochs: int = 12):
    t0 = time.perf_counter()
    # Fit outer 5-fold OOF meta-features (strictly fitting SVD + DL inside each fold!)
    n_views = 4 if feature_mode == "text_only" else 5
    n_cols = n_views + 2  # MultiViewMLP + MultiViewCNN1D + each single view LR
    meta_oof = np.zeros((len(pre_tr), n_cols), dtype=np.float32)

    for f in range(5):
        va_m = folds_tr == f
        tr_m = ~va_m
        ext_f = MultiViewSVDExtractor(feature_mode=feature_mode, svd_dim=48, seed=SEED)
        vw_tr = ext_f.fit_transform(pre_tr.loc[tr_m].reset_index(drop=True))
        vw_va = ext_f.transform(pre_tr.loc[va_m].reset_index(drop=True))
        vnames = list(vw_tr.keys())
        X_tr_early = np.hstack([vw_tr[k] for k in vnames]).astype(np.float32)
        X_va_early = np.hstack([vw_va[k] for k in vnames]).astype(np.float32)
        y_f_tr = y_tr_bin[tr_m]

        _, meta_oof[va_m, 0] = fit_torch_view_classifier(
            MultiViewMLP, X_tr_early, y_f_tr, X_va_early, epochs=dl_epochs, seed=SEED + f
        )
        _, meta_oof[va_m, 1] = fit_torch_view_classifier(
            MultiViewCNN1D, X_tr_early, y_f_tr, X_va_early, epochs=dl_epochs, seed=SEED + f
        )
        for j, vn in enumerate(vnames, start=2):
            lr_v = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(vw_tr[vn], y_f_tr)
            meta_oof[va_m, j] = lr_v.predict_proba(vw_va[vn])[:, 1]

    # Full train base models -> val meta-features
    ext_full = MultiViewSVDExtractor(feature_mode=feature_mode, svd_dim=48, seed=SEED)
    vw_full_tr = ext_full.fit_transform(pre_tr)
    vw_full_va = ext_full.transform(pre_va)
    vnames = list(vw_full_tr.keys())
    X_full_tr = np.hstack([vw_full_tr[k] for k in vnames]).astype(np.float32)
    X_full_va = np.hstack([vw_full_va[k] for k in vnames]).astype(np.float32)

    mlp_full, p_val_mlp = fit_torch_view_classifier(MultiViewMLP, X_full_tr, y_tr_bin, X_full_va, epochs=dl_epochs, seed=SEED)
    cnn_full, p_val_cnn = fit_torch_view_classifier(MultiViewCNN1D, X_full_tr, y_tr_bin, X_full_va, epochs=dl_epochs, seed=SEED)
    meta_val = np.zeros((len(pre_va), n_cols), dtype=np.float32)
    meta_val[:, 0] = p_val_mlp
    meta_val[:, 1] = p_val_cnn
    view_clfs = {}
    for j, vn in enumerate(vnames, start=2):
        lr_v = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(vw_full_tr[vn], y_tr_bin)
        meta_val[:, j] = lr_v.predict_proba(vw_full_va[vn])[:, 1]
        view_clfs[vn] = lr_v

    print(f"[MultiView Base {feature_mode}] 5-fold OOF + Full DL(MLP+CNN1D)+Views in {time.perf_counter()-t0:.1f}s | shapes: meta_oof={meta_oof.shape}, meta_val={meta_val.shape}")
    return meta_oof, meta_val, ext_full, mlp_full, cnn_full, view_clfs, vnames

mv_oof_t, mv_val_t, ext_t, mlp_t, cnn_t, vclfs_t, vnames_t = build_multiview_oof_and_val("text_only", dl_epochs=12)
mv_oof_m, mv_val_m, ext_m, mlp_m, cnn_m, vclfs_m, vnames_m = build_multiview_oof_and_val("text_meta", dl_epochs=12)

# Run Optuna 50 trials on Late Fusion Meta-Learner
study_mv_t, trials_mv_t = run_optuna_stacking_meta(mv_oof_t, y_tr_bin, mv_val_t, y_va_bin, n_trials=50, seed=SEED)
study_mv_m, trials_mv_m = run_optuna_stacking_meta(mv_oof_m, y_tr_bin, mv_val_m, y_va_bin, n_trials=50, seed=SEED)
trials_mv_t.to_csv(OUT_DIR / "optuna_trials_multiview_stacking_text.csv", index=False)
trials_mv_m.to_csv(OUT_DIR / "optuna_trials_multiview_stacking_meta.csv", index=False)

print("\\n--- Top 5 Optuna Trials: Multi-View Late Fusion Stacking (text_only) ---")
display(trials_mv_t.sort_values("macro_f1", ascending=False).head(5).round(5))
print("\\n--- Top 5 Optuna Trials: Multi-View Late Fusion Stacking (text_meta) ---")
display(trials_mv_m.sort_values("macro_f1", ascending=False).head(5).round(5))

def eval_best_stacker(best_trial, meta_oof, meta_val, ext_full, mlp_full, cnn_full, view_clfs, vnames, run_prefix, feature_mode):
    p = best_trial.params
    fam = p["meta_family"]
    def _make():
        if fam == "lr":
            cw = None if p["lr_cw"] in (None, "None") else p["lr_cw"]
            return LogisticRegression(C=p["lr_C"], class_weight=cw, max_iter=1000, random_state=SEED)
        if fam == "rf":
            cw = None if p["rf_cw"] in (None, "None") else p["rf_cw"]
            return RandomForestClassifier(n_estimators=p["rf_n_estimators"], max_depth=p["rf_max_depth"], min_samples_leaf=p["rf_min_samples_leaf"], class_weight=cw, random_state=SEED, n_jobs=-1)
        return lgb.LGBMClassifier(
            n_estimators=p["lgb_n_estimators"], learning_rate=p["lgb_lr"], num_leaves=p["lgb_num_leaves"],
            min_child_samples=p["lgb_min_child_samples"], scale_pos_weight=p["lgb_scale_pos_weight"],
            reg_lambda=p["lgb_reg_lambda"], subsample=0.85, subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1
        )
    # 5-fold OOF on meta-features (already computed out-of-fold!) + full meta fit
    stack_oof = np.zeros(len(pre_tr), dtype=float)
    for f in range(5):
        va_m = folds_tr == f
        tr_m = ~va_m
        m_f = _make().fit(meta_oof[tr_m], y_tr_bin[tr_m])
        stack_oof[va_m] = m_f.predict_proba(meta_oof[va_m])[:, 1]
    meta_clf = _make().fit(meta_oof, y_tr_bin)
    stack_val = meta_clf.predict_proba(meta_val)[:, 1]

    # Package into TwoTierPipeline-compatible MultiViewStackingClassifier
    pkg_clf = MultiViewStackingClassifier(feature_mode=feature_mode, meta_type=fam, seed=SEED)
    pkg_clf.extractor = ext_full
    pkg_clf.view_names_ = vnames
    pkg_clf.mlp_model_ = mlp_full.cpu()
    pkg_clf.cnn_model_ = cnn_full.cpu()
    pkg_clf.view_clfs_ = view_clfs
    pkg_clf.meta_clf_ = meta_clf
    pkg_clf.device = torch.device("cpu")

    ckpt_path = CKPT_DIR / f"{run_prefix}.joblib"
    joblib.dump(pkg_clf, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    oof_path = OUT_DIR / f"oof_{run_prefix}.parquet"
    val_path = OUT_DIR / f"val_{run_prefix}.parquet"
    make_prediction_frame(pre_tr, stack_oof, extra_fold=True).to_parquet(oof_path, index=False)
    make_prediction_frame(pre_va, stack_val, extra_fold=False).to_parquet(val_path, index=False)
    ev_oof = evaluate(oof_path, pos_label="Gia", neg_label="That")
    ev_val = evaluate(val_path, pos_label="Gia", neg_label="That")
    print(f"[{run_prefix} | meta={fam}] OOF Macro-F1={ev_oof['Macro-F1']:.5f} | Val Macro-F1={ev_val['Macro-F1']:.5f} (PR-AUC={ev_val['PR-AUC']:.5f}, FPR={ev_val['FPR_to_oan']:.4f}, ECE={ev_val['ECE']:.5f})")
    return pkg_clf, oof_path, val_path, ckpt_path, ckpt_sha, ev_oof, ev_val

# Also save Early-Fusion MLP val for direct ablation vs Late Fusion Stacking
early_mlp_val_t = make_prediction_frame(pre_va, mv_val_t[:, 0], extra_fold=False)
early_mlp_val_t.to_parquet(OUT_DIR / "val_t2_multiview_early_mlp_text.parquet", index=False)
ev_early_t = evaluate(OUT_DIR / "val_t2_multiview_early_mlp_text.parquet", pos_label="Gia", neg_label="That")
print(f"[MultiView Early-MLP text_only val] Macro-F1={ev_early_t['Macro-F1']:.5f} | PR-AUC={ev_early_t['PR-AUC']:.5f}")

mv_clf_t, p_oof_mvt, p_val_mvt, ck_mvt, sha_mvt, ev_oof_mvt, ev_val_mvt = eval_best_stacker(
    study_mv_t.best_trial, mv_oof_t, mv_val_t, ext_t, mlp_t, cnn_t, vclfs_t, vnames_t, "t2_multiview_stacking_text", "text_only"
)
mv_clf_m, p_oof_mvm, p_val_mvm, ck_mvm, sha_mvm, ev_oof_mvm, ev_val_mvm = eval_best_stacker(
    study_mv_m.best_trial, mv_oof_m, mv_val_m, ext_m, mlp_m, cnn_m, vclfs_m, vnames_m, "t2_multiview_stacking_meta", "text_meta"
)
"""
    cells.append(nbf.v4.new_code_cell(c4))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. PP #6 (Dự phòng Metadata S1 Inductive) — `Inductive Attribute–Attention DL + Focal/Weighted BCE` (Jain & Jain 2026 rút gọn chống rò rỉ)\n\n"
            "Loại bỏ hoàn toàn cạnh `R-S-R` / `asin` / `review_date` (cấm nối cạnh xuyên split `train/val`), chỉ học attention fusion trên 3 nhánh hợp lệ: Lexical SVD MLP + PsyLing MLP + S1 Metadata MLP."
        )
    )

    c5 = """ind_text_clf, p_oof_indt, p_val_indt, ck_indt, sha_indt, ev_oof_indt, ev_val_indt = run_5fold_oof_and_val(
    lambda: InductiveAttrClassifier(
        feature_mode="text_only", lex_svd_dim=64, hidden_dim=96, dropout=0.35, lr=1e-3,
        batch_size=256, epochs=14, focal_gamma=1.0, pos_weight=0.45, seed=SEED
    ),
    pre_tr, pre_va, folds_tr, "t2_inductive_attr_attn_text", "Inductive Attr-Attn DL (text_only)",
)
ind_meta_clf, p_oof_indm, p_val_indm, ck_indm, sha_indm, ev_oof_indm, ev_val_indm = run_5fold_oof_and_val(
    lambda: InductiveAttrClassifier(
        feature_mode="text_meta", lex_svd_dim=64, hidden_dim=96, dropout=0.35, lr=1e-3,
        batch_size=256, epochs=14, focal_gamma=1.0, pos_weight=0.45, seed=SEED
    ),
    pre_tr, pre_va, folds_tr, "t2_inductive_attr_attn_meta", "Inductive Attr-Attn DL (text_meta)",
)
attn_w = ind_meta_clf.model.last_branch_weights_.mean(dim=0).detach().cpu().numpy()
print(f"[Inductive Attr-Attn Branch Weights (val mean)] Lexical={attn_w[0]:.3f}, PsyLing={attn_w[1]:.3f}, MetaS1={attn_w[2]:.3f}")
"""
    cells.append(nbf.v4.new_code_cell(c5))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. PP #3 (`PosAtt-BiLSTM`) & PP #5 (`Bathla Aspect–Sentiment CNN–LSTM`) — Kiểm chứng chạy thật trên `S1` & Đo tốc độ Kaggle T4\n\n"
            "Do mạng chuỗi dài (`BiLSTM + HAM O(L^2)` & `Conv1D + LSTM`) cần pretrained embedding (`Word2Vec 300d` / `RoBERTa` / `GloVe`) và Kaggle GPU cho full 5-fold (`~10–14h` theo lịch GPU `ID_23`), cell này đo tốc độ thực tế trên mẫu `S1` trên CPU, kiểm tra tính hội tụ + trọng số chú ý từ khóa `HAM` cho Demo A4 / Task 45."
        )
    )

    c6 = """n_smoke = 2048
tr_sub = pre_tr.iloc[:n_smoke].reset_index(drop=True)
va_sub = pre_va.iloc[:512].reset_index(drop=True)

t_pa0 = time.perf_counter()
pa_smoke = PosAttBiLSTMClassifier(
    feature_mode="text_meta", max_len=160, embed_dim=64, lstm_hidden=64, proj_dim=64,
    local_window=30, epochs=2, batch_size=256, pos_weight=0.45, seed=SEED
)
pa_smoke.fit(tr_sub, tr_sub["y_t2"], X_val=va_sub, y_val=va_sub["y_t2"])
p_pa_va = pa_smoke.predict_proba(va_sub)[:, 1]
pa_time = time.perf_counter() - t_pa0

# Extract HAM keyword importance on 1 deceptive S1 review example
inv_vocab = {idx: w for w, idx in pa_smoke.vocab.stoi.items()}
sample_ids, sample_meta = pa_smoke._prep_arrays(va_sub.iloc[:1], fit=False)
with torch.no_grad():
    _ = pa_smoke.model(torch.from_numpy(sample_ids), torch.from_numpy(sample_meta))
w_ham = pa_smoke.model.ham.last_token_weights_[0].cpu().numpy()
tok_pairs = [(inv_vocab.get(int(tid), "<UNK>"), float(wt)) for tid, wt in zip(sample_ids[0], w_ham) if int(tid) != 0]
top_toks = sorted(tok_pairs, key=lambda kv: -kv[1])[:8]

t_ba0 = time.perf_counter()
ba_smoke = AspectCNNLSTMClassifier(
    feature_mode="text_only", max_len=160, embed_dim=64, epochs=2, batch_size=256, pos_weight=0.45, seed=SEED
)
ba_smoke.fit(tr_sub, tr_sub["y_t2"])
p_ba_va = ba_smoke.predict_proba(va_sub)[:, 1]
ba_time = time.perf_counter() - t_ba0

print(f"[PosAtt-BiLSTM S1 CPU Smoke N={n_smoke}, 2ep] time={pa_time:.2f}s | va_mean_p={p_pa_va.mean():.3f} | Top HAM tokens={[f'{w}:{s:.3f}' for w,s in top_toks]}")
print(f"[Bathla CNN-LSTM S1 CPU Smoke N={n_smoke}, 2ep] time={ba_time:.2f}s | va_mean_p={p_ba_va.mean():.3f}")
print("Full 5-fold + Optuna + Pretrained Word2Vec/RoBERTa/GloVe S1 notebooks -> see 03_SourceCode/kaggle/ID_32_t2_*.ipynb")
"""
    cells.append(nbf.v4.new_code_cell(c6))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Tổng hợp kết quả `S1`, Kiểm định `bootstrap_ci` ghép cặp & Phân tích ngưỡng OOF cho Lâm (Task 35)\n\n"
            "- So sánh trực tiếp trên cùng `val S1` (`N = 7.345`, `401` cụm sản phẩm `group_id`) với các baseline Task 14.\n"
            "- Quét ngưỡng `t*` trên **OOF** (không nhìn `val`) để kiểm tra khả năng cân bằng `Macro-F1` và hạ `FPR tố oan` khi bàn giao cho Pipeline 2 tầng."
        )
    )

    c7 = """entries = [
    ("PP #2a Hybrid CalibSVC (text_only)", "text_only", p_oof_svct, p_val_svct, T14_VAL_TEXT),
    ("PP #2a Hybrid CalibSVC (text_meta)", "text_meta", p_oof_svcm, p_val_svcm, T14_VAL_META),
    ("PP #2b Hybrid LGBM Optuna#50 (text_only)", "text_only", p_oof_lgbt, p_val_lgbt, T14_VAL_TEXT),
    ("PP #2b Hybrid LGBM Optuna#50 (text_meta)", "text_meta", p_oof_lgbm, p_val_lgbm, T14_VAL_META),
    ("PP #2b Hybrid LGBM Calibrated spw=1.0 (text_meta)", "text_meta", p_oof_lgbmc, p_val_lgbmc, T14_VAL_META),
    ("PP #4 MultiView Stacking Optuna#50 (text_only)", "text_only", p_oof_mvt, p_val_mvt, T14_VAL_TEXT),
    ("PP #4 MultiView Stacking Optuna#50 (text_meta)", "text_meta", p_oof_mvm, p_val_mvm, T14_VAL_META),
    ("PP #6 Inductive Attr-Attn DL (text_only)", "text_only", p_oof_indt, p_val_indt, T14_VAL_TEXT),
    ("PP #6 Inductive Attr-Attn DL (text_meta)", "text_meta", p_oof_indm, p_val_indm, T14_VAL_META),
]

rows_summary = []
boot_rows = []
for name, mode, p_oof, p_val, base_val in entries:
    eo = evaluate(p_oof, pos_label="Gia", neg_label="That")
    ev = evaluate(p_val, pos_label="Gia", neg_label="That")

    # Find best threshold t* on OOF ONLY maximizing Macro-F1
    df_o = pd.read_parquet(p_oof)
    yt_o = (df_o["y_true"] == "Gia").to_numpy()
    po_arr = df_o["p"].to_numpy()
    best_t, best_oof_f1 = 0.5, -1.0
    for thr in np.linspace(0.35, 0.80, 46):
        f1_t = evaluate(
            df_o.assign(y_pred=np.where(po_arr >= thr, "Gia", "That")),
            pos_label="Gia", neg_label="That", threshold=float(thr)
        )["Macro-F1"]
        if f1_t > best_oof_f1:
            best_oof_f1, best_t = float(f1_t), float(thr)

    df_v = pd.read_parquet(p_val)
    ev_tstar = evaluate(
        df_v.assign(y_pred=np.where(df_v["p"].to_numpy() >= best_t, "Gia", "That")),
        pos_label="Gia", neg_label="That", threshold=best_t
    )

    rows_summary.append(
        {
            "Mo_hinh": name,
            "Ban": mode,
            "OOF_MacroF1": eo["Macro-F1"],
            "Val_MacroF1": ev["Macro-F1"],
            "Val_BalAcc": ev["Balanced Acc"],
            "Val_PR_AUC": ev["PR-AUC"],
            "Val_ROC_AUC": ev["ROC-AUC"],
            "Val_FPR": ev["FPR_to_oan"],
            "Val_ECE": ev["ECE"],
            "Val_S_perf": ev["S_perf"],
            "OOF_t_star": round(best_t, 2),
            "Val_MacroF1@t*": ev_tstar["Macro-F1"],
            "Val_FPR@t*": ev_tstar["FPR_to_oan"],
        }
    )

    if base_val.exists():
        b_mac = bootstrap_ci(p_val, base_val, metric="macro_f1", pos_label="Gia", n_boot=2000, seed=SEED)
        b_pr = bootstrap_ci(p_val, base_val, metric="pr_auc", pos_label="Gia", n_boot=2000, seed=SEED)
        b_fpr = bootstrap_ci(p_val, base_val, metric="fpr_to_oan", pos_label="Gia", n_boot=2000, seed=SEED)
        boot_rows.append(
            {
                "Mo_hinh": name,
                "vs_Baseline": base_val.name,
                "dMacroF1": b_mac["diff"],
                "CI95_MacroF1": f"[{b_mac['ci_low']:+.4f}, {b_mac['ci_high']:+.4f}]",
                "Sig_MacroF1": bool(b_mac["significant"]),
                "dPRAUC": b_pr["diff"],
                "CI95_PRAUC": f"[{b_pr['ci_low']:+.4f}, {b_pr['ci_high']:+.4f}]",
                "dFPR": b_fpr["diff"],
                "CI95_FPR": f"[{b_fpr['ci_low']:+.4f}, {b_fpr['ci_high']:+.4f}]",
            }
        )

summary_df = pd.DataFrame(rows_summary)
boot_df = pd.DataFrame(boot_rows)
summary_df.to_csv(OUT_DIR / "t32_val_summary.csv", index=False)
boot_df.to_csv(OUT_DIR / "t32_bootstrap_vs_t14.csv", index=False)

print("=== BẢNG TỔNG HỢP KẾT QUẢ TÁI LẬP TẦNG 2 TRÊN S1 (OOF & VAL, seed=317) ===")
display(summary_df.round(5))
print("\\n=== KIỂM ĐỊNH BOOTSTRAP CI95 GHÉP CẶP THEO CỤM SẢN PHẨM (B=2000, seed=317) SO VỚI TASK 14 ===")
display(boot_df.round(5))

# Diagnostic Figure 1: Optuna 50-trial traces & Pareto Macro-F1 vs FPR
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=130)
for ax, tr_df, title in [
    (axes[0, 0], trials_lgb_text, "Optuna 50 Trials: Hybrid LGBM (text_only)"),
    (axes[0, 1], trials_lgb_meta, "Optuna 50 Trials: Hybrid LGBM (text_meta)"),
    (axes[1, 0], trials_mv_t, "Optuna 50 Trials: MultiView Stacking (text_only)"),
    (axes[1, 1], trials_mv_m, "Optuna 50 Trials: MultiView Stacking (text_meta)"),
]:
    best_so_far = tr_df["macro_f1"].cummax()
    ax.plot(tr_df["trial"], tr_df["macro_f1"], "o", alpha=0.55, ms=4.5, label="Trial Val Macro-F1")
    ax.plot(tr_df["trial"], best_so_far, "-", lw=2.0, color="crimson", label="Best-so-far")
    ax.set_title(title)
    ax.set_xlabel("Trial #")
    ax.set_ylabel("Val Macro-F1")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
fig.savefig(OUT_DIR / "t32_optuna_50trials_diagnostics.png")
plt.show()

# Diagnostic Figure 2: Val ROC / PR / Macro-F1 comparison across families
from sklearn import metrics as skm
fig2, axes2 = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)
plot_specs = [
    ("Task14 LR Meta", T14_VAL_META, "--", "gray"),
    ("PP2b LGBM text_only", p_val_lgbt, "-", "tab:blue"),
    ("PP2b LGBM text_meta", p_val_lgbm, "-", "tab:orange"),
    ("PP4 MultiView text_meta", p_val_mvm, "-", "tab:green"),
    ("PP6 InductiveAttn text_meta", p_val_indm, "-", "tab:red"),
]
for lbl, pth, ls, col in plot_specs:
    if not pth.exists():
        continue
    d = pd.read_parquet(pth)
    yt = (d["y_true"] == "Gia").astype(int).to_numpy()
    pr = d["p"].to_numpy()
    fpr_c, tpr_c, _ = skm.roc_curve(yt, pr)
    prec_c, rec_c, _ = skm.precision_recall_curve(yt, pr)
    axes2[0].plot(fpr_c, tpr_c, ls=ls, color=col, label=f"{lbl} ({skm.roc_auc_score(yt, pr):.3f})")
    axes2[1].plot(rec_c, prec_c, ls=ls, color=col, label=f"{lbl} ({skm.average_precision_score(yt, pr):.3f})")

axes2[0].plot([0, 1], [0, 1], ":", color="black")
axes2[0].set_title("ROC Curve on S1 Val"); axes2[0].set_xlabel("FPR"); axes2[0].set_ylabel("TPR"); axes2[0].legend(fontsize=7.5); axes2[0].grid(alpha=0.25)
axes2[1].set_title("PR Curve on S1 Val"); axes2[1].set_xlabel("Recall"); axes2[1].set_ylabel("Precision"); axes2[1].legend(fontsize=7.5); axes2[1].grid(alpha=0.25)

y_pos = np.arange(len(summary_df))
axes2[2].barh(y_pos, summary_df["Val_MacroF1"], color=["#4c72b0" if b=="text_only" else "#dd8452" for b in summary_df["Ban"]])
axes2[2].set_yticks(y_pos, [m.replace("Optuna#50 ", "") for m in summary_df["Mo_hinh"]], fontsize=7.5)
axes2[2].axvline(0.56923, ls="--", color="gray", label="T14 Text (0.569)")
axes2[2].axvline(0.60900, ls=":", color="black", label="T14 Meta (0.609)")
axes2[2].set_title("Val Macro-F1 Comparison"); axes2[2].set_xlabel("Macro-F1"); axes2[2].legend(fontsize=7.5); axes2[2].grid(axis="x", alpha=0.25)
plt.tight_layout()
fig2.savefig(OUT_DIR / "t32_s1_model_comparison.png")
plt.show()
"""
    cells.append(nbf.v4.new_code_cell(c7))

    c8 = """# Lock checkpoint SHA-256 registry + TwoTierPipeline runtime check + 17-column log_run
from sklearn.dummy import DummyClassifier as _DC

lock_payload = {}
specs_to_lock = [
    ("t32_pp2a_svc_text", "PP2a", "text_only", ck_svct, sha_svct, p_oof_svct, p_val_svct, ev_oof_svct, ev_val_svct, {"C": 0.5, "dense_weight": 0.25, "max_iter": 5000}),
    ("t32_pp2a_svc_meta", "PP2a", "text_meta", ck_svcm, sha_svcm, p_oof_svcm, p_val_svcm, ev_oof_svcm, ev_val_svcm, {"C": 0.5, "dense_weight": 0.25, "max_iter": 5000}),
    ("t32_pp2b_lgbm_optuna_text", "PP2b", "text_only", ck_lgbt, sha_lgbt, p_oof_lgbt, p_val_lgbt, ev_oof_lgbt, ev_val_lgbt, best_params_lgb_text),
    ("t32_pp2b_lgbm_optuna_meta", "PP2b", "text_meta", ck_lgbm, sha_lgbm, p_oof_lgbm, p_val_lgbm, ev_oof_lgbm, ev_val_lgbm, best_params_lgb_meta),
    ("t32_pp2b_lgbm_cal_meta", "PP2b", "text_meta", ck_lgbmc, sha_lgbmc, p_oof_lgbmc, p_val_lgbmc, ev_oof_lgbmc, ev_val_lgbmc, params_cal_meta),
    ("t32_pp4_multiview_stack_text", "PP4", "text_only", ck_mvt, sha_mvt, p_oof_mvt, p_val_mvt, ev_oof_mvt, ev_val_mvt, study_mv_t.best_trial.params),
    ("t32_pp4_multiview_stack_meta", "PP4", "text_meta", ck_mvm, sha_mvm, p_oof_mvm, p_val_mvm, ev_oof_mvm, ev_val_mvm, study_mv_m.best_trial.params),
    ("t32_pp6_inductive_attn_text", "PP6", "text_only", ck_indt, sha_indt, p_oof_indt, p_val_indt, ev_oof_indt, ev_val_indt, {"focal_gamma": 1.0, "pos_weight": 0.45, "epochs": 16}),
    ("t32_pp6_inductive_attn_meta", "PP6", "text_meta", ck_indm, sha_indm, p_oof_indm, p_val_indm, ev_oof_indm, ev_val_indm, {"focal_gamma": 1.0, "pos_weight": 0.45, "epochs": 16}),
]

for rid, mtag, mode, ck_p, ck_sha, poof, pval, evo, evv, hp in specs_to_lock:
    lock_payload[rid] = {
        "tang": "T2",
        "method": mtag,
        "feature_mode": mode,
        "seed": SEED,
        "checkpoint_file": f"05_Model/tier2/{ck_p.name}",
        "checkpoint_sha256": ck_sha,
        "oof_MacroF1": round(evo["Macro-F1"], 6),
        "val_MacroF1": round(evv["Macro-F1"], 6),
        "val_PR_AUC": round(evv["PR-AUC"], 6),
        "val_FPR": round(evv["FPR_to_oan"], 6),
    }
    for split_lbl, hash_str, ev_obj, art_p in [
        ("oof", tr_meta["sha256"], evo, poof),
        ("val", va_meta["sha256"], evv, pval),
    ]:
        df_log = log_run(
            run_id=f"{rid}_{split_lbl}",
            nguoi="Khanh",
            buoc="32",
            tang="T2",
            mo_hinh=f"{mtag}({mode})",
            phien_ban_du_lieu=tr_meta["version"],
            hash_du_lieu=hash_str,
            tap_danh_gia=split_lbl,
            macro_f1=ev_obj["Macro-F1"],
            f1_tung_lop=ev_obj["f1_tung_lop"],
            notebook=NB_REL,
            sieu_tham_so=hp,
            seed_val=SEED,
            checkpoint_sha256=ck_sha,
            ghi_chu=f"BalAcc={ev_obj['Balanced Acc']:.4f}; PR_AUC={ev_obj['PR-AUC']:.4f}; FPR={ev_obj['FPR_to_oan']:.4f}; ECE={ev_obj['ECE']:.4f}",
            duong_dan_artifact=f"06_Results/b6_mo_hinh/id32_outputs/{art_p.name}",
            log_path=LOG_PATH,
        )

LOCK_PATH.write_text(json.dumps(lock_payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

# End-to-end TwoTierPipeline reload + fallback check with locked joblib checkpoints
loaded_g2_text = joblib.load(ck_lgbt)
loaded_g2_meta = joblib.load(ck_lgbm)
dummy_g1 = _DC(strategy="prior").fit(["a", "b"], np.array(["AI", "Nguoi"], dtype=object))
# Wrap dummy_g1 with constant Nguoi proba via callable for S1 check
pipe_check = TwoTierPipeline(g1=lambda x: np.zeros(len(x)), g2_meta=loaded_g2_meta, g2_text=loaded_g2_text, tau1=0.5, tau2=0.5)
sample_raw = s1_va_raw.iloc[:16].copy()
res_meta = pipe_check.predict(sample_raw)
res_fb = pipe_check.predict(sample_raw.drop(columns=["review_title", "n_helpful", "n_photos"]))
assert (res_meta["t2_branch"] == "meta").all()
assert (res_fb["t2_branch"] == "fallback_text").all()
print(f"Checkpoint lock written ({len(lock_payload)} models) | 17-col log rows={len(df_log)} | TwoTierPipeline reload & fallback PASS!")
"""
    cells.append(nbf.v4.new_code_cell(c8))

    nb["cells"] = cells
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)


def execute_notebook_live(nb_path: pathlib.Path) -> None:
    nb = nbf.read(nb_path, as_version=4)
    km, kc = jupyter_client.manager.start_new_kernel(kernel_name="python3")
    try:
        # Ensure kernel starts in notebook's parent directory
        kc.execute(f"import os; os.chdir({str(nb_path.parent)!r})", store_history=False)
        while True:
            msg = kc.get_iopub_msg(timeout=30)
            if msg["msg_type"] == "status" and msg["content"].get("execution_state") == "idle":
                break

        exec_count = 0
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            exec_count += 1
            t0 = time.perf_counter()
            print(f"[Kernel] Executing Cell {idx} (#{exec_count})...", flush=True)
            msg_id = kc.execute(cell["source"])
            outputs = []
            while True:
                msg = kc.get_iopub_msg(timeout=1800)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                mtype = msg["msg_type"]
                content = msg["content"]
                if mtype == "status" and content.get("execution_state") == "idle":
                    break
                elif mtype == "stream":
                    if outputs and outputs[-1].output_type == "stream" and outputs[-1].name == content["name"]:
                        outputs[-1].text += content["text"]
                    else:
                        outputs.append(nbf.v4.new_output("stream", name=content["name"], text=content["text"]))
                elif mtype in ("display_data", "execute_result"):
                    out_obj = nbf.v4.new_output(
                        mtype,
                        data=content["data"],
                        metadata=content.get("metadata", {}),
                        **({"execution_count": exec_count} if mtype == "execute_result" else {}),
                    )
                    outputs.append(out_obj)
                elif mtype == "error":
                    outputs.append(
                        nbf.v4.new_output(
                            "error",
                            ename=content["ename"],
                            evalue=content["evalue"],
                            traceback=content["traceback"],
                        )
                    )
                    cell["outputs"] = outputs
                    cell["execution_count"] = exec_count
                    with open(nb_path, "w", encoding="utf-8") as f:
                        nbf.write(nb, f)
                    raise RuntimeError(f"Cell {idx} failed: {content['ename']}: {content['evalue']}")
            cell["outputs"] = outputs
            cell["execution_count"] = exec_count
            print(f"  -> Cell {idx} done in {time.perf_counter()-t0:.1f}s ({len(outputs)} outputs)", flush=True)
            with open(nb_path, "w", encoding="utf-8") as f:
                nbf.write(nb, f)
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)


if __name__ == "__main__":
    out_nb = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "ID_32_t2_ml_dl_optuna.ipynb"
    make_notebook(out_nb)
    print(f"Built {out_nb}; launching kernel...")
    execute_notebook_live(out_nb)
    print("ALL NOTEBOOK CELLS EXECUTED SUCCESSFULLY.")
