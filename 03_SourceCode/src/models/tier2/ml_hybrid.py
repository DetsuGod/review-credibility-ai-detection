"""Method #2 (ML Classical): Hybrid Feature Engineering + LinearSVC / LightGBM + Optuna (Task 32)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn import metrics as skm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data_utils import coerce_tier2_inputs
from .features import extract_dense_tier2_features


def _to_binary(y: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(y)
    if arr.dtype.kind in {"i", "u", "b"}:
        return arr.astype(int)
    return (arr == "Gia").astype(int)


class HybridFeatureEncoder:
    """Leak-free hybrid vectorizer producing both sparse (TF-IDF+dense) and dense (SVD+PsyLing+SpLite) views.

    Fits strictly on training data. Word and char TF-IDF branches capture lexical n-grams and
    subword style; TruncatedSVD reduces sparse TF-IDF for LightGBM; StandardScaler normalizes
    Psycholinguistic, SpLite structural, and valid S1 metadata features.
    """

    def __init__(
        self,
        feature_mode: str = "text_only",
        word_max_features: int = 35000,
        char_max_features: int = 15000,
        title_max_features: int = 10000,
        svd_word_components: int = 64,
        svd_char_components: int = 32,
        svd_title_components: int = 24,
        dense_weight: float = 0.08,
        include_svd: bool = True,
        word_ngram_max: int = 2,
        word_min_df: int = 3,
        char_min_df: int = 15,
        seed: int = 317,
    ) -> None:
        self.feature_mode = feature_mode
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.title_max_features = title_max_features
        self.svd_word_components = svd_word_components
        self.svd_char_components = svd_char_components
        self.svd_title_components = svd_title_components
        self.dense_weight = float(dense_weight)
        self.include_svd = bool(include_svd)
        self.word_ngram_max = int(word_ngram_max)
        self.word_min_df = int(word_min_df)
        self.char_min_df = int(char_min_df)
        self.seed = int(seed)

        self.vec_word = TfidfVectorizer(
            ngram_range=(1, self.word_ngram_max),
            min_df=self.word_min_df,
            max_features=word_max_features,
            sublinear_tf=True,
        )
        self.vec_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=self.char_min_df,
            max_features=char_max_features,
            sublinear_tf=True,
        )
        self.vec_title = (
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=title_max_features, sublinear_tf=True)
            if feature_mode == "text_meta"
            else None
        )
        self.svd_word = TruncatedSVD(n_components=svd_word_components, random_state=self.seed) if self.include_svd else None
        self.svd_char = TruncatedSVD(n_components=svd_char_components, random_state=self.seed) if self.include_svd else None
        self.svd_title = (
            TruncatedSVD(n_components=svd_title_components, random_state=self.seed)
            if (self.include_svd and feature_mode == "text_meta")
            else None
        )
        self.scaler = StandardScaler()
        self.dense_cols_: list[str] = []

    def fit_transform(self, X: pd.DataFrame | pd.Series) -> dict[str, Any]:
        pre = coerce_tier2_inputs(X, self.feature_mode)
        texts = pre["text_clean"].fillna("").astype(str)

        X_word = self.vec_word.fit_transform(texts)
        X_char = self.vec_char.fit_transform(texts)

        dense_df = extract_dense_tier2_features(pre, self.feature_mode)
        self.dense_cols_ = list(dense_df.columns)
        z_dense = self.scaler.fit_transform(dense_df.to_numpy(dtype=np.float32)).astype(np.float32)

        sparse_blocks = [X_word, X_char]
        dense_blocks = []

        if self.include_svd:
            assert self.svd_word is not None and self.svd_char is not None
            self.svd_word.n_components = min(self.svd_word_components, max(X_word.shape[1] - 1, 1))
            self.svd_char.n_components = min(self.svd_char_components, max(X_char.shape[1] - 1, 1))
            z_word = self.svd_word.fit_transform(X_word).astype(np.float32)
            z_char = self.svd_char.fit_transform(X_char).astype(np.float32)
            dense_blocks.extend([z_word, z_char])
        dense_blocks.append(z_dense)

        if self.feature_mode == "text_meta":
            assert self.vec_title is not None
            titles = pre["title_clean"].fillna("").astype(str)
            X_title = self.vec_title.fit_transform(titles)
            sparse_blocks.append(X_title)
            if self.include_svd and self.svd_title is not None:
                self.svd_title.n_components = min(self.svd_title_components, max(X_title.shape[1] - 1, 1))
                dense_blocks.append(self.svd_title.fit_transform(X_title).astype(np.float32))

        X_sparse = hstack([*sparse_blocks, csr_matrix(z_dense * self.dense_weight)]).tocsr()
        X_dense = np.hstack(dense_blocks).astype(np.float32)
        return {"sparse": X_sparse, "dense": X_dense}

    def transform(self, X: pd.DataFrame | pd.Series) -> dict[str, Any]:
        pre = coerce_tier2_inputs(X, self.feature_mode)
        texts = pre["text_clean"].fillna("").astype(str)

        X_word = self.vec_word.transform(texts)
        X_char = self.vec_char.transform(texts)

        dense_df = extract_dense_tier2_features(pre, self.feature_mode)
        z_dense = self.scaler.transform(dense_df.to_numpy(dtype=np.float32)).astype(np.float32)

        sparse_blocks = [X_word, X_char]
        dense_blocks = []

        if self.include_svd:
            assert self.svd_word is not None and self.svd_char is not None
            dense_blocks.append(self.svd_word.transform(X_word).astype(np.float32))
            dense_blocks.append(self.svd_char.transform(X_char).astype(np.float32))
        dense_blocks.append(z_dense)

        if self.feature_mode == "text_meta":
            assert self.vec_title is not None
            titles = pre["title_clean"].fillna("").astype(str)
            X_title = self.vec_title.transform(titles)
            sparse_blocks.append(X_title)
            if self.include_svd and self.svd_title is not None:
                dense_blocks.append(self.svd_title.transform(X_title).astype(np.float32))

        X_sparse = hstack([*sparse_blocks, csr_matrix(z_dense * self.dense_weight)]).tocsr()
        X_dense = np.hstack(dense_blocks).astype(np.float32)
        return {"sparse": X_sparse, "dense": X_dense}


class HybridCalibratedSVCClassifier:
    """Method #2a: Sparse TF-IDF + scaled PsyLing/SpLite + Calibrated LinearSVC."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        feature_mode: str = "text_only",
        C: float = 0.5,
        dense_weight: float = 0.08,
        class_weight: str | None = None,
        max_iter: int = 2500,
        tol: float = 1e-3,
        cal_cv: int = 2,
        cal_method: str = "sigmoid",
        word_ngram_max: int = 2,
        word_min_df: int = 3,
        char_min_df: int = 15,
        seed: int = 317,
    ) -> None:
        self.feature_mode = feature_mode
        self.C = float(C)
        self.dense_weight = float(dense_weight)
        self.class_weight = class_weight
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.cal_cv = int(cal_cv)
        self.cal_method = str(cal_method)
        self.word_ngram_max = int(word_ngram_max)
        self.word_min_df = int(word_min_df)
        self.char_min_df = int(char_min_df)
        self.seed = int(seed)
        self.encoder: HybridFeatureEncoder | None = None
        self.clf: CalibratedClassifierCV | None = None

    def fit(self, X: pd.DataFrame | pd.Series, y: np.ndarray | pd.Series) -> "HybridCalibratedSVCClassifier":
        y_bin = _to_binary(y)
        self.encoder = HybridFeatureEncoder(
            feature_mode=self.feature_mode,
            dense_weight=self.dense_weight,
            include_svd=False,
            word_ngram_max=self.word_ngram_max,
            word_min_df=self.word_min_df,
            char_min_df=self.char_min_df,
            seed=self.seed,
        )
        feats = self.encoder.fit_transform(X)
        base = LinearSVC(
            C=self.C,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            tol=self.tol,
            dual="auto",
            random_state=self.seed,
        )
        self.clf = CalibratedClassifierCV(base, cv=self.cal_cv, method=self.cal_method)
        self.clf.fit(feats["sparse"], y_bin)
        return self

    def predict_proba(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        assert self.encoder is not None and self.clf is not None
        feats = self.encoder.transform(X)
        return self.clf.predict_proba(feats["sparse"])


@dataclass
class HybridLGBMConfig:
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 40
    subsample: float = 0.85
    colsample_bytree: float = 0.8
    reg_alpha: float = 1.0
    reg_lambda: float = 2.0
    scale_pos_weight: float = 1.0
    svd_word_k: int = 96
    svd_char_k: int = 48
    extra_params: dict[str, Any] = field(default_factory=dict)


class HybridLGBMClassifier:
    """Method #2b: Hybrid TF-IDF SVD + PsyLing + SpLite + MetaS1 -> LightGBM Classifier."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        feature_mode: str = "text_only",
        lgbm_params: dict[str, Any] | None = None,
        svd_word_k: int = 96,
        svd_char_k: int = 48,
        seed: int = 317,
    ) -> None:
        self.feature_mode = feature_mode
        self.lgbm_params = dict(lgbm_params or {})
        self.svd_word_k = int(svd_word_k)
        self.svd_char_k = int(svd_char_k)
        self.seed = int(seed)
        self.encoder: HybridFeatureEncoder | None = None
        self.model: lgb.LGBMClassifier | None = None

    def fit(self, X: pd.DataFrame | pd.Series, y: np.ndarray | pd.Series) -> "HybridLGBMClassifier":
        y_bin = _to_binary(y)
        self.encoder = HybridFeatureEncoder(
            feature_mode=self.feature_mode,
            svd_word_components=self.svd_word_k,
            svd_char_components=self.svd_char_k,
            seed=self.seed,
        )
        feats = self.encoder.fit_transform(X)
        params = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
            **self.lgbm_params,
        }
        self.model = lgb.LGBMClassifier(**params)
        self.model.fit(feats["dense"], y_bin)
        return self

    def predict_proba(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        assert self.encoder is not None and self.model is not None
        feats = self.encoder.transform(X)
        return self.model.predict_proba(feats["dense"])


def run_optuna_hybrid_lgbm(
    X_train_dense: np.ndarray,
    y_train_bin: np.ndarray,
    X_val_dense: np.ndarray,
    y_val_bin: np.ndarray,
    n_trials: int = 50,
    seed: int = 317,
    max_scale_pos_weight: float = 1.0,
    min_scale_pos_weight: float = 0.25,
) -> tuple[optuna.Study, pd.DataFrame]:
    """Run deterministic Optuna TPE search (`seed=317`, `n_trials=50`) on precomputed hybrid features.

    Logs full metrics per trial (Macro-F1, Balanced Acc, PR-AUC, ROC-AUC, FPR_to_oan, ECE)
    to support transparent post-search model selection (preventing threshold/calibration gaming).
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_rows: list[dict[str, Any]] = []

    def _ece_10bin(yt: np.ndarray, p: np.ndarray) -> float:
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
            if mask.any():
                ece += (mask.sum() / len(yt)) * abs(float(yt[mask].mean()) - float(p[mask].mean()))
        return float(ece)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.16, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 25, 140),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", min_scale_pos_weight, max_scale_pos_weight),
            "max_bin": 127,
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train_dense, y_train_bin)
        p_val = clf.predict_proba(X_val_dense)[:, 1]
        y_pred = (p_val >= 0.5).astype(int)

        macro_f1 = float(skm.f1_score(y_val_bin, y_pred, average="macro", zero_division=0))
        bal_acc = float(skm.balanced_accuracy_score(y_val_bin, y_pred))
        roc_auc = float(skm.roc_auc_score(y_val_bin, p_val))
        pr_auc = float(skm.average_precision_score(y_val_bin, p_val))
        tn, fp, fn, tp = skm.confusion_matrix(y_val_bin, y_pred).ravel()
        fpr = float(fp / max(fp + tn, 1))
        ece = _ece_10bin(y_val_bin, p_val)

        trial.set_user_attr("balanced_acc", bal_acc)
        trial.set_user_attr("roc_auc", roc_auc)
        trial.set_user_attr("pr_auc", pr_auc)
        trial.set_user_attr("fpr", fpr)
        trial.set_user_attr("ece", ece)

        trial_rows.append(
            {
                "trial": int(trial.number),
                "macro_f1": macro_f1,
                "balanced_acc": bal_acc,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "fpr_to_oan": fpr,
                "ece": ece,
                **{k: v for k, v in params.items() if k not in {"subsample_freq", "random_state", "n_jobs", "verbose"}},
            }
        )
        return macro_f1

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study, pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)


def run_optuna_hybrid_svc(
    X_train_texts: pd.Series,
    y_train_bin: np.ndarray,
    X_val_texts: pd.Series,
    y_val_bin: np.ndarray,
    n_trials: int = 50,
    seed: int = 317,
    allow_balanced_cw: bool = True,
) -> tuple[optuna.Study, pd.DataFrame]:
    """Run deterministic Optuna TPE search (`seed=317`) for Hybrid Calibrated LinearSVC (`text_only`)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    feat_cache: dict[tuple[int, int, int], tuple[Any, Any, np.ndarray, Any, Any, np.ndarray]] = {}
    trial_rows: list[dict[str, Any]] = []

    def _get_blocks(ngram_max: int, word_min_df: int, char_min_df: int):
        key = (ngram_max, word_min_df, char_min_df)
        if key not in feat_cache:
            enc = HybridFeatureEncoder(
                feature_mode="text_only",
                dense_weight=1.0,
                include_svd=False,
                word_ngram_max=ngram_max,
                word_min_df=word_min_df,
                char_min_df=char_min_df,
                seed=seed,
            )
            pre_tr = coerce_tier2_inputs(X_train_texts, "text_only")
            pre_va = coerce_tier2_inputs(X_val_texts, "text_only")
            tr_txt = pre_tr["text_clean"].fillna("").astype(str)
            va_txt = pre_va["text_clean"].fillna("").astype(str)
            xw_tr = enc.vec_word.fit_transform(tr_txt)
            xc_tr = enc.vec_char.fit_transform(tr_txt)
            zd_tr = enc.scaler.fit_transform(
                extract_dense_tier2_features(pre_tr, "text_only").to_numpy(dtype=np.float32)
            ).astype(np.float32)
            xw_va = enc.vec_word.transform(va_txt)
            xc_va = enc.vec_char.transform(va_txt)
            zd_va = enc.scaler.transform(
                extract_dense_tier2_features(pre_va, "text_only").to_numpy(dtype=np.float32)
            ).astype(np.float32)
            feat_cache[key] = (xw_tr, xc_tr, zd_tr, xw_va, xc_va, zd_va)
        return feat_cache[key]

    def _ece_10bin(yt: np.ndarray, p: np.ndarray) -> float:
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
            if mask.any():
                ece += (mask.sum() / len(yt)) * abs(float(yt[mask].mean()) - float(p[mask].mean()))
        return float(ece)

    def objective(trial: optuna.Trial) -> float:
        C = trial.suggest_float("C", 0.05, 8.0, log=True)
        dense_weight = trial.suggest_float("dense_weight", 0.01, 0.35, log=True)
        ngram_max = trial.suggest_categorical("word_ngram_max", [2, 3])
        word_min_df = trial.suggest_categorical("word_min_df", [2, 3])
        char_min_df = trial.suggest_categorical("char_min_df", [10, 15])
        cal_cv = trial.suggest_categorical("cal_cv", [2, 3, 5])
        cal_method = trial.suggest_categorical("cal_method", ["sigmoid", "isotonic"])
        cw = trial.suggest_categorical("class_weight", [None, "balanced"] if allow_balanced_cw else [None])

        xw_tr, xc_tr, zd_tr, xw_va, xc_va, zd_va = _get_blocks(ngram_max, word_min_df, char_min_df)
        X_tr_sp = hstack([xw_tr, xc_tr, csr_matrix(zd_tr * dense_weight)]).tocsr()
        X_va_sp = hstack([xw_va, xc_va, csr_matrix(zd_va * dense_weight)]).tocsr()

        base = LinearSVC(C=C, class_weight=cw, max_iter=5000, tol=1e-3, dual="auto", random_state=seed)
        clf = CalibratedClassifierCV(base, cv=cal_cv, method=cal_method)
        clf.fit(X_tr_sp, y_train_bin)
        p_val = clf.predict_proba(X_va_sp)[:, 1]
        y_pred = (p_val >= 0.5).astype(int)

        macro_f1 = float(skm.f1_score(y_val_bin, y_pred, average="macro", zero_division=0))
        bal_acc = float(skm.balanced_accuracy_score(y_val_bin, y_pred))
        roc_auc = float(skm.roc_auc_score(y_val_bin, p_val))
        pr_auc = float(skm.average_precision_score(y_val_bin, p_val))
        tn, fp, _, _ = skm.confusion_matrix(y_val_bin, y_pred).ravel()
        fpr = float(fp / max(fp + tn, 1))
        ece = _ece_10bin(y_val_bin, p_val)

        trial_rows.append(
            {
                "trial": int(trial.number),
                "macro_f1": macro_f1,
                "balanced_acc": bal_acc,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "fpr_to_oan": fpr,
                "ece": ece,
                "C": C,
                "dense_weight": dense_weight,
                "word_ngram_max": ngram_max,
                "word_min_df": word_min_df,
                "char_min_df": char_min_df,
                "cal_cv": cal_cv,
                "cal_method": cal_method,
                "class_weight": str(cw),
            }
        )
        return macro_f1

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study, pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)
