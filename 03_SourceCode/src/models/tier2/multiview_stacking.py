"""Method #4 (DL #2): Multi-View Representation + DL (MLP/CNN1D) & Late Fusion Stacking (Melleng et al., RANLP 2023)."""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics as skm
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import coerce_tier2_inputs
from .features import extract_dense_tier2_features, extract_psyling_splite_text

try:
    from .data_utils import ensure_repo_imports
    ensure_repo_imports()
    from src.serve.preprocess import TIER2_META_NUM_COLS
except Exception:
    TIER2_META_NUM_COLS = [
        "text_wc_log", "title_wc_log", "title_missing", "helpful_log", "photos_log", "helpful_missing"
    ]


class MultiViewMLP(nn.Module):
    """Melleng et al. (2023) Early-Fusion / Dense-View MLP classifier."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.35) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MultiViewCNN1D(nn.Module):
    """Melleng et al. (2023) Conv1D + MaxPool1D + Dense classifier over multi-view vector."""

    def __init__(self, in_dim: int, channels: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        out_len = max(in_dim // 4, 1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2 * out_len, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(F.relu(self.conv1(x.unsqueeze(1))))
        h = self.pool(F.relu(self.conv2(h)))
        return self.head(h).squeeze(-1)


class MultiViewSVDExtractor:
    """Multi-view representation builder (4 views for text_only; +Title/MetaS1 views for text_meta).

    Views for text_only:
    1) Unigram TF-IDF -> SVD(48)
    2) Bi/Tri-gram TF-IDF -> SVD(48)
    3) Char 3-5gram TF-IDF -> SVD(48)
    4) Open Psycholinguistic + SpLite (22)
    Additional view for text_meta:
    5) Review Title TF-IDF -> SVD(24) + valid S1 metadata & title-text interactions
    """

    def __init__(self, feature_mode: str = "text_only", svd_dim: int = 48, seed: int = 317) -> None:
        self.feature_mode = feature_mode
        self.svd_dim = int(svd_dim)
        self.seed = int(seed)

        self.vec_uni = TfidfVectorizer(ngram_range=(1, 1), min_df=3, max_features=25000, sublinear_tf=True)
        self.vec_bitri = TfidfVectorizer(ngram_range=(2, 3), min_df=5, max_features=25000, sublinear_tf=True)
        self.vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=15, max_features=15000, sublinear_tf=True)
        self.svd_uni = TruncatedSVD(n_components=svd_dim, random_state=self.seed)
        self.svd_bitri = TruncatedSVD(n_components=svd_dim, random_state=self.seed)
        self.svd_char = TruncatedSVD(n_components=svd_dim, random_state=self.seed)
        self.scalers: dict[str, StandardScaler] = {}

        if feature_mode == "text_meta":
            self.vec_title = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=12000, sublinear_tf=True)
            self.svd_title = TruncatedSVD(n_components=24, random_state=self.seed)
        else:
            self.vec_title = None
            self.svd_title = None

    def fit_transform(self, X: pd.DataFrame | pd.Series) -> dict[str, np.ndarray]:
        pre = coerce_tier2_inputs(X, self.feature_mode)
        texts = pre["text_clean"].fillna("").astype(str)

        X_u = self.vec_uni.fit_transform(texts)
        X_b = self.vec_bitri.fit_transform(texts)
        X_c = self.vec_char.fit_transform(texts)

        for vec, svd in ((X_u, self.svd_uni), (X_b, self.svd_bitri), (X_c, self.svd_char)):
            svd.n_components = min(self.svd_dim, max(vec.shape[1] - 1, 1))

        views = {
            "uni": self.svd_uni.fit_transform(X_u).astype(np.float32),
            "bitri": self.svd_bitri.fit_transform(X_b).astype(np.float32),
            "char": self.svd_char.fit_transform(X_c).astype(np.float32),
            "psy": extract_psyling_splite_text(texts).astype(np.float32),
        }
        if self.feature_mode == "text_meta":
            assert self.vec_title is not None and self.svd_title is not None
            X_t = self.vec_title.fit_transform(pre["title_clean"].fillna("").astype(str))
            self.svd_title.n_components = min(24, max(X_t.shape[1] - 1, 1))
            z_t = self.svd_title.fit_transform(X_t).astype(np.float32)
            full_dense = extract_dense_tier2_features(pre, "text_meta").to_numpy(dtype=np.float32)
            # Slice meta-specific columns (beyond first 22 PsyLing cols)
            meta_extra = full_dense[:, 22:]
            views["meta"] = np.hstack([z_t, meta_extra]).astype(np.float32)

        scaled: dict[str, np.ndarray] = {}
        self.scalers = {}
        for name, arr in views.items():
            sc = StandardScaler()
            scaled[name] = sc.fit_transform(arr).astype(np.float32)
            self.scalers[name] = sc
        return scaled

    def transform(self, X: pd.DataFrame | pd.Series) -> dict[str, np.ndarray]:
        pre = coerce_tier2_inputs(X, self.feature_mode)
        texts = pre["text_clean"].fillna("").astype(str)

        views = {
            "uni": self.svd_uni.transform(self.vec_uni.transform(texts)).astype(np.float32),
            "bitri": self.svd_bitri.transform(self.vec_bitri.transform(texts)).astype(np.float32),
            "char": self.svd_char.transform(self.vec_char.transform(texts)).astype(np.float32),
            "psy": extract_psyling_splite_text(texts).astype(np.float32),
        }
        if self.feature_mode == "text_meta":
            assert self.vec_title is not None and self.svd_title is not None
            X_t = self.vec_title.transform(pre["title_clean"].fillna("").astype(str))
            z_t = self.svd_title.transform(X_t).astype(np.float32)
            full_dense = extract_dense_tier2_features(pre, "text_meta").to_numpy(dtype=np.float32)
            views["meta"] = np.hstack([z_t, full_dense[:, 22:]]).astype(np.float32)

        return {name: self.scalers[name].transform(arr).astype(np.float32) for name, arr in views.items()}


def fit_torch_view_classifier(
    model_cls: type[nn.Module],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    epochs: int = 16,
    lr: float = 1e-3,
    batch_size: int = 256,
    pos_weight: float | None = None,
    seed: int = 317,
    device: torch.device | None = None,
    **model_kwargs: Any,
) -> tuple[nn.Module, np.ndarray]:
    """Train MultiViewMLP or MultiViewCNN1D deterministically and return (model, eval_probs)."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    mdl = model_cls(X_tr.shape[1], **model_kwargs).to(dev)
    pw = torch.tensor([float(pos_weight)], dtype=torch.float32, device=dev) if pos_weight is not None else None
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    ds = TensorDataset(torch.from_numpy(X_tr.astype(np.float32)), torch.from_numpy(y_tr.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    for _ in range(epochs):
        mdl.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(mdl(bx.to(dev)), by.to(dev))
            loss.backward()
            opt.step()

    mdl.eval()
    with torch.no_grad():
        logits = mdl(torch.from_numpy(X_eval.astype(np.float32)).to(dev))
        probs = torch.sigmoid(logits).cpu().numpy().astype(float)
    return mdl, probs


class MultiViewStackingClassifier:
    """Method #4 complete S1 model: Base views + MultiViewMLP + MultiViewCNN1D -> Late Fusion Meta-Learner."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        feature_mode: str = "text_only",
        svd_dim: int = 48,
        dl_epochs: int = 14,
        meta_type: str = "lgbm",
        meta_params: dict[str, Any] | None = None,
        seed: int = 317,
    ) -> None:
        self.feature_mode = feature_mode
        self.svd_dim = int(svd_dim)
        self.dl_epochs = int(dl_epochs)
        self.meta_type = meta_type
        self.meta_params = dict(meta_params or {})
        self.seed = int(seed)

        self.extractor: MultiViewSVDExtractor | None = None
        self.view_names_: list[str] = []
        self.view_clfs_: dict[str, LogisticRegression] = {}
        self.mlp_model_: MultiViewMLP | None = None
        self.cnn_model_: MultiViewCNN1D | None = None
        self.meta_clf_: Any = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _concat_views(self, views: dict[str, np.ndarray]) -> np.ndarray:
        return np.hstack([views[k] for k in self.view_names_]).astype(np.float32)

    def fit(
        self,
        X: pd.DataFrame | pd.Series,
        y: np.ndarray | pd.Series,
        groups_or_folds: np.ndarray | None = None,
    ) -> "MultiViewStackingClassifier":
        from sklearn.model_selection import StratifiedKFold

        y_arr = np.asarray(y)
        y_bin = y_arr.astype(int) if y_arr.dtype.kind in {"i", "u", "b"} else (y_arr == "Gia").astype(int)

        self.extractor = MultiViewSVDExtractor(feature_mode=self.feature_mode, svd_dim=self.svd_dim, seed=self.seed)
        views = self.extractor.fit_transform(X)
        self.view_names_ = list(views.keys())
        X_early = self._concat_views(views)

        # Build clean inner OOF meta-features using provided folds (no group leak) or fallback StratifiedKFold.
        if groups_or_folds is not None and len(np.unique(groups_or_folds)) >= 2:
            unique_folds = np.sort(np.unique(groups_or_folds))
            splits = [(np.where(groups_or_folds != f)[0], np.where(groups_or_folds == f)[0]) for f in unique_folds]
        else:
            splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed).split(X_early, y_bin))

        n_meta_cols = len(self.view_names_) + 2  # each view LR + Early MLP + Early CNN1D
        meta_oof = np.zeros((len(y_bin), n_meta_cols), dtype=np.float32)

        for fold_idx, (tr_i, va_i) in enumerate(splits):
            _, meta_oof[va_i, 0] = fit_torch_view_classifier(
                MultiViewMLP, X_early[tr_i], y_bin[tr_i], X_early[va_i],
                epochs=self.dl_epochs, seed=self.seed + fold_idx, device=self.device
            )
            _, meta_oof[va_i, 1] = fit_torch_view_classifier(
                MultiViewCNN1D, X_early[tr_i], y_bin[tr_i], X_early[va_i],
                epochs=self.dl_epochs, seed=self.seed + fold_idx, device=self.device
            )
            for j, vname in enumerate(self.view_names_, start=2):
                lr_v = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed)
                lr_v.fit(views[vname][tr_i], y_bin[tr_i])
                meta_oof[va_i, j] = lr_v.predict_proba(views[vname][va_i])[:, 1]

        # Fit base learners on full training data
        self.mlp_model_, _ = fit_torch_view_classifier(
            MultiViewMLP, X_early, y_bin, X_early, epochs=self.dl_epochs, seed=self.seed, device=self.device
        )
        self.cnn_model_, _ = fit_torch_view_classifier(
            MultiViewCNN1D, X_early, y_bin, X_early, epochs=self.dl_epochs, seed=self.seed, device=self.device
        )
        self.view_clfs_ = {}
        for vname in self.view_names_:
            lr_v = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed)
            lr_v.fit(views[vname], y_bin)
            self.view_clfs_[vname] = lr_v

        self.meta_clf_ = self._build_meta_clf()
        self.meta_clf_.fit(meta_oof, y_bin)
        return self

    def _build_meta_clf(self) -> Any:
        if self.meta_type == "lr":
            params = {"random_state": self.seed, "max_iter": 1000, **self.meta_params}
            return LogisticRegression(**params)
        if self.meta_type == "rf":
            params = {"n_estimators": 200, "max_depth": 6, "random_state": self.seed, "n_jobs": -1, **self.meta_params}
            return RandomForestClassifier(**params)
        params = {
            "n_estimators": 200,
            "learning_rate": 0.04,
            "num_leaves": 15,
            "min_child_samples": 50,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
            **self.meta_params,
        }
        return lgb.LGBMClassifier(**params)

    def extract_meta_features(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        assert self.extractor is not None and self.mlp_model_ is not None and self.cnn_model_ is not None
        views = self.extractor.transform(X)
        X_early = self._concat_views(views)
        n = len(X_early)
        cols = [np.zeros(n, dtype=np.float32)] * (2 + len(self.view_names_))

        self.mlp_model_.eval()
        self.cnn_model_.eval()
        with torch.no_grad():
            xt = torch.from_numpy(X_early).to(self.device)
            cols[0] = torch.sigmoid(self.mlp_model_(xt)).cpu().numpy().astype(np.float32)
            cols[1] = torch.sigmoid(self.cnn_model_(xt)).cpu().numpy().astype(np.float32)

        for j, vname in enumerate(self.view_names_, start=2):
            cols[j] = self.view_clfs_[vname].predict_proba(views[vname])[:, 1].astype(np.float32)
        return np.column_stack(cols)

    def predict_proba(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        assert self.meta_clf_ is not None
        meta_X = self.extract_meta_features(X)
        return self.meta_clf_.predict_proba(meta_X)


def run_optuna_stacking_meta(
    meta_oof: np.ndarray,
    y_train_bin: np.ndarray,
    meta_val: np.ndarray,
    y_val_bin: np.ndarray,
    n_trials: int = 50,
    seed: int = 317,
) -> tuple[optuna.Study, pd.DataFrame]:
    """Optuna 50-trial search (`TPESampler(seed=317)`) over Late Fusion Meta-Learners (LR / RF / LightGBM)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        family = trial.suggest_categorical("meta_family", ["lgbm", "rf", "lr"])
        if family == "lr":
            C = trial.suggest_float("lr_C", 0.01, 20.0, log=True)
            cw = trial.suggest_categorical("lr_cw", [None, "balanced"])
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=seed)
            params: dict[str, Any] = {"meta_family": family, "lr_C": C, "lr_cw": str(cw)}
        elif family == "rf":
            n_est = trial.suggest_int("rf_n_estimators", 100, 400, step=50)
            depth = trial.suggest_int("rf_max_depth", 3, 10)
            msl = trial.suggest_int("rf_min_samples_leaf", 10, 80)
            cw = trial.suggest_categorical("rf_cw", [None, "balanced_subsample"])
            clf = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth, min_samples_leaf=msl, class_weight=cw, random_state=seed, n_jobs=-1
            )
            params = {"meta_family": family, "rf_n_estimators": n_est, "rf_max_depth": depth, "rf_min_samples_leaf": msl, "rf_cw": str(cw)}
        else:
            n_est = trial.suggest_int("lgb_n_estimators", 80, 360, step=40)
            lr = trial.suggest_float("lgb_lr", 0.015, 0.12, log=True)
            leaves = trial.suggest_int("lgb_num_leaves", 7, 31)
            mcs = trial.suggest_int("lgb_min_child_samples", 25, 120)
            spw = trial.suggest_float("lgb_scale_pos_weight", 0.30, 1.0)
            reg_l = trial.suggest_float("lgb_reg_lambda", 0.1, 10.0, log=True)
            clf = lgb.LGBMClassifier(
                n_estimators=n_est,
                learning_rate=lr,
                num_leaves=leaves,
                min_child_samples=mcs,
                scale_pos_weight=spw,
                reg_lambda=reg_l,
                subsample=0.85,
                subsample_freq=1,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            params = {
                "meta_family": family,
                "lgb_n_estimators": n_est,
                "lgb_lr": lr,
                "lgb_num_leaves": leaves,
                "lgb_min_child_samples": mcs,
                "lgb_scale_pos_weight": spw,
                "lgb_reg_lambda": reg_l,
            }

        clf.fit(meta_oof, y_train_bin)
        p_val = clf.predict_proba(meta_val)[:, 1]
        y_pred = (p_val >= 0.5).astype(int)
        macro_f1 = float(skm.f1_score(y_val_bin, y_pred, average="macro", zero_division=0))
        bal_acc = float(skm.balanced_accuracy_score(y_val_bin, y_pred))
        roc_auc = float(skm.roc_auc_score(y_val_bin, p_val))
        pr_auc = float(skm.average_precision_score(y_val_bin, p_val))
        tn, fp, _, _ = skm.confusion_matrix(y_val_bin, y_pred).ravel()
        fpr = float(fp / max(fp + tn, 1))
        rows.append(
            {"trial": int(trial.number), "macro_f1": macro_f1, "balanced_acc": bal_acc, "roc_auc": roc_auc, "pr_auc": pr_auc, "fpr_to_oan": fpr, **params}
        )
        return macro_f1

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study, pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
