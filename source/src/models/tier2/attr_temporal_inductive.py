"""Method #6 (Optional / Metadata S1 Inductive): Attribute–Multi-Branch Attention Fusion (adapted from Jain & Jain 2026).

Strictly inductive: removes cross-split R-S-R / R-T-R edges and forbids `asin` / `review_date` / `vp` / `rating`
to comply with split-by-product anti-leakage rules (Plan §3.5 & NGUON.md).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import coerce_tier2_inputs
from .features import extract_dense_tier2_features


class FocalBCEWithLogitsLoss(nn.Module):
    """Focal loss for class-imbalanced binary review spam detection."""

    def __init__(self, gamma: float = 1.5, pos_weight: float | None = None) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor([float(self.pos_weight)], device=logits.device, dtype=logits.dtype) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pw)
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        mod = (1.0 - p_t).pow(self.gamma)
        return (mod * bce).mean()


class InductiveAttrAttentionNet(nn.Module):
    """Three-branch inductive encoder (Lexical SVD, PsyLing/SpLite, optional S1 Meta) + Attention Fusion."""

    def __init__(
        self,
        lex_dim: int,
        psy_dim: int,
        meta_dim: int = 0,
        hidden_dim: int = 96,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.enc_lex = nn.Sequential(
            nn.Linear(lex_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.enc_psy = nn.Sequential(
            nn.Linear(psy_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.has_meta = meta_dim > 0
        if self.has_meta:
            self.enc_meta = nn.Sequential(
                nn.Linear(meta_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.enc_meta = None

        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.last_branch_weights_: torch.Tensor | None = None

    def forward(self, x_lex: torch.Tensor, x_psy: torch.Tensor, x_meta: torch.Tensor | None = None) -> torch.Tensor:
        branches = [self.enc_lex(x_lex), self.enc_psy(x_psy)]
        if self.enc_meta is not None:
            if x_meta is None:
                raise ValueError("x_meta required when meta_dim > 0")
            branches.append(self.enc_meta(x_meta))
        stacked = torch.stack(branches, dim=1)  # (B, K, H)
        weights = torch.softmax(self.attn_score(stacked), dim=1)  # (B, K, 1)
        self.last_branch_weights_ = weights.squeeze(-1)
        fused = (weights * stacked).sum(dim=1)
        return self.head(fused).squeeze(-1)


class InductiveAttrClassifier:
    """Sklearn/TwoTierPipeline-compatible wrapper around leak-free `InductiveAttrAttentionNet`."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        feature_mode: str = "text_only",
        lex_svd_dim: int = 96,
        hidden_dim: int = 96,
        dropout: float = 0.3,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 18,
        focal_gamma: float = 0.0,
        pos_weight: float | None = None,
        weight_decay: float = 1e-4,
        seed: int = 317,
        device: str | None = None,
    ) -> None:
        self.feature_mode = feature_mode
        self.lex_svd_dim = int(lex_svd_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.focal_gamma = float(focal_gamma)
        self.pos_weight = pos_weight
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=lex_svd_dim, random_state=self.seed)
        self.sc_lex = StandardScaler()
        self.sc_psy = StandardScaler()
        self.vec_title = (
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=12000, sublinear_tf=True)
            if feature_mode == "text_meta"
            else None
        )
        self.svd_title = TruncatedSVD(n_components=24, random_state=self.seed) if feature_mode == "text_meta" else None
        self.sc_meta = StandardScaler() if feature_mode == "text_meta" else None
        self.model: InductiveAttrAttentionNet | None = None

    def _prep_branches(self, X: pd.DataFrame | pd.Series, fit: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        pre = coerce_tier2_inputs(X, self.feature_mode)
        texts = pre["text_clean"].fillna("").astype(str)
        dense_df = extract_dense_tier2_features(pre, self.feature_mode)
        psy_raw = dense_df.iloc[:, :22].to_numpy(dtype=np.float32)

        if fit:
            X_sp = self.vec.fit_transform(texts)
            self.svd.n_components = min(self.lex_svd_dim, max(X_sp.shape[1] - 1, 1))
            z_lex = self.sc_lex.fit_transform(self.svd.fit_transform(X_sp)).astype(np.float32)
            z_psy = self.sc_psy.fit_transform(psy_raw).astype(np.float32)
        else:
            z_lex = self.sc_lex.transform(self.svd.transform(self.vec.transform(texts))).astype(np.float32)
            z_psy = self.sc_psy.transform(psy_raw).astype(np.float32)

        z_meta: np.ndarray | None = None
        if self.feature_mode == "text_meta":
            assert self.vec_title is not None and self.svd_title is not None and self.sc_meta is not None
            titles = pre["title_clean"].fillna("").astype(str)
            meta_raw = dense_df.iloc[:, 22:].to_numpy(dtype=np.float32)
            if fit:
                X_ti = self.vec_title.fit_transform(titles)
                self.svd_title.n_components = min(24, max(X_ti.shape[1] - 1, 1))
                z_ti = self.svd_title.fit_transform(X_ti).astype(np.float32)
                z_meta = self.sc_meta.fit_transform(np.hstack([z_ti, meta_raw])).astype(np.float32)
            else:
                z_ti = self.svd_title.transform(self.vec_title.transform(titles)).astype(np.float32)
                z_meta = self.sc_meta.transform(np.hstack([z_ti, meta_raw])).astype(np.float32)
        return z_lex, z_psy, z_meta

    def fit(self, X: pd.DataFrame | pd.Series, y: np.ndarray | pd.Series) -> "InductiveAttrClassifier":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        y_arr = np.asarray(y)
        y_bin = (y_arr.astype(int) if y_arr.dtype.kind in {"i", "u", "b"} else (y_arr == "Gia").astype(int)).astype(np.float32)
        z_lex, z_psy, z_meta = self._prep_branches(X, fit=True)

        self.model = InductiveAttrAttentionNet(
            lex_dim=z_lex.shape[1],
            psy_dim=z_psy.shape[1],
            meta_dim=z_meta.shape[1] if z_meta is not None else 0,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)

        if self.focal_gamma > 0:
            crit: nn.Module = FocalBCEWithLogitsLoss(gamma=self.focal_gamma, pos_weight=self.pos_weight)
        else:
            pw = torch.tensor([float(self.pos_weight)], dtype=torch.float32, device=self.device) if self.pos_weight is not None else None
            crit = nn.BCEWithLogitsLoss(pos_weight=pw)

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator().manual_seed(self.seed)
        if z_meta is not None:
            ds = TensorDataset(torch.from_numpy(z_lex), torch.from_numpy(z_psy), torch.from_numpy(z_meta), torch.from_numpy(y_bin))
        else:
            ds = TensorDataset(torch.from_numpy(z_lex), torch.from_numpy(z_psy), torch.from_numpy(y_bin))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        for _ in range(self.epochs):
            self.model.train()
            for batch in loader:
                opt.zero_grad()
                if z_meta is not None:
                    b_l, b_p, b_m, b_y = batch
                    logits = self.model(b_l.to(self.device), b_p.to(self.device), b_m.to(self.device))
                else:
                    b_l, b_p, b_y = batch
                    logits = self.model(b_l.to(self.device), b_p.to(self.device))
                loss = crit(logits, b_y.to(self.device))
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        assert self.model is not None
        z_lex, z_psy, z_meta = self._prep_branches(X, fit=False)
        self.model.eval()
        with torch.no_grad():
            tl = torch.from_numpy(z_lex).to(self.device)
            tp = torch.from_numpy(z_psy).to(self.device)
            tm = torch.from_numpy(z_meta).to(self.device) if z_meta is not None else None
            p_gia = torch.sigmoid(self.model(tl, tp, tm)).cpu().numpy().astype(float)
        return np.column_stack([1.0 - p_gia, p_gia])


def run_optuna_inductive_attr(
    X_train_texts: pd.Series,
    y_train_bin: np.ndarray,
    X_val_texts: pd.Series,
    y_val_bin: np.ndarray,
    n_trials: int = 50,
    seed: int = 317,
    min_pos_weight: float = 0.55,
    max_pos_weight: float = 1.45,
) -> tuple[Any, pd.DataFrame]:
    """Run deterministic Optuna TPE search (`seed=317`) for Inductive Attr-Attn DL (`text_only`)."""
    import optuna
    from sklearn import metrics as skm

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _get_branches(lex_dim: int):
        if lex_dim not in cache:
            probe = InductiveAttrClassifier(feature_mode="text_only", lex_svd_dim=lex_dim, seed=seed)
            zl_tr, zp_tr, _ = probe._prep_branches(X_train_texts, fit=True)
            zl_va, zp_va, _ = probe._prep_branches(X_val_texts, fit=False)
            cache[lex_dim] = (zl_tr, zp_tr, zl_va, zp_va)
        return cache[lex_dim]

    def _ece_10bin(yt: np.ndarray, p: np.ndarray) -> float:
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
            if mask.any():
                ece += (mask.sum() / len(yt)) * abs(float(yt[mask].mean()) - float(p[mask].mean()))
        return float(ece)

    def objective(trial: optuna.Trial) -> float:
        lex_svd_dim = trial.suggest_categorical("lex_svd_dim", [48, 64, 96])
        hidden_dim = trial.suggest_categorical("hidden_dim", [48, 64, 96, 128])
        dropout = trial.suggest_float("dropout", 0.15, 0.50)
        lr = trial.suggest_float("lr", 5e-4, 4e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        epochs = trial.suggest_int("epochs", 10, 22, step=2)
        focal_gamma = trial.suggest_categorical("focal_gamma", [0.0, 1.0, 1.5, 2.0])
        pos_weight = trial.suggest_float("pos_weight", min_pos_weight, max_pos_weight)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

        zl_tr, zp_tr, zl_va, zp_va = _get_branches(lex_svd_dim)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        net = InductiveAttrAttentionNet(
            lex_dim=zl_tr.shape[1],
            psy_dim=zp_tr.shape[1],
            meta_dim=0,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
        if focal_gamma > 0:
            crit: nn.Module = FocalBCEWithLogitsLoss(gamma=focal_gamma, pos_weight=pos_weight)
        else:
            crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)], dtype=torch.float32, device=device))

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        gen = torch.Generator().manual_seed(seed)
        ds = TensorDataset(
            torch.from_numpy(zl_tr),
            torch.from_numpy(zp_tr),
            torch.from_numpy(y_train_bin.astype(np.float32)),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
        for _ in range(epochs):
            net.train()
            for bl, bp, by in loader:
                opt.zero_grad()
                loss = crit(net(bl.to(device), bp.to(device)), by.to(device))
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            p_val = torch.sigmoid(net(torch.from_numpy(zl_va).to(device), torch.from_numpy(zp_va).to(device))).cpu().numpy().astype(float)
        y_pred = (p_val >= 0.5).astype(int)
        macro_f1 = float(skm.f1_score(y_val_bin, y_pred, average="macro", zero_division=0))
        bal_acc = float(skm.balanced_accuracy_score(y_val_bin, y_pred))
        roc_auc = float(skm.roc_auc_score(y_val_bin, p_val))
        pr_auc = float(skm.average_precision_score(y_val_bin, p_val))
        tn, fp, _, _ = skm.confusion_matrix(y_val_bin, y_pred).ravel()
        fpr = float(fp / max(fp + tn, 1))
        ece = _ece_10bin(y_val_bin, p_val)

        rows.append(
            {
                "trial": int(trial.number),
                "macro_f1": macro_f1,
                "balanced_acc": bal_acc,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "fpr_to_oan": fpr,
                "ece": ece,
                "lex_svd_dim": lex_svd_dim,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "lr": lr,
                "weight_decay": weight_decay,
                "epochs": epochs,
                "focal_gamma": focal_gamma,
                "pos_weight": pos_weight,
                "batch_size": batch_size,
            }
        )
        return macro_f1

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study, pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
