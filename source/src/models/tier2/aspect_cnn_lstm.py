"""Method #5 (DL auxiliary text-only): Aspect–Sentiment CNN–LSTM (Bathla et al., NCAA 2022)."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import coerce_tier2_inputs, ensure_repo_imports
from .posatt_bilstm import WordVocabulary, tokenize_review

ensure_repo_imports()
from src.serve.preprocess import TIER2_META_NUM_COLS  # noqa: E402

# Compact open sentiment lexicons as offline SentiWordNet surrogate; full SentiWordNet/GloVe used on Kaggle.
_POS_OPINION = {
    "good", "great", "excellent", "amazing", "awesome", "love", "loved", "best", "nice", "perfect",
    "happy", "recommend", "comfortable", "sturdy", "easy", "works", "reliable", "fast", "clean",
    "smooth", "worth", "fantastic", "wonderful", "solid", "quality", "pleased", "bright",
}
_NEG_OPINION = {
    "bad", "poor", "terrible", "horrible", "worst", "hate", "hated", "broken", "broke", "cheap",
    "hard", "difficult", "slow", "waste", "returned", "return", "defective", "failed", "disappointed",
    "useless", "awful", "loud", "weak", "stopped", "leak", "leaks", "issue", "problem",
}
_STOP_ASPECT = {"this", "that", "these", "those", "with", "from", "have", "they", "them", "very", "just", "when", "what", "which"}


def token_aspect_sentiment_flags(tokens: list[str], max_len: int) -> np.ndarray:
    """Return `(max_len, 2)` matrix: `[polarity_score in {-1, 0, +1}, is_candidate_aspect in {0, 1}]`."""
    arr = np.zeros((max_len, 2), dtype=np.float32)
    for j, tok in enumerate(tokens[:max_len]):
        if tok in _POS_OPINION:
            arr[j, 0] = 1.0
        elif tok in _NEG_OPINION:
            arr[j, 0] = -1.0
        elif len(tok) >= 4 and tok.isalpha() and tok not in _STOP_ASPECT:
            arr[j, 1] = 1.0
    return arr


class BathlaCNNLSTM(nn.Module):
    """Bathla et al. (2022): Conv1D(32, k=3) -> Conv1D(64, k=3) -> Conv1D(64, k=2) -> LSTM(50)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        extra_chan_dim: int = 2,
        dropout: float = 0.25,
        meta_dim: int = 0,
        pretrained_weights: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_weights is not None:
            self.emb.weight.data.copy_(torch.as_tensor(pretrained_weights, dtype=torch.float32))
        in_ch = embed_dim + extra_chan_dim
        self.conv1 = nn.Conv1d(in_ch, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=2, padding=0)
        self.pool = nn.MaxPool1d(2)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(64, 50, batch_first=True)
        self.meta_dim = int(meta_dim)
        if self.meta_dim > 0:
            self.meta_proj = nn.Linear(self.meta_dim, 16)
            fc_in = 50 + 16
        else:
            self.meta_proj = None
            fc_in = 50
        self.fc = nn.Linear(fc_in, 1)

    def forward(
        self,
        ids: torch.Tensor,
        aspect_sent: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.emb(ids)
        if aspect_sent is not None:
            x = torch.cat([x, aspect_sent], dim=-1)
        x = x.transpose(1, 2)  # (B, E+2, L)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.drop(self.pool(F.relu(self.conv2(x))))
        x = F.relu(self.conv3(x)).transpose(1, 2)  # (B, L', 64)
        _, (h_n, _) = self.lstm(self.drop(x))
        feat = h_n[-1]
        if self.meta_proj is not None:
            if meta is None:
                raise ValueError("meta tensor required when meta_dim > 0")
            feat = torch.cat([feat, F.relu(self.meta_proj(meta))], dim=-1)
        return self.fc(feat).squeeze(-1)


class AspectCNNLSTMClassifier:
    """Sklearn/TwoTierPipeline-compatible wrapper around `BathlaCNNLSTM`."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        feature_mode: str = "text_only",
        max_len: int = 160,
        max_vocab: int = 20000,
        embed_dim: int = 100,
        dropout: float = 0.25,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 15,
        pos_weight: float | None = None,
        seed: int = 317,
        device: str | None = None,
    ) -> None:
        self.feature_mode = feature_mode
        self.max_len = int(max_len)
        self.max_vocab = int(max_vocab)
        self.embed_dim = int(embed_dim)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.pos_weight = pos_weight
        self.seed = int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.vocab = WordVocabulary(max_vocab=self.max_vocab)
        self.meta_mean_: np.ndarray | None = None
        self.meta_std_: np.ndarray | None = None
        self.model: BathlaCNNLSTM | None = None

    def _prep_arrays(self, X: pd.DataFrame | pd.Series, fit: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        pre = coerce_tier2_inputs(X, self.feature_mode)
        texts = pre["text_clean"].fillna("").astype(str).tolist()
        if self.feature_mode == "text_meta":
            titles = pre["title_clean"].fillna("").astype(str).tolist()
            joined = [f"{ti} . {tx}" if ti else tx for ti, tx in zip(titles, texts)]
            meta_raw = pre[TIER2_META_NUM_COLS].to_numpy(dtype=np.float32)
            if fit:
                self.meta_mean_ = meta_raw.mean(axis=0)
                self.meta_std_ = np.maximum(meta_raw.std(axis=0), 1e-6)
            assert self.meta_mean_ is not None and self.meta_std_ is not None
            meta_scaled = ((meta_raw - self.meta_mean_) / self.meta_std_).astype(np.float32)
        else:
            joined = texts
            meta_scaled = None

        if fit:
            self.vocab.fit(joined)
        ids = self.vocab.encode_batch(joined, max_len=self.max_len)
        aspect_sent = np.stack([token_aspect_sentiment_flags(tokenize_review(t), self.max_len) for t in joined], axis=0)
        return ids, aspect_sent, meta_scaled

    def fit(self, X: pd.DataFrame | pd.Series, y: np.ndarray | pd.Series) -> "AspectCNNLSTMClassifier":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        y_arr = np.asarray(y)
        y_bin = (y_arr.astype(int) if y_arr.dtype.kind in {"i", "u", "b"} else (y_arr == "Gia").astype(int)).astype(np.float32)
        ids, asp, meta = self._prep_arrays(X, fit=True)

        self.model = BathlaCNNLSTM(
            vocab_size=len(self.vocab.stoi),
            embed_dim=self.embed_dim,
            extra_chan_dim=2,
            dropout=self.dropout,
            meta_dim=meta.shape[1] if meta is not None else 0,
        ).to(self.device)

        pw = torch.tensor([float(self.pos_weight)], dtype=torch.float32, device=self.device) if self.pos_weight is not None else None
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)

        if meta is not None:
            ds = TensorDataset(torch.from_numpy(ids), torch.from_numpy(asp), torch.from_numpy(meta), torch.from_numpy(y_bin))
        else:
            ds = TensorDataset(torch.from_numpy(ids), torch.from_numpy(asp), torch.from_numpy(y_bin))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        for _ in range(self.epochs):
            self.model.train()
            for batch in loader:
                opt.zero_grad()
                if meta is not None:
                    b_id, b_as, b_m, b_y = batch
                    logits = self.model(b_id.to(self.device), b_as.to(self.device), b_m.to(self.device))
                else:
                    b_id, b_as, b_y = batch
                    logits = self.model(b_id.to(self.device), b_as.to(self.device))
                loss = crit(logits, b_y.to(self.device))
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        assert self.model is not None
        ids, asp, meta = self._prep_arrays(X, fit=False)
        self.model.eval()
        logits_all = []
        with torch.no_grad():
            for s in range(0, len(ids), self.batch_size * 2):
                b_id = torch.from_numpy(ids[s : s + self.batch_size * 2]).to(self.device)
                b_as = torch.from_numpy(asp[s : s + self.batch_size * 2]).to(self.device)
                b_m = torch.from_numpy(meta[s : s + self.batch_size * 2]).to(self.device) if meta is not None else None
                logits_all.append(self.model(b_id, b_as, b_m))
        p_gia = torch.sigmoid(torch.cat(logits_all, dim=0)).cpu().numpy().astype(float)
        return np.column_stack([1.0 - p_gia, p_gia])
