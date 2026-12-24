"""Method #3 (DL #1): PosAtt-BiLSTM (Chen et al., Journal of Big Data 2025) — leak-free S1 implementation."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import coerce_tier2_inputs, ensure_repo_imports

ensure_repo_imports()
from src.serve.preprocess import TIER2_META_NUM_COLS  # noqa: E402

_TOK_RE = re.compile(r"[a-z0-9']+")


def tokenize_review(text: str) -> list[str]:
    return _TOK_RE.findall(text.lower()) if isinstance(text, str) else []


class WordVocabulary:
    """Deterministic word vocabulary with `<PAD>=0` and `<UNK>=1`."""

    def __init__(self, max_vocab: int = 25000, min_freq: int = 2) -> None:
        self.max_vocab = int(max_vocab)
        self.min_freq = int(min_freq)
        self.stoi: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}

    def fit(self, texts: list[str]) -> "WordVocabulary":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(tokenize_review(t))
        self.stoi = {"<PAD>": 0, "<UNK>": 1}
        for word, freq in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if freq < self.min_freq or len(self.stoi) >= self.max_vocab:
                break
            self.stoi[word] = len(self.stoi)
        return self

    def encode_batch(self, texts: list[str], max_len: int = 200) -> np.ndarray:
        arr = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, text in enumerate(texts):
            toks = tokenize_review(text)[:max_len]
            for j, tok in enumerate(toks):
                arr[i, j] = self.stoi.get(tok, 1)
        return arr


class NonNegativeSinusoidalPE(nn.Module):
    """NN-SPE (Chen et al., 2025 Eq. 4 fixed): sinusoidal positional encoding shifted to [0, 1]."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = 0.5 * (torch.sin(pos * div) + 1.0)
        even_len = pe[:, 1::2].shape[1]
        pe[:, 1::2] = 0.5 * (torch.cos(pos * div[:even_len]) + 1.0)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        return self.pe[:, :seq_len, :]


class HybridAttentionHAM(nn.Module):
    """Hybrid Attention Mechanism (Global + Local window `m` + learned gate `g_i`)."""

    def __init__(self, d_model: int, local_window: int = 30) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.local_window = int(local_window)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, 1)
        self.last_token_weights_: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(dim)

        key_mask = mask.unsqueeze(1).expand(bsz, seq_len, seq_len)
        g_scores = scores.masked_fill(~key_mask, -1e9)
        w_global = torch.softmax(g_scores, dim=-1)
        att_global = torch.matmul(w_global, v)

        idx = torch.arange(seq_len, device=h.device)
        win_mask = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= self.local_window).unsqueeze(0)
        local_mask = key_mask & win_mask
        l_scores = scores.masked_fill(~local_mask, -1e9)
        w_local = torch.softmax(l_scores, dim=-1)
        att_local = torch.matmul(w_local, v)

        g_i = torch.sigmoid(self.gate(h))
        out = (1.0 - g_i) * att_global + g_i * att_local

        valid = mask.unsqueeze(-1).float()
        # Mean incoming attention weight per token for Demo A4 / Task 45 explainability.
        w_fused = (1.0 - g_i) * w_global + g_i * w_local
        self.last_token_weights_ = (w_fused * valid).mean(dim=1)
        return (out * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class PosAttBiLSTM(nn.Module):
    """Chen et al. (2025): Embedding + NN-SPE -> BiLSTM -> Linear -> HAM -> (optional S1 meta) -> MLP."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        lstm_hidden: int = 96,
        proj_dim: int = 128,
        local_window: int = 30,
        dropout: float = 0.4,
        max_len: int = 512,
        meta_dim: int = 0,
        pretrained_weights: np.ndarray | None = None,
        freeze_pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_weights is not None:
            w = torch.as_tensor(pretrained_weights, dtype=torch.float32)
            self.emb.weight.data.copy_(w)
            if freeze_pretrained:
                self.emb.weight.requires_grad = False
        self.pe = NonNegativeSinusoidalPE(embed_dim, max_len=max_len)
        self.drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(lstm_hidden * 2, proj_dim)
        self.ham = HybridAttentionHAM(proj_dim, local_window=local_window)
        self.meta_dim = int(meta_dim)
        if self.meta_dim > 0:
            self.meta_mlp = nn.Sequential(
                nn.Linear(self.meta_dim, 32),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            )
            head_in = proj_dim + 32
        else:
            self.meta_mlp = None
            head_in = proj_dim

        self.head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, ids: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        mask = ids != 0
        x = self.drop(self.emb(ids) + self.pe(ids.size(1)))
        seq_out, _ = self.bilstm(x)
        seq_proj = F.relu(self.proj(self.drop(seq_out)))
        pooled = self.ham(seq_proj, mask)
        if self.meta_mlp is not None:
            if meta is None:
                raise ValueError("meta tensor must be provided when meta_dim > 0.")
            m_feat = self.meta_mlp(meta)
            pooled = torch.cat([pooled, m_feat], dim=-1)
        return self.head(pooled).squeeze(-1)


class PosAttBiLSTMClassifier:
    """Sklearn/TwoTierPipeline-compatible wrapper around `PosAttBiLSTM`."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        feature_mode: str = "text_only",
        max_len: int = 200,
        max_vocab: int = 25000,
        embed_dim: int = 128,
        lstm_hidden: int = 96,
        proj_dim: int = 128,
        local_window: int = 30,
        dropout: float = 0.4,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 12,
        pos_weight: float | None = None,
        seed: int = 317,
        device: str | None = None,
    ) -> None:
        self.feature_mode = feature_mode
        self.max_len = int(max_len)
        self.max_vocab = int(max_vocab)
        self.embed_dim = int(embed_dim)
        self.lstm_hidden = int(lstm_hidden)
        self.proj_dim = int(proj_dim)
        self.local_window = int(local_window)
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
        self.model: PosAttBiLSTM | None = None

    def _prep_arrays(self, X: pd.DataFrame | pd.Series, fit: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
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
        return ids, meta_scaled

    def fit(
        self,
        X: pd.DataFrame | pd.Series,
        y: np.ndarray | pd.Series,
        X_val: pd.DataFrame | pd.Series | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> "PosAttBiLSTMClassifier":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        y_arr = np.asarray(y)
        y_bin = (y_arr.astype(int) if y_arr.dtype.kind in {"i", "u", "b"} else (y_arr == "Gia").astype(int)).astype(np.float32)
        ids_tr, meta_tr = self._prep_arrays(X, fit=True)

        meta_dim = meta_tr.shape[1] if meta_tr is not None else 0
        self.model = PosAttBiLSTM(
            vocab_size=len(self.vocab.stoi),
            embed_dim=self.embed_dim,
            lstm_hidden=self.lstm_hidden,
            proj_dim=self.proj_dim,
            local_window=self.local_window,
            dropout=self.dropout,
            max_len=self.max_len,
            meta_dim=meta_dim,
        ).to(self.device)

        pw = None
        if self.pos_weight is not None:
            pw = torch.tensor([float(self.pos_weight)], dtype=torch.float32, device=self.device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)

        if meta_tr is not None:
            ds = TensorDataset(torch.from_numpy(ids_tr), torch.from_numpy(meta_tr), torch.from_numpy(y_bin))
        else:
            ds = TensorDataset(torch.from_numpy(ids_tr), torch.from_numpy(y_bin))
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        if X_val is not None and y_val is not None:
            ids_va, meta_va = self._prep_arrays(X_val, fit=False)
            yv = np.asarray(y_val)
            yv_t = torch.from_numpy((yv.astype(int) if yv.dtype.kind in {"i", "u", "b"} else (yv == "Gia").astype(int)).astype(np.float32)).to(self.device)
        else:
            ids_va, meta_va, yv_t = None, None, None

        for _ in range(self.epochs):
            self.model.train()
            for batch in loader:
                opt.zero_grad()
                if meta_tr is not None:
                    b_ids, b_meta, b_y = batch
                    logits = self.model(b_ids.to(self.device), b_meta.to(self.device))
                else:
                    b_ids, b_y = batch
                    logits = self.model(b_ids.to(self.device))
                loss = crit(logits, b_y.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()

            if ids_va is not None and yv_t is not None:
                self.model.eval()
                with torch.no_grad():
                    v_logits = self._predict_logits(ids_va, meta_va)
                    v_loss = float(crit(v_logits, yv_t).item())
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def _predict_logits(self, ids: np.ndarray, meta: np.ndarray | None) -> torch.Tensor:
        assert self.model is not None
        self.model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(ids), self.batch_size * 2):
                b_ids = torch.from_numpy(ids[start : start + self.batch_size * 2]).to(self.device)
                b_meta = torch.from_numpy(meta[start : start + self.batch_size * 2]).to(self.device) if meta is not None else None
                chunks.append(self.model(b_ids, b_meta))
        return torch.cat(chunks, dim=0)

    def predict_proba(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        ids, meta = self._prep_arrays(X, fit=False)
        logits = self._predict_logits(ids, meta)
        p_gia = torch.sigmoid(logits).cpu().numpy().astype(float)
        return np.column_stack([1.0 - p_gia, p_gia])
