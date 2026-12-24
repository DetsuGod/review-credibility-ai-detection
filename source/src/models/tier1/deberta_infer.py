"""Offline CPU inference wrapper for locked Tier-1 DeBERTa-v3 checkpoints (Task 25 / Task 41)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _build_deberta_v3_base_config(num_labels: int = 2) -> Any:
    """Build exact `microsoft/deberta-v3-base` config without requiring internet access."""
    from transformers import AutoConfig, DebertaV2Config

    try:
        cfg = AutoConfig.from_pretrained("microsoft/deberta-v3-base", local_files_only=True)
        cfg.num_labels = int(num_labels)
        return cfg
    except Exception:
        return DebertaV2Config(
            vocab_size=128100,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
            max_position_embeddings=512,
            type_vocab_size=0,
            initializer_range=0.02,
            layer_norm_eps=1e-7,
            relative_attention=True,
            max_relative_positions=-1,
            position_buckets=256,
            position_biased_input=False,
            pos_att_type=["p2c", "c2p"],
            norm_rel_ebd="layer_norm",
            share_att_key=True,
            pooler_hidden_size=768,
            pooler_hidden_act="gelu",
            pooler_dropout=0.0,
            num_labels=int(num_labels),
        )


def _instantiate_deberta_ce(config: Any) -> Any:
    from transformers import DebertaV2ForSequenceClassification

    return DebertaV2ForSequenceClassification(config)


def _instantiate_deberta_cocodet(
    config: Any,
    s: float = 30.0,
    m_base: float = 0.25,
    m_cost: float = 0.20,
) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import DebertaV2Model

    class _CostSensitiveMarginHead(nn.Module):
        def __init__(self, hidden_size: int, scale: float, base_m: float, cost_m: float, dropout: float):
            super().__init__()
            self.s = float(scale)
            self.register_buffer("margins", torch.tensor([base_m + cost_m, base_m], dtype=torch.float32))
            self.dropout = nn.Dropout(dropout)
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.LayerNorm(hidden_size),
            )
            self.weight = nn.Parameter(torch.empty(2, hidden_size))

        def forward(self, pooled: torch.Tensor) -> torch.Tensor:
            z = F.normalize(self.proj(self.dropout(pooled)), p=2, dim=-1)
            w = F.normalize(self.weight, p=2, dim=-1)
            cos_theta = F.linear(z, w).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            return self.s * cos_theta

    class _DebertaCoCoDet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = DebertaV2Model(config)
            self.head = _CostSensitiveMarginHead(
                hidden_size=config.hidden_size,
                scale=s,
                base_m=m_base,
                cost_m=m_cost,
                dropout=getattr(config, "hidden_dropout_prob", 0.1),
            )

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            token_emb = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(token_emb.dtype)
            pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            return self.head(pooled)

    return _DebertaCoCoDet()


class DebertaTier1Classifier:
    """Sklearn-compatible wrapper around a locked Task 25/41 DeBERTa-v3 checkpoint."""

    classes_ = np.array(["Nguoi", "AI"], dtype=object)

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        arch: str,
        max_len: int = 256,
        batch_size: int = 16,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.arch = arch
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return `(N, 2)` class probabilities `[P(Nguoi), P(AI)]`."""
        import torch

        texts = ["" if v is None else str(v) for v in list(X)]
        if not texts:
            return np.empty((0, 2), dtype=float)

        out_batches: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start : start + self.batch_size]
                enc = self.tokenizer(
                    chunk,
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                out = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                logits = out.logits if hasattr(out, "logits") else out
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                out_batches.append(probs)
        return np.vstack(out_batches)


def load_deberta_t1_checkpoint(
    ckpt_path: Path,
    tokenizer_dir: Path | None = None,
    arch: str | None = None,
) -> tuple[DebertaTier1Classifier, int]:
    """Load a locked DeBERTa-v3 CE or CoCoDet checkpoint + tokenizer strictly on CPU."""
    import torch
    from transformers import AutoTokenizer

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint DeBERTa-v3: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    loss_type = str(arch or ckpt_cfg.get("loss_type", "")).lower()
    if not loss_type:
        loss_type = "csm" if any(k.startswith("head.") for k in state_dict) else "ce"

    tok_source = str(tokenizer_dir) if (tokenizer_dir is not None and tokenizer_dir.exists()) else str(ckpt_cfg.get("model_name", "microsoft/deberta-v3-base"))
    tokenizer = AutoTokenizer.from_pretrained(tok_source, use_fast=True, local_files_only=True)
    hf_cfg = _build_deberta_v3_base_config(num_labels=2)

    if loss_type == "csm":
        model = _instantiate_deberta_cocodet(
            hf_cfg,
            s=float(ckpt_cfg.get("csm_s", 30.0)),
            m_base=float(ckpt_cfg.get("csm_m_base", 0.25)),
            m_cost=float(ckpt_cfg.get("csm_m_cost", 0.20)),
        )
        model.load_state_dict(state_dict, strict=True)
        resolved_arch = "cocodet"
    else:
        model = _instantiate_deberta_ce(hf_cfg)
        clean_state = {
            (k[len("backbone.") :] if k.startswith("backbone.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(clean_state, strict=True)
        resolved_arch = "ce"

    model.float().eval()
    raw_seed = ckpt.get("seed") if isinstance(ckpt, dict) else None
    seed = int(raw_seed if raw_seed is not None else ckpt_cfg.get("seed", 317))
    max_len = int(ckpt_cfg.get("max_len", 256))
    del ckpt, state_dict
    return DebertaTier1Classifier(model=model, tokenizer=tokenizer, arch=resolved_arch, max_len=max_len), seed
