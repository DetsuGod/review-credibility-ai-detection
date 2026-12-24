"""GPU 4-bit inference wrapper for locked Tier-2 Qwen2.5-3B Direction-2 checkpoints (Task 40.1 / SYS-05)."""
from __future__ import annotations

import gc
import html
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

PROMPT_PREFIX = "Classify whether the following review is truthful or deceptive.\nReview: "

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b|\$\d+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")

_FIRST_SG = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"}
_FIRST_PL = {"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'd", "we'll"}
_THIRD_PR = {"he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs"}
_SPATIAL = {
    "location", "floor", "room", "rooms", "street", "walk", "walking", "near", "nearby",
    "block", "blocks", "view", "window", "elevator", "lobby", "bathroom", "bed", "beds",
    "pool", "corner", "across", "north", "south", "east", "west", "mile", "miles",
    "minutes", "downtown", "parking", "door", "hallway", "desk", "check", "bar", "table",
    "office", "waiting", "area", "building", "entrance", "upstairs", "downstairs",
}
_EXTRANEOUS = {
    "husband", "wife", "family", "vacation", "business", "trip", "wedding", "weekend",
    "anniversary", "conference", "convention", "boyfriend", "girlfriend", "friends",
    "kids", "children", "parents", "daughter", "son", "stay", "staying", "decided",
    "wanted", "planned", "visit", "visiting",
}
_SUPERLATIVE = {
    "amazing", "wonderful", "luxurious", "luxury", "best", "worst", "terrible", "horrible",
    "definitely", "never", "always", "absolutely", "completely", "extremely", "totally",
    "perfect", "fabulous", "fantastic", "awful", "disgusting", "unbelievable", "excellent",
    "superb", "outstanding", "finest", "greatest", "highly", "recommend",
}
_CONTRAST = {
    "but", "however", "although", "though", "yet", "despite", "except", "while",
    "whereas", "unfortunately", "nonetheless", "still", "instead", "otherwise",
}

PSYLING_FEATURE_NAMES = [
    "rate_1st_sg",
    "rate_spatial",
    "rate_extraneous",
    "rate_superlative",
    "rate_digits",
    "rate_1st_pl",
    "rate_3rd_pr",
    "rate_contrast",
    "ttr",
    "log_avg_sent_len",
    "punct_excl_q_rate",
    "upper_word_rate",
]

# Keep a single 4-bit Qwen2.5-3B backbone in GPU VRAM and swap only the 120 MB adapter + head.
_SHARED_CACHE: dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "base_name": None,
    "active_ckpt_key": None,
}


def _normalize_text_h2(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    t = unicodedata.normalize("NFC", html.unescape(str(value)))
    t = t.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = _CTRL_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_psyling_features(texts: list[str]) -> np.ndarray:
    """Extract the 12 Ott-style pure-text psycholinguistic signals expected by Direction-2 M1/M2."""
    rows: list[list[float]] = []
    for raw in texts:
        t = _normalize_text_h2(raw)
        words_raw = _WORD_RE.findall(t)
        n_w = max(1, len(words_raw))
        words = [w.lower() for w in words_raw]
        scale = 100.0 / n_w

        n_1sg = sum(1 for w in words if w in _FIRST_SG)
        n_spa = sum(1 for w in words if w in _SPATIAL)
        n_ext = sum(1 for w in words if w in _EXTRANEOUS)
        n_sup = sum(1 for w in words if w in _SUPERLATIVE)
        n_dig = len(_NUM_RE.findall(t))
        n_1pl = sum(1 for w in words if w in _FIRST_PL)
        n_3rd = sum(1 for w in words if w in _THIRD_PR)
        n_con = sum(1 for w in words if w in _CONTRAST)
        ttr = len(set(words)) / n_w

        sents = [s.strip() for s in _SENT_SPLIT_RE.split(t) if s.strip()]
        avg_sent_len = n_w / max(1, len(sents))
        excl_q = (t.count("!") + t.count("?")) * scale
        upper_w = sum(1 for w in words_raw if len(w) >= 2 and w.isupper()) * scale

        rows.append(
            [
                n_1sg * scale,
                n_spa * scale,
                n_ext * scale,
                n_sup * scale,
                n_dig * scale,
                n_1pl * scale,
                n_3rd * scale,
                n_con * scale,
                ttr,
                float(np.log1p(avg_sent_len)),
                excl_q,
                upper_w,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _logits_to_prob_gia(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return (ex[:, 1] / ex.sum(axis=-1)).astype(np.float64)


def _build_gated_qwen_model(
    base_model_name: str,
    tokenizer_dir: Path | None,
    ckpt_cfg: dict[str, Any],
) -> tuple[Any, Any]:
    """Instantiate 4-bit Qwen2.5-3B + rsLoRA + GatedSemanticPsyFusionHead once per GPU session."""
    import torch
    import torch.nn as nn
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Không phát hiện GPU CUDA. Các checkpoint Qwen2.5-3B 4-bit (Hướng 2 M2) yêu cầu PyTorch CUDA + NVIDIA GPU."
        )

    tok_src = str(tokenizer_dir) if (tokenizer_dir is not None and tokenizer_dir.exists()) else base_model_name
    try:
        tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base_model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    class GatedSemanticPsyFusionHead(nn.Module):
        def __init__(
            self,
            d_enc: int,
            psy_dim: int = 12,
            psy_hidden: int = 128,
            d_fused: int = 512,
            dropout: float = 0.2,
            gate_init_bias: float = 0.5,
        ) -> None:
            super().__init__()
            self.sem_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_enc, d_fused), nn.LayerNorm(d_fused))
            self.psy_net = nn.Sequential(
                nn.Linear(psy_dim, psy_hidden),
                nn.LayerNorm(psy_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(psy_hidden, d_fused),
                nn.LayerNorm(d_fused),
            )
            self.gate_layer = nn.Linear(d_fused * 2, d_fused)
            nn.init.constant_(self.gate_layer.bias, float(gate_init_bias))
            self.fused_norm = nn.LayerNorm(d_fused)
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_fused, 2))

        def forward(self, h_raw: torch.Tensor, psy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h_sem = self.sem_proj(h_raw.float())
            h_psy = self.psy_net(psy.float())
            g = torch.sigmoid(self.gate_layer(torch.cat([h_sem, h_psy], dim=-1)))
            h_fused = self.fused_norm(g * h_sem + (1.0 - g) * h_psy)
            return self.classifier(h_fused), g.mean(dim=-1), g.std(dim=-1)

    class QwenRSLoRAGatedPsyModel(nn.Module):
        def __init__(self, peft_backbone: nn.Module, fusion_head: GatedSemanticPsyFusionHead) -> None:
            super().__init__()
            self.peft_backbone = peft_backbone
            self.fusion_head = fusion_head

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, psy: torch.Tensor):
            out = self.peft_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = out.last_hidden_state
            last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
            batch_idx = torch.arange(hidden.size(0), device=hidden.device)
            return self.fusion_head(hidden[batch_idx, last_idx, :], psy)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    try:
        base = AutoModel.from_pretrained(
            base_model_name,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    except Exception:
        base = AutoModel.from_pretrained(
            base_model_name,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
    base.config.pad_token_id = tok.pad_token_id
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=int(ckpt_cfg.get("lora_r", 16)),
        lora_alpha=int(ckpt_cfg.get("lora_alpha", 8)),
        lora_dropout=float(ckpt_cfg.get("lora_dropout", 0.05)),
        use_rslora=bool(ckpt_cfg.get("use_rslora", True)),
        target_modules="all-linear",
    )
    peft_backbone = get_peft_model(base, lora_cfg)
    fusion_head = GatedSemanticPsyFusionHead(
        d_enc=int(base.config.hidden_size),
        psy_dim=int(ckpt_cfg.get("psy_dim", 12)),
        psy_hidden=int(ckpt_cfg.get("psy_hidden", 128)),
        d_fused=int(ckpt_cfg.get("d_fused", 512)),
        dropout=float(ckpt_cfg.get("head_dropout", 0.2)),
        gate_init_bias=float(ckpt_cfg.get("gate_init_bias", 0.5)),
    ).to("cuda")
    model = QwenRSLoRAGatedPsyModel(peft_backbone, fusion_head)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model, tok


def _get_or_init_shared_model(
    base_model_name: str,
    tokenizer_dir: Path | None,
    ckpt_cfg: dict[str, Any],
) -> tuple[Any, Any]:
    import torch

    if _SHARED_CACHE["model"] is not None and _SHARED_CACHE["base_name"] == base_model_name:
        return _SHARED_CACHE["model"], _SHARED_CACHE["tokenizer"]

    if _SHARED_CACHE["model"] is not None:
        del _SHARED_CACHE["model"]
        _SHARED_CACHE["model"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model, tok = _build_gated_qwen_model(base_model_name, tokenizer_dir, ckpt_cfg)
    _SHARED_CACHE["model"] = model
    _SHARED_CACHE["tokenizer"] = tok
    _SHARED_CACHE["base_name"] = base_model_name
    _SHARED_CACHE["active_ckpt_key"] = None
    return model, tok


class QwenH2Tier2Classifier:
    """Sklearn-compatible wrapper around locked Task 40.1 Qwen2.5-3B Gated PsyLing checkpoints."""

    classes_ = np.array(["That", "Gia"], dtype=object)

    def __init__(
        self,
        ckpt_path: Path,
        tokenizer_dir: Path | None = None,
        temperature: float = 1.0,
        max_len: int = 512,
        batch_size: int = 4,
    ) -> None:
        import torch

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint Qwen2.5-3B Hướng 2: {ckpt_path}")

        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if list(st.get("psy_feature_names", [])) != PSYLING_FEATURE_NAMES:
            raise ValueError(f"PsyLing feature names mismatch trong {ckpt_path.name}")

        self.ckpt_path = ckpt_path
        self.tokenizer_dir = tokenizer_dir
        self.cfg: dict[str, Any] = dict(st.get("cfg", {}))
        self.base_name = str(self.cfg.get("model_name", "Qwen/Qwen2.5-3B-Instruct"))
        self.temperature = float(temperature)
        self.max_len = int(self.cfg.get("max_len", max_len))
        self.batch_size = int(batch_size)
        self.seed = int(st.get("seed", 2026))
        self.mean_v = np.asarray(st["psy_scaler_mean"], dtype=np.float32)
        self.scale_v = np.asarray(st["psy_scaler_scale"], dtype=np.float32)
        self._ckpt_key = f"{ckpt_path.resolve()}::{self.seed}"
        self.last_gate_means_: np.ndarray | None = None
        del st
        gc.collect()

        model, _ = _get_or_init_shared_model(self.base_name, self.tokenizer_dir, self.cfg)
        self._load_weights_if_needed(model)

    def _load_weights_if_needed(self, model: Any, model_state: dict[str, Any] | None = None) -> None:
        import torch

        if _SHARED_CACHE["active_ckpt_key"] == self._ckpt_key and model_state is None:
            return
        if model_state is None:
            st = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            model_state = st["model_state"]
        _, unexpected = model.load_state_dict(model_state, strict=False)
        if len(unexpected) > 0:
            raise RuntimeError(f"Unexpected state_dict keys in {self.ckpt_path.name}: {unexpected[:5]}")
        _SHARED_CACHE["active_ckpt_key"] = self._ckpt_key

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return `(N, 2)` temperature-calibrated probabilities `[P(That), P(Gia)]`."""
        import torch

        texts = ["" if v is None else str(v) for v in list(X)]
        if not texts:
            return np.empty((0, 2), dtype=float)

        model, tok = _get_or_init_shared_model(self.base_name, self.tokenizer_dir, self.cfg)
        self._load_weights_if_needed(model)

        psy_raw = extract_psyling_features(texts)
        psy_scaled = (psy_raw - self.mean_v) / np.where(self.scale_v == 0.0, 1.0, self.scale_v)
        prompts = [PROMPT_PREFIX + _normalize_text_h2(t) for t in texts]

        logits_list: list[np.ndarray] = []
        gates_list: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(prompts), self.batch_size):
                end = min(start + self.batch_size, len(prompts))
                enc = tok(
                    prompts[start:end],
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to("cuda", non_blocking=True)
                attention_mask = enc["attention_mask"].to("cuda", non_blocking=True)
                psy_t = torch.tensor(psy_scaled[start:end], dtype=torch.float32, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, g_mean, _ = model(input_ids=input_ids, attention_mask=attention_mask, psy=psy_t)
                logits_list.append(logits.float().cpu().numpy())
                gates_list.append(g_mean.float().cpu().numpy())

        all_logits = np.vstack(logits_list)
        self.last_gate_means_ = np.concatenate(gates_list, axis=0)
        p_gia = _logits_to_prob_gia(all_logits, temperature=self.temperature)
        return np.column_stack([1.0 - p_gia, p_gia])


def load_qwen_h2_t2_checkpoint(
    ckpt_path: Path,
    tokenizer_dir: Path | None = None,
    temperature: float = 1.0,
    batch_size: int = 4,
) -> tuple[QwenH2Tier2Classifier, int]:
    """Load a locked Qwen2.5-3B Direction-2 M1/M2 checkpoint and return `(classifier, seed)`."""
    clf = QwenH2Tier2Classifier(
        ckpt_path=ckpt_path,
        tokenizer_dir=tokenizer_dir,
        temperature=temperature,
        batch_size=batch_size,
    )
    return clf, clf.seed
