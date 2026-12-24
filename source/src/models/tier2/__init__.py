"""Tier-2 ML/DL SOTA models for Human_Authentic vs Human_Fake detection (Task 22 & Task 32)."""
from __future__ import annotations

from importlib import import_module
from typing import Any

from .data_utils import (
    coerce_tier2_inputs,
    ensure_repo_imports,
    find_repo_root,
    load_locked_s1_split,
    load_v1_tier2_split,
    make_prediction_frame,
    sha256_file,
)
from .features import (
    PSYLING_SPLITE_TEXT_COLS,
    SPLITE_META_INTERACT_COLS,
    extract_dense_tier2_features,
    extract_psyling_splite_text,
)

# Heavy training / PyTorch / Optuna submodules are resolved lazily so lightweight serving works without torch or optuna.
_TORCH_EXPORTS: dict[str, str] = {
    "HybridFeatureEncoder": ".ml_hybrid",
    "HybridCalibratedSVCClassifier": ".ml_hybrid",
    "HybridLGBMClassifier": ".ml_hybrid",
    "run_optuna_hybrid_lgbm": ".ml_hybrid",
    "run_optuna_hybrid_svc": ".ml_hybrid",
    "BathlaCNNLSTM": ".aspect_cnn_lstm",
    "AspectCNNLSTMClassifier": ".aspect_cnn_lstm",
    "token_aspect_sentiment_flags": ".aspect_cnn_lstm",
    "FocalBCEWithLogitsLoss": ".attr_temporal_inductive",
    "InductiveAttrAttentionNet": ".attr_temporal_inductive",
    "InductiveAttrClassifier": ".attr_temporal_inductive",
    "run_optuna_inductive_attr": ".attr_temporal_inductive",
    "MultiViewMLP": ".multiview_stacking",
    "MultiViewCNN1D": ".multiview_stacking",
    "MultiViewSVDExtractor": ".multiview_stacking",
    "MultiViewStackingClassifier": ".multiview_stacking",
    "fit_torch_view_classifier": ".multiview_stacking",
    "run_optuna_stacking_meta": ".multiview_stacking",
    "WordVocabulary": ".posatt_bilstm",
    "NonNegativeSinusoidalPE": ".posatt_bilstm",
    "HybridAttentionHAM": ".posatt_bilstm",
    "PosAttBiLSTM": ".posatt_bilstm",
    "PosAttBiLSTMClassifier": ".posatt_bilstm",
}


def __getattr__(name: str) -> Any:
    mod_rel = _TORCH_EXPORTS.get(name)
    if mod_rel is not None:
        mod = import_module(mod_rel, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PSYLING_SPLITE_TEXT_COLS",
    "SPLITE_META_INTERACT_COLS",
    "coerce_tier2_inputs",
    "ensure_repo_imports",
    "extract_dense_tier2_features",
    "extract_psyling_splite_text",
    "find_repo_root",
    "load_locked_s1_split",
    "load_v1_tier2_split",
    "make_prediction_frame",
    "sha256_file",
    "HybridFeatureEncoder",
    "HybridCalibratedSVCClassifier",
    "HybridLGBMClassifier",
    "run_optuna_hybrid_lgbm",
    "run_optuna_hybrid_svc",
    *_TORCH_EXPORTS.keys(),
]
