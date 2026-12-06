"""Tier-2 ML/DL SOTA models for Human_Authentic vs Human_Fake detection (Task 22 & Task 32)."""
from .aspect_cnn_lstm import AspectCNNLSTMClassifier, BathlaCNNLSTM, token_aspect_sentiment_flags
from .attr_temporal_inductive import (
    FocalBCEWithLogitsLoss,
    InductiveAttrAttentionNet,
    InductiveAttrClassifier,
    run_optuna_inductive_attr,
)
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
from .ml_hybrid import (
    HybridCalibratedSVCClassifier,
    HybridFeatureEncoder,
    HybridLGBMClassifier,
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
from .posatt_bilstm import (
    HybridAttentionHAM,
    NonNegativeSinusoidalPE,
    PosAttBiLSTM,
    PosAttBiLSTMClassifier,
    WordVocabulary,
)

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
    "WordVocabulary",
    "NonNegativeSinusoidalPE",
    "HybridAttentionHAM",
    "PosAttBiLSTM",
    "PosAttBiLSTMClassifier",
    "MultiViewMLP",
    "MultiViewCNN1D",
    "MultiViewSVDExtractor",
    "MultiViewStackingClassifier",
    "fit_torch_view_classifier",
    "run_optuna_stacking_meta",
    "BathlaCNNLSTM",
    "AspectCNNLSTMClassifier",
    "token_aspect_sentiment_flags",
    "FocalBCEWithLogitsLoss",
    "InductiveAttrAttentionNet",
    "InductiveAttrClassifier",
    "run_optuna_inductive_attr",
]
