"""Enrichment features (E_Nhom, E_HQ) and shared 4-context runner (Task 30, Plan §8.2 & §9, v1)."""
from __future__ import annotations

from src.enrich.features import (
    CLUSTER_CONTINUOUS_COLS,
    CLUSTER_PASS_THROUGH_COLS,
    E_HQ_POLARITY_COLS,
    TIER1_FORBIDDEN_ENRICH_COLS,
    build_e_hq,
    build_e_nhom,
    compute_file_sha256,
    evaluate_e_hq_polarity_oof,
    save_enriched_splits,
)
from src.enrich.runner import run_contexts

__all__ = [
    "CLUSTER_CONTINUOUS_COLS",
    "CLUSTER_PASS_THROUGH_COLS",
    "E_HQ_POLARITY_COLS",
    "TIER1_FORBIDDEN_ENRICH_COLS",
    "build_e_hq",
    "build_e_nhom",
    "compute_file_sha256",
    "evaluate_e_hq_polarity_oof",
    "run_contexts",
    "save_enriched_splits",
]
