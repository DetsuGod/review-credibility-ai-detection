"""Enrichment features (E_Nhom, E_HQ) and shared 4-context runner (Task 30, Plan §8.2 & §9)."""
from __future__ import annotations

from src.enrich.features import (
    TIER1_FORBIDDEN_ENRICH_COLS,
    build_e_hq,
    build_e_nhom,
    compute_file_sha256,
    save_enriched_splits,
)
from src.enrich.runner import run_contexts

__all__ = [
    "TIER1_FORBIDDEN_ENRICH_COLS",
    "build_e_hq",
    "build_e_nhom",
    "compute_file_sha256",
    "run_contexts",
    "save_enriched_splits",
]
