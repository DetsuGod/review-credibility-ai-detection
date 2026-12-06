"""Tests for Task 22 v1 reproduction loader (`load_v1_tier2_split`) and outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "03_SourceCode"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.models.tier2 import load_v1_tier2_split  # noqa: E402
from src.models.tier2.repro_v1 import OUT_DIR  # noqa: E402
from src.serve.preprocess import FORBIDDEN_LEAK_COLS  # noqa: E402


def test_load_v1_tier2_split_blocks_test_and_preserves_eval_meta() -> None:
    with pytest.raises(PermissionError):
        load_v1_tier2_split("v1_opspam", "test")
    with pytest.raises(PermissionError):
        load_v1_tier2_split("v1_deception", "test")
    with pytest.raises(ValueError):
        load_v1_tier2_split("unknown_bench", "train")

    _, pre_op, meta_op = load_v1_tier2_split("v1_opspam", "val")
    assert len(pre_op) == 319 and meta_op["benchmark"] == "v1_opspam"
    assert all(c not in pre_op.columns for c in FORBIDDEN_LEAK_COLS)
    assert {"review_id", "text_clean", "entity", "polarity", "y_t2", "y_bin"}.issubset(pre_op.columns)

    _, pre_dec, meta_dec = load_v1_tier2_split("v1_deception", "val")
    assert len(pre_dec) == 566 and meta_dec["benchmark"] == "v1_deception"
    assert {"review_id", "text_clean", "domain", "polarity", "y_t2", "y_bin"}.issubset(pre_dec.columns)


def test_task22_v1_artifacts_exist_and_strict_json() -> None:
    sum_path = OUT_DIR / "tier2_task22_v1_summary.json"
    assert sum_path.exists()
    assert (OUT_DIR / "t22_v1_benchmark_summary.csv").exists()
    assert (OUT_DIR / "t22_v1_bootstrap_vs_t14.csv").exists()
    assert (OUT_DIR / "t22_v1_cross_domain_and_ott4fold.csv").exists()
    assert (OUT_DIR / "t22_v1_diagnostics.png").exists()

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {val}")

    doc = json.loads(sum_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert doc["ott_4fold_trainval_cv"]["ott_folds_used"] == [1, 2, 4, 5]
    assert doc["cross_domain_opspam_to_deception_non_opspam"]["n_non_opspam_val"] == 247
    for b in ("v1_opspam", "v1_deception"):
        assert len(doc[b]["models"]) == 6
