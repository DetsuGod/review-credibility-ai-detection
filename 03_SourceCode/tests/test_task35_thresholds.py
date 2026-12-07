"""Tests for Task 35 (v1) threshold configuration and Table 6.3 / comparison artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.paths import RESULTS  # noqa: E402


def test_thresholds_yaml_matches_oof_constraints() -> None:
    cfg_path = SOURCE_CODE / "configs" / "thresholds.yaml"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert doc["data_version"] == "v1-opspam"
    assert doc["selected_on"] == "oof_train_only"
    alpha = doc["constraints"]["max_fpr_to_oan_alpha"]
    assert alpha == 0.10

    for key in (
        "deberta_ce_plus_lr",
        "deberta_ce_plus_hybrid_svc",
        "deberta_cocodet_plus_lr",
        "deberta_cocodet_plus_hybrid_svc",
    ):
        entry = doc["primary_two_tier"][key]
        assert 0.50 <= entry["tau1"] < 1.0
        assert 0.40 <= entry["tau2"] < 1.0
        assert entry["oof_fpr"] <= alpha


def test_task35_summary_has_full_families_and_comparisons() -> None:
    sum_path = RESULTS / "b6_mo_hinh" / "id35_outputs" / "task35_v1_summary.json"
    assert sum_path.exists(), f"Missing {sum_path}"
    doc = json.loads(sum_path.read_text(encoding="utf-8"))
    families = {row["Ho"] for row in doc["full_table_6_3_tier1"]}
    assert len(families) >= 4
    assert "Transformer" in families
    assert "GBDT" in families
    assert len(doc["val_comparison_two_tier_vs_flat"]) >= 8
