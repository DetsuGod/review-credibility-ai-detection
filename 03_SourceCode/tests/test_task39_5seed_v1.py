"""Unit tests for Task 39 v1 5-seed stability script and artifacts."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

SRC_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def test_task39_v1_artifacts_and_20_lock_hashes() -> None:
    lock_path = REPO_ROOT / "05_Model" / "tier2" / "stability_5seed_lock.json"
    out_dir = REPO_ROOT / "06_Results" / "b6_mo_hinh" / "id39_outputs"
    assert lock_path.exists()
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    assert len(lock_doc) == 20

    sum_df = pd.read_csv(out_dir / "t39_v1_stability_summary.csv")
    assert len(sum_df) == 4
    assert set(sum_df["benchmark"]) == {"v1_opspam", "v1_deception"}
    for col in ("candidate_id", "MacroF1_mean", "FPR_mean", "ens_MacroF1", "Sig_vs_T14"):
        assert col in sum_df.columns
