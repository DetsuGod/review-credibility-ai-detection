"""Unit tests verifying Task 54 Step-5 demo handoff artifacts for Task 53."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HANDOFF_DIR = ROOT / "06_Results" / "b5_phan_tich_lam_giau" / "ban_giao_demo_task54"


def test_task54_handoff_files_complete_and_valid() -> None:
    expected = [
        "b5_demo_per_tier_d0_d3.csv",
        "b5_demo_2tier_clusters_c0_c5.csv",
        "b5_demo_h1_vs_h2_summary.csv",
        "DIEN_GIAI_BUOC5_CHO_DEMO.md",
    ]
    for fn in expected:
        p = HANDOFF_DIR / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing Task 54 artifact: {p}"

    per_tier = pd.read_csv(HANDOFF_DIR / "b5_demo_per_tier_d0_d3.csv")
    clusters = pd.read_csv(HANDOFF_DIR / "b5_demo_2tier_clusters_c0_c5.csv")
    h12 = pd.read_csv(HANDOFF_DIR / "b5_demo_h1_vs_h2_summary.csv")
    doc = (HANDOFF_DIR / "DIEN_GIAI_BUOC5_CHO_DEMO.md").read_text(encoding="utf-8")

    assert len(per_tier) == 60
    assert len(clusters) == 24
    assert len(h12) == 8
    assert "D0_Raw" in doc and "C5" in doc and "0,9073" in doc
