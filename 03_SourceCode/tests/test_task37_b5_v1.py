"""Unit tests verifying Task 37 v1 (4 basic contexts D0-D3 x 6 models x 5 seeds) outputs & rules."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "06_Results" / "b5_phan_tich_lam_giau" / "raw_vs_enriched"
SCRIPT = ROOT / "03_SourceCode" / "scripts" / "07_task37_danh_gia_b5_v1.py"


def test_task37_artifacts_complete_and_clean() -> None:
    for fname in [
        "t37_v1_per_seed.csv",
        "t37_v1_summary.csv",
        "t37_v1_best_decision.csv",
        "t37_v1_summary.json",
        "t37_v1_comparison_chart.png",
        "BAO_CAO_TASK37_RAW_VS_ENRICHED.md",
    ]:
        p = OUT_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Task 37 artifact: {p}"

    per_seed = pd.read_csv(OUT_DIR / "t37_v1_per_seed.csv")
    summary = pd.read_csv(OUT_DIR / "t37_v1_summary.csv")
    decision = pd.read_csv(OUT_DIR / "t37_v1_best_decision.csv")
    meta = json.loads((OUT_DIR / "t37_v1_summary.json").read_text(encoding="utf-8"))

    # 6 models x (2 contexts T1 + 4 contexts T2 OpSpam + 4 contexts T2 Deception) = 60 summary rows x 5 seeds = 300 runs
    assert len(summary) == 60
    assert len(per_seed) == 300
    assert len(decision) == 3
    assert meta["seeds"] == [2026, 2027, 2028, 2029, 2030]
    assert "cluster_fake_rate_km" not in meta["e_nhom_cols"]
    assert "cluster_fake_rate_gmm" not in meta["e_nhom_cols"]
    assert len(meta["e_nhom_cols"]) == 6
    assert summary["Macro_F1_mean"].isna().sum() == 0

    # Tier 1 must never include D2_E_HQ or D3_E_Nhom_E_HQ
    t1_ctxs = set(summary[summary["tang"] == "T1"]["context"])
    assert t1_ctxs == {"D0_Raw", "D1_E_Nhom"}


def test_task37_script_never_loads_test_split() -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    assert 'load_split("test"' not in src
    assert "load_split('test'" not in src


def test_task37_2tier_clusters_complete() -> None:
    sm = pd.read_csv(OUT_DIR / "t37_v1_2tier_clusters_summary.csv")
    ps = pd.read_csv(OUT_DIR / "t37_v1_2tier_clusters_per_seed.csv")
    assert len(sm) == 24  # 6 clusters x 4 contexts
    assert len(ps) == 120  # 24 x 5 seeds
    assert (OUT_DIR / "t37_v1_2tier_clusters_chart.png").exists()
    c5_d0 = sm[(sm["cluster_key"] == "C5_SOTA_DeBERTa_Qwen3B") & (sm["context"] == "D0_Raw")].iloc[0]
    assert bool(c5_d0["Pass_KPI01_02_03"]) is True

