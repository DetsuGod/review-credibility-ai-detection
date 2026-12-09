"""Unit tests verifying Task 49 v1 mechanism analysis outputs & zero test leakage."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "06_Results" / "h1_nang_cao" / "phan_tich_vi_sao"
SCRIPT = ROOT / "03_SourceCode" / "scripts" / "09_task49_phan_tich_vi_sao_v1.py"
SCRIPT_H2 = ROOT / "03_SourceCode" / "scripts" / "10_task49_huong2_mechanism_v1.py"


def test_task49_outputs_complete_and_valid() -> None:
    for fname in [
        "t49_ablation_e_nhom_t1.csv",
        "t49_slice_polarity_length_delta.csv",
        "t49_fixed_vs_broken_examples.csv",
        "t49_permutation_importance.csv",
        "t49_acctempo_diagnostic.csv",
        "t49_huong2_mechanism_summary.csv",
        "t49_mechanism_analysis.png",
        "t49_huong2_gate_and_slices.png",
        "t49_summary.json",
        "BAO_CAO_PHAN_TICH_VI_SAO_TASK49.md",
    ]:
        p = OUT_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing Task 49 output: {p}"

    ab = pd.read_csv(OUT_DIR / "t49_ablation_e_nhom_t1.csv")
    sl = pd.read_csv(OUT_DIR / "t49_slice_polarity_length_delta.csv")
    ex = pd.read_csv(OUT_DIR / "t49_fixed_vs_broken_examples.csv")
    pm = pd.read_csv(OUT_DIR / "t49_permutation_importance.csv")
    h2 = pd.read_csv(OUT_DIR / "t49_huong2_mechanism_summary.csv")
    meta = json.loads((OUT_DIR / "t49_summary.json").read_text(encoding="utf-8"))
    report = (OUT_DIR / "BAO_CAO_PHAN_TICH_VI_SAO_TASK49.md").read_text(encoding="utf-8")

    assert len(ab) == 8
    assert len(sl) == 18  # 3 len bins x 2 T1 models + 6 cells x 2 T2 benchmarks
    assert {"fixed", "broken"}.issubset(set(ex["case_type"]))
    assert len(pm) == 20  # 10 features x 2 T2 benchmarks
    assert len(h2) == 8
    assert meta["task"] == 49
    assert meta["version"] == "v1_full_h1_and_h2"
    assert "CHỜ `M1/M2`" not in report
    assert "Sẽ điền bổ sung" not in report


def test_task49_never_opens_test_split() -> None:
    for script in (SCRIPT, SCRIPT_H2):
        src = script.read_text(encoding="utf-8")
        assert re.search(r"load_split\([\"']test", src) is None
        assert re.search(r"read_parquet\([^)]*test", src) is None
