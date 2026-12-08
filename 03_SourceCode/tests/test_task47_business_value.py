"""Unit tests cho Task [47] — Quy doi gia tri nghiep vu tren val (10.000 review)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
B7_DIR = REPO_ROOT / "06_Results" / "b7_danh_gia"
OUT_DIR = B7_DIR / "id47_outputs"
REPORT_PATH = B7_DIR / "ID_47_gia_tri_nghiep_vu_v1.md"
HUB_README_PATH = B7_DIR / "README.md"
SCRIPT_PATH = REPO_ROOT / "03_SourceCode" / "scripts" / "14_task47_gia_tri_nghiep_vu.py"


def test_task47_required_artifacts_exist() -> None:
    expected = [
        REPORT_PATH,
        HUB_README_PATH,
        OUT_DIR / "t47_business_value_10k_scenarios.csv",
        OUT_DIR / "t47_cost_sensitivity_ratios.csv",
        OUT_DIR / "t47_business_value_summary.json",
        OUT_DIR / "t47_business_value_cost_analysis.png",
    ]
    for path in expected:
        assert path.exists(), f"Missing Task 47 artifact: {path}"
        assert path.stat().st_size > 0, f"Empty Task 47 artifact: {path}"


def test_task47_scenario_matrix_and_invariants() -> None:
    df = pd.read_csv(OUT_DIR / "t47_business_value_10k_scenarios.csv")
    # 3 prevalence scenarios (5%, 10%, 15%) x 7 moderation systems = 21 rows
    assert sorted(df["prevalence_bad"].unique().tolist()) == [0.05, 0.1, 0.15]
    assert len(df) == 21
    assert (df["batch_n"] == 10000).all()

    df10 = df[df["prevalence_bad"] == 0.10].set_index("system_id")
    # Gray-zone queue on T41 must strictly reduce false accusations & total cost vs T41 Auto
    assert df10.loc["t41_pipeline_grayzone", "auth_fp_total"] < df10.loc["t41_pipeline_auto", "auth_fp_total"]
    assert df10.loc["t41_pipeline_grayzone", "total_cost_cu"] < df10.loc["t41_pipeline_auto", "total_cost_cu"]
    assert df10.loc["t41_pipeline_grayzone", "queue_rate"] <= 0.20

    # SOTA CE + Qwen2.5-3B must satisfy effective FPR <= 10% and beat all automated baselines on cost
    assert df10.loc["sota_t41_ce_plus_t40_qwen3b", "effective_fpr"] <= 0.10
    assert df10.loc["sota_t41_ce_plus_t40_qwen3b", "bad_catch_rate"] >= 0.95
    assert (
        df10.loc["sota_t41_ce_plus_t40_qwen3b", "total_cost_cu"]
        < df10.loc["t41_pipeline_grayzone", "total_cost_cu"]
        < df10.loc["baseline_2tier_t13_t14", "total_cost_cu"]
        < df10.loc["t14_rule_baseline", "total_cost_cu"]
    )


def test_task47_sensitivity_and_summary_json() -> None:
    df_sens = pd.read_csv(OUT_DIR / "t47_cost_sensitivity_ratios.csv")
    # 4 C_FP/C_FN ratios (1, 2, 3, 5) x 7 systems = 28 rows
    assert sorted(df_sens["fp_fn_ratio"].unique().tolist()) == [1.0, 2.0, 3.0, 5.0]
    assert len(df_sens) == 28

    # At symmetric 1:1 cost, SOTA CE + Qwen3B beats even No Moderation
    s1 = df_sens[df_sens["fp_fn_ratio"] == 1.0].set_index("system_id")
    assert s1.loc["sota_t41_ce_plus_t40_qwen3b", "total_cost_cu"] < s1.loc["no_moderation", "total_cost_cu"]

    summary = json.loads((OUT_DIR / "t47_business_value_summary.json").read_text(encoding="utf-8"))
    assert summary["task"] == 47
    assert summary["assumptions"]["batch_n"] == 10000
    assert summary["assumptions"]["prevalence_scenarios"] == [0.05, 0.10, 0.15]
    assert len(summary["system_rates"]) == 7


def test_task47_no_test_parquet_or_personal_paths() -> None:
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    # Script must never open or read test.parquet anywhere in executable code
    for line in script_txt.splitlines():
        low = line.strip().lower()
        if "test.parquet" in low:
            assert any(
                marker in low for marker in ("never touches", "không mở", "khong mo")
            ), f"Unexpected test.parquet reference: {line}"

    for doc in [REPORT_PATH, HUB_README_PATH, SCRIPT_PATH]:
        txt = doc.read_text(encoding="utf-8")
        for forbidden in ["C:\\Users", "c:\\Users", "file:///"]:
            assert forbidden not in txt, f"Personal path {forbidden!r} found in {doc}"
    assert "ID_47_gia_tri_nghiep_vu_v1.md" in HUB_README_PATH.read_text(encoding="utf-8")
