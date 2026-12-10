"""Tests for Task 46 (v1): Step 8 Monitoring Plan, 6 Failure Modes, Retraining, Empirical PSI & Page 06."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
REPO_ROOT = SOURCE_CODE.parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.quality.bi_metrics import load_safe_split_df  # noqa: E402
from src.quality.monitoring import (  # noqa: E402
    B8_DIR,
    PSI_ALERT_THRESHOLD,
    PSI_WARN_THRESHOLD,
    assess_monitoring_verdict,
    build_drift_probe_csv,
    compute_drift_metrics,
    evaluate_monitoring_batch,
    get_failure_modes_table,
    get_monitoring_plan_table,
    get_retraining_policy_table,
)


def test_task46_governance_tables_complete() -> None:
    plan = get_monitoring_plan_table()
    assert len(plan) >= 5
    plan_txt = " ".join(plan.astype(str).to_numpy().ravel()).lower()
    assert "0.25" in plan_txt and "kpi-03" in plan_txt

    fm = get_failure_modes_table()
    assert len(fm) >= 5
    fm_txt = " ".join(fm.astype(str).to_numpy().ravel()).lower()
    for kw in ("thời gian", "thiếu dữ liệu", "trôi phân phối", "mất cân bằng", "lệch lĩnh vực"):
        assert kw in fm_txt, f"Missing failure mode keyword: {kw}"

    rt = get_retraining_policy_table()
    assert len(rt) == 3
    rt_txt = " ".join(rt.astype(str).to_numpy().ravel()).lower()
    assert "định kỳ" in rt_txt and "kích hoạt" in rt_txt and "champion" in rt_txt


def test_task46_drift_metrics_and_c10_err7_guard() -> None:
    rng = np.random.default_rng(317)
    ref = pd.Series(rng.normal(100.0, 20.0, size=400))
    same = pd.Series(rng.normal(100.0, 20.0, size=400))
    shifted = pd.Series(rng.normal(240.0, 25.0, size=400))

    m_ok = compute_drift_metrics(ref, same, numeric=True)
    assert m_ok["alert_level"] == "GREEN"
    assert m_ok["psi"] < PSI_WARN_THRESHOLD
    assert 0.0 <= m_ok["jsd"] < 0.05

    m_red = compute_drift_metrics(ref, shifted, numeric=True)
    assert m_red["alert_level"] == "RED"
    assert m_red["psi"] >= PSI_ALERT_THRESHOLD
    assert m_red["ks_pvalue"] < 0.01

    # C10 §9 Error #7: isolated single-hotel PSI > 0.25 without score collapse warns instead of auto-retraining
    v_c10 = assess_monitoring_verdict(max_psi=0.35, n_red=1, n_yellow=0, score_red=False, scope_type="entity", benchmark="v1_opspam")
    assert v_c10["level"] == "YELLOW"
    assert "C10" in v_c10["title"] or "C10" in v_c10["c10_note"]

    # Score distribution PSI >= 0.25 raises RED
    v_red = assess_monitoring_verdict(max_psi=0.40, n_red=1, n_yellow=0, score_red=True, scope_type="upload", benchmark="v1_opspam")
    assert v_red["level"] == "RED"


def test_task46_artifacts_exist_and_schema_valid() -> None:
    expected = [
        B8_DIR / "ID_46_b8_giam_sat_va_che_do_loi_v1.md",
        B8_DIR / "README.md",
        B8_DIR / "t46_monitoring_plan.csv",
        B8_DIR / "t46_failure_modes.csv",
        B8_DIR / "t46_retraining_policy.csv",
        B8_DIR / "t46_train_vs_val_drift.csv",
        B8_DIR / "t46_batch_and_hotel_psi.csv",
        B8_DIR / "t46_prediction_score_drift.csv",
        B8_DIR / "t46_monitoring_summary.json",
        B8_DIR / "t46_psi_batches_and_hotels.png",
        B8_DIR / "t46_score_distribution_and_alerts.png",
    ]
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty Task 46 artifact: {path}"

    bh = pd.read_csv(B8_DIR / "t46_batch_and_hotel_psi.csv")
    assert (bh["axis_type"] == "simulated_batch").sum() == 20
    assert {"hilton", "james", "monaco", "sofitel"}.issubset(set(bh.loc[bh["axis_type"] == "hotel_entity", "slice_name"]))
    assert {"hotel", "restaurant", "doctor"}.issubset(set(bh.loc[bh["axis_type"] == "domain_slice", "slice_name"]))

    sc = pd.read_csv(B8_DIR / "t46_prediction_score_drift.csv")
    assert "p_AI (T1_LR_v1)" in set(sc["score_type"])
    assert "p_Gia (PP2a_HybridSVC)" in set(sc["score_type"])

    doc = json.loads((B8_DIR / "t46_monitoring_summary.json").read_text(encoding="utf-8"))
    assert doc["strict_val_only"] is True
    assert doc["counts"]["failure_modes"] >= 5


def test_task46_live_probe_and_page06_apptest() -> None:
    with pytest.raises(PermissionError):
        load_safe_split_df("test", benchmark="v1_opspam")

    probe = build_drift_probe_csv(benchmark="v1_opspam", scenario="short_caps_shift", seed=317)
    res = evaluate_monitoring_batch(probe, benchmark="v1_opspam", scope_type="upload", score_t2_live=False)
    assert res["max_psi"] >= PSI_ALERT_THRESHOLD
    assert res["n_red"] >= 1

    from streamlit.testing.v1 import AppTest

    at_mon = AppTest.from_file(str(SOURCE_CODE / "demo" / "pages" / "06_Giam_sat.py"), default_timeout=60)
    at_mon.run()
    assert not at_mon.exception
    assert len(at_mon.metric) == 0

    # Switch to batch mode on v1_deception
    at_mon.radio[0].set_value("v1_deception").run()
    assert not at_mon.exception
    at_mon.radio[1].set_value("Theo Lô giả lập 0..9 (`val`)").run()
    assert not at_mon.exception
    at_mon.radio[1].set_value("Theo Khách sạn / Lĩnh vực (`val`)").run()
    assert not at_mon.exception


def test_task46_never_loads_test_or_personal_paths() -> None:
    script_path = SOURCE_CODE / "scripts" / "16_task46_b8_giam_sat_v1.py"
    script_txt = script_path.read_text(encoding="utf-8")
    assert 'load_split("test"' not in script_txt and "load_safe_split_df(\"test\"" not in script_txt
    assert "test.parquet" not in script_txt.replace("test.parquet`", "").replace("`test.parquet`", "")

    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|\\Users\\", re.I)
    for target in [
        SOURCE_CODE / "src" / "quality" / "monitoring.py",
        SOURCE_CODE / "demo" / "pages" / "06_Giam_sat.py",
        script_path,
        B8_DIR / "ID_46_b8_giam_sat_va_che_do_loi_v1.md",
        B8_DIR / "README.md",
    ]:
        assert not pat.search(target.read_text(encoding="utf-8")), f"Forbidden path in {target}"
