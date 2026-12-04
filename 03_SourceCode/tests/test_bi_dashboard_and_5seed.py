"""Unit & UI tests for Task 39 (5-seed stability helpers) and Task 43 (Dashboard BI v1)."""
from __future__ import annotations

import importlib.util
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

from src.quality.bi_metrics import (  # noqa: E402
    compute_current_kpis,
    evaluate_live_batch,
    load_kpi_definitions,
    load_safe_split_df,
    olap_rollup_non_additive,
)


def _load_t39_module():
    path = SOURCE_CODE / "scripts" / "05_t2_mldl_5seed.py"
    spec = importlib.util.spec_from_file_location("t39_5seed", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kpi_targets_and_current_cards():
    defs = load_kpi_definitions()
    assert list(defs["kpi_id"]) == ["KPI-01", "KPI-02", "KPI-03", "KPI-04", "KPI-05"]
    cards = compute_current_kpis()
    assert len(cards) == 5
    by_id = {c.kpi_id: c for c in cards}
    assert by_id["KPI-02"].current_value >= 0.80 and by_id["KPI-02"].status == "Dat"
    assert by_id["KPI-05"].current_value >= 0.95


def test_olap_rollup_non_additive_sum_ratio():
    fact = pd.DataFrame(
        {
            "batch_date": ["2026-12-01", "2026-12-01"],
            "is_tp_fake": [90, 1],
            "is_fn_fake": [10, 9],
            "is_fp_authentic": [5, 1],
            "is_tn_authentic": [45, 9],
            "is_queued": [10, 0],
        }
    )
    rolled = olap_rollup_non_additive(fact)
    # Exact sum ratio = (90+1)/(100+10) = 91/110, NOT naive avg (0.90 + 0.10)/2 = 0.50
    assert rolled.loc[0, "recall_fake"] == pytest.approx(91.0 / 110.0)
    assert rolled.loc[0, "fpr_to_oan"] == pytest.approx(6.0 / 60.0)


def test_evaluate_live_batch_calls_score_quality_and_psi():
    with pytest.raises(PermissionError):
        load_safe_split_df("test")

    ref = pd.DataFrame(
        {
            "review_id": [f"S1_ref_{i}" for i in range(40)],
            "source": ["S1"] * 20 + ["S2"] * 20,
            "text": [f"Nice reliable item with {5 + (i % 6)} clean words here" for i in range(40)],
            "rating": [5] * 20 + [4] * 10 + [5] * 10,
            "category_raw": [None] * 20 + ["Books"] * 20,
            "label_raw": ["That"] * 10 + ["Gia"] * 10 + ["CG"] * 10 + ["OR"] * 10,
        }
    )
    dirty_batch = pd.DataFrame(
        {
            "review_id": [f"S2_cur_{i}" for i in range(20)],
            "source": ["S2"] * 20,
            "text": ["Great  product &amp; works nicely"] * 10 + ["Good  quality “review” test"] * 10,
            "rating": [5] * 15 + [4] * 5,
            "category_raw": ["Books_5"] * 20,
            "label_raw": ["CG"] * 10 + ["OR"] * 10,
        }
    )
    res = evaluate_live_batch(dirty_batch, ref_df=ref, near_dup=False)
    comp = res["comparison"].set_index("dimension")
    assert comp.loc["Validity", "after_clean"] > comp.loc["Validity", "before_clean"]
    assert comp.loc["Consistency", "after_clean"] > comp.loc["Consistency", "before_clean"]
    assert "word_count" in set(res["psi_table"]["feature"])
    assert res["overall_gate"] in {"PASS", "WARN", "QUARANTINE"}


def test_streamlit_bi_pages_render_cleanly():
    from streamlit.testing.v1 import AppTest

    at_home = AppTest.from_file(str(SOURCE_CODE / "demo" / "app.py"), default_timeout=30)
    at_home.run()
    assert not at_home.exception
    assert len(at_home.metric) == 5

    at_bi = AppTest.from_file(str(SOURCE_CODE / "demo" / "pages" / "04_BI_KPI_va_CLDL.py"), default_timeout=45)
    at_bi.run()
    assert not at_bi.exception
    assert len(at_bi.metric) == 5


def test_t39_stability_helpers_and_seeds():
    mod = _load_t39_module()
    assert mod.STABILITY_SEEDS == [2026, 2027, 2028, 2029, 2030]

    toy = pd.DataFrame(
        [
            {
                "candidate_id": "m1",
                "model_label": "M1",
                "feature_mode": "text_meta",
                "seed": s,
                "Macro-F1": 0.65 + idx * 0.002,
                "F1_That": 0.50 + idx * 0.002,
                "F1_Gia": 0.80 + idx * 0.002,
                "Balanced Acc": 0.66,
                "PR-AUC": 0.86,
                "ROC-AUC": 0.72,
                "FPR_to_oan": 0.44,
                "ECE": 0.15,
                "checkpoint_sha256": f"sha_{s}",
            }
            for idx, s in enumerate([2026, 2027, 2028, 2029, 2030])
        ]
    )
    summary = mod.summarize_stability_records(toy)
    assert summary.loc[0, "MacroF1_mean"] == pytest.approx(0.654)
    assert summary.loc[0, "MacroF1_std"] == pytest.approx(float(np.std([0.65, 0.652, 0.654, 0.656, 0.658], ddof=1)))
    assert int(summary.loc[0, "rep_seed"]) == 2028


def test_no_personal_paths_in_t39_t43_code():
    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|khánh[/\\]|VS CODE|\\Users\\", re.I)
    targets = [
        SOURCE_CODE / "scripts" / "05_t2_mldl_5seed.py",
        SOURCE_CODE / "src" / "quality" / "bi_metrics.py",
        SOURCE_CODE / "demo" / "app.py",
        *sorted((SOURCE_CODE / "demo" / "pages").glob("*.py")),
    ]
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        assert not pat.search(txt), f"Found forbidden path in {path.relative_to(REPO_ROOT)}"
