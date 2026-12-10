"""Unit & end-to-end verification tests for Task [52] (Demo A5 100% match, A1-A9 checklist, Stage B)."""
from __future__ import annotations

import ast
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CODE = REPO_ROOT / "03_SourceCode"
DEMO_DIR = SOURCE_CODE / "demo"
for p in (SOURCE_CODE, DEMO_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve_service import (  # noqa: E402
    explain_single_review,
    get_default_thresholds,
    get_v1_sample_reviews,
    load_serving_models,
    load_v1_val_sample,
    score_batch_queue,
    simulate_a8_test_threshold_tradeoff,
    verify_a5_final_test_metrics,
    verify_model_locks,
)


def test_task52_all_demo_files_parse_cleanly_and_no_personal_paths() -> None:
    targets = [
        DEMO_DIR / "app.py",
        DEMO_DIR / "serve_service.py",
        DEMO_DIR / "ui_theme.py",
        *sorted((DEMO_DIR / "pages").glob("*.py")),
    ]
    assert len(targets) == 9
    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|\\Users\\", re.I)
    for fp in targets:
        src = fp.read_text(encoding="utf-8")
        ast.parse(src, filename=str(fp))
        assert not pat.search(src), f"Personal path detected in {fp}"

    report = REPO_ROOT / "06_Results" / "b7_danh_gia" / "ID_52_demo_a5_va_checklist_a1_a9_v1.md"
    assert report.exists() and report.stat().st_size > 0
    assert not pat.search(report.read_text(encoding="utf-8"))


def test_task52_a5_recompute_matches_so_lieu_chot_100pct() -> None:
    a5 = verify_a5_final_test_metrics()
    assert a5["status"] == "VERIFIED", f"A5 failed: {a5['message']}"
    assert a5["all_hashes_ok"] is True
    assert a5["all_metrics_ok"] is True
    assert a5["n_metrics_checked"] >= 50
    assert a5["n_metrics_matched"] == a5["n_metrics_checked"]
    assert a5["n_hashes_checked"] >= 13
    assert a5["n_hashes_matched"] == a5["n_hashes_checked"]
    assert len(a5["access_log_rows"]) == 1

    # Missing file still gracefully falls back to LOCKED_PRE_T6
    locked = verify_a5_final_test_metrics(REPO_ROOT / "06_Results" / "__nonexistent_t52__.json")
    assert locked["status"] == "LOCKED_PRE_T6"


def test_task52_a8_threshold_tradeoff_simulator() -> None:
    sim = simulate_a8_test_threshold_tradeoff(tau1=0.50, tau2=0.55, margin_t1=0.05, margin_t2=0.05)
    assert sim["available"] is True
    cur = sim["current"]
    assert abs(cur["Macro_F1"] - 0.92651) < 1e-4
    assert abs(cur["Recall_Fake"] - 0.9375) < 1e-4
    assert abs(cur["FPR_to_oan"] - 0.05063) < 1e-4
    assert cur["Queue_Count"] == 6
    assert len(sim["sweep"]) == 11


def test_task52_a9_end_to_end_demo_walkthrough_under_3_minutes() -> None:
    """Verify full A1-A8 serving flow executes rapidly (well within A9 <= 180s budget)."""
    t0 = time.time()
    locks = verify_model_locks()
    assert any(r["sha_verified"] for r in locks if r["scope"] == "local_ready")

    thresh = get_default_thresholds()
    samples = get_v1_sample_reviews()
    assert len(samples) == 4

    models = load_serving_models(tier1_family="t1_lightgbm_v1", tier2_family="auto", verify_sha=True)
    first_sample = next(iter(samples.values()))
    single = explain_single_review(first_sample, models, tau1=thresh["tau1"], tau2=thresh["tau2"])
    assert "y_pred" in single["prediction"]

    batch = load_v1_val_sample("v1_opspam", n_rows=200, seed=317)
    q = score_batch_queue(batch, models, tau1=thresh["tau1"], tau2=thresh["tau2"], margin_t1=0.05, margin_t2=0.05)
    assert q["summary"]["total"] == 200

    a5 = verify_a5_final_test_metrics()
    assert a5["status"] == "VERIFIED"
    sim = simulate_a8_test_threshold_tradeoff()
    assert sim["available"] is True

    elapsed = time.time() - t0
    assert elapsed < 30.0, f"A9 demo walkthrough compute too slow: {elapsed:.2f}s"
