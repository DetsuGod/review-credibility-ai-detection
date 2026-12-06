"""Unit tests for Task 14 Tier-2 baselines (`src.eval.baseline_t2`) on v1_opspam & v1_deception."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.eval.baseline_t2 import (  # noqa: E402
    OUT_DIR,
    apply_single_feature_rule,
    fit_single_feature_rule,
    stratified_bootstrap_ci,
)


def test_single_feature_rule_picks_train_threshold_and_applies() -> None:
    tr = pd.Series(
        [
            "i stayed here and my room was great i loved my stay myself",
            "i think my bed and me felt happy i myself recommend",
            "spacious marble lobby clean towels quiet location near lake",
            "helpful staff clean bathroom comfortable bed downtown street",
        ]
        * 5
    )
    y_tr = np.array(["Gia", "Gia", "That", "That"] * 5)
    rule = fit_single_feature_rule(tr, y_tr)
    assert rule["feature"] in {"first_person_ratio", "word_count", "avg_word_len"}
    assert rule["train_macro_f1"] >= 0.85

    yp, p = apply_single_feature_rule(tr, rule)
    assert len(yp) == len(tr) and np.all((p >= 0.0) & (p <= 1.0))


def test_stratified_bootstrap_v1_preserves_strata() -> None:
    df_a = pd.DataFrame(
        {
            "review_id": [f"R_{i}" for i in range(40)],
            "entity": ["hilton"] * 20 + ["monaco"] * 20,
            "y_t2": (["That"] * 10 + ["Gia"] * 10) * 2,
            "y_true": (["That"] * 10 + ["Gia"] * 10) * 2,
            "polarity": (["pos"] * 5 + ["neg"] * 5) * 4,
            "p": ([0.15] * 10 + [0.88] * 10) * 2,
            "y_pred": (["That"] * 10 + ["Gia"] * 10) * 2,
        }
    )
    ci = stratified_bootstrap_ci(df_a, None, ("entity", "y_t2", "polarity"), "macro_f1", n_boot=50, seed_val=317)
    assert ci["n_strata"] == 8
    assert 0.99 <= ci["point"] <= 1.0


def test_task14_outputs_saved_in_src_eval_dir() -> None:
    import json

    summary_path = OUT_DIR / "task14_baseline_v1_summary.json"
    assert summary_path.exists()
    assert (OUT_DIR / "task14_baseline_val_diagnostics.png").exists()
    for b in ("v1_opspam", "v1_deception"):
        assert (OUT_DIR / f"oof_{b}_tfidf_text.parquet").exists()
        assert (OUT_DIR / f"oof_{b}_tfidf_text_polarity.parquet").exists()
        assert (OUT_DIR / f"val_{b}_tfidf_text.parquet").exists()
        assert (OUT_DIR / f"val_{b}_tfidf_text_polarity.parquet").exists()
        assert (OUT_DIR / f"val_{b}_rule.parquet").exists()

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {val}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert summary["ott_4fold_trainval_cv"]["ott_folds_used"] == [1, 2, 4, 5]
    assert summary["cross_domain_opspam_to_deception_non_opspam"]["n_non_opspam_val"] == 247
    assert summary["v1_opspam"]["n_train"] == 959 and summary["v1_opspam"]["n_val"] == 319
    assert summary["v1_deception"]["n_train"] == 1701 and summary["v1_deception"]["n_val"] == 566
