"""Unit tests for Task 32 v1 Optuna helpers and zero-leakage split guarantees."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

SRC_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.models.tier2 import (  # noqa: E402
    HybridCalibratedSVCClassifier,
    InductiveAttrClassifier,
    load_v1_tier2_split,
    run_optuna_hybrid_svc,
    run_optuna_inductive_attr,
)
from src.models.tier2.tune_v1 import OUT_DIR, _scan_oof_threshold  # noqa: E402


def _toy_series() -> tuple[pd.Series, np.ndarray]:
    rng = np.random.default_rng(317)
    tr_txt = [
        f"Loved staying here {i}, clean sheets, quiet room near the station and helpful front desk."
        if i % 2 == 0
        else f"Best hotel ever!! Amazing perfect wonderful luxury {i}! Book right away!"
        for i in range(40)
    ]
    y = np.array([0 if i % 2 == 0 else 1 for i in range(40)], dtype=int)
    idx = rng.permutation(40)
    return pd.Series([tr_txt[k] for k in idx]), y[idx]


def test_optuna_svc_and_inductive_attr_small() -> None:
    x_s, y_b = _toy_series()
    st_svc, df_svc = run_optuna_hybrid_svc(x_s.iloc[:28], y_b[:28], x_s.iloc[28:], y_b[28:], n_trials=2, seed=317)
    assert len(df_svc) == 2
    assert 0.0 <= st_svc.best_value <= 1.0

    clf_svc = HybridCalibratedSVCClassifier(
        feature_mode="text_only",
        C=float(st_svc.best_trial.params["C"]),
        dense_weight=float(st_svc.best_trial.params["dense_weight"]),
        cal_cv=int(st_svc.best_trial.params["cal_cv"]),
        cal_method=str(st_svc.best_trial.params["cal_method"]),
        word_ngram_max=int(st_svc.best_trial.params["word_ngram_max"]),
        word_min_df=int(st_svc.best_trial.params["word_min_df"]),
        char_min_df=int(st_svc.best_trial.params["char_min_df"]),
        seed=317,
    ).fit(x_s.iloc[:28], np.where(y_b[:28] == 1, "Gia", "That"))
    p_svc = clf_svc.predict_proba(x_s.iloc[28:])
    assert p_svc.shape == (12, 2)

    st_attr, df_attr = run_optuna_inductive_attr(x_s.iloc[:28], y_b[:28], x_s.iloc[28:], y_b[28:], n_trials=2, seed=317)
    assert len(df_attr) == 2
    assert 0.0 <= st_attr.best_value <= 1.0

    clf_attr = InductiveAttrClassifier(feature_mode="text_only", lex_svd_dim=16, hidden_dim=16, epochs=2, seed=317).fit(
        x_s.iloc[:28], np.where(y_b[:28] == 1, "Gia", "That")
    )
    assert clf_attr.predict_proba(x_s.iloc[28:]).shape == (12, 2)

    from src.models.tier2 import MultiViewStackingClassifier

    clf_mv = MultiViewStackingClassifier(
        feature_mode="text_only",
        svd_dim=8,
        dl_epochs=2,
        meta_type="lgbm",
        meta_params={"n_estimators": 20, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 3},
        seed=317,
    ).fit(x_s.iloc[:28], np.where(y_b[:28] == 1, "Gia", "That"))
    assert clf_mv.predict_proba(x_s.iloc[28:]).shape == (12, 2)


def test_oof_threshold_scan_bounds() -> None:
    df = pd.DataFrame(
        {
            "y_true": ["That", "That", "Gia", "Gia"],
            "p": [0.1, 0.3, 0.7, 0.9],
        }
    )
    res = _scan_oof_threshold(df)
    assert 0.25 <= res["t_star_oof"] <= 0.75
    assert res["oof_f1_at_t_star"] == pytest.approx(1.0)


def test_v1_test_split_blocked_and_summary_strict_json() -> None:
    for b in ("v1_opspam", "v1_deception"):
        with pytest.raises(PermissionError):
            load_v1_tier2_split(b, "test", allow_test=False)

    sum_path = OUT_DIR / "tier2_task32_v1_summary.json"
    if not sum_path.exists():
        pytest.skip("tier2_task32_v1_summary.json not generated yet")
    doc = json.loads(sum_path.read_text(encoding="utf-8"))
    for b in ("v1_opspam", "v1_deception"):
        assert len(doc[b]["models"]) == 6
        assert len(doc[b]["top2_for_task39"]) == 2
