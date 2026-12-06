"""Tests for the two-tier pipeline and moderation routing (Task 26)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.eval import evaluate  # noqa: E402
from src.pipeline import PROB_COLS, TwoTierPipeline, route_decision  # noqa: E402


class _StubModel:
    def __init__(
        self,
        classes: list[str],
        probs_map: dict[str, float] | None = None,
        const: float = 0.5,
    ) -> None:
        self.classes_ = np.asarray(classes, dtype=object)
        self._probs_map = probs_map
        self._const = const

    def predict_proba(self, X: pd.Series | pd.DataFrame) -> np.ndarray:
        if self._probs_map is not None:
            keys = X["review_id"] if isinstance(X, pd.DataFrame) and "review_id" in X.columns else X
            pos = np.array([self._probs_map[str(k)] for k in keys], dtype=float)
        else:
            pos = np.full(len(X), self._const, dtype=float)
        if list(self.classes_)[0] in {"AI", "Gia"}:
            return np.column_stack([pos, 1.0 - pos])
        return np.column_stack([1.0 - pos, pos])


def test_route_decision_thresholds_and_gray_zone() -> None:
    p_ai = np.array([0.90, 0.52, 0.10, 0.20, 0.05])
    p_gia = np.array([0.80, 0.20, 0.85, 0.46, 0.10])

    labels, actions, codes = route_decision(p_ai, p_gia, tau1=0.5, tau2=0.5, margin_t1=0.0, margin_t2=0.0)
    assert list(labels) == ["AI_Generated", "AI_Generated", "Human_Fake", "Human_Authentic", "Human_Authentic"]
    assert list(actions) == ["Chan", "Chan", "Chan", "Dang", "Dang"]
    assert list(codes) == ["block_ai", "block_ai", "block_fake", "allow", "allow"]

    labels_g, actions_g, codes_g = route_decision(p_ai, p_gia, tau1=0.5, tau2=0.5, margin_t1=0.1, margin_t2=0.1)
    assert list(labels_g) == list(labels)
    assert list(actions_g) == ["Chan", "Hang doi", "Chan", "Hang doi", "Dang"]
    assert list(codes_g) == ["block_ai", "queue", "block_fake", "queue", "allow"]


def test_two_tier_pipeline_routes_and_falls_back_when_metadata_missing() -> None:
    raw = pd.DataFrame(
        [
            {"review_id": "R_AI", "text": "Synthetic text", "review_title": "T", "n_helpful": 0, "n_photos": 0},
            {"review_id": "R_META", "text": "Has meta fake", "review_title": "Five stars", "n_helpful": 2, "n_photos": 1},
            {"review_id": "R_NOMETA", "text": "Text only auth", "review_title": None, "n_helpful": np.nan, "n_photos": np.nan},
        ]
    )

    g1 = _StubModel(["Nguoi", "AI"], probs_map={"Synthetic text": 0.88, "Has meta fake": 0.12, "Text only auth": 0.10})
    # Reverse class order to verify class-name lookup works reliably.
    g2_meta = _StubModel(["Gia", "That"], const=0.77)
    g2_text = _StubModel(["That", "Gia"], const=0.22)

    pipe = TwoTierPipeline(g1=g1, g2_meta=g2_meta, g2_text=g2_text, tau1=0.5, tau2=0.5)
    out = pipe.predict(raw)

    assert list(out["y_pred"]) == ["AI_Generated", "Human_Fake", "Human_Authentic"]
    assert list(out["t2_branch"]) == ["skipped_ai", "meta", "fallback_text"]
    assert np.isnan(out.loc[0, "p_gia"])
    assert np.isclose(out.loc[1, "p_gia"], 0.77)
    assert np.isclose(out.loc[2, "p_gia"], 0.22)

    pipe_no_fallback = TwoTierPipeline(g1=g1, g2_meta=g2_meta, g2_text=None)
    with pytest.raises(ValueError, match="g2_text"):
        pipe_no_fallback.predict(raw)


def test_predict_for_eval_drops_s2_or_and_integrates_with_harness() -> None:
    df = pd.DataFrame(
        [
            {"review_id": "S2_CG_1", "source": "S2", "text": "AI gen", "review_title": None, "n_helpful": np.nan, "n_photos": np.nan, "y_3lop": "AI_Generated", "group_id": "C_1"},
            {"review_id": "S2_OR_1", "source": "S2", "text": "Human OR", "review_title": None, "n_helpful": np.nan, "n_photos": np.nan, "y_3lop": None, "group_id": "C_2"},
            {"review_id": "S1_F_1", "source": "S1", "text": "Fake hum", "review_title": "Good", "n_helpful": 1, "n_photos": 0, "y_3lop": "Human_Fake", "group_id": "P_1"},
            {"review_id": "S1_A_1", "source": "S1", "text": "Real hum", "review_title": "Ok", "n_helpful": 0, "n_photos": 0, "y_3lop": "Human_Authentic", "group_id": "P_2"},
        ]
    )

    g1 = _StubModel(["Nguoi", "AI"], probs_map={"AI gen": 0.90, "Fake hum": 0.10, "Real hum": 0.05})
    g2_meta = _StubModel(["That", "Gia"], probs_map={"S1_F_1": 0.85, "S1_A_1": 0.15})
    g2_text = _StubModel(["That", "Gia"], probs_map={"AI gen": 0.50, "Fake hum": 0.75, "Real hum": 0.25})

    pipe = TwoTierPipeline(g1=g1, g2_meta=g2_meta, g2_text=g2_text)
    pred_df = pipe.predict_for_eval(df)
    assert len(pred_df) == 3
    assert "S2_OR_1" not in set(pred_df["review_id"])
    assert np.allclose(pred_df[PROB_COLS].sum(axis=1), 1.0)

    res = evaluate(pred_df, authentic_label="Human_Authentic", prob_cols=PROB_COLS)
    assert res["task_type"] == "multiclass"
    assert res["Macro-F1"] == 1.0
    assert res["FPR_to_oan"] == 0.0


def test_predict_for_eval_v1_text_only_preserves_strata_cols() -> None:
    df = pd.DataFrame(
        [
            {"review_id": "S2_CG_1", "source": "S2", "text": "AI gen", "y_3lop": "AI_Generated", "group_id": "C_1", "entity": "amazon", "polarity": "none", "domain": "product"},
            {"review_id": "S1_F_1", "source": "S1", "text": "Fake hum", "y_3lop": "Human_Fake", "group_id": "H_1", "entity": "hilton", "polarity": "pos", "domain": "hotel"},
            {"review_id": "S1_A_1", "source": "S1", "text": "Real hum", "y_3lop": "Human_Authentic", "group_id": "H_1", "entity": "hilton", "polarity": "neg", "domain": "hotel"},
        ]
    )
    g1 = _StubModel(["Nguoi", "AI"], probs_map={"AI gen": 0.92, "Fake hum": 0.08, "Real hum": 0.04})
    g2_text = _StubModel(["That", "Gia"], probs_map={"AI gen": 0.50, "Fake hum": 0.88, "Real hum": 0.12})

    pipe = TwoTierPipeline(g1=g1, g2_meta=None, g2_text=g2_text)
    pred_df = pipe.predict_for_eval(df)
    assert list(pred_df["t2_branch"]) == ["skipped_ai", "fallback_text", "fallback_text"]
    assert not pred_df["has_t2_meta"].any()
    for col in ("entity", "polarity", "domain"):
        assert col in pred_df.columns
    res = evaluate(pred_df, authentic_label="Human_Authentic", prob_cols=PROB_COLS)
    assert res["Macro-F1"] == 1.0
