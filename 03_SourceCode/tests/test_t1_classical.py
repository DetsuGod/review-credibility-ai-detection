"""Smoke tests for Tier-1 classical/ML model builders (Task 24)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.models.tier1 import (  # noqa: E402
    STYLOMETRY_FEATURE_NAMES,
    extract_pure_text_stylometry,
    make_t1_lightgbm,
    make_t1_linear_svc,
    make_t1_nbsvm,
)


def test_extract_pure_text_stylometry_shape_and_values() -> None:
    feats = extract_pure_text_stylometry(["Hello world!", "This is synthetic text"])
    assert feats.shape == (2, len(STYLOMETRY_FEATURE_NAMES))
    assert feats[0, 0] == 2.0
    assert feats[0, -1] == 1.0  # ends with '!'
    assert feats[1, -1] == 0.0


@pytest.mark.parametrize("builder", [make_t1_nbsvm, make_t1_linear_svc, lambda seed=317: make_t1_lightgbm(seed=seed, svd_components=8)])
def test_t1_classical_models_fit_and_predict_proba(builder) -> None:
    texts = [
        f"Great authentic review number {i} really love using this item daily!" if i % 2 == 0
        else f"This product is amazing and I would recommend this product number {i}"
        for i in range(40)
    ]
    labels = np.array(["Nguoi" if i % 2 == 0 else "AI" for i in range(40)], dtype=object)

    model = builder(seed=317)
    model.fit(texts, labels)
    probs = model.predict_proba(texts[:6])
    assert probs.shape == (6, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)
