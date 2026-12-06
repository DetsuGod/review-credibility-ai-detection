"""Tests for shared train/eval/serve preprocessing (Task 26 & Plan §11.3 A2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.paths import PROCESSED_DATA  # noqa: E402
from src.serve.preprocess import (  # noqa: E402
    FORBIDDEN_LEAK_COLS,
    PREPROCESS_OUTPUT_COLS,
    TIER2_META_NUM_COLS,
    preprocess,
    tier1_features,
    tier2_features,
)


def test_preprocess_normalizes_text_and_excludes_leak_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "review_id": "R1",
                "text": "Great\n\n&amp; \u201cfast\u201d   delivery\t!",
                "review_title": " \u2018Awesome\u2019 &lt;item&gt; ",
                "rating": 5,
                "vp": "N",
                "category_raw": "Electronics",
                "product_id": "B001",
                "product_title": "Leak Title",
                "review_date": "2020-05-01",
                "n_helpful": 3.0,
                "n_photos": 1.0,
            },
            {
                "review_id": "R2",
                "text": "Short text",
                "review_title": None,
                "n_helpful": np.nan,
                "n_photos": np.nan,
            },
        ]
    )

    out = preprocess(df)
    assert list(out.columns) == PREPROCESS_OUTPUT_COLS
    for col in FORBIDDEN_LEAK_COLS:
        assert col not in out.columns

    assert out.loc[0, "text_clean"] == 'Great & "fast" delivery !'
    assert out.loc[0, "title_clean"] == "'Awesome' <item>"
    assert out.loc[0, "word_count"] == 5
    assert out.loc[0, "title_missing"] == 0.0
    assert out.loc[0, "helpful_missing"] == 0.0
    assert np.isclose(out.loc[0, "helpful_log"], np.log1p(3.0))
    assert bool(out.loc[0, "has_t2_meta"]) is True

    assert out.loc[1, "title_clean"] == ""
    assert out.loc[1, "title_missing"] == 1.0
    assert out.loc[1, "helpful_missing"] == 1.0
    assert out.loc[1, "helpful_log"] == 0.0
    assert out.loc[1, "photos_log"] == 0.0
    assert bool(out.loc[1, "has_t2_meta"]) is False


def test_preprocess_accepts_dict_and_missing_optional_columns() -> None:
    out = preprocess({"text": "Nice  product &amp; works well"})
    assert len(out) == 1
    assert out.loc[0, "review_id"] == "SERVE_0"
    assert out.loc[0, "text_clean"] == "Nice product & works well"
    assert out.loc[0, "word_count"] == 5
    assert out.loc[0, "title_missing"] == 1.0
    assert out.loc[0, "helpful_missing"] == 1.0
    assert bool(out.loc[0, "has_t2_meta"]) is False

    t1 = tier1_features(out)
    t2 = tier2_features(out)
    assert t1.iloc[0] == "Nice product & works well"
    assert all(c in t2.columns for c in TIER2_META_NUM_COLS)


def test_preprocess_batch_matches_single_row_serve_500_rows() -> None:
    v1_path = PROCESSED_DATA / "v1_opspam" / "train.parquet"
    train_path = v1_path if v1_path.exists() else (PROCESSED_DATA / "train.parquet")
    if not train_path.exists():
        pytest.skip("train.parquet not present locally")

    df = pd.read_parquet(train_path).head(500).reset_index(drop=True)
    batch_out = preprocess(df)

    # Simulate serving: iterate row by row using only non-leaky serving columns present in dataset.
    serve_cols = [c for c in ("review_id", "text", "review_title", "n_helpful", "n_photos") if c in df.columns]
    serve_out = pd.concat(
        [preprocess(df.loc[i, serve_cols].to_dict()) for i in range(len(df))],
        ignore_index=True,
    )

    pd.testing.assert_frame_equal(batch_out.reset_index(drop=True), serve_out, check_dtype=True)
