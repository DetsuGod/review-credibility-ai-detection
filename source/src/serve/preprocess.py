"""Shared text and metadata preprocessing for training, evaluation, and serving."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.quality.dq import normalize_text
import numpy as np
import pandas as pd

TIER1_TEXT_COL = "text_clean"
TIER2_TEXT_COL = "text_clean"
TIER2_TITLE_COL = "title_clean"
TIER2_META_NUM_COLS = [
    "text_wc_log",
    "title_wc_log",
    "title_missing",
    "helpful_log",
    "photos_log",
    "helpful_missing",
]
TIER2_FEATURE_COLS = [
    "review_id",
    TIER2_TEXT_COL,
    TIER2_TITLE_COL,
    "word_count",
    *TIER2_META_NUM_COLS,
]
PREPROCESS_OUTPUT_COLS = [*TIER2_FEATURE_COLS, "has_t2_meta"]

# Columns banned from model inputs due to label/source/entity/time leakage (Task 10 & 12).
FORBIDDEN_LEAK_COLS = (
    "vp",
    "rating",
    "category_raw",
    "product_id",
    "product_title",
    "review_date",
)


def preprocess_text(value: Any) -> str:
    """Normalize a single text value consistently across train, eval, and serving."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    return str(normalize_text(str(value)))


def preprocess_text_series(series: pd.Series) -> pd.Series:
    """Apply `preprocess_text` elementwise while preserving the Series index."""
    return pd.Series([preprocess_text(v) for v in series.tolist()], index=series.index, dtype="object")


def _coerce_frame(data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, Mapping):
        return pd.DataFrame([dict(data)])
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return pd.DataFrame([dict(row) for row in data])
    raise TypeError(f"Unsupported input type for preprocess: {type(data)!r}")


def _numeric_col_or_nan(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def preprocess(
    data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    require_text: bool = True,
) -> pd.DataFrame:
    """Transform raw review rows into leakage-free Tier-1 and Tier-2 model features.

    Deterministic and row-independent so batch training/evaluation and single-row
    serving produce bit-for-bit identical outputs (Plan §11.3 A2 & C7 §7.5).
    """
    df = _coerce_frame(data)
    if require_text and "text" not in df.columns:
        raise KeyError("Input data must contain a 'text' column.")

    out = pd.DataFrame(index=df.index)
    if "review_id" in df.columns:
        out["review_id"] = df["review_id"]
    else:
        out["review_id"] = [f"SERVE_{i}" for i in range(len(df))]

    raw_text = df["text"] if "text" in df.columns else pd.Series("", index=df.index, dtype="object")
    raw_title = (
        df["review_title"] if "review_title" in df.columns else pd.Series(pd.NA, index=df.index, dtype="object")
    )

    out[TIER2_TEXT_COL] = preprocess_text_series(raw_text)
    out[TIER2_TITLE_COL] = preprocess_text_series(raw_title)

    word_counts = out[TIER2_TEXT_COL].str.split().str.len().astype(int)
    title_word_counts = out[TIER2_TITLE_COL].str.split().str.len().astype(int)

    title_absent = raw_title.isna() | (out[TIER2_TITLE_COL] == "")
    helpful_num = _numeric_col_or_nan(df, "n_helpful")
    photos_num = _numeric_col_or_nan(df, "n_photos")

    out["word_count"] = word_counts
    out["text_wc_log"] = np.log1p(word_counts.astype(float))
    out["title_wc_log"] = np.log1p(title_word_counts.astype(float))
    out["title_missing"] = title_absent.astype(float)
    out["helpful_log"] = np.log1p(helpful_num.fillna(0.0).clip(lower=0.0))
    out["photos_log"] = np.log1p(photos_num.fillna(0.0).clip(lower=0.0))
    out["helpful_missing"] = helpful_num.isna().astype(float)
    out["has_t2_meta"] = (~title_absent) | helpful_num.notna() | photos_num.notna()
    return out


def tier1_features(pre_df: pd.DataFrame) -> pd.Series:
    """Return text-only Tier-1 input series from a preprocessed DataFrame."""
    return pre_df[TIER1_TEXT_COL]


def tier2_features(pre_df: pd.DataFrame) -> pd.DataFrame:
    """Return Tier-2 text + valid S1 metadata columns from a preprocessed DataFrame."""
    return pre_df[TIER2_FEATURE_COLS].copy()
