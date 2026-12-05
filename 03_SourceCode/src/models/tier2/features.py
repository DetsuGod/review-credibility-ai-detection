"""Leak-free Psycholinguistic (Ott 2011 open substitute) and SpLite review-level features."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

from .data_utils import ensure_repo_imports

ensure_repo_imports()
from src.serve.preprocess import TIER2_META_NUM_COLS  # noqa: E402

_WORD_RE = re.compile(r"[A-Za-z']+")
_SENT_RE = re.compile(r"[.!?]+")

_PRON_1SG = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'll", "i'd"}
_PRON_1PL = {"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'll"}
_PRON_2P = {"you", "your", "yours", "yourself", "yourselves", "you're", "you've"}
_PRON_3P = {"he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs"}
_NEGATIONS = {
    "no", "not", "never", "none", "neither", "nor", "nothing", "nowhere", "hardly", "barely",
    "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "shouldn't",
    "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't",
}
_SUPERLATIVES = {
    "best", "worst", "amazing", "awesome", "fantastic", "incredible", "perfect", "excellent",
    "terrible", "horrible", "wonderful", "outstanding", "ultimate", "greatest", "definitely",
    "absolutely", "extremely", "highly", "totally", "completely", "ever", "favorite",
}
_SPATIAL = {
    "here", "there", "inside", "outside", "front", "back", "top", "bottom", "side", "left",
    "right", "under", "over", "above", "below", "near", "around", "through", "between",
    "room", "desk", "bag", "wall", "floor", "hand", "pocket", "home", "kitchen",
}
_TEMPORAL_REAL = {
    "month", "months", "year", "years", "week", "weeks", "day", "days", "hour", "hours",
    "today", "yesterday", "ago", "since", "still", "yet", "already", "purchased", "bought",
    "ordered", "arrived", "stopped", "broke", "lasted", "replaced", "returned", "using",
}
_EXCLUSIVE = {"but", "except", "without", "however", "although", "though", "unless", "instead", "while"}

PSYLING_SPLITE_TEXT_COLS = [
    "psy_wc",
    "psy_char_len",
    "psy_avg_word_len",
    "psy_ttr",
    "psy_sent_count",
    "psy_avg_sent_len",
    "psy_pron_1sg_ratio",
    "psy_pron_1pl_ratio",
    "psy_pron_2p_ratio",
    "psy_pron_3p_ratio",
    "psy_negation_ratio",
    "psy_superlative_ratio",
    "psy_spatial_ratio",
    "psy_temporal_real_ratio",
    "psy_exclusive_ratio",
    "spl_upper_char_ratio",
    "spl_all_caps_word_ratio",
    "spl_digit_ratio",
    "spl_excl_ratio",
    "spl_quest_ratio",
    "spl_comma_ratio",
    "spl_quote_ratio",
]

SPLITE_META_INTERACT_COLS = [
    "meta_title_text_jaccard",
    "meta_title_upper_ratio",
    "meta_title_has_excl",
    "meta_helpful_per_wc",
    "meta_has_photo",
]


def _single_text_features(text: str) -> list[float]:
    n_chars = max(len(text), 1)
    raw_words = _WORD_RE.findall(text)
    n_raw = len(raw_words)
    words_lower = [w.lower() for w in raw_words]
    wc = max(n_raw, 1)

    sents = [s for s in _SENT_RE.split(text) if s.strip()]
    sent_count = max(len(sents), 1)

    c_1sg = sum(w in _PRON_1SG for w in words_lower)
    c_1pl = sum(w in _PRON_1PL for w in words_lower)
    c_2p = sum(w in _PRON_2P for w in words_lower)
    c_3p = sum(w in _PRON_3P for w in words_lower)
    c_neg = sum(w in _NEGATIONS for w in words_lower)
    c_sup = sum(w in _SUPERLATIVES for w in words_lower)
    c_spa = sum(w in _SPATIAL for w in words_lower)
    c_tmp = sum(w in _TEMPORAL_REAL for w in words_lower)
    c_exc = sum(w in _EXCLUSIVE for w in words_lower)

    all_caps = sum(1 for w in raw_words if len(w) >= 2 and w.isupper())
    upper_chars = sum(1 for ch in text if ch.isupper())
    digits = sum(1 for ch in text if ch.isdigit())

    return [
        float(n_raw),
        float(len(text)),
        float(sum(len(w) for w in raw_words) / wc),
        float(len(set(words_lower)) / wc),
        float(sent_count),
        float(n_raw / sent_count),
        float(c_1sg / wc),
        float(c_1pl / wc),
        float(c_2p / wc),
        float(c_3p / wc),
        float(c_neg / wc),
        float(c_sup / wc),
        float(c_spa / wc),
        float(c_tmp / wc),
        float(c_exc / wc),
        float(upper_chars / n_chars),
        float(all_caps / wc),
        float(digits / n_chars),
        float(text.count("!") / n_chars),
        float(text.count("?") / n_chars),
        float(text.count(",") / n_chars),
        float((text.count('"') + text.count("'")) / n_chars),
    ]


def extract_psyling_splite_text(texts: Iterable[str]) -> np.ndarray:
    """Compute 22 leak-free Psycholinguistic + SpLite structural features from `text_clean`."""
    rows = [_single_text_features(t if isinstance(t, str) else "") for t in texts]
    return np.asarray(rows, dtype=np.float32)


def _title_text_jaccard(title: str, text: str) -> float:
    t_toks = {w.lower() for w in _WORD_RE.findall(title) if len(w) >= 2}
    b_toks = {w.lower() for w in _WORD_RE.findall(text) if len(w) >= 2}
    if not t_toks or not b_toks:
        return 0.0
    return float(len(t_toks & b_toks) / len(t_toks | b_toks))


def extract_dense_tier2_features(pre_df: pd.DataFrame, feature_mode: str = "text_only") -> pd.DataFrame:
    """Extract dense numerical feature DataFrame strictly allowed for `feature_mode`."""
    texts = pre_df["text_clean"].fillna("").astype(str).tolist()
    base = pd.DataFrame(extract_psyling_splite_text(texts), columns=PSYLING_SPLITE_TEXT_COLS, index=pre_df.index)
    if feature_mode == "text_only":
        return base
    if feature_mode != "text_meta":
        raise ValueError(f"Unsupported feature_mode={feature_mode!r}; expected 'text_only' or 'text_meta'.")

    for col in TIER2_META_NUM_COLS:
        base[col] = pre_df[col].to_numpy(dtype=np.float32)

    titles = pre_df["title_clean"].fillna("").astype(str).tolist()
    jacc = [_title_text_jaccard(ti, tx) for ti, tx in zip(titles, texts)]
    t_upper = [sum(1 for ch in ti if ch.isupper()) / max(len(ti), 1) for ti in titles]
    t_excl = [1.0 if "!" in ti else 0.0 for ti in titles]

    base["meta_title_text_jaccard"] = np.asarray(jacc, dtype=np.float32)
    base["meta_title_upper_ratio"] = np.asarray(t_upper, dtype=np.float32)
    base["meta_title_has_excl"] = np.asarray(t_excl, dtype=np.float32)
    base["meta_helpful_per_wc"] = (
        base["helpful_log"].to_numpy(dtype=np.float32) / np.maximum(base["text_wc_log"].to_numpy(dtype=np.float32), 1.0)
    )
    base["meta_has_photo"] = (base["photos_log"].to_numpy(dtype=np.float32) > 0).astype(np.float32)
    return base
