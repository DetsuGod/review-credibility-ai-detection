"""Two-tier hierarchical review moderation pipeline (Task 26, Plan §2.3 & §4)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.serve.preprocess import (
    TIER1_TEXT_COL,
    TIER2_TEXT_COL,
    preprocess,
    tier1_features,
    tier2_features,
)

CLASS_ORDER = ("Human_Authentic", "Human_Fake", "AI_Generated")
PROB_COLS = [f"p_{label}" for label in CLASS_ORDER]

ACTION_MAP = {
    ("AI_Generated", False): ("Chan", "block_ai"),
    ("Human_Fake", False): ("Chan", "block_fake"),
    ("Human_Authentic", False): ("Dang", "allow"),
    ("AI_Generated", True): ("Hang doi", "queue"),
    ("Human_Fake", True): ("Hang doi", "queue"),
    ("Human_Authentic", True): ("Hang doi", "queue"),
}


def predict_positive_proba(model: Any, X: Any, pos_label: Any) -> np.ndarray:
    """Extract P(pos_label | X) from an estimator with `predict_proba` or a callable."""
    if len(X) == 0:
        return np.empty(0, dtype=float)
    if callable(model) and not hasattr(model, "predict_proba"):
        probs = np.asarray(model(X), dtype=float)
        if probs.ndim == 2:
            probs = probs[:, 1]
    elif hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(X), dtype=float)
        if raw.ndim == 1:
            probs = raw
        else:
            classes = list(getattr(model, "classes_", []))
            idx = classes.index(pos_label) if pos_label in classes else (1 if raw.shape[1] > 1 else 0)
            probs = raw[:, idx]
    else:
        raise TypeError(f"Model must implement predict_proba or be callable, got {type(model)!r}")
    return np.clip(probs, 0.0, 1.0)


def route_decision(
    p_ai: np.ndarray,
    p_gia: np.ndarray,
    tau1: float = 0.5,
    tau2: float = 0.5,
    margin_t1: float = 0.0,
    margin_t2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply f(x) threshold rules and grey-zone moderation routing (Plan §2.3 & §4)."""
    if margin_t1 < 0 or margin_t2 < 0:
        raise ValueError("Grey-zone margins must be non-negative.")

    p1 = np.asarray(p_ai, dtype=float)
    p2 = np.asarray(p_gia, dtype=float)

    is_ai = p1 >= tau1
    is_fake = (~is_ai) & (p2 >= tau2)
    y_pred = np.where(is_ai, "AI_Generated", np.where(is_fake, "Human_Fake", "Human_Authentic"))

    # Confident Tier-1 AI rows do not fall into Tier-2's grey zone.
    in_gray_t1 = (margin_t1 > 0) & (p1 >= (tau1 - margin_t1)) & (p1 < (tau1 + margin_t1))
    below_gray_t1 = p1 < (tau1 - margin_t1)
    in_gray_t2 = below_gray_t1 & (margin_t2 > 0) & (p2 >= (tau2 - margin_t2)) & (p2 < (tau2 + margin_t2))
    is_queued = in_gray_t1 | in_gray_t2

    actions = np.empty(len(p1), dtype=object)
    action_codes = np.empty(len(p1), dtype=object)
    for i, (label, queued) in enumerate(zip(y_pred.tolist(), is_queued.tolist())):
        actions[i], action_codes[i] = ACTION_MAP[(label, queued)]
    return y_pred, actions, action_codes


class TwoTierPipeline:
    """Two-tier hierarchical classifier combining Tier-1 AI detector and Tier-2 Fake detector."""

    def __init__(
        self,
        g1: Any,
        g2_meta: Any | None = None,
        g2_text: Any | None = None,
        tau1: float = 0.5,
        tau2: float = 0.5,
        margin_t1: float = 0.0,
        margin_t2: float = 0.0,
        t1_pos_label: Any = "AI",
        t2_pos_label: Any = "Gia",
        t1_input_col: str = TIER1_TEXT_COL,
        t2_text_col: str = TIER2_TEXT_COL,
    ) -> None:
        if g2_meta is None and g2_text is None:
            raise ValueError("Provide at least one Tier-2 model: `g2_meta` or `g2_text`.")
        self.g1 = g1
        self.g2_meta = g2_meta
        self.g2_text = g2_text
        self.tau1 = float(tau1)
        self.tau2 = float(tau2)
        self.margin_t1 = float(margin_t1)
        self.margin_t2 = float(margin_t2)
        self.t1_pos_label = t1_pos_label
        self.t2_pos_label = t2_pos_label
        self.t1_input_col = t1_input_col
        self.t2_text_col = t2_text_col

    def _score_tier2_subset(self, pre: pd.DataFrame, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score Tier-2 rows, falling back to `g2_text` whenever S1 metadata is absent."""
        n = len(pre)
        p_gia = np.full(n, np.nan, dtype=float)
        branch = np.full(n, "skipped_ai", dtype=object)
        if not np.any(mask):
            return p_gia, branch

        has_meta = pre["has_t2_meta"].to_numpy(dtype=bool)
        meta_mask = mask & has_meta if self.g2_meta is not None else np.zeros(n, dtype=bool)
        fallback_mask = mask & (~meta_mask)

        if np.any(meta_mask):
            X_meta = tier2_features(pre.loc[meta_mask])
            p_gia[meta_mask] = predict_positive_proba(self.g2_meta, X_meta, self.t2_pos_label)
            branch[meta_mask] = "meta"

        if np.any(fallback_mask):
            if self.g2_text is None:
                raise ValueError(
                    "Tier-2 metadata is missing for some rows, and no text-only fallback model `g2_text` is configured."
                )
            X_text = pre.loc[fallback_mask, self.t2_text_col]
            p_gia[fallback_mask] = predict_positive_proba(self.g2_text, X_text, self.t2_pos_label)
            branch[fallback_mask] = "fallback_text"

        return p_gia, branch

    def predict(
        self,
        raw_data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        always_score_t2: bool = False,
    ) -> pd.DataFrame:
        """Preprocess input rows and run two-tier prediction with moderation action routing."""
        pre = preprocess(raw_data)
        X_t1 = pre[self.t1_input_col] if self.t1_input_col in pre.columns else tier1_features(pre)
        p_ai = predict_positive_proba(self.g1, X_t1, self.t1_pos_label)

        need_t2 = np.ones(len(pre), dtype=bool) if always_score_t2 else (p_ai < self.tau1)
        p_gia, branch = self._score_tier2_subset(pre, need_t2)

        # Keep routed `t2_branch` accurate even when `always_score_t2=True`.
        if always_score_t2:
            branch = np.where(p_ai >= self.tau1, "skipped_ai", branch)

        p_gia_decision = np.where(np.isnan(p_gia), 0.0, p_gia)
        y_pred, actions, action_codes = route_decision(
            p_ai,
            p_gia_decision,
            tau1=self.tau1,
            tau2=self.tau2,
            margin_t1=self.margin_t1,
            margin_t2=self.margin_t2,
        )

        return pd.DataFrame(
            {
                "review_id": pre["review_id"].to_numpy(),
                "p_ai": p_ai,
                "p_gia": p_gia,
                "y_pred": y_pred,
                "action": actions,
                "action_code": action_codes,
                "t2_branch": branch,
                "word_count": pre["word_count"].to_numpy(),
                "has_t2_meta": pre["has_t2_meta"].to_numpy(dtype=bool),
            },
            index=pre.index,
        )

    def predict_for_eval(self, df: pd.DataFrame, label_col: str = "y_3lop") -> pd.DataFrame:
        """Score labeled rows (`y_3lop` non-null) and format columns for `src.eval.evaluate`."""
        if label_col not in df.columns:
            raise KeyError(f"Evaluation DataFrame must contain '{label_col}'.")
        eval_df = df[df[label_col].notna()].copy()
        preds = self.predict(eval_df, always_score_t2=True)

        p_ai = preds["p_ai"].to_numpy(dtype=float)
        p_gia = np.where(np.isnan(preds["p_gia"].to_numpy(dtype=float)), 0.0, preds["p_gia"].to_numpy(dtype=float))
        p_auth = (1.0 - p_ai) * (1.0 - p_gia)
        p_fake = (1.0 - p_ai) * p_gia

        out = preds.copy()
        out["y_true"] = eval_df[label_col].to_numpy()
        out["p_Human_Authentic"] = p_auth
        out["p_Human_Fake"] = p_fake
        out["p_AI_Generated"] = p_ai
        for col in ("group_id", "product_id", "source", "entity", "polarity", "domain"):
            if col in eval_df.columns:
                out[col] = eval_df[col].to_numpy()
        return out
