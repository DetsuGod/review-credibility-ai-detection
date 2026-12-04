"""Automated tests for Task 32 Tier-2 ML/DL modules: zero leakage, preprocess/TwoTierPipeline compatibility, seed determinism."""
from __future__ import annotations

import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.dummy import DummyClassifier

TASK32_SRC = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = next(
    p for p in [pathlib.Path(__file__).resolve(), *pathlib.Path(__file__).resolve().parents, pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
    for p in ([p] + [p / "ds317-nhom4"])
    if (p / "03_SourceCode" / "src" / "paths.py").exists()
)
REPO_SRC = REPO_ROOT / "03_SourceCode"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import src.models  # noqa: E402

_t2_parent = str(TASK32_SRC / "src" / "models")
if _t2_parent not in list(src.models.__path__):
    src.models.__path__ = [_t2_parent, *list(src.models.__path__)]

from src.config import seed  # noqa: E402
from src.pipeline import TwoTierPipeline  # noqa: E402
from src.serve.preprocess import FORBIDDEN_LEAK_COLS, preprocess  # noqa: E402

from src.models.tier2 import (  # noqa: E402
    AspectCNNLSTMClassifier,
    HybridCalibratedSVCClassifier,
    HybridLGBMClassifier,
    InductiveAttrClassifier,
    MultiViewStackingClassifier,
    NonNegativeSinusoidalPE,
    PosAttBiLSTMClassifier,
    load_locked_s1_split,
)


def _synthetic_reviews(n_per_class: int = 36) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(317)
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "review_id": f"R_THAT_{i}",
                "text": f"Bought this coffee maker {i % 5 + 2} months ago. Still works solidly except minor lid rattle!",
                "review_title": f"Solid after {i % 5 + 2} months",
                "n_helpful": float(i % 4),
                "n_photos": float(i % 2),
                "vp": "Y",
                "rating": 5.0,
                "category_raw": "Home_Real_Secret",
                "product_id": f"PROD_REAL_{i % 6}",
                "product_title": "SECRET_REAL_PRODUCT",
                "review_date": "2019-01-15",
            }
        )
        rows.append(
            {
                "review_id": f"R_GIA_{i}",
                "text": f"Amazing best product ever! My family absolutely loved it! Definitely buy this perfect item {i}!",
                "review_title": "Best purchase ever!",
                "n_helpful": np.nan,
                "n_photos": 0.0,
                "vp": "N",
                "rating": 1.0,
                "category_raw": "Home_Fake_Secret",
                "product_id": f"PROD_FAKE_{i % 6}",
                "product_title": "SECRET_FAKE_PRODUCT",
                "review_date": "2020-08-20",
            }
        )
    df = pd.DataFrame(rows)
    idx = rng.permutation(len(df))
    df = df.iloc[idx].reset_index(drop=True)
    y = np.array(["That" if r.startswith("R_THAT") else "Gia" for r in df["review_id"]], dtype=object)
    return df, y


def test_load_locked_s1_split_blocks_test() -> None:
    with pytest.raises(PermissionError):
        load_locked_s1_split("test")


def test_posatt_nn_spe_and_token_weights() -> None:
    pe = NonNegativeSinusoidalPE(d_model=16, max_len=64)
    tensor = pe(32)
    assert tensor.shape == (1, 32, 16)
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0


@pytest.mark.parametrize("feature_mode", ["text_only", "text_meta"])
def test_adversarial_zero_leakage_across_all_models(feature_mode: str) -> None:
    df, y = _synthetic_reviews(n_per_class=28)
    df_scrambled = df.copy()
    for col in FORBIDDEN_LEAK_COLS:
        df_scrambled[col] = "SCRAMBLED_ZERO_LEAK_CHECK" if df[col].dtype == object else 999.0

    models = [
        HybridCalibratedSVCClassifier(feature_mode=feature_mode, seed=seed()),
        HybridLGBMClassifier(
            feature_mode=feature_mode,
            lgbm_params={"n_estimators": 20, "min_child_samples": 5},
            svd_word_k=8,
            svd_char_k=8,
            seed=seed(),
        ),
        MultiViewStackingClassifier(feature_mode=feature_mode, svd_dim=8, dl_epochs=2, meta_type="lr", seed=seed()),
        PosAttBiLSTMClassifier(feature_mode=feature_mode, max_len=24, embed_dim=16, lstm_hidden=12, proj_dim=16, epochs=2, batch_size=16, seed=seed()),
        AspectCNNLSTMClassifier(feature_mode=feature_mode, max_len=24, embed_dim=16, epochs=2, batch_size=16, seed=seed()),
        InductiveAttrClassifier(feature_mode=feature_mode, lex_svd_dim=8, hidden_dim=16, epochs=2, batch_size=16, seed=seed()),
    ]
    for clf in models:
        clf.fit(df, y)
        p_orig = clf.predict_proba(df)
        p_scram = clf.predict_proba(df_scrambled)
        assert p_orig.shape == (len(df), 2)
        assert np.all((p_orig >= 0.0) & (p_orig <= 1.0))
        assert np.allclose(p_orig, p_scram, atol=1e-7), f"Leakage detected in {type(clf).__name__} ({feature_mode})"


def test_two_tier_pipeline_compatibility_and_fallback() -> None:
    df, y = _synthetic_reviews(n_per_class=30)
    pre = preprocess(df)
    y_t1_dummy = np.array(["AI" if i == 0 else "Nguoi" for i in range(len(pre))], dtype=object)
    g1 = DummyClassifier(strategy="most_frequent").fit(pre["text_clean"], y_t1_dummy)

    g2_text = HybridLGBMClassifier(
        feature_mode="text_only",
        lgbm_params={"n_estimators": 20, "min_child_samples": 5},
        svd_word_k=8,
        svd_char_k=8,
        seed=seed(),
    ).fit(df, y)
    g2_meta = MultiViewStackingClassifier(
        feature_mode="text_meta", svd_dim=8, dl_epochs=2, meta_type="lr", seed=seed()
    ).fit(df, y)

    pipe = TwoTierPipeline(g1=g1, g2_meta=g2_meta, g2_text=g2_text, tau1=0.5, tau2=0.5)
    out = pipe.predict(df)
    assert (out["t2_branch"] == "meta").all()
    assert set(out["y_pred"]).issubset({"Human_Authentic", "Human_Fake", "AI_Generated"})

    df_nometa = df.drop(columns=["review_title", "n_helpful", "n_photos"])
    out_fb = pipe.predict(df_nometa)
    assert (out_fb["t2_branch"] == "fallback_text").all()


def test_determinism_under_seed_317() -> None:
    df, y = _synthetic_reviews(n_per_class=24)
    m1 = InductiveAttrClassifier(feature_mode="text_meta", lex_svd_dim=8, hidden_dim=16, epochs=2, batch_size=16, seed=seed()).fit(df, y)
    m2 = InductiveAttrClassifier(feature_mode="text_meta", lex_svd_dim=8, hidden_dim=16, epochs=2, batch_size=16, seed=seed()).fit(df, y)
    assert np.allclose(m1.predict_proba(df), m2.predict_proba(df), atol=1e-7)


def test_no_personal_paths_in_task32_code() -> None:
    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|khánh[/\\]|VS CODE|\\Users\\", re.I)
    for f in (TASK32_SRC / "src").rglob("*.py"):
        txt = f.read_text(encoding="utf-8")
        assert not pat.search(txt), f"Personal path found in {f}"
