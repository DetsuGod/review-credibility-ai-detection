"""Tier-1 classical/ML model builders (AI vs Human, text-only, Task 24)."""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

STYLOMETRY_FEATURE_NAMES = [
    "word_count",
    "log_word_count",
    "char_count",
    "avg_word_len",
    "upper_ratio",
    "digit_ratio",
    "excl_ratio",
    "quest_ratio",
    "period_ratio",
    "comma_ratio",
    "type_token_ratio",
    "has_terminal_punct",
]


def extract_pure_text_stylometry(texts) -> np.ndarray:
    """Compute 12 pure text-only stylometric features without any source metadata."""
    rows: list[list[float]] = []
    for raw in texts:
        s = "" if raw is None else str(raw)
        n_char = len(s)
        words = s.split()
        n_word = len(words)
        denom_c = float(max(n_char, 1))
        avg_wlen = float(sum(len(w) for w in words) / max(n_word, 1))
        ttr = float(len({w.lower() for w in words}) / max(n_word, 1)) if n_word else 0.0
        upper = sum(1 for ch in s if ch.isupper()) / denom_c
        digit = sum(1 for ch in s if ch.isdigit()) / denom_c
        excl = s.count("!") / denom_c
        quest = s.count("?") / denom_c
        period = s.count(".") / denom_c
        comma = s.count(",") / denom_c
        term = 1.0 if s.endswith((".", "!", "?")) else 0.0
        rows.append(
            [
                float(n_word),
                float(np.log1p(n_word)),
                float(n_char),
                avg_wlen,
                upper,
                digit,
                excl,
                quest,
                period,
                comma,
                ttr,
                term,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class TextStylometryTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer converting normalized texts into stylometry arrays."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        return extract_pure_text_stylometry(X)


class NBLogRatioTransformer(BaseEstimator, TransformerMixin):
    """Weight document-term features by Naive Bayes log-count ratio (NBSVM)."""

    def __init__(self, pos_label: str = "AI", alpha: float = 1.0) -> None:
        self.pos_label = pos_label
        self.alpha = float(alpha)

    def fit(self, X, y):
        y_arr = np.asarray(y)
        pos_mask = y_arr == self.pos_label
        if not np.any(pos_mask) or np.all(pos_mask):
            raise ValueError(f"Both classes required for NBLogRatioTransformer (pos_label={self.pos_label!r}).")
        X_mat = X if sparse.issparse(X) else np.asarray(X, dtype=float)
        p = self.alpha + np.asarray(X_mat[pos_mask].sum(axis=0)).ravel()
        q = self.alpha + np.asarray(X_mat[~pos_mask].sum(axis=0)).ravel()
        p_norm = p / p.sum()
        q_norm = q / q.sum()
        self.r_ = np.log(p_norm / q_norm)
        return self

    def transform(self, X):
        if sparse.issparse(X):
            return X.multiply(self.r_)
        return np.asarray(X, dtype=float) * self.r_


class DenseArrayTransformer(BaseEstimator, TransformerMixin):
    """Ensure FeatureUnion output is a dense float32 array for LightGBM."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        return X.toarray().astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32)


class NBSVMClassifier(BaseEstimator, ClassifierMixin):
    """NBSVM-style classifier combining TF-IDF NB log-count ratio and LogisticRegression."""

    def __init__(
        self,
        pos_label: str = "AI",
        alpha: float = 1.0,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 317,
    ) -> None:
        self.pos_label = pos_label
        self.alpha = alpha
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.pipe_ = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("nb", NBLogRatioTransformer(pos_label=self.pos_label, alpha=self.alpha)),
                (
                    "clf",
                    LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.random_state),
                ),
            ]
        )
        self.pipe_.fit(X, y)
        self.classes_ = self.pipe_.named_steps["clf"].classes_
        return self

    def predict(self, X):
        return self.pipe_.predict(X)

    def predict_proba(self, X):
        return self.pipe_.predict_proba(X)


def make_t1_lr_baseline(seed: int = 317) -> Pipeline:
    """Baseline TF-IDF (1-2 gram) + LogisticRegression for Tier 1."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )


def make_t1_nbsvm(seed: int = 317, C: float = 1.0, alpha: float = 1.0) -> NBSVMClassifier:
    """Build Salminen et al. (2022) inspired NBSVM pipeline for Tier 1."""
    return NBSVMClassifier(pos_label="AI", alpha=alpha, C=C, max_iter=1000, random_state=seed)


def make_t1_linear_svc(seed: int = 317, C: float = 1.0, cv: int = 3) -> Pipeline:
    """Build TF-IDF (1-2 gram) + Calibrated LinearSVC pipeline for Tier 1."""
    base_svc = LinearSVC(C=C, random_state=seed, max_iter=3000)
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(base_svc, method="sigmoid", cv=cv)),
        ]
    )


def make_t1_lightgbm(seed: int = 317, svd_components: int = 128) -> Pipeline:
    """Build TF-IDF SVD + pure text stylometry + LightGBM binary classifier for Tier 1."""
    tfidf_svd = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=svd_components, random_state=seed)),
        ]
    )
    features = FeatureUnion(
        [
            ("svd", tfidf_svd),
            ("stylometry", TextStylometryTransformer()),
        ]
    )
    return Pipeline(
        [
            ("feat", features),
            ("dense", DenseArrayTransformer()),
            (
                "clf",
                LGBMClassifier(
                    objective="binary",
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=63,
                    subsample_for_bin=50000,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
