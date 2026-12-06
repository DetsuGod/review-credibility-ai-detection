"""Build leak-free OOF enrichment feature tables E_Nhom and E_HQ (Task 30, Plan §8.2, v1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from src.config import seed as _config_seed
from src.data.split import content_sha256
from src.paths import ROOT
from src.serve.preprocess import preprocess_text_series

TIER1_FORBIDDEN_ENRICH_COLS = frozenset(
    {
        "rating_dev",
        "iqr_rating_flag",
        "rating_pred_oof",
        "rating_resid",
        "rating_abs_resid",
        "rating_prod_dev",
        "cluster_fake_rate_km",
        "cluster_fake_rate_gmm",
        "pol_prob_oof",
        "pol_conf_oof",
        "pol_entropy_oof",
        "pol_resid",
        "pol_abs_resid",
    }
)

# Continuous cluster/outlier features recommended by Task 29 (stable across folds even when
# KMeans cluster IDs fluctuate on small OpSpam train, km_trung_id_min=0.47).
CLUSTER_CONTINUOUS_COLS = [
    "km_dist",
    "gmm_maxprob",
    "if_score",
    "lof_score",
    "len_log",
    "iqr_len_flag",
]

CLUSTER_PASS_THROUGH_COLS = [
    "km_cluster",
    "km_dist",
    "gmm_cluster",
    "gmm_maxprob",
    "gmm_p0",
    "gmm_p1",
    "gmm_p2",
    "gmm_p3",
    "gmm_p4",
    "gmm_p5",
    "gmm_p6",
    "gmm_p7",
    "gmm_p8",
    "if_score",
    "lof_score",
    "len_log",
    "iqr_len_flag",
]

E_HQ_POLARITY_COLS = [
    "pol_prob_oof",
    "pol_conf_oof",
    "pol_entropy_oof",
]

_FLOAT_ROUND_DECIMALS = 10


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _round_floats(df: pd.DataFrame, decimals: int = _FLOAT_ROUND_DECIMALS) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=[np.floating]).columns:
        out[col] = np.round(out[col].to_numpy(dtype=float), decimals)
    return out


def _filter_by_scope(cl_df: pd.DataFrame, pham_vi: str | None) -> pd.DataFrame:
    if pham_vi is None or "pham_vi" not in cl_df.columns:
        return cl_df
    sub = cl_df[cl_df["pham_vi"] == pham_vi].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No cluster rows found for pham_vi={pham_vi!r}.")
    return sub


def _smoothed_fake_rate_map(
    cluster_ids: pd.Series,
    y_t2: pd.Series,
    smoothing: float = 10.0,
) -> tuple[dict[Any, float], float]:
    """Compute Laplace/m-estimate smoothed P(y_t2 == 'Gia' | cluster_id) on S1 rows."""
    valid_mask = y_t2.isin(["That", "Gia"])
    if not valid_mask.any():
        return {}, 0.5
    is_fake = (y_t2[valid_mask] == "Gia").astype(float)
    global_rate = float(is_fake.mean())

    tmp = pd.DataFrame({"cid": cluster_ids[valid_mask].values, "fake": is_fake.values})
    grp = tmp.groupby("cid", dropna=False)["fake"].agg(["sum", "count"])
    rate_map: dict[Any, float] = {}
    for cid, row in grp.iterrows():
        rate_map[cid] = float((row["sum"] + smoothing * global_rate) / (row["count"] + smoothing))
    return rate_map, global_rate


def _apply_rate_map(cluster_ids: pd.Series, rate_map: dict[Any, float], fallback: float) -> np.ndarray:
    return np.asarray([rate_map.get(cid, fallback) for cid in cluster_ids.tolist()], dtype=float)


def build_e_nhom(
    df_train: pd.DataFrame,
    cluster_train: pd.DataFrame,
    df_val: pd.DataFrame | None = None,
    cluster_val: pd.DataFrame | None = None,
    df_test: pd.DataFrame | None = None,
    cluster_test: pd.DataFrame | None = None,
    smoothing: float = 10.0,
    pham_vi: str | None = None,
    include_fake_rate: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build E_Nhom features strictly OOF on train, and using full-train stats on val/test.

    Parameters
    ----------
    pham_vi:
        Scope name matching Task 29 ``cluster_oof.parquet`` (e.g. ``T1_S2_v1_opspam``,
        ``T2_v1_opspam``, ``T2_v1_deception``). When provided, cluster frames are filtered
        by ``pham_vi`` before merging by ``review_id``.
    include_fake_rate:
        Compute OOF smoothed ``cluster_fake_rate_km`` and ``cluster_fake_rate_gmm`` on
        Tier-2 labels (``y_t2``). Must be ``False`` for Tier 1 (``T1_S2_v1_opspam``).
    """
    if "fold" not in df_train.columns:
        raise KeyError("df_train must contain 'fold' column.")
    if include_fake_rate and "y_t2" not in df_train.columns:
        raise KeyError("df_train must contain 'y_t2' column when include_fake_rate=True.")

    cl_tr_scoped = _filter_by_scope(cluster_train, pham_vi)
    cl_val_scoped = _filter_by_scope(cluster_val, pham_vi) if cluster_val is not None else None
    cl_test_scoped = _filter_by_scope(cluster_test, pham_vi) if cluster_test is not None else None

    # Only keep pass-through columns that actually have non-null values in this scope
    # (e.g. T2 scopes have k=4 -> gmm_p0..gmm_p3; T1_S2 has k=9 -> gmm_p0..gmm_p8).
    avail_cols = [
        c for c in CLUSTER_PASS_THROUGH_COLS
        if c in cl_tr_scoped.columns and not cl_tr_scoped[c].isna().all()
    ]

    def _merge_cluster_cols(base_df: pd.DataFrame, cl_df: pd.DataFrame) -> pd.DataFrame:
        cols_present = [c for c in avail_cols if c in cl_df.columns]
        if "review_id" in base_df.columns and "review_id" in cl_df.columns:
            if cl_df["review_id"].duplicated().any():
                raise ValueError(
                    "Duplicate review_id in cluster DataFrame. Pass pham_vi to filter Task 29 cluster_oof.parquet."
                )
            merged = base_df[["review_id"]].merge(cl_df[["review_id"] + cols_present], on="review_id", how="left")
        else:
            if len(base_df) != len(cl_df):
                raise ValueError("Length mismatch when merging cluster features without review_id.")
            merged = cl_df[cols_present].reset_index(drop=True)
            if "review_id" in base_df.columns:
                merged.insert(0, "review_id", base_df["review_id"].to_numpy())
        return merged

    tr_out = _merge_cluster_cols(df_train, cl_tr_scoped)
    has_valid_t2 = include_fake_rate and "y_t2" in df_train.columns and df_train["y_t2"].isin(["That", "Gia"]).any()

    if has_valid_t2:
        folds = df_train["fold"].to_numpy()
        y_t2_tr = df_train["y_t2"].reset_index(drop=True)
        km_oof = np.zeros(len(df_train), dtype=float)
        gmm_oof = np.zeros(len(df_train), dtype=float)
        for f in np.unique(folds):
            fit_mask = folds != f
            val_mask = folds == f
            if "km_cluster" in tr_out.columns:
                km_map, km_glob = _smoothed_fake_rate_map(
                    tr_out.loc[fit_mask, "km_cluster"], y_t2_tr.loc[fit_mask], smoothing=smoothing
                )
                km_oof[val_mask] = _apply_rate_map(tr_out.loc[val_mask, "km_cluster"], km_map, km_glob)
            if "gmm_cluster" in tr_out.columns:
                gmm_map, gmm_glob = _smoothed_fake_rate_map(
                    tr_out.loc[fit_mask, "gmm_cluster"], y_t2_tr.loc[fit_mask], smoothing=smoothing
                )
                gmm_oof[val_mask] = _apply_rate_map(tr_out.loc[val_mask, "gmm_cluster"], gmm_map, gmm_glob)
        if "km_cluster" in tr_out.columns:
            tr_out["cluster_fake_rate_km"] = km_oof
        if "gmm_cluster" in tr_out.columns:
            tr_out["cluster_fake_rate_gmm"] = gmm_oof

        full_km_map, full_km_glob = (
            _smoothed_fake_rate_map(tr_out["km_cluster"], y_t2_tr, smoothing=smoothing)
            if "km_cluster" in tr_out.columns
            else ({}, 0.5)
        )
        full_gmm_map, full_gmm_glob = (
            _smoothed_fake_rate_map(tr_out["gmm_cluster"], y_t2_tr, smoothing=smoothing)
            if "gmm_cluster" in tr_out.columns
            else ({}, 0.5)
        )
    else:
        full_km_map, full_km_glob = {}, 0.5
        full_gmm_map, full_gmm_glob = {}, 0.5

    if pham_vi is not None:
        tr_out.insert(0, "pham_vi", pham_vi)
    results: dict[str, pd.DataFrame] = {"train": _round_floats(tr_out)}

    for split_name, df_sp, cl_sp in [("val", df_val, cl_val_scoped), ("test", df_test, cl_test_scoped)]:
        if df_sp is None or cl_sp is None:
            continue
        sp_out = _merge_cluster_cols(df_sp, cl_sp)
        if has_valid_t2:
            if "km_cluster" in sp_out.columns:
                sp_out["cluster_fake_rate_km"] = _apply_rate_map(sp_out["km_cluster"], full_km_map, full_km_glob)
            if "gmm_cluster" in sp_out.columns:
                sp_out["cluster_fake_rate_gmm"] = _apply_rate_map(sp_out["gmm_cluster"], full_gmm_map, full_gmm_glob)
        if pham_vi is not None:
            sp_out.insert(0, "pham_vi", pham_vi)
        results[split_name] = _round_floats(sp_out)

    return results


def _normalize_polarity_target(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Map polarity labels ('positive'/'negative' or 1/0) to binary int array and valid mask."""
    s = series.astype("string").str.strip().str.lower()
    valid = s.isin(["positive", "negative", "pos", "neg", "1", "0"]).fillna(False).to_numpy(dtype=bool)
    y = s.isin(["positive", "pos", "1"]).fillna(False).to_numpy(dtype=int)
    return y, valid


def _fit_predict_polarity_regressor(
    texts_fit: pd.Series,
    polarity_fit: pd.Series,
    texts_pred: pd.Series,
    model_type: str = "logreg",
    seed: int | None = None,
    max_features: int = 20000,
) -> np.ndarray:
    """Fit TF-IDF + polarity predictor on normalized text and predict P(positive | text)."""
    seed_val = _config_seed() if seed is None else int(seed)
    y_all, valid = _normalize_polarity_target(polarity_fit)
    if not valid.any() or len(np.unique(y_all[valid])) < 2:
        return np.full(len(texts_pred), 0.5, dtype=float)

    clean_fit = preprocess_text_series(texts_fit.iloc[np.flatnonzero(valid)])
    y_fit = y_all[valid]
    clean_pred = preprocess_text_series(texts_pred)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)
    X_fit = vec.fit_transform(clean_fit)
    X_pred = vec.transform(clean_pred)

    if model_type == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed_val)
        clf.fit(X_fit, y_fit)
        preds = clf.predict_proba(X_pred)[:, 1]
    elif model_type == "ridge":
        reg = Ridge(alpha=3.0, random_state=seed_val)
        reg.fit(X_fit, y_fit.astype(float))
        preds = reg.predict(X_pred)
    else:
        raise ValueError(f"Unsupported model_type={model_type!r}; choose 'logreg' or 'ridge'.")

    return np.clip(np.asarray(preds, dtype=float), 1e-6, 1.0 - 1e-6)


def _polarity_feature_frame(
    df_split: pd.DataFrame,
    p_hat: np.ndarray,
    pham_vi: str | None = None,
) -> pd.DataFrame:
    """Build strictly text-derived polarity regression features (never uses raw polarity at inference)."""
    p = np.clip(np.asarray(p_hat, dtype=float), 1e-6, 1.0 - 1e-6)
    conf = np.abs(p - 0.5)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    out = pd.DataFrame(
        {
            "pol_prob_oof": p,
            "pol_conf_oof": conf,
            "pol_entropy_oof": entropy,
        }
    )
    if "review_id" in df_split.columns:
        out.insert(0, "review_id", df_split["review_id"].to_numpy())
    if pham_vi is not None:
        out.insert(0, "pham_vi", pham_vi)
    return _round_floats(out)


def build_e_hq(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame | None = None,
    df_test: pd.DataFrame | None = None,
    text_col: str = "text",
    polarity_col: str = "polarity",
    model_type: str = "logreg",
    seed: int | None = None,
    max_features: int = 20000,
    pham_vi: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Build v1 E_HQ (OOF text-only polarity regression features) for Tier 2 (Plan §8.2, Task 30).

    Produces strictly text-derived columns at inference time (never reads raw ``polarity`` on val/test):
    - ``pol_prob_oof``: OOF predicted P(polarity == positive | text)
    - ``pol_conf_oof``: |pol_prob_oof - 0.5| (sentiment extremity)
    - ``pol_entropy_oof``: binary entropy of pol_prob_oof (sentiment uncertainty)
    """
    if "fold" not in df_train.columns:
        raise KeyError("df_train must contain 'fold' column.")
    if text_col not in df_train.columns or polarity_col not in df_train.columns:
        raise KeyError(f"df_train must contain '{text_col}' and '{polarity_col}'.")

    seed_val = _config_seed() if seed is None else int(seed)
    folds = df_train["fold"].to_numpy()
    p_hat_tr = np.zeros(len(df_train), dtype=float)

    for f in np.unique(folds):
        fit_mask = folds != f
        val_mask = folds == f
        p_hat_tr[val_mask] = _fit_predict_polarity_regressor(
            df_train.loc[fit_mask, text_col],
            df_train.loc[fit_mask, polarity_col],
            df_train.loc[val_mask, text_col],
            model_type=model_type,
            seed=seed_val,
            max_features=max_features,
        )

    results: dict[str, pd.DataFrame] = {
        "train": _polarity_feature_frame(df_train, p_hat_tr, pham_vi=pham_vi),
    }

    for split_name, df_sp in [("val", df_val), ("test", df_test)]:
        if df_sp is None:
            continue
        p_hat_sp = _fit_predict_polarity_regressor(
            df_train[text_col],
            df_train[polarity_col],
            df_sp[text_col],
            model_type=model_type,
            seed=seed_val,
            max_features=max_features,
        )
        results[split_name] = _polarity_feature_frame(df_sp, p_hat_sp, pham_vi=pham_vi)

    return results


def evaluate_e_hq_polarity_oof(df_train: pd.DataFrame, e_hq_train: pd.DataFrame, polarity_col: str = "polarity") -> dict[str, float]:
    """Diagnostic-only OOF quality of the polarity regressor on train (never used as model input)."""
    y_true, valid = _normalize_polarity_target(df_train[polarity_col])
    if not valid.any() or len(np.unique(y_true[valid])) < 2:
        return {"oof_polarity_auc": float("nan"), "oof_polarity_mae": float("nan")}
    p = e_hq_train["pol_prob_oof"].to_numpy(dtype=float)[valid]
    return {
        "oof_polarity_auc": round(float(roc_auc_score(y_true[valid], p)), 6),
        "oof_polarity_mae": round(float(np.mean(np.abs(y_true[valid] - p))), 6),
    }


def save_enriched_splits(
    split_dict: dict[str, pd.DataFrame] | list[pd.DataFrame],
    out_path: str | Path,
    meta_path: str | Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write combined enriched splits to parquet and save deterministic SHA-256 metadata."""
    if isinstance(split_dict, dict):
        frames: list[pd.DataFrame] = []
        counts: dict[str, int] = {}
        for split_name, df in split_dict.items():
            part = df.copy()
            if "split" not in part.columns:
                part.insert(0, "split", split_name)
            frames.append(part)
            counts[split_name] = len(part)
        combined = pd.concat(frames, ignore_index=True)
    else:
        combined = pd.concat(split_dict, ignore_index=True)
        counts = {str(k): int(v) for k, v in combined["split"].value_counts().sort_index().items()}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out, index=False)

    # Deterministic content hash (sort by pham_vi + split + review_id if available)
    sort_cols = [c for c in ("pham_vi", "split", "review_id") if c in combined.columns]
    sorted_df = combined.sort_values(sort_cols, kind="mergesort").reset_index(drop=True) if sort_cols else combined
    if "review_id" in sorted_df.columns and not sorted_df["review_id"].duplicated().any():
        c_sha = content_sha256(sorted_df)
    else:
        cols = sorted(sorted_df.columns)
        as_str = [sorted_df[c].astype("string").fillna("\x00NA") for c in cols]
        joined = as_str[0].str.cat(as_str[1:], sep="\x1f")
        body = "\n".join(hashlib.sha256(s.encode("utf-8")).hexdigest() for s in joined)
        c_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()

    try:
        rel_file = out.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel_file = out.name

    meta: dict[str, Any] = {
        "file": rel_file,
        "file_sha256": compute_file_sha256(out),
        "content_sha256": c_sha,
        "sha256": compute_file_sha256(out),
        "rows_by_split": counts,
        "columns": list(combined.columns),
    }
    if extra_meta:
        meta.update(extra_meta)
    if meta_path is not None:
        mp = Path(meta_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta
