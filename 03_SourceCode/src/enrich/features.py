"""Build leak-free OOF enrichment feature tables E_Nhom and E_HQ (Task 30, Plan §8.2)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.config import seed as _config_seed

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
    }
)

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
    "if_score",
    "lof_score",
    "len_log",
    "iqr_len_flag",
    "rating_dev",
    "iqr_rating_flag",
]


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
) -> dict[str, pd.DataFrame]:
    """Build E_Nhom features strictly OOF on train, and using full-train stats on val/test.

    Note: ``cluster_train`` must already be OOF-aligned (from Task 29 ``cluster_oof.parquet``).
    ``cluster_fake_rate_km`` and ``cluster_fake_rate_gmm`` are computed on ``y_t2`` (S1 rows)
    from the other 4 folds for each training fold, and from all ``train`` for ``val``/``test``.
    """
    if "fold" not in df_train.columns or "y_t2" not in df_train.columns:
        raise KeyError("df_train must contain 'fold' and 'y_t2' columns.")

    def _merge_cluster_cols(base_df: pd.DataFrame, cl_df: pd.DataFrame) -> pd.DataFrame:
        avail = [c for c in CLUSTER_PASS_THROUGH_COLS if c in cl_df.columns]
        if "review_id" in base_df.columns and "review_id" in cl_df.columns:
            merged = base_df[["review_id"]].merge(cl_df[["review_id"] + avail], on="review_id", how="left")
        else:
            if len(base_df) != len(cl_df):
                raise ValueError("Length mismatch when merging cluster features without review_id.")
            merged = cl_df[avail].reset_index(drop=True)
            if "review_id" in base_df.columns:
                merged.insert(0, "review_id", base_df["review_id"].to_numpy())
        return merged

    tr_out = _merge_cluster_cols(df_train, cluster_train)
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

    results: dict[str, pd.DataFrame] = {"train": tr_out}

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

    for split_name, df_sp, cl_sp in [("val", df_val, cluster_val), ("test", df_test, cluster_test)]:
        if df_sp is None or cl_sp is None:
            continue
        sp_out = _merge_cluster_cols(df_sp, cl_sp)
        if "km_cluster" in sp_out.columns:
            sp_out["cluster_fake_rate_km"] = _apply_rate_map(sp_out["km_cluster"], full_km_map, full_km_glob)
        if "gmm_cluster" in sp_out.columns:
            sp_out["cluster_fake_rate_gmm"] = _apply_rate_map(sp_out["gmm_cluster"], full_gmm_map, full_gmm_glob)
        results[split_name] = sp_out

    return results


def _fit_predict_rating_regressor(
    texts_fit: pd.Series,
    ratings_fit: pd.Series,
    texts_pred: pd.Series,
    model_type: str = "ridge",
    seed: int | None = None,
    max_features: int = 20000,
) -> np.ndarray:
    """Fit TF-IDF + regressor on valid-rating training rows and predict r_hat."""
    seed_val = _config_seed() if seed is None else int(seed)
    valid = ratings_fit.notna()
    if not valid.any():
        return np.full(len(texts_pred), 5.0, dtype=float)

    clean_fit = texts_fit[valid].fillna("").astype(str)
    y_fit = ratings_fit[valid].astype(float).to_numpy()
    clean_pred = texts_pred.fillna("").astype(str)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)
    X_fit = vec.fit_transform(clean_fit)
    X_pred = vec.transform(clean_pred)

    if model_type == "ridge":
        reg = Ridge(alpha=3.0, random_state=seed_val)
        reg.fit(X_fit, y_fit)
        preds = reg.predict(X_pred)
    elif model_type == "lightgbm":
        from lightgbm import LGBMRegressor

        reg = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=seed_val,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(X_fit, y_fit)
        preds = reg.predict(X_pred)
    else:
        raise ValueError(f"Unsupported model_type={model_type!r}; choose 'ridge' or 'lightgbm'.")

    return np.clip(np.asarray(preds, dtype=float), 1.0, 5.0)


def _smoothed_product_rating_map(
    product_ids: pd.Series,
    ratings: pd.Series,
    smoothing: float = 5.0,
) -> tuple[dict[Any, float], float]:
    """Compute m-estimate smoothed mean rating per product_id on fit rows."""
    valid = ratings.notna()
    if not valid.any():
        return {}, 5.0
    global_mean = float(ratings[valid].astype(float).mean())
    pid_valid = product_ids[valid]
    non_null_pid = pid_valid.notna()
    if not non_null_pid.any():
        return {}, global_mean

    tmp = pd.DataFrame(
        {"pid": pid_valid[non_null_pid].values, "r": ratings[valid][non_null_pid].astype(float).values}
    )
    grp = tmp.groupby("pid")["r"].agg(["sum", "count"])
    pmap: dict[Any, float] = {}
    for pid, row in grp.iterrows():
        pmap[pid] = float((row["sum"] + smoothing * global_mean) / (row["count"] + smoothing))
    return pmap, global_mean


def _compute_rating_prod_dev(
    product_ids: pd.Series | None,
    ratings: pd.Series,
    pmap: dict[Any, float],
    global_mean: float,
) -> np.ndarray:
    r_arr = ratings.fillna(global_mean).astype(float).to_numpy()
    if product_ids is None:
        return r_arr - global_mean
    prod_means = np.asarray(
        [pmap.get(pid, global_mean) if pd.notna(pid) else global_mean for pid in product_ids.tolist()],
        dtype=float,
    )
    return r_arr - prod_means


def build_e_hq(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame | None = None,
    df_test: pd.DataFrame | None = None,
    text_col: str = "text",
    rating_col: str = "rating",
    product_col: str = "product_id",
    model_type: str = "ridge",
    seed: int | None = None,
    max_features: int = 20000,
    prod_smoothing: float = 5.0,
) -> dict[str, pd.DataFrame]:
    """Build E_HQ (regression residual + OOF product rating deviation) for Tier 2 (Plan §8.2).

    Produces:
    - ``rating_pred_oof``: OOF predicted rating from text (r_hat)
    - ``rating_resid``: r - r_hat
    - ``rating_abs_resid``: |r - r_hat|
    - ``rating_prod_dev``: r - OOF smoothed product mean rating
    """
    if "fold" not in df_train.columns:
        raise KeyError("df_train must contain 'fold' column.")
    if text_col not in df_train.columns or rating_col not in df_train.columns:
        raise KeyError(f"df_train must contain '{text_col}' and '{rating_col}'.")

    seed_val = _config_seed() if seed is None else int(seed)
    folds = df_train["fold"].to_numpy()

    r_hat_tr = np.zeros(len(df_train), dtype=float)
    prod_dev_tr = np.zeros(len(df_train), dtype=float)
    pids_tr = df_train[product_col] if product_col in df_train.columns else None

    for f in np.unique(folds):
        fit_mask = folds != f
        val_mask = folds == f
        r_hat_tr[val_mask] = _fit_predict_rating_regressor(
            df_train.loc[fit_mask, text_col],
            df_train.loc[fit_mask, rating_col],
            df_train.loc[val_mask, text_col],
            model_type=model_type,
            seed=seed_val,
            max_features=max_features,
        )
        if pids_tr is not None:
            pmap, gmean = _smoothed_product_rating_map(
                pids_tr.loc[fit_mask], df_train.loc[fit_mask, rating_col], smoothing=prod_smoothing
            )
            prod_dev_tr[val_mask] = _compute_rating_prod_dev(
                pids_tr.loc[val_mask], df_train.loc[val_mask, rating_col], pmap, gmean
            )
        else:
            gmean = float(df_train.loc[fit_mask, rating_col].dropna().astype(float).mean())
            prod_dev_tr[val_mask] = df_train.loc[val_mask, rating_col].fillna(gmean).astype(float).to_numpy() - gmean

    r_tr = df_train[rating_col].fillna(5.0).astype(float).to_numpy()
    resid_tr = r_tr - r_hat_tr

    tr_out = pd.DataFrame(
        {
            "rating_pred_oof": r_hat_tr,
            "rating_resid": resid_tr,
            "rating_abs_resid": np.abs(resid_tr),
            "rating_prod_dev": prod_dev_tr,
        }
    )
    if "review_id" in df_train.columns:
        tr_out.insert(0, "review_id", df_train["review_id"].to_numpy())

    results: dict[str, pd.DataFrame] = {"train": tr_out}

    full_pmap, full_gmean = (
        _smoothed_product_rating_map(pids_tr, df_train[rating_col], smoothing=prod_smoothing)
        if pids_tr is not None
        else ({}, float(df_train[rating_col].dropna().astype(float).mean()))
    )

    for split_name, df_sp in [("val", df_val), ("test", df_test)]:
        if df_sp is None:
            continue
        r_hat_sp = _fit_predict_rating_regressor(
            df_train[text_col],
            df_train[rating_col],
            df_sp[text_col],
            model_type=model_type,
            seed=seed_val,
            max_features=max_features,
        )
        r_sp = df_sp[rating_col].fillna(full_gmean).astype(float).to_numpy()
        resid_sp = r_sp - r_hat_sp
        pids_sp = df_sp[product_col] if product_col in df_sp.columns else None
        prod_dev_sp = _compute_rating_prod_dev(pids_sp, df_sp[rating_col], full_pmap, full_gmean)

        sp_out = pd.DataFrame(
            {
                "rating_pred_oof": r_hat_sp,
                "rating_resid": resid_sp,
                "rating_abs_resid": np.abs(resid_sp),
                "rating_prod_dev": prod_dev_sp,
            }
        )
        if "review_id" in df_sp.columns:
            sp_out.insert(0, "review_id", df_sp["review_id"].to_numpy())
        results[split_name] = sp_out

    return results


def save_enriched_splits(
    split_dict: dict[str, pd.DataFrame],
    out_path: str | Path,
    meta_path: str | Path | None = None,
) -> dict[str, Any]:
    """Concatenate split frames with a ``split`` column, write parquet, and return SHA-256 metadata."""
    frames: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    for split_name, df in split_dict.items():
        part = df.copy()
        part.insert(0, "split", split_name)
        frames.append(part)
        counts[split_name] = len(part)

    combined = pd.concat(frames, ignore_index=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out, index=False)

    meta = {
        "file": str(out.as_posix()),
        "sha256": compute_file_sha256(out),
        "rows_by_split": counts,
        "columns": list(combined.columns),
    }
    if meta_path is not None:
        mp = Path(meta_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta
