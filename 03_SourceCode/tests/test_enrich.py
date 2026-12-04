"""Unit and integration tests for Task 30 (src/enrich/: E_Nhom, E_HQ, run_contexts)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.enrich import build_e_hq, build_e_nhom, run_contexts, save_enriched_splits


def _make_synthetic_splits(n_train: int = 80, n_val: int = 30, seed: int = 317) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    fake_texts = [
        "amazing best product ever buy now five stars",
        "wonderful great item highly recommend super good",
        "perfect quality awesome seller fast shipping",
    ]
    real_texts = [
        "works okay for daily use nothing special",
        "plastic feels thin after two weeks of normal use",
        "arrived late and size runs slightly smaller",
    ]

    def _build(n: int, start_id: int, is_train: bool) -> pd.DataFrame:
        rows = []
        for i in range(n):
            is_fake = i % 2 == 0
            txt = fake_texts[i % len(fake_texts)] if is_fake else real_texts[i % len(real_texts)]
            rating = float(5 if is_fake else rng.choice([2, 3, 4, 5]))
            rows.append(
                {
                    "review_id": f"r_{start_id + i}",
                    "text": f"{txt} item {i % 7}",
                    "rating": rating,
                    "product_id": f"P_{(i % 4) if is_train else (100 + i % 3)}",
                    "group_id": f"G_{(i % 5) if is_train else (200 + i % 5)}",
                    "fold": int(i % 5) if is_train else -1,
                    "y_t2": "Gia" if is_fake else "That",
                    "y_t1": "AI" if i % 4 == 0 else "Nguoi",
                    "x_len": float(len(txt) + (3 if is_fake else 0)),
                    "x_noise": float(rng.normal()),
                }
            )
        return pd.DataFrame(rows)

    return _build(n_train, 0, True), _build(n_val, 1000, False)


def _make_cluster_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": df["review_id"].to_numpy(),
            "km_cluster": [int(i % 2) for i in range(len(df))],
            "km_dist": np.linspace(0.1, 0.9, len(df)),
            "gmm_cluster": [int(i % 2) for i in range(len(df))],
            "gmm_maxprob": np.full(len(df), 0.8),
            "if_score": np.linspace(-0.2, 0.2, len(df)),
            "lof_score": np.full(len(df), 1.05),
            "len_log": np.log1p(df["text"].str.len().to_numpy()),
            "iqr_len_flag": np.zeros(len(df), dtype=int),
            "rating_dev": np.zeros(len(df), dtype=float),
            "iqr_rating_flag": np.zeros(len(df), dtype=int),
        }
    )


def test_e_nhom_oof_no_same_fold_leakage() -> None:
    df_tr, df_val = _make_synthetic_splits()
    cl_tr = _make_cluster_df(df_tr)
    cl_val = _make_cluster_df(df_val)

    res1 = build_e_nhom(df_tr, cl_tr, df_val, cl_val, smoothing=5.0)
    assert {"train", "val"} <= set(res1.keys())
    assert "cluster_fake_rate_km" in res1["train"].columns
    assert "cluster_fake_rate_gmm" in res1["train"].columns
    assert not res1["val"]["cluster_fake_rate_km"].isna().any()

    # Flipping y_t2 inside fold 0 must NOT alter cluster_fake_rate_km for fold 0 rows.
    df_tr_mod = df_tr.copy()
    mask_f0 = df_tr_mod["fold"] == 0
    df_tr_mod.loc[mask_f0, "y_t2"] = "That"
    res2 = build_e_nhom(df_tr_mod, cl_tr, df_val, cl_val, smoothing=5.0)

    np.testing.assert_allclose(
        res1["train"].loc[mask_f0, "cluster_fake_rate_km"].to_numpy(),
        res2["train"].loc[mask_f0, "cluster_fake_rate_km"].to_numpy(),
    )


def test_e_hq_oof_no_leakage_and_unseen_product_fallback() -> None:
    df_tr, df_val = _make_synthetic_splits()
    res1 = build_e_hq(df_tr, df_val, model_type="ridge", seed=317)
    tr_hq, val_hq = res1["train"], res1["val"]

    expected_cols = {"review_id", "rating_pred_oof", "rating_resid", "rating_abs_resid", "rating_prod_dev"}
    assert expected_cols <= set(tr_hq.columns)
    assert not tr_hq.isna().any().any()
    assert not val_hq.isna().any().any()

    # Perturbing fold 0 ratings must NOT change fold 0 predicted rating_pred_oof or rating_prod_dev baseline.
    df_tr_mod = df_tr.copy()
    mask_f0 = df_tr_mod["fold"] == 0
    df_tr_mod.loc[mask_f0, "rating"] = 1.0
    res2 = build_e_hq(df_tr_mod, df_val, model_type="ridge", seed=317)

    np.testing.assert_allclose(
        tr_hq.loc[mask_f0, "rating_pred_oof"].to_numpy(),
        res2["train"].loc[mask_f0, "rating_pred_oof"].to_numpy(),
    )


def test_save_enriched_splits_writes_parquet_and_sha256(tmp_path: Path) -> None:
    df_tr, df_val = _make_synthetic_splits(20, 10)
    res = build_e_hq(df_tr, df_val, model_type="ridge", seed=317)
    out_pq = tmp_path / "e_hq.parquet"
    meta_json = tmp_path / "e_hq_meta.json"

    meta = save_enriched_splits(res, out_pq, meta_json)
    assert out_pq.exists()
    assert meta_json.exists()
    assert len(meta["sha256"]) == 64
    loaded_meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert loaded_meta["rows_by_split"] == {"train": 20, "val": 10}


def test_run_contexts_4_contexts_multi_seed_and_log(tmp_path: Path) -> None:
    df_tr, df_val = _make_synthetic_splits(80, 30)
    cl_tr, cl_val = _make_cluster_df(df_tr), _make_cluster_df(df_val)
    e_nhom = build_e_nhom(df_tr, cl_tr, df_val, cl_val)
    e_hq = build_e_hq(df_tr, df_val, model_type="ridge", seed=317)

    base = {
        "train_df": df_tr,
        "val_df": df_val,
        "base_cols": ["x_len", "x_noise"],
        "target_col": "y_t2",
        "pos_label": "Gia",
        "neg_label": "That",
        "group_col": "group_id",
    }
    e_nhom_cols = ["km_dist", "gmm_maxprob", "if_score", "cluster_fake_rate_km"]
    e_hq_cols = ["rating_pred_oof", "rating_resid", "rating_abs_resid", "rating_prod_dev"]

    e_both = {
        "train": e_nhom["train"].merge(e_hq["train"], on="review_id"),
        "val": e_nhom["val"].merge(e_hq["val"], on="review_id"),
        "cols": e_nhom_cols + e_hq_cols,
    }
    enrich_sets = {
        "D0_Raw": None,
        "D1_Nhom": {"train": e_nhom["train"], "val": e_nhom["val"], "cols": e_nhom_cols},
        "D2_HQ": {"train": e_hq["train"], "val": e_hq["val"], "cols": e_hq_cols},
        "D3_Nhom_HQ": e_both,
    }

    log_csv = tmp_path / "nhat_ky_test.csv"
    out = run_contexts(
        base=base,
        enrich_sets=enrich_sets,
        model=lambda s: LogisticRegression(max_iter=500, random_state=s),
        seeds=[317, 2026],
        tang="T2",
        log_path=log_csv,
        n_boot=50,
    )

    assert len(out["per_run"]) == 8  # 4 contexts x 2 seeds
    assert list(out["summary"]["context"]) == ["D0_Raw", "D1_Nhom", "D2_HQ", "D3_Nhom_HQ"]
    with log_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 9  # header + 8 runs
    assert all(len(r) == 17 for r in rows)


def test_run_contexts_blocks_tier1_metadata_leakage() -> None:
    df_tr, df_val = _make_synthetic_splits(30, 10)
    e_hq = build_e_hq(df_tr, df_val, model_type="ridge", seed=317)
    base = {
        "train_df": df_tr,
        "val_df": df_val,
        "base_cols": ["x_len", "x_noise"],
        "target_col": "y_t1",
        "pos_label": "AI",
        "neg_label": "Nguoi",
    }
    with pytest.raises(ValueError, match="Tier-1 context"):
        run_contexts(
            base=base,
            enrich_sets={"H0_Raw": None, "H1_HQ": {"train": e_hq["train"], "val": e_hq["val"], "cols": ["rating_resid"]}},
            model=lambda s: LogisticRegression(random_state=s),
            seeds=[317],
            tang="T1",
        )
