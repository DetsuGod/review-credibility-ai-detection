"""Unit and integration tests for Task 30 v1 (src/enrich/: E_Nhom, E_HQ polarity OOF, run_contexts)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.enrich import (
    CLUSTER_CONTINUOUS_COLS,
    E_HQ_POLARITY_COLS,
    build_e_hq,
    build_e_nhom,
    evaluate_e_hq_polarity_oof,
    run_contexts,
    save_enriched_splits,
)


def _make_synthetic_v1_splits(n_train: int = 80, n_val: int = 32, seed: int = 317) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    pos_texts = [
        "wonderful hotel spotless room friendly staff loved my stay",
        "amazing service great location comfortable bed highly recommend",
        "excellent breakfast clean lobby fantastic view enjoyed everything",
    ]
    neg_texts = [
        "terrible hotel dirty bathroom rude front desk never returning",
        "awful noise broken elevator tiny room worst stay ever",
        "horrible smell stained sheets unhelpful staff very disappointed",
    ]

    def _build(n: int, start_id: int, is_train: bool) -> pd.DataFrame:
        rows = []
        for i in range(n):
            is_pos = (i % 2) == 0
            is_fake = (i // 2) % 2 == 0
            txt = pos_texts[i % len(pos_texts)] if is_pos else neg_texts[i % len(neg_texts)]
            rows.append(
                {
                    "review_id": f"r_{start_id + i}",
                    "text": f"{txt} visit {i % 7}",
                    "polarity": "positive" if is_pos else "negative",
                    "entity": f"hotel_{(i % 4) if is_train else (10 + i % 2)}",
                    "group_id": f"G_{(i % 5) if is_train else (200 + i % 4)}",
                    "fold": int(i % 5) if is_train else -1,
                    "y_t2": "Gia" if is_fake else "That",
                    "y_t1": "AI" if i % 4 == 0 else "Nguoi",
                    "x_len": float(len(txt) + (3 if is_fake else 0)),
                    "x_noise": float(rng.normal()),
                }
            )
        return pd.DataFrame(rows)

    return _build(n_train, 0, True), _build(n_val, 1000, False)


def _make_scoped_cluster_df(df: pd.DataFrame, pham_vi: str, k: int = 4) -> pd.DataFrame:
    data: dict[str, object] = {
        "pham_vi": [pham_vi] * len(df),
        "review_id": df["review_id"].to_numpy(),
        "km_cluster": [int(i % k) for i in range(len(df))],
        "km_dist": np.linspace(0.1, 0.9, len(df)),
        "gmm_cluster": [int(i % k) for i in range(len(df))],
        "gmm_maxprob": np.full(len(df), 0.8),
        "if_score": np.linspace(-0.2, 0.2, len(df)),
        "lof_score": np.full(len(df), 1.05),
        "len_log": np.log1p(df["text"].str.len().to_numpy()),
        "iqr_len_flag": np.zeros(len(df), dtype=int),
    }
    for j in range(9):
        data[f"gmm_p{j}"] = np.full(len(df), 1.0 / k) if j < k else np.full(len(df), np.nan)
    return pd.DataFrame(data)


def test_e_nhom_filters_pham_vi_drops_unused_gmm_cols_and_prevents_fold_leakage() -> None:
    df_tr, df_val = _make_synthetic_v1_splits()
    cl_tr_t2 = _make_scoped_cluster_df(df_tr, "T2_v1_opspam", k=4)
    cl_tr_other = _make_scoped_cluster_df(df_tr, "T1_S2_v1_opspam", k=9)
    cl_tr_all = pd.concat([cl_tr_other, cl_tr_t2], ignore_index=True)

    cl_val_t2 = _make_scoped_cluster_df(df_val, "T2_v1_opspam", k=4)
    cl_val_other = _make_scoped_cluster_df(df_val, "T1_S2_v1_opspam", k=9)
    cl_val_all = pd.concat([cl_val_other, cl_val_t2], ignore_index=True)

    res1 = build_e_nhom(df_tr, cl_tr_all, df_val, cl_val_all, smoothing=5.0, pham_vi="T2_v1_opspam")
    assert len(res1["train"]) == len(df_tr)
    assert len(res1["val"]) == len(df_val)
    assert set(CLUSTER_CONTINUOUS_COLS) <= set(res1["train"].columns)
    assert "gmm_p3" in res1["train"].columns
    assert "gmm_p4" not in res1["train"].columns  # dropped all-NaN columns for k=4
    assert not res1["train"].isna().any().any()
    assert not res1["val"].isna().any().any()

    # Flipping y_t2 inside fold 0 must NOT alter cluster_fake_rate_km for fold 0 rows.
    df_tr_mod = df_tr.copy()
    mask_f0 = df_tr_mod["fold"] == 0
    df_tr_mod.loc[mask_f0, "y_t2"] = "That"
    res2 = build_e_nhom(df_tr_mod, cl_tr_all, df_val, cl_val_all, smoothing=5.0, pham_vi="T2_v1_opspam")

    np.testing.assert_allclose(
        res1["train"].loc[mask_f0, "cluster_fake_rate_km"].to_numpy(),
        res2["train"].loc[mask_f0, "cluster_fake_rate_km"].to_numpy(),
    )

    # Tier-1 mode (include_fake_rate=False) must NOT create cluster_fake_rate_* columns.
    res_t1 = build_e_nhom(
        df_tr, cl_tr_all, df_val, cl_val_all, pham_vi="T1_S2_v1_opspam", include_fake_rate=False
    )
    assert "cluster_fake_rate_km" not in res_t1["train"].columns
    assert "gmm_p8" in res_t1["train"].columns


def test_e_hq_polarity_oof_no_leakage_and_text_only_inference() -> None:
    df_tr, df_val = _make_synthetic_v1_splits()
    # Drop polarity from val to prove inference is strictly text-only!
    df_val_no_pol = df_val.drop(columns=["polarity"])

    res1 = build_e_hq(df_tr, df_val_no_pol, model_type="logreg", seed=317, pham_vi="T2_v1_opspam")
    tr_hq, val_hq = res1["train"], res1["val"]

    assert set(E_HQ_POLARITY_COLS) <= set(tr_hq.columns)
    assert not tr_hq.isna().any().any()
    assert not val_hq.isna().any().any()
    assert (tr_hq["pol_prob_oof"].between(0.0, 1.0)).all()
    assert (tr_hq["pol_conf_oof"].between(0.0, 0.5)).all()
    assert (tr_hq["pol_entropy_oof"] >= 0.0).all()

    diag = evaluate_e_hq_polarity_oof(df_tr, tr_hq)
    assert diag["oof_polarity_auc"] > 0.9

    # Perturbing fold 0 polarity must NOT change fold 0 predicted pol_prob_oof.
    df_tr_mod = df_tr.copy()
    mask_f0 = df_tr_mod["fold"] == 0
    df_tr_mod.loc[mask_f0, "polarity"] = "negative"
    res2 = build_e_hq(df_tr_mod, df_val_no_pol, model_type="logreg", seed=317, pham_vi="T2_v1_opspam")

    np.testing.assert_allclose(
        tr_hq.loc[mask_f0, "pol_prob_oof"].to_numpy(),
        res2["train"].loc[mask_f0, "pol_prob_oof"].to_numpy(),
    )


def test_save_enriched_splits_writes_parquet_and_deterministic_hashes(tmp_path: Path) -> None:
    df_tr, df_val = _make_synthetic_v1_splits(20, 10)
    res = build_e_hq(df_tr, df_val, model_type="logreg", seed=317, pham_vi="T2_v1_opspam")
    out_pq = tmp_path / "e_hq.parquet"
    meta_json = tmp_path / "e_hq_meta.json"

    meta = save_enriched_splits(res, out_pq, meta_json)
    assert out_pq.exists()
    assert meta_json.exists()
    assert len(meta["file_sha256"]) == 64
    assert len(meta["content_sha256"]) == 64
    loaded_meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert loaded_meta["rows_by_split"] == {"train": 20, "val": 10}


def test_run_contexts_4_contexts_stratified_v1_and_log(tmp_path: Path) -> None:
    df_tr, df_val = _make_synthetic_v1_splits(80, 32)
    cl_tr = _make_scoped_cluster_df(df_tr, "T2_v1_opspam", k=4)
    cl_val = _make_scoped_cluster_df(df_val, "T2_v1_opspam", k=4)
    e_nhom = build_e_nhom(df_tr, cl_tr, df_val, cl_val, pham_vi="T2_v1_opspam")
    e_hq = build_e_hq(df_tr, df_val, model_type="logreg", seed=317, pham_vi="T2_v1_opspam")

    base = {
        "train_df": df_tr,
        "val_df": df_val,
        "base_cols": ["x_len", "x_noise"],
        "target_col": "y_t2",
        "pos_label": "Gia",
        "neg_label": "That",
        "strata_col": ["entity", "y_t2", "polarity"],
    }
    e_nhom_cols = ["km_dist", "gmm_maxprob", "if_score", "lof_score"]
    e_hq_cols = list(E_HQ_POLARITY_COLS)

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
        phien_ban_du_lieu="v1-opspam",
        log_path=log_csv,
        n_boot=50,
    )

    assert len(out["per_run"]) == 8
    assert list(out["summary"]["context"]) == ["D0_Raw", "D1_Nhom", "D2_HQ", "D3_Nhom_HQ"]
    with log_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 9
    assert all(len(r) == 17 for r in rows)


def test_run_contexts_blocks_tier1_polarity_and_fake_rate_leakage() -> None:
    df_tr, df_val = _make_synthetic_v1_splits(30, 12)
    e_hq = build_e_hq(df_tr, df_val, model_type="logreg", seed=317, pham_vi="T2_v1_opspam")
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
            enrich_sets={"H0_Raw": None, "H1_HQ": {"train": e_hq["train"], "val": e_hq["val"], "cols": ["pol_prob_oof"]}},
            model=lambda s: LogisticRegression(random_state=s),
            seeds=[317],
            tang="T1",
        )
