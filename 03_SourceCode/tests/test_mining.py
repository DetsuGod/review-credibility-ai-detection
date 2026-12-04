import numpy as np
import pandas as pd

from src.mining.cluster import (ClusterPipeline, external_scores, hungarian_map, iqr_fences, oof_features,
                                precision_at_k, purity_entropy)


def test_purity_entropy_tinh_tay():
    # C8 §3.13: 2 cụm, cụm 0 = {a,a,b}, cụm 1 = {b,b}
    pur, ent = purity_entropy(["a", "a", "b", "b", "b"], [0, 0, 0, 1, 1])
    assert np.isclose(pur, 4 / 5)
    h0 = -(2 / 3 * np.log2(2 / 3) + 1 / 3 * np.log2(1 / 3))
    assert np.isclose(ent, 3 / 5 * h0)


def test_external_scores_trung_khop():
    s = external_scores([0, 0, 1, 1], [5, 5, 7, 7])
    assert s["purity"] == 1 and s["entropy"] == 0 and np.isclose(s["ari"], 1) and np.isclose(s["nmi"], 1)


def test_hungarian_map_hoan_vi():
    ref = np.array([0, 0, 1, 1, 2, 2])
    new = np.array([2, 2, 0, 0, 1, 1])
    m, ov = hungarian_map(ref, new, 3)
    assert ov == 1.0 and (m[new] == ref).all()


def test_iqr_fences():
    lo, hi = iqr_fences(np.arange(1, 10))  # Q1=3, Q3=7
    assert (lo, hi) == (-3.0, 13.0)


def test_precision_at_k():
    assert precision_at_k(np.array([1, 0, 1, 0]), np.array([.9, .8, .7, .1]), 2) == 0.5


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    topics = [["pin", "sac", "dien", "thoai"], ["ao", "vai", "mac", "size"], ["sach", "doc", "trang", "in"]]
    rows = []
    for i in range(n):
        t = topics[i % 3]
        rows.append({"review_id": f"r{i}", "text": " ".join(rng.choice(t, 12)) + f" x{i % 7}",
                     "rating": int(rng.integers(1, 6)), "product_id": None if i % 2 else f"p{i % 5}",
                     "fold": i % 5})
    return pd.DataFrame(rows)


def test_pipeline_cot_va_oof_khong_dung_fold_cua_minh():
    df = _toy()
    p = ClusterPipeline(3, 3, 317, lof_fit_n=200, n_components=5).fit(df)
    out = p.transform(df)
    assert {"km_cluster", "km_dist", "gmm_maxprob", "gmm_p2", "if_score", "lof_score",
            "iqr_len_flag", "rating_dev", "iqr_rating_flag"} <= set(out.columns)
    assert np.allclose(out[[f"gmm_p{j}" for j in range(3)]].sum(1), 1)
    oof, ref, lg = oof_features(df, 3, 3, 317, lof_fit_n=200, n_components=5)
    assert len(oof) == len(df) and (oof.index == df.index).all()
    assert (lg["n_fit"] + lg["n_gan"] == len(df)).all()
    # 3 chủ đề tách rõ: id cụm OOF sau Hungarian phải trùng id của mô hình toàn train
    assert (oof["km_cluster"].to_numpy() == ref.transform(df)["km_cluster"].to_numpy()).mean() > 0.95


def test_rating_dev_khong_thanh_chi_bao_nguon():
    df = _toy()
    p = ClusterPipeline(3, 3, 317, lof_fit_n=200, n_components=5).fit(df)
    rd = p.transform(df)["rating_dev"]
    # dòng thiếu product_id so với trung bình của chính nhóm thiếu, nên trung bình độ lệch ≈ 0
    assert abs(rd[df["product_id"].isna()].mean()) < 1e-9


def test_relabel_hoan_vi_xac_suat():
    df = _toy(60)
    p = ClusterPipeline(3, 3, 317, lof_fit_n=50, n_components=5).fit(df)
    out = p.transform(df)
    m = np.array([2, 0, 1])
    r = p.relabel(out, m, m)
    for j in range(3):
        assert np.allclose(r[f"gmm_p{m[j]}"], out[f"gmm_p{j}"])
    assert (r["gmm_cluster"] == m[out["gmm_cluster"]]).all()
