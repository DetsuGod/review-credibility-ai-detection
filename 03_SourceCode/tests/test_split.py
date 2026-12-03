"""Task 11 — kiểm tra chia tập. Phần 1 chạy trên bảng tự tạo (luôn chạy);
phần 2 chạy trên split thật nếu có 04_Data/processed/*.parquet (không có thì bỏ qua)."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_CODE))

from src.config import load_config  # noqa: E402
from src.data.split import (SPLITS, check_split, content_sha256, greedy_group_assign,  # noqa: E402
                            load_split, make_split, psi, row_hashes, stratum)
from src.paths import PROCESSED_DATA  # noqa: E402

CFG = load_config("data")["split"]


def _toy(n_groups_s1: int = 300, n_clusters_s2: int = 400, seed: int = 0) -> pd.DataFrame:
    """S1: sản phẩm thuần một lớp, cỡ lệch (1..60 dòng). S2: cụm CG+OR lẫn nhau, cỡ 1..4."""
    rng = np.random.default_rng(seed)
    rows, i = [], 0
    for g in range(n_groups_s1):
        lab = "Human_Fake" if rng.random() < 0.7 else "Human_Authentic"
        for _ in range(int(rng.integers(1, 61))):
            rows.append(dict(review_id=f"S1_{i:06d}", source="S1", text=f"s1 review {i} word",
                             rating=5, product_id=f"A{g}", group_id=f"P_A{g}", y_t1="Nguoi",
                             y_t2="Gia" if lab == "Human_Fake" else "That", y_3lop=lab))
            i += 1
    for c in range(n_clusters_s2):
        for _ in range(int(rng.integers(1, 5))):
            cg = rng.random() < 0.5
            rows.append(dict(review_id=f"S2_{i:06d}", source="S2", text=f"s2 review {i} word",
                             rating=int(rng.integers(1, 6)), product_id=None, group_id=f"C_{c}",
                             y_t1="AI" if cg else "Nguoi", y_t2=None, y_3lop="AI_Generated" if cg else None))
            i += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- phần 1: bảng tự tạo
def test_greedy_exact_ratio_on_pure_groups():
    df = _toy()
    y = stratum(df)
    part = greedy_group_assign(y, df["group_id"], [0.7, 0.15, 0.15], seed=317)
    share = pd.crosstab(y, part, normalize="index")
    assert (share - np.array([0.7, 0.15, 0.15])).abs().to_numpy().max() < 0.03


def test_groups_stay_whole_including_mixed_s2_clusters():
    df = _toy()
    sp = make_split(df, CFG, seed=317)
    owner = pd.concat([v[["group_id"]].assign(split=k) for k, v in sp.items()])
    assert (owner.groupby("group_id")["split"].nunique() == 1).all()
    mixed = df[df.source == "S2"].groupby("group_id")["y_t1"].nunique()
    assert (mixed > 1).any()                       # fixture thật sự có cụm CG+OR lẫn
    assert (sp["train"].groupby("group_id")["fold"].nunique() == 1).all()


def test_split_is_deterministic_and_complete():
    df = _toy()
    a, b = make_split(df, CFG, seed=317), make_split(df.sample(frac=1, random_state=1), CFG, seed=317)
    for k in SPLITS:
        pd.testing.assert_frame_equal(a[k], b[k])  # thứ tự dòng đầu vào không ảnh hưởng
    assert sum(len(v) for v in a.values()) == len(df)
    c = make_split(df, CFG, seed=2026)
    assert set(c["test"]["review_id"]) != set(a["test"]["review_id"])


def test_fold_only_in_train_and_check_split():
    df = _toy()
    sp = make_split(df, CFG, seed=317)
    assert "fold" not in sp["val"] and "fold" not in sp["test"]
    res = check_split(sp, {**CFG, "stratum_share_tol": 0.05, "psi_max": 0.2}, n_input=len(df))
    assert res["nhom_trung"] == 0 and res["van_ban_trung"] == 0 and res["fold_gia_tri"] == [0, 1, 2, 3, 4]


def test_check_split_detects_leak():
    df = _toy()
    sp = make_split(df, CFG, seed=317)
    leaked = dict(sp, test=pd.concat([sp["test"], sp["val"].head(3)], ignore_index=True))
    res = check_split(leaked, CFG)
    assert res["nhom_trung"] > 0 and res["van_ban_trung"] > 0 and not res["ok"]


def test_psi_basic():
    x = pd.Series(np.arange(1000))
    assert psi(x, x) < 1e-9
    assert psi(x, x + 500) > 0.1
    assert psi(pd.Series(list("aab")), pd.Series(list("aab")), numeric=False) < 1e-9


def test_load_split_detects_tampering(tmp_path):
    import json
    df = _toy()
    sp = make_split(df, CFG, seed=317)
    entries = {}
    from src.data.raw import sha256_file
    for k, v in sp.items():
        p = tmp_path / f"{k}.parquet"
        v.to_parquet(p, index=False)
        entries[k] = {"file_sha256": sha256_file(p), "content_sha256": content_sha256(v), "n_rows": len(v)}
    (tmp_path / "HASHES.json").write_text(json.dumps({"splits": entries}), encoding="utf-8")

    pd.testing.assert_frame_equal(load_split("val", tmp_path), sp["val"])
    # Byte khác nhưng nội dung giống (ghi lại không nén) -> cảnh báo, vẫn đọc
    sp["val"].to_parquet(tmp_path / "val.parquet", index=False, compression=None)
    with pytest.warns(UserWarning):
        load_split("val", tmp_path)
    # Nội dung đổi -> lỗi
    bad = sp["val"].copy()
    bad.loc[0, "y_3lop"] = "Human_Fake" if bad.loc[0, "y_3lop"] != "Human_Fake" else "Human_Authentic"
    bad.to_parquet(tmp_path / "val.parquet", index=False)
    with pytest.raises(ValueError):
        load_split("val", tmp_path)
    with pytest.raises(ValueError):
        load_split("dev", tmp_path)


def test_row_hash_ignores_column_order():
    df = _toy().head(20)
    assert row_hashes(df).equals(row_hashes(df[df.columns[::-1]]))


# ---------------------------------------------------------------- phần 2: split thật
HAVE_REAL = all((PROCESSED_DATA / f"{k}.parquet").exists() for k in SPLITS)


@pytest.mark.skipif(not HAVE_REAL, reason="chưa có 04_Data/processed/*.parquet (tải bản khoá)")
def test_real_split_passes_all_checks():
    sp = {k: load_split(k) for k in SPLITS}
    res = check_split(sp, CFG)
    assert res["ok"], res
    assert res["van_ban_trung"] == 0 and res["nhom_trung"] == 0 and res["san_pham_trung"] == 0
    assert res["psi_max"] < CFG["psi_max"]
