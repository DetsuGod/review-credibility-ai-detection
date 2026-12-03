"""Task 12 — kiểm tra EDA. Phần 1 chạy trên bảng tự tạo; phần 2 chạy trên train thật nếu có."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_CODE))

from src.eda.eda import (data_dictionary, fig07_groups, ngram_contrast, run_eda,  # noqa: E402
                         text_features, vn)
from src.paths import PROCESSED_DATA, RESULTS  # noqa: E402


def _s1_toy(seed: int = 0) -> pd.DataFrame:
    """60 sản phẩm Giả, 60 Thật. 'brandx' chỉ có trong 1 sản phẩm Giả rất lớn (thương hiệu);
    'sturdy' có trong nhiều sản phẩm Giả; 'refund' có trong nhiều sản phẩm Thật."""
    rng = np.random.default_rng(seed)
    rows, i = [], 0
    for p in range(120):
        gia = p < 60
        n = 300 if p == 0 else int(rng.integers(2, 8))
        for _ in range(n):
            words = ["product", "works"]
            if p == 0:
                words.append("brandx")
            if gia and rng.random() < 0.6:
                words.append("sturdy")
            if not gia and rng.random() < 0.6:
                words.append("refund")
            if rng.random() < 0.3:
                words += ["sturdy", "refund"]
            rows.append(dict(review_id=f"S1_{i}", source="S1", text="  ".join(words), product_id=f"P{p}",
                             y_t2="Gia" if gia else "That"))
            i += 1
    return pd.DataFrame(rows)


def test_ngram_contrast_is_product_level():
    ng = ngram_contrast(_s1_toy(), min_df=1, min_products=5)
    assert "brandx" not in set(ng.ngram)              # chỉ 1 sản phẩm -> bị loại dù có 300 review
    assert "sturdy" in ng.head(2).ngram.tolist() and ng.iloc[-1].ngram == "refund"
    assert not ng.ngram.str.contains("  ").any()


def test_text_features_and_vn_format():
    f = text_features(pd.DataFrame({"text": ["Good.", "bad  one", "a\nb", "it’s &amp; ok"]}))
    assert f["dau_cau_cuoi"].tolist() == [True, False, False, False]
    assert f["hai_khoang_trang"].tolist() == [False, True, False, False]
    assert f["xuong_dong"].tolist() == [False, False, True, False]
    assert f["nhay_cong"].iloc[3] and f["html_entity"].iloc[3]
    assert vn(12345.678, 1) == "12.345,7" and vn(0.5, 2) == "0,50"


def test_data_dictionary_covers_all_columns():
    df = pd.DataFrame({"review_id": ["a", "b"], "source": ["S1", "S2"], "y_3lop": ["Human_Fake", None],
                       "category_raw": [None, "Books_5"], "vp": [None, None], "extra": [1, 2]})
    d = data_dictionary(df).set_index("cot")
    assert list(d.index[:-1]) == list(df.columns) and d.index[-1] == "split"
    assert d.loc["y_3lop", "loai_thieu"].startswith("có chủ đích")
    assert d.loc["category_raw", "loai_thieu"].startswith("theo nguồn")
    assert d.loc["vp", "loai_thieu"] == "trống toàn bộ"
    assert d.loc["extra", "y_nghia"] == "(chưa mô tả)"           # cột mới chưa mô tả thì lộ ra


def test_groups_detects_mixed_product(tmp_path):
    s2 = pd.DataFrame({"review_id": ["S2_a", "S2_b", "S2_c"], "source": "S2", "group_id": ["C_1", "C_1", "C_2"]})
    s1 = _s1_toy().assign(group_id=lambda d: "P_" + d.product_id)
    s1.loc[s1.index[-1], "y_t2"] = "Gia"                         # sản phẩm cuối có cả hai nhãn
    df = pd.concat([s1, s2], ignore_index=True)
    s = fig07_groups(df, tmp_path)
    assert s["san_pham_2_nhan"] == 1 and s["so_san_pham"] == 120
    assert s["s2_so_nhom"] == 2 and s["s2_nhom_max"] == 2


# ---------------------------------------------------------------- phần 2: train thật
HAVE_REAL = (PROCESSED_DATA / "train.parquet").exists()


@pytest.mark.skipif(not HAVE_REAL, reason="chưa có 04_Data/processed/train.parquet (tải bản khoá)")
def test_real_eda_runs_and_is_deterministic(tmp_path):
    from src.data import load_split
    train = load_split("train")
    meta = {"task": 12, "nguoi_tao": "test", "train_sha256": "x", "thu_vien": "x"}
    args = (RESULTS / "b3_eda" / "split_strata.csv", meta, RESULTS / "b3_eda" / "s_leak.csv")
    a = run_eda(train, tmp_path / "a", *args)
    run_eda(train, tmp_path / "b", *args)
    for name in ["eda_summary.json", "BAO_CAO_EDA.md", "tu_dien_du_lieu.csv", "eda_01_label_distribution.png",
                 "eda_08_top_ngrams.png"]:
        h = [hashlib.sha256((tmp_path / k / name).read_bytes()).hexdigest() for k in "ab"]
        assert h[0] == h[1], name
    assert len(list((tmp_path / "a").glob("eda_0*.png"))) == 9
    rep = (tmp_path / "a" / "BAO_CAO_EDA.md").read_text(encoding="utf-8")
    assert "{" not in rep and "nan" not in rep.lower() and rep.count("### eda_0") == 9
    assert vn(a["eda_01"]["tong"]["train"]) in rep and a["eda_01"]["tong"]["train"] == len(train)
    assert a["eda_07"]["san_pham_2_nhan"] == 0
    json.loads((tmp_path / "a" / "eda_summary.json").read_text(encoding="utf-8"))
