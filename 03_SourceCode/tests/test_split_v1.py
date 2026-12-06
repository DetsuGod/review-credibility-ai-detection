"""Task 11 v1-opspam: chia phương án B trên dữ liệu giả lập nhỏ."""
import numpy as np
import pandas as pd

from src.data.split import check_split_v1, make_split_v1

HOTELS = {1: ["hilton", "james", "monaco", "sofitel"], 2: ["affinia", "ambassador", "hardrock", "talbott"],
          3: ["conrad", "fairmont", "hyatt", "omni"], 4: ["homewood", "knickerbocker", "sheraton", "swissotel"],
          5: ["allegro", "amalfi", "intercontinental", "palmer"]}


def _fake():
    rows = []
    for f, hs in HOTELS.items():
        for h in hs:
            for pol in ("neg", "pos"):
                for lab in ("Gia", "That"):
                    for i in range(2):
                        rows.append({"review_id": f"S1_{pol}_{lab}_{h}_{i}", "source": "S1", "ott_fold": f,
                                     "entity": h, "polarity": pol, "y_t2": lab, "group_id": f"H_{h}",
                                     "text": f"{h} {pol} {lab} {i}", "y_3lop": "Human_Fake"})
    s2_split, s2_fold = {}, {}
    for i in range(30):
        rid = f"S2_{i}"
        rows.append({"review_id": rid, "source": "S2", "ott_fold": pd.NA, "entity": None, "polarity": None,
                     "y_t2": None, "group_id": f"C_{i}", "text": f"s2 text {i}", "y_3lop": "AI_Generated"})
        s2_split[rid] = ["train", "train", "val", "test"][i % 4] if i % 4 else "train"
        if s2_split[rid] == "train":
            s2_fold[rid] = i % 5
    return pd.DataFrame(rows), pd.Series(s2_split), pd.Series(s2_fold)


def test_split_v1_phuong_an_b():
    df, sp, fo = _fake()
    splits, meta = make_split_v1(df, sp, fo, {"s1_oof_sizes": [3, 3, 2, 2, 2]}, seed=317)
    assert meta["ott_fold_order"] == [3, 1, 2, 5, 4]
    assert set(splits["test"].query("source=='S1'").entity) == set(HOTELS[3])
    assert set(splits["val"].query("source=='S1'").entity) == set(HOTELS[1])
    res = check_split_v1(splits, n_input=len(df))
    assert res["ok"], res
    # S2 giữ đúng split và fold v0
    for name, part in splits.items():
        s2 = part[part.source == "S2"]
        assert (s2.review_id.map(sp) == name).all()
    tr = splits["train"]
    s2 = tr[tr.source == "S2"]
    assert (s2.review_id.map(fo) == s2.fold).all()
    sizes = tr[tr.source == "S1"].groupby("fold").entity.nunique().tolist()
    assert sizes == [3, 3, 2, 2, 2]


def test_split_v1_tat_dinh():
    df, sp, fo = _fake()
    a, _ = make_split_v1(df, sp, fo, {"s1_oof_sizes": [3, 3, 2, 2, 2]}, seed=317)
    b, _ = make_split_v1(df.sample(frac=1, random_state=1), sp, fo, {"s1_oof_sizes": [3, 3, 2, 2, 2]}, seed=317)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])
