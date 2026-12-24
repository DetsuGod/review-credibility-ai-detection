"""Test task 10 v1-opspam trên bảng nhỏ tự tạo (không cần file thô)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.build import dedup_exact  # noqa: E402
from src.data.build_v1 import (assign_groups_v1, assign_labels_v1, check_opspam_cells,  # noqa: E402
                               normalize_opspam, validate_v1)
from src.data.leak import leak_features_v1, s_leak_table  # noqa: E402


def _opspam(rows):
    return pd.DataFrame([{"polarity": p, "label": lab, "source": "x", "fold": f, "hotel": h,
                          "file_idx": i, "file": f"{p}_polarity/x/fold{f}/{lab[0]}_{h}_{i}.txt", "text": t}
                         for p, lab, f, h, i, t in rows])


def _s2(rid, text, label, cat="Books"):
    return {"review_id": rid, "source": "S2", "benchmark": "s2", "domain": "product", "text": text,
            "rating": 5, "category_raw": cat, "entity": cat, "polarity": pd.NA,
            "writer_type": "gpt2" if label == "CG" else "customer",
            "ott_fold": pd.NA, "label_raw": label}


def test_normalize_opspam_ids_and_columns():
    d = normalize_opspam(_opspam([("negative", "truthful", 3, "omni", 5, "a b"),
                                  ("positive", "deceptive", 1, "hilton", 5, "c d")]))
    assert d["review_id"].tolist() == ["S1_neg_t_omni_5", "S1_pos_d_hilton_5"]
    assert d["writer_type"].tolist() == ["customer", "turker"]
    assert d["ott_fold"].tolist() == [3, 1] and d["rating"].isna().all()


def test_labels_and_validate():
    d = normalize_opspam(_opspam([("negative", "truthful", 1, "h", 1, "x y"),
                                  ("negative", "deceptive", 1, "h", 2, "  ")]))
    d = pd.concat([d, pd.DataFrame([_s2("S2_00000", "z w", "CG"), _s2("S2_00001", "q", "OR")])],
                  ignore_index=True)
    ok, bad = validate_v1(d)
    assert bad["ly_do"].tolist() == ["text_rong"]          # S1 không cần rating
    lab = assign_labels_v1(ok)
    assert lab["y_t2"].tolist()[:1] == ["That"] and lab["y_3lop"].tolist() == ["Human_Authentic", "AI_Generated", None]


def test_exact_dup_keeps_smaller_file_index():
    d = normalize_opspam(_opspam([("negative", "truthful", 1, "monaco", 17, "Same text."),
                                  ("negative", "truthful", 1, "monaco", 20, "same   TEXT.")]))
    res = dedup_exact(assign_labels_v1(d))
    assert res.kept["review_id"].tolist() == ["S1_neg_t_monaco_17"]


def test_cells_check_and_groups():
    rows = [(p, lab, 1, "h", i, f"{p} {lab} {i}") for p in ("negative", "positive")
            for lab in ("truthful", "deceptive") for i in range(19)]
    with pytest.raises(ValueError):
        check_opspam_cells(normalize_opspam(_opspam(rows)))
    d = assign_labels_v1(normalize_opspam(_opspam(rows[:2])))
    g, stats = assign_groups_v1(d, 5)
    assert set(g["group_id"]) == {"H_h"} and stats["s1_so_khach_san"] == 1


def test_s_leak_v1_runs():
    rows = [("negative" if i % 2 else "positive", "truthful" if i % 4 < 2 else "deceptive", 1, "h",
             i, "word " * (5 + i)) for i in range(40)]
    d = assign_labels_v1(normalize_opspam(_opspam(rows)))
    d = pd.concat([d, assign_labels_v1(pd.DataFrame([_s2(f"S2_{i:05d}", "w " * (3 + i), "CG" if i % 2 else "OR")
                                                     for i in range(40)]))], ignore_index=True)
    t = s_leak_table(d, folds=2, seed=317, features=leak_features_v1)
    assert set(t["dich"]) == {"y_t1", "source", "y_t2"}
    assert t.loc[(t.dich == "source") & (t.dac_diem == "domain"), "auc"].item() == 1.0
