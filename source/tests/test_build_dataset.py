"""Test task 10 trên bảng nhỏ tự tạo (không cần file thô)."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.build import (  # noqa: E402
    assign_groups, assign_labels, dedup_exact, dedup_near, norm_text, validate,
)
from src.data.leak import s_leak_table  # noqa: E402
from src.data.raw import s1_direct_label  # noqa: E402


def _row(rid, source, text, label, rating=5, category=None, product=None):
    return {"review_id": rid, "source": source, "text": text, "review_title": None,
            "rating": rating, "vp": pd.NA, "category_raw": category, "product_id": product,
            "product_title": None, "review_date": None, "n_helpful": None, "n_photos": None,
            "label_raw": label}


def _frame(rows):
    return assign_labels(pd.DataFrame(rows))


def test_label_mapping_follows_plan_3_2():
    df = _frame([_row("S1_a", "S1", "x", "That"), _row("S1_b", "S1", "y", "Gia"),
                 _row("S2_0", "S2", "z", "CG"), _row("S2_1", "S2", "w", "OR")])
    assert df["y_t1"].tolist() == ["Nguoi", "Nguoi", "AI", "Nguoi"]
    assert df["y_t2"].tolist()[:2] == ["That", "Gia"] and df["y_t2"].iloc[2:].isna().all()
    assert df["y_3lop"].tolist()[:3] == ["Human_Authentic", "Human_Fake", "AI_Generated"]
    assert pd.isna(df["y_3lop"].iloc[3])


def test_s1_direct_label_and_strict_flag():
    raw = pd.DataFrame({
        # 0,5: Giả (sau ngày bắt đầu, 5 sao) -> khoảng ngày lớp Giả = 01/01–31/01/2020
        "review_date": ["2020-01-01", "2019-12-01", "2020-01-05", "2020-01-05", "2020-01-05",
                        "2020-01-31", "2020-03-01"],
        "fake_review_campaign_start_date": ["2020-01-01", "2020-01-01", None, None, None,
                                            "2020-01-01", None],
        "review_rating": [5, 5, 5, 4, 5, 5, 5],
        "fake_review_product": [False, False, False, False, True, False, False],
    })
    lab = s1_direct_label(raw)
    assert lab.iloc[0] == "Gia" and lab.iloc[5] == "Gia"
    assert pd.isna(lab.iloc[1])        # trước ngày bắt đầu chiến dịch
    assert lab.iloc[2] == "That" and lab.iloc[4] == "That"
    assert pd.isna(lab.iloc[3])        # 4 sao
    assert pd.isna(lab.iloc[6])        # ngoài khoảng ngày lớp Giả
    assert pd.isna(s1_direct_label(raw, strict_real=True).iloc[4])


def test_validate_logs_instead_of_dropping_silently():
    df = pd.DataFrame([_row("S2_0", "S2", "ok text", "CG", rating="5.0"),
                       _row("S2_1", "S2", "   ", "CG"),
                       _row("S2_2", "S2", "fine", "XX", rating=7)])
    valid, invalid = validate(df)
    assert valid["review_id"].tolist() == ["S2_0"] and valid["rating"].iloc[0] == 5
    assert set(invalid["review_id"]) == {"S2_1", "S2_2"}
    assert invalid.set_index("review_id").loc["S2_2", "ly_do"] == "rating_ngoai_1_5;nhan_khong_hop_le"


def test_exact_dedup_keeps_s1_and_drops_conflicts():
    df = _frame([
        _row("S2_5", "S2", "Same  TEXT here", "OR"),
        _row("S1_z", "S1", "same text here", "That"),     # S1 vs OR: không mâu thuẫn, giữ S1
        _row("S1_a", "S1", "good", "That"),
        _row("S1_b", "S1", "Good", "Gia"),                # mâu thuẫn Thật/Giả: bỏ cả nhóm
        _row("S2_9", "S2", "unique", "CG"),
    ])
    res = dedup_exact(df)
    assert sorted(res.kept["review_id"]) == ["S1_z", "S2_9"]
    assert res.removed["review_id"].tolist() == ["S2_5"] and res.removed["kept_id"].iloc[0] == "S1_z"
    assert sorted(res.conflict["review_id"]) == ["S1_a", "S1_b"]


def test_near_dedup_is_deterministic_and_merges_close_texts():
    base = "this blender is really great for smoothies and soups every single morning at home"
    df = _frame([_row("S2_1", "S2", base, "CG"),
                 _row("S2_0", "S2", base + " wow", "CG"),
                 _row("S2_2", "S2", "completely different words about a lamp that broke quickly", "CG")])
    r1 = dedup_near(df, k=5, threshold=0.9, num_perm=128, seed=317)
    r2 = dedup_near(df.iloc[::-1], k=5, threshold=0.9, num_perm=128, seed=317)
    assert sorted(r1.kept["review_id"]) == sorted(r2.kept["review_id"]) == ["S2_0", "S2_2"]
    assert r1.pairs.values.tolist() == r2.pairs.values.tolist()


def test_groups_link_cg_and_or_sharing_prefix():
    df = _frame([_row("S2_3", "S2", "I bought this for my son and he loves it", "CG", category="Toys"),
                 _row("S2_1", "S2", "I bought this for my son but it broke", "OR", category="Toys"),
                 _row("S2_2", "S2", "I bought this for my son yes", "OR", category="Books"),
                 _row("S1_x", "S1", "short", "Gia", product="B01")])
    out, _ = assign_groups(df, prefix_words=5)
    g = out.set_index("review_id")["group_id"]
    assert g["S2_3"] == g["S2_1"] == "C_S2_1"
    assert g["S2_2"] == "C_S2_2" and g["S1_x"] == "P_B01"


def test_norm_text():
    assert norm_text("  Hello\n\tWORLD  ") == "hello world"


def test_s_leak_flags_perfect_shortcut():
    rows = [_row(f"S1_{i:03d}", "S1", f"text number {i}", "Gia" if i % 2 else "That") for i in range(40)]
    rows += [_row(f"S2_{i:03d}", "S2", f"other text {i}", "CG", category="X") for i in range(40)]
    df = _frame(rows)
    df["review_date"] = None
    t = s_leak_table(df, folds=5, seed=317).set_index(["dich", "dac_diem"])
    assert t.loc[("source", "category"), "auc"] == 1.0
    assert t.loc[("y_t2", "category"), "ghi_chu"] == "hang_so_trong_tap_nay"
