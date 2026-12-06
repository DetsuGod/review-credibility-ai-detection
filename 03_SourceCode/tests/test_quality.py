"""Kiểm thử src.quality bằng ví dụ tính tay (Notebook GV C4 §3, bài 3) và bảng nhỏ tự dựng."""
import numpy as np
import pandas as pd
import pytest

from src.quality import (completeness, harmonize_category, impute_column, normalize_text, polarity_from_rating,
                         psi, score_quality, simulated_batches, timeliness, validity)
from src.quality import acctempo as at


def _toy():
    """2 dòng OpSpam (S1), 2 dòng S2 theo lược đồ v1-opspam."""
    return pd.DataFrame({
        "review_id": ["S1_neg_d_a_1", "S1_pos_t_a_1", "S2_00000", "S2_00001"],
        "source": ["S1", "S1", "S2", "S2"],
        "benchmark": ["opspam", "opspam", "s2", "s2"],
        "domain": ["hotel", "hotel", "product", "product"],
        "text": ["Great  hotel, " + "x " * 80, "ok", "I love it &amp; more words", "Nice item for the price"],
        "rating": pd.array([pd.NA, pd.NA, 4, 7], dtype="Int64"),
        "category_raw": [None, None, "Books_5", "Books"],
        "entity": ["a", None, "Books_5", "Books"],
        "polarity": ["neg", "pos", None, None],
        "writer_type": ["turker", "customer", "gpt2", "gpt2"],
        "ott_fold": pd.array([1, 1, pd.NA, pd.NA], dtype="Int64"),
        "label_raw": ["deceptive", "truthful", "CG", "OR"],
    })


def test_completeness_by_source():
    c = completeness(_toy())
    assert c.iloc[0] == 1.0
    assert c.iloc[1] == pytest.approx(5 / 6)          # OpSpam thiếu entity
    assert c.iloc[2] == c.iloc[3] == pytest.approx(5 / 6)   # S2 thiếu polarity của lược đồ chung


def test_validity_rules():
    v = validity(_toy())
    assert v.iloc[0] == pytest.approx(6 / 7)          # 2 khoảng trắng liền (Q-10 không áp dụng cho S1)
    assert v.iloc[1] == pytest.approx(5 / 7)          # < 3 từ và < 150 ký tự (Q-21)
    assert v.iloc[2] == pytest.approx(6 / 7)          # HTML entity
    assert v.iloc[3] == pytest.approx(6 / 7)          # rating 7


def test_timeliness_source_level():
    t = timeliness(_toy())
    assert t.notna().all()
    assert t.eq(0).all()                              # mọi nguồn thu trước một chu kỳ LLM 2 năm
    assert timeliness(_toy(), reference_year=2019.6).iloc[2] == pytest.approx(0.75)


def test_normalize_and_harmonize():
    assert normalize_text("  a&amp;b \n “c”  ") == 'a&b "c"'
    assert harmonize_category(pd.Series(["Books_5", None])).tolist()[0] == "Books"


def test_score_quality_shape_and_summary():
    s = score_quality(_toy(), near_dup=False)
    assert list(s.columns[2:]) == ["Completeness", "Uniqueness", "Timeliness", "Validity", "Accuracy", "Consistency"]
    assert s["Uniqueness"].eq(1).all()
    assert s["Accuracy"].eq(1).all()
    assert s.loc[2, "Consistency"] < 1                # category còn hậu tố _5
    assert s.loc[3, "Consistency"] < 1                # S2-OR mà writer_type gpt2 (Q-24)


def test_cell_balance_and_writer():
    from src.quality.dq import cell_balance, writer_ok
    d = pd.DataFrame({"review_id": [f"r{i}" for i in range(21)], "benchmark": "opspam", "entity": "a",
                      "polarity": "pos", "label_raw": ["deceptive"] * 20 + ["truthful"],
                      "writer_type": ["turker"] * 20 + ["turker"]})
    cb = cell_balance(d)
    assert cb[:20].eq(1).all() and cb[20] == 0        # ô deceptive đủ 20, ô truthful chỉ 1
    assert writer_ok(d)[20] == 0


def test_exact_duplicate_conflict():
    d = _toy()
    d.loc[3, "text"] = d.loc[2, "text"]               # CG và OR cùng văn bản -> mâu thuẫn y_t1
    s = score_quality(d, near_dup=False)
    assert s.loc[[2, 3], "Uniqueness"].eq(0).all()


def test_impute_methods():
    d = _toy()
    assert impute_column(d, "polarity", "hang_so").isna().sum() == 0
    assert impute_column(d, "polarity", "tu_rating").tolist()[2] == "pos"   # 4 sao
    assert polarity_from_rating(pd.Series([1, 2, 4, 5])).tolist() == ["neg", "neg", "pos", "pos"]


def test_batches_and_psi():
    b = simulated_batches(pd.DataFrame({"review_id": [f"x{i:02d}" for i in range(20)]}), n=10)
    assert b.value_counts().eq(2).all()
    x = pd.Series(np.arange(100.0))
    assert psi(x, x) == pytest.approx(0, abs=1e-9)


def test_acctempo_slide25_and_bt3():
    san = {"s_nan": 1.0, "s_maj/jsd": 0.9651, "s_ent": 0.5968, "s_drift": 0.9650, "s_eff": 1.0, "s_leak": 0.3241}
    assert round(at.s_san(san), 4) == 0.7515
    C = np.array([[50, 8, 2], [10, 30, 5], [3, 4, 13]])          # bài 3 C4
    yt = np.repeat(np.repeat(np.arange(3), 3), C.ravel())
    yp = np.repeat(np.tile(np.arange(3), 3), C.ravel())
    Sp = at.s_perf(at.perf(yt, yp))
    Ss = at.s_san({"s_nan": 1.0, "s_maj/jsd": 0.95, "s_ent": 0.70, "s_drift": 0.96, "s_eff": 0.90, "s_leak": 0.30})
    assert np.allclose([Sp, Ss, at.m3(Sp, Ss)], [0.7531, 0.7460, 0.7502], atol=1e-3)
    assert at.quadrant(Ss, Sp) == "Q2"


def test_s_leak_constant_mask():
    y = np.array([0, 1] * 10)
    assert at.s_leak(np.zeros((20, 0)), y, np.zeros((20, 0)), y) == 0.5
    m = y[:, None].astype(float)                       # chỉ báo thiếu trùng nhãn -> AUC 1 -> s_leak 0
    assert at.s_leak(m, y, m, y) == pytest.approx(0.0)
