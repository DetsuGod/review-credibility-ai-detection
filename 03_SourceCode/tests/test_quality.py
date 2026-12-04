"""Kiểm thử src.quality bằng ví dụ tính tay (Notebook GV C4 §3, bài 3) và bảng nhỏ tự dựng."""
import numpy as np
import pandas as pd
import pytest

from src.quality import (completeness, harmonize_category, impute_column, normalize_text, psi,
                         score_quality, simulated_batches, summarize, timeliness, validity)
from src.quality import acctempo as at


def _toy():
    return pd.DataFrame({
        "review_id": ["S1_a", "S1_b", "S2_00000", "S2_00001"],
        "source": ["S1", "S1", "S2", "S2"],
        "text": ["Great  product, works well", "ok", "I love it &amp; more words", "Nice item for the price"],
        "review_title": ["Great", None, None, None],
        "rating": [5, 5, 4, 7],
        "vp": [None] * 4,
        "category_raw": [None, None, "Books_5", "Books"],
        "product_id": ["B1", "B1", None, None],
        "product_title": ["Tool", None, None, None],
        "review_date": ["2020-01-01", "2020-01-02", None, None],
        "n_helpful": [0.0, 1.0, np.nan, np.nan],
        "n_photos": [0.0, np.nan, np.nan, np.nan],
        "label_raw": ["That", "Gia", "CG", "OR"],
    })


def test_completeness_by_source():
    c = completeness(_toy())
    assert c.iloc[0] == 1.0
    assert c.iloc[1] == pytest.approx(6 / 9)          # thiếu tiêu đề, tên sản phẩm, số ảnh
    assert c.iloc[2] == c.iloc[3] == 1.0              # S2 chỉ bắt buộc text, rating, category, nhãn


def test_validity_rules():
    v = validity(_toy())
    assert v.iloc[0] == pytest.approx(5 / 6)          # 2 khoảng trắng liền
    assert v.iloc[1] == pytest.approx(5 / 6)          # < 3 từ
    assert v.iloc[2] == pytest.approx(5 / 6)          # HTML entity
    assert v.iloc[3] == pytest.approx(5 / 6)          # rating 7


def test_timeliness_only_ai_rows():
    t = timeliness(_toy())
    assert t.isna().tolist() == [True, True, False, True]
    assert t.iloc[2] == 0.0                           # GPT-2 (2019) quá 1 chu kỳ 2 năm


def test_normalize_and_harmonize():
    assert normalize_text("  a&amp;b \n “c”  ") == 'a&b "c"'
    assert harmonize_category(pd.Series(["Books_5", None])).tolist()[0] == "Books"


def test_score_quality_shape_and_summary():
    s = score_quality(_toy(), near_dup=False)
    assert list(s.columns[2:]) == ["Completeness", "Uniqueness", "Timeliness", "Validity", "Accuracy", "Consistency"]
    assert s["Uniqueness"].eq(1).all()
    assert summarize(s)["Timeliness"] == 0.0          # chỉ 1 dòng áp dụng
    assert s.loc[2, "Consistency"] < 1                # category còn hậu tố _5


def test_exact_duplicate_conflict():
    d = _toy()
    d.loc[3, "text"] = d.loc[2, "text"]               # CG và OR cùng văn bản -> mâu thuẫn y_t1
    s = score_quality(d, near_dup=False)
    assert s.loc[[2, 3], "Uniqueness"].eq(0).all()


def test_impute_methods():
    d = _toy()
    assert impute_column(d, "review_title", "hang_so").isna().sum() == 0
    assert impute_column(d, "review_title", "mode").tolist() == ["Great"] * 4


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
