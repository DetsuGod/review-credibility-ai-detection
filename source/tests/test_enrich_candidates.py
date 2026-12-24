import numpy as np
import pandas as pd

from src.enrich.candidates import (eda_augment, entity_key, g2_gate, max_sim_other_entity, max_sim_other_product,
                                   polarity_regression, probe_auc, probe_auc_multiclass, psycholinguistic,
                                   split_sentences, strip_final_punct, stylometry)


def test_stylometry_tinh_tay():
    s = stylometry(pd.Series(["The cat sat. The dog ran.", ""]))
    # 6 từ, 2 câu, 6 âm tiết: Flesch = 206.835 - 1.015*3 - 84.6*1
    assert np.isclose(s.loc[0, "sty_flesch"], 206.835 - 1.015 * 3 - 84.6)
    assert np.isclose(s.loc[0, "sty_ttr"], 5 / 6) and np.isclose(s.loc[0, "sty_sent_len"], 3)
    assert s.loc[1].isna().all()


def test_split_sentences():
    assert split_sentences("A b. C d! E?") == ["A b.", "C d!", "E?"]


def test_max_sim_loai_cung_san_pham_va_cung_fold():
    E = np.eye(3, dtype=np.float32)
    E = np.vstack([E[0], E[0], E[0] * 0.6 + E[1] * 0.8])
    prod = np.array(["a", "a", "b"])
    fold = np.array([0, 1, 1])
    # dòng 0 trùng hệt dòng 1 nhưng cùng sản phẩm -> phải lấy dòng 2 (0,6)
    r = max_sim_other_product(E, prod, None, E, prod, fold)
    assert np.isclose(r[0], 0.6)
    # dòng 2 (fold 1): chỉ được nhìn fold 0 -> dòng 0
    r = max_sim_other_product(E[2:], prod[2:], fold[2:], E, prod, fold)
    assert np.isclose(r[0], 0.6)


def test_g2_gate_ly_do():
    r = g2_gate(np.array([0.9, 0.8, 0.95, 0.99]), np.array(["T", "T", "T", "T"]), np.array(["T", "T", "G", "T"]),
                np.array([0.1, 0.1, 0.1, 0.1]), np.array([0.12, 0.1, 0.1, 0.2]), np.array([False, False, False, True]))
    assert list(r) == ["", "sbert_duoi_nguong", "lat_nhan_t2", "trung_nguyen_van;p_ai_tang_qua_delta"]


def test_eda_tat_dinh_theo_seed_va_giu_cau_ngan():
    t = "this charger works very well with my phone"
    assert eda_augment(t, 0.1, np.random.default_rng(3)) == eda_augment(t, 0.1, np.random.default_rng(3))
    assert eda_augment("ok", 0.1, np.random.default_rng(0)) == "ok"


def test_psycholinguistic_dem():
    p = psycholinguistic(pd.Series(["I love my best phone!"]))
    assert np.isclose(p.loc[0, "psy_first_person"], 2 / 5) and np.isclose(p.loc[0, "psy_superlative"], 1 / 5)


def test_probe_auc_tin_hieu_va_nhieu():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(200)]
    folds = np.tile(np.arange(5), 80)
    assert probe_auc(pd.DataFrame({"x": y + rng.normal(0, 0.1, 400)}), y, folds) > 0.99
    assert abs(probe_auc(pd.DataFrame({"x": rng.normal(size=400)}), y, folds) - 0.5) < 0.1


def test_entity_key_thieu_entity_khong_gop_chung():
    k = entity_key(pd.Series(["a", None, None, "a"]), pd.Series(["r0", "r1", "r2", "r3"]))
    assert k[0] == k[3] and k[1] != k[2]
    # hai dòng thiếu entity giống hệt nhau vẫn là láng giềng hợp lệ của nhau
    E = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    kk = entity_key(pd.Series([None, None]), pd.Series(["x", "y"]))
    assert np.isclose(max_sim_other_entity(E, kk, None, E, kk, np.array([0, 1]))[0], 1.0)
    assert max_sim_other_product is max_sim_other_entity


def test_strip_final_punct():
    assert strip_final_punct(pd.Series(["Great hotel!! ", "ok.\"", "no"])).tolist() == ["Great hotel", "ok", "no"]


def test_probe_auc_multiclass_thay_lop_dung():
    rng = np.random.default_rng(0)
    y = np.repeat(["h1", "h2", "h3"], 60)
    X = pd.DataFrame({"x": np.repeat([0.0, 5.0, 10.0], 60) + rng.normal(0, 0.5, 180)})
    assert probe_auc_multiclass(X, y) > 0.99
    assert abs(probe_auc_multiclass(pd.DataFrame({"x": rng.normal(size=180)}), y) - 0.5) < 0.15


def test_polarity_regression_chi_doc_van_ban():
    txt = pd.Series(["great lovely room", "awful dirty room", "great staff", "dirty awful bed"] * 5)
    pol = pd.Series(["pos", "neg", "pos", "neg"] * 5)
    r = polarity_regression(txt, pol, pd.Series(["great lovely", "awful dirty"]))
    assert list(r.columns) == ["pol_hat", "pol_bat_dinh"]
    assert r.loc[0, "pol_hat"] > 0.5 > r.loc[1, "pol_hat"]
    assert ((r["pol_bat_dinh"] >= 0) & (r["pol_bat_dinh"] <= 1)).all()
