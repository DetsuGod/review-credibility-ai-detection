"""Task 53: số trên trang Làm giàu phải khớp file kết quả gốc (task 31, 37, 54)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import lam_giau_data as ld

T37 = ld.B5_DIR / "raw_vs_enriched" / "t37_v1_summary.csv"


def _macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    yp = (p >= 0.5).astype(int)
    tp, fp = int(((y == 1) & (yp == 1)).sum()), int(((y == 0) & (yp == 1)).sum())
    fn, tn = int(((y == 1) & (yp == 0)).sum()), int(((y == 0) & (yp == 0)).sum())
    return 0.5 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp))


def test_handoff_text_and_c5_numbers_match_csv():
    txt = ld.load_handoff_text()
    assert txt.startswith("**Tóm tắt nghiệp vụ")
    c5 = ld.load_clusters().query("cluster_key == 'C5_SOTA_DeBERTa_Qwen3B' and context == 'D0_Raw'").iloc[0]
    assert f"{c5['Macro_F1_3c_mean']:.4f}".replace(".", ",") in txt
    assert f"{c5['Recall_Fake_mean']:.2%}".replace(".", ",") in txt
    assert f"{c5['FPR_to_oan_mean']:.2%}".replace(".", ",") in txt


def test_gate_table_only_u1_tier1_passes_quick_test():
    gt = ld.load_gate_table()
    passed = gt[gt["ket_luan_thu_nhanh"] == "Qua thử nhanh 1 seed"]
    assert passed["ma"].tolist() == ["U1 (Tầng 1)"]
    u3 = gt[gt["ma"] == "U3"].iloc[0]
    assert "G1" in u3["ket_luan_thu_nhanh"]
    u1_op = gt[(gt["ma"] == "U1") & (gt["tang"] == "T2 (v1_opspam)")].iloc[0]
    assert u1_op["g1"].startswith("ĐẠT") and "G4" in u1_op["ket_luan_thu_nhanh"]
    u1_dec = gt[(gt["ma"] == "U1") & (gt["tang"] == "T2 (v1_deception)")].iloc[0]
    assert u1_dec["g1"].startswith("CHẶN")


def test_page_does_not_read_old_s1_h0_h3():
    src = (DEMO_DIR / "lam_giau_data.py").read_text(encoding="utf-8")
    src += (DEMO_DIR / "pages" / "05_Lam_giau_H1.py").read_text(encoding="utf-8")
    assert '"h0_h3"' not in src and "/h0_h3" not in src
    assert "test.parquet" not in src


def test_review_predictions_reproduce_task37():
    rv = ld.load_review_predictions()
    if rv is None:
        pytest.skip("Chưa chạy scripts/16_task53_tuong_tac_lam_giau_v1.py")
    assert "text" not in rv.columns
    ref = pd.read_csv(T37)
    for scope, sub in rv.groupby("scope"):
        y = (sub["y_true"] == sub["pos_label"]).astype(int).to_numpy()
        for col, ctx in (("p_D0", "D0_Raw"), ("p_lam_giau", sub["ctx_lam_giau"].iloc[0])):
            exp = ref.query("scope == @scope and model_key == 'M2_ML_LightGBM' and context == @ctx")["Macro_F1_mean"]
            assert abs(_macro_f1(y, sub[col].to_numpy()) - float(exp.iloc[0])) < 1e-4
        assert sub["doi_du_doan"].sum() == (sub["loai_doi"] if "loai_doi" in sub else sub.apply(
            ld.change_type, axis=1)).ne("Không đổi").sum()
        pct_cols = [c for c in sub.columns if c.startswith("pct_") and sub[c].notna().any()]
        assert ((sub[pct_cols] >= 0) & (sub[pct_cols] <= 1)).all().all()
        if scope.startswith("T1"):  # Tầng 1 cấm E_HQ
            assert sub[[c for c in sub.columns if c.startswith("pol_")]].isna().all().all()
