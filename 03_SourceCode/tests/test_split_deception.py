"""Task 11 — split Deception. Cần file đã dựng ở 04_Data (không commit) nên bỏ qua nếu thiếu."""
import pandas as pd
import pytest

from src.paths import ROOT

D = ROOT / "04_Data/processed/v1_deception"
pytestmark = pytest.mark.skipif(not (D / "train.parquet").exists(), reason="chưa chạy 01_split_dataset --data-version deception")


def test_opspam_giu_tap_v1():
    led = pd.read_csv(ROOT / "04_Data/processed/v1_opspam/row_hashes.csv.gz").set_index("review_id")["split"]
    for name in ("train", "val"):
        part = pd.read_parquet(D / f"{name}.parquet", columns=["opspam_review_id"])
        assert (part["opspam_review_id"].dropna().map(led) == name).all()


def test_fold_chi_trong_train_va_khong_trung_nhom():
    tr = pd.read_parquet(D / "train.parquet")
    va = pd.read_parquet(D / "val.parquet")
    assert "fold" not in va and sorted(tr["fold"].unique()) == [0, 1, 2, 3, 4]
    assert not set(tr["group_id"]) & set(va["group_id"])
