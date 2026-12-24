"""Task 2: kiểm cấu trúc OpSpam v1.4 (bỏ qua nếu máy chưa có file thô)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.raw import OPSPAM_DIR, OPSPAM_N, load_opspam  # noqa: E402
from src.paths import RAW_DATA  # noqa: E402

pytestmark = pytest.mark.skipif(not (RAW_DATA / OPSPAM_DIR).exists(), reason="chưa có OpSpam thô")


@pytest.fixture(scope="module")
def df():
    return load_opspam()


def test_kich_thuoc_va_o(df):
    assert len(df) == OPSPAM_N
    assert df["hotel"].nunique() == 20
    # mỗi khách sạn đúng 20 review ở mỗi ô cực tính × nhãn
    assert (df.groupby(["polarity", "label", "hotel"]).size() == 20).all()


def test_fold_chua_tron_khach_san(df):
    # mỗi fold Ott chứa đúng 4 khách sạn, khách sạn không trải qua 2 fold
    assert (df.groupby("hotel")["fold"].nunique() == 1).all()
    assert (df.groupby("fold")["hotel"].nunique() == 4).all()


def test_ban_trung_chinh_xac(df):
    dup = df[df["text"].duplicated(keep=False)]
    assert len(dup) == 8
    assert set(dup["polarity"]) == {"negative"} and set(dup["label"]) == {"truthful"}
