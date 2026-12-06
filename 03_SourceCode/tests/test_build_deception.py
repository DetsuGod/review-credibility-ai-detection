"""Task 10 — bộ Deception (S1b). Cần file thô ở 04_Data/raw (không commit) nên bỏ qua nếu thiếu."""
import pandas as pd
import pytest

from src.data.raw import LI2014_FILE, OPSPAM_DIR, load_li2014, load_opspam
from src.paths import RAW_DATA

pytestmark = pytest.mark.skipif(not (RAW_DATA / LI2014_FILE).exists() or not (RAW_DATA / OPSPAM_DIR).exists(),
                                reason="thiếu file thô")


def test_khoi_dung_so_dem_li2014():
    d = load_li2014()
    g = d.groupby(["domain", "label"]).size().to_dict()
    assert g == {("doctor", "deceptive"): 356, ("doctor", "truthful"): 200,
                 ("hotel", "deceptive"): 1080, ("hotel", "truthful"): 800,
                 ("restaurant", "deceptive"): 200, ("restaurant", "truthful"): 200}
    assert (d.loc[d["writer_type"] == "employee", "domain"] == "hotel").sum() == 280


def test_khop_opspam_dung_khoi():
    from src.data.build_deception import match_opspam
    m = match_opspam(load_li2014(), load_opspam(RAW_DATA / OPSPAM_DIR))
    hit = m[m["opspam_review_id"].notna()]
    assert len(hit) == 1600 and hit["entity"].nunique() == 20
    assert (hit["polarity"].values == hit["opspam_review_id"].str[3:6].values).all()


def test_khong_co_nhan_lech_khi_doi_khoi():
    d = load_li2014()
    assert d.groupby(["domain", "polarity", "writer_type"])["label"].nunique().max() == 1
