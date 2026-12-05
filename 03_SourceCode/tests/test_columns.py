"""Task 12: cổng chặn cột rò rỉ ở đầu vào mô hình."""
from pathlib import Path

import pandas as pd
import pytest

from src.data.columns import COLUMN_ROLES, FORBIDDEN_COLS, MODEL_INPUT_COLS, model_input, unknown_columns

LEAKY = ["source", "benchmark", "domain", "entity", "rating", "category_raw", "polarity", "writer_type",
         "label_raw", "y_t1", "y_t2", "y_3lop", "group_id", "fold", "ott_fold", "cluster_dup_id"]


def test_chi_text_la_dau_vao():
    assert MODEL_INPUT_COLS == ("text",)
    for c in LEAKY:
        assert c in FORBIDDEN_COLS


def test_model_input_bo_cot_cam():
    df = pd.DataFrame({"text": ["a"], "source": ["S1"], "rating": [5]})
    out = model_input(df)
    assert list(out.columns) == ["text"]
    with pytest.raises(ValueError):
        model_input(df, cols=("text", "source"))


def test_moi_cot_v1_co_vai_tro():
    p = Path(__file__).resolve().parents[2] / "04_Data/processed/v1_opspam/train.parquet"
    if not p.exists():
        pytest.skip("chưa có split v1")
    cols = pd.read_parquet(p).columns
    assert unknown_columns(pd.DataFrame(columns=cols)) == []
    assert set(COLUMN_ROLES) >= set(cols)


def test_cot_deception_deu_co_vai_tro():
    from src.data.columns import unknown_columns
    from src.paths import ROOT
    p = ROOT / "04_Data/processed/v1_deception/train.parquet"
    if not p.exists():
        import pytest
        pytest.skip("chưa có split Deception")
    import pandas as pd
    assert unknown_columns(pd.read_parquet(p)) == []
