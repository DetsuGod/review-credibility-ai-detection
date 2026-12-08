"""Tests verifying Task 45 error analysis artifacts, val-only data guard, and explanations."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

SOURCE_CODE = Path(__file__).resolve().parents[1]
REPO_ROOT = SOURCE_CODE.parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

B7_DIR = REPO_ROOT / "06_Results" / "b7_danh_gia"
OUT_DIR = B7_DIR / "id45_outputs"


def test_task45_artifacts_exist_and_schema_complete() -> None:
    expected_files = [
        B7_DIR / "README.md",
        B7_DIR / "ID_45_phan_tich_loi_t1_va_pipeline_v1.md",
        OUT_DIR / "t45_confusion_matrices.csv",
        OUT_DIR / "t45_pipeline_3class_confusion.csv",
        OUT_DIR / "t45_slice_breakdowns.csv",
        OUT_DIR / "t45_deception_t1_fpr_slices.csv",
        OUT_DIR / "t45_50_misclassified_samples.csv",
        OUT_DIR / "t45_lgbm_shap_and_perm.csv",
        OUT_DIR / "t45_local_explanations.json",
        OUT_DIR / "t45_confusion_and_slices.png",
        OUT_DIR / "t45_lgbm_treeshap_summary.png",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"


def test_task45_50_misclassified_samples_and_slices() -> None:
    df_50 = pd.read_csv(OUT_DIR / "t45_50_misclassified_samples.csv")
    assert len(df_50) == 50
    assert (df_50["y_true"] != df_50["y_pred"]).all()
    assert df_50["root_cause"].notna().all()

    slices = pd.read_csv(OUT_DIR / "t45_slice_breakdowns.csv")
    pipe_slices = slices[slices["model"] == "T41_pipeline_v1_final"]
    assert set(pipe_slices["slice_col"]) == {"polarity", "entity", "len_bin"}
    assert {"hilton", "james", "monaco", "sofitel"}.issubset(set(pipe_slices["slice_val"]))
    assert {"ngan", "trung_binh", "dai"}.issubset(set(pipe_slices["slice_val"]))


def test_task45_treeshap_and_lime_explanations_valid() -> None:
    imp = pd.read_csv(OUT_DIR / "t45_lgbm_shap_and_perm.csv")
    assert len(imp) == 140
    assert (imp["group"] == "Stylometry").sum() == 12
    assert (imp["mean_abs_treeshap"] >= 0).all()

    loc = json.loads((OUT_DIR / "t45_local_explanations.json").read_text(encoding="utf-8"))
    assert len(loc["lgbm_treeshap_errors"]) >= 1
    assert len(loc["lime_sample_rows"]) >= 4
    targets = {r["lime_target"] for r in loc["lime_sample_rows"]}
    assert "T1_AI" in targets and "T2_Gia" in targets


def test_task45_never_loads_test_split_or_personal_paths() -> None:
    script_txt = (SOURCE_CODE / "scripts" / "13_task45_phan_tich_loi_val.py").read_text(encoding="utf-8")
    assert 'load_split("test"' not in script_txt and "load_split('test'" not in script_txt
    assert "test.parquet" not in script_txt.replace("test.parquet`", "").replace("`test.parquet`", "")

    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|\\Users\\", re.I)
    for target in [
        SOURCE_CODE / "scripts" / "13_task45_phan_tich_loi_val.py",
        B7_DIR / "ID_45_phan_tich_loi_t1_va_pipeline_v1.md",
        B7_DIR / "README.md",
    ]:
        assert not pat.search(target.read_text(encoding="utf-8")), f"Forbidden path in {target}"
