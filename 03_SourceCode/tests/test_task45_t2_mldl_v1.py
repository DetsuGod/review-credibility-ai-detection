"""Tests verifying Task 45 (Phan Khanh — T2 ML/DL) val error analysis, 50 samples & TreeSHAP/Attention."""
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
OUT_DIR = B7_DIR / "id45_t2_outputs"


def test_task45_t2_artifacts_exist_and_nonempty() -> None:
    expected = [
        B7_DIR / "README.md",
        B7_DIR / "ID_45_phan_tich_loi_t2_mldl_v1.md",
        OUT_DIR / "t45_t2_confusion_matrices.csv",
        OUT_DIR / "t45_t2_slice_breakdowns.csv",
        OUT_DIR / "t45_t2_greyzone_impact.csv",
        OUT_DIR / "t45_t2_model_agreement.csv",
        OUT_DIR / "t45_t2_50_misclassified_samples.csv",
        OUT_DIR / "t45_t2_lgbm_shap_and_perm.csv",
        OUT_DIR / "t45_t2_svc_linear_weights.csv",
        OUT_DIR / "t45_t2_attr_attention_summary.csv",
        OUT_DIR / "t45_t2_local_explanations.json",
        OUT_DIR / "t45_t2_confusion_and_slices.png",
        OUT_DIR / "t45_t2_lgbm_treeshap_summary.png",
        OUT_DIR / "t45_t2_attr_attention_and_causes.png",
    ]
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty T2 Task 45 artifact: {path}"


def test_task45_t2_confusion_slices_and_50_samples() -> None:
    cm = pd.read_csv(OUT_DIR / "t45_t2_confusion_matrices.csv")
    assert set(cm["benchmark"]) == {"v1_opspam", "v1_deception"}
    assert set(cm["model"]) == {"PP2a_HybridSVC_5seed_ens", "PP6_InductiveAttr_5seed_ens", "PP2b_HybridLGBM_tuned_t32"}
    assert (cm.loc[cm["benchmark"] == "v1_opspam", "n"] == 319).all()
    assert (cm.loc[cm["benchmark"] == "v1_deception", "n"] == 566).all()

    df_50 = pd.read_csv(OUT_DIR / "t45_t2_50_misclassified_samples.csv")
    assert len(df_50) == 50
    assert (df_50["benchmark"] == "v1_opspam").sum() == 25
    assert (df_50["benchmark"] == "v1_deception").sum() == 25
    assert ((df_50["y_pred_pp2a"] != df_50["y_true"]) | (df_50["y_pred_pp6"] != df_50["y_true"])).all()
    assert df_50["root_cause"].notna().all()

    slices = pd.read_csv(OUT_DIR / "t45_t2_slice_breakdowns.csv")
    op_slices = set(slices.loc[slices["benchmark"] == "v1_opspam", "slice_col"])
    dec_slices = set(slices.loc[slices["benchmark"] == "v1_deception", "slice_col"])
    assert {"polarity", "entity", "len_bin", "pol_len"}.issubset(op_slices)
    assert {"polarity", "domain", "len_bin", "pol_len", "dom_pol"}.issubset(dec_slices)


def test_task45_t2_treeshap_svc_weights_and_attention_valid() -> None:
    imp = pd.read_csv(OUT_DIR / "t45_t2_lgbm_shap_and_perm.csv")
    assert len(imp) == 236  # 118 features x 2 benchmarks
    for bench in ("v1_opspam", "v1_deception"):
        sub = imp[imp["benchmark"] == bench]
        assert len(sub) == 118
        assert (sub["group"] == "PsyLing_SpLite").sum() == 22
        assert (sub["mean_abs_treeshap"] >= 0).all()

    attn = pd.read_csv(OUT_DIR / "t45_t2_attr_attention_summary.csv")
    sums = attn["mean_w_lex"] + attn["mean_w_psy"]
    assert ((sums >= 0.999) & (sums <= 1.001)).all()

    loc = json.loads((OUT_DIR / "t45_t2_local_explanations.json").read_text(encoding="utf-8"))
    assert loc["meta"]["val_only_verified"] is True
    assert len(loc["lgbm_pp2b_treeshap_errors"]) == 8
    assert len(loc["lime_t2_sample_rows"]) == 12


def test_task45_t2_never_loads_test_or_leaks_paths() -> None:
    script_path = SOURCE_CODE / "scripts" / "14_task45_t2_mldl_error_analysis_v1.py"
    script_txt = script_path.read_text(encoding="utf-8")
    assert 'load_split("test"' not in script_txt
    assert "load_v1_tier2_split(\"v1_opspam\", \"test\"" not in script_txt
    assert "test.parquet" not in script_txt.replace("test.parquet`", "").replace("`test.parquet`", "")

    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|\\Users\\", re.I)
    for target in [
        script_path,
        B7_DIR / "ID_45_phan_tich_loi_t2_mldl_v1.md",
        B7_DIR / "README.md",
    ]:
        assert not pat.search(target.read_text(encoding="utf-8")), f"Forbidden path in {target}"
