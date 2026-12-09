"""Tests verifying Task 45 (Phan Hai — T2 Transformer/LLM & Huong 2 M0/M1/M2) val error analysis,
50 unique misclassified samples, Permutation Importance (+ noise control) & DeBERTa-v3 IG."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

SOURCE_CODE = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ.get("TASK45_STAGE_ROOT", str(SOURCE_CODE.parent)))
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

B7_DIR = REPO_ROOT / "06_Results" / "b7_danh_gia"
OUT_DIR = B7_DIR / "id45_t2_llm_outputs"
SCRIPT_PATH = REPO_ROOT / "03_SourceCode" / "scripts" / "15_task45_t2_transformer_llm_v1.py"


def test_task45_t2_llm_artifacts_exist_and_nonempty() -> None:
    expected = [
        B7_DIR / "README.md",
        B7_DIR / "ID_45_phan_tich_loi_t2_transformer_llm_v1.md",
        OUT_DIR / "t45_llm_confusion_matrices.csv",
        OUT_DIR / "t45_llm_model_agreement.csv",
        OUT_DIR / "t45_llm_outcome_profiles.csv",
        OUT_DIR / "t45_llm_slice_breakdowns.csv",
        OUT_DIR / "t45_llm_greyzone_impact.csv",
        OUT_DIR / "t45_llm_50_misclassified_samples.csv",
        OUT_DIR / "t45_llm_perm_importance.csv",
        OUT_DIR / "t45_llm_local_explanations.json",
        OUT_DIR / "t45_llm_confusion_and_slices.png",
        OUT_DIR / "t45_llm_outcome_and_causes.png",
        OUT_DIR / "t45_llm_explainability_ig_perm.png",
    ]
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty Task 45 LLM artifact: {path}"


def test_task45_t2_llm_confusion_slices_and_50_unique_samples() -> None:
    cm = pd.read_csv(OUT_DIR / "t45_llm_confusion_matrices.csv")
    assert set(cm["benchmark"]) == {"v1_opspam", "v1_deception", "cross_domain"}
    assert {
        "DeBERTa_v3_5seed_ens",
        "Qwen3B_M0_5seed_ens_at05",
        "H2_M1_GatedCE_5seed_ens",
        "H2_M2_GatedAsym_cal_toof",
    }.issubset(set(cm["model"]))
    assert (cm.loc[cm["benchmark"] == "v1_opspam", "n"] == 319).all()
    assert (cm.loc[cm["benchmark"] == "v1_deception", "n"] == 566).all()
    assert (cm.loc[cm["benchmark"] == "cross_domain", "n"] == 191).all()

    df_50 = pd.read_csv(OUT_DIR / "t45_llm_50_misclassified_samples.csv")
    assert len(df_50) == 50
    assert (df_50["benchmark"] == "v1_opspam").sum() == 25
    assert (df_50["benchmark"] == "v1_deception").sum() == 25
    assert df_50["text_snippet"].nunique() == 50, "50 audited samples must be 100% distinct texts"
    assert (
        (df_50["pred_deberta"] != df_50["y_true"])
        | (df_50["pred_m0_at05"] != df_50["y_true"])
        | (df_50["pred_m1"] != df_50["y_true"])
        | (df_50["pred_m2_cal"] != df_50["y_true"])
    ).all()
    assert df_50["root_cause"].notna().all() and df_50["manual_note"].notna().all()

    slices = pd.read_csv(OUT_DIR / "t45_llm_slice_breakdowns.csv")
    op_slices = set(slices.loc[slices["benchmark"] == "v1_opspam", "slice_col"])
    dec_slices = set(slices.loc[slices["benchmark"] == "v1_deception", "slice_col"])
    assert {"polarity", "entity", "len_bin", "polarity_x_len"}.issubset(op_slices)
    assert {"polarity", "domain", "writer_type", "len_bin", "polarity_x_len", "domain_x_polarity"}.issubset(dec_slices)

    prof = pd.read_csv(OUT_DIR / "t45_llm_outcome_profiles.csv")
    assert set(prof["quadrant"]) == {"TP", "FN", "FP", "TN"}


def test_task45_t2_llm_perm_noise_control_and_ig_valid() -> None:
    imp = pd.read_csv(OUT_DIR / "t45_llm_perm_importance.csv")
    assert len(imp) == 90  # 15 features (12 psy + char_len + 2 noise) x 3 targets x 2 benchmarks
    noise_rows = imp[imp["is_noise_control"] == True]  # noqa: E712
    assert len(noise_rows) == 12
    assert (noise_rows["perm_r2_drop_mean"].abs() < 0.05).all(), "Noise control columns should have near-zero importance"

    # Real signal features must clearly beat noise controls for gate_m2
    gate_dec = imp[(imp["benchmark"] == "v1_deception") & (imp["target"] == "gate_m2")]
    top_real = gate_dec[~gate_dec["is_noise_control"]]["perm_r2_drop_mean"].max()
    top_noise = gate_dec[gate_dec["is_noise_control"]]["perm_r2_drop_mean"].max()
    assert top_real > top_noise + 0.05

    loc = json.loads((OUT_DIR / "t45_llm_local_explanations.json").read_text(encoding="utf-8"))
    assert loc["meta"]["val_only_verified"] is True
    assert loc["meta"]["ig_steps"] == 20
    cases = loc["deberta_ig_and_occlusion_cases"]
    assert len(cases) == 10
    for c in cases:
        assert len(c["top_gia_words_ig"]) >= 3
        assert len(c["top_that_words_ig"]) >= 3
        assert len(c["word_occlusion_check"]) >= 3
        if abs(c["delta_logit"]) >= 0.5:
            assert c["ig_sum"] * c["delta_logit"] > 0, f"IG sign mismatch on {c['review_id']}"


def test_task45_t2_llm_never_loads_test_or_leaks_paths() -> None:
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'load_split("test"' not in script_txt
    assert 'load_v1_tier2_split("v1_opspam", "test"' not in script_txt
    assert "test.parquet" not in script_txt.replace("`test.parquet`", "").replace("test.parquet`", "")

    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|(?<![a-zA-Z])e:[/\\]|\\Users\\", re.I)
    for target in [
        SCRIPT_PATH,
        B7_DIR / "ID_45_phan_tich_loi_t2_transformer_llm_v1.md",
        B7_DIR / "README.md",
    ]:
        assert not pat.search(target.read_text(encoding="utf-8")), f"Forbidden personal path in {target}"
