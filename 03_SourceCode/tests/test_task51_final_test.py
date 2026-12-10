"""Unit tests verifying Task [51] official 1-shot final test artifacts & reproducibility."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import evaluate
from src.pipeline import PROB_COLS

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "06_Results"
SO_LIEU_CHOT = RESULTS_DIR / "so_lieu_chot.json"
ACCESS_LOG = RESULTS_DIR / "TEST_ACCESS_LOG.csv"
PREDS_DIR = RESULTS_DIR / "test_predictions"
REPORT_PATH = RESULTS_DIR / "b7_danh_gia" / "ID_51_ket_qua_test_chot_v1.md"
CHART_PATH = RESULTS_DIR / "b7_danh_gia" / "id51_outputs" / "t51_final_test_summary.png"
EXP_LOG = RESULTS_DIR / "nhat_ky_thuc_nghiem.csv"
PRE_REG_SHA = RESULTS_DIR / "PRE_REGISTRATION_SHA256.txt"
SCRIPT_PATH = REPO_ROOT / "03_SourceCode" / "scripts" / "90_final_test.py"
KAGGLE_NB = REPO_ROOT / "03_SourceCode" / "kaggle" / "ID_51_final_test_gpu_inference_v1.ipynb"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_task51_required_artifacts_and_single_test_access() -> None:
    for p in (SO_LIEU_CHOT, ACCESS_LOG, PREDS_DIR / "manifest_sha256.json", REPORT_PATH, CHART_PATH, KAGGLE_NB):
        assert p.exists() and p.stat().st_size > 0, f"Missing Task 51 artifact: {p}"

    # Verify TEST_ACCESS_LOG.csv has exact header and records official test opening
    with ACCESS_LOG.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, f"Expected exactly 1 official test access entry, found {len(rows)}"
    assert rows[0]["task_id"] == "51"

    kv = dict(line.split("=", 1) for line in PRE_REG_SHA.read_text(encoding="utf-8").splitlines() if "=" in line)
    assert rows[0]["pre_registration_sha256_lf"] == kv["sha256_lf"].strip()


def test_task51_so_lieu_chot_matches_prediction_parquets_100pct() -> None:
    data = json.loads(SO_LIEU_CHOT.read_text(encoding="utf-8"))
    assert data["meta"]["task"] == 51
    assert data["meta"]["primary_system"] == "SYS-05"

    # Verify manifest SHA-256 of every exported test prediction parquet
    manifest = json.loads((PREDS_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) >= 10
    for fname, meta in manifest.items():
        fp = PREDS_DIR / fname
        assert fp.exists(), f"Missing prediction parquet: {fname}"
        assert _sha256(fp) == meta["sha256"], f"SHA-256 mismatch on {fname}"

    # Recompute SYS-05 metrics directly from sys-05_3class_test.parquet (same check Demo A5 uses!)
    df_p = pd.read_parquet(PREDS_DIR / "sys-05_3class_test.parquet")
    assert len(df_p) == 3342
    ev = evaluate(df_p, prob_cols=PROB_COLS)
    s5 = data["full_pipeline_3class_v1_opspam_test"]["SYS-05"]
    assert abs(float(ev["Macro-F1"]) - float(s5["Macro_F1"])) < 1e-5
    assert abs(float(ev["Accuracy"]) - float(s5["Accuracy"])) < 1e-5

    y_true = df_p["y_true"].to_numpy()
    y_pred = df_p["y_pred"].to_numpy()
    rec_fake = float((y_pred[y_true == "Human_Fake"] == "Human_Fake").mean())
    fpr = float(np.isin(y_pred[y_true == "Human_Authentic"], ["Human_Fake", "AI_Generated"]).mean())
    assert abs(rec_fake - float(s5["Recall_Fake"])) < 1e-5
    assert abs(fpr - float(s5["FPR_to_oan"])) < 1e-5

    # Primary SYS-05 passes all KPI-01..04 on official test
    for kname, passed in s5["kpi"].items():
        assert passed is True, f"Primary SYS-05 failed {kname}"


def test_task51_experiment_log_and_no_personal_paths() -> None:
    df_log = pd.read_csv(EXP_LOG, dtype=str, keep_default_na=False)
    t51_ids = set(df_log.loc[df_log["tap_danh_gia"] == "test", "run_id"].tolist())
    for expected_id in (
        "T51_final_test_sys-01",
        "T51_final_test_sys-02",
        "T51_final_test_sys-03_toof",
        "T51_final_test_sys-04",
        "T51_final_test_sys-05",
    ):
        assert expected_id in t51_ids, f"Missing experiment log row: {expected_id}"

    for doc in (REPORT_PATH, SCRIPT_PATH, SO_LIEU_CHOT):
        txt = doc.read_text(encoding="utf-8")
        for forbidden in ("C:\\Users", "c:\\Users", "file:///"):
            assert forbidden not in txt, f"Personal path {forbidden!r} found in {doc}"
