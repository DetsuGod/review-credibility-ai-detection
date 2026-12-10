"""Task [51] — Official 1-Shot Final Test Evaluation (`v1_opspam` + `v1_deception`).

Usage (from repository root):
    # Pre-flight lock check ONLY (does NOT touch test.parquet):
    py 03_SourceCode/scripts/90_final_test.py --check-locks-only

    # Official ONE-TIME test evaluation (after running ID_51_final_test_gpu_inference_v1.ipynb on Kaggle
    # and unzipping outputs to 04_Data/interim/task51_gpu_preds/):
    py 03_SourceCode/scripts/90_final_test.py

Strictly obeys `06_Results/PRE_REGISTRATION.md` (frozen 09/12/2026, Task 50):
- Verifies SHA-256 of `PRE_REGISTRATION.md`, all checkpoint lock files, `HASHES.json`,
  and every GPU checkpoint verified in `gpu_inference_manifest.json`.
- Opens `v1_opspam/test.parquet` and `v1_deception/test.parquet` ONCE, evaluates all 5
  pre-registered end-to-end 2-tier 3-class systems (`SYS-01..SYS-05`, Primary=`SYS-05`),
  plus Tier-1, Tier-2 (`v1_opspam`, `v1_deception`), and cross-domain decompositions.
- Saves `06_Results/so_lieu_chot.json`, `06_Results/TEST_ACCESS_LOG.csv`,
  `06_Results/test_predictions/*.parquet`, `06_Results/b7_danh_gia/ID_51_ket_qua_test_chot_v1.md`,
  chart `t51_final_test_summary.png`, and logs to `06_Results/nhat_ky_thuc_nghiem.csv`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

# Allow importing `ml_hybrid` even on CPU-only Python environments without `torch` or `optuna`.
_T2_PKG_DIR = SOURCE_CODE / "src" / "models" / "tier2"
if "src.models.tier2" not in sys.modules:
    _pkg = types.ModuleType("src.models.tier2")
    _pkg.__path__ = [str(_T2_PKG_DIR)]
    sys.modules["src.models.tier2"] = _pkg
if "optuna" not in sys.modules:
    try:
        import optuna  # noqa: F401
    except ImportError:
        sys.modules["optuna"] = types.ModuleType("optuna")

from src.config import seed as cfg_seed  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.eval import (  # noqa: E402
    bootstrap_ci,
    evaluate,
    log_run,
    make_strata_key,
    paired_bootstrap_diff,
)
from src.eval.metrics import confusion_matrix_k  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.tier2.ml_hybrid import HybridCalibratedSVCClassifier  # noqa: E402
from src.paths import INTERIM_DATA, MODEL, PROCESSED_DATA, RESULTS, ROOT  # noqa: E402
from src.pipeline import CLASS_ORDER, PROB_COLS, route_decision  # noqa: E402
from src.serve.preprocess import preprocess_text_series  # noqa: E402

SEED = int(cfg_seed())
SEEDS_5 = [2026, 2027, 2028, 2029, 2030]
BOOT_N = 2000

V1_OPSPAM_DIR = PROCESSED_DATA / "v1_opspam"
V1_DECEPTION_DIR = PROCESSED_DATA / "v1_deception"
PRE_REG_PATH = RESULTS / "PRE_REGISTRATION.md"
PRE_REG_SHA_PATH = RESULTS / "PRE_REGISTRATION_SHA256.txt"
CKPT_LOCK_MAIN = MODEL / "checkpoint_lock.json"
CKPT_LOCK_T40 = MODEL / "tier2" / "stability_5seed_lock_task40.json"
CKPT_LOCK_T40_1 = MODEL / "tier2" / "huong2_m1_m2_lock_task40_1.json"
THRESH_CFG_PATH = SOURCE_CODE / "configs" / "thresholds.yaml"
BASELINES_JOBLIB = MODEL / "pipeline_v1_baselines.joblib"

SO_LIEU_CHOT_PATH = RESULTS / "so_lieu_chot.json"
TEST_ACCESS_LOG_PATH = RESULTS / "TEST_ACCESS_LOG.csv"
TEST_PREDS_DIR = RESULTS / "test_predictions"
REPORT_PATH = RESULTS / "b7_danh_gia" / "ID_51_ket_qua_test_chot_v1.md"
OUT_DIR = RESULTS / "b7_danh_gia" / "id51_outputs"
LOG_PATH = RESULTS / "nhat_ky_thuc_nghiem.csv"
SCRIPT_REL = "03_SourceCode/scripts/90_final_test.py"
GPU_NB_REL = "03_SourceCode/kaggle/ID_51_final_test_gpu_inference_v1.ipynb"

# Frozen OOF thresholds & calibration parameters (Task 35, 40, 40.1, 50)
TAU1 = 0.50
MARGIN_T1 = 0.05
MARGIN_T2 = 0.05
TAU2_SYS01_LR = 0.50
TAU2_SYS02_SVC = 0.61
TAU2_M0_OPSPAM_TOOF = 0.530
TAU2_M0_DECEPTION_TOOF = 0.580
M2_TEMP_OPSPAM = 0.769598
M2_TAU2_OPSPAM = 0.550
M2_TEMP_DECEPTION = 0.751671
M2_TAU2_DECEPTION = 0.605

logger = get_logger("task51_final_test")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def verify_pre_flight_locks() -> dict[str, Any]:
    """Verify PRE_REGISTRATION.md SHA-256 and every required lock file BEFORE opening test."""
    for p in (
        PRE_REG_PATH,
        PRE_REG_SHA_PATH,
        CKPT_LOCK_MAIN,
        CKPT_LOCK_T40,
        CKPT_LOCK_T40_1,
        THRESH_CFG_PATH,
        BASELINES_JOBLIB,
        V1_OPSPAM_DIR / "HASHES.json",
        V1_DECEPTION_DIR / "HASHES.json",
    ):
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing required pre-flight file: {p}")

    # 1) PRE_REGISTRATION.md LF SHA-256
    kv = _parse_kv(PRE_REG_SHA_PATH)
    actual_lf = hashlib.sha256(PRE_REG_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if actual_lf != kv["sha256_lf"]:
        raise RuntimeError(
            f"PRE_REGISTRATION.md SHA-256 MISMATCH! Expected {kv['sha256_lf']}, got {actual_lf}"
        )

    # 2) Thresholds YAML SHA-256 against checkpoint_lock.json
    ck_main = json.loads(CKPT_LOCK_MAIN.read_text(encoding="utf-8"))
    ck_t40 = json.loads(CKPT_LOCK_T40.read_text(encoding="utf-8"))
    ck_t40_1 = json.loads(CKPT_LOCK_T40_1.read_text(encoding="utf-8"))
    op_hashes = json.loads((V1_OPSPAM_DIR / "HASHES.json").read_text(encoding="utf-8"))
    dec_hashes = json.loads((V1_DECEPTION_DIR / "HASHES.json").read_text(encoding="utf-8"))

    # Expected 31 GPU checkpoints SHA-256 mapping
    expected_gpu_ckpts: dict[str, str] = {
        "t1_deberta_ce_seed2026": ck_main["T41_t1_deberta_ce_5seed_rep"]["checkpoint_sha256"],
    }
    for s in SEEDS_5:
        expected_gpu_ckpts[f"m0_opspam_{s}"] = ck_t40[f"v1_opspam_t2_qwen3b_rslora_seed{s}"]["checkpoint_sha256"]
        expected_gpu_ckpts[f"m0_deception_{s}"] = ck_t40[f"v1_deception_t2_qwen3b_rslora_seed{s}"]["checkpoint_sha256"]
        expected_gpu_ckpts[f"m1_opspam_{s}"] = ck_t40_1[f"v1_opspam_t2_h2_m1_qwen3b_gated_ce_seed{s}"]["checkpoint_sha256"]
        expected_gpu_ckpts[f"m1_deception_{s}"] = ck_t40_1[f"v1_deception_t2_h2_m1_qwen3b_gated_ce_seed{s}"]["checkpoint_sha256"]
        expected_gpu_ckpts[f"m2_opspam_{s}"] = ck_t40_1[f"v1_opspam_t2_h2_m2_qwen3b_seed{s}"]["checkpoint_sha256"]
        expected_gpu_ckpts[f"m2_deception_{s}"] = ck_t40_1[f"v1_deception_t2_h2_m2_qwen3b_seed{s}"]["checkpoint_sha256"]

    return {
        "pre_registration_sha256_lf": actual_lf,
        "frozen_date": kv.get("frozen_date", "2026-12-09"),
        "decision": kv.get("decision", "CHUYEN_HUONG_2"),
        "primary_system": kv.get("primary_system", "SYS-05_C5_DeBERTa_CE_plus_H2_M2_cal"),
        "thresholds_sha256": sha256_file(THRESH_CFG_PATH),
        "baselines_joblib_sha256": sha256_file(BASELINES_JOBLIB),
        "v1_opspam_test_expected_sha256": op_hashes["splits"]["test"]["file_sha256"],
        "v1_deception_test_expected_sha256": dec_hashes["splits"]["test"]["file_sha256"],
        "expected_gpu_ckpts": expected_gpu_ckpts,
    }


def verify_gpu_inference_manifest(gpu_dir: Path, locks: dict[str, Any]) -> dict[str, Any]:
    manifest_path = gpu_dir / "gpu_inference_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing Kaggle GPU inference output: {manifest_path}\n"
            f"Run {GPU_NB_REL} on Kaggle GPU once and unzip task51_gpu_test_predictions_v1.zip into {gpu_dir}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("frozen_pre_registration_sha256_lf") != locks["pre_registration_sha256_lf"]:
        raise RuntimeError("GPU manifest PRE_REGISTRATION SHA-256 does not match frozen lock!")

    verified = manifest.get("verified_inputs_and_checkpoints", {})
    assert verified["test_v1_opspam"]["sha256"] == locks["v1_opspam_test_expected_sha256"]
    assert verified["test_v1_deception"]["sha256"] == locks["v1_deception_test_expected_sha256"]
    for ck_key, exp_sha in locks["expected_gpu_ckpts"].items():
        if ck_key not in verified or verified[ck_key]["sha256"] != exp_sha:
            raise RuntimeError(f"GPU manifest checkpoint SHA mismatch for {ck_key}!")

    # Verify every parquet output on disk matches manifest SHA-256
    for fname, meta in manifest.get("output_parquets", {}).items():
        fp = gpu_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing GPU prediction parquet: {fp}")
        got_sha = sha256_file(fp)
        if got_sha != meta["sha256"]:
            raise RuntimeError(f"Corrupted GPU prediction parquet {fname}: expected {meta['sha256']}, got {got_sha}")

    logger.info(
        "Verified GPU inference manifest (%d locked checkpoints + %d parquets, GPU=%s).",
        len(locks["expected_gpu_ckpts"]),
        len(manifest.get("output_parquets", {})),
        manifest.get("gpu_name"),
    )
    return manifest


def _macro_f1_fast(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> float:
    cm = confusion_matrix_k(y_true, y_pred, labels).astype(float)
    tp = np.diag(cm)
    p = cm.sum(axis=0)
    t = cm.sum(axis=1)
    denom = p + t
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def _macro_f1_3c(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return _macro_f1_fast(y_true, y_pred, list(CLASS_ORDER))


def _macro_f1_bin(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return _macro_f1_fast(y_true, y_pred, ["That", "Gia"])


def _eval_3class_pipeline(
    df_3c: pd.DataFrame,
    p_t1: np.ndarray,
    p_t2: np.ndarray,
    tau1: float,
    tau2: float,
    margin_t1: float = MARGIN_T1,
    margin_t2: float = MARGIN_T2,
    compute_ci: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    y_pred, actions, action_codes = route_decision(
        p_t1, p_t2, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2
    )
    p_auth = (1.0 - p_t1) * (1.0 - p_t2)
    p_fake = (1.0 - p_t1) * p_t2
    pred_df = pd.DataFrame(
        {
            "review_id": df_3c["review_id"].to_numpy(),
            "source": df_3c["source"].to_numpy(),
            "y_true": df_3c["y_3lop"].to_numpy(),
            "y_pred": y_pred,
            "action": actions,
            "action_code": action_codes,
            "p_Human_Authentic": p_auth,
            "p_Human_Fake": p_fake,
            "p_AI_Generated": p_t1,
            "p_t1": p_t1,
            "p_t2": p_t2,
            "group_id": df_3c["group_id"].to_numpy(),
            "polarity": df_3c["polarity"].fillna("unk").to_numpy(),
            "entity": df_3c["entity"].fillna("s2").to_numpy(),
        }
    )

    ev = evaluate(pred_df, prob_cols=PROB_COLS)
    y_true = pred_df["y_true"].to_numpy()
    fake_mask = y_true == "Human_Fake"
    auth_mask = y_true == "Human_Authentic"
    recall_fake = float((y_pred[fake_mask] == "Human_Fake").mean())
    fpr_to_oan = float(np.isin(y_pred[auth_mask], ["Human_Fake", "AI_Generated"]).mean())
    f1_ai = float(ev["f1_tung_lop"]["AI_Generated"])
    fpr_s1_t1 = float((p_t1[df_3c["source"].to_numpy() == "S1"] >= tau1).mean())

    queued = action_codes == "queue"
    auto_auth = auth_mask & (~queued)
    auto_fpr = float(np.isin(y_pred[auto_auth], ["Human_Fake", "AI_Generated"]).mean()) if auto_auth.any() else fpr_to_oan
    cm = confusion_matrix_k(y_true, y_pred, list(CLASS_ORDER))

    ci_block: dict[str, Any] = {}
    if compute_ci:
        strata = make_strata_key(pred_df, ("source", "y_true", "polarity"))
        ci = bootstrap_ci(pred_df, metric="macro_f1", n_boot=BOOT_N, seed=SEED, strata=strata)
        ci_block = {
            "ci_low": round(float(ci["ci_low"]), 6),
            "ci_high": round(float(ci["ci_high"]), 6),
            "n_strata": int(ci.get("n_strata", 0)),
        }

    metrics = {
        "n_samples": int(len(pred_df)),
        "tau1": float(tau1),
        "tau2": float(tau2),
        "Macro_F1": round(float(ev["Macro-F1"]), 6),
        "Macro_F1_CI95": ci_block,
        "F1_Human_Authentic": round(float(ev["f1_tung_lop"]["Human_Authentic"]), 6),
        "F1_Human_Fake": round(float(ev["f1_tung_lop"]["Human_Fake"]), 6),
        "F1_AI_Generated": round(f1_ai, 6),
        "Recall_Fake": round(recall_fake, 6),
        "FPR_to_oan": round(fpr_to_oan, 6),
        "T1_FPR_S1": round(fpr_s1_t1, 6),
        "Accuracy": round(float(ev["Accuracy"]), 6),
        "Balanced_Acc": round(float(ev["Balanced Acc"]), 6),
        "MCC": round(float(ev["MCC"]), 6),
        "Kappa": round(float(ev["Kappa"]), 6),
        "ROC_AUC": round(float(ev["ROC-AUC"]), 6),
        "ECE": round(float(ev["ECE"]), 6),
        "GrayZone_QueueRate": round(float(queued.mean()), 6),
        "GrayZone_QueueCount": int(queued.sum()),
        "GrayZone_AutoFPR": round(auto_fpr, 6),
        "confusion_matrix_labels": list(CLASS_ORDER),
        "confusion_matrix": cm.tolist(),
        "kpi": {
            "KPI_01_MacroF1_floor85": bool(ev["Macro-F1"] >= 0.85),
            "KPI_01_MacroF1_target88": bool(ev["Macro-F1"] >= 0.88),
            "KPI_02_RecallFake_floor80": bool(recall_fake >= 0.80),
            "KPI_02_RecallFake_target85": bool(recall_fake >= 0.85),
            "KPI_03_FPR_le10": bool(fpr_to_oan <= 0.10),
            "KPI_04_F1AI_ge95_FPRS1_le1": bool(f1_ai >= 0.95 and fpr_s1_t1 <= 0.01),
            "KPI_04_Queue_le20": bool(float(queued.mean()) <= 0.20),
        },
    }
    return metrics, pred_df


def _eval_binary_t2(
    df_meta: pd.DataFrame,
    p_gia: np.ndarray,
    threshold: float = 0.50,
    strata_cols: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    y_true = df_meta["y_t2"].astype(str).to_numpy()
    y_pred = np.where(p_gia >= threshold, "Gia", "That")
    eval_df = pd.DataFrame(
        {
            "review_id": df_meta["review_id"].to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred,
            "p": p_gia,
        }
    )
    ev = evaluate(eval_df, pos_label="Gia", neg_label="That", threshold=threshold)
    out: dict[str, Any] = {
        "n_samples": int(len(df_meta)),
        "threshold": float(threshold),
        "Macro_F1": round(float(ev["Macro-F1"]), 6),
        "F1_Gia": round(float(ev["f1_tung_lop"]["Gia"]), 6),
        "F1_That": round(float(ev["f1_tung_lop"]["That"]), 6),
        "Recall_Gia": round(float(ev["Recall"]), 6),
        "Precision_Gia": round(float(ev["Precision"]), 6),
        "FPR_to_oan": round(float(ev["FPR_to_oan"]), 6),
        "Accuracy": round(float(ev["Accuracy"]), 6),
        "ROC_AUC": round(float(ev["ROC-AUC"]), 6),
        "PR_AUC": round(float(ev["PR-AUC"]), 6),
        "ECE": round(float(ev["ECE"]), 6),
        "Brier": round(float(ev["Brier"]), 6),
    }
    if strata_cols is not None:
        strata = make_strata_key(df_meta, strata_cols)
        ci = bootstrap_ci(eval_df, metric="macro_f1", n_boot=BOOT_N, seed=SEED, strata=strata)
        out["Macro_F1_CI95"] = {
            "ci_low": round(float(ci["ci_low"]), 6),
            "ci_high": round(float(ci["ci_high"]), 6),
            "n_strata": int(ci.get("n_strata", 0)),
        }
    return out


def _align_t2_onto_3c(df_3c: pd.DataFrame, t2_df: pd.DataFrame, prob_col: str = "p") -> np.ndarray:
    """Align T2 probabilities onto all 3,342 3-class rows; unrouted high-confidence AI rows get 0.50."""
    mp = dict(zip(t2_df["review_id"].to_numpy(), t2_df[prob_col].to_numpy(dtype=float)))
    vals = df_3c["review_id"].map(mp)
    # Sanity: every S1 row MUST have an exact T2 probability
    s1_missing = vals[df_3c["source"] == "S1"].isna().sum()
    if s1_missing > 0:
        raise ValueError(f"Missing {int(s1_missing)} S1 rows in T2 predictions!")
    return vals.fillna(0.50).to_numpy(dtype=float)


def _align_exact(ref_df: pd.DataFrame, pred_df: pd.DataFrame, col: str) -> np.ndarray:
    m = ref_df[["review_id"]].merge(pred_df[["review_id", col]], on="review_id", how="left")
    if m[col].isna().any():
        raise ValueError(f"Missing {int(m[col].isna().sum())} review_ids when aligning column {col}")
    return m[col].to_numpy(dtype=float)


def _stat_5seed(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = np.asarray([float(r[key]) for r in rows], dtype=float)
    return {
        "mean": round(float(vals.mean()), 6),
        "std": round(float(vals.std(ddof=1)), 6),
        "min": round(float(vals.min()), 6),
        "max": round(float(vals.max()), 6),
    }


def _assign_len_bins_from_train(tr_df: pd.DataFrame, target_dfs: list[pd.DataFrame]) -> tuple[float, float]:
    tr_lens = preprocess_text_series(tr_df["text"]).str.len().to_numpy(dtype=float)
    q33, q67 = float(np.quantile(tr_lens, 1.0 / 3.0)), float(np.quantile(tr_lens, 2.0 / 3.0))
    for d in target_dfs:
        lens = preprocess_text_series(d["text"]).str.len().to_numpy(dtype=float)
        d["text_len_char"] = lens.astype(int)
        d["len_bin"] = np.where(lens <= q33, "ngan", np.where(lens <= q67, "trung_binh", "dai"))
        d["polarity_x_len"] = d["polarity"].astype(str) + "|" + d["len_bin"].astype(str)
    return round(q33, 2), round(q67, 2)


def _subgroup_eval(df_meta: pd.DataFrame, p_gia: np.ndarray, group_col: str, threshold: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for gval, sub in df_meta.groupby(group_col):
        idx = sub.index.to_numpy()
        m = _eval_binary_t2(sub.reset_index(drop=True), p_gia[idx], threshold=threshold, strata_cols=None)
        out[str(gval)] = {
            "n": m["n_samples"],
            "Macro_F1": m["Macro_F1"],
            "Recall_Gia": m["Recall_Gia"],
            "FPR_to_oan": m["FPR_to_oan"],
            "ECE": m["ECE"],
        }
    return out


def _plot_final_test_summary(sys_rows: list[dict[str, Any]], cross_rows: list[dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)

    # Panel A: Full 2-tier 3-class Macro-F1 & FPR on v1_opspam/test (N=3,342)
    labels = [r["short_label"] for r in sys_rows]
    f1s = [r["Macro_F1"] for r in sys_rows]
    fprs = [r["FPR_to_oan"] for r in sys_rows]
    y = np.arange(len(labels))

    ax1.barh(y - 0.18, f1s, height=0.34, color="#2563EB", label="Macro-F1 (3 lớp)")
    ax1.barh(y + 0.18, fprs, height=0.34, color="#EF4444", alpha=0.85, label="FPR tố oan")
    ax1.axvline(0.85, color="#1D4ED8", linestyle="--", linewidth=1.2, label="KPI-01 sàn (>=0.85)")
    ax1.axvline(0.88, color="#10B981", linestyle="-.", linewidth=1.2, label="KPI-01 mục tiêu (>=0.88)")
    ax1.axvline(0.10, color="#B91C1C", linestyle=":", linewidth=1.4, label="KPI-03 trần (<=0.10)")
    for i, (f1v, fpv) in enumerate(zip(f1s, fprs)):
        ax1.text(f1v + 0.008, i - 0.18, f"{f1v:.4f}", va="center", fontsize=8.0, fontweight="bold", color="#1E3A8A")
        ax1.text(fpv + 0.008, i + 0.18, f"{fpv*100:.2f}%", va="center", fontsize=8.0, color="#991B1B")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0.0, 1.09)
    ax1.set_xlabel("Giá trị trên tập TEST chính thức v1_opspam (N=3.342)")
    ax1.set_title("A. Kết quả 5 hệ thống Pipeline 2 tầng (SYS-01..SYS-05)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.8, frameon=True)

    # Panel B: Cross-domain (restaurant + doctor, N=191) T2 Ablation M0 -> M1 -> M2_cal
    clabels = [r["label"] for r in cross_rows]
    cf1 = [r["Macro_F1"] for r in cross_rows]
    cfpr = [r["FPR_to_oan"] for r in cross_rows]
    x = np.arange(len(clabels))
    w = 0.34
    ax2.bar(x - w / 2, cf1, width=w, color="#10B981", label="Macro-F1 chéo miền")
    ax2.bar(x + w / 2, cfpr, width=w, color="#F59E0B", label="FPR chéo miền")
    for i, (f1v, fpv) in enumerate(zip(cf1, cfpr)):
        ax2.text(i - w / 2, f1v + 0.015, f"{f1v:.3f}", ha="center", fontsize=8.0, fontweight="bold")
        ax2.text(i + w / 2, fpv + 0.015, f"{fpv*100:.1f}%", ha="center", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, fontsize=8.2)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Giá trị trên TEST chéo miền (N=191)")
    ax2.set_title("B. Ablation Hướng 2 trên chéo miền (restaurant + doctor)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t51_final_test_summary.png", bbox_inches="tight")
    plt.close(fig)


def append_test_access_log(operator: str, reason: str, locks: dict[str, Any], op_sha: str, dec_sha: str) -> None:
    header = [
        "timestamp_utc",
        "ngay",
        "nguoi_thuc_hien",
        "task_id",
        "ly_do",
        "pre_registration_sha256_lf",
        "v1_opspam_test_sha256",
        "v1_deception_test_sha256",
        "script_va_notebook",
    ]
    now = datetime.now(timezone.utc)
    row = [
        now.isoformat(),
        now.strftime("%d/%m/%Y"),
        operator,
        "51",
        reason,
        locks["pre_registration_sha256_lf"],
        op_sha,
        dec_sha,
        f"{SCRIPT_REL} + {GPU_NB_REL}",
    ]
    file_exists = TEST_ACCESS_LOG_PATH.exists() and TEST_ACCESS_LOG_PATH.stat().st_size > 0
    with TEST_ACCESS_LOG_PATH.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
        w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 51 — Official 1-Shot Final Test Evaluation")
    parser.add_argument("--check-locks-only", action="store_true", help="Only verify frozen locks without reading test.")
    parser.add_argument(
        "--finalize-from-json",
        action="store_true",
        help="Re-generate chart, report, and experiment log rows strictly from existing 06_Results/so_lieu_chot.json (never re-opens test.parquet).",
    )
    parser.add_argument("--gpu-preds-dir", type=Path, default=INTERIM_DATA / "task51_gpu_preds")
    parser.add_argument("--operator", type=str, default="Lâm")
    parser.add_argument(
        "--reason",
        type=str,
        default="Task 51 — Mo test chinh thuc lan 1 theo PRE_REGISTRATION.md dong bang 09/12/2026",
    )
    args = parser.parse_args()

    # 1) Pre-flight lock checks (BEFORE touching test.parquet!)
    locks = verify_pre_flight_locks()
    logger.info(
        "Pre-flight locks OK: PRE_REGISTRATION lf_sha=%s | primary=%s",
        locks["pre_registration_sha256_lf"][:16],
        locks["primary_system"],
    )
    if args.check_locks_only:
        print(json.dumps({k: v for k, v in locks.items() if k != "expected_gpu_ckpts"}, indent=2, ensure_ascii=False))
        print(f"Expected GPU checkpoints locked: {len(locks['expected_gpu_ckpts'])}")
        return

    if args.finalize_from_json:
        if not SO_LIEU_CHOT_PATH.exists():
            raise FileNotFoundError(f"Missing {SO_LIEU_CHOT_PATH} for --finalize-from-json")
        so_lieu_chot = json.loads(SO_LIEU_CHOT_PATH.read_text(encoding="utf-8"))
        _finalize_artifacts_from_so_lieu(so_lieu_chot, locks, args.operator)
        return

    # 2) Verify Kaggle GPU inference manifest & parquets
    gpu_dir = args.gpu_preds_dir.resolve()
    gpu_manifest = verify_gpu_inference_manifest(gpu_dir, locks)

    # 3) Load train (for deterministic T2 HybridSVC #2a & train length tertiles) and test splits ONCE (with verify=True)
    op_train = load_split("train", processed_dir=V1_OPSPAM_DIR, verify=True)
    dec_train = load_split("train", processed_dir=V1_DECEPTION_DIR, verify=True)

    op_test_sha = sha256_file(V1_OPSPAM_DIR / "test.parquet")
    dec_test_sha = sha256_file(V1_DECEPTION_DIR / "test.parquet")
    assert op_test_sha == locks["v1_opspam_test_expected_sha256"]
    assert dec_test_sha == locks["v1_deception_test_expected_sha256"]

    # Record official test access in TEST_ACCESS_LOG.csv immediately upon verified open
    append_test_access_log(args.operator, args.reason, locks, op_test_sha, dec_test_sha)

    op_test = load_split("test", processed_dir=V1_OPSPAM_DIR, verify=True).sort_values("review_id").reset_index(drop=True)
    dec_test = load_split("test", processed_dir=V1_DECEPTION_DIR, verify=True).sort_values("review_id").reset_index(drop=True)

    op_3c = op_test[op_test["y_3lop"].notna()].copy().sort_values("review_id").reset_index(drop=True)
    op_s1 = op_test[op_test["source"] == "S1"].copy().sort_values("review_id").reset_index(drop=True)
    op_s2 = op_test[op_test["source"] == "S2"].copy().sort_values("review_id").reset_index(drop=True)
    dec_cross = dec_test[dec_test["domain"].isin(["restaurant", "doctor"])].copy().sort_values("review_id").reset_index(drop=True)
    assert dec_cross["opspam_review_id"].isna().all()

    # Train-only length tertiles (for 6-cell polarity x len_bin diagnostics)
    op_tr_s1 = op_train[op_train["source"] == "S1"].copy().reset_index(drop=True)
    op_len_cuts = _assign_len_bins_from_train(op_tr_s1, [op_s1, dec_cross])
    dec_len_cuts = _assign_len_bins_from_train(dec_train, [dec_test])

    # 4) Local CPU models (SYS-01 locked joblib; SYS-02 HybridSVC #2a fit strictly on train S1 seed=317)
    base_bundle = joblib.load(BASELINES_JOBLIB)
    g1_lr = base_bundle["g1"]
    g2_lr = base_bundle["g2_text"]

    x_op_all_clean = preprocess_text_series(op_test["text"])
    x_op_3c_clean = preprocess_text_series(op_3c["text"])
    x_op_s1_clean = preprocess_text_series(op_s1["text"])
    x_dec_clean = preprocess_text_series(dec_test["text"])
    x_cross_clean = preprocess_text_series(dec_cross["text"])

    p_t1_lr_all = g1_lr.predict_proba(x_op_all_clean)[:, list(g1_lr.classes_).index("AI")].astype(float)
    p_t1_lr_3c = g1_lr.predict_proba(x_op_3c_clean)[:, list(g1_lr.classes_).index("AI")].astype(float)
    p_t1_lr_dec = g1_lr.predict_proba(x_dec_clean)[:, list(g1_lr.classes_).index("AI")].astype(float)
    p_t2_lr_3c = g2_lr.predict_proba(x_op_3c_clean)[:, list(g2_lr.classes_).index("Gia")].astype(float)
    p_t2_lr_s1 = g2_lr.predict_proba(x_op_s1_clean)[:, list(g2_lr.classes_).index("Gia")].astype(float)
    p_t2_lr_cross = g2_lr.predict_proba(x_cross_clean)[:, list(g2_lr.classes_).index("Gia")].astype(float)

    svc_model = HybridCalibratedSVCClassifier(
        feature_mode="text_only", C=1.0, dense_weight=0.08, class_weight=None, max_iter=5000, seed=SEED
    )
    svc_model.fit(op_tr_s1, op_tr_s1["y_t2"].astype(str))
    svc_gia_idx = list(svc_model.classes_).index("Gia")
    p_t2_svc_3c = svc_model.predict_proba(op_3c)[:, svc_gia_idx].astype(float)
    p_t2_svc_s1 = svc_model.predict_proba(op_s1)[:, svc_gia_idx].astype(float)
    p_t2_svc_cross = svc_model.predict_proba(dec_cross)[:, svc_gia_idx].astype(float)

    # 5) Load GPU inference outputs (Tier 1 DeBERTa-CE seed 2026 + Tier 2 M0, M1, M2)
    df_t1_op = pd.read_parquet(gpu_dir / "test_t1_deberta_v3_ce_seed2026_opspam_all.parquet")
    df_t1_dec = pd.read_parquet(gpu_dir / "test_t1_deberta_v3_ce_seed2026_deception.parquet")
    p_t1_ce_all = _align_exact(op_test, df_t1_op, "p_ai")
    p_t1_ce_3c = _align_exact(op_3c, df_t1_op, "p_ai")
    p_t1_ce_s2 = _align_exact(op_s2, df_t1_op, "p_ai")
    p_t1_ce_s1 = _align_exact(op_s1, df_t1_op, "p_ai")
    p_t1_ce_dec = _align_exact(dec_test, df_t1_dec, "p_ai")

    # Sanity check: ensure GPU notebook ran T2 on EVERY 3-class row where T1 p_ai < 0.55
    df_m2_op_ens = pd.read_parquet(gpu_dir / "test_t2_m2_opspam_ens5seed.parquet")
    routed_ids = set(df_m2_op_ens["review_id"].tolist())
    needed_ids = set(op_3c.loc[(op_3c["source"] == "S1") | (p_t1_ce_3c < (TAU1 + MARGIN_T1)), "review_id"].tolist())
    assert needed_ids.issubset(routed_ids), f"Missing {len(needed_ids - routed_ids)} T1-routed rows in T2 predictions!"

    df_m0_op_ens = pd.read_parquet(gpu_dir / "test_t2_m0_opspam_ens5seed.parquet")
    df_m1_op_ens = pd.read_parquet(gpu_dir / "test_t2_m1_opspam_ens5seed.parquet")

    p_t2_m0_3c = _align_t2_onto_3c(op_3c, df_m0_op_ens, "p")
    p_t2_m1_3c = _align_t2_onto_3c(op_3c, df_m1_op_ens, "p")
    p_t2_m2_raw_3c = _align_t2_onto_3c(op_3c, df_m2_op_ens, "p")
    p_t2_m2_cal_3c = _align_t2_onto_3c(op_3c, df_m2_op_ens, "p_cal")

    # 6) Evaluate all 5 registered Full Pipeline 2-tier 3-class systems (SYS-01 .. SYS-05)
    TEST_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    system_specs = [
        ("SYS-01", "SYS-01 Baseline 2 tầng (LR + LR)", p_t1_lr_3c, p_t2_lr_3c, TAU1, TAU2_SYS01_LR),
        ("SYS-02", "SYS-02 Pipeline nhẹ T41 (CE + HybridSVC)", p_t1_ce_3c, p_t2_svc_3c, TAU1, TAU2_SYS02_SVC),
        ("SYS-03_050", "SYS-03 C5(M0 @0.50)", p_t1_ce_3c, p_t2_m0_3c, TAU1, 0.50),
        ("SYS-03_toof", "SYS-03 C5(M0 @0.530)", p_t1_ce_3c, p_t2_m0_3c, TAU1, TAU2_M0_OPSPAM_TOOF),
        ("SYS-04", "SYS-04 C5(M1 @0.50)", p_t1_ce_3c, p_t2_m1_3c, TAU1, 0.50),
        ("SYS-05_raw050", "SYS-05 C5(M2 raw @0.50)", p_t1_ce_3c, p_t2_m2_raw_3c, TAU1, 0.50),
        ("SYS-05", "SYS-05 [PRIMARY] C5(M2_cal @0.550)", p_t1_ce_3c, p_t2_m2_cal_3c, TAU1, M2_TAU2_OPSPAM),
    ]

    systems_3c: dict[str, dict[str, Any]] = {}
    pred_dfs_3c: dict[str, pd.DataFrame] = {}
    for sys_id, label, pt1, pt2, t1, t2 in system_specs:
        m, pdf = _eval_3class_pipeline(op_3c, pt1, pt2, tau1=t1, tau2=t2, compute_ci=True)
        m["system_id"] = sys_id
        m["label"] = label
        systems_3c[sys_id] = m
        pred_dfs_3c[sys_id] = pdf
        pdf.to_parquet(TEST_PREDS_DIR / f"{sys_id.lower()}_3class_test.parquet", index=False)

    # 5-seed per-seed stats for SYS-03, SYS-04, SYS-05 on 3-class test
    per_seed_3c: dict[str, dict[str, Any]] = {}
    for tag, variant, prob_col, tau2_val in [
        ("SYS-03_050", "m0", "p", 0.50),
        ("SYS-03_toof", "m0", "p", TAU2_M0_OPSPAM_TOOF),
        ("SYS-04", "m1", "p", 0.50),
        ("SYS-05_raw050", "m2", "p", 0.50),
        ("SYS-05", "m2", "p_cal", M2_TAU2_OPSPAM),
    ]:
        seed_rows = []
        for s in SEEDS_5:
            sdf = pd.read_parquet(gpu_dir / f"test_t2_{variant}_opspam_seed{s}.parquet")
            pt2_s = _align_t2_onto_3c(op_3c, sdf, prob_col)
            ms, _ = _eval_3class_pipeline(op_3c, p_t1_ce_3c, pt2_s, tau1=TAU1, tau2=tau2_val, compute_ci=False)
            seed_rows.append(
                {
                    "seed": s,
                    "Macro_F1": ms["Macro_F1"],
                    "Recall_Fake": ms["Recall_Fake"],
                    "FPR_to_oan": ms["FPR_to_oan"],
                    "ECE": ms["ECE"],
                }
            )
        per_seed_3c[tag] = {
            "per_seed": seed_rows,
            "Macro_F1": _stat_5seed(seed_rows, "Macro_F1"),
            "Recall_Fake": _stat_5seed(seed_rows, "Recall_Fake"),
            "FPR_to_oan": _stat_5seed(seed_rows, "FPR_to_oan"),
            "ECE": _stat_5seed(seed_rows, "ECE"),
        }
        systems_3c[tag]["stability_5seed"] = per_seed_3c[tag]

    # Paired stratified bootstrap on 3-class test (B=2,000, seed=317)
    strata_3c = make_strata_key(pred_dfs_3c["SYS-05"], ("source", "y_true", "polarity"))
    y_3c_arr = pred_dfs_3c["SYS-05"]["y_true"].to_numpy()
    paired_3c_comparisons = [
        ("SYS-05_vs_SYS-01", "SYS-05", "SYS-01"),
        ("SYS-05_vs_SYS-02", "SYS-05", "SYS-02"),
        ("SYS-05_vs_SYS-03_050", "SYS-05", "SYS-03_050"),
        ("SYS-05_vs_SYS-03_toof", "SYS-05", "SYS-03_toof"),
        ("SYS-04_vs_SYS-03_050", "SYS-04", "SYS-03_050"),
        ("SYS-05_vs_SYS-04", "SYS-05", "SYS-04"),
    ]
    paired_3c: dict[str, Any] = {}
    for cname, a_id, b_id in paired_3c_comparisons:
        pb = paired_bootstrap_diff(
            y_3c_arr,
            pred_dfs_3c[a_id]["y_pred"].to_numpy(),
            pred_dfs_3c[b_id]["y_pred"].to_numpy(),
            metric=_macro_f1_3c,
            n_boot=BOOT_N,
            strata=strata_3c,
            seed=SEED,
        )
        paired_3c[cname] = {
            "A": a_id,
            "B": b_id,
            "diff": round(float(pb["diff"]), 6),
            "ci_low": round(float(pb["ci_low"]), 6),
            "ci_high": round(float(pb["ci_high"]), 6),
            "significant_gt_0": bool(pb["ci_low"] > 0.0),
            "significant_two_sided": bool(pb["significant"]),
        }

    # 7) Tier-1 Decomposition
    def _eval_t1_block(p_all: np.ndarray, p_s2_arr: np.ndarray, p_s1_arr: np.ndarray, p_dec_arr: np.ndarray) -> dict[str, Any]:
        ev_s2 = evaluate(
            pd.DataFrame({"review_id": op_s2["review_id"], "y_true": op_s2["y_t1"], "p": p_s2_arr}),
            pos_label="AI",
            neg_label="Nguoi",
            threshold=TAU1,
        )
        ev_all = evaluate(
            pd.DataFrame({"review_id": op_test["review_id"], "y_true": op_test["y_t1"], "p": p_all}),
            pos_label="AI",
            neg_label="Nguoi",
            threshold=TAU1,
        )
        dec_by_dom = {
            str(dom): round(float((p_dec_arr[sub.index.to_numpy()] >= TAU1).mean()), 6)
            for dom, sub in dec_test.groupby("domain")
        }
        return {
            "opspam_s2_N": int(len(op_s2)),
            "opspam_s2_Macro_F1": round(float(ev_s2["Macro-F1"]), 6),
            "opspam_s2_F1_AI": round(float(ev_s2["F1"]), 6),
            "opspam_s2_FPR": round(float(ev_s2["FPR_to_oan"]), 6),
            "opspam_s2_ROC_AUC": round(float(ev_s2["ROC-AUC"]), 6),
            "opspam_s2_PR_AUC": round(float(ev_s2["PR-AUC"]), 6),
            "opspam_s2_ECE": round(float(ev_s2["ECE"]), 6),
            "opspam_all_N": int(len(op_test)),
            "opspam_all_Macro_F1": round(float(ev_all["Macro-F1"]), 6),
            "opspam_s1_FPR_human": round(float((p_s1_arr >= TAU1).mean()), 6),
            "deception_all_N": int(len(dec_test)),
            "deception_FPR_human": round(float((p_dec_arr >= TAU1).mean()), 6),
            "deception_FPR_by_domain": dec_by_dom,
            "pass_kpi04": bool(ev_s2["F1"] >= 0.95 and float((p_s1_arr >= TAU1).mean()) <= 0.01),
        }

    p_t1_lr_s2 = p_t1_lr_all[op_test["source"].to_numpy() == "S2"]
    p_t1_lr_s1 = p_t1_lr_all[op_test["source"].to_numpy() == "S1"]
    tier1_diag = {
        "T1_Baseline_TFIDF_LR": _eval_t1_block(p_t1_lr_all, p_t1_lr_s2, p_t1_lr_s1, p_t1_lr_dec),
        "T1_DeBERTa_v3_CE_seed2026": _eval_t1_block(p_t1_ce_all, p_t1_ce_s2, p_t1_ce_s1, p_t1_ce_dec),
    }

    # 8) Tier-2 Decomposition across v1_opspam (N=318), v1_deception (N=565), cross_domain (N=191)
    def _eval_t2_suite(
        bench: str,
        df_meta: pd.DataFrame,
        strata_cols: tuple[str, ...],
        m0_toof: float,
        m2_tau2: float,
        extra_models: dict[str, tuple[np.ndarray, float]] | None = None,
    ) -> dict[str, Any]:
        suite: dict[str, Any] = {"n_samples": int(len(df_meta)), "models": {}, "paired_bootstrap": {}}
        preds_for_boot: dict[str, np.ndarray] = {}
        export_cols: dict[str, Any] = {
            "review_id": df_meta["review_id"].to_numpy(),
            "y_true": df_meta["y_t2"].astype(str).to_numpy(),
            "polarity": df_meta["polarity"].astype(str).to_numpy(),
            "len_bin": df_meta["len_bin"].astype(str).to_numpy(),
        }
        if "domain" in df_meta.columns:
            export_cols["domain"] = df_meta["domain"].astype(str).to_numpy()
        if "entity" in df_meta.columns:
            export_cols["entity"] = df_meta["entity"].astype(str).to_numpy()

        if extra_models:
            for mname, (probs, thr) in extra_models.items():
                suite["models"][mname] = _eval_binary_t2(df_meta, probs, threshold=thr, strata_cols=strata_cols)
                preds_for_boot[mname] = np.where(probs >= thr, "Gia", "That")
                export_cols[f"p_{mname}"] = probs

        file_tag = bench  # "opspam", "deception", or "cross"
        for mname, variant, prob_col, thr in [
            ("M0_050", "m0", "p", 0.50),
            ("M0_toof", "m0", "p", m0_toof),
            ("M1_050", "m1", "p", 0.50),
            ("M2_raw_050", "m2", "p", 0.50),
            ("M2_cal_toof", "m2", "p_cal", m2_tau2),
        ]:
            ens_df = pd.read_parquet(gpu_dir / f"test_t2_{variant}_{file_tag}_ens5seed.parquet")
            p_ens = _align_exact(df_meta, ens_df, prob_col)
            m_ens = _eval_binary_t2(df_meta, p_ens, threshold=thr, strata_cols=strata_cols)

            # 5-seed stability
            s_rows = []
            for s in SEEDS_5:
                sdf = pd.read_parquet(gpu_dir / f"test_t2_{variant}_{file_tag}_seed{s}.parquet")
                ps = _align_exact(df_meta, sdf, prob_col)
                ms = _eval_binary_t2(df_meta, ps, threshold=thr, strata_cols=None)
                s_rows.append({"seed": s, "Macro_F1": ms["Macro_F1"], "Recall_Gia": ms["Recall_Gia"], "FPR_to_oan": ms["FPR_to_oan"], "ECE": ms["ECE"]})
            m_ens["stability_5seed"] = {
                "per_seed": s_rows,
                "Macro_F1": _stat_5seed(s_rows, "Macro_F1"),
                "Recall_Gia": _stat_5seed(s_rows, "Recall_Gia"),
                "FPR_to_oan": _stat_5seed(s_rows, "FPR_to_oan"),
                "ECE": _stat_5seed(s_rows, "ECE"),
            }
            m_ens["by_polarity_x_len"] = _subgroup_eval(df_meta, p_ens, "polarity_x_len", thr)
            if "domain" in df_meta.columns:
                m_ens["by_domain"] = _subgroup_eval(df_meta, p_ens, "domain", thr)
            if "gate_mean" in ens_df.columns:
                g_arr = _align_exact(df_meta, ens_df, "gate_mean")
                m_ens["gate_stats"] = {
                    "mean": round(float(g_arr.mean()), 6),
                    "std": round(float(g_arr.std()), 6),
                    "min": round(float(g_arr.min()), 6),
                    "max": round(float(g_arr.max()), 6),
                }
                export_cols[f"gate_{mname}"] = g_arr

            suite["models"][mname] = m_ens
            preds_for_boot[mname] = np.where(p_ens >= thr, "Gia", "That")
            export_cols[f"p_{mname}"] = p_ens

        # Paired bootstrap comparisons (Ensemble level)
        strata_b = make_strata_key(df_meta, strata_cols)
        y_bin = df_meta["y_t2"].astype(str).to_numpy()
        for cname, a_k, b_k in [
            ("M1_vs_M0_050", "M1_050", "M0_050"),
            ("M2_raw_vs_M0_050", "M2_raw_050", "M0_050"),
            ("M2_cal_vs_M0_050", "M2_cal_toof", "M0_050"),
            ("M2_cal_vs_M0_toof", "M2_cal_toof", "M0_toof"),
            ("M2_cal_vs_M1_050", "M2_cal_toof", "M1_050"),
        ]:
            pb = paired_bootstrap_diff(
                y_bin, preds_for_boot[a_k], preds_for_boot[b_k],
                metric=_macro_f1_bin, n_boot=BOOT_N, strata=strata_b, seed=SEED,
            )
            suite["paired_bootstrap"][cname] = {
                "diff": round(float(pb["diff"]), 6),
                "ci_low": round(float(pb["ci_low"]), 6),
                "ci_high": round(float(pb["ci_high"]), 6),
                "significant_gt_0": bool(pb["ci_low"] > 0.0),
            }

        pd.DataFrame(export_cols).to_parquet(TEST_PREDS_DIR / f"t2_{file_tag}_test_preds.parquet", index=False)
        return suite

    t2_opspam = _eval_t2_suite(
        "opspam", op_s1, ("entity", "y_t2", "polarity"), TAU2_M0_OPSPAM_TOOF, M2_TAU2_OPSPAM,
        extra_models={"LR_text": (p_t2_lr_s1, 0.50), "HybridSVC_2a": (p_t2_svc_s1, TAU2_SYS02_SVC)},
    )
    t2_deception = _eval_t2_suite(
        "deception", dec_test, ("domain", "y_t2", "polarity"), TAU2_M0_DECEPTION_TOOF, M2_TAU2_DECEPTION,
    )
    t2_cross = _eval_t2_suite(
        "cross", dec_cross, ("domain", "y_t2"), TAU2_M0_OPSPAM_TOOF, M2_TAU2_OPSPAM,
        extra_models={"LR_text": (p_t2_lr_cross, 0.50), "HybridSVC_2a": (p_t2_svc_cross, TAU2_SYS02_SVC)},
    )

    # Save T1 test predictions parquet
    pd.DataFrame(
        {
            "review_id": op_test["review_id"],
            "source": op_test["source"],
            "y_t1": op_test["y_t1"],
            "p_ai_lr": p_t1_lr_all,
            "p_ai_deberta_ce": p_t1_ce_all,
        }
    ).to_parquet(TEST_PREDS_DIR / "t1_opspam_test_preds.parquet", index=False)

    # Hash manifest for all saved test prediction parquets (used by Demo A5 in Task 52!)
    pred_files = sorted(TEST_PREDS_DIR.glob("*.parquet"))
    pred_manifest = {p.name: {"sha256": sha256_file(p), "size_bytes": p.stat().st_size} for p in pred_files}
    (TEST_PREDS_DIR / "manifest_sha256.json").write_text(
        json.dumps(pred_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 9) Save official single source of truth: 06_Results/so_lieu_chot.json
    so_lieu_chot = {
        "meta": {
            "task": 51,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "operator": args.operator,
            "decision": locks["decision"],
            "primary_system": "SYS-05",
            "primary_system_full": locks["primary_system"],
            "pre_registration_sha256_lf": locks["pre_registration_sha256_lf"],
            "v1_opspam_test_sha256": op_test_sha,
            "v1_deception_test_sha256": dec_test_sha,
            "gpu_name": gpu_manifest.get("gpu_name"),
            "train_len_cuts": {"v1_opspam": list(op_len_cuts), "v1_deception": list(dec_len_cuts)},
            "bootstrap": {"n_boot": BOOT_N, "seed": SEED},
        },
        "full_pipeline_3class_v1_opspam_test": systems_3c,
        "paired_bootstrap_3class_test": paired_3c,
        "tier1_test": tier1_diag,
        "tier2_v1_opspam_test": t2_opspam,
        "tier2_v1_deception_test": t2_deception,
        "tier2_cross_domain_test": t2_cross,
        "test_predictions_manifest": pred_manifest,
    }
    SO_LIEU_CHOT_PATH.write_text(json.dumps(so_lieu_chot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _finalize_artifacts_from_so_lieu(so_lieu_chot, locks, args.operator)


def _finalize_artifacts_from_so_lieu(so_lieu_chot: dict[str, Any], locks: dict[str, Any], operator: str) -> None:
    systems_3c = so_lieu_chot["full_pipeline_3class_v1_opspam_test"]
    paired_3c = so_lieu_chot["paired_bootstrap_3class_test"]
    tier1_diag = so_lieu_chot["tier1_test"]
    t2_opspam = so_lieu_chot["tier2_v1_opspam_test"]
    t2_deception = so_lieu_chot["tier2_v1_deception_test"]
    t2_cross = so_lieu_chot["tier2_cross_domain_test"]
    op_test_sha = so_lieu_chot["meta"]["v1_opspam_test_sha256"]

    # 10) Plot summary chart
    chart_sys = [
        {"short_label": "SYS-01 Baseline LR", **systems_3c["SYS-01"]},
        {"short_label": "SYS-02 T41 (CE+SVC)", **systems_3c["SYS-02"]},
        {"short_label": "SYS-03 C5(M0 @0.53)", **systems_3c["SYS-03_toof"]},
        {"short_label": "SYS-04 C5(M1 @0.50)", **systems_3c["SYS-04"]},
        {"short_label": "SYS-05 [PRIMARY]\nC5(M2_cal @0.55)", **systems_3c["SYS-05"]},
    ]
    chart_cross = [
        {"label": "M0 (@0.50)", **t2_cross["models"]["M0_050"]},
        {"label": "M0 (@0.53)", **t2_cross["models"]["M0_toof"]},
        {"label": "M1 (@0.50)", **t2_cross["models"]["M1_050"]},
        {"label": "M2 raw (@0.50)", **t2_cross["models"]["M2_raw_050"]},
        {"label": "M2 cal (@0.55)", **t2_cross["models"]["M2_cal_toof"]},
    ]
    _plot_final_test_summary(chart_sys, chart_cross)

    # 11) Log official test runs to 06_Results/nhat_ky_thuc_nghiem.csv (17-col §16 schema, upsert=True)
    for sys_id in ("SYS-01", "SYS-02", "SYS-03_toof", "SYS-04", "SYS-05"):
        m = systems_3c[sys_id]
        ci = m["Macro_F1_CI95"]
        log_run(
            run_id=f"T51_final_test_{sys_id.lower()}",
            nguoi=operator,
            buoc="51",
            tang="Pipeline",
            mo_hinh=m["label"],
            phien_ban_du_lieu="v1-opspam",
            hash_du_lieu=op_test_sha[:16],
            tap_danh_gia="test",
            macro_f1=m["Macro_F1"],
            f1_tung_lop={
                "Human_Authentic": m["F1_Human_Authentic"],
                "Human_Fake": m["F1_Human_Fake"],
                "AI_Generated": m["F1_AI_Generated"],
            },
            notebook=f"{SCRIPT_REL} + {GPU_NB_REL}",
            duong_dan_artifact="06_Results/so_lieu_chot.json",
            sieu_tham_so={"tau1": m["tau1"], "tau2": m["tau2"], "margin": MARGIN_T1},
            seed=SEED,
            checkpoint_sha256=(
                locks["baselines_joblib_sha256"]
                if sys_id == "SYS-01"
                else locks["expected_gpu_ckpts"]["t1_deberta_ce_seed2026"]
            ),
            ghi_chu=(
                f"TEST CHOT 1 LAN (N=3342); CI95=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}]; "
                f"RecFake={m['Recall_Fake']:.4f}; FPR={m['FPR_to_oan']:.4f}; ECE={m['ECE']:.4f}; "
                f"Queue={m['GrayZone_QueueRate']:.4f}; AutoFPR={m['GrayZone_AutoFPR']:.4f}"
            ),
            log_path=LOG_PATH,
            upsert=True,
        )

    # 12) Write Task 51 Official Final Test Report
    today_str = datetime.now(timezone.utc).strftime("%d/%m/%Y")
    p_sys = systems_3c["SYS-05"]
    lines = [
        "# Báo cáo Task [51] — Kết quả Chấm `TEST` Chính thức 1 Lần Duy Nhất (`v1_opspam` & `v1_deception`)",
        "",
        f"> **Ngày mở test:** {today_str} | **Người thực hiện:** {operator} | **Hệ thống chính thức (Primary):** **`SYS-05: C5(M2_cal)`**",
        f"> **Khóa `PRE_REGISTRATION.md` (`sha256_lf`):** `{locks['pre_registration_sha256_lf']}` | **Nhật ký truy cập:** `06_Results/TEST_ACCESS_LOG.csv` | **Số liệu nguồn duy nhất:** `06_Results/so_lieu_chot.json`.",
        "",
        "---",
        "",
        "## 1. Kết quả Full Pipeline 2 tầng 3 lớp trên `v1_opspam/test` (`N = 3.342`)",
        "",
        "| Hệ thống | Ngưỡng (`τ1 / τ2`) | `Macro-F1` (`CI95`) | `F1 Thật` | `F1 Giả` | `F1 AI` | `Recall Giả` | `FPR tố oan` | `ECE` | Hàng đợi `±0.05` (`Auto FPR`) | `KPI 01–04` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sid in ("SYS-01", "SYS-02", "SYS-03_050", "SYS-03_toof", "SYS-04", "SYS-05_raw050", "SYS-05"):
        m = systems_3c[sid]
        ci = m["Macro_F1_CI95"]
        kpi = m["kpi"]
        k_str = (
            "ĐẠT ĐỦ KPI 01–04"
            if (
                kpi["KPI_01_MacroF1_floor85"]
                and kpi["KPI_02_RecallFake_floor80"]
                and kpi["KPI_03_FPR_le10"]
                and kpi["KPI_04_F1AI_ge95_FPRS1_le1"]
            )
            else "Chưa đạt đủ"
        )
        lines.append(
            f"| **{m['label']}** | `{m['tau1']:.2f} / {m['tau2']:.3f}` | "
            f"**`{m['Macro_F1']:.5f}`** `[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]` | "
            f"`{m['F1_Human_Authentic']:.4f}` | `{m['F1_Human_Fake']:.4f}` | `{m['F1_AI_Generated']:.4f}` | "
            f"`{m['Recall_Fake']*100:.2f}%` | `{m['FPR_to_oan']*100:.2f}%` | `{m['ECE']:.4f}` | "
            f"`{m['GrayZone_QueueRate']*100:.2f}%` (`{m['GrayZone_AutoFPR']*100:.2f}%`) | {k_str} |"
        )

    lines.extend(
        [
            "",
            "### Kiểm định Bootstrap ghép cặp phân tầng trên `v1_opspam/test` (`B = 2.000, seed = 317`)",
            "",
            "| Phép so sánh (`A − B`) | `Δ Macro-F1` | `CI95` | `Sig (> 0)?` |",
            "|---|---:|---|---|",
        ]
    )
    for cname, pb in paired_3c.items():
        lines.append(
            f"| `{pb['A']} − {pb['B']}` | `{pb['diff']:+.5f}` | `[{pb['ci_low']:+.5f}, {pb['ci_high']:+.5f}]` | `{pb['significant_gt_0']}` |"
        )

    t1_ce = tier1_diag["T1_DeBERTa_v3_CE_seed2026"]
    t1_lr = tier1_diag["T1_Baseline_TFIDF_LR"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Phân rã Tầng 1 (`v1_opspam/test` & `v1_deception/test`)",
            "",
            f"- **`DeBERTa-v3-base + CE (seed=2026)`:** `S2 (N=6.056)` `Macro-F1 = {t1_ce['opspam_s2_Macro_F1']:.5f}`, `F1_AI = {t1_ce['opspam_s2_F1_AI']:.5f}`, `FPR_S2 = {t1_ce['opspam_s2_FPR']*100:.2f}%`, **`FPR_S1 (OpSpam) = {t1_ce['opspam_s1_FPR_human']*100:.2f}%`**, `FPR_Deception (N=565) = {t1_ce['deception_FPR_human']*100:.2f}%` (`KPI-04 = {t1_ce['pass_kpi04']}`).",
            f"- **Baseline `TF-IDF + LR`:** `S2 Macro-F1 = {t1_lr['opspam_s2_Macro_F1']:.5f}`, `F1_AI = {t1_lr['opspam_s2_F1_AI']:.5f}`, `FPR_S1 = {t1_lr['opspam_s1_FPR_human']*100:.2f}%`.",
            "",
            "---",
            "",
            "## 3. Phân rã Tầng 2 (`v1_opspam/test`, `v1_deception/test`, & Chéo miền `restaurant + doctor`)",
            "",
            "| Benchmark (`N`) | Mô hình (5-seed Ensemble) | `Macro-F1` (`CI95`) | `5-seed TB ± Std` | `Recall Giả` | `FPR tố oan` | `ROC-AUC` | `ECE` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for btitle, suite in [
        ("v1_opspam (`318`)", t2_opspam),
        ("v1_deception (`565`)", t2_deception),
        ("Cross-domain (`191`)", t2_cross),
    ]:
        for mkey in ("M0_050", "M0_toof", "M1_050", "M2_raw_050", "M2_cal_toof"):
            m = suite["models"][mkey]
            ci = m["Macro_F1_CI95"]
            st = m["stability_5seed"]["Macro_F1"]
            lines.append(
                f"| {btitle} | `{mkey}` (`@{m['threshold']:.3f}`) | **`{m['Macro_F1']:.5f}`** `[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]` | "
                f"`{st['mean']:.5f} ± {st['std']:.5f}` | `{m['Recall_Gia']*100:.2f}%` | `{m['FPR_to_oan']*100:.2f}%` | `{m['ROC_AUC']:.4f}` | `{m['ECE']:.4f}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Kết luận chốt theo luật `PRE_REGISTRATION.md` §5.2",
            "",
            f"- **Hệ thống chính thức (Primary) `SYS-05: C5(M2_cal)`** đạt trên `v1_opspam/test` (`N = 3.342`): **`Macro-F1 = {p_sys['Macro_F1']:.5f}`** (`CI95 = [{p_sys['Macro_F1_CI95']['ci_low']:.4f}, {p_sys['Macro_F1_CI95']['ci_high']:.4f}]`), **`Recall_Giả = {p_sys['Recall_Fake']*100:.2f}%`**, **`FPR tố oan = {p_sys['FPR_to_oan']*100:.2f}%`**, **`ECE = {p_sys['ECE']:.4f}`**; khi bật hàng đợi vùng xám `±0.05` chỉ cần `{p_sys['GrayZone_QueueRate']*100:.2f}%` hàng đợi (`{p_sys['GrayZone_QueueCount']}` ca) với `Auto FPR = {p_sys['GrayZone_AutoFPR']*100:.2f}%`.",
            "- Toàn bộ số liệu chốt và file dự đoán test có SHA-256 tại `06_Results/so_lieu_chot.json` và `06_Results/test_predictions/` — sẵn sàng bàn giao cho **Task 52 (Demo A5)**, **Task 47 Bước 3 (cập nhật giá trị nghiệp vụ bằng số test)** và **Task 55 (Báo cáo & Slide)**.",
            "",
            "![Tổng hợp kết quả TEST chính thức Task 51](id51_outputs/t51_final_test_summary.png)",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("COMPLETED Task [51] official test evaluation -> %s", SO_LIEU_CHOT_PATH)


if __name__ == "__main__":
    main()
