"""Task 26 — Run and log Two-Tier Pipeline v0 with baseline models on val split.

Usage (from repository root):
    py 03_SourceCode/scripts/04_pipeline_v0.py

Reads locked `train` and `val` via `load_split()` (never touches `test`).
Outputs summary artifacts to `06_Results/b6_mo_hinh/id26_outputs/` and
appends/upserts the Task 26 entry in `06_Results/nhat_ky_thuc_nghiem.csv`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.eval import bootstrap_ci, evaluate, log_run  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.paths import INTERIM_DATA, MODEL, PROCESSED_DATA, RESULTS, ROOT  # noqa: E402
from src.pipeline import PROB_COLS, TwoTierPipeline  # noqa: E402
from src.serve.preprocess import (  # noqa: E402
    TIER2_META_NUM_COLS,
    preprocess,
    tier1_features,
    tier2_features,
)

SEED = seed()
SCRIPT_REL = "03_SourceCode/scripts/04_pipeline_v0.py"
OUT_DIR = RESULTS / "b6_mo_hinh" / "id26_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = RESULTS / "b6_mo_hinh" / "ID_26_pipeline_v0.md"
CKPT_PATH = MODEL / "pipeline_v0_baselines.joblib"
logger = get_logger("task26_pipeline_v0")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_text_lr(random_state: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
        ]
    )


def _make_t2_meta_lr(random_state: int = SEED) -> Pipeline:
    ct = ColumnTransformer(
        [
            ("text_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text_clean"),
            ("title_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "title_clean"),
            ("num", StandardScaler(), TIER2_META_NUM_COLS),
        ]
    )
    return Pipeline(
        [
            ("feat", ct),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
        ]
    )


def main() -> None:
    t0 = time.perf_counter()
    logger.info("Loading locked train and val splits (never opening test)...")
    train_df = load_split("train")
    val_df = load_split("val")
    hashes_doc = json.loads((PROCESSED_DATA / "HASHES.json").read_text(encoding="utf-8"))
    val_sha = hashes_doc["splits"]["val"]["file_sha256"]

    # Shared train/serve preprocessing (Task 26 step 1).
    pre_train_all = preprocess(train_df)
    s1_mask_tr = (train_df["source"] == "S1").to_numpy()
    pre_train_s1 = pre_train_all.loc[s1_mask_tr].reset_index(drop=True)
    y_train_s1 = train_df.loc[s1_mask_tr, "y_t2"].reset_index(drop=True)

    logger.info("Fitting baseline g1 (T1), g2_text (T2 fallback), and g2_meta (T2)...")
    g1 = _make_text_lr(SEED).fit(tier1_features(pre_train_all), train_df["y_t1"])
    g2_text = _make_text_lr(SEED).fit(pre_train_s1["text_clean"], y_train_s1)
    g2_meta = _make_t2_meta_lr(SEED).fit(tier2_features(pre_train_s1), y_train_s1)

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"g1": g1, "g2_text": g2_text, "g2_meta": g2_meta, "seed": SEED}, CKPT_PATH)
    ckpt_sha = _sha256_file(CKPT_PATH)

    # Evaluate Pipeline v0 (g1 + g2_meta with g2_text fallback) and pure text-only fallback on val.
    pipe_v0 = TwoTierPipeline(g1=g1, g2_meta=g2_meta, g2_text=g2_text, tau1=0.5, tau2=0.5)
    pipe_text_only = TwoTierPipeline(g1=g1, g2_meta=None, g2_text=g2_text, tau1=0.5, tau2=0.5)

    val_pred_meta = pipe_v0.predict_for_eval(val_df)
    val_pred_text = pipe_text_only.predict_for_eval(val_df)

    # Explicit runtime test: strip metadata columns on val -> verify automatic fallback matches text-only.
    val_nometa = val_df.drop(columns=["review_title", "n_helpful", "n_photos"])
    val_pred_fallback = pipe_v0.predict_for_eval(val_nometa)
    non_ai_fb = val_pred_fallback["y_pred"] != "AI_Generated"
    assert (val_pred_fallback.loc[non_ai_fb, "t2_branch"] == "fallback_text").all()
    assert np.allclose(val_pred_fallback["p_gia"], val_pred_text["p_gia"])
    assert (val_pred_fallback["y_pred"].to_numpy() == val_pred_text["y_pred"].to_numpy()).all()

    ev_meta = evaluate(val_pred_meta, authentic_label="Human_Authentic", prob_cols=PROB_COLS)
    ev_text = evaluate(val_pred_text, authentic_label="Human_Authentic", prob_cols=PROB_COLS)
    boot_diff = bootstrap_ci(val_pred_meta, val_pred_text, metric="macro_f1", n_boot=2000, seed=SEED)

    # Also verify moderation queue summary (full val including S2-OR routed by inference).
    full_inference = pipe_v0.predict(val_df)
    branch_counts = full_inference["t2_branch"].value_counts().to_dict()
    action_counts = full_inference["action"].value_counts().to_dict()

    pred_dir = INTERIM_DATA / "id26"
    pred_dir.mkdir(parents=True, exist_ok=True)
    val_meta_path = pred_dir / "val_pipeline_v0_meta.parquet"
    val_text_path = pred_dir / "val_pipeline_v0_text.parquet"
    val_pred_meta.to_parquet(val_meta_path, index=False)
    val_pred_text.to_parquet(val_text_path, index=False)

    summary = {
        "seed": SEED,
        "tau1": 0.5,
        "tau2": 0.5,
        "n_val_total": int(len(val_df)),
        "n_val_3class": int(ev_meta["n_samples"]),
        "checkpoint_sha256": ckpt_sha,
        "val_branch_counts_all": {str(k): int(v) for k, v in branch_counts.items()},
        "val_action_counts_all": {str(k): int(v) for k, v in action_counts.items()},
        "pipeline_v0_meta": {
            "Macro-F1": round(ev_meta["Macro-F1"], 6),
            "Balanced Acc": round(ev_meta["Balanced Acc"], 6),
            "Accuracy": round(ev_meta["Accuracy"], 6),
            "FPR_to_oan": round(ev_meta["FPR_to_oan"], 6),
            "Recall_Fake": round(float(ev_meta["ovr_table"].loc["Human_Fake", "Recall"]), 6),
            "ROC-AUC": round(ev_meta["ROC-AUC"], 6),
            "PR-AUC": round(ev_meta["PR-AUC"], 6),
            "Brier": round(ev_meta["Brier"], 6),
            "ECE": round(ev_meta["ECE"], 6),
            "f1_tung_lop": {k: round(float(v), 6) for k, v in ev_meta["f1_tung_lop"].items()},
            "confusion_matrix": ev_meta["confusion_matrix"].to_dict(),
        },
        "pipeline_v0_text_fallback": {
            "Macro-F1": round(ev_text["Macro-F1"], 6),
            "Balanced Acc": round(ev_text["Balanced Acc"], 6),
            "Accuracy": round(ev_text["Accuracy"], 6),
            "FPR_to_oan": round(ev_text["FPR_to_oan"], 6),
            "Recall_Fake": round(float(ev_text["ovr_table"].loc["Human_Fake", "Recall"]), 6),
            "ROC-AUC": round(ev_text["ROC-AUC"], 6),
            "PR-AUC": round(ev_text["PR-AUC"], 6),
            "Brier": round(ev_text["Brier"], 6),
            "ECE": round(ev_text["ECE"], 6),
            "f1_tung_lop": {k: round(float(v), 6) for k, v in ev_text["f1_tung_lop"].items()},
            "confusion_matrix": ev_text["confusion_matrix"].to_dict(),
        },
        "bootstrap_meta_minus_text": {k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in boot_diff.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path = OUT_DIR / "pipeline_v0_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Log 1 primary run into 06_Results/nhat_ky_thuc_nghiem.csv (Plan §16, Task 26).
    log_run(
        run_id="T26_pipeline_v0_val",
        nguoi="Lam",
        buoc="26",
        tang="T1+T2",
        mo_hinh="Pipeline_v0(T1_LR + T2_LR_Meta, fallback=T2_LR_Text)",
        phien_ban_du_lieu="split_t11/val",
        hash_du_lieu=val_sha,
        tap_danh_gia="val",
        macro_f1=ev_meta["Macro-F1"],
        f1_tung_lop=ev_meta["f1_tung_lop"],
        notebook=SCRIPT_REL,
        sieu_tham_so={"tau1": 0.5, "tau2": 0.5, "fallback": "text_only", "margin_t1": 0.0, "margin_t2": 0.0},
        seed_val=SEED,
        checkpoint_sha256=ckpt_sha,
        ghi_chu=(
            f"End-to-end 3-class val (N={ev_meta['n_samples']}); "
            f"FPR_to_oan={ev_meta['FPR_to_oan']:.4f}; "
            f"Recall_Fake={ev_meta['ovr_table'].loc['Human_Fake', 'Recall']:.4f}; "
            f"Text_fallback_MacroF1={ev_text['Macro-F1']:.4f} "
            f"(diff={boot_diff['diff']:+.4f}, CI95=[{boot_diff['ci_low']:+.4f}, {boot_diff['ci_high']:+.4f}])"
        ),
        duong_dan_artifact=f"{REPORT_PATH.relative_to(ROOT).as_posix()}; {summary_path.relative_to(ROOT).as_posix()}",
        upsert=True,
    )

    logger.info(
        "Done in %.2fs | v0_meta Macro-F1=%.6f | v0_text Macro-F1=%.6f | FPR_to_oan=%.4f",
        summary["elapsed_sec"],
        ev_meta["Macro-F1"],
        ev_text["Macro-F1"],
        ev_meta["FPR_to_oan"],
    )


if __name__ == "__main__":
    main()
