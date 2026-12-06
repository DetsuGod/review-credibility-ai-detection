"""Task 26 (v1) — Run and log Two-Tier Pipeline with v1 text-only baselines.

Usage (from repository root):
    py 03_SourceCode/scripts/04_pipeline_v0.py

Reads locked `v1_opspam` (train/val) and `v1_deception` (val) via `load_split()`
(never opens `test.parquet`). Fits Tier-1 ONLY on `S2` (matching Task 13 v1)
and Tier-2 text-only on `v1_opspam` `S1` (matching Task 14 v1). Evaluates
end-to-end 3-class Macro-F1 on `v1_opspam` `val` + domain-shift warnings on
`v1_deception`, writes summary to `06_Results/b6_mo_hinh/id26_outputs/`, and
upserts `T26_pipeline_v1_val` in `06_Results/nhat_ky_thuc_nghiem.csv`.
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.eval import bootstrap_ci, evaluate, log_run, make_strata_key  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.paths import INTERIM_DATA, MODEL, PROCESSED_DATA, RESULTS, ROOT  # noqa: E402
from src.pipeline import PROB_COLS, TwoTierPipeline  # noqa: E402
from src.serve.preprocess import preprocess, tier1_features  # noqa: E402

SEED = seed()
SCRIPT_REL = "03_SourceCode/scripts/04_pipeline_v0.py"
V1_OPSPAM_DIR = PROCESSED_DATA / "v1_opspam"
V1_DECEPTION_DIR = PROCESSED_DATA / "v1_deception"
OUT_DIR = RESULTS / "b6_mo_hinh" / "id26_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = RESULTS / "b6_mo_hinh" / "ID_26_pipeline_v0.md"
CKPT_PATH = MODEL / "pipeline_v1_baselines.joblib"
logger = get_logger("task26_pipeline_v1")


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


def _domain_shift_report(pipe: TwoTierPipeline, dec_val: pd.DataFrame) -> dict[str, object]:
    """Measure domain-shift warnings on `v1_deception` val (all human, no AI rows)."""
    dec_eval_df = dec_val.copy()
    dec_eval_df["y_3lop"] = np.where(dec_eval_df["y_t2"] == "Gia", "Human_Fake", "Human_Authentic")
    pred_all = pipe.predict_for_eval(dec_eval_df)
    ev_all = evaluate(pred_all, authentic_label="Human_Authentic", prob_cols=PROB_COLS)

    non_op_mask = dec_val["opspam_review_id"].isna().to_numpy()
    pred_non_op = pred_all.loc[non_op_mask].reset_index(drop=True)
    ev_non_op = evaluate(pred_non_op, authentic_label="Human_Authentic", prob_cols=PROB_COLS)

    # T1 human -> AI false positive rate on Deception
    t1_fp_all = int((pred_all["p_ai"] >= pipe.tau1).sum())
    t1_fp_non_op = int((pred_non_op["p_ai"] >= pipe.tau1).sum())

    by_domain = {}
    for dom, grp in pred_all.groupby("domain", sort=True):
        ev_d = evaluate(grp.reset_index(drop=True), authentic_label="Human_Authentic", prob_cols=PROB_COLS)
        by_domain[str(dom)] = {
            "n": int(len(grp)),
            "t1_fp_ai": int((grp["p_ai"] >= pipe.tau1).sum()),
            "t1_fpr_ai": round(float((grp["p_ai"] >= pipe.tau1).mean()), 6),
            "Macro-F1_end2end": round(float(ev_d["Macro-F1"]), 6),
            "FPR_to_oan": round(float(ev_d["FPR_to_oan"]), 6),
            "F1_Fake": round(float(ev_d["f1_tung_lop"].get("Human_Fake", 0.0)), 6),
            "F1_Authentic": round(float(ev_d["f1_tung_lop"].get("Human_Authentic", 0.0)), 6),
        }

    return {
        "all_n": int(len(pred_all)),
        "all_t1_fp_ai": t1_fp_all,
        "all_t1_fpr_ai": round(t1_fp_all / len(pred_all), 6),
        "all_Macro-F1_3class": round(float(ev_all["Macro-F1"]), 6),
        "all_Macro-F1_2class": round(
            0.5 * (float(ev_all["f1_tung_lop"].get("Human_Authentic", 0.0)) + float(ev_all["f1_tung_lop"].get("Human_Fake", 0.0))),
            6,
        ),
        "all_FPR_to_oan": round(float(ev_all["FPR_to_oan"]), 6),
        "all_F1_Authentic": round(float(ev_all["f1_tung_lop"].get("Human_Authentic", 0.0)), 6),
        "all_F1_Fake": round(float(ev_all["f1_tung_lop"].get("Human_Fake", 0.0)), 6),
        "non_opspam_n": int(len(pred_non_op)),
        "non_opspam_t1_fp_ai": t1_fp_non_op,
        "non_opspam_t1_fpr_ai": round(t1_fp_non_op / len(pred_non_op), 6),
        "non_opspam_Macro-F1_3class": round(float(ev_non_op["Macro-F1"]), 6),
        "non_opspam_Macro-F1_2class": round(
            0.5 * (float(ev_non_op["f1_tung_lop"].get("Human_Authentic", 0.0)) + float(ev_non_op["f1_tung_lop"].get("Human_Fake", 0.0))),
            6,
        ),
        "non_opspam_F1_Authentic": round(float(ev_non_op["f1_tung_lop"].get("Human_Authentic", 0.0)), 6),
        "non_opspam_F1_Fake": round(float(ev_non_op["f1_tung_lop"].get("Human_Fake", 0.0)), 6),
        "non_opspam_FPR_to_oan": round(float(ev_non_op["FPR_to_oan"]), 6),
        "by_domain": by_domain,
    }


def main() -> None:
    t0 = time.perf_counter()
    logger.info("Loading locked v1_opspam & v1_deception train/val splits (never opening test)...")
    op_train = load_split("train", processed_dir=V1_OPSPAM_DIR)
    op_val = load_split("val", processed_dir=V1_OPSPAM_DIR)
    dec_val = load_split("val", processed_dir=V1_DECEPTION_DIR)

    op_hashes = json.loads((V1_OPSPAM_DIR / "HASHES.json").read_text(encoding="utf-8"))
    dec_hashes = json.loads((V1_DECEPTION_DIR / "HASHES.json").read_text(encoding="utf-8"))
    op_val_sha = op_hashes["splits"]["val"]["file_sha256"]
    dec_val_sha = dec_hashes["splits"]["val"]["file_sha256"]

    # Shared train/serve preprocessing check: confirm zero S1 metadata on v1 datasets.
    pre_op_tr = preprocess(op_train)
    pre_op_va = preprocess(op_val)
    assert int(pre_op_tr["has_t2_meta"].sum()) == 0
    assert int(pre_op_va["has_t2_meta"].sum()) == 0

    # Tier 1 fits ONLY on S2 (`AI_Generated` vs `S2_OR`, Decision 05/12/2026);
    # Tier 2 fits text-only on `v1_opspam` S1 (Decision 06/12/2026).
    s2_mask_tr = (op_train["source"] == "S2") & op_train["y_t1"].notna()
    s1_mask_tr = (op_train["source"] == "S1") & op_train["y_t2"].notna()

    pre_s2_tr = pre_op_tr.loc[s2_mask_tr].reset_index(drop=True)
    y_s2_tr = op_train.loc[s2_mask_tr, "y_t1"].reset_index(drop=True)
    pre_s1_tr = pre_op_tr.loc[s1_mask_tr].reset_index(drop=True)
    y_s1_tr = op_train.loc[s1_mask_tr, "y_t2"].reset_index(drop=True)

    logger.info("Fitting g1 (T1 on S2 n=%d) and g2_text (T2 on OpSpam S1 n=%d)...", len(pre_s2_tr), len(pre_s1_tr))
    g1 = _make_text_lr(SEED).fit(tier1_features(pre_s2_tr), y_s2_tr)
    g2_text = _make_text_lr(SEED).fit(pre_s1_tr["text_clean"], y_s1_tr)

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"g1": g1, "g2_text": g2_text, "seed": SEED, "data_version": "v1-opspam"}, CKPT_PATH)
    ckpt_sha = _sha256_file(CKPT_PATH)

    # Primary v1 pipeline: text-only T2 (`g2_meta=None, g2_text=g2_text`), tau1=0.5, tau2=0.5.
    pipe_v1 = TwoTierPipeline(g1=g1, g2_meta=None, g2_text=g2_text, tau1=0.5, tau2=0.5)

    # Single-row serve parity check on first 20 val rows.
    serve_cols = ["review_id", "text"]
    batch_20 = pipe_v1.predict(op_val.head(20))
    single_20 = pd.concat([pipe_v1.predict(op_val.loc[i, serve_cols].to_dict()) for i in range(20)], ignore_index=True)
    pd.testing.assert_frame_equal(batch_20.reset_index(drop=True), single_20, check_dtype=True)

    val_pred_3class = pipe_v1.predict_for_eval(op_val)
    ev_3class = evaluate(val_pred_3class, authentic_label="Human_Authentic", prob_cols=PROB_COLS)

    strata_3c = make_strata_key(val_pred_3class, ("source", "y_true", "polarity"))
    ci_macro = bootstrap_ci(val_pred_3class, metric="macro_f1", strata=strata_3c, n_boot=2000, seed=SEED)
    ci_fpr = bootstrap_ci(
        val_pred_3class.assign(p=(val_pred_3class["y_pred"] != "Human_Authentic").astype(float)),
        metric=lambda yt, p: float(p[yt == "Human_Authentic"].mean()),
        strata=strata_3c,
        n_boot=2000,
        seed=SEED,
    )

    # Verify full-val inference routing (N = 6,376 including S2-OR rows) and S1 T1 false positive count.
    full_inference = pipe_v1.predict(op_val)
    branch_counts = full_inference["t2_branch"].value_counts().to_dict()
    action_counts = full_inference["action"].value_counts().to_dict()
    s1_val_mask = (op_val["source"] == "S1").to_numpy()
    s1_t1_fp = int((full_inference.loc[s1_val_mask, "p_ai"] >= 0.5).sum())

    dec_warning = _domain_shift_report(pipe_v1, dec_val)

    pred_dir = INTERIM_DATA / "id26_v1"
    pred_dir.mkdir(parents=True, exist_ok=True)
    val_3c_path = pred_dir / "val_pipeline_v1_opspam_3class.parquet"
    val_pred_3class.to_parquet(val_3c_path, index=False)

    summary = {
        "data_version": "v1-opspam + v1-deception",
        "seed": SEED,
        "tau1": 0.5,
        "tau2": 0.5,
        "t1_train_rows_s2": int(len(pre_s2_tr)),
        "t2_train_rows_s1": int(len(pre_s1_tr)),
        "n_val_opspam_all": int(len(op_val)),
        "n_val_opspam_3class": int(ev_3class["n_samples"]),
        "checkpoint_sha256": ckpt_sha,
        "opspam_s1_t1_fp_ai": s1_t1_fp,
        "opspam_s1_t1_n": int(s1_val_mask.sum()),
        "opspam_s1_t1_fpr_ai": round(s1_t1_fp / int(s1_val_mask.sum()), 6),
        "val_branch_counts_all": {str(k): int(v) for k, v in branch_counts.items()},
        "val_action_counts_all": {str(k): int(v) for k, v in action_counts.items()},
        "pipeline_v1_opspam_3class": {
            "Macro-F1": round(ev_3class["Macro-F1"], 6),
            "Macro-F1_CI95": [round(ci_macro["ci_low"], 6), round(ci_macro["ci_high"], 6)],
            "Balanced Acc": round(ev_3class["Balanced Acc"], 6),
            "Accuracy": round(ev_3class["Accuracy"], 6),
            "FPR_to_oan": round(ev_3class["FPR_to_oan"], 6),
            "FPR_to_oan_CI95": [round(ci_fpr["ci_low"], 6), round(ci_fpr["ci_high"], 6)],
            "Recall_Fake": round(float(ev_3class["ovr_table"].loc["Human_Fake", "Recall"]), 6),
            "ROC-AUC": round(ev_3class["ROC-AUC"], 6),
            "PR-AUC": round(ev_3class["PR-AUC"], 6),
            "Brier": round(ev_3class["Brier"], 6),
            "ECE": round(ev_3class["ECE"], 6),
            "f1_tung_lop": {k: round(float(v), 6) for k, v in ev_3class["f1_tung_lop"].items()},
            "confusion_matrix": ev_3class["confusion_matrix"].to_dict(),
        },
        "domain_shift_v1_deception": dec_warning,
        "deception_val_sha256": dec_val_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path = OUT_DIR / "pipeline_v0_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    log_run(
        run_id="T26_pipeline_v1_val",
        nguoi="Lam",
        buoc="26",
        tang="T1+T2",
        mo_hinh="Pipeline_v1(T1_LR_S2 + T2_LR_OpSpam_TextOnly)",
        phien_ban_du_lieu="v1-opspam",
        hash_du_lieu=op_val_sha,
        tap_danh_gia="val",
        macro_f1=round(ev_3class["Macro-F1"], 6),
        f1_tung_lop=ev_3class["f1_tung_lop"],
        notebook=SCRIPT_REL,
        sieu_tham_so={"tau1": 0.5, "tau2": 0.5, "t2_mode": "text_only", "margin_t1": 0.0, "margin_t2": 0.0},
        seed_val=SEED,
        checkpoint_sha256=ckpt_sha,
        ghi_chu=(
            f"v1 3-class val (N={ev_3class['n_samples']}: AI=3024, Fake=160, Auth=159); "
            f"FPR_to_oan={ev_3class['FPR_to_oan']:.4f}; "
            f"Recall_Fake={ev_3class['ovr_table'].loc['Human_Fake', 'Recall']:.4f}; "
            f"Warn_Deception(non_opspam N={dec_warning['non_opspam_n']}): "
            f"MacroF1_2c={dec_warning['non_opspam_Macro-F1_2class']:.4f}, FPR={dec_warning['non_opspam_FPR_to_oan']:.4f}"
        ),
        duong_dan_artifact=f"{REPORT_PATH.relative_to(ROOT).as_posix()}; {summary_path.relative_to(ROOT).as_posix()}",
        upsert=True,
    )

    logger.info(
        "Done in %.2fs | v1 OpSpam 3-class Macro-F1=%.6f | FPR_to_oan=%.4f | Deception non-OpSpam Macro-F1=%.4f (FPR=%.4f)",
        summary["elapsed_sec"],
        ev_3class["Macro-F1"],
        ev_3class["FPR_to_oan"],
        dec_warning["non_opspam_Macro-F1_2class"],
        dec_warning["non_opspam_FPR_to_oan"],
    )


if __name__ == "__main__":
    main()
