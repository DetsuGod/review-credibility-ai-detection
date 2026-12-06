"""Task 13 (ban v1): Harness & Baseline Tang 1 (TF-IDF 1-2 gram + LogisticRegression).

Chuan hoa van ban qua ``src.serve.preprocess.preprocess_text_series`` de loai bo loi tat
khoang trang kep/xuong dong cua S2, huan luyen **chi tren S2** (AI_Generated vs S2_OR) cua
``04_Data/processed/v1_opspam`` theo dung quyet dinh da chot 05/12/2026, dong thoi do
FPR lech linh vuc (Nguoi -> AI) tren ``v1_opspam`` S1 val va ``v1_deception`` val.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SOURCE_CODE = Path(__file__).resolve().parents[1]
REPO_ROOT = SOURCE_CODE.parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed as cfg_seed  # noqa: E402
from src.data import load_split  # noqa: E402
from src.eval import (  # noqa: E402
    binary_counts,
    bootstrap_ci,
    evaluate,
    log_run,
    make_strata_key,
    pr_points,
    roc_points,
)
from src.paths import PROCESSED_DATA, RESULTS  # noqa: E402
from src.serve.preprocess import preprocess_text_series  # noqa: E402

SEED = cfg_seed()
V1_OPSPAM_DIR = PROCESSED_DATA / "v1_opspam"
V1_DECEPTION_DIR = PROCESSED_DATA / "v1_deception"
OUT_DIR = RESULTS / "b6_mo_hinh" / "id13_outputs"
NB_PATH = "03_SourceCode/notebooks/ID_13_harness_baseline_t1.ipynb"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_t1_pipeline(seed_val: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed_val)),
        ]
    )


def _calibration_bins(y01: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys = [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            xs.append(float(np.mean(p[m])))
            ys.append(float(np.mean(y01[m])))
    return np.asarray(xs), np.asarray(ys)


def _domain_fpr_breakdown(df: pd.DataFrame, group_col: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, sub in df.groupby(group_col, dropna=False):
        n = int(len(sub))
        fp = int((sub["y_pred"] == "AI").sum())
        out[str(key)] = {
            "n": n,
            "fp_ai": fp,
            "fpr": float(fp / n) if n else float("nan"),
            "mean_p_ai": float(sub["p"].mean()) if n else float("nan"),
        }
    return out


def run_task13_v1(write_log: bool = True) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load ONLY train & val from locked v1_opspam and v1_deception (NEVER touch test)
    op_tr = load_split("train", processed_dir=V1_OPSPAM_DIR)
    op_va = load_split("val", processed_dir=V1_OPSPAM_DIR)
    dec_tr = load_split("train", processed_dir=V1_DECEPTION_DIR)
    dec_va = load_split("val", processed_dir=V1_DECEPTION_DIR)

    hashes_op = json.loads((V1_OPSPAM_DIR / "HASHES.json").read_text(encoding="utf-8"))["splits"]
    hashes_dec = json.loads((V1_DECEPTION_DIR / "HASHES.json").read_text(encoding="utf-8"))["splits"]

    s2_tr = op_tr[op_tr["source"] == "S2"].reset_index(drop=True)
    s2_va = op_va[op_va["source"] == "S2"].reset_index(drop=True)
    s1_op_va = op_va[op_va["source"] == "S1"].reset_index(drop=True)

    # Leakage sanity assertions
    assert len(set(op_tr["group_id"]) & set(op_va["group_id"])) == 0
    assert int((s2_tr.groupby("group_id")["fold"].nunique() > 1).sum()) == 0
    assert s2_tr["text"].isna().sum() == 0 and s2_va["text"].isna().sum() == 0

    s2_tr_text = preprocess_text_series(s2_tr["text"])
    s2_va_text = preprocess_text_series(s2_va["text"])
    op_va_text = preprocess_text_series(op_va["text"])
    dec_va_text = preprocess_text_series(dec_va["text"])

    # 2. 5-fold OOF on v1_opspam S2 train
    y_tr = s2_tr["y_t1"].to_numpy()
    folds = s2_tr["fold"].to_numpy(dtype=int)
    oof_p = np.zeros(len(s2_tr), dtype=float)
    for k in sorted(np.unique(folds)):
        tr_mask = folds != k
        va_mask = folds == k
        pipe = build_t1_pipeline(SEED)
        pipe.fit(s2_tr_text[tr_mask], y_tr[tr_mask])
        ai_col = list(pipe.classes_).index("AI")
        oof_p[va_mask] = pipe.predict_proba(s2_tr_text[va_mask])[:, ai_col]

    oof_df = pd.DataFrame(
        {
            "review_id": s2_tr["review_id"],
            "y_true": s2_tr["y_t1"],
            "p": oof_p,
            "y_pred": np.where(oof_p >= 0.5, "AI", "Nguoi"),
            "group_id": s2_tr["group_id"],
            "source": s2_tr["source"],
            "fold": folds,
        }
    )
    oof_path = OUT_DIR / "oof_tier1_baseline_v1_opspam_s2.parquet"
    oof_df.to_parquet(oof_path, index=False)

    # 3. Fit full S2 train & save checkpoint
    full_pipe = build_t1_pipeline(SEED)
    full_pipe.fit(s2_tr_text, y_tr)
    ai_idx = list(full_pipe.classes_).index("AI")
    ckpt_path = OUT_DIR / "tier1_baseline_v1_tfidf_lr.joblib"
    joblib.dump(full_pipe, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    # 4a. Evaluate on v1_opspam S2 val + Dummy + group_id paired bootstrap
    p_s2_va = full_pipe.predict_proba(s2_va_text)[:, ai_idx]
    val_s2_df = pd.DataFrame(
        {
            "review_id": s2_va["review_id"],
            "y_true": s2_va["y_t1"],
            "p": p_s2_va,
            "y_pred": np.where(p_s2_va >= 0.5, "AI", "Nguoi"),
            "group_id": s2_va["group_id"],
            "source": s2_va["source"],
        }
    )
    val_s2_path = OUT_DIR / "val_tier1_baseline_v1_opspam_s2.parquet"
    val_s2_df.to_parquet(val_s2_path, index=False)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(s2_tr_text.to_numpy().reshape(-1, 1), y_tr)
    dum_ai_idx = list(dummy.classes_).index("AI")
    p_dum = dummy.predict_proba(s2_va_text.to_numpy().reshape(-1, 1))[:, dum_ai_idx]
    val_dum_df = val_s2_df.assign(p=p_dum, y_pred=np.where(p_dum >= 0.5, "AI", "Nguoi"))
    val_dum_path = OUT_DIR / "val_tier1_dummy_v1_opspam_s2.parquet"
    val_dum_df.to_parquet(val_dum_path, index=False)

    ev_oof_s2 = evaluate(oof_df, pos_label="AI", neg_label="Nguoi")
    ev_val_s2 = evaluate(val_s2_df, pos_label="AI", neg_label="Nguoi")
    ev_dum_s2 = evaluate(val_dum_df, pos_label="AI", neg_label="Nguoi")

    ci_s2_vs_dum = bootstrap_ci(
        val_s2_df, val_dum_df, metric="macro_f1", n_boot=2000, group_col="group_id", pos_label="AI", seed=SEED
    )
    ci_s2_single = bootstrap_ci(
        val_s2_df, metric="macro_f1", n_boot=2000, group_col="group_id", pos_label="AI", seed=SEED
    )
    ci_s2_fpr = bootstrap_ci(
        val_s2_df, metric="fpr_to_oan", n_boot=2000, group_col="group_id", pos_label="AI", seed=SEED
    )

    # 4b. Evaluate on v1_opspam ALL val (S2 + S1) and S1-OpSpam domain shift FPR
    p_op_all = full_pipe.predict_proba(op_va_text)[:, ai_idx]
    val_op_all_df = pd.DataFrame(
        {
            "review_id": op_va["review_id"],
            "y_true": op_va["y_t1"],
            "p": p_op_all,
            "y_pred": np.where(p_op_all >= 0.5, "AI", "Nguoi"),
            "group_id": op_va["group_id"],
            "source": op_va["source"],
            "entity": op_va["entity"],
            "polarity": op_va["polarity"],
            "y_t2": op_va["y_t2"],
        }
    )
    val_op_all_path = OUT_DIR / "val_tier1_baseline_v1_opspam_all.parquet"
    val_op_all_df.to_parquet(val_op_all_path, index=False)
    ev_val_op_all = evaluate(val_op_all_df, pos_label="AI", neg_label="Nguoi")

    s1_mask_va = val_op_all_df["source"] == "S1"
    s1_op_sub = val_op_all_df[s1_mask_va].reset_index(drop=True)
    # Stratified bootstrap on S1 OpSpam FPR (strata = entity x y_t2 x polarity)
    rng_s1 = np.random.default_rng(SEED)
    strata_s1 = make_strata_key(s1_op_sub, ("entity", "y_t2", "polarity"))
    s1_fpr_point = float((s1_op_sub["y_pred"] == "AI").mean())
    s1_fp_arr = (s1_op_sub["y_pred"] == "AI").to_numpy(dtype=float)
    s1_idx_groups = [np.flatnonzero(strata_s1 == st) for st in np.unique(strata_s1)]
    s1_boot_fpr = []
    for _ in range(2000):
        draw = np.concatenate([g[rng_s1.integers(0, len(g), len(g))] for g in s1_idx_groups])
        s1_boot_fpr.append(float(s1_fp_arr[draw].mean()))
    s1_fpr_ci = [float(np.quantile(s1_boot_fpr, 0.025)), float(np.quantile(s1_boot_fpr, 0.975))]

    # 4c. Evaluate T1 domain-shift FPR on v1_deception val (all Human across hotel/restaurant/doctor)
    p_dec_va = full_pipe.predict_proba(dec_va_text)[:, ai_idx]
    val_dec_df = pd.DataFrame(
        {
            "review_id": dec_va["review_id"],
            "y_true": "Nguoi",
            "p": p_dec_va,
            "y_pred": np.where(p_dec_va >= 0.5, "AI", "Nguoi"),
            "domain": dec_va["domain"],
            "entity": dec_va["entity"],
            "polarity": dec_va["polarity"],
            "writer_type": dec_va["writer_type"],
            "y_t2": dec_va["y_t2"],
            "opspam_overlap": dec_va["opspam_review_id"].notna(),
            "group_id": dec_va["group_id"],
        }
    )
    val_dec_path = OUT_DIR / "val_tier1_fpr_v1_deception.parquet"
    val_dec_df.to_parquet(val_dec_path, index=False)

    dec_fpr_point = float((val_dec_df["y_pred"] == "AI").mean())
    strata_dec = make_strata_key(val_dec_df, ("domain", "y_t2", "polarity"))
    dec_idx_groups = [np.flatnonzero(strata_dec == st) for st in np.unique(strata_dec)]
    dec_fp_arr = (val_dec_df["y_pred"] == "AI").to_numpy(dtype=float)
    rng_dec = np.random.default_rng(SEED)
    dec_boot_fpr = []
    for _ in range(2000):
        draw = np.concatenate([g[rng_dec.integers(0, len(g), len(g))] for g in dec_idx_groups])
        dec_boot_fpr.append(float(dec_fp_arr[draw].mean()))
    dec_fpr_ci = [float(np.quantile(dec_boot_fpr, 0.025)), float(np.quantile(dec_boot_fpr, 0.975))]

    dec_non_op = val_dec_df[~val_dec_df["opspam_overlap"]]
    dec_non_op_fpr = float((dec_non_op["y_pred"] == "AI").mean())

    # 5. Plot diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=140)
    cm_s2 = ev_val_s2["confusion_matrix"].to_numpy()
    ax0 = axes[0, 0]
    ax0.imshow(cm_s2, cmap="Blues")
    ax0.set_xticks([0, 1], ["Pred Nguoi", "Pred AI"])
    ax0.set_yticks([0, 1], ["True Nguoi", "True AI"])
    ax0.set_title(f"Confusion Matrix (v1-opspam S2 val, N={len(val_s2_df):,})")
    for i in range(2):
        for j in range(2):
            ax0.text(
                j, i, f"{cm_s2[i, j]:,}",
                ha="center", va="center",
                color="white" if cm_s2[i, j] > cm_s2.max() / 2 else "#0F172A",
                fontsize=11, fontweight="bold",
            )

    yt01_s2 = (s2_va["y_t1"] == "AI").astype(int).to_numpy()
    fpr_arr, tpr_arr, _ = roc_points(yt01_s2, p_s2_va)
    rec_arr, prec_arr, _ = pr_points(yt01_s2, p_s2_va)
    ax1 = axes[0, 1]
    ax1.plot(fpr_arr, tpr_arr, color="#1E40AF", lw=2, label=f"ROC (AUC={ev_val_s2['ROC-AUC']:.4f})")
    ax1.plot(rec_arr, prec_arr, color="#D97706", lw=2, label=f"PR (AP={ev_val_s2['PR-AUC']:.4f})")
    ax1.set_title("ROC & PR Curves (v1-opspam S2 val)")
    ax1.set_xlabel("FPR / Recall")
    ax1.set_ylabel("TPR / Precision")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left")

    cx, cy = _calibration_bins(yt01_s2, p_s2_va, n_bins=10)
    ax2 = axes[1, 0]
    ax2.plot([0, 1], [0, 1], "--", color="#94A3B8", label="Perfect")
    ax2.plot(cx, cy, "o-", color="#059669", lw=2, label=f"LR (ECE={ev_val_s2['ECE']:.4f})")
    ax2.set_title("Calibration 10-bin (v1-opspam S2 val)")
    ax2.set_xlabel("Mean predicted p(AI)")
    ax2.set_ylabel("Observed AI fraction")
    ax2.grid(alpha=0.25)
    ax2.legend()

    dom_map = _domain_fpr_breakdown(val_dec_df, "domain")
    fpr_labels = [
        "S2-OR val",
        "OpSpam S1 val",
        "Deception val",
        "Dec: hotel",
        "Dec: restaurant",
        "Dec: doctor",
    ]
    fpr_vals = [
        float(ev_val_s2["FPR_to_oan"]) * 100,
        s1_fpr_point * 100,
        dec_fpr_point * 100,
        dom_map["hotel"]["fpr"] * 100,
        dom_map["restaurant"]["fpr"] * 100,
        dom_map["doctor"]["fpr"] * 100,
    ]
    ax3 = axes[1, 1]
    bars = ax3.bar(
        fpr_labels, fpr_vals,
        color=["#059669", "#1E40AF", "#3B82F6", "#60A5FA", "#D97706", "#DC2626"],
    )
    ax3.axhline(1.0, color="#DC2626", ls="--", lw=1.3, label="KPI-04 Target (FPR <= 1.0%)")
    ax3.set_title("Domain-Shift FPR (Human -> AI) across S2 vs OpSpam vs Deception")
    ax3.set_ylabel("FPR (%)")
    ax3.tick_params(axis="x", rotation=20)
    for b, v in zip(bars, fpr_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend()

    plt.tight_layout()
    fig_path = OUT_DIR / "tier1_baseline_val_diagnostics.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    summary = {
        "v1_opspam": {
            "train_sha256": hashes_op["train"]["file_sha256"],
            "val_sha256": hashes_op["val"]["file_sha256"],
            "s2_train_rows": int(len(s2_tr)),
            "s2_val_rows": int(len(s2_va)),
            "s1_val_rows": int(len(s1_op_sub)),
            "oof_s2": {k: float(ev_oof_s2[k]) if isinstance(ev_oof_s2[k], (int, float, np.floating)) else ev_oof_s2[k]
                       for k in ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "Balanced Acc", "MCC", "Kappa", "ROC-AUC", "PR-AUC", "FPR_to_oan", "Brier", "ECE", "S_perf", "f1_tung_lop"]},
            "val_s2": {k: float(ev_val_s2[k]) if isinstance(ev_val_s2[k], (int, float, np.floating)) else ev_val_s2[k]
                       for k in ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "Balanced Acc", "MCC", "Kappa", "ROC-AUC", "PR-AUC", "FPR_to_oan", "Brier", "ECE", "S_perf", "f1_tung_lop", "tp_fp_fn_tn"]},
            "val_dummy_s2": {
                "Accuracy": float(ev_dum_s2["Accuracy"]),
                "Macro-F1": float(ev_dum_s2["Macro-F1"]),
                "FPR_to_oan": float(ev_dum_s2["FPR_to_oan"]),
            },
            "ci95_s2_macro_f1": ci_s2_single,
            "ci95_s2_fpr": ci_s2_fpr,
            "ci95_s2_vs_dummy": ci_s2_vs_dum,
            "val_all": {
                "n_rows": int(len(val_op_all_df)),
                "Macro-F1": float(ev_val_op_all["Macro-F1"]),
                "F1_AI": float(ev_val_op_all["f1_tung_lop"]["AI"]),
                "F1_Nguoi": float(ev_val_op_all["f1_tung_lop"]["Nguoi"]),
                "FPR_to_oan": float(ev_val_op_all["FPR_to_oan"]),
                "ROC-AUC": float(ev_val_op_all["ROC-AUC"]),
                "PR-AUC": float(ev_val_op_all["PR-AUC"]),
                "tp_fp_fn_tn": [int(x) for x in ev_val_op_all["tp_fp_fn_tn"]],
            },
            "s1_opspam_domain_shift_fpr": {
                "n": int(len(s1_op_sub)),
                "fp_ai": int((s1_op_sub["y_pred"] == "AI").sum()),
                "fpr": s1_fpr_point,
                "ci95_stratified": s1_fpr_ci,
                "by_polarity": _domain_fpr_breakdown(s1_op_sub, "polarity"),
                "by_y_t2": _domain_fpr_breakdown(s1_op_sub, "y_t2"),
            },
        },
        "v1_deception": {
            "val_sha256": hashes_dec["val"]["file_sha256"],
            "val_rows": int(len(val_dec_df)),
            "fp_ai": int((val_dec_df["y_pred"] == "AI").sum()),
            "fpr": dec_fpr_point,
            "ci95_stratified": dec_fpr_ci,
            "non_opspam_n": int(len(dec_non_op)),
            "non_opspam_fp_ai": int((dec_non_op["y_pred"] == "AI").sum()),
            "non_opspam_fpr": dec_non_op_fpr,
            "by_domain": dom_map,
            "by_writer_type": _domain_fpr_breakdown(val_dec_df, "writer_type"),
        },
        "checkpoint_sha256": ckpt_sha,
    }
    sum_path = OUT_DIR / "tier1_baseline_v1_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if write_log:
        hp = {"C": 1.0, "max_iter": 1000, "min_df": 2, "ngram_range": [1, 2], "preprocess": "normalize_text", "solver": "lbfgs", "sublinear_tf": True}
        log_run(
            run_id="T13_t1_tfidf_lr_oof_v1_opspam_s2",
            nguoi="Lam/Khanh",
            buoc="13",
            tang="T1",
            mo_hinh="TF-IDF(1-2gram,min_df=2)+LogReg(C=1.0,clean)",
            phien_ban_du_lieu="v1-opspam",
            hash_du_lieu=hashes_op["train"]["file_sha256"],
            sieu_tham_so=hp,
            tap_danh_gia="oof",
            macro_f1=ev_oof_s2["Macro-F1"],
            f1_tung_lop=ev_oof_s2["f1_tung_lop"],
            notebook=NB_PATH,
            checkpoint_sha256=ckpt_sha,
            ghi_chu=f"S2 train 5-fold OOF (N={len(s2_tr)}); F1_AI={ev_oof_s2['f1_tung_lop']['AI']:.4f}; FPR_S2={ev_oof_s2['FPR_to_oan']:.4f}; PR_AUC={ev_oof_s2['PR-AUC']:.4f}",
            duong_dan_artifact=f"{oof_path.relative_to(REPO_ROOT).as_posix()}; {sum_path.relative_to(REPO_ROOT).as_posix()}",
            seed=SEED,
            upsert=True,
        )
        log_run(
            run_id="T13_t1_tfidf_lr_val_v1_opspam_s2",
            nguoi="Lam/Khanh",
            buoc="13",
            tang="T1",
            mo_hinh="TF-IDF(1-2gram,min_df=2)+LogReg(C=1.0,clean)",
            phien_ban_du_lieu="v1-opspam",
            hash_du_lieu=hashes_op["val"]["file_sha256"],
            sieu_tham_so=hp,
            tap_danh_gia="val",
            macro_f1=ev_val_s2["Macro-F1"],
            f1_tung_lop=ev_val_s2["f1_tung_lop"],
            notebook=NB_PATH,
            checkpoint_sha256=ckpt_sha,
            ghi_chu=f"S2 val (N={len(s2_va)}); F1_AI={ev_val_s2['f1_tung_lop']['AI']:.4f}; FPR_S2={ev_val_s2['FPR_to_oan']:.4f}; dF1_vs_Dummy={ci_s2_vs_dum['diff']:+.4f}",
            duong_dan_artifact=f"{val_s2_path.relative_to(REPO_ROOT).as_posix()}; {fig_path.relative_to(REPO_ROOT).as_posix()}",
            seed=SEED,
            upsert=True,
        )
        log_run(
            run_id="T13_t1_tfidf_lr_val_v1_opspam_all",
            nguoi="Lam/Khanh",
            buoc="13",
            tang="T1",
            mo_hinh="TF-IDF(1-2gram,min_df=2)+LogReg(C=1.0,clean)",
            phien_ban_du_lieu="v1-opspam",
            hash_du_lieu=hashes_op["val"]["file_sha256"],
            sieu_tham_so=hp,
            tap_danh_gia="val",
            macro_f1=ev_val_op_all["Macro-F1"],
            f1_tung_lop=ev_val_op_all["f1_tung_lop"],
            notebook=NB_PATH,
            checkpoint_sha256=ckpt_sha,
            ghi_chu=f"OpSpam all val S2+S1 (N={len(val_op_all_df)}); S1_OpSpam_FPR={s1_fpr_point:.4f} ({int((s1_op_sub['y_pred']=='AI').sum())}/{len(s1_op_sub)}) CI95=[{s1_fpr_ci[0]:.4f},{s1_fpr_ci[1]:.4f}]",
            duong_dan_artifact=val_op_all_path.relative_to(REPO_ROOT).as_posix(),
            seed=SEED,
            upsert=True,
        )
        log_run(
            run_id="T13_t1_tfidf_lr_val_v1_deception_fpr",
            nguoi="Lam/Khanh",
            buoc="13",
            tang="T1",
            mo_hinh="TF-IDF(1-2gram,min_df=2)+LogReg(C=1.0,clean) [cross-domain FPR]",
            phien_ban_du_lieu="v1-deception",
            hash_du_lieu=hashes_dec["val"]["file_sha256"],
            sieu_tham_so=hp,
            tap_danh_gia="val",
            macro_f1=0.0,
            f1_tung_lop={"FPR_all_human": dec_fpr_point, "FPR_non_opspam": dec_non_op_fpr},
            notebook=NB_PATH,
            checkpoint_sha256=ckpt_sha,
            ghi_chu=f"Chi danh gia FPR lech linh vuc (100% Nguoi, N={len(val_dec_df)}): FP={int((val_dec_df['y_pred']=='AI').sum())}/{len(val_dec_df)} ({dec_fpr_point:.4f}); hotel={dom_map['hotel']['fpr']:.4f}, rest={dom_map['restaurant']['fpr']:.4f}, doc={dom_map['doctor']['fpr']:.4f}",
            duong_dan_artifact=val_dec_path.relative_to(REPO_ROOT).as_posix(),
            seed=SEED,
            upsert=True,
        )

    return summary


if __name__ == "__main__":
    res = run_task13_v1(write_log=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))
