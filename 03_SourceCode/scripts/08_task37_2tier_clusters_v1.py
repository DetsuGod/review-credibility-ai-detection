"""Task 37 (v1) — End-to-end 2-Tier Combined Pipeline Clusters (6 model families x D0-D3 x 5 seeds).

Evaluates 6 end-to-end 2-tier 3-class pipelines on v1_opspam val (N = 3,343:
3,024 AI_Generated + 160 Human_Fake + 159 Human_Authentic; NEVER opens test.parquet):
  C0_Baseline_LR_2Tier       : T1 TF-IDF+LR            + T2 TF-IDF+LR
  C1_ML_CalibSVC_2Tier       : T1 CalibLinearSVC       + T2 CalibLinearSVC
  C2_ML_HistGBDT_2Tier       : T1 HistGBDT (SVD128)    + T2 HistGBDT (SVD128)
  C3_DL_MLP_2Tier            : T1 MLP (128-64, SVD128) + T2 MLP (128-64, SVD128)
  C4_Transf_DeBERTa_2Tier    : T1 DeBERTa-v3 CE OOF    + T2 DeBERTa-v3 OOF
  C5_SOTA_DeBERTa_Qwen3B     : T1 DeBERTa-v3 CE OOF    + T2 Qwen2.5-3B rsLoRA OOF

Context mapping (respecting TIER1_FORBIDDEN_ENRICH_COLS):
  D0_Raw          : T1=D0_Raw,    T2=D0_Raw
  D1_E_Nhom       : T1=D1_E_Nhom, T2=D1_E_Nhom (6 clean continuous cols)
  D2_E_HQ         : T1=D0_Raw,    T2=D2_E_HQ   (3 OOF polarity cols)
  D3_E_Nhom_E_HQ  : T1=D1_E_Nhom, T2=D3_E_Nhom_E_HQ
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.config import load_config
from src.data.split import load_split
from src.enrich.features import CLUSTER_CONTINUOUS_COLS
from src.eval import evaluate, make_strata_key, paired_bootstrap_diff
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS
from src.serve.preprocess import preprocess_text_series

warnings.filterwarnings("ignore", category=UserWarning)

E_NHOM_COLS = list(CLUSTER_CONTINUOUS_COLS)
E_HQ_COLS = ["pol_prob_oof", "pol_conf_oof", "pol_entropy_oof"]
OOF_DIR = ENRICHED_DATA / "oof_inputs"
OUT_DIR = RESULTS / "b5_phan_tich_lam_giau" / "raw_vs_enriched"
LABELS_3C = ["Human_Authentic", "Human_Fake", "AI_Generated"]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 317


def _load_seeds() -> list[int]:
    cfg = load_config("seeds")
    vals = cfg.get("stability")
    return [int(x) for x in vals] if isinstance(vals, list) and len(vals) == 5 else [2026, 2027, 2028, 2029, 2030]


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def _load_oof_logit(path: Path, ref_ids: pd.Series) -> np.ndarray:
    df = pd.read_parquet(path)[["review_id", "p"]].drop_duplicates(subset=["review_id"])
    m = pd.DataFrame({"review_id": ref_ids.to_numpy()}).merge(df, on="review_id", how="left")
    if m["p"].isna().any():
        raise ValueError(f"Missing {int(m['p'].isna().sum())} ids in {path.name}")
    return _prob_to_logit(m["p"].to_numpy(dtype=float))


def _align_cols(base_df: pd.DataFrame, enrich_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    sub = enrich_df[["review_id"] + cols].drop_duplicates(subset=["review_id"])
    m = base_df[["review_id"]].merge(sub, on="review_id", how="left")
    arr = m[cols].to_numpy(dtype=float)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"NaN/Inf in aligned columns {cols}")
    return arr


def _macro_f1_3c_from_code(y_true_int: np.ndarray, y_pred_int: np.ndarray) -> float:
    return float(f1_score(y_true_int, y_pred_int, labels=[0, 1, 2], average="macro", zero_division=0))


def _combine_2tier(p_t1: np.ndarray, p_t2: np.ndarray, tau1: float = 0.50, tau2: float = 0.50) -> np.ndarray:
    """Return 3-class string predictions: AI_Generated if p_t1>=tau1 else Human_Fake if p_t2>=tau2 else Human_Authentic."""
    is_ai = p_t1 >= tau1
    is_fake = (~is_ai) & (p_t2 >= tau2)
    return np.where(is_ai, "AI_Generated", np.where(is_fake, "Human_Fake", "Human_Authentic"))


def _fit_t1_predict_3c(
    family: str,
    seed: int,
    X_tr_tfidf: sparse.csr_matrix,
    X_3c_tfidf: sparse.csr_matrix,
    X_tr_svd: np.ndarray,
    X_3c_svd: np.ndarray,
    oof_t1_tr: np.ndarray,
    oof_t1_3c: np.ndarray,
    E_tr: np.ndarray | None,
    E_3c: np.ndarray | None,
    y_tr_bin: np.ndarray,
) -> np.ndarray:
    if E_tr is not None and E_3c is not None:
        sc = StandardScaler()
        E_tr_s = sc.fit_transform(E_tr)
        E_3c_s = sc.transform(E_3c)
    else:
        E_tr_s, E_3c_s = None, None

    if family == "C0_Baseline_LR":
        X_tr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(E_tr_s)], format="csr") if E_tr_s is not None else X_tr_tfidf
        X_va = sparse.hstack([X_3c_tfidf, sparse.csr_matrix(E_3c_s)], format="csr") if E_3c_s is not None else X_3c_tfidf
        return LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs", random_state=seed).fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    if family == "C1_ML_CalibSVC":
        X_tr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(0.05 * E_tr_s)], format="csr") if E_tr_s is not None else X_tr_tfidf
        X_va = sparse.hstack([X_3c_tfidf, sparse.csr_matrix(0.05 * E_3c_s)], format="csr") if E_3c_s is not None else X_3c_tfidf
        clf = CalibratedClassifierCV(LinearSVC(C=1.0, random_state=seed, max_iter=3000), cv=3, method="sigmoid")
        return clf.fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    if family == "C2_ML_HistGBDT":
        X_tr = np.ascontiguousarray(np.hstack([X_tr_svd, E_tr]) if E_tr is not None else X_tr_svd, dtype=np.float32)
        X_va = np.ascontiguousarray(np.hstack([X_3c_svd, E_3c]) if E_3c is not None else X_3c_svd, dtype=np.float32)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=seed)
        return clf.fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    if family == "C3_DL_MLP":
        sc_all = StandardScaler()
        X_tr = sc_all.fit_transform(np.hstack([X_tr_svd, E_tr]) if E_tr is not None else X_tr_svd)
        X_va = sc_all.transform(np.hstack([X_3c_svd, E_3c]) if E_3c is not None else X_3c_svd)
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3, batch_size=64, learning_rate_init=1e-3, max_iter=120, early_stopping=True, validation_fraction=0.15, n_iter_no_change=10, random_state=seed)
        return clf.fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    # C4 & C5 both use DeBERTa-v3 CE OOF at Tier 1
    X_tr = np.column_stack([oof_t1_tr, E_tr_s]) if E_tr_s is not None else oof_t1_tr.reshape(-1, 1)
    X_va = np.column_stack([oof_t1_3c, E_3c_s]) if E_3c_s is not None else oof_t1_3c.reshape(-1, 1)
    return LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs", random_state=seed).fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]


def _fit_t2_predict_3c(
    family: str,
    seed: int,
    X_tr_tfidf: sparse.csr_matrix,
    X_3c_tfidf: sparse.csr_matrix,
    X_tr_svd: np.ndarray,
    X_3c_svd: np.ndarray,
    s1_mask_3c: np.ndarray,
    oof_t2_deb_tr: np.ndarray,
    oof_t2_deb_s1: np.ndarray,
    oof_t2_qwen_tr: np.ndarray,
    oof_t2_qwen_s1: np.ndarray,
    p_fallback_3c: np.ndarray,
    E_tr: np.ndarray | None,
    E_3c: np.ndarray | None,
    y_tr_bin: np.ndarray,
) -> np.ndarray:
    if E_tr is not None and E_3c is not None:
        sc = StandardScaler()
        E_tr_s = sc.fit_transform(E_tr)
        E_3c_s = sc.transform(E_3c)
    else:
        E_tr_s, E_3c_s = None, None

    if family == "C0_Baseline_LR":
        X_tr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(E_tr_s)], format="csr") if E_tr_s is not None else X_tr_tfidf
        X_va = sparse.hstack([X_3c_tfidf, sparse.csr_matrix(E_3c_s)], format="csr") if E_3c_s is not None else X_3c_tfidf
        return LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs", random_state=seed).fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    if family == "C1_ML_CalibSVC":
        X_tr = sparse.hstack([X_tr_tfidf, sparse.csr_matrix(0.05 * E_tr_s)], format="csr") if E_tr_s is not None else X_tr_tfidf
        X_va = sparse.hstack([X_3c_tfidf, sparse.csr_matrix(0.05 * E_3c_s)], format="csr") if E_3c_s is not None else X_3c_tfidf
        clf = CalibratedClassifierCV(LinearSVC(C=1.0, random_state=seed, max_iter=3000), cv=3, method="sigmoid")
        return clf.fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    if family == "C2_ML_HistGBDT":
        X_tr = np.ascontiguousarray(np.hstack([X_tr_svd, E_tr]) if E_tr is not None else X_tr_svd, dtype=np.float32)
        X_va = np.ascontiguousarray(np.hstack([X_3c_svd, E_3c]) if E_3c is not None else X_3c_svd, dtype=np.float32)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=seed)
        return clf.fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    if family == "C3_DL_MLP":
        sc_all = StandardScaler()
        X_tr = sc_all.fit_transform(np.hstack([X_tr_svd, E_tr]) if E_tr is not None else X_tr_svd)
        X_va = sc_all.transform(np.hstack([X_3c_svd, E_3c]) if E_3c is not None else X_3c_svd)
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3, batch_size=64, learning_rate_init=1e-3, max_iter=120, early_stopping=True, validation_fraction=0.15, n_iter_no_change=10, random_state=seed)
        return clf.fit(X_tr, y_tr_bin).predict_proba(X_va)[:, 1]

    # C4 (DeBERTa T2 OOF) & C5 (Qwen2.5-3B T2 OOF): exact predictions on all 319 S1 rows;
    # for the tiny (~0.7%-2%) leaked S2 AI rows, route with T2 fallback so 3-class penalty is counted honestly.
    logit_tr = oof_t2_deb_tr if family == "C4_Transf_DeBERTa" else oof_t2_qwen_tr
    logit_s1 = oof_t2_deb_s1 if family == "C4_Transf_DeBERTa" else oof_t2_qwen_s1
    X_tr = np.column_stack([logit_tr, E_tr_s]) if E_tr_s is not None else logit_tr.reshape(-1, 1)
    E_s1_s = E_3c_s[s1_mask_3c] if E_3c_s is not None else None
    X_s1 = np.column_stack([logit_s1, E_s1_s]) if E_s1_s is not None else logit_s1.reshape(-1, 1)
    p_s1 = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs", random_state=seed).fit(X_tr, y_tr_bin).predict_proba(X_s1)[:, 1]
    p_out = p_fallback_3c.copy()
    p_out[s1_mask_3c] = p_s1
    return p_out


def _plot_2tier(df: pd.DataFrame, out_path: Path) -> None:
    ctxs = ["D0_Raw", "D1_E_Nhom", "D2_E_HQ", "D3_E_Nhom_E_HQ"]
    colors = {"D0_Raw": "#4C78A8", "D1_E_Nhom": "#F58518", "D2_E_HQ": "#54A24B", "D3_E_Nhom_E_HQ": "#E45756"}
    labels_ctx = {"D0_Raw": "D0 Raw", "D1_E_Nhom": "D1 +E_Nhóm", "D2_E_HQ": "D2 +E_HQ", "D3_E_Nhom_E_HQ": "D3 +E_Nhóm+E_HQ"}
    clusters = [
        ("C0_Baseline_LR", "C0: Baseline\nLR + LR"),
        ("C1_ML_CalibSVC", "C1: ML Linear\nSVC + SVC"),
        ("C2_ML_HistGBDT", "C2: ML GBDT\nGBDT + GBDT"),
        ("C3_DL_MLP", "C3: DL\nMLP + MLP"),
        ("C4_Transf_DeBERTa", "C4: Transformer\nDeBERTa + DeBERTa"),
        ("C5_SOTA_DeBERTa_Qwen3B", "C5: SOTA #1\nDeBERTa + Qwen3B"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160)
    x = np.arange(len(clusters))
    w = 0.19
    for i, ctx in enumerate(ctxs):
        f1s, f1_errs, fprs, sigs = [], [], [], []
        for ck, _ in clusters:
            r = df[(df["cluster_key"] == ck) & (df["context"] == ctx)].iloc[0]
            f1s.append(r["Macro_F1_3c_mean"])
            f1_errs.append(r["Macro_F1_3c_std"])
            fprs.append(r["FPR_to_oan_mean"] * 100.0)
            sigs.append(bool(r["Sig_gt_0"]))
        off = (i - 1.5) * w
        bars = ax1.bar(x + off, f1s, width=w * 0.92, yerr=f1_errs, capsize=2.5, color=colors[ctx], label=labels_ctx[ctx], edgecolor="#222", linewidth=0.5)
        for b, sg in zip(bars, sigs):
            if sg:
                ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.008, "*", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#B22222")
        ax2.bar(x + off, fprs, width=w * 0.92, color=colors[ctx], label=labels_ctx[ctx], edgecolor="#222", linewidth=0.5)

    ax1.axhline(0.85, color="#1B5E20", linestyle="--", linewidth=1.1, label="KPI-01 (>=0.85)")
    ax1.set_title("Pipeline 2 tầng kết hợp (3 lớp, N=3.343) — Macro-F1 (5 seed)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in clusters], fontsize=8.5)
    ax1.set_ylabel("Macro-F1 (3 lớp, mean ± std)")
    ax1.set_ylim(0.55, 1.00)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8, loc="lower right")

    ax2.axhline(10.0, color="#B22222", linestyle="--", linewidth=1.2, label="KPI-03 (FPR <= 10%)")
    ax2.set_title("Pipeline 2 tầng kết hợp — Tỷ lệ tố oan FPR (%)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in clusters], fontsize=8.5)
    ax2.set_ylabel("FPR tố oan (%) — Thấp hơn tốt hơn")
    ax2.set_ylim(0, 35)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("Task 37 (v1) — 6 Cụm Pipeline 2 tầng kết hợp × 4 Ngữ cảnh (D0–D3) × 5 seed (2026–2030)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = _load_seeds()

    op_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    op_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)

    t1_tr = op_tr[op_tr["source"] == "S2"].copy().reset_index(drop=True)
    t2_tr = op_tr[op_tr["source"] == "S1"].copy().reset_index(drop=True)
    val_3c = op_va[op_va["y_3lop"].notna()].copy().sort_values("review_id").reset_index(drop=True)
    s1_mask_3c = (val_3c["source"] == "S1").to_numpy()

    print(f"=== Task 37 End-to-End 2-Tier Clusters (N_val_3c={len(val_3c)}, S1={int(s1_mask_3c.sum())}, S2_AI={int((~s1_mask_3c).sum())}) ===", flush=True)

    # Preprocess texts
    t1_tr_txt = preprocess_text_series(t1_tr["text"])
    t2_tr_txt = preprocess_text_series(t2_tr["text"])
    va_3c_txt = preprocess_text_series(val_3c["text"])

    y_t1_tr_bin = (t1_tr["y_t1"].to_numpy() == "AI").astype(int)
    y_t2_tr_bin = (t2_tr["y_t2"].to_numpy() == "Gia").astype(int)
    y_3c_true = val_3c["y_3lop"].to_numpy()
    label_to_int = {lab: i for i, lab in enumerate(LABELS_3C)}
    y_3c_int = np.array([label_to_int[v] for v in y_3c_true], dtype=int)
    strata_3c = make_strata_key(val_3c, ["source", "y_3lop", "polarity"])

    # Fit T1 & T2 TF-IDF + SVD(128) strictly on their respective trains
    vec_t1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    X_t1_tr_tfidf = vec_t1.fit_transform(t1_tr_txt)
    X_t1_3c_tfidf = vec_t1.transform(va_3c_txt)
    svd_t1 = TruncatedSVD(n_components=128, random_state=317)
    X_t1_tr_svd = svd_t1.fit_transform(X_t1_tr_tfidf)
    X_t1_3c_svd = svd_t1.transform(X_t1_3c_tfidf)

    vec_t2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    X_t2_tr_tfidf = vec_t2.fit_transform(t2_tr_txt)
    X_t2_3c_tfidf = vec_t2.transform(va_3c_txt)
    svd_t2 = TruncatedSVD(n_components=128, random_state=317)
    X_t2_tr_svd = svd_t2.fit_transform(X_t2_tr_tfidf)
    X_t2_3c_svd = svd_t2.transform(X_t2_3c_tfidf)

    # Fallback T2 model on raw text for routing the ~1-2% leaked S2 AI rows in C4/C5
    fb_t2 = LogisticRegression(C=2.0, max_iter=1000, random_state=317).fit(X_t2_tr_tfidf, y_t2_tr_bin)
    p_fallback_3c = fb_t2.predict_proba(X_t2_3c_tfidf)[:, 1]

    # Load aligned OOF/Val logits
    oof_t1_tr = _load_oof_logit(OOF_DIR / "oof_t1_deberta_v3_ce.parquet", t1_tr["review_id"])
    oof_t1_3c = _load_oof_logit(OOF_DIR / "val_t1_deberta_v3_ce_all.parquet", val_3c["review_id"])
    oof_t2_deb_tr = _load_oof_logit(OOF_DIR / "oof_t2_deberta_v3_opspam.parquet", t2_tr["review_id"])
    oof_t2_deb_s1 = _load_oof_logit(OOF_DIR / "val_t2_deberta_v3_opspam.parquet", val_3c.loc[s1_mask_3c, "review_id"])
    oof_t2_qwen_tr = _load_oof_logit(OOF_DIR / "oof_t2_qwen3b_opspam.parquet", t2_tr["review_id"])
    oof_t2_qwen_s1 = _load_oof_logit(OOF_DIR / "val_t2_qwen3b_opspam.parquet", val_3c.loc[s1_mask_3c, "review_id"])

    # Load E_Nhom (6 clean cols) & E_HQ (T2 polarity OOF)
    e_nhom_all = pd.read_parquet(ENRICHED_DATA / "e_nhom.parquet")
    e_hq_all = pd.read_parquet(ENRICHED_DATA / "e_hq.parquet")

    en_t1_tr = _align_cols(t1_tr, e_nhom_all[(e_nhom_all["pham_vi"] == "T1_S2_v1_opspam") & (e_nhom_all["split"] == "train")], E_NHOM_COLS)
    en_t2_tr = _align_cols(t2_tr, e_nhom_all[(e_nhom_all["pham_vi"] == "T2_v1_opspam") & (e_nhom_all["split"] == "train")], E_NHOM_COLS)
    # On val_3c, S2 rows take T1_S2_v1_opspam val E_Nhom and S1 rows take T2_v1_opspam val E_Nhom
    en_val_merged = pd.concat([
        e_nhom_all[(e_nhom_all["pham_vi"] == "T1_S2_v1_opspam") & (e_nhom_all["split"] == "val")],
        e_nhom_all[(e_nhom_all["pham_vi"] == "T2_v1_opspam") & (e_nhom_all["split"] == "val")],
    ], ignore_index=True)
    en_3c = _align_cols(val_3c, en_val_merged, E_NHOM_COLS)

    hq_t2_tr = _align_cols(t2_tr, e_hq_all[(e_hq_all["pham_vi"] == "T2_v1_opspam") & (e_hq_all["split"] == "train")], E_HQ_COLS)
    # Fit polarity regressor on T2 train (identical to Task 30) to score S2 leaked rows for E_HQ, keeping exact Task 30 E_HQ on S1!
    pol_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
    X_pol_tr = pol_vec.fit_transform(t2_tr_txt)
    y_pol_tr = (t2_tr["polarity"].astype(str).str.lower() == "pos").astype(int).to_numpy()
    pol_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=317).fit(X_pol_tr, y_pol_tr)
    p_pol_3c = np.clip(pol_clf.predict_proba(pol_vec.transform(va_3c_txt))[:, 1], 1e-6, 1.0 - 1e-6)
    hq_3c = np.column_stack([p_pol_3c, np.abs(p_pol_3c - 0.5) * 2.0, -(p_pol_3c * np.log(p_pol_3c) + (1.0 - p_pol_3c) * np.log(1.0 - p_pol_3c))])
    hq_s1_exact = _align_cols(val_3c.loc[s1_mask_3c], e_hq_all[(e_hq_all["pham_vi"] == "T2_v1_opspam") & (e_hq_all["split"] == "val")], E_HQ_COLS)
    hq_3c[s1_mask_3c] = hq_s1_exact

    ctx_specs = {
        "D0_Raw": (None, None, None, None),
        "D1_E_Nhom": (en_t1_tr, en_3c, en_t2_tr, en_3c),
        "D2_E_HQ": (None, None, hq_t2_tr, hq_3c),
        "D3_E_Nhom_E_HQ": (en_t1_tr, en_3c, np.hstack([en_t2_tr, hq_t2_tr]), np.hstack([en_3c, hq_3c])),
    }

    clusters = [
        ("C0_Baseline_LR", "C0: Baseline 2-Tier (LR + LR)"),
        ("C1_ML_CalibSVC", "C1: ML Linear 2-Tier (CalibSVC + CalibSVC)"),
        ("C2_ML_HistGBDT", "C2: ML GBDT 2-Tier (HistGBDT + HistGBDT)"),
        ("C3_DL_MLP", "C3: DL 2-Tier (MLP + MLP)"),
        ("C4_Transf_DeBERTa", "C4: Transformer 2-Tier (DeBERTa-CE + DeBERTa)"),
        ("C5_SOTA_DeBERTa_Qwen3B", "C5: SOTA #1 2-Tier (DeBERTa-CE + Qwen2.5-3B)"),
    ]

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for c_key, c_label in clusters:
        t_c0 = time.perf_counter()
        d0_ens_pred_int: np.ndarray | None = None
        # Cache T1 D0 and D1 predictions per seed so we don't refit T1 unnecessarily for D2/D3
        t1_cache: dict[tuple[bool, int], np.ndarray] = {}

        for ctx_name, (E1_tr, E1_3c, E2_tr, E2_3c) in ctx_specs.items():
            use_e1 = E1_tr is not None
            seed_recs: list[dict[str, float]] = []
            p1_list, p2_list = [], []

            for s in seeds:
                if (use_e1, s) not in t1_cache:
                    t1_cache[(use_e1, s)] = _fit_t1_predict_3c(
                        c_key, s, X_t1_tr_tfidf, X_t1_3c_tfidf, X_t1_tr_svd, X_t1_3c_svd,
                        oof_t1_tr, oof_t1_3c, E1_tr, E1_3c, y_t1_tr_bin
                    )
                p1 = t1_cache[(use_e1, s)]
                p2 = _fit_t2_predict_3c(
                    c_key, s, X_t2_tr_tfidf, X_t2_3c_tfidf, X_t2_tr_svd, X_t2_3c_svd,
                    s1_mask_3c, oof_t2_deb_tr, oof_t2_deb_s1, oof_t2_qwen_tr, oof_t2_qwen_s1,
                    p_fallback_3c, E2_tr, E2_3c, y_t2_tr_bin
                )
                p1_list.append(p1)
                p2_list.append(p2)
                yp = _combine_2tier(p1, p2, 0.50, 0.50)
                pred_df = pd.DataFrame({"review_id": val_3c["review_id"].to_numpy(), "y_true": y_3c_true, "y_pred": yp})
                ev = evaluate(pred_df, authentic_label="Human_Authentic")
                fake_m = y_3c_true == "Human_Fake"
                auth_m = y_3c_true == "Human_Authentic"
                rec_fake = float((yp[fake_m] == "Human_Fake").mean())
                fpr = float(np.isin(yp[auth_m], ["Human_Fake", "AI_Generated"]).mean())
                rec = {
                    "cluster_key": c_key,
                    "cluster_label": c_label,
                    "context": ctx_name,
                    "seed": s,
                    "Macro_F1_3c": float(ev["Macro-F1"]),
                    "F1_Authentic": float(ev["f1_tung_lop"]["Human_Authentic"]),
                    "F1_Fake": float(ev["f1_tung_lop"]["Human_Fake"]),
                    "F1_AI": float(ev["f1_tung_lop"]["AI_Generated"]),
                    "Recall_Fake": rec_fake,
                    "FPR_to_oan": fpr,
                    "Accuracy": float(ev["Accuracy"]),
                }
                per_seed_rows.append(rec)
                seed_recs.append(rec)

            # 5-seed ensemble 3-class prediction
            yp_ens = _combine_2tier(np.mean(p1_list, axis=0), np.mean(p2_list, axis=0), 0.50, 0.50)
            yp_ens_int = np.array([label_to_int[v] for v in yp_ens], dtype=int)
            ens_f1 = _macro_f1_3c_from_code(y_3c_int, yp_ens_int)
            if ctx_name == "D0_Raw":
                d0_ens_pred_int = yp_ens_int
                delta_5s, delta_ens, ci_lo, ci_hi, sig = 0.0, 0.0, 0.0, 0.0, False
            else:
                d0_f1s = [r["Macro_F1_3c"] for r in per_seed_rows if r["cluster_key"] == c_key and r["context"] == "D0_Raw"]
                delta_5s = float(np.mean([r["Macro_F1_3c"] for r in seed_recs]) - np.mean(d0_f1s))
                boot = paired_bootstrap_diff(
                    y_3c_int, yp_ens_int, d0_ens_pred_int,
                    metric=_macro_f1_3c_from_code, n_boot=BOOTSTRAP_B, strata=strata_3c, seed=BOOTSTRAP_SEED
                )
                delta_ens, ci_lo, ci_hi = float(boot["diff"]), float(boot["ci_low"]), float(boot["ci_high"])
                sig = bool(ci_lo > 0.0)

            f1s = [r["Macro_F1_3c"] for r in seed_recs]
            fprs = [r["FPR_to_oan"] for r in seed_recs]
            recs = [r["Recall_Fake"] for r in seed_recs]
            summary_rows.append({
                "cluster_key": c_key,
                "cluster_label": c_label,
                "context": ctx_name,
                "Macro_F1_3c_mean": float(np.mean(f1s)),
                "Macro_F1_3c_std": float(np.std(f1s, ddof=1)),
                "Ens_Macro_F1_3c": ens_f1,
                "F1_Authentic_mean": float(np.mean([r["F1_Authentic"] for r in seed_recs])),
                "F1_Fake_mean": float(np.mean([r["F1_Fake"] for r in seed_recs])),
                "F1_AI_mean": float(np.mean([r["F1_AI"] for r in seed_recs])),
                "Recall_Fake_mean": float(np.mean(recs)),
                "FPR_to_oan_mean": float(np.mean(fprs)),
                "FPR_to_oan_std": float(np.std(fprs, ddof=1)),
                "Pass_KPI01_02_03": bool(np.mean(f1s) >= 0.85 and np.mean(recs) >= 0.80 and np.mean(fprs) <= 0.10),
                "Delta_vs_D0_5seed": delta_5s,
                "Delta_vs_D0_ens": delta_ens,
                "CI95_low": ci_lo,
                "CI95_high": ci_hi,
                "Sig_gt_0": sig,
            })

        dt = time.perf_counter() - t_c0
        sub = [r for r in summary_rows if r["cluster_key"] == c_key]
        brief = " | ".join(
            f"{r['context']}={r['Macro_F1_3c_mean']:.4f} (FPR={r['FPR_to_oan_mean']:.1%}" + (f", d={r['Delta_vs_D0_5seed']:+.4f}, sig={r['Sig_gt_0']})" if r["context"] != "D0_Raw" else ")")
            for r in sub
        )
        print(f"  [{c_key:22s}] ({dt:5.1f}s) {brief}", flush=True)

    ps_df = pd.DataFrame(per_seed_rows)
    sm_df = pd.DataFrame(summary_rows)
    ps_df.to_csv(OUT_DIR / "t37_v1_2tier_clusters_per_seed.csv", index=False)
    sm_df.to_csv(OUT_DIR / "t37_v1_2tier_clusters_summary.csv", index=False)
    _plot_2tier(sm_df, OUT_DIR / "t37_v1_2tier_clusters_chart.png")

    eligible = sm_df[(sm_df["context"] == "D0_Raw") | (sm_df["Sig_gt_0"])]
    best = eligible.sort_values(["Macro_F1_3c_mean", "Ens_Macro_F1_3c"], ascending=False).iloc[0]
    print(f"\n=== DONE 2-Tier Clusters in {time.perf_counter()-t0:.1f}s ({len(ps_df)} runs) ===", flush=True)
    print(
        f"  WINNER 2-TIER CLUSTER: {best['cluster_label']} + {best['context']} | "
        f"Macro-F1(3c)={best['Macro_F1_3c_mean']:.4f}±{best['Macro_F1_3c_std']:.4f} | "
        f"Recall_Fake={best['Recall_Fake_mean']:.2%} | FPR={best['FPR_to_oan_mean']:.2%} | "
        f"Pass_KPI01_02_03={best['Pass_KPI01_02_03']} | Sig_enriched={int(sm_df['Sig_gt_0'].sum())}/18",
        flush=True,
    )


if __name__ == "__main__":
    main()
