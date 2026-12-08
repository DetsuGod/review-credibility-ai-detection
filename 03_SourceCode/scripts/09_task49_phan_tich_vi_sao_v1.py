"""Task 49 (v1) — Mechanism Analysis ("Why & Where"): Hypothesis verification, 6-cell polarity x length
decomposition, fixed vs broken case examples, component ablation, permutation importance & AccTEMPO plane.

Strictly uses ONLY train/val splits of v1_opspam and v1_deception (NEVER opens test.parquet).
Outputs to: 06_Results/h1_nang_cao/phan_tich_vi_sao/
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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.data.split import load_split
from src.enrich.features import CLUSTER_CONTINUOUS_COLS
from src.eval import evaluate
from src.paths import ENRICHED_DATA, PROCESSED_DATA, RESULTS
from src.serve.preprocess import preprocess_text_series

warnings.filterwarnings("ignore", category=UserWarning)

E_NHOM_COLS = list(CLUSTER_CONTINUOUS_COLS)
E_LEN_COLS = ["len_log", "iqr_len_flag"]
E_CLUSTER_ONLY_COLS = ["km_dist", "gmm_maxprob", "if_score", "lof_score"]
E_HQ_COLS = ["pol_prob_oof", "pol_conf_oof", "pol_entropy_oof"]
OOF_DIR = ENRICHED_DATA / "oof_inputs"
OUT_DIR = RESULTS / "h1_nang_cao" / "phan_tich_vi_sao"
SEED = 317


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _load_oof_logit(path: Path, ref_ids: pd.Series) -> np.ndarray:
    df = pd.read_parquet(path)[["review_id", "p"]].drop_duplicates(subset=["review_id"])
    m = pd.DataFrame({"review_id": ref_ids.to_numpy()}).merge(df, on="review_id", how="left")
    if m["p"].isna().any():
        raise ValueError(f"Missing ids in {path.name}")
    return _prob_to_logit(m["p"].to_numpy(dtype=float))


def _align_cols(base_df: pd.DataFrame, enrich_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    sub = enrich_df[["review_id"] + cols].drop_duplicates(subset=["review_id"])
    m = base_df[["review_id"]].merge(sub, on="review_id", how="left")
    return m[cols].to_numpy(dtype=float)


def _length_tertiles(train_texts: pd.Series, val_texts: pd.Series) -> tuple[np.ndarray, list[float]]:
    tr_len = train_texts.str.len().to_numpy(dtype=float)
    q1, q2 = np.quantile(tr_len, [1.0 / 3.0, 2.0 / 3.0])
    va_len = val_texts.str.len().to_numpy(dtype=float)
    bins = np.where(va_len <= q1, "ngan", np.where(va_len <= q2, "trung_binh", "dai"))
    return bins, [float(q1), float(q2)]


def _slice_delta_table(
    val_df: pd.DataFrame,
    y_true_bin: np.ndarray,
    p_base: np.ndarray,
    p_enr: np.ndarray,
    slice_keys: np.ndarray,
    scope: str,
    model_name: str,
    compare_name: str,
) -> list[dict[str, Any]]:
    rows = []
    yp0 = (p_base >= 0.5).astype(int)
    yp1 = (p_enr >= 0.5).astype(int)
    for sk in sorted(np.unique(slice_keys)):
        m = slice_keys == sk
        yt = y_true_bin[m]
        a0, a1 = yp0[m], yp1[m]
        f0 = float(f1_score(yt, a0, labels=[0, 1], average="macro", zero_division=0))
        f1 = float(f1_score(yt, a1, labels=[0, 1], average="macro", zero_division=0))
        neg_m = yt == 0
        fpr0 = float((a0[neg_m] == 1).mean()) if neg_m.any() else np.nan
        fpr1 = float((a1[neg_m] == 1).mean()) if neg_m.any() else np.nan
        fixed = int(((a0 != yt) & (a1 == yt)).sum())
        broken = int(((a0 == yt) & (a1 != yt)).sum())
        rows.append({
            "scope": scope,
            "model": model_name,
            "comparison": compare_name,
            "slice": str(sk),
            "n": int(m.sum()),
            "F1_D0": round(f0, 5),
            "F1_Enriched": round(f1, 5),
            "Delta_F1": round(f1 - f0, 5),
            "FPR_D0": round(fpr0, 5) if not np.isnan(fpr0) else np.nan,
            "FPR_Enriched": round(fpr1, 5) if not np.isnan(fpr1) else np.nan,
            "Delta_FPR": round(fpr1 - fpr0, 5) if not np.isnan(fpr0) else np.nan,
            "n_fixed": fixed,
            "n_broken": broken,
            "net_gain_cases": fixed - broken,
        })
    return rows


def _extract_examples(
    val_df: pd.DataFrame,
    texts: pd.Series,
    y_true_str: np.ndarray,
    y_true_bin: np.ndarray,
    p_base: np.ndarray,
    p_enr: np.ndarray,
    slice_keys: np.ndarray,
    scope: str,
    model_name: str,
    compare_name: str,
    k: int = 4,
) -> list[dict[str, Any]]:
    yp0 = (p_base >= 0.5).astype(int)
    yp1 = (p_enr >= 0.5).astype(int)
    out = []
    for case_type, mask in [
        ("fixed", (yp0 != y_true_bin) & (yp1 == y_true_bin)),
        ("broken", (yp0 == y_true_bin) & (yp1 != y_true_bin)),
    ]:
        idxs = np.where(mask)[0]
        # Sort by largest probability shift |p_enr - p_base|
        order = idxs[np.argsort(-np.abs(p_enr[idxs] - p_base[idxs]))][:k]
        for idx in order:
            snippet = str(texts.iloc[idx]).replace("\n", " ").strip()
            if len(snippet) > 180:
                snippet = snippet[:177] + "..."
            out.append({
                "scope": scope,
                "model": model_name,
                "comparison": compare_name,
                "case_type": case_type,
                "review_id": str(val_df["review_id"].iloc[idx]),
                "slice": str(slice_keys[idx]),
                "y_true": str(y_true_str[idx]),
                "p_D0": round(float(p_base[idx]), 4),
                "p_Enriched": round(float(p_enr[idx]), 4),
                "char_len": int(len(str(texts.iloc[idx]))),
                "text_snippet": snippet,
            })
    return out


def _plot_task49(ablation_df: pd.DataFrame, slice_df: pd.DataFrame, perm_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), dpi=170)

    # Panel A: Tier-1 Component Ablation (M2 HistGBDT vs M4 DeBERTa-CE)
    ax = axes[0]
    t1_ab = ablation_df[ablation_df["scope"] == "T1_S2_v1_opspam"]
    variants = ["D0_Raw", "E_Nhom_cluster_only", "E_Nhom_len_only", "D1_E_Nhom_full"]
    v_labels = ["D0 Raw", "+4 cột cụm\n(bỏ độ dài)", "+2 cột độ dài\n(len_log/iqr)", "+6 cột đầy đủ\n(D1 E_Nhóm)"]
    x = np.arange(len(variants))
    w = 0.36
    m2_d = [float(t1_ab[(t1_ab["model"] == "M2_HistGBDT_SVD") & (t1_ab["variant"] == v)]["Delta_F1"].iloc[0]) for v in variants]
    m4_d = [float(t1_ab[(t1_ab["model"] == "M4_DeBERTa_CE_OOF") & (t1_ab["variant"] == v)]["Delta_F1"].iloc[0]) for v in variants]
    b1 = ax.bar(x - w / 2, m2_d, width=w, color="#F58518", edgecolor="#222", linewidth=0.6, label="M2 HistGBDT (SVD128)")
    b2 = ax.bar(x + w / 2, m4_d, width=w, color="#2B83BA", edgecolor="#222", linewidth=0.6, label="M4 DeBERTa-v3 CE OOF")
    ax.axhline(0.0, color="#222", linewidth=0.9)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (0.0005 if h >= 0 else -0.0011), f"{h:+.4f}",
                    ha="center", va="bottom" if h >= 0 else "top", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels, fontsize=8.2)
    ax.set_ylabel("Δ Macro-F1 so với D0 Raw")
    ax.set_title("A. Ablation cơ chế E_Nhóm (Tầng 1 S2)", fontsize=10.8, fontweight="bold")
    ax.set_ylim(-0.006, 0.011)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: 6-cell polarity x length Δ F1 on T2 v1_opspam (M5 Qwen3B D3 vs D0) & T2 Deception
    ax = axes[1]
    cells = ["neg|ngan", "neg|trung_binh", "neg|dai", "pos|ngan", "pos|trung_binh", "pos|dai"]
    op_sl = slice_df[(slice_df["scope"] == "T2_v1_opspam") & (slice_df["model"] == "M5_Qwen3B_OOF")]
    dec_sl = slice_df[(slice_df["scope"] == "T2_v1_deception") & (slice_df["model"] == "M5_Qwen3B_OOF")]
    x2 = np.arange(len(cells))
    v_op = [float(op_sl[op_sl["slice"] == c]["Delta_F1"].iloc[0]) if (op_sl["slice"] == c).any() else 0.0 for c in cells]
    v_dec = [float(dec_sl[dec_sl["slice"] == c]["Delta_F1"].iloc[0]) if (dec_sl["slice"] == c).any() else 0.0 for c in cells]
    ax.bar(x2 - 0.18, v_op, width=0.35, color="#1B7837", edgecolor="#222", linewidth=0.5, label="OpSpam (Qwen3B D3−D0)")
    ax.bar(x2 + 0.18, v_dec, width=0.35, color="#E45756", edgecolor="#222", linewidth=0.5, label="Deception (Qwen3B D3−D0)")
    ax.axhline(0.0, color="#222", linewidth=0.9)
    ax.set_xticks(x2)
    ax.set_xticklabels([c.replace("|", "\n") for c in cells], fontsize=8)
    ax.set_ylabel("Δ Macro-F1 (D3 − D0)")
    ax.set_title("B. Phân rã 6 ô polarity × độ dài (Qwen3B T2)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower left")

    # Panel C: Permutation Feature Importance on T2 v1_opspam (M5 Qwen3B + D3)
    ax = axes[2]
    p_op = perm_df[perm_df["scope"] == "T2_v1_opspam"].sort_values("perm_imp_mean", ascending=True)
    y3 = np.arange(len(p_op))
    cols3 = ["#1B7837" if f == "logit_qwen3b_oof" else ("#F58518" if f in E_NHOM_COLS else "#54A24B") for f in p_op["feature"]]
    ax.barh(y3, p_op["perm_imp_mean"], xerr=p_op["perm_imp_std"], capsize=2.5, color=cols3, edgecolor="#222", linewidth=0.5)
    ax.axvline(0.0, color="#222", linewidth=0.8)
    ax.set_yticks(y3)
    ax.set_yticklabels(p_op["feature"], fontsize=8.2)
    ax.set_xlabel("Giảm Macro-F1 khi xáo trộn cột (Permutation Importance)")
    ax.set_title("C. Tầm quan trọng đặc trưng (Qwen3B + D3, OpSpam)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Task 49 (v1) — Kiểm chứng cơ chế: Ablation thành phần E, phân rã 6 ô polarity × độ dài & Permutation Importance",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load train/val ONLY (NEVER open test.parquet!)
    op_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    op_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
    dec_tr = load_split("train", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)
    dec_va = load_split("val", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)

    t1_tr = op_tr[op_tr["source"] == "S2"].copy().reset_index(drop=True)
    t1_va = op_va[op_va["source"] == "S2"].copy().reset_index(drop=True)
    t2_op_tr = op_tr[op_tr["source"] == "S1"].copy().reset_index(drop=True)
    t2_op_va = op_va[op_va["source"] == "S1"].copy().reset_index(drop=True)

    e_nhom = pd.read_parquet(ENRICHED_DATA / "e_nhom.parquet")
    e_hq = pd.read_parquet(ENRICHED_DATA / "e_hq.parquet")

    ablation_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []
    perm_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. TIER 1 (S2) — Component Ablation (D0 vs cluster_only vs len_only vs full) + Length Slice
    # ------------------------------------------------------------------
    t1_tr_txt = preprocess_text_series(t1_tr["text"])
    t1_va_txt = preprocess_text_series(t1_va["text"])
    y_t1_tr = (t1_tr["y_t1"].to_numpy() == "AI").astype(int)
    y_t1_va = (t1_va["y_t1"].to_numpy() == "AI").astype(int)
    t1_len_bins, t1_cuts = _length_tertiles(t1_tr_txt, t1_va_txt)

    vec1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    svd1 = TruncatedSVD(n_components=128, random_state=SEED)
    X1_tr_svd = svd1.fit_transform(vec1.fit_transform(t1_tr_txt))
    X1_va_svd = svd1.transform(vec1.transform(t1_va_txt))
    oof_t1_tr = _load_oof_logit(OOF_DIR / "oof_t1_deberta_v3_ce.parquet", t1_tr["review_id"])
    oof_t1_va = _load_oof_logit(OOF_DIR / "val_t1_deberta_v3_ce_s2.parquet", t1_va["review_id"])

    en1_tr_df = e_nhom[(e_nhom["pham_vi"] == "T1_S2_v1_opspam") & (e_nhom["split"] == "train")]
    en1_va_df = e_nhom[(e_nhom["pham_vi"] == "T1_S2_v1_opspam") & (e_nhom["split"] == "val")]

    t1_variants = [
        ("D0_Raw", []),
        ("E_Nhom_cluster_only", E_CLUSTER_ONLY_COLS),
        ("E_Nhom_len_only", E_LEN_COLS),
        ("D1_E_Nhom_full", E_NHOM_COLS),
    ]
    t1_m2_preds: dict[str, np.ndarray] = {}
    t1_m4_preds: dict[str, np.ndarray] = {}
    for v_name, cols in t1_variants:
        if cols:
            E_tr = _align_cols(t1_tr, en1_tr_df, cols)
            E_va = _align_cols(t1_va, en1_va_df, cols)
            sc = StandardScaler()
            E_tr_s, E_va_s = sc.fit_transform(E_tr), sc.transform(E_va)
            X_m2_tr = np.ascontiguousarray(np.hstack([X1_tr_svd, E_tr]), dtype=np.float32)
            X_m2_va = np.ascontiguousarray(np.hstack([X1_va_svd, E_va]), dtype=np.float32)
            X_m4_tr = np.column_stack([oof_t1_tr, E_tr_s])
            X_m4_va = np.column_stack([oof_t1_va, E_va_s])
        else:
            X_m2_tr = np.ascontiguousarray(X1_tr_svd, dtype=np.float32)
            X_m2_va = np.ascontiguousarray(X1_va_svd, dtype=np.float32)
            X_m4_tr = oof_t1_tr.reshape(-1, 1)
            X_m4_va = oof_t1_va.reshape(-1, 1)

        m2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=SEED)
        p_m2 = m2.fit(X_m2_tr, y_t1_tr).predict_proba(X_m2_va)[:, 1]
        t1_m2_preds[v_name] = p_m2

        m4 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
        p_m4 = m4.fit(X_m4_tr, y_t1_tr).predict_proba(X_m4_va)[:, 1]
        t1_m4_preds[v_name] = p_m4

    f1_m2_d0 = float(f1_score(y_t1_va, (t1_m2_preds["D0_Raw"] >= 0.5).astype(int), average="macro"))
    f1_m4_d0 = float(f1_score(y_t1_va, (t1_m4_preds["D0_Raw"] >= 0.5).astype(int), average="macro"))
    for v_name, cols in t1_variants:
        for m_lbl, p_map, f0 in [
            ("M2_HistGBDT_SVD", t1_m2_preds, f1_m2_d0),
            ("M4_DeBERTa_CE_OOF", t1_m4_preds, f1_m4_d0),
        ]:
            yp = (p_map[v_name] >= 0.5).astype(int)
            f1_v = float(f1_score(y_t1_va, yp, average="macro"))
            fpr_v = float((yp[y_t1_va == 0] == 1).mean())
            ablation_rows.append({
                "scope": "T1_S2_v1_opspam",
                "model": m_lbl,
                "variant": v_name,
                "n_cols": len(cols),
                "Macro_F1": round(f1_v, 5),
                "Delta_F1": round(f1_v - f0, 5),
                "FPR": round(fpr_v, 5),
            })

    slice_rows.extend(_slice_delta_table(t1_va, y_t1_va, t1_m2_preds["D0_Raw"], t1_m2_preds["D1_E_Nhom_full"], t1_len_bins, "T1_S2_v1_opspam", "M2_HistGBDT_SVD", "D1_vs_D0"))
    slice_rows.extend(_slice_delta_table(t1_va, y_t1_va, t1_m4_preds["D0_Raw"], t1_m4_preds["D1_E_Nhom_full"], t1_len_bins, "T1_S2_v1_opspam", "M4_DeBERTa_CE_OOF", "D1_vs_D0"))
    example_rows.extend(_extract_examples(t1_va, t1_va_txt, t1_va["y_t1"].to_numpy(), y_t1_va, t1_m2_preds["D0_Raw"], t1_m2_preds["D1_E_Nhom_full"], t1_len_bins, "T1_S2_v1_opspam", "M2_HistGBDT_SVD", "D1_vs_D0", k=4))
    example_rows.extend(_extract_examples(t1_va, t1_va_txt, t1_va["y_t1"].to_numpy(), y_t1_va, t1_m4_preds["D0_Raw"], t1_m4_preds["D1_E_Nhom_full"], t1_len_bins, "T1_S2_v1_opspam", "M4_DeBERTa_CE_OOF", "D1_vs_D0", k=4))

    # ------------------------------------------------------------------
    # 2. TIER 2 (v1_opspam & v1_deception) — 6-cell polarity x length + Fixed/Broken + Permutation Importance
    # ------------------------------------------------------------------
    t2_cuts_meta: dict[str, list[float]] = {}
    for scope, tr_df, va_df, oof_tr_fn, oof_va_fn in [
        ("T2_v1_opspam", t2_op_tr, t2_op_va, "oof_t2_qwen3b_opspam.parquet", "val_t2_qwen3b_opspam.parquet"),
        ("T2_v1_deception", dec_tr, dec_va, "oof_t2_qwen3b_deception.parquet", "val_t2_qwen3b_deception.parquet"),
    ]:
        tr_txt = preprocess_text_series(tr_df["text"])
        va_txt = preprocess_text_series(va_df["text"])
        y_tr = (tr_df["y_t2"].to_numpy() == "Gia").astype(int)
        y_va = (va_df["y_t2"].to_numpy() == "Gia").astype(int)
        len_bins, cuts = _length_tertiles(tr_txt, va_txt)
        t2_cuts_meta[scope] = cuts
        pol_va = va_df["polarity"].astype(str).str.lower().to_numpy()
        cell_6 = np.array([f"{p}|{l}" for p, l in zip(pol_va, len_bins)], dtype=object)

        oof_tr = _load_oof_logit(OOF_DIR / oof_tr_fn, tr_df["review_id"])
        oof_va = _load_oof_logit(OOF_DIR / oof_va_fn, va_df["review_id"])
        en_tr = _align_cols(tr_df, e_nhom[(e_nhom["pham_vi"] == scope) & (e_nhom["split"] == "train")], E_NHOM_COLS)
        en_va = _align_cols(va_df, e_nhom[(e_nhom["pham_vi"] == scope) & (e_nhom["split"] == "val")], E_NHOM_COLS)
        hq_tr = _align_cols(tr_df, e_hq[(e_hq["pham_vi"] == scope) & (e_hq["split"] == "train")], E_HQ_COLS)
        hq_va = _align_cols(va_df, e_hq[(e_hq["pham_vi"] == scope) & (e_hq["split"] == "val")], E_HQ_COLS)

        sc_d3 = StandardScaler()
        E_d3_tr = sc_d3.fit_transform(np.hstack([en_tr, hq_tr]))
        E_d3_va = sc_d3.transform(np.hstack([en_va, hq_va]))

        clf_d0 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(oof_tr.reshape(-1, 1), y_tr)
        p_d0 = clf_d0.predict_proba(oof_va.reshape(-1, 1))[:, 1]

        X_d3_tr = np.column_stack([oof_tr, E_d3_tr])
        X_d3_va = np.column_stack([oof_va, E_d3_va])
        clf_d3 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(X_d3_tr, y_tr)
        p_d3 = clf_d3.predict_proba(X_d3_va)[:, 1]

        slice_rows.extend(_slice_delta_table(va_df, y_va, p_d0, p_d3, cell_6, scope, "M5_Qwen3B_OOF", "D3_vs_D0"))
        example_rows.extend(_extract_examples(va_df, va_txt, va_df["y_t2"].to_numpy(), y_va, p_d0, p_d3, cell_6, scope, "M5_Qwen3B_OOF", "D3_vs_D0", k=4))

        # Permutation importance on val for D3 (10 features: logit_qwen3b_oof + 6 E_Nhom + 3 E_HQ)
        pi = permutation_importance(clf_d3, X_d3_va, y_va, scoring="f1_macro", n_repeats=30, random_state=SEED)
        feat_names = ["logit_qwen3b_oof"] + E_NHOM_COLS + E_HQ_COLS
        for fn, imp_m, imp_s in zip(feat_names, pi.importances_mean, pi.importances_std):
            perm_rows.append({
                "scope": scope,
                "model": "M5_Qwen3B_OOF_D3",
                "feature": fn,
                "group": "SOTA_OOF" if fn == "logit_qwen3b_oof" else ("E_Nhom" if fn in E_NHOM_COLS else "E_HQ"),
                "perm_imp_mean": round(float(imp_m), 5),
                "perm_imp_std": round(float(imp_s), 5),
            })

    # ------------------------------------------------------------------
    # 3. AccTEMPO diagnostic summary (Task 21 + Task 31 + Task 37)
    # ------------------------------------------------------------------
    acctempo_rows = [
        {"scope": "T1_S2_v1_opspam", "context": "D0_Raw (DeBERTa-CE)", "s_leak": 1.000, "max_psi_drift": 0.000, "S_perf_MacroF1": 0.9802, "status": "An toan & Toi uu"},
        {"scope": "T1_S2_v1_opspam", "context": "D1_+E_Nhom_6cols (U1)", "s_leak": 0.347, "max_psi_drift": 0.013, "S_perf_MacroF1": 0.9782, "status": "Qua G1/G4 nhung khong tang S_perf tren SOTA"},
        {"scope": "T1_S2_v1_opspam", "context": "U3_LM_Style (khong cong)", "s_leak": 0.062, "max_psi_drift": 0.025, "S_perf_MacroF1": 0.9640, "status": "BI CHAN G1 (probe y_t1 AUC=0.9375>=0.90)"},
        {"scope": "T2_v1_opspam", "context": "D0_Raw (Qwen2.5-3B)", "s_leak": 1.000, "max_psi_drift": 0.000, "S_perf_MacroF1": 0.9248, "status": "An toan & Dat KPI-01..03 (FPR=7.55%)"},
        {"scope": "T2_v1_opspam", "context": "D1_+E_Nhom_6cols", "s_leak": 0.455, "max_psi_drift": 0.056, "S_perf_MacroF1": 0.9279, "status": "CI95 chua 0 (sig=False)"},
        {"scope": "T2_v1_opspam", "context": "E_Nhom_old (co fake_rate)", "s_leak": 0.455, "max_psi_drift": 5.510, "S_perf_MacroF1": 0.8559, "status": "BI LOAI G4 (PSI=3.95-5.51 >> 0.10)"},
        {"scope": "T2_v1_deception", "context": "D0_Raw (Qwen2.5-3B)", "s_leak": 1.000, "max_psi_drift": 0.000, "S_perf_MacroF1": 0.9082, "status": "An toan & Toi uu"},
        {"scope": "T2_v1_deception", "context": "D1_+E_Nhom_6cols", "s_leak": 0.012, "max_psi_drift": 0.089, "S_perf_MacroF1": 0.9083, "status": "CANH BAO G1 (probe domain=0.9875)"},
    ]

    ab_df = pd.DataFrame(ablation_rows)
    sl_df = pd.DataFrame(slice_rows)
    ex_df = pd.DataFrame(example_rows)
    pm_df = pd.DataFrame(perm_rows)
    at_df = pd.DataFrame(acctempo_rows)

    ab_df.to_csv(OUT_DIR / "t49_ablation_e_nhom_t1.csv", index=False)
    sl_df.to_csv(OUT_DIR / "t49_slice_polarity_length_delta.csv", index=False)
    ex_df.to_csv(OUT_DIR / "t49_fixed_vs_broken_examples.csv", index=False)
    pm_df.to_csv(OUT_DIR / "t49_permutation_importance.csv", index=False)
    at_df.to_csv(OUT_DIR / "t49_acctempo_diagnostic.csv", index=False)

    _plot_task49(ab_df, sl_df, pm_df, OUT_DIR / "t49_mechanism_analysis.png")

    meta = {
        "task": 49,
        "version": "v1_dot1_h1_b5_and_m0",
        "t1_length_tertile_cuts_chars": t1_cuts,
        "t2_length_tertile_cuts_chars": t2_cuts_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_fixed_total": int(sl_df["n_fixed"].sum()),
        "n_broken_total": int(sl_df["n_broken"].sum()),
    }
    (OUT_DIR / "t49_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== DONE Task 49 analysis in {meta['elapsed_sec']:.1f}s ===", flush=True)
    print("\n--- T1 Ablation ---")
    print(ab_df.to_string(index=False))
    print("\n--- T2 6-cell polarity x length (Qwen3B D3 vs D0) ---")
    print(sl_df[sl_df["model"] == "M5_Qwen3B_OOF"][["scope", "slice", "n", "F1_D0", "F1_Enriched", "Delta_F1", "n_fixed", "n_broken"]].to_string(index=False))
    print("\n--- Top Permutation Importance (OpSpam) ---")
    print(pm_df[pm_df["scope"] == "T2_v1_opspam"].sort_values("perm_imp_mean", ascending=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
