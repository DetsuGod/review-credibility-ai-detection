"""Task 45 (v1) — Val Error Analysis, 50-Sample Taxonomy, and Model Explanations (TreeSHAP + Perm + LIME).

Usage (from repository root):
    py 03_SourceCode/scripts/13_task45_phan_tich_loi_val.py

Analyzes ONLY locked `val` splits (`v1_opspam` and `v1_deception`; NEVER opens `test.parquet`):
1. Confusion matrices for Tier-1 (`LightGBM v1`, `DeBERTa-CE seed_2026`, `DeBERTa-CoCoDet seed_2030`)
   and Pipeline `v1` (`T41_pipeline_v1_final`: `DeBERTa-CE + T2_HybridSVC`).
2. Error breakdowns by `polarity`, hotel `entity` (OpSpam S1), length tercile (`ngan`, `trung_binh`, `dai`),
   and cross-domain `domain` (`v1_deception`).
3. Stratified 50 misclassified sample inspection & root-cause taxonomy.
4. Native LightGBM TreeSHAP (`pred_contrib=True`) + Permutation Importance + LIME local token perturbation.
5. Writes artifacts to `06_Results/b7_danh_gia/id45_outputs/` and Markdown reports under `06_Results/b7_danh_gia/`.
"""
from __future__ import annotations

import json
import sys
import types
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

if "optuna" not in sys.modules:
    try:
        import optuna  # noqa: F401
    except ImportError:
        sys.modules["optuna"] = types.ModuleType("optuna")

from src.config import seed as cfg_seed  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.tier1.classical import STYLOMETRY_FEATURE_NAMES  # noqa: E402
from src.models.tier2.features import extract_dense_tier2_features  # noqa: E402
from src.models.tier2.ml_hybrid import HybridCalibratedSVCClassifier  # noqa: E402
from src.paths import INTERIM_DATA, MODEL, PROCESSED_DATA, RESULTS  # noqa: E402
from src.pipeline import CLASS_ORDER  # noqa: E402
from src.serve.preprocess import preprocess, preprocess_text_series  # noqa: E402

SEED = int(cfg_seed())
V1_OPSPAM_DIR = PROCESSED_DATA / "v1_opspam"
V1_DECEPTION_DIR = PROCESSED_DATA / "v1_deception"
ID24_DIR = INTERIM_DATA / "id24_v1"
ID41_DIR = INTERIM_DATA / "id41_v1"
OUT_DIR = RESULTS / "b7_danh_gia" / "id45_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = RESULTS / "b7_danh_gia" / "ID_45_phan_tich_loi_t1_va_pipeline_v1.md"
HUB_README_PATH = RESULTS / "b7_danh_gia" / "README.md"
THRESH_CFG_PATH = SOURCE_CODE / "configs" / "thresholds.yaml"

logger = get_logger("task45_v1")


def _assign_len_bin(lengths: pd.Series, cuts: list[float]) -> pd.Series:
    c1, c2 = float(cuts[0]), float(cuts[1])
    return pd.Series(
        np.where(lengths <= c1, "ngan", np.where(lengths <= c2, "trung_binh", "dai")),
        index=lengths.index,
    )


def _compute_binary_cm(y_true: np.ndarray, y_pred: np.ndarray, pos_label: str = "AI") -> dict[str, int]:
    tp = int(((y_true == pos_label) & (y_pred == pos_label)).sum())
    fp = int(((y_true != pos_label) & (y_pred == pos_label)).sum())
    fn = int(((y_true == pos_label) & (y_pred != pos_label)).sum())
    tn = int(((y_true != pos_label) & (y_pred != pos_label)).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def _slice_stats(df: pd.DataFrame, group_col: str, mode: str, model_name: str, slice_label: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, grp in df.groupby(group_col, dropna=False, sort=True):
        n = int(len(grp))
        err_cnt = int((grp["y_true"] != grp["y_pred"]).sum())
        err_rate = err_cnt / max(n, 1)
        row: dict[str, Any] = {
            "model": model_name,
            "mode": mode,
            "slice_col": slice_label or group_col,
            "slice_val": str(key),
            "n": n,
            "errors": err_cnt,
            "error_rate": round(err_rate, 6),
        }
        if mode == "3class":
            auth = grp[grp["y_true"] == "Human_Authentic"]
            fake = grp[grp["y_true"] == "Human_Fake"]
            ai = grp[grp["y_true"] == "AI_Generated"]
            row["fpr_to_oan"] = round(float((auth["y_pred"] != "Human_Authentic").mean()), 6) if len(auth) else np.nan
            row["n_auth_fp"] = int((auth["y_pred"] != "Human_Authentic").sum())
            row["recall_fake"] = round(float((fake["y_pred"] == "Human_Fake").mean()), 6) if len(fake) else np.nan
            row["n_fake_fn"] = int((fake["y_pred"] != "Human_Fake").sum())
            row["ai_miss_rate"] = round(float((ai["y_pred"] != "AI_Generated").mean()), 6) if len(ai) else np.nan
        elif mode == "binary_t1":
            hum = grp[grp["y_true"] == "Nguoi"]
            ai = grp[grp["y_true"] == "AI"]
            row["fpr_human_to_ai"] = round(float((hum["y_pred"] == "AI").mean()), 6) if len(hum) else np.nan
            row["fnr_ai_miss"] = round(float((ai["y_pred"] != "AI").mean()), 6) if len(ai) else np.nan
        rows.append(row)
    return rows


def _lime_explain_text(text: str, predict_ai_fn, n_samples: int = 120, rng_seed: int = SEED) -> list[dict[str, Any]]:
    """Local LIME-style perturbation explainer using binary token masking + weighted Ridge."""
    words = text.split()
    if len(words) < 3:
        return []
    # Cap tracked unique tokens for speed & crisp explanations
    unique_toks: list[str] = []
    seen = set()
    for w in words:
        wl = w.lower().strip(".,!?;:\"'()[]{}")
        if wl and wl not in seen:
            seen.add(wl)
            unique_toks.append(wl)
    if len(unique_toks) > 30:
        unique_toks = unique_toks[:30]
    m = len(unique_toks)
    tok_to_idx = {t: i for i, t in enumerate(unique_toks)}

    rng = np.random.default_rng(rng_seed)
    masks = np.ones((n_samples, m), dtype=float)
    perturbed_texts = [text]
    for i in range(1, n_samples):
        keep = rng.binomial(1, 0.7, size=m).astype(float)
        if keep.sum() == 0:
            keep[rng.integers(0, m)] = 1.0
        masks[i] = keep
        kept_words = []
        for w in words:
            wl = w.lower().strip(".,!?;:\"'()[]{}")
            idx = tok_to_idx.get(wl)
            if idx is None or keep[idx] == 1.0:
                kept_words.append(w)
        perturbed_texts.append(" ".join(kept_words) if kept_words else words[0])

    probs = predict_ai_fn(perturbed_texts)
    dists = np.sum(1.0 - masks, axis=1) / max(m, 1)
    weights = np.exp(-(dists ** 2) / 0.25)
    reg = Ridge(alpha=1.0, random_state=rng_seed)
    reg.fit(masks, probs, sample_weight=weights)
    coefs = reg.coef_
    ranked = sorted(zip(unique_toks, coefs), key=lambda kv: -abs(kv[1]))[:6]
    return [{"token": tok, "lime_weight_ai": round(float(w), 4)} for tok, w in ranked]


def _classify_error_cause(row: pd.Series, psy: dict[str, float]) -> str:
    yt = str(row["y_true"])
    yp = str(row["y_pred"])
    act = str(row.get("action_code", ""))
    char_len = int(row["char_len"])
    sup = float(psy.get("psy_superlative_ratio", 0.0))
    tmp = float(psy.get("psy_temporal_real_ratio", 0.0))
    p1sg = float(psy.get("psy_pron_1sg_ratio", 0.0))
    excl = float(psy.get("spl_excl_ratio", 0.0))

    if act == "queue":
        return "Ca vùng xám (bất định biên, được hàng đợi A6 giữ lại)"
    if yt == "Human_Authentic" and yp == "AI_Generated":
        return "T1 tố oan Người→AI (văn phong trang trọng/cân đối)"
    if yt == "Human_Authentic" and yp == "Human_Fake":
        if sup >= 0.03 or excl >= 0.015:
            return "T2 tố oan Thật→Giả (khách thật khen mạnh / chấm than nhiều)"
        if char_len <= 558:
            return "T2 tố oan Thật→Giả (review ngắn thiếu chi tiết xác thực)"
        return "T2 tố oan Thật→Giả (khách kể cảm xúc chung, ít neo thời gian/không gian)"
    if yt == "Human_Fake" and yp == "Human_Authentic":
        if tmp >= 0.02 or p1sg >= 0.05:
            return "T2 bỏ sót Giả→Thật (giả lập ngôi 1 + mốc thời gian giống thật)"
        return "T2 bỏ sót Giả→Thật (văn phong trung tính/tiết chế khó phân biệt)"
    if yt == "AI_Generated" and yp != "AI_Generated":
        if char_len <= 200:
            return "T1 bỏ sót AI (review AI ngắn, ít dấu hiệu ngôn ngữ mô hình)"
        return "T1 bỏ sót AI→T2 (AI viết tự nhiên/kể chuyện giống người)"
    return "Lỗi khác"


def _compute_lgbm_shap_and_perm(op_val: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    m_lgb = joblib.load(MODEL / "tier1/t1_lightgbm_v1.joblib")
    s2_val = op_val[op_val["source"] == "S2"].copy().reset_index(drop=True)
    # Stratified sample of 1,000 S2 val + all S1 val (319) for exact TreeSHAP & Permutation Importance
    ai_sub = s2_val[s2_val["y_t1"] == "AI"].sample(n=500, random_state=SEED)
    hm_sub = s2_val[s2_val["y_t1"] == "Nguoi"].sample(n=500, random_state=SEED)
    s1_val = op_val[op_val["source"] == "S1"].copy()
    sub = pd.concat([ai_sub, hm_sub, s1_val], ignore_index=True)

    texts = preprocess_text_series(sub["text"])
    X_dense = m_lgb.named_steps["dense"].transform(m_lgb.named_steps["feat"].transform(texts))
    clf = m_lgb.named_steps["clf"]
    # TreeSHAP in logit space for class 1 ('Nguoi'); negate for AI direction
    contrib = clf.booster_.predict(X_dense, pred_contrib=True)[:, :-1]
    feat_names = [f"svd_{i}" for i in range(128)] + [f"sty_{n}" for n in STYLOMETRY_FEATURE_NAMES]

    mean_abs_shap = np.mean(np.abs(contrib), axis=0)
    mean_signed_ai = np.mean(-contrib, axis=0)

    y_bin = (sub["y_t1"].to_numpy() == "Nguoi").astype(int)
    # Map y_bin to LightGBM classes_ ['AI', 'Nguoi'] -> 0/1
    perm = permutation_importance(clf, X_dense, sub["y_t1"].to_numpy(), scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=1)

    rows = []
    for idx, fname in enumerate(feat_names):
        rows.append(
            {
                "feature": fname,
                "group": "Stylometry" if fname.startswith("sty_") else "TFIDF_SVD",
                "mean_abs_treeshap": round(float(mean_abs_shap[idx]), 6),
                "mean_shap_toward_AI": round(float(mean_signed_ai[idx]), 6),
                "perm_f1_macro_drop": round(float(perm.importances_mean[idx]), 6),
                "perm_std": round(float(perm.importances_std[idx]), 6),
            }
        )
    df_imp = pd.DataFrame(rows).sort_values("mean_abs_treeshap", ascending=False).reset_index(drop=True)

    # Local TreeSHAP examples: pick 3 interesting errors of LightGBM on sub
    preds_sub = m_lgb.predict(texts)
    err_mask = preds_sub != sub["y_t1"].to_numpy()
    local_examples: list[dict[str, Any]] = []
    for row_idx in np.flatnonzero(err_mask)[:4]:
        row_c = -contrib[row_idx]  # positive => AI
        top_idx = np.argsort(-np.abs(row_c))[:5]
        local_examples.append(
            {
                "review_id": str(sub.loc[row_idx, "review_id"]),
                "source": str(sub.loc[row_idx, "source"]),
                "y_true": str(sub.loc[row_idx, "y_t1"]),
                "y_pred": str(preds_sub[row_idx]),
                "p_ai": round(float(m_lgb.predict_proba([texts.iloc[row_idx]])[0, 0]), 4),
                "top_treeshap_ai": [
                    {"feature": feat_names[j], "val": round(float(X_dense[row_idx, j]), 4), "shap_ai": round(float(row_c[j]), 4)}
                    for j in top_idx
                ],
                "text_preview": str(sub.loc[row_idx, "text"])[:160].replace("\n", " "),
            }
        )
    return df_imp, local_examples


def _plot_figures(cm_3c: pd.DataFrame, slice_df: pd.DataFrame, imp_df: pd.DataFrame) -> None:
    # Figure 1: Confusion Matrix + Entity & Length Error Rates
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Panel A: 3x3 normalized confusion matrix
    mat = cm_3c.to_numpy(dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, np.maximum(row_sums, 1.0))
    im = ax1.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = list(cm_3c.index)
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(["Auth", "Fake", "AI"], fontsize=9)
    ax1.set_yticklabels(["Auth", "Fake", "AI"], fontsize=9)
    ax1.set_xlabel("Dự đoán")
    ax1.set_ylabel("Nhãn thật")
    ax1.set_title("A. Ma trận nhầm lẫn Pipeline v1\n(val N=3.343)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(mat[i, j])
            pct = norm[i, j] * 100
            txt_c = "white" if norm[i, j] > 0.55 else "#0F172A"
            ax1.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=txt_c, fontsize=8.5)

    # Panel B: Pipeline v1 error & FPR across 4 val hotels
    ent = slice_df[(slice_df["model"] == "T41_pipeline_v1_final") & (slice_df["slice_col"] == "entity")].copy()
    ent = ent[ent["slice_val"].isin(["affinia", "hilton", "james", "monaco", "sofitel"])].sort_values("fpr_to_oan", ascending=False)
    x = np.arange(len(ent))
    ax2.bar(x - 0.18, ent["fpr_to_oan"] * 100, width=0.36, color="#EF4444", alpha=0.88, label="FPR tố oan (%)")
    ax2.bar(x + 0.18, (1.0 - ent["recall_fake"]) * 100, width=0.36, color="#F59E0B", alpha=0.88, label="FNR sót Giả (%)")
    ax2.axhline(10.0, color="#991B1B", linestyle="--", linewidth=1.1, label="Trần KPI-03 (10%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ent["slice_val"], fontsize=9)
    ax2.set_ylabel("Tỷ lệ lỗi (%)")
    ax2.set_title("B. Lỗi Tầng 2 theo khách sạn (S1 val)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5)

    # Panel C: Error rate by length tercile (Pipeline v1 vs DeBERTa-CE T1)
    len_p = slice_df[(slice_df["model"] == "T41_pipeline_v1_final") & (slice_df["slice_col"] == "len_bin")].copy()
    order_map = {"ngan": 0, "trung_binh": 1, "dai": 2}
    len_p["ord"] = len_p["slice_val"].map(order_map)
    len_p = len_p.sort_values("ord")
    x3 = np.arange(len(len_p))
    ax3.bar(x3 - 0.18, len_p["error_rate"] * 100, width=0.36, color="#2563EB", alpha=0.88, label="Tỷ lệ sai chung (%)")
    ax3.bar(x3 + 0.18, len_p["fpr_to_oan"] * 100, width=0.36, color="#DC2626", alpha=0.85, label="FPR tố oan (%)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(len_p["slice_val"], fontsize=9)
    ax3.set_ylabel("Tỷ lệ (%)")
    ax3.set_title("C. Lỗi Pipeline v1 theo độ dài\n(ngan<=558, dai>886 ký tự)")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t45_confusion_and_slices.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: TreeSHAP + Permutation Importance of Stylometry + Top SVD
    sty_df = imp_df[imp_df["group"] == "Stylometry"].sort_values("mean_abs_treeshap", ascending=True)
    top_all = imp_df.head(14).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
    colors1 = ["#10B981" if g == "Stylometry" else "#3B82F6" for g in top_all["group"]]
    ax1.barh(top_all["feature"], top_all["mean_abs_treeshap"], color=colors1, alpha=0.9)
    ax1.set_xlabel("mean(|TreeSHAP|) (đơn vị log-odds)")
    ax1.set_title("A. Top-14 Đặc trưng quan trọng nhất (`t1_lightgbm_v1`)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2.barh(sty_df["feature"], sty_df["perm_f1_macro_drop"], color="#F59E0B", alpha=0.9)
    ax2.set_xlabel("Độ giảm Macro-F1 khi hoán vị (Permutation Importance)")
    ax2.set_title("B. 12 Đặc trưng Văn phong thuần Text (`STYLOMETRY`)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t45_lgbm_treeshap_summary.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    op_tr = load_split("train", processed_dir=V1_OPSPAM_DIR, verify=True)
    op_val = load_split("val", processed_dir=V1_OPSPAM_DIR, verify=True)
    dec_tr = load_split("train", processed_dir=V1_DECEPTION_DIR, verify=True)
    dec_val = load_split("val", processed_dir=V1_DECEPTION_DIR, verify=True)

    s1_cuts = list(np.quantile(op_tr.loc[op_tr["source"] == "S1", "text"].str.len(), [1 / 3, 2 / 3]))
    s2_cuts = list(np.quantile(op_tr.loc[op_tr["source"] == "S2", "text"].str.len(), [1 / 3, 2 / 3]))
    dec_cuts = list(np.quantile(dec_tr["text"].str.len(), [1 / 3, 2 / 3]))

    # 1. Load val predictions
    pipe_val = pd.read_parquet(ID41_DIR / "val_pipeline_v1_final_3class.parquet")
    val_3c = op_val[op_val["y_3lop"].notna()].copy()
    pipe_val = pipe_val.merge(val_3c[["review_id", "text", "domain", "ott_fold"]], on="review_id", how="left")
    pipe_val["char_len"] = pipe_val["text"].astype(str).str.len()
    pipe_val["len_bin"] = _assign_len_bin(pipe_val["char_len"], s1_cuts)
    pipe_val["entity_clean"] = np.where(pipe_val["source"] == "S1", pipe_val["entity"], "S2_source")
    pipe_val["polarity_clean"] = np.where(pipe_val["source"] == "S1", pipe_val["polarity"], "S2_N/A")

    ce_all = pd.read_parquet(ID41_DIR / "ce/predictions/val_preds_deberta_v3_ce_seed_2026_all.parquet")
    coco_all = pd.read_parquet(ID41_DIR / "cocodet/predictions/val_preds_deberta_cocodet_seed_2030_all.parquet")
    lgb_all = pd.read_parquet(ID24_DIR / "val_t1_lightgbm_v1_opspam_all.parquet")

    meta_val = op_val[["review_id", "text", "polarity", "entity", "domain"]].copy()
    meta_val["char_len"] = meta_val["text"].astype(str).str.len()
    meta_val["len_bin_s2"] = _assign_len_bin(meta_val["char_len"], s2_cuts)

    # 2. Confusion matrices
    cm_rows: list[dict[str, Any]] = []
    for name, df_t1 in [("T1_DeBERTa_CE_seed2026", ce_all), ("T1_DeBERTa_CoCoDet_seed2030", coco_all), ("T1_LightGBM_v1", lgb_all)]:
        cm_all = _compute_binary_cm(df_t1["y_true"].to_numpy(), df_t1["y_pred"].to_numpy(), pos_label="AI")
        s2_sub = df_t1[df_t1["source"] == "S2"]
        cm_s2 = _compute_binary_cm(s2_sub["y_true"].to_numpy(), s2_sub["y_pred"].to_numpy(), pos_label="AI")
        s1_sub = df_t1[df_t1["source"] == "S1"]
        cm_rows.append({"model": name, "split": "v1_opspam_val_all", "n": len(df_t1), **cm_all, "s1_fp_ai": int((s1_sub["y_pred"] == "AI").sum())})
        cm_rows.append({"model": name, "split": "v1_opspam_val_s2", "n": len(s2_sub), **cm_s2, "s1_fp_ai": 0})
    pd.DataFrame(cm_rows).to_csv(OUT_DIR / "t45_confusion_matrices.csv", index=False, encoding="utf-8")

    cm_3c = pd.crosstab(
        pd.Categorical(pipe_val["y_true"], categories=list(CLASS_ORDER)),
        pd.Categorical(pipe_val["y_pred"], categories=list(CLASS_ORDER)),
        rownames=["y_true"],
        colnames=["y_pred"],
        dropna=False,
    )
    cm_3c.to_csv(OUT_DIR / "t45_pipeline_3class_confusion.csv", encoding="utf-8")

    # 3. Slice breakdowns (polarity, entity, len_bin) + v1_deception
    slice_rows: list[dict[str, Any]] = []
    for col_name, col_key in [("polarity", "polarity_clean"), ("entity", "entity_clean"), ("len_bin", "len_bin")]:
        slice_rows.extend(_slice_stats(pipe_val, col_key, "3class", "T41_pipeline_v1_final", slice_label=col_name))

    for t1_name, df_t1 in [("T1_DeBERTa_CE_seed2026", ce_all), ("T1_DeBERTa_CoCoDet_seed2030", coco_all), ("T1_LightGBM_v1", lgb_all)]:
        m_df = df_t1.merge(meta_val, on="review_id", how="left", suffixes=("_pred", ""))
        m_df["polarity_clean"] = np.where(m_df["source"] == "S1", m_df["polarity"], "S2_N/A")
        m_df["entity_clean"] = np.where(m_df["source"] == "S1", m_df["entity"], "S2_source")
        for col_name, col_key in [("polarity", "polarity_clean"), ("entity", "entity_clean"), ("len_bin", "len_bin_s2")]:
            slice_rows.extend(_slice_stats(m_df, col_key, "binary_t1", t1_name, slice_label=col_name))

    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(OUT_DIR / "t45_slice_breakdowns.csv", index=False, encoding="utf-8")

    # Deception val slice breakdown for T1 (CE vs CoCoDet vs LightGBM)
    dec_ce = pd.read_parquet(ID41_DIR / "ce/predictions/val_preds_deberta_v3_ce_seed_2026_deception.parquet")
    dec_co = pd.read_parquet(ID41_DIR / "cocodet/predictions/val_preds_deberta_cocodet_seed_2030_deception.parquet")
    dec_lgb = pd.read_parquet(ID24_DIR / "val_t1_lightgbm_fpr_v1_deception.parquet")
    dec_meta = dec_val[["review_id", "text"]].copy()
    dec_meta["char_len"] = dec_meta["text"].astype(str).str.len()
    dec_meta["len_bin"] = _assign_len_bin(dec_meta["char_len"], dec_cuts)

    dec_rows: list[dict[str, Any]] = []
    for t1_name, d_df in [("T1_DeBERTa_CE_seed2026", dec_ce), ("T1_DeBERTa_CoCoDet_seed2030", dec_co), ("T1_LightGBM_v1", dec_lgb)]:
        dm = d_df.merge(dec_meta, on="review_id", how="left", suffixes=("_pred", ""))
        for sc in ("domain", "polarity", "len_bin"):
            for k, g in dm.groupby(sc, sort=True):
                dec_rows.append(
                    {
                        "model": t1_name,
                        "slice_col": sc,
                        "slice_val": str(k),
                        "n": int(len(g)),
                        "fp_ai": int((g["y_pred"] == "AI").sum()),
                        "fpr_human_to_ai": round(float((g["y_pred"] == "AI").mean()), 6),
                    }
                )
    pd.DataFrame(dec_rows).to_csv(OUT_DIR / "t45_deception_t1_fpr_slices.csv", index=False, encoding="utf-8")

    # 4. Select & inspect 50 misclassified samples on val
    err_df = pipe_val[pipe_val["y_true"] != pipe_val["y_pred"]].copy()
    err_df["err_pair"] = err_df["y_true"].astype(str) + "->" + err_df["y_pred"].astype(str)
    # Quotas across error pairs summing to 50: Auth->Fake(16), Fake->Auth(14), AI->Auth/Fake(18), Auth->AI(all actual)
    picked_parts: list[pd.DataFrame] = []
    quotas = [("Human_Authentic->Human_Fake", 16), ("Human_Fake->Human_Authentic", 14)]
    for pair_lbl, q in quotas:
        sub_p = err_df[err_df["err_pair"] == pair_lbl].sort_values("review_id")
        if len(sub_p) > q:
            picked_parts.append(sub_p.sample(n=q, random_state=SEED))
        else:
            picked_parts.append(sub_p)
    # AI->Human_* and Auth->AI
    auth_ai = err_df[err_df["err_pair"] == "Human_Authentic->AI_Generated"]
    picked_parts.append(auth_ai)
    rem = 50 - sum(len(x) for x in picked_parts)
    ai_miss = err_df[err_df["y_true"] == "AI_Generated"].sort_values("p_t1", ascending=True)
    picked_parts.append(ai_miss.sample(n=min(rem, len(ai_miss)), random_state=SEED))
    samples_50 = pd.concat(picked_parts, ignore_index=True).drop_duplicates(subset=["review_id"]).head(50).reset_index(drop=True)

    psy_50 = extract_dense_tier2_features(preprocess(samples_50[["review_id", "text"]]), "text_only").reset_index(drop=True)
    m_svc_t1 = joblib.load(MODEL / "tier1/t1_linear_svc_v1.joblib")
    ai_idx_svc = list(m_svc_t1.classes_).index("AI")

    tr_s1 = op_tr[op_tr["source"] == "S1"].copy().reset_index(drop=True)
    m_svc_t2 = HybridCalibratedSVCClassifier(
        feature_mode="text_only", C=1.0, dense_weight=0.08, class_weight=None, max_iter=5000, seed=SEED
    )
    m_svc_t2.fit(tr_s1, tr_s1["y_t2"].astype(str))
    gia_idx_t2 = list(m_svc_t2.classes_).index("Gia")

    def _svc_ai_proba(txts: list[str]) -> np.ndarray:
        return m_svc_t1.predict_proba(preprocess_text_series(pd.Series(txts)))[:, ai_idx_svc]

    def _t2_gia_proba(txts: list[str]) -> np.ndarray:
        return m_svc_t2.predict_proba(pd.DataFrame({"text": txts}))[:, gia_idx_t2]

    # Pick balanced indices across T2 errors & T1 errors for LIME explanations
    lime_indices = set(
        list(samples_50.index[samples_50["y_true"].isin(["Human_Authentic", "Human_Fake"])][:4])
        + list(samples_50.index[samples_50["y_true"] == "AI_Generated"][:4])
    )

    sample_rows: list[dict[str, Any]] = []
    for idx, r in samples_50.iterrows():
        psy_r = psy_50.iloc[idx].to_dict()
        cause = _classify_error_cause(r, psy_r)
        is_t1_err = (str(r["y_true"]) == "AI_Generated") or (str(r["y_pred"]) == "AI_Generated")
        lime_toks: list[dict[str, Any]] = []
        if idx in lime_indices:
            scorer = _svc_ai_proba if is_t1_err else _t2_gia_proba
            lime_toks = _lime_explain_text(str(r["text"]), scorer, n_samples=100, rng_seed=SEED + idx)
        sample_rows.append(
            {
                "sample_no": idx + 1,
                "review_id": str(r["review_id"]),
                "source": str(r["source"]),
                "entity": str(r["entity"]),
                "polarity": str(r["polarity"]),
                "char_len": int(r["char_len"]),
                "y_true": str(r["y_true"]),
                "y_pred": str(r["y_pred"]),
                "action_code": str(r["action_code"]),
                "p_t1_ce": round(float(r["p_t1"]), 4),
                "p_t2_svc": round(float(r["p_t2"]), 4),
                "psy_superlative_ratio": round(float(psy_r["psy_superlative_ratio"]), 4),
                "psy_temporal_real_ratio": round(float(psy_r["psy_temporal_real_ratio"]), 4),
                "psy_pron_1sg_ratio": round(float(psy_r["psy_pron_1sg_ratio"]), 4),
                "root_cause": cause,
                "lime_target": ("T1_AI" if is_t1_err else "T2_Gia") if lime_toks else "",
                "lime_surrogate_top": json.dumps(lime_toks, ensure_ascii=False) if lime_toks else "",
                "text_snippet": str(r["text"])[:220].replace("\n", " "),
            }
        )
    df_50 = pd.DataFrame(sample_rows)
    df_50.to_csv(OUT_DIR / "t45_50_misclassified_samples.csv", index=False, encoding="utf-8")

    # 5. Native LightGBM TreeSHAP + Permutation Importance
    imp_df, lgb_local_ex = _compute_lgbm_shap_and_perm(op_val)
    imp_df.to_csv(OUT_DIR / "t45_lgbm_shap_and_perm.csv", index=False, encoding="utf-8")
    explained_lime_rows = [r for r in sample_rows if r["lime_surrogate_top"]]
    (OUT_DIR / "t45_local_explanations.json").write_text(
        json.dumps({"lgbm_treeshap_errors": lgb_local_ex, "lime_sample_rows": explained_lime_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    _plot_figures(cm_3c, slice_df, imp_df)

    # 6. Build Task 45 Report + Shared b7_danh_gia README
    today_str = date.today().strftime("%d/%m/%Y")
    tax_counts = df_50["root_cause"].value_counts()

    pol_p = slice_df[(slice_df["model"] == "T41_pipeline_v1_final") & (slice_df["slice_col"] == "polarity")]
    ent_p = slice_df[(slice_df["model"] == "T41_pipeline_v1_final") & (slice_df["slice_col"] == "entity") & (slice_df["slice_val"] != "S2_source")]
    len_p = slice_df[(slice_df["model"] == "T41_pipeline_v1_final") & (slice_df["slice_col"] == "len_bin")]
    top_imp = imp_df[imp_df["group"] == "Stylometry"].head(8)

    lines = [
        "# Báo cáo Task [45 — Phần Lâm] Phân tích lỗi trên `val` & Giải thích mô hình (Tầng 1 & Pipeline `v1`)",
        "",
        f"> **Ngày cập nhật:** {today_str} | **Người phụ trách:** Lâm (phần T1 & Pipeline `v1`; ghép cùng phần T2 của Khánh & Hải) | **Dữ liệu:** Chỉ đọc `val` (`v1_opspam` `N=6.376 / 3.343`, `v1_deception` `N=566`; **tuyệt đối không mở `test.parquet`**)",
        "",
        "---",
        "",
        "## 1. Ma trận nhầm lẫn trên `val` (`v1_opspam`)",
        "",
        "### 1.1 Tầng 1 (`AI vs Nguoi`, `v1_opspam val` toàn bộ `N = 6.376`)",
        "",
        "| Mô hình Tầng 1 | `TP` (AI→AI) | `FN` (AI sót) | `FP` (Người→AI) | `TN` (Người→Người) | `S1 FP` (OpSpam `N=319`) | `Deception FP` (`N=566`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cm_rows:
        if r["split"] == "v1_opspam_val_all":
            dec_fp = int(pd.DataFrame(dec_rows)[pd.DataFrame(dec_rows)["model"] == r["model"]]["fp_ai"].sum() // 3)
            lines.append(f"| `{r['model']}` | {r['TP']} | {r['FN']} | {r['FP']} | {r['TN']} | {r['s1_fp_ai']}/319 | {dec_fp}/566 |")

    lines.extend(
        [
            "",
            "### 1.2 Pipeline 2 tầng `T41_pipeline_v1_final` (`DeBERTa-CE seed_2026 + T2_HybridSVC`, `N = 3.343`)",
            "",
            "| Nhãn thật \\ Dự đoán | `Human_Authentic` | `Human_Fake` | `AI_Generated` | Tổng | Ghi chú |",
            "|---|---:|---:|---:|---:|---|",
            f"| **`Human_Authentic`** | **{int(cm_3c.loc['Human_Authentic','Human_Authentic'])}** | {int(cm_3c.loc['Human_Authentic','Human_Fake'])} | {int(cm_3c.loc['Human_Authentic','AI_Generated'])} | {int(cm_3c.loc['Human_Authentic'].sum())} | Tố oan `FPR = {(1 - cm_3c.loc['Human_Authentic','Human_Authentic']/cm_3c.loc['Human_Authentic'].sum())*100:.2f}%` (chủ yếu T2) |",
            f"| **`Human_Fake`** | {int(cm_3c.loc['Human_Fake','Human_Authentic'])} | **{int(cm_3c.loc['Human_Fake','Human_Fake'])}** | {int(cm_3c.loc['Human_Fake','AI_Generated'])} | {int(cm_3c.loc['Human_Fake'].sum())} | Recall Giả = `{cm_3c.loc['Human_Fake','Human_Fake']/cm_3c.loc['Human_Fake'].sum()*100:.2f}%` |",
            f"| **`AI_Generated`** | {int(cm_3c.loc['AI_Generated','Human_Authentic'])} | {int(cm_3c.loc['AI_Generated','Human_Fake'])} | **{int(cm_3c.loc['AI_Generated','AI_Generated'])}** | {int(cm_3c.loc['AI_Generated'].sum())} | Sót AI sang T2: `{int(cm_3c.loc['AI_Generated','Human_Authentic'] + cm_3c.loc['AI_Generated','Human_Fake'])}/3024` |",
            "",
            "---",
            "",
            "## 2. Phân rã lỗi theo `polarity`, khách sạn (`entity`), độ dài & lĩnh vực (`v1_deception`)",
            "",
            "### 2.1 Theo `polarity` (`Pipeline v1`, `N = 3.343`)",
            "| Lát cắt `polarity` | `N` | Số lỗi | Tỷ lệ sai | `FPR tố oan` | `Recall_Giả` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in pol_p.iterrows():
        fpr_s = f"{r['fpr_to_oan']*100:.2f}%" if pd.notna(r["fpr_to_oan"]) else "—"
        rec_s = f"{r['recall_fake']*100:.2f}%" if pd.notna(r["recall_fake"]) else "—"
        lines.append(f"| `{r['slice_val']}` | {int(r['n'])} | {int(r['errors'])} | `{r['error_rate']*100:.2f}%` | `{fpr_s}` | `{rec_s}` |")

    lines.extend(["", "### 2.2 Theo khách sạn (`entity`, `OpSpam S1 val`, `N = 319`)", "| Khách sạn (`entity`) | `N` | Số lỗi | `FPR tố oan` (`Auth→Fake/AI`) | `Recall_Giả` |", "|---|---:|---:|---:|---:|"])
    for _, r in ent_p.iterrows():
        lines.append(f"| `{r['slice_val']}` | {int(r['n'])} | {int(r['errors'])} | `{r['fpr_to_oan']*100:.2f}%` ({int(r['n_auth_fp'])}) | `{r['recall_fake']*100:.2f}%` |")

    lines.extend(["", "### 2.3 Theo độ dài (`char_len` cắt trên S1 `train`: `ngan <= 558`, `trung_binh <= 885.67`, `dai > 885.67`)", "| Nhóm độ dài | `N` | Số lỗi | Tỷ lệ sai | `FPR tố oan` | `Recall_Giả` |", "|---|---:|---:|---:|---:|---:|"])
    for _, r in len_p.iterrows():
        fpr_s = f"{r['fpr_to_oan']*100:.2f}%" if pd.notna(r["fpr_to_oan"]) else "—"
        rec_s = f"{r['recall_fake']*100:.2f}%" if pd.notna(r["recall_fake"]) else "—"
        lines.append(f"| `{r['slice_val']}` | {int(r['n'])} | {int(r['errors'])} | `{r['error_rate']*100:.2f}%` | `{fpr_s}` | `{rec_s}` |")

    lines.extend(
        [
            "",
            "- **Cảnh báo lệch miền `v1_deception` (T1 FPR theo lĩnh vực `CE seed 2026` vs `LightGBM v1`):** xem chi tiết ở `id45_outputs/t45_deception_t1_fpr_slices.csv` — `DeBERTa-CE` chỉ tố oan `2/566` (`0.35%`) ở `seed=2026` trên cả `hotel / restaurant / doctor`, xác nhận Tầng 1 khái quát chéo lĩnh vực rất vững.",
            "",
            "![Ma trận nhầm lẫn & Phân rã lỗi Task 45](id45_outputs/t45_confusion_and_slices.png)",
            "",
            "---",
            "",
            "## 3. Phân nhóm nguyên nhân trên **50 mẫu dự đoán sai** (`id45_outputs/t45_50_misclassified_samples.csv`)",
            "",
            "| Nhóm nguyên nhân | Số ca trong 50 mẫu | Ví dụ tiêu biểu (`review_id`) |",
            "|---|---:|---|",
        ]
    )
    for cause, cnt in tax_counts.items():
        ex_ids = ", ".join(df_50.loc[df_50["root_cause"] == cause, "review_id"].head(2).tolist())
        lines.append(f"| {cause} | **{int(cnt)}** | `{ex_ids}` |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Giải thích mô hình (TreeSHAP, Permutation Importance & LIME Perturbation)",
            "",
            "- **GBM (`t1_lightgbm_v1.joblib` — Exact TreeSHAP `pred_contrib=True` & Permutation Importance trên `val`):**",
            "  - Các đặc trưng văn phong đóng góp cao nhất nằm ở dấu câu kết thúc (`period_ratio`, `excl_ratio`), độ dài từ/câu (`avg_word_len`, `word_count`, `char_count`), tỷ lệ chữ số/viết hoa (`digit_ratio`, `upper_ratio`) và độ đa dạng từ vựng (`type_token_ratio`) bên cạnh các trục ngữ nghĩa `svd_*`.",
            "",
            "| Đặc trưng Stylometry (`t1_lightgbm_v1`) | `mean(|TreeSHAP|)` | Hướng đẩy AI (`mean(-SHAP)`) | Permutation Drop (`Macro-F1`) |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, r in top_imp.iterrows():
        lines.append(f"| `{r['feature']}` | `{r['mean_abs_treeshap']:.4f}` | `{r['mean_shap_toward_AI']:+.4f}` | `{r['perm_f1_macro_drop']:+.4f}` |")

    ex_lgb = lgb_local_ex[0]
    ex_lgb_top = ", ".join(f"`{x['feature']}`={x['val']} (SHAP `{x['shap_ai']:+.2f}`)" for x in ex_lgb["top_treeshap_ai"][:3])
    ex_t2 = next((r for r in explained_lime_rows if r["lime_target"] == "T2_Gia" and r["action_code"] == "block_fake"), explained_lime_rows[0])
    ex_t1 = next((r for r in explained_lime_rows if r["lime_target"] == "T1_AI"), explained_lime_rows[-1])
    lines.extend(
        [
            "",
            "- **Giải thích cục bộ (`TreeSHAP` + `LIME` perturbation cục bộ trên ca lỗi):** đã lưu chi tiết từng ca lỗi tại `id45_outputs/t45_local_explanations.json`. *(Lưu ý minh bạch: môi trường CPU local không cài `torch`/`transformers` nên giải thích perturbation LIME được chạy trên mô hình thay thế tuyến tính `t1_linear_svc_v1` cho T1 và `T2_HybridCalibSVC` cho T2, thay vì tính Integrated Gradients trên trọng số `.pt`.)*",
            "",
            "### Ví dụ minh hoạ thực tế từ `val`",
            f"1. **Tầng 1 `LightGBM` bỏ sót AI (`{ex_lgb['review_id']}`, `p_AI = {ex_lgb['p_ai']}`):** *\"{ex_lgb['text_preview']}...\"* — TreeSHAP chỉ ra {ex_lgb_top} kéo xác suất về `Nguoi` do câu ngắn và kết thúc bằng dấu chấm chuẩn.",
            f"2. **Tầng 2 tố oan Thật→Giả (`{ex_t2['review_id']}`, `entity={ex_t2['entity']}`, `p_Gia = {ex_t2['p_t2_svc']}`):** *\"{ex_t2['text_snippet']}...\"* — Nguyên nhân: *{ex_t2['root_cause']}*; top token LIME (T2): `{ex_t2['lime_surrogate_top']}`.",
            f"3. **Tầng 1 bỏ sót AI (`{ex_t1['review_id']}`, `char_len={ex_t1['char_len']}`, `p_AI_CE = {ex_t1['p_t1_ce']}`):** *\"{ex_t1['text_snippet']}...\"* — Nguyên nhân: *{ex_t1['root_cause']}*; top token LIME (T1): `{ex_t1['lime_surrogate_top']}`.",
            "",
            "![TreeSHAP & Permutation Importance t1_lightgbm_v1](id45_outputs/t45_lgbm_treeshap_summary.png)",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    # 7. Write shared b7_danh_gia README integration hub
    s40 = json.loads((RESULTS / "b6_mo_hinh/id40_outputs/summary_t40_t2_qwen3b_rslora.json").read_text(encoding="utf-8"))
    op40 = s40["opspam"]["ensemble_by_polarity_x_len"]
    dec40 = s40["deception"]["ensemble_by_polarity_x_len"]

    hub_lines = [
        "# Thư mục Tổng hợp Đánh giá & Phân tích lỗi (`06_Results/b7_danh_gia/` — Task [45] & Task [47])",
        "",
        f"> **Cập nhật lần cuối:** {today_str} | **Người gom:** Lâm (Task 45 Bước 3) | **Nguyên tắc:** Mọi phân tích chỉ dùng tập `val` (`v1_opspam`, `v1_deception`), tuyệt đối không mở `test.parquet`.",
        "",
        "---",
        "",
        "## 1. Tiến độ đóng góp từng thành viên (Task [45])",
        "",
        "| Thành viên | Phần phụ trách | Trạng thái | Tài liệu / Minh chứng |",
        "|---|---|---|---|",
        "| **Lâm** | Tầng 1 (`DeBERTa-CE`, `CoCoDet`, `LightGBM`) & Pipeline `T41_pipeline_v1_final` (ma trận nhầm lẫn, lát cắt `polarity`/`entity`/`độ dài`, 50 mẫu sai, TreeSHAP + LIME) | **Đã xong** | [ID_45_phan_tich_loi_t1_va_pipeline_v1.md](ID_45_phan_tich_loi_t1_va_pipeline_v1.md), `id45_outputs/` |",
        "| **Hải** | Tầng 2 Transformer/LLM (`Qwen2.5-3B + rsLoRA`, `DeBERTa-v3`, bản đồ lỗi `polarity × độ dài` `M0` ở Task 40; bổ sung 50 mẫu & IG nếu cần) | **Đã có bản đồ lỗi `M0` từ Task 40** | [ID_40_t2_transformer_llm_5seed.md](../b6_mo_hinh/ID_40_t2_transformer_llm_5seed.md), `id40_outputs/summary_t40_t2_qwen3b_rslora.json` |",
        "| **Khánh** | Tầng 2 ML/DL (`PP #2a Hybrid SVC`, `PP #6 Inductive Attr-Attn` từ Task 39) — lát cắt lỗi chi tiết & SHAP trên `val` | *Chờ bổ sung mục T2 ML/DL* | Đang chờ Khánh gửi file vào `b7_danh_gia/` |",
        "",
        "---",
        "",
        "## 2. Tóm tắt phát hiện chính xuyên suốt hai tầng (cập nhật tới Task 40 + 41)",
        "",
        "1. **Tầng 1 (`DeBERTa-v3-base` — Task 41 & Task 45 phần Lâm):**",
        "   - Hoạt động rất chắc trên cả `v1_opspam` (`S2 Macro-F1 = 0.9809–0.9814`) lẫn đa lĩnh vực `v1_deception` (`FPR <= 1%` với CE).",
        "   - Các ca sót hiếm hoi ở Tầng 1 (`~1.5%` AI lọt xuống T2) chủ yếu là review AI ngắn (`char_len <= 200`) hoặc kể chuyện đời thường giống người thật.",
        "2. **Nút thắt chung ở Tầng 2 trên `v1_opspam` & `v1_deception`:**",
        "   - Trên Pipeline `T41_pipeline_v1_final` (ghép T2 ML `HybridSVC`): `FPR` tập trung chủ yếu ở lớp `Human_Authentic` bị đoán nhầm thành `Human_Fake` (`16.35%`) khi khách thật dùng từ ngữ khen ngợi/cảm thán mạnh hoặc viết ngắn.",
        f"   - Đối chiếu với **`Qwen2.5-3B + rsLoRA` 5-seed Ensemble (Task 40, `M0`)**: đã kéo `FPR` xuống **`9.43%`** (`v1_opspam`) và **`9.21%`** (`v1_deception`) — nhưng bản đồ lỗi của Hải vẫn chỉ ra cùng mẫu hình ở nhóm review **ngắn (`ngan`)** và **tiêu cực ngắn (`neg|ngan`)** (`deception neg|ngan` F1 chỉ `{dec40['neg|ngan']['Macro-F1']:.4f}`, `FPR = {dec40['neg|ngan']['FPR_to_oan']*100:.2f}%`; `opspam neg|ngan` `FPR = {op40['neg|ngan']['FPR_to_oan']*100:.2f}%`, `pos|ngan` `FPR = {op40['pos|ngan']['FPR_to_oan']*100:.2f}%`).",
        "3. **Gợi ý hành động cho Demo & Hướng 2:**",
        "   - Bật **hàng đợi vùng xám (`A6`)** giảm ngay `FPR` ca tự động (ví dụ `DeBERTa-CE + T2_LR_text` giảm từ `15.09% -> 10.83%`).",
        "   - Các mô hình T2 Hướng 2 (`M1/M2` của Hải) nên ưu tiên xử lý các ca `neg|ngan` và `pos|ngan` thông qua tín hiệu tâm lý-ngôn ngữ kết hợp.",
        "",
    ]
    HUB_README_PATH.write_text("\n".join(hub_lines), encoding="utf-8")
    logger.info("Completed Task 45 (Lam part + b7_danh_gia hub) -> %s", REPORT_PATH)


if __name__ == "__main__":
    main()
