"""Task 45 (v1 — Phan Khanh): Val Error Analysis, 50-Sample Taxonomy & Explanations for Tier-2 ML/DL.

Usage (from repository root):
    python 03_SourceCode/scripts/14_task45_t2_mldl_error_analysis_v1.py

Analyzes ONLY locked `val` splits (`v1_opspam` N=319 S1, `v1_deception` N=566; NEVER opens `test.parquet`):
1. Evaluates 5-seed ensembles (Task 39 locked checkpoints) of Top-2 Tier-2 ML/DL:
   - `PP #2a Hybrid CalibLinearSVC` (seeds 2026..2030)
   - `PP #6 Inductive Attr-Attn DL` (seeds 2026..2030, extracting branch attention weights `w_lex`, `w_psy`)
   Plus `PP #2b Hybrid LightGBM` (Task 32 locked checkpoint) for native TreeSHAP + Permutation Importance.
2. Error breakdowns by `polarity`, OpSpam `entity`, length tercile (`ngan`, `trung_binh`, `dai` cut on `train`),
   `polarity x len_bin`, `v1_deception` `domain`, model disagreement (`#2a` vs `#6`), and `A6` grey-zone impact.
3. Selects & categorizes 50 misclassified `val` samples (25 `v1_opspam` + 25 `v1_deception`) with Psycholinguistic
   diagnostics + LIME token perturbations.
4. Exports CSV/JSON/PNG outputs to `06_Results/b7_danh_gia/id45_t2_outputs/` (never commits `.parquet`/`.joblib`).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

if "optuna" not in sys.modules:
    sys.modules["optuna"] = types.ModuleType("optuna")

from src.config import seed as cfg_seed, stability_seeds  # noqa: E402
from src.eval import evaluate  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.models.tier2 import load_v1_tier2_split, sha256_file  # noqa: E402
from src.models.tier2.features import PSYLING_SPLITE_TEXT_COLS, extract_dense_tier2_features  # noqa: E402
from src.paths import MODEL, RESULTS  # noqa: E402
from src.serve.preprocess import preprocess  # noqa: E402

SEED = int(cfg_seed())
SEEDS = list(stability_seeds())
OUT_DIR = RESULTS / "b7_danh_gia" / "id45_t2_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCK_5SEED_PATH = MODEL / "tier2" / "stability_5seed_lock.json"
CKPT_ROOT = MODEL.parent
logger = get_logger("task45_t2_v1")


def _assign_len_bin(lengths: pd.Series, cuts: list[float]) -> pd.Series:
    c1, c2 = float(cuts[0]), float(cuts[1])
    return pd.Series(
        np.where(lengths <= c1, "ngan", np.where(lengths <= c2, "trung_binh", "dai")),
        index=lengths.index,
    )


def _compute_binary_metrics(review_ids: np.ndarray, y_true: np.ndarray, p_gia: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = np.where(p_gia >= threshold, "Gia", "That")
    df_eval = pd.DataFrame({"review_id": review_ids, "y_true": y_true, "p": p_gia, "y_pred": y_pred})
    res = evaluate(df_eval, pos_label="Gia")
    tp, fp, fn, tn = res["tp_fp_fn_tn"]
    f1_cls = res["f1_tung_lop"]
    return {
        "n": int(len(y_true)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "MacroF1": round(float(res["Macro-F1"]), 6),
        "F1_That": round(float(f1_cls["That"]), 6),
        "F1_Gia": round(float(f1_cls["Gia"]), 6),
        "Recall_Gia": round(float(res["Recall"]), 6),
        "FPR_to_oan": round(float(res["FPR_to_oan"]), 6),
        "ROC_AUC": round(float(res["ROC-AUC"]), 6),
        "PR_AUC": round(float(res["PR-AUC"]), 6),
        "ECE": round(float(res["ECE"]), 6),
    }


def _slice_stats(df: pd.DataFrame, slice_col: str, benchmark: str, model_name: str, p_col: str, pred_col: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, grp in df.groupby(slice_col, dropna=False, sort=True):
        yt = grp["y_true"].to_numpy()
        yp = grp[pred_col].to_numpy()
        p = grp[p_col].to_numpy(dtype=float)
        n = int(len(grp))
        errors = int((yt != yp).sum())
        auth = grp[grp["y_true"] == "That"]
        fake = grp[grp["y_true"] == "Gia"]
        n_fp = int((auth[pred_col] == "Gia").sum())
        n_fn = int((fake[pred_col] == "That").sum())
        fpr = round(float(n_fp / len(auth)), 6) if len(auth) else None
        rec = round(float(1.0 - n_fn / len(fake)), 6) if len(fake) else None
        f1_that = 0.0
        f1_gia = 0.0
        macro_f1 = None
        if len(auth) and len(fake):
            from sklearn import metrics as skm

            f1_that = float(skm.f1_score(yt == "That", yp == "That", zero_division=0))
            f1_gia = float(skm.f1_score(yt == "Gia", yp == "Gia", zero_division=0))
            macro_f1 = round(0.5 * (f1_that + f1_gia), 6)
        rows.append(
            {
                "benchmark": benchmark,
                "model": model_name,
                "slice_col": slice_col,
                "slice_val": str(key),
                "n": n,
                "n_auth": int(len(auth)),
                "n_fake": int(len(fake)),
                "errors": errors,
                "error_rate": round(errors / max(n, 1), 6),
                "n_fp_auth_to_gia": n_fp,
                "fpr_to_oan": fpr,
                "n_fn_fake_to_that": n_fn,
                "recall_gia": rec,
                "macro_f1": macro_f1,
                "mean_p_gia": round(float(np.mean(p)), 6),
            }
        )
    return rows


def _verify_and_predict_5seed(
    benchmark: str,
    model_key: str,
    raw_val: pd.DataFrame,
    lock_doc: dict[str, Any],
) -> tuple[np.ndarray, list[Any], dict[str, Any]]:
    """Load 5 locked checkpoints, verify SHA-256, and average `predict_proba` + attention weights (if #6)."""
    probs_all: list[np.ndarray] = []
    models: list[Any] = []
    attn_list: list[np.ndarray] = []
    sha_checked: list[str] = []

    for seed in SEEDS:
        entry_key = f"{benchmark}_{model_key}_seed{seed}"
        info = lock_doc[entry_key]
        ckpt_path = CKPT_ROOT / info["checkpoint_file"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing locked checkpoint: {ckpt_path}")
        actual_sha = sha256_file(ckpt_path)
        if actual_sha != info["checkpoint_sha256"]:
            raise ValueError(f"SHA mismatch for {entry_key}: expected {info['checkpoint_sha256']}, got {actual_sha}")
        sha_checked.append(actual_sha[:12])

        clf = joblib.load(ckpt_path)
        p_gia = clf.predict_proba(raw_val)[:, 1].astype(float)
        probs_all.append(p_gia)
        models.append(clf)

        if model_key == "pp6_inductive_attr":
            w = clf.model.last_branch_weights_.detach().cpu().numpy().astype(float)
            attn_list.append(w)

    p_mean = np.mean(np.vstack(probs_all), axis=0)
    extra: dict[str, Any] = {"sha_prefixes": sha_checked}
    if attn_list:
        w_mean = np.mean(np.stack(attn_list, axis=0), axis=0)  # (N, 2) -> (w_lex, w_psy)
        extra["w_lex"] = w_mean[:, 0]
        extra["w_psy"] = w_mean[:, 1]
    return p_mean, models, extra


def _extract_svc_linear_weights(benchmark: str, svc_model: Any) -> pd.DataFrame:
    """Average primal LinearSVC weights over CalibratedClassifierCV folds for human interpretation."""
    enc = svc_model.encoder
    word_names = [f"word__{t}" for t in enc.vec_word.get_feature_names_out()]
    char_names = [f"char__{t}" for t in enc.vec_char.get_feature_names_out()]
    dense_names = [f"dense__{c}" for c in enc.dense_cols_]
    feat_names = word_names + char_names + dense_names

    coefs = []
    for cc in svc_model.clf.calibrated_classifiers_:
        est = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
        coefs.append(np.asarray(est.coef_, dtype=float).ravel())
    w_mean = np.mean(np.vstack(coefs), axis=0)

    n_word = len(word_names)
    n_char = len(char_names)
    rows: list[dict[str, Any]] = []
    for idx, fname in enumerate(feat_names):
        if idx < n_word:
            grp = "TFIDF_Word"
        elif idx < n_word + n_char:
            grp = "TFIDF_Char"
        else:
            grp = "PsyLing_SpLite"
        rows.append(
            {
                "benchmark": benchmark,
                "feature": fname,
                "group": grp,
                "weight_gia": round(float(w_mean[idx]), 6),
                "abs_weight": round(float(abs(w_mean[idx])), 6),
            }
        )
    df = pd.DataFrame(rows).sort_values("abs_weight", ascending=False).reset_index(drop=True)
    # Keep top 80 lexical + all 22 PsyLing/SpLite so CSV stays compact & informative
    top_lex = df[df["group"] != "PsyLing_SpLite"].head(80)
    all_psy = df[df["group"] == "PsyLing_SpLite"]
    return pd.concat([all_psy, top_lex], ignore_index=True).sort_values(["group", "abs_weight"], ascending=[True, False])


def _compute_pp2b_treeshap_and_perm(benchmark: str, raw_val: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Run exact TreeSHAP (`pred_contrib=True`) + Permutation Importance (`f1_macro`) on `PP #2b Hybrid LightGBM`."""
    ckpt_path = MODEL / "tier2" / f"v1_{benchmark}_pp2b_hybrid_lgbm.joblib"
    m_lgb = joblib.load(ckpt_path)
    feats = m_lgb.encoder.transform(raw_val)
    X_dense = feats["dense"]
    probs = m_lgb.model.predict_proba(X_dense)[:, 1].astype(float)
    y_true = raw_val["y_t2"].to_numpy()
    y_bin = (y_true == "Gia").astype(int)
    metrics_row = _compute_binary_metrics(raw_val["review_id"].to_numpy(), y_true, probs)

    # Exact TreeSHAP in log-odds space for class 1 ('Gia')
    contrib = m_lgb.model.booster_.predict(X_dense, pred_contrib=True)[:, :-1]
    n_w = m_lgb.encoder.svd_word.n_components
    n_c = m_lgb.encoder.svd_char.n_components
    feat_names = (
        [f"svd_word_{i}" for i in range(n_w)]
        + [f"svd_char_{i}" for i in range(n_c)]
        + list(m_lgb.encoder.dense_cols_)
    )
    assert len(feat_names) == X_dense.shape[1]

    perm = permutation_importance(
        m_lgb.model,
        X_dense,
        y_bin,
        scoring="f1_macro",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )

    mean_abs_shap = np.mean(np.abs(contrib), axis=0)
    mean_signed_gia = np.mean(contrib, axis=0)
    rows = []
    for idx, fname in enumerate(feat_names):
        if fname.startswith("psy_") or fname.startswith("spl_"):
            grp = "PsyLing_SpLite"
        else:
            grp = "TFIDF_SVD"
        rows.append(
            {
                "benchmark": benchmark,
                "feature": fname,
                "group": grp,
                "mean_abs_treeshap": round(float(mean_abs_shap[idx]), 6),
                "mean_shap_toward_Gia": round(float(mean_signed_gia[idx]), 6),
                "perm_f1_macro_drop": round(float(perm.importances_mean[idx]), 6),
                "perm_std": round(float(perm.importances_std[idx]), 6),
            }
        )
    df_imp = pd.DataFrame(rows).sort_values("mean_abs_treeshap", ascending=False).reset_index(drop=True)

    # Local TreeSHAP examples on PP #2b misclassified val samples
    y_pred = np.where(probs >= 0.5, "Gia", "That")
    err_idx = np.flatnonzero(y_pred != y_true)
    # Pick up to 2 FP (That->Gia) and 2 FN (Gia->That)
    fp_idx = [i for i in err_idx if y_true[i] == "That"][:2]
    fn_idx = [i for i in err_idx if y_true[i] == "Gia"][:2]
    local_lgb: list[dict[str, Any]] = []
    for i in fp_idx + fn_idx:
        row_c = contrib[i]
        # Top absolute SHAP features across all 118 + top PsyLing features
        top_all = np.argsort(-np.abs(row_c))[:5]
        psy_offset = n_w + n_c
        top_psy = psy_offset + np.argsort(-np.abs(row_c[psy_offset:]))[:4]
        local_lgb.append(
            {
                "benchmark": benchmark,
                "review_id": str(raw_val.iloc[i]["review_id"]),
                "polarity": str(raw_val.iloc[i]["polarity"]),
                "domain": str(raw_val.iloc[i]["domain"]),
                "entity": str(raw_val.iloc[i].get("entity", "")),
                "y_true": str(y_true[i]),
                "y_pred_pp2b": str(y_pred[i]),
                "p_gia_pp2b": round(float(probs[i]), 4),
                "top_treeshap_all": [
                    {"feature": feat_names[j], "val": round(float(X_dense[i, j]), 4), "shap_gia": round(float(row_c[j]), 4)}
                    for j in top_all
                ],
                "top_treeshap_psyling": [
                    {"feature": feat_names[j], "val": round(float(X_dense[i, j]), 4), "shap_gia": round(float(row_c[j]), 4)}
                    for j in top_psy
                ],
                "text_preview": str(raw_val.iloc[i]["text"])[:180].replace("\n", " "),
            }
        )
    return df_imp, metrics_row, local_lgb


def _lime_explain_t2(text: str, predict_gia_fn, n_samples: int = 120, rng_seed: int = SEED) -> list[dict[str, Any]]:
    """Local LIME token perturbation explainer targeting p(Gia)."""
    words = text.split()
    if len(words) < 3:
        return []
    unique_toks: list[str] = []
    seen: set[str] = set()
    for w in words:
        wl = w.lower().strip(".,!?;:\"'()[]{}")
        if wl and wl not in seen:
            seen.add(wl)
            unique_toks.append(wl)
    if len(unique_toks) > 28:
        unique_toks = unique_toks[:28]
    m = len(unique_toks)
    tok_to_idx = {t: i for i, t in enumerate(unique_toks)}

    rng = np.random.default_rng(rng_seed)
    masks = np.ones((n_samples, m), dtype=float)
    perturbed = [text]
    for i in range(1, n_samples):
        keep = rng.binomial(1, 0.72, size=m).astype(float)
        if keep.sum() == 0:
            keep[int(rng.integers(0, m))] = 1.0
        masks[i] = keep
        kept_words = []
        for w in words:
            wl = w.lower().strip(".,!?;:\"'()[]{}")
            idx = tok_to_idx.get(wl)
            if idx is None or keep[idx] == 1.0:
                kept_words.append(w)
        perturbed.append(" ".join(kept_words) if kept_words else words[0])

    probs = predict_gia_fn(perturbed)
    dists = np.sum(1.0 - masks, axis=1) / max(m, 1)
    weights = np.exp(-(dists ** 2) / 0.25)
    reg = Ridge(alpha=1.0, random_state=rng_seed)
    reg.fit(masks, probs, sample_weight=weights)
    ranked = sorted(zip(unique_toks, reg.coef_), key=lambda kv: -abs(kv[1]))[:6]
    return [{"token": tok, "lime_weight_gia": round(float(val), 4)} for tok, val in ranked]


def _classify_t2_root_cause(row: pd.Series, psy: dict[str, float]) -> str:
    yt = str(row["y_true"])
    p2a = float(row["p_2a_ens"])
    p6 = float(row["p_6_ens"])
    yp_primary = "Gia" if p2a >= 0.5 else "That"
    domain = str(row["domain"])
    len_bin = str(row["len_bin"])
    sup = float(psy.get("psy_superlative_ratio", 0.0))
    tmp = float(psy.get("psy_temporal_real_ratio", 0.0))
    p1sg = float(psy.get("psy_pron_1sg_ratio", 0.0))
    excl = float(psy.get("spl_excl_ratio", 0.0))
    in_grey = abs(p2a - 0.5) <= 0.10

    if yt == "That" and yp_primary == "Gia":
        if domain in {"doctor", "restaurant"} and in_grey:
            return "T2_FP_Domain_Grey (lech mien bac si/nha hang & vung xam)"
        if domain in {"doctor", "restaurant"}:
            return "T2_FP_Domain_Shift (khach that mien doctor/restaurant dung cum khen chung)"
        if sup >= 0.025 or excl >= 0.012:
            return "T2_FP_Superlative_Excl (khach that khen cuc doan / nhieu dau cham than)"
        if len_bin == "ngan":
            return "T2_FP_Short_NoAnchor (review that ngan thieu neo chi tiet khong/thoi gian)"
        return "T2_FP_Affective_Prose (khach ke cam xuc chung giong khuon mau PR)"

    if yt == "Gia" and yp_primary == "That":
        if tmp >= 0.02 or p1sg >= 0.055:
            return "T2_FN_Mimic_1sg_Temporal (review gia gia lap ngoi 1 + moc thoi gian that)"
        if domain in {"doctor", "restaurant"}:
            return "T2_FN_Domain_Neutral (review gia mien doctor/nha hang viet tiet che)"
        if in_grey:
            return "T2_FN_Grey_Boundary (review gia o vung xam 0.40-0.50 can hang doi A6)"
        return "T2_FN_Measured_Narrative (review gia van phong trung tinh it tu cuc doan)"

    # Disagreement / PP #6 solo error
    if yt == "That":
        return "PP6_Solo_FP_AttrAttn (rieng PP#6 to oan That->Gia trong khi #2a dung)"
    return "PP6_Solo_FN_AttrAttn (rieng PP#6 bo sot Gia->That trong khi #2a dung)"


def _plot_all(
    eval_dfs: dict[str, pd.DataFrame],
    slices_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    df_50: pd.DataFrame,
    attn_summary: pd.DataFrame,
) -> None:
    # Figure 1: Confusion Matrices (#2a on OpSpam & Deception) + Slices (Entity/Domain + Polarity x LenBin)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=155)

    for col_idx, (bench, title_lbl) in enumerate([("v1_opspam", "v1_opspam (S1 N=319)"), ("v1_deception", "v1_deception (N=566)")]):
        ax = axes[0, col_idx]
        df_b = eval_dfs[bench]
        labels = ["That", "Gia"]
        mat = np.zeros((2, 2), dtype=int)
        for i, lt in enumerate(labels):
            for j, lp in enumerate(labels):
                mat[i, j] = int(((df_b["y_true"] == lt) & (df_b["y_pred_2a"] == lp)).sum())
        norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["That (Pred)", "Gia (Pred)"], fontsize=9)
        ax.set_yticklabels(["That (True)", "Gia (True)"], fontsize=9)
        ax.set_title(f"PP #2a (5-seed Ens) Confusion - {title_lbl}", fontsize=10.5, fontweight="bold")
        for i in range(2):
            for j in range(2):
                tc = "white" if norm[i, j] > 0.55 else "#0F172A"
                ax.text(j, i, f"{mat[i, j]}\n({norm[i, j]*100:.1f}%)", ha="center", va="center", color=tc, fontsize=9.5)

    # Panel C: OpSpam entity + Deception domain FPR comparison (#2a vs #6)
    ax_c = axes[1, 0]
    ent_2a = slices_df[(slices_df["benchmark"] == "v1_opspam") & (slices_df["slice_col"] == "entity") & (slices_df["model"] == "PP2a_5seed_ens")].copy()
    ent_6 = slices_df[(slices_df["benchmark"] == "v1_opspam") & (slices_df["slice_col"] == "entity") & (slices_df["model"] == "PP6_5seed_ens")].copy()
    dom_2a = slices_df[(slices_df["benchmark"] == "v1_deception") & (slices_df["slice_col"] == "domain") & (slices_df["model"] == "PP2a_5seed_ens")].copy()
    dom_6 = slices_df[(slices_df["benchmark"] == "v1_deception") & (slices_df["slice_col"] == "domain") & (slices_df["model"] == "PP6_5seed_ens")].copy()

    cat_labels = [f"Op:{v}" for v in ent_2a["slice_val"]] + [f"Dec:{v}" for v in dom_2a["slice_val"]]
    vals_2a = list(ent_2a["fpr_to_oan"] * 100) + list(dom_2a["fpr_to_oan"] * 100)
    vals_6 = list(ent_6["fpr_to_oan"] * 100) + list(dom_6["fpr_to_oan"] * 100)
    x = np.arange(len(cat_labels))
    ax_c.bar(x - 0.18, vals_2a, width=0.36, color="#2563EB", alpha=0.9, label="PP #2a (5-seed Ens)")
    ax_c.bar(x + 0.18, vals_6, width=0.36, color="#0D9488", alpha=0.9, label="PP #6 Attr-Attn (5-seed Ens)")
    ax_c.axhline(10.0, color="#DC2626", linestyle="--", linewidth=1.2, label="KPI-03 ceiling (10%)")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(cat_labels, rotation=20, ha="right", fontsize=8.5)
    ax_c.set_ylabel("FPR to oan That -> Gia (%)")
    ax_c.set_title("FPR theo khach san (OpSpam) & linh vuc (Deception)", fontsize=10.5, fontweight="bold")
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(fontsize=8)

    # Panel D: Error rate by polarity_lenbin across both benchmarks (PP #2a)
    ax_d = axes[1, 1]
    pl_op = slices_df[(slices_df["benchmark"] == "v1_opspam") & (slices_df["slice_col"] == "pol_len") & (slices_df["model"] == "PP2a_5seed_ens")].copy()
    pl_dec = slices_df[(slices_df["benchmark"] == "v1_deception") & (slices_df["slice_col"] == "pol_len") & (slices_df["model"] == "PP2a_5seed_ens")].copy()
    merged_pl = pl_op[["slice_val", "error_rate"]].merge(
        pl_dec[["slice_val", "error_rate"]], on="slice_val", how="outer", suffixes=("_op", "_dec")
    )
    order = ["neg|ngan", "neg|trung_binh", "neg|dai", "pos|ngan", "pos|trung_binh", "pos|dai"]
    merged_pl["ord"] = merged_pl["slice_val"].map({k: i for i, k in enumerate(order)})
    merged_pl = merged_pl.sort_values("ord")
    x4 = np.arange(len(merged_pl))
    ax_d.bar(x4 - 0.18, merged_pl["error_rate_op"] * 100, width=0.36, color="#3B82F6", label="v1_opspam (PP #2a)")
    ax_d.bar(x4 + 0.18, merged_pl["error_rate_dec"] * 100, width=0.36, color="#F59E0B", label="v1_deception (PP #2a)")
    ax_d.set_xticks(x4)
    ax_d.set_xticklabels(merged_pl["slice_val"], rotation=20, ha="right", fontsize=8.5)
    ax_d.set_ylabel("Ty le loi chung (%)")
    ax_d.set_title("Ban do loi PP #2a theo Polarity x Do dai (val)", fontsize=10.5, fontweight="bold")
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)
    ax_d.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t45_t2_confusion_and_slices.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Native TreeSHAP + Permutation Importance for PP #2b Hybrid LightGBM
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=155)
    op_top = imp_df[imp_df["benchmark"] == "v1_opspam"].head(14).iloc[::-1]
    colors1 = ["#10B981" if g == "PsyLing_SpLite" else "#2563EB" for g in op_top["group"]]
    ax1.barh(op_top["feature"], op_top["mean_abs_treeshap"], color=colors1, alpha=0.9)
    ax1.set_xlabel("mean(|TreeSHAP|) (log-odds toward Gia)")
    ax1.set_title("A. PP #2b LightGBM Top-14 TreeSHAP (v1_opspam val)", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    psy_op = imp_df[(imp_df["benchmark"] == "v1_opspam") & (imp_df["group"] == "PsyLing_SpLite")].set_index("feature")
    psy_dec = imp_df[(imp_df["benchmark"] == "v1_deception") & (imp_df["group"] == "PsyLing_SpLite")].set_index("feature")
    psy_join = psy_op[["mean_abs_treeshap", "perm_f1_macro_drop"]].join(
        psy_dec[["mean_abs_treeshap", "perm_f1_macro_drop"]], lsuffix="_op", rsuffix="_dec"
    )
    psy_top12 = psy_join.sort_values("mean_abs_treeshap_op", ascending=True).tail(12)
    y2 = np.arange(len(psy_top12))
    ax2.barh(y2 - 0.18, psy_top12["mean_abs_treeshap_op"], height=0.36, color="#10B981", label="v1_opspam")
    ax2.barh(y2 + 0.18, psy_top12["mean_abs_treeshap_dec"], height=0.36, color="#F59E0B", label="v1_deception")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(psy_top12.index, fontsize=8.5)
    ax2.set_xlabel("mean(|TreeSHAP|)")
    ax2.set_title("B. Top-12 PsyLing/SpLite TreeSHAP: OpSpam vs Deception", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t45_t2_lgbm_treeshap_summary.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: PP #6 Attention weights & 50-sample Root-Cause Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.2), dpi=155, gridspec_kw={"width_ratios": [1.0, 1.35]})
    att_sub = attn_summary[attn_summary["slice_col"] == "outcome"].copy()
    short_out = {"Correct": "Dung", "FN_Gia_to_That": "FN(Gia->That)", "FP_Auth_to_Gia": "FP(That->Gia)"}
    att_labels = [f"{r['benchmark'].replace('v1_', '')}\n{short_out.get(str(r['slice_val']), r['slice_val'])}" for _, r in att_sub.iterrows()]
    xa = np.arange(len(att_labels))
    ax1.bar(xa, att_sub["mean_w_lex"] * 100, width=0.52, color="#2563EB", label="Lexical SVD branch (w_lex %)")
    ax1.bar(xa, att_sub["mean_w_psy"] * 100, bottom=att_sub["mean_w_lex"] * 100, width=0.52, color="#10B981", label="PsyLing/SpLite branch (w_psy %)")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(att_labels, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Attention weight (%)")
    ax1.set_title("A. PP #6 Attention Fusion (Dung vs Sai tren val)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower right")

    tc = df_50["root_cause"].value_counts().iloc[::-1]
    short_labels = [str(c).split(" (", 1)[0] for c in tc.index]
    ax2.barh(short_labels, tc.values, color="#6366F1", alpha=0.9)
    for yi, val in enumerate(tc.values):
        ax2.text(val + 0.15, yi, str(int(val)), va="center", fontsize=8.5, color="#1E293B")
    ax2.set_xlim(0, max(tc.values) + 1.5)
    ax2.set_xlabel("So ca trong 50 mau sai T2 ML/DL")
    ax2.set_title("B. Phan nhom nguyen nhan 50 mau sai T2 (25 OpSpam + 25 Deception)", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t45_t2_attr_attention_and_causes.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    lock_doc = json.loads(LOCK_5SEED_PATH.read_text(encoding="utf-8"))
    cm_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    grey_rows: list[dict[str, Any]] = []
    attn_rows: list[dict[str, Any]] = []
    imp_parts: list[pd.DataFrame] = []
    svc_weight_parts: list[pd.DataFrame] = []
    lgb_local_all: list[dict[str, Any]] = []
    eval_dfs: dict[str, pd.DataFrame] = {}
    rep_svc_models: dict[str, Any] = {}
    rep_attr_models: dict[str, list[Any]] = {}
    disagree_rows: list[dict[str, Any]] = []

    for benchmark in ("v1_opspam", "v1_deception"):
        raw_tr, _, _ = load_v1_tier2_split(benchmark, "train")
        raw_val, _, val_meta = load_v1_tier2_split(benchmark, "val")
        cuts = list(np.quantile(raw_tr["text"].astype(str).str.len(), [1 / 3, 2 / 3]))
        logger.info("%s val N=%d (sha=%s), train len cuts=[%.1f, %.1f]", benchmark, len(raw_val), val_meta["sha256"][:12], cuts[0], cuts[1])

        p_2a, svc_models, info_2a = _verify_and_predict_5seed(benchmark, "pp2a_hybrid_svc", raw_val, lock_doc)
        p_6, attr_models, info_6 = _verify_and_predict_5seed(benchmark, "pp6_inductive_attr", raw_val, lock_doc)
        rep_svc_models[benchmark] = svc_models[2]  # seed=2028
        rep_attr_models[benchmark] = attr_models

        # TreeSHAP + Perm Importance on PP #2b Hybrid LightGBM
        df_imp_b, metrics_2b, local_2b = _compute_pp2b_treeshap_and_perm(benchmark, raw_val)
        imp_parts.append(df_imp_b)
        lgb_local_all.extend(local_2b)

        # SVC primal linear weights (representative seed 2028)
        svc_weight_parts.append(_extract_svc_linear_weights(benchmark, svc_models[2]))

        # Assemble per-sample val evaluation frame
        df_b = raw_val[["review_id", "domain", "polarity", "text", "y_t2"]].copy()
        df_b["entity"] = raw_val["entity"].astype(str) if "entity" in raw_val.columns else raw_val["domain"].astype(str)
        df_b["y_true"] = df_b["y_t2"].astype(str)
        df_b["char_len"] = df_b["text"].astype(str).str.len()
        df_b["len_bin"] = _assign_len_bin(df_b["char_len"], cuts)
        df_b["pol_len"] = df_b["polarity"].astype(str) + "|" + df_b["len_bin"].astype(str)
        df_b["dom_pol"] = df_b["domain"].astype(str) + "|" + df_b["polarity"].astype(str)
        df_b["p_2a_ens"] = p_2a
        df_b["y_pred_2a"] = np.where(p_2a >= 0.5, "Gia", "That")
        df_b["p_6_ens"] = p_6
        df_b["y_pred_6"] = np.where(p_6 >= 0.5, "Gia", "That")
        df_b["w_lex_mean"] = info_6["w_lex"]
        df_b["w_psy_mean"] = info_6["w_psy"]
        df_b["outcome_6"] = np.where(df_b["y_pred_6"] == df_b["y_true"], "Correct", np.where(df_b["y_true"] == "That", "FP_Auth_to_Gia", "FN_Gia_to_That"))
        eval_dfs[benchmark] = df_b

        # Overall confusion matrices
        m_2a = _compute_binary_metrics(df_b["review_id"].to_numpy(), df_b["y_true"].to_numpy(), p_2a)
        m_6 = _compute_binary_metrics(df_b["review_id"].to_numpy(), df_b["y_true"].to_numpy(), p_6)
        cm_rows.append({"benchmark": benchmark, "model": "PP2a_HybridSVC_5seed_ens", **m_2a})
        cm_rows.append({"benchmark": benchmark, "model": "PP6_InductiveAttr_5seed_ens", **m_6})
        cm_rows.append({"benchmark": benchmark, "model": "PP2b_HybridLGBM_tuned_t32", **metrics_2b})

        # Model agreement/complementarity
        right_2a = df_b["y_pred_2a"] == df_b["y_true"]
        right_6 = df_b["y_pred_6"] == df_b["y_true"]
        disagree_rows.append(
            {
                "benchmark": benchmark,
                "n_val": int(len(df_b)),
                "both_correct": int((right_2a & right_6).sum()),
                "both_wrong": int((~right_2a & ~right_6).sum()),
                "only_pp2a_correct": int((right_2a & ~right_6).sum()),
                "only_pp6_correct": int((~right_2a & right_6).sum()),
                "union_correct_pct": round(float((right_2a | right_6).mean()) * 100, 2),
                "oracle_error_reduction": int((~right_2a & right_6).sum()),
            }
        )

        # Stratified error slices
        slice_cols = ["polarity", "len_bin", "pol_len", "domain", "dom_pol"]
        if benchmark == "v1_opspam":
            slice_cols.append("entity")
        for model_label, p_c, pred_c in [("PP2a_5seed_ens", "p_2a_ens", "y_pred_2a"), ("PP6_5seed_ens", "p_6_ens", "y_pred_6")]:
            for sc in slice_cols:
                slice_rows.extend(_slice_stats(df_b, sc, benchmark, model_label, p_c, pred_c))

        # Grey-zone A6 impact across margins
        for model_label, p_c, pred_c in [("PP2a_5seed_ens", "p_2a_ens", "y_pred_2a"), ("PP6_5seed_ens", "p_6_ens", "y_pred_6")]:
            for margin in (0.0, 0.05, 0.10, 0.15):
                is_q = np.abs(df_b[p_c].to_numpy() - 0.5) <= margin if margin > 0 else np.zeros(len(df_b), dtype=bool)
                auto_df = df_b[~is_q]
                auth_a = auto_df[auto_df["y_true"] == "That"]
                auto_fpr = float((auth_a[pred_c] == "Gia").mean()) if len(auth_a) else 0.0
                err_all = (df_b[pred_c] != df_b["y_true"]).to_numpy()
                err_caught = int((err_all & is_q).sum())
                from sklearn import metrics as skm

                auto_f1 = float(skm.f1_score(auto_df["y_true"] == "Gia", auto_df[pred_c] == "Gia", average="macro", zero_division=0)) if len(auto_df) else 0.0
                grey_rows.append(
                    {
                        "benchmark": benchmark,
                        "model": model_label,
                        "margin": margin,
                        "n_total": int(len(df_b)),
                        "n_queued": int(is_q.sum()),
                        "queue_rate_pct": round(float(is_q.mean()) * 100, 2),
                        "auto_n": int(len(auto_df)),
                        "auto_fpr_pct": round(auto_fpr * 100, 2),
                        "auto_macro_f1": round(auto_f1, 4),
                        "errors_total": int(err_all.sum()),
                        "errors_queued": err_caught,
                        "errors_caught_pct": round(100.0 * err_caught / max(int(err_all.sum()), 1), 2),
                    }
                )

        # PP #6 attention summary across slices
        for sc in ("outcome_6", "domain", "len_bin"):
            sc_name = "outcome" if sc == "outcome_6" else sc
            for k, grp in df_b.groupby(sc, sort=True):
                attn_rows.append(
                    {
                        "benchmark": benchmark,
                        "slice_col": sc_name,
                        "slice_val": str(k),
                        "n": int(len(grp)),
                        "mean_w_lex": round(float(grp["w_lex_mean"].mean()), 6),
                        "mean_w_psy": round(float(grp["w_psy_mean"].mean()), 6),
                        "std_w_psy": round(float(grp["w_psy_mean"].std(ddof=1)) if len(grp) > 1 else 0.0, 6),
                    }
                )

    # Export tables
    pd.DataFrame(cm_rows).to_csv(OUT_DIR / "t45_t2_confusion_matrices.csv", index=False, encoding="utf-8")
    slices_df = pd.DataFrame(slice_rows)
    slices_df.to_csv(OUT_DIR / "t45_t2_slice_breakdowns.csv", index=False, encoding="utf-8")
    pd.DataFrame(grey_rows).to_csv(OUT_DIR / "t45_t2_greyzone_impact.csv", index=False, encoding="utf-8")
    pd.DataFrame(disagree_rows).to_csv(OUT_DIR / "t45_t2_model_agreement.csv", index=False, encoding="utf-8")
    imp_df = pd.concat(imp_parts, ignore_index=True)
    imp_df.to_csv(OUT_DIR / "t45_t2_lgbm_shap_and_perm.csv", index=False, encoding="utf-8")
    pd.concat(svc_weight_parts, ignore_index=True).to_csv(OUT_DIR / "t45_t2_svc_linear_weights.csv", index=False, encoding="utf-8")
    attn_df = pd.DataFrame(attn_rows)
    attn_df.to_csv(OUT_DIR / "t45_t2_attr_attention_summary.csv", index=False, encoding="utf-8")

    # Select 50 misclassified samples across both benchmarks (25 v1_opspam + 25 v1_deception)
    picked_parts: list[pd.DataFrame] = []
    for bench, quotas in [
        ("v1_opspam", [("fp_2a", 12), ("fn_2a", 8), ("solo_6", 5)]),
        ("v1_deception", [("fp_2a", 12), ("fn_2a", 8), ("solo_6", 5)]),
    ]:
        df_b = eval_dfs[bench].copy()
        df_b["benchmark"] = bench
        err_any = df_b[(df_b["y_pred_2a"] != df_b["y_true"]) | (df_b["y_pred_6"] != df_b["y_true"])].copy()
        fp_2a = err_any[(err_any["y_true"] == "That") & (err_any["y_pred_2a"] == "Gia")].sort_values("review_id")
        fn_2a = err_any[(err_any["y_true"] == "Gia") & (err_any["y_pred_2a"] == "That")].sort_values("review_id")
        solo_6 = err_any[(err_any["y_pred_2a"] == err_any["y_true"]) & (err_any["y_pred_6"] != err_any["y_true"])].sort_values("review_id")

        pools = {"fp_2a": fp_2a, "fn_2a": fn_2a, "solo_6": solo_6}
        chosen_ids: set[str] = set()
        bench_parts: list[pd.DataFrame] = []
        for qname, qn in quotas:
            pool = pools[qname][~pools[qname]["review_id"].isin(chosen_ids)]
            take = pool.sample(n=min(qn, len(pool)), random_state=SEED)
            chosen_ids.update(take["review_id"].astype(str).tolist())
            bench_parts.append(take)
        need = 25 - sum(len(x) for x in bench_parts)
        if need > 0:
            rem_pool = err_any[~err_any["review_id"].isin(chosen_ids)].sort_values("review_id")
            bench_parts.append(rem_pool.sample(n=need, random_state=SEED))
        picked_parts.extend(bench_parts)

    samples_50 = pd.concat(picked_parts, ignore_index=True).head(50).reset_index(drop=True)
    psy_50 = extract_dense_tier2_features(preprocess(samples_50[["review_id", "text"]]), "text_only").reset_index(drop=True)

    # Pick 12 LIME samples across benchmarks & error types (6 v1_opspam + 6 v1_deception)
    lime_indices: set[int] = set()
    for bench in ("v1_opspam", "v1_deception"):
        b_idx = samples_50.index[samples_50["benchmark"] == bench].tolist()
        fp_b = [i for i in b_idx if samples_50.loc[i, "y_true"] == "That"][:3]
        fn_b = [i for i in b_idx if samples_50.loc[i, "y_true"] == "Gia"][:3]
        lime_indices.update(fp_b + fn_b)

    sample_rows: list[dict[str, Any]] = []
    for idx, r in samples_50.iterrows():
        bench = str(r["benchmark"])
        psy_r = psy_50.iloc[idx].to_dict()
        cause = _classify_t2_root_cause(r, psy_r)
        lime_svc: list[dict[str, Any]] = []
        lime_attr: list[dict[str, Any]] = []
        if idx in lime_indices:
            m_svc = rep_svc_models[bench]
            attr_list = rep_attr_models[bench]
            lime_svc = _lime_explain_t2(str(r["text"]), lambda tx, m=m_svc: m.predict_proba(pd.Series(tx))[:, 1], n_samples=110, rng_seed=SEED + idx)
            lime_attr = _lime_explain_t2(
                str(r["text"]),
                lambda tx, ms=attr_list: np.mean([m.predict_proba(pd.Series(tx))[:, 1] for m in ms], axis=0),
                n_samples=90,
                rng_seed=SEED + 100 + idx,
            )
        sample_rows.append(
            {
                "sample_no": idx + 1,
                "benchmark": bench,
                "review_id": str(r["review_id"]),
                "domain": str(r["domain"]),
                "entity": str(r["entity"]),
                "polarity": str(r["polarity"]),
                "len_bin": str(r["len_bin"]),
                "char_len": int(r["char_len"]),
                "y_true": str(r["y_true"]),
                "y_pred_pp2a": str(r["y_pred_2a"]),
                "y_pred_pp6": str(r["y_pred_6"]),
                "p_pp2a_5seed": round(float(r["p_2a_ens"]), 4),
                "p_pp6_5seed": round(float(r["p_6_ens"]), 4),
                "pp6_w_lex": round(float(r["w_lex_mean"]), 4),
                "pp6_w_psy": round(float(r["w_psy_mean"]), 4),
                "psy_superlative_ratio": round(float(psy_r["psy_superlative_ratio"]), 4),
                "psy_temporal_real_ratio": round(float(psy_r["psy_temporal_real_ratio"]), 4),
                "psy_pron_1sg_ratio": round(float(psy_r["psy_pron_1sg_ratio"]), 4),
                "spl_excl_ratio": round(float(psy_r["spl_excl_ratio"]), 4),
                "root_cause": cause,
                "lime_pp2a_svc_top": json.dumps(lime_svc, ensure_ascii=False) if lime_svc else "",
                "lime_pp6_attr_top": json.dumps(lime_attr, ensure_ascii=False) if lime_attr else "",
                "text_snippet": str(r["text"])[:220].replace("\n", " "),
            }
        )

    df_50 = pd.DataFrame(sample_rows)
    df_50.to_csv(OUT_DIR / "t45_t2_50_misclassified_samples.csv", index=False, encoding="utf-8")

    local_doc = {
        "meta": {
            "task": "Task 45 v1 (Phan Khanh — T2 ML/DL Error Analysis on val only)",
            "seeds": SEEDS,
            "val_only_verified": True,
        },
        "confusion_matrices": cm_rows,
        "model_agreement": disagree_rows,
        "lgbm_pp2b_treeshap_errors": lgb_local_all,
        "lime_t2_sample_rows": [r for r in sample_rows if r["lime_pp2a_svc_top"]],
    }
    (OUT_DIR / "t45_t2_local_explanations.json").write_text(
        json.dumps(local_doc, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    _plot_all(eval_dfs, slices_df, imp_df, df_50, attn_df)
    logger.info("Done Task 45 T2 ML/DL val error analysis. Outputs saved to %s", OUT_DIR)


if __name__ == "__main__":
    main()
