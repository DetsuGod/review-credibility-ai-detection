"""Task 14 (ban v1): Baseline Tang 2 (That vs Gia) tren `v1_opspam` (S1a) va `v1_deception` (S1b).

Tuan thu quyet dinh 06/12/2026 (`KE_HOACH_DOI_DU_LIEU_T2.md` & `CHI_TIET_CONG_VIEC_THEO_ID.md`):
- Bo metadata S1 cu (`vp`, `rating`, `product_id`, `review_title`), chuan hoa van ban qua
  `src.serve.preprocess.preprocess_text_series`.
- Do rieng 2 benchmark (`v1_opspam` va `v1_deception`, tuyet doi khong gop de train, khong mo `test`):
  1. DummyClassifier (`most_frequent` & `stratified`)
  2. Quy tac 1 dac trung chon nguong tren `train` (ty le dai tu ngoi 1 so it vs so tu)
  3. `TF-IDF (1-2 gram) + LogisticRegression`: (a) chi van ban; (b) van ban + `polarity`
  4. Kiem chung cheo linh vuc (`train v1_opspam -> val v1_deception` phan ngoai OpSpam)
  5. Doi chieu 4-fold leave-one-ott-fold-out tren `v1_opspam` (`train + val`, khong dung `test` fold 3)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SOURCE_CODE = Path(__file__).resolve().parents[2]
REPO_ROOT = SOURCE_CODE.parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed as cfg_seed  # noqa: E402
from src.data import load_split  # noqa: E402
from src.eval import (  # noqa: E402
    LOG_COLUMNS,
    average_precision,
    auc_rank,
    evaluate,
)
from src.eval.harness import DEFAULT_LOG_PATH  # noqa: E402
from src.paths import PROCESSED_DATA  # noqa: E402
from src.serve.preprocess import preprocess_text_series  # noqa: E402

SEED = cfg_seed()
EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "task14_outputs"
V1_OPSPAM_DIR = PROCESSED_DATA / "v1_opspam"
V1_DECEPTION_DIR = PROCESSED_DATA / "v1_deception"
NB_PATH = "03_SourceCode/notebooks/ID_14_baseline_t2.ipynb"

FIRST_PERSON_SINGULAR = frozenset({"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"})
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_single_rule_features(texts: pd.Series) -> pd.DataFrame:
    """Tinh cac dac trung thuan van ban cho quy tac 1 dac trung (Ott 2011 signals)."""
    fps_ratio = np.zeros(len(texts), dtype=float)
    wc = np.zeros(len(texts), dtype=float)
    avg_wlen = np.zeros(len(texts), dtype=float)
    for idx, txt in enumerate(texts.tolist()):
        toks = WORD_RE.findall(str(txt).lower())
        n_tok = len(toks)
        wc[idx] = float(n_tok)
        if n_tok > 0:
            fps_ratio[idx] = sum(1 for t in toks if t in FIRST_PERSON_SINGULAR) / float(n_tok)
            avg_wlen[idx] = sum(len(t) for t in toks) / float(n_tok)
    return pd.DataFrame({"first_person_ratio": fps_ratio, "word_count": wc, "avg_word_len": avg_wlen})


def fit_single_feature_rule(train_texts: pd.Series, y_train: np.ndarray) -> dict[str, Any]:
    """Chon dung 1 dac trung + chieu + nguong toi uu Macro-F1 hoan toan tren `train`."""
    feats = extract_single_rule_features(train_texts)
    yt01 = (np.asarray(y_train) == "Gia").astype(int)
    best: dict[str, Any] | None = None

    for col in ("first_person_ratio", "word_count", "avg_word_len"):
        vals = feats[col].to_numpy(dtype=float)
        qs = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 91)))
        for direction in (">=", "<="):
            for thr in qs:
                pred01 = (vals >= thr).astype(int) if direction == ">=" else (vals <= thr).astype(int)
                f1 = float(skm.f1_score(yt01, pred01, average="macro", zero_division=0))
                if best is None or f1 > best["train_macro_f1"]:
                    best = {
                        "feature": col,
                        "direction": direction,
                        "threshold": float(thr),
                        "train_macro_f1": f1,
                    }
    assert best is not None
    return best


def apply_single_feature_rule(texts: pd.Series, rule: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Ap dung quy tac 1 dac trung co dinh len tap moi; tra ve (y_pred, p_score)."""
    feats = extract_single_rule_features(texts)
    vals = feats[rule["feature"]].to_numpy(dtype=float)
    thr = float(rule["threshold"])
    if rule["direction"] == ">=":
        is_fake = vals >= thr
        raw_score = vals - thr
    else:
        is_fake = vals <= thr
        raw_score = thr - vals
    # Chuan hoa sigmoid nhe thanh diem thu tu [0, 1] de tinh ROC/PR nhat quan
    scale = float(np.std(raw_score)) or 1.0
    p_score = 1.0 / (1.0 + np.exp(-np.clip(raw_score / scale, -20.0, 20.0)))
    y_pred = np.where(is_fake, "Gia", "That")
    return y_pred, p_score


def build_tfidf_lr_text(class_weight: str | None = None, seed_val: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight=class_weight, random_state=seed_val)),
        ]
    )


def build_tfidf_lr_text_polarity(class_weight: str | None = None, seed_val: int = SEED) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text_clean"),
            ("pol", OneHotEncoder(handle_unknown="ignore"), ["polarity"]),
        ]
    )
    return Pipeline(
        [
            ("prep", prep),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight=class_weight, random_state=seed_val)),
        ]
    )


def stratified_bootstrap_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame | None = None,
    strata_cols: tuple[str, ...] = ("entity", "y_t2", "polarity"),
    metric: str = "macro_f1",
    n_boot: int = 2000,
    seed_val: int = SEED,
) -> dict[str, Any]:
    """Bootstrap phan tang theo dong (`khach san x nhan x cuc tinh`, B=2000, seed=317)."""
    if df_b is not None:
        m = df_a.merge(df_b[["review_id", "p", "y_pred"]], on="review_id", suffixes=("_a", "_b"), how="inner")
        assert len(m) == len(df_a) == len(df_b)
        y = m["y_true"].to_numpy()
        p_a, yp_a = m["p_a"].to_numpy(dtype=float), m["y_pred_a"].to_numpy()
        p_b, yp_b = m["p_b"].to_numpy(dtype=float), m["y_pred_b"].to_numpy()
    else:
        m = df_a
        y = m["y_true"].to_numpy()
        p_a, yp_a = m["p"].to_numpy(dtype=float), m["y_pred"].to_numpy()

    parts = [m[c].astype("string").fillna("__NA") for c in strata_cols if c in m.columns]
    s_key = parts[0]
    for nxt in parts[1:]:
        s_key = s_key.str.cat(nxt, sep="|")
    s_arr = s_key.to_numpy(dtype=object)
    strata_indices = [np.flatnonzero(s_arr == st) for st in np.unique(s_arr)]

    def _calc(yt: np.ndarray, yp: np.ndarray, pr: np.ndarray) -> float:
        if metric == "macro_f1":
            return float(skm.f1_score(yt, yp, labels=["That", "Gia"], average="macro", zero_division=0))
        if metric == "pr_auc":
            yt01 = (yt == "Gia").astype(int)
            return float("nan") if len(np.unique(yt01)) < 2 else float(average_precision(yt01, pr))
        if metric == "roc_auc":
            yt01 = (yt == "Gia").astype(int)
            return float("nan") if len(np.unique(yt01)) < 2 else float(auc_rank(yt01, pr))
        if metric == "fpr_to_oan":
            mask = yt == "That"
            return float(np.mean(yp[mask] == "Gia")) if np.any(mask) else float("nan")
        raise ValueError(f"Unsupported metric: {metric}")

    rng = np.random.default_rng(seed_val)
    point = (_calc(y, yp_a, p_a) - _calc(y, yp_b, p_b)) if df_b is not None else _calc(y, yp_a, p_a)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in strata_indices])
        v = (_calc(y[idx], yp_a[idx], p_a[idx]) - _calc(y[idx], yp_b[idx], p_b[idx])) if df_b is not None else _calc(y[idx], yp_a[idx], p_a[idx])
        if not np.isnan(v):
            vals.append(float(v))
    arr = np.asarray(vals, dtype=float)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return {
        "metric": metric,
        "point": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(np.std(arr)),
        "significant": bool(lo > 0.0 or hi < 0.0) if df_b is not None else None,
        "n_strata": len(strata_indices),
        "n_rows": int(len(y)),
        "seed": int(seed_val),
    }


def _append_log_rows_safely(rows: list[dict[str, Any]], log_path: Path = DEFAULT_LOG_PATH) -> None:
    """Them hoac cap nhat cac dong Task 14 ma khong lam bien doi 1 byte nao cac dong cu cua main."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_ids = {r["run_id"] for r in rows}
    if log_path.exists() and log_path.stat().st_size > 0:
        raw_lines = log_path.read_text(encoding="utf-8").splitlines()
        kept_lines = [raw_lines[0]]
        for ln in raw_lines[1:]:
            if not ln.strip():
                continue
            rid = next(csv.reader([ln]))[0]
            if rid not in new_ids:
                kept_lines.append(ln)
    else:
        kept_lines = [",".join(LOG_COLUMNS)]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for r in rows:
        writer.writerow([r[col] for col in LOG_COLUMNS])
    out_text = "\n".join(kept_lines) + "\n" + buf.getvalue()
    log_path.write_text(out_text, encoding="utf-8", newline="\n")


def _extract_metrics(ev: dict[str, Any]) -> dict[str, Any]:
    return {
        "Accuracy": float(ev["Accuracy"]),
        "Precision": float(ev["Precision"]),
        "Recall": float(ev["Recall"]),
        "F1_Gia": float(ev["f1_tung_lop"]["Gia"]),
        "F1_That": float(ev["f1_tung_lop"]["That"]),
        "Macro-F1": float(ev["Macro-F1"]),
        "Balanced Acc": float(ev["Balanced Acc"]),
        "MCC": float(ev["MCC"]),
        "Kappa": float(ev["Kappa"]),
        "ROC-AUC": float(ev["ROC-AUC"]),
        "PR-AUC": float(ev["PR-AUC"]),
        "FPR_to_oan": float(ev["FPR_to_oan"]),
        "Brier": float(ev["Brier"]),
        "ECE": float(ev["ECE"]),
        "S_perf": float(ev["S_perf"]),
        "tp_fp_fn_tn": [int(x) for x in ev["tp_fp_fn_tn"]],
    }


def _run_benchmark(
    bench_name: str,
    phien_ban: str,
    processed_dir: Path,
    strata_cols: tuple[str, ...],
    filter_s1: bool = False,
) -> dict[str, Any]:
    tr = load_split("train", processed_dir=processed_dir)
    va = load_split("val", processed_dir=processed_dir)
    if filter_s1:
        tr = tr[tr["source"] == "S1"].reset_index(drop=True)
        va = va[va["source"] == "S1"].reset_index(drop=True)

    hashes = json.loads((processed_dir / "HASHES.json").read_text(encoding="utf-8"))["splits"]
    assert len(set(tr["review_id"]) & set(va["review_id"])) == 0
    assert set(tr["y_t2"].dropna().unique()) == {"That", "Gia"}
    assert set(va["y_t2"].dropna().unique()) == {"That", "Gia"}

    tr = tr.copy()
    va = va.copy()
    tr["text_clean"] = preprocess_text_series(tr["text"])
    va["text_clean"] = preprocess_text_series(va["text"])
    y_tr = tr["y_t2"].to_numpy()
    y_va = va["y_t2"].to_numpy()
    folds = tr["fold"].to_numpy(dtype=int)

    meta_cols = [c for c in ("domain", "entity", "polarity", "writer_type", "ott_fold") if c in va.columns]

    def _make_pred_df(src_df: pd.DataFrame, p: np.ndarray, y_pred: np.ndarray, include_fold: bool = False) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "review_id": src_df["review_id"],
                "y_true": src_df["y_t2"],
                "y_t2": src_df["y_t2"],
                "p": p,
                "y_pred": y_pred,
                "group_id": src_df["group_id"],
            }
        )
        for mc in meta_cols:
            out[mc] = src_df[mc]
        if include_fold and "fold" in src_df.columns:
            out["fold"] = src_df["fold"]
        return out

    # 1. DummyClassifier: most_frequent & stratified
    dum_mf = DummyClassifier(strategy="most_frequent")
    dum_mf.fit(np.zeros((len(y_tr), 1)), y_tr)
    gia_i_mf = list(dum_mf.classes_).index("Gia")
    p_dum_mf = dum_mf.predict_proba(np.zeros((len(y_va), 1)))[:, gia_i_mf]
    yp_dum_mf = dum_mf.predict(np.zeros((len(y_va), 1)))
    df_dum_mf = _make_pred_df(va, p_dum_mf, yp_dum_mf)
    df_dum_mf.to_parquet(OUT_DIR / f"val_{bench_name}_dummy_majority.parquet", index=False)

    dum_st = DummyClassifier(strategy="stratified", random_state=SEED)
    dum_st.fit(np.zeros((len(y_tr), 1)), y_tr)
    gia_i_st = list(dum_st.classes_).index("Gia")
    p_dum_st = dum_st.predict_proba(np.zeros((len(y_va), 1)))[:, gia_i_st]
    yp_dum_st = dum_st.predict(np.zeros((len(y_va), 1)))
    df_dum_st = _make_pred_df(va, p_dum_st, yp_dum_st)
    df_dum_st.to_parquet(OUT_DIR / f"val_{bench_name}_dummy_stratified.parquet", index=False)

    # 2. Single-feature rule selected on train -> applied to val
    rule = fit_single_feature_rule(tr["text_clean"], y_tr)
    yp_rule_tr, p_rule_tr = apply_single_feature_rule(tr["text_clean"], rule)
    yp_rule_va, p_rule_va = apply_single_feature_rule(va["text_clean"], rule)
    df_rule_tr = _make_pred_df(tr, p_rule_tr, yp_rule_tr, include_fold=True)
    df_rule_va = _make_pred_df(va, p_rule_va, yp_rule_va)
    df_rule_va.to_parquet(OUT_DIR / f"val_{bench_name}_rule.parquet", index=False)

    # 3. TF-IDF + LR: (a) text_only, (b) text + polarity, (a-bal) text_only balanced
    variants = [
        ("tfidf_text", "TF-IDF+LR(text_only)", build_tfidf_lr_text(None, SEED), "text_clean"),
        ("tfidf_text_polarity", "TF-IDF+LR(text+polarity)", build_tfidf_lr_text_polarity(None, SEED), ["text_clean", "polarity"]),
        ("tfidf_text_balanced", "TF-IDF+LR(text_only,balanced)", build_tfidf_lr_text("balanced", SEED), "text_clean"),
    ]

    models_out: dict[str, Any] = {
        "dummy_majority_val": _extract_metrics(evaluate(df_dum_mf, pos_label="Gia", neg_label="That")),
        "dummy_stratified_val": _extract_metrics(evaluate(df_dum_st, pos_label="Gia", neg_label="That")),
        "rule_spec": rule,
        "rule_train": _extract_metrics(evaluate(df_rule_tr, pos_label="Gia", neg_label="That")),
        "rule_val": _extract_metrics(evaluate(df_rule_va, pos_label="Gia", neg_label="That")),
    }
    pred_frames_val: dict[str, pd.DataFrame] = {"rule": df_rule_va}
    fitted_pipes: dict[str, Pipeline] = {}
    ckpt_shas: dict[str, str] = {}

    for key, label, pipe_tmpl, x_cols in variants:
        oof_p = np.zeros(len(tr), dtype=float)
        for k in sorted(np.unique(folds)):
            tr_m = folds != k
            va_m = folds == k
            p_fold = (
                build_tfidf_lr_text("balanced" if "balanced" in key else None, SEED)
                if key != "tfidf_text_polarity"
                else build_tfidf_lr_text_polarity(None, SEED)
            )
            X_tr_k = tr.loc[tr_m, x_cols]
            X_va_k = tr.loc[va_m, x_cols]
            p_fold.fit(X_tr_k, y_tr[tr_m])
            gia_i = list(p_fold.classes_).index("Gia")
            oof_p[va_m] = p_fold.predict_proba(X_va_k)[:, gia_i]

        oof_df = _make_pred_df(tr, oof_p, np.where(oof_p >= 0.5, "Gia", "That"), include_fold=True)
        oof_path = OUT_DIR / f"oof_{bench_name}_{key}.parquet"
        oof_df.to_parquet(oof_path, index=False)

        pipe_tmpl.fit(tr[x_cols], y_tr)
        gia_i_full = list(pipe_tmpl.classes_).index("Gia")
        val_p = pipe_tmpl.predict_proba(va[x_cols])[:, gia_i_full]
        val_df = _make_pred_df(va, val_p, np.where(val_p >= 0.5, "Gia", "That"))
        val_path = OUT_DIR / f"val_{bench_name}_{key}.parquet"
        val_df.to_parquet(val_path, index=False)

        ckpt_path = OUT_DIR / f"{bench_name}_{key}.joblib"
        joblib.dump(pipe_tmpl, ckpt_path)
        ckpt_shas[key] = sha256_file(ckpt_path)
        fitted_pipes[key] = pipe_tmpl
        pred_frames_val[key] = val_df

        models_out[f"{key}_oof"] = _extract_metrics(evaluate(oof_df, pos_label="Gia", neg_label="That"))
        models_out[f"{key}_val"] = _extract_metrics(evaluate(val_df, pos_label="Gia", neg_label="That"))

    # Stratified row bootstrap CI95 (B=2000, seed=317)
    ci_single_text = stratified_bootstrap_ci(pred_frames_val["tfidf_text"], None, strata_cols, "macro_f1", 2000, SEED)
    ci_text_vs_rule = stratified_bootstrap_ci(pred_frames_val["tfidf_text"], pred_frames_val["rule"], strata_cols, "macro_f1", 2000, SEED)
    ci_pol_vs_text = stratified_bootstrap_ci(pred_frames_val["tfidf_text_polarity"], pred_frames_val["tfidf_text"], strata_cols, "macro_f1", 2000, SEED)

    # Subgroup breakdown on val (polarity, and domain on v1_deception)
    by_pol = {}
    for pol, sub in pred_frames_val["tfidf_text"].groupby("polarity"):
        ev_sub = evaluate(sub, pos_label="Gia", neg_label="That")
        by_pol[str(pol)] = {"n": int(len(sub)), "Macro-F1": float(ev_sub["Macro-F1"]), "FPR": float(ev_sub["FPR_to_oan"])}

    by_domain = {}
    if "domain" in pred_frames_val["tfidf_text"].columns:
        for dom, sub in pred_frames_val["tfidf_text"].groupby("domain"):
            ev_dom = evaluate(sub, pos_label="Gia", neg_label="That")
            by_domain[str(dom)] = {"n": int(len(sub)), "Macro-F1": float(ev_dom["Macro-F1"]), "FPR": float(ev_dom["FPR_to_oan"])}

    return {
        "benchmark": bench_name,
        "phien_ban_du_lieu": phien_ban,
        "train_sha256": hashes["train"]["file_sha256"],
        "val_sha256": hashes["val"]["file_sha256"],
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "train_class_counts": {str(k): int(v) for k, v in tr["y_t2"].value_counts().items()},
        "val_class_counts": {str(k): int(v) for k, v in va["y_t2"].value_counts().items()},
        "models": models_out,
        "ci95": {
            "text_single": ci_single_text,
            "text_vs_rule": ci_text_vs_rule,
            "text_polarity_vs_text": ci_pol_vs_text,
        },
        "by_polarity_val_tfidf_text": by_pol,
        "by_domain_val_tfidf_text": by_domain,
        "checkpoint_sha256": ckpt_shas,
        "_val_frame_text": pred_frames_val["tfidf_text"],
        "_val_frame_pol": pred_frames_val["tfidf_text_polarity"],
        "_fitted_text": fitted_pipes["tfidf_text"],
    }


def _ott_4fold_cv_opspam_trainval() -> dict[str, Any]:
    """Doi chieu 4-fold leave-one-ott-fold-out tren v1_opspam train+val (folds 1,2,4,5; khong mo test fold 3)."""
    op_tr = load_split("train", processed_dir=V1_OPSPAM_DIR)
    op_va = load_split("val", processed_dir=V1_OPSPAM_DIR)
    s1 = pd.concat([op_tr[op_tr["source"] == "S1"], op_va[op_va["source"] == "S1"]], ignore_index=True)
    s1["text_clean"] = preprocess_text_series(s1["text"])
    assert 3 not in set(s1["ott_fold"].astype(int)), "Must NEVER include test ott_fold 3"

    fold_f1s = []
    fold_accs = []
    all_oof_p = np.zeros(len(s1), dtype=float)
    ott_folds = s1["ott_fold"].astype(int).to_numpy()
    y = s1["y_t2"].to_numpy()
    for f_id in sorted(np.unique(ott_folds)):
        tr_m = ott_folds != f_id
        va_m = ott_folds == f_id
        pipe = build_tfidf_lr_text(None, SEED)
        pipe.fit(s1.loc[tr_m, "text_clean"], y[tr_m])
        gi = list(pipe.classes_).index("Gia")
        p = pipe.predict_proba(s1.loc[va_m, "text_clean"])[:, gi]
        all_oof_p[va_m] = p
        yp = np.where(p >= 0.5, "Gia", "That")
        fold_f1s.append(float(skm.f1_score(y[va_m], yp, labels=["That", "Gia"], average="macro")))
        fold_accs.append(float(skm.accuracy_score(y[va_m], yp)))

    return {
        "ott_folds_used": sorted(int(x) for x in np.unique(ott_folds)),
        "n_rows": int(len(s1)),
        "per_fold_macro_f1": fold_f1s,
        "per_fold_accuracy": fold_accs,
        "mean_macro_f1": float(np.mean(fold_f1s)),
        "std_macro_f1": float(np.std(fold_f1s, ddof=1)),
        "mean_accuracy": float(np.mean(fold_accs)),
    }


def _cross_domain_opspam_to_deception_non_opspam(op_text_pipe: Pipeline) -> dict[str, Any]:
    """Train tren v1_opspam -> cham tren phan ngoai OpSpam cua v1_deception val (0 dong trung)."""
    dec_va = load_split("val", processed_dir=V1_DECEPTION_DIR)
    non_op = dec_va[dec_va["opspam_review_id"].isna()].copy().reset_index(drop=True)
    non_op["text_clean"] = preprocess_text_series(non_op["text"])
    gi = list(op_text_pipe.classes_).index("Gia")
    p = op_text_pipe.predict_proba(non_op["text_clean"])[:, gi]
    pred_df = pd.DataFrame(
        {
            "review_id": non_op["review_id"],
            "y_true": non_op["y_t2"],
            "p": p,
            "y_pred": np.where(p >= 0.5, "Gia", "That"),
            "domain": non_op["domain"],
        }
    )
    ev_all = evaluate(pred_df, pos_label="Gia", neg_label="That")
    by_dom = {}
    for d, sub in pred_df.groupby("domain"):
        ev_d = evaluate(sub, pos_label="Gia", neg_label="That")
        roc_val = None if np.isnan(ev_d["ROC-AUC"]) else float(ev_d["ROC-AUC"])
        by_dom[str(d)] = {"n": int(len(sub)), "Macro-F1": float(ev_d["Macro-F1"]), "ROC-AUC": roc_val, "FPR": float(ev_d["FPR_to_oan"])}
    return {
        "n_non_opspam_val": int(len(non_op)),
        "Macro-F1": float(ev_all["Macro-F1"]),
        "Accuracy": float(ev_all["Accuracy"]),
        "ROC-AUC": float(ev_all["ROC-AUC"]),
        "PR-AUC": float(ev_all["PR-AUC"]),
        "FPR_to_oan": float(ev_all["FPR_to_oan"]),
        "by_domain": by_dom,
    }


def run_task14_v1(write_log: bool = True) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    res_op = _run_benchmark(
        "v1_opspam", "v1-opspam", V1_OPSPAM_DIR, strata_cols=("entity", "y_t2", "polarity"), filter_s1=True
    )
    res_dec = _run_benchmark(
        "v1_deception", "v1-deception", V1_DECEPTION_DIR, strata_cols=("domain", "y_t2", "polarity"), filter_s1=False
    )

    ott_cv = _ott_4fold_cv_opspam_trainval()
    cross_dom = _cross_domain_opspam_to_deception_non_opspam(res_op["_fitted_text"])

    # Diagnostic 2x2 plot for BOTH benchmarks
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), dpi=140)
    names = ["Dummy(Maj)", "Dummy(Strat)", "Rule(Train)", "LR(Text)", "LR(Text+Pol)"]
    op_f1 = [
        res_op["models"]["dummy_majority_val"]["Macro-F1"],
        res_op["models"]["dummy_stratified_val"]["Macro-F1"],
        res_op["models"]["rule_val"]["Macro-F1"],
        res_op["models"]["tfidf_text_val"]["Macro-F1"],
        res_op["models"]["tfidf_text_polarity_val"]["Macro-F1"],
    ]
    dec_f1 = [
        res_dec["models"]["dummy_majority_val"]["Macro-F1"],
        res_dec["models"]["dummy_stratified_val"]["Macro-F1"],
        res_dec["models"]["rule_val"]["Macro-F1"],
        res_dec["models"]["tfidf_text_val"]["Macro-F1"],
        res_dec["models"]["tfidf_text_polarity_val"]["Macro-F1"],
    ]

    x = np.arange(len(names))
    w = 0.36
    ax0 = axes[0, 0]
    b1 = ax0.bar(x - w / 2, op_f1, width=w, color="#1E40AF", label="v1-opspam val (N=319)")
    b2 = ax0.bar(x + w / 2, dec_f1, width=w, color="#D97706", label="v1-deception val (N=566)")
    ax0.set_xticks(x, names, rotation=15)
    ax0.set_ylim(0, 1.05)
    ax0.set_ylabel("Macro-F1")
    ax0.set_title("Tier-2 Baselines Macro-F1: v1-opspam vs v1-deception")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax1 = axes[0, 1]
    for title_lbl, df_v, col in [
        ("v1-opspam LR(Text)", res_op["_val_frame_text"], "#1E40AF"),
        ("v1-opspam LR(Text+Pol)", res_op["_val_frame_pol"], "#3B82F6"),
        ("v1-deception LR(Text)", res_dec["_val_frame_text"], "#D97706"),
        ("v1-deception LR(Text+Pol)", res_dec["_val_frame_pol"], "#059669"),
    ]:
        yt01 = (df_v["y_true"] == "Gia").astype(int).to_numpy()
        p = df_v["p"].to_numpy(dtype=float)
        ap = average_precision(yt01, p)
        from src.eval import pr_points
        r_arr, pr_arr, _ = pr_points(yt01, p)
        ax1.plot(r_arr, pr_arr, lw=1.8, color=col, label=f"{title_lbl} (AP={ap:.3f})")
    ax1.set_title("Precision-Recall Curves (Val)")
    ax1.set_xlabel("Recall (Gia)")
    ax1.set_ylabel("Precision (Gia)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5)

    op_fpr = [
        res_op["models"]["dummy_majority_val"]["FPR_to_oan"] * 100,
        res_op["models"]["dummy_stratified_val"]["FPR_to_oan"] * 100,
        res_op["models"]["rule_val"]["FPR_to_oan"] * 100,
        res_op["models"]["tfidf_text_val"]["FPR_to_oan"] * 100,
        res_op["models"]["tfidf_text_polarity_val"]["FPR_to_oan"] * 100,
    ]
    dec_fpr = [
        res_dec["models"]["dummy_majority_val"]["FPR_to_oan"] * 100,
        res_dec["models"]["dummy_stratified_val"]["FPR_to_oan"] * 100,
        res_dec["models"]["rule_val"]["FPR_to_oan"] * 100,
        res_dec["models"]["tfidf_text_val"]["FPR_to_oan"] * 100,
        res_dec["models"]["tfidf_text_polarity_val"]["FPR_to_oan"] * 100,
    ]
    ax2 = axes[1, 0]
    ax2.bar(x - w / 2, op_fpr, width=w, color="#1E40AF", label="v1-opspam FPR")
    ax2.bar(x + w / 2, dec_fpr, width=w, color="#D97706", label="v1-deception FPR")
    ax2.axhline(15.0, color="#DC2626", ls="--", lw=1.3, label="KPI-03 Target (<= 15%)")
    ax2.set_xticks(x, names, rotation=15)
    ax2.set_ylabel("FPR to oan (%)")
    ax2.set_title("FPR To oan (That -> Gia) on Val")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend()

    doms = list(res_dec["by_domain_val_tfidf_text"].keys())
    dom_f1 = [res_dec["by_domain_val_tfidf_text"][d]["Macro-F1"] for d in doms]
    dom_cd = [cross_dom["by_domain"][d]["Macro-F1"] if d in cross_dom["by_domain"] else np.nan for d in doms]
    xd = np.arange(len(doms))
    ax3 = axes[1, 1]
    ax3.bar(xd - w / 2, dom_f1, width=w, color="#059669", label="Train Deception -> Val Domain")
    ax3.bar(xd + w / 2, [0 if np.isnan(v) else v for v in dom_cd], width=w, color="#64748B", label="Train OpSpam -> Val Non-OpSpam")
    ax3.set_xticks(xd, doms)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Macro-F1")
    ax3.set_title("v1-deception Domain Breakdown & Cross-Domain (OpSpam -> Non-OpSpam)")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "task14_baseline_val_diagnostics.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    # Strip internal frames before JSON dump
    for r in (res_op, res_dec):
        for k in list(r.keys()):
            if k.startswith("_"):
                del r[k]

    summary = {
        "v1_opspam": res_op,
        "v1_deception": res_dec,
        "ott_4fold_trainval_cv": ott_cv,
        "cross_domain_opspam_to_deception_non_opspam": cross_dom,
    }
    sum_path = OUT_DIR / "task14_baseline_v1_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    if write_log:
        log_rows: list[dict[str, Any]] = []
        now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        hp_lr = {"C": 1.0, "max_iter": 1000, "min_df": 2, "ngram_range": [1, 2], "preprocess": "normalize_text", "solver": "lbfgs", "sublinear_tf": True}

        for r in (res_op, res_dec):
            b = r["benchmark"]
            pb = r["phien_ban_du_lieu"]
            # Rule val
            rm = r["models"]["rule_val"]
            log_rows.append(
                {
                    "run_id": f"T14_{b}_rule_val",
                    "ngay": now,
                    "nguoi": "Khanh",
                    "buoc": "14",
                    "tang": "T2",
                    "mo_hinh": f"Rule({r['models']['rule_spec']['feature']} {r['models']['rule_spec']['direction']} {r['models']['rule_spec']['threshold']:.4f})",
                    "phien_ban_du_lieu": pb,
                    "hash_du_lieu": r["val_sha256"],
                    "seed": str(SEED),
                    "sieu_tham_so": json.dumps(r["models"]["rule_spec"], ensure_ascii=False, sort_keys=True),
                    "tap_danh_gia": "val",
                    "macro_f1": round(rm["Macro-F1"], 6),
                    "f1_tung_lop": json.dumps({"Gia": round(rm["F1_Gia"], 6), "That": round(rm["F1_That"], 6)}, sort_keys=True),
                    "notebook": NB_PATH,
                    "checkpoint_sha256": "",
                    "ghi_chu": f"Single-feature rule selected strictly on train; FPR={rm['FPR_to_oan']:.4f}; PR_AUC={rm['PR-AUC']:.4f}",
                    "duong_dan_artifact": f"03_SourceCode/src/eval/task14_outputs/val_{b}_rule.parquet",
                }
            )
            # LR (a) text_only & (b) text+polarity OOF & Val
            for mkey, mname in [("tfidf_text", "TF-IDF+LR(text_only)"), ("tfidf_text_polarity", "TF-IDF+LR(text+polarity)")]:
                for split_k, h_sha in [("oof", r["train_sha256"]), ("val", r["val_sha256"])]:
                    mm = r["models"][f"{mkey}_{split_k}"]
                    log_rows.append(
                        {
                            "run_id": f"T14_{b}_{mkey}_{split_k}",
                            "ngay": now,
                            "nguoi": "Khanh",
                            "buoc": "14",
                            "tang": "T2",
                            "mo_hinh": mname,
                            "phien_ban_du_lieu": pb,
                            "hash_du_lieu": h_sha,
                            "seed": str(SEED),
                            "sieu_tham_so": json.dumps(hp_lr, ensure_ascii=False, sort_keys=True),
                            "tap_danh_gia": split_k,
                            "macro_f1": round(mm["Macro-F1"], 6),
                            "f1_tung_lop": json.dumps({"Gia": round(mm["F1_Gia"], 6), "That": round(mm["F1_That"], 6)}, sort_keys=True),
                            "notebook": NB_PATH,
                            "checkpoint_sha256": r["checkpoint_sha256"][mkey],
                            "ghi_chu": f"N={r['n_train'] if split_k=='oof' else r['n_val']}; FPR={mm['FPR_to_oan']:.4f}; PR_AUC={mm['PR-AUC']:.4f}; ECE={mm['ECE']:.4f}",
                            "duong_dan_artifact": f"03_SourceCode/src/eval/task14_outputs/{split_k}_{b}_{mkey}.parquet",
                        }
                    )
        _append_log_rows_safely(log_rows)

    return summary


if __name__ == "__main__":
    out = run_task14_v1(write_log=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))
