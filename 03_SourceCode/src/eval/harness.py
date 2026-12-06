"""Harness đánh giá dùng chung cho đồ án DS317 (Task 13).

Cung cấp 3 API chính cho toàn nhóm:
- ``evaluate(pred_file, ...)``: chấm file dự đoán (``.parquet`` / ``.csv`` / ``DataFrame``)
  đầy đủ độ đo Mục 10.1 cho cả nhị phân (Tầng 1, Tầng 2) và đa lớp (3 lớp end-to-end).
- ``bootstrap_ci(a, b=None, ...)``: khoảng tin cậy 95% theo cụm sản phẩm/nhóm (``group_id``,
  ``B = 2000``, ``seed = 317`` từ ``configs/seeds.yaml``), hỗ trợ cả CI đơn và CI ghép cặp.
- ``log_run(...)``: ghi 1 dòng đúng 17 cột theo Kế hoạch §16 vào ``06_Results/nhat_ky_thuc_nghiem.csv``.
"""
from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from src.config import seed as _config_seed
from src.paths import RESULTS

from .metrics import (
    auc_rank,
    average_precision,
    binary_counts,
    binary_metrics,
    brier_score,
    confusion_matrix_k,
    expected_calibration_error,
    multiclass_metrics,
    ovr_table,
    s_perf,
)

SEED = _config_seed()
DEFAULT_LOG_PATH = RESULTS / "nhat_ky_thuc_nghiem.csv"

LOG_COLUMNS = [
    "run_id",
    "ngay",
    "nguoi",
    "buoc",
    "tang",
    "mo_hinh",
    "phien_ban_du_lieu",
    "hash_du_lieu",
    "seed",
    "sieu_tham_so",
    "tap_danh_gia",
    "macro_f1",
    "f1_tung_lop",
    "notebook",
    "checkpoint_sha256",
    "ghi_chu",
    "duong_dan_artifact",
]


def _read_prediction_frame(pred_file: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(pred_file, pd.DataFrame):
        return pred_file.copy()
    path = Path(pred_file)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Định dạng file dự đoán chưa hỗ trợ: {path.suffix}")


def _infer_binary_labels(
    labels: list[Any], pos_label: Any | None = None, neg_label: Any | None = None
) -> tuple[Any, Any]:
    if pos_label is not None:
        others = [x for x in labels if x != pos_label]
        if len(others) != 1 and neg_label is None:
            raise ValueError(f"Không xác định được neg_label từ labels={labels} với pos_label={pos_label}")
        return (neg_label if neg_label is not None else others[0]), pos_label
    if set(labels) == {0, 1}:
        return 0, 1
    if "AI" in labels and "Nguoi" in labels:
        return "Nguoi", "AI"
    if "Gia" in labels and "That" in labels:
        return "That", "Gia"
    ordered = sorted(labels, key=str)
    return ordered[0], ordered[1]


def _normalize_group_ids(df: pd.DataFrame, group_col: str | None = None) -> np.ndarray | None:
    """Lấy vector ID cụm không chứa NaN (ưu tiên group_id; nếu product_id có NaN -> fallback singleton)."""
    col = group_col
    if col is None:
        for cand in ("group_id", "product_id"):
            if cand in df.columns:
                col = cand
                break
    if col is None or col not in df.columns:
        return None
    s = df[col].astype("object")
    na_mask = s.isna()
    if na_mask.any():
        if "review_id" in df.columns:
            fallback = "__rev_" + df.loc[na_mask, "review_id"].astype(str)
        else:
            fallback = pd.Series([f"__row_{i}" for i in df.index[na_mask]], index=df.index[na_mask])
        s = s.copy()
        s.loc[na_mask] = fallback
    return s.astype(str).to_numpy()


def make_strata_key(
    df: pd.DataFrame,
    cols: Sequence[str] = ("entity", "y_t2", "polarity"),
) -> np.ndarray:
    """Tạo nhãn phân tầng ``cột_1|cột_2|...`` (mặc định ``entity|y_t2|polarity`` cho bootstrap v1)."""
    col_list = [cols] if isinstance(cols, str) else list(cols)
    missing = [c for c in col_list if c not in df.columns]
    if missing:
        raise KeyError(f"Thiếu cột phân tầng {missing} trong DataFrame.")
    parts = [df[c].astype("string").fillna("__NA") for c in col_list]
    joined = parts[0]
    for nxt in parts[1:]:
        joined = joined.str.cat(nxt, sep="|")
    return joined.to_numpy(dtype=object)


def evaluate(
    pred_file: str | Path | pd.DataFrame,
    pos_label: Any | None = None,
    neg_label: Any | None = None,
    authentic_label: Any | None = None,
    threshold: float = 0.5,
    prob_cols: list[str] | None = None,
    n_bins_ece: int = 10,
) -> dict[str, Any]:
    """Đánh giá file dự đoán (``review_id, y_true, p`` và ``y_pred`` nếu có).

    Trả về dict gồm toàn bộ độ đo Mục 10.1 + bảng OvR + ma trận nhầm lẫn.
    Nguồn công thức: Notebook GV C7 §4.1–4.4, §5.1–5.3.
    """
    df = _read_prediction_frame(pred_file)
    for req in ("review_id", "y_true"):
        if req not in df.columns:
            raise KeyError(f"Thiếu cột bắt buộc '{req}' trong file dự đoán.")
    if "p" not in df.columns and "y_pred" not in df.columns and prob_cols is None:
        raise KeyError("Cần ít nhất cột 'p' (xác suất) hoặc 'y_pred' (nhãn dự đoán).")

    y_true = df["y_true"].to_numpy()
    unique_labels = pd.unique(y_true).tolist()

    if len(unique_labels) <= 2 and prob_cols is None:
        all_labels = sorted(
            set(unique_labels) | (set(pd.unique(df["y_pred"])) if "y_pred" in df.columns else set()),
            key=str,
        )
        if len(all_labels) != 2:
            raise ValueError(f"Bài toán nhị phân cần đúng 2 lớp, hiện có: {all_labels}")
        neg_lab, pos_lab = _infer_binary_labels(all_labels, pos_label=pos_label, neg_label=neg_label)
        yt01 = (y_true == pos_lab).astype(int)

        has_p = "p" in df.columns and not df["p"].isna().all()
        if "y_pred" in df.columns:
            y_pred = df["y_pred"].to_numpy()
        else:
            y_pred = np.where(df["p"].to_numpy(dtype=float) >= threshold, pos_lab, neg_lab)
        yp01 = (y_pred == pos_lab).astype(int)

        tp, fp, fn, tn = binary_counts(yt01, yp01)
        bm = binary_metrics(tp, fp, fn, tn)
        cm = confusion_matrix_k(y_true, y_pred, [neg_lab, pos_lab])
        ovr = ovr_table(cm, [neg_lab, pos_lab])
        mc = multiclass_metrics(cm)

        if has_p:
            p_arr = df["p"].to_numpy(dtype=float)
            roc_auc = auc_rank(yt01, p_arr)
            pr_auc = average_precision(yt01, p_arr)
            brier = brier_score(yt01, p_arr)
            ece = expected_calibration_error(yt01, p_arr, n_bins=n_bins_ece)
        else:
            roc_auc = float("nan")
            pr_auc = float("nan")
            brier = float("nan")
            ece = float("nan")

        f1_per_class = {str(neg_lab): float(ovr.loc[neg_lab, "F1"]), str(pos_lab): float(ovr.loc[pos_lab, "F1"])}
        return {
            "task_type": "binary",
            "n_samples": int(len(df)),
            "labels": [neg_lab, pos_lab],
            "pos_label": pos_lab,
            "neg_label": neg_lab,
            "Accuracy": bm["Accuracy"],
            "Precision": bm["Precision"],
            "Recall": bm["Recall"],
            "F1": bm["F1"],
            "Macro-F1": mc["Macro-F1"],
            "Weighted-F1": mc["Weighted-F1"],
            "Micro-F1": mc["Micro-F1"],
            "Balanced Acc": bm["Balanced Acc"],
            "MCC": bm["MCC"],
            "Kappa": mc["Kappa"],
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "FPR_to_oan": bm["FPR"],
            "Brier": brier,
            "ECE": ece,
            "S_perf": s_perf(mc),
            "tp_fp_fn_tn": (tp, fp, fn, tn),
            "f1_tung_lop": f1_per_class,
            "ovr_table": ovr,
            "confusion_matrix": pd.DataFrame(
                cm,
                index=[f"true_{neg_lab}", f"true_{pos_lab}"],
                columns=[f"pred_{neg_lab}", f"pred_{pos_lab}"],
            ),
        }

    classes = sorted(
        set(unique_labels) | (set(pd.unique(df["y_pred"])) if "y_pred" in df.columns else set()),
        key=str,
    )
    if prob_cols is not None:
        classes = [c.removeprefix("p_") for c in prob_cols]
        probs = df[prob_cols].to_numpy(dtype=float)
    else:
        probs = None
    if "y_pred" in df.columns:
        y_pred = df["y_pred"].to_numpy()
    elif probs is not None:
        y_pred = np.asarray(classes)[np.argmax(probs, axis=1)]
    else:
        raise KeyError("Bài toán đa lớp cần 'y_pred' hoặc danh sách 'prob_cols'.")

    cm = confusion_matrix_k(y_true, y_pred, classes)
    ovr = ovr_table(cm, classes)
    mc = multiclass_metrics(cm)

    auth = authentic_label
    if auth is None:
        for cand in ("Human_Authentic", "That", "Nguoi", 0):
            if cand in classes:
                auth = cand
                break
    if auth is not None and np.any(y_true == auth):
        auth_mask = y_true == auth
        fpr_to_oan = float(np.mean(y_pred[auth_mask] != auth))
    else:
        fpr_to_oan = float("nan")

    if probs is not None:
        y_onehot = np.column_stack([(y_true == c).astype(int) for c in classes])
        roc_auc = float(skm.roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr"))
        pr_auc = float(np.mean([average_precision(y_onehot[:, i], probs[:, i]) for i in range(len(classes))]))
        brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1)
        correct = (y_pred == y_true).astype(int)
        ece = expected_calibration_error(correct, conf, n_bins=n_bins_ece)
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
        brier = float("nan")
        ece = float("nan")

    return {
        "task_type": "multiclass",
        "n_samples": int(len(df)),
        "labels": classes,
        "Accuracy": mc["Accuracy"],
        "Precision": mc["Macro-P"],
        "Recall": mc["Macro-R"],
        "F1": mc["Macro-F1"],
        "Macro-F1": mc["Macro-F1"],
        "Weighted-F1": mc["Weighted-F1"],
        "Micro-F1": mc["Micro-F1"],
        "Balanced Acc": mc["Balanced Acc"],
        "MCC": mc["MCC"],
        "Kappa": mc["Kappa"],
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "FPR_to_oan": fpr_to_oan,
        "Brier": brier,
        "ECE": ece,
        "S_perf": s_perf(mc),
        "f1_tung_lop": {str(c): float(ovr.loc[c, "F1"]) for c in classes},
        "ovr_table": ovr,
        "confusion_matrix": pd.DataFrame(
            cm,
            index=[f"true_{c}" for c in classes],
            columns=[f"pred_{c}" for c in classes],
        ),
    }


def _cluster_members(n: int, groups: Any) -> list[np.ndarray] | None:
    """Danh sách chỉ số dòng của từng cụm (None nếu bootstrap theo dòng). Nguồn: Notebook GV C7 §4.7."""
    if groups is None:
        return None
    codes = pd.factorize(pd.Series(groups))[0]
    if (codes < 0).any():
        raise ValueError("groups chứa NaN sau chuẩn hóa — không được phép gộp thành cụm -1.")
    order = np.argsort(codes, kind="stable")
    cuts = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, cuts)


def _resample_index(n: int, members: list[np.ndarray] | None, rng_b: np.random.Generator) -> np.ndarray:
    """Lấy mẫu có hoàn lại theo dòng, theo cụm hoặc phân tầng theo dòng. Nguồn: Notebook GV C7 §4.7."""
    if members is None:
        return rng_b.integers(0, n, n)
    pick = rng_b.integers(0, len(members), len(members))
    return np.concatenate([members[g] for g in pick])


def _stratum_members(strata: Any) -> list[np.ndarray]:
    """Nhóm chỉ số dòng theo từng tầng (không gộp NaN)."""
    s = pd.Series(strata).astype("string").fillna("__NA")
    codes = pd.factorize(s, sort=False)[0]
    order = np.argsort(codes, kind="stable")
    cuts = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, cuts)


def _resample_stratified_indices(stratum_members: list[np.ndarray], rng_b: np.random.Generator) -> np.ndarray:
    """Lấy mẫu có hoàn lại độc lập trong từng tầng, giữ nguyên cỡ mẫu mỗi tầng."""
    parts = [s_idx[rng_b.integers(0, len(s_idx), len(s_idx))] for s_idx in stratum_members]
    return np.concatenate(parts)


def _stratified_row_weights(n: int, stratum_members: list[np.ndarray], rng_b: np.random.Generator) -> np.ndarray:
    """Vector trọng số dòng (cùng chuỗi RNG với ``_resample_stratified_indices``)."""
    w = np.zeros(n, dtype=np.int64)
    for s_idx in stratum_members:
        pick = rng_b.integers(0, len(s_idx), len(s_idx))
        w += np.bincount(s_idx[pick], minlength=n)
    return w


def _cluster_encoding(n: int, groups: Any) -> tuple[np.ndarray, int]:
    """Ánh xạ mỗi dòng -> cluster ID nguyên 0..M-1 để tăng tốc bootstrap theo trọng số cụm."""
    if groups is None:
        return np.arange(n, dtype=np.int64), n
    codes = pd.factorize(pd.Series(groups))[0]
    if (codes < 0).any():
        raise ValueError("groups chứa NaN sau chuẩn hóa — không được phép gộp thành cụm -1.")
    return codes.astype(np.int64), int(codes.max()) + 1


def _build_fast_weighted_eval(
    metric: str,
    yt: np.ndarray,
    val_arr: np.ndarray,
    labels: list[Any],
    pos_label: Any | None,
    cluster_of_row: np.ndarray,
) -> Callable[[np.ndarray, np.ndarray], float]:
    """Biên dịch hàm chấm độ đo có trọng số tương đương tuyệt đối với tái lấy mẫu cụm C7."""
    key = metric.lower()
    if key in {"macro_f1", "accuracy", "balanced_acc", "mcc", "f1_pos", "fpr_to_oan"}:
        k_cls = len(labels)
        lab_to_i = {lab: i for i, lab in enumerate(labels)}
        yt_i = np.array([lab_to_i[x] for x in yt], dtype=np.int64)
        yp_i = np.array([lab_to_i[x] for x in val_arr], dtype=np.int64)
        flat = yt_i * k_cls + yp_i
        pos_i = lab_to_i.get(pos_label, 1 if k_cls == 2 else 0)

        def _eval_cm(counts: np.ndarray, w_row: np.ndarray) -> float:
            cm = np.bincount(flat, weights=w_row, minlength=k_cls * k_cls).reshape(k_cls, k_cls).astype(float)
            s = float(cm.sum())
            if s <= 0:
                return float("nan")
            tp = np.diag(cm)
            t = cm.sum(axis=1)
            p = cm.sum(axis=0)
            if key == "accuracy":
                return float(np.trace(cm) / s)
            if key == "balanced_acc":
                return float(np.divide(tp, t, out=np.zeros(k_cls), where=t > 0).mean())
            if key == "macro_f1":
                prec = np.divide(tp, p, out=np.zeros(k_cls), where=p > 0)
                rec = np.divide(tp, t, out=np.zeros(k_cls), where=t > 0)
                f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros(k_cls), where=(prec + rec) > 0)
                return float(f1.mean())
            if key == "f1_pos":
                pr = tp[pos_i] / p[pos_i] if p[pos_i] > 0 else 0.0
                rc = tp[pos_i] / t[pos_i] if t[pos_i] > 0 else 0.0
                return float(2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
            if key == "fpr_to_oan":
                if k_cls == 2:
                    neg_i = 1 - pos_i
                    return float(cm[neg_i, pos_i] / t[neg_i]) if t[neg_i] > 0 else float("nan")
                auth_i = lab_to_i.get(pos_label, 0)
                return float(1.0 - cm[auth_i, auth_i] / t[auth_i]) if t[auth_i] > 0 else float("nan")
            c = float(np.trace(cm))
            den = np.sqrt((s ** 2 - (p ** 2).sum()) * (s ** 2 - (t ** 2).sum()))
            return float((c * s - (p * t).sum()) / den) if den > 0 else 0.0

        return _eval_cm

    if key in {"roc_auc", "pr_auc", "brier"}:
        yt01 = (yt == pos_label).astype(float)
        p_f = np.asarray(val_arr, dtype=float)
        if key == "brier":
            sq = (p_f - yt01) ** 2
            return lambda counts, w_row: float(np.dot(w_row, sq) / w_row.sum()) if w_row.sum() > 0 else float("nan")

        order = np.argsort(-p_f, kind="mergesort")
        s_sorted = p_f[order]
        y_sorted = yt01[order]
        grp_sorted = cluster_of_row[order]
        score_grp = np.r_[0, np.cumsum(np.diff(s_sorted) != 0)]
        u_cnt = int(score_grp[-1]) + 1

        def _eval_rank(counts: np.ndarray, w_row: np.ndarray) -> float:
            w_s = counts[grp_sorted].astype(float)
            tp_u = np.bincount(score_grp, weights=w_s * y_sorted, minlength=u_cnt)
            all_u = np.bincount(score_grp, weights=w_s, minlength=u_cnt)
            tps = np.cumsum(tp_u)
            fps = np.cumsum(all_u - tp_u)
            if tps[-1] <= 0 or fps[-1] <= 0:
                return float("nan")
            if key == "roc_auc":
                fpr = np.r_[0.0, fps / fps[-1]]
                tpr = np.r_[0.0, tps / tps[-1]]
                return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
            rec = tps / tps[-1]
            tot = tps + fps
            prec = np.divide(tps, tot, out=np.zeros_like(tot, dtype=float), where=tot > 0)
            return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))

        return _eval_rank

    raise ValueError(f"Metric bootstrap chưa hỗ trợ: {metric}")


def paired_bootstrap_diff(
    y: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    groups: Any = None,
    strata: Any = None,
    seed: int = SEED,
    require_both_classes: bool = False,
) -> dict[str, Any]:
    """Khoảng tin cậy (1 - alpha) của metric(s1) - metric(s2) theo cụm hoặc phân tầng theo dòng. Nguồn: C7 §4.7."""
    if groups is not None and strata is not None:
        raise ValueError("Chỉ chọn 1 chế độ: bootstrap theo cụm (groups) hoặc phân tầng theo dòng (strata).")
    y_arr = np.asarray(y)
    s1_arr = np.asarray(s1)
    s2_arr = np.asarray(s2)
    rng_b = np.random.default_rng(seed)
    stratum_members = _stratum_members(strata) if strata is not None else None
    members = _cluster_members(len(y_arr), groups) if stratum_members is None else None
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = (
            _resample_stratified_indices(stratum_members, rng_b)
            if stratum_members is not None
            else _resample_index(len(y_arr), members, rng_b)
        )
        yi = y_arr[idx]
        if require_both_classes and len(np.unique(yi)) < 2:
            continue
        val = float(metric(yi, s1_arr[idx]) - metric(yi, s2_arr[idx]))
        if not np.isnan(val):
            diffs.append(val)
    d_arr = np.asarray(diffs, dtype=float)
    point = float(metric(y_arr, s1_arr) - metric(y_arr, s2_arr))
    lo, hi = np.quantile(d_arr, [alpha / 2.0, 1.0 - alpha / 2.0])
    out = {
        "diff": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(np.std(d_arr)),
        "p_value_le_0": float(np.mean(d_arr <= 0.0)),
        "significant": bool(lo > 0.0 or hi < 0.0),
        "n_boot_valid": int(len(d_arr)),
        "n_clusters": int(len(members)) if members is not None else int(len(y_arr)),
        "n_rows": int(len(y_arr)),
        "seed": int(seed),
    }
    if stratum_members is not None:
        out["bootstrap_type"] = "stratified_row"
        out["n_strata"] = int(len(stratum_members))
    return out


def _make_metric_fn(
    metric: str | Callable[[np.ndarray, np.ndarray], float],
    labels: list[Any],
    pos_label: Any | None = None,
) -> tuple[Callable[[np.ndarray, np.ndarray], float], bool]:
    if callable(metric):
        return metric, True
    key = metric.lower()
    if key == "macro_f1":
        return (lambda yt, yp: float(skm.f1_score(yt, yp, labels=labels, average="macro", zero_division=0))), False
    if key == "accuracy":
        return (lambda yt, yp: float(skm.accuracy_score(yt, yp))), False
    if key == "balanced_acc":
        return (lambda yt, yp: float(skm.balanced_accuracy_score(yt, yp))), False
    if key == "mcc":
        return (lambda yt, yp: float(skm.matthews_corrcoef(yt, yp))), False
    if key == "f1_pos":
        return (lambda yt, yp: float(skm.f1_score(yt, yp, pos_label=pos_label, zero_division=0))), False
    if key == "fpr_to_oan":
        neg_labs = [x for x in labels if x != pos_label]
        neg_lab = neg_labs[0]

        def _fpr(yt: np.ndarray, yp: np.ndarray) -> float:
            mask = yt == neg_lab
            return float(np.mean(yp[mask] == pos_label)) if np.any(mask) else float("nan")

        return _fpr, False
    if key in {"roc_auc", "pr_auc", "brier"}:
        def _score_fn(yt: np.ndarray, p: np.ndarray) -> float:
            yt01 = (yt == pos_label).astype(int)
            if key == "roc_auc":
                return auc_rank(yt01, p)
            if key == "pr_auc":
                return average_precision(yt01, p)
            return brier_score(yt01, p)

        return _score_fn, True
    raise ValueError(f"Metric bootstrap chưa hỗ trợ: {metric}")


def bootstrap_ci(
    a: str | Path | pd.DataFrame,
    b: str | Path | pd.DataFrame | None = None,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "macro_f1",
    n_boot: int = 2000,
    alpha: float = 0.05,
    groups: Any = None,
    group_col: str | None = None,
    strata: Any = None,
    strata_col: str | Sequence[str] | None = None,
    pos_label: Any | None = None,
    threshold: float = 0.5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Bootstrap CI95 theo cụm sản phẩm/nhóm hoặc phân tầng theo dòng (``B=2000, seed=317``).

    - Nếu ``b is None``: CI95 đơn cho mô hình ``a``.
    - Nếu truyền ``a`` và ``b``: CI95 **ghép cặp** của ``metric(a) - metric(b)`` căn chỉnh theo ``review_id``.
    - Khi truyền ``strata`` hoặc ``strata_col`` (ví dụ ``["entity", "y_t2", "polarity"]``),
      thực hiện **bootstrap theo dòng phân tầng** độc lập trong từng tầng (chuẩn v1-opspam/deception).
    """
    if (groups is not None or group_col is not None) and (strata is not None or strata_col is not None):
        raise ValueError("Chỉ chọn 1 chế độ: groups/group_col hoặc strata/strata_col.")

    df_a = _read_prediction_frame(a)
    labels = sorted(pd.unique(df_a["y_true"]).tolist(), key=str)
    neg_lab, resolved_pos = _infer_binary_labels(labels, pos_label=pos_label) if len(labels) == 2 else (None, pos_label)

    if b is None:
        resolved_strata = (
            np.asarray(strata)
            if strata is not None
            else (make_strata_key(df_a, strata_col) if strata_col is not None else None)
        )
        stratum_members = _stratum_members(resolved_strata) if resolved_strata is not None else None
        grp = (
            None
            if stratum_members is not None
            else (np.asarray(groups) if groups is not None else _normalize_group_ids(df_a, group_col=group_col))
        )
        yt = df_a["y_true"].to_numpy()
        metric_fn, needs_prob = _make_metric_fn(metric, labels=labels, pos_label=resolved_pos)
        arr = (
            df_a["p"].to_numpy(dtype=float)
            if needs_prob
            else (
                df_a["y_pred"].to_numpy()
                if "y_pred" in df_a.columns
                else np.where(df_a["p"].to_numpy(float) >= threshold, resolved_pos, neg_lab)
            )
        )
        rng_b = np.random.default_rng(seed)
        if isinstance(metric, str):
            cluster_of_row, n_clusters = (
                (np.arange(len(yt), dtype=np.int64), len(yt))
                if stratum_members is not None
                else _cluster_encoding(len(yt), grp)
            )
            fast_eval = _build_fast_weighted_eval(metric, yt, arr, labels, resolved_pos, cluster_of_row)
            ones_c = np.ones(n_clusters, dtype=np.int64)
            ones_w = np.ones(len(yt), dtype=np.int64)
            point = fast_eval(ones_c, ones_w)
            vals = []
            for _ in range(n_boot):
                if stratum_members is not None:
                    w_row = _stratified_row_weights(len(yt), stratum_members, rng_b)
                    v = fast_eval(w_row, w_row)
                else:
                    pick = rng_b.integers(0, n_clusters, n_clusters)
                    counts = np.bincount(pick, minlength=n_clusters)
                    v = fast_eval(counts, counts[cluster_of_row])
                if not np.isnan(v):
                    vals.append(v)
        else:
            members = None if stratum_members is not None else _cluster_members(len(yt), grp)
            n_clusters = len(yt) if stratum_members is not None else (len(members) if members is not None else len(yt))
            point = float(metric_fn(yt, arr))
            vals = []
            for _ in range(n_boot):
                idx = (
                    _resample_stratified_indices(stratum_members, rng_b)
                    if stratum_members is not None
                    else _resample_index(len(yt), members, rng_b)
                )
                yi = yt[idx]
                if len(np.unique(yi)) < 2:
                    continue
                v = float(metric_fn(yi, arr[idx]))
                if not np.isnan(v):
                    vals.append(v)

        v_arr = np.asarray(vals, dtype=float)
        lo, hi = np.quantile(v_arr, [alpha / 2.0, 1.0 - alpha / 2.0])
        out = {
            "mode": "single",
            "metric": metric if isinstance(metric, str) else getattr(metric, "__name__", "custom"),
            "estimate": float(point),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "se": float(np.std(v_arr)),
            "n_boot_valid": int(len(v_arr)),
            "n_clusters": int(n_clusters),
            "n_rows": int(len(yt)),
            "seed": int(seed),
            "bootstrap_type": (
                "stratified_row" if stratum_members is not None else ("cluster" if grp is not None else "row")
            ),
        }
        if stratum_members is not None:
            out["n_strata"] = int(len(stratum_members))
        return out

    df_b = _read_prediction_frame(b)
    merged = df_a.merge(df_b, on="review_id", suffixes=("_a", "_b"), how="inner", validate="one_to_one")
    if len(merged) != len(df_a) or len(merged) != len(df_b):
        raise ValueError(
            f"Hai file dự đoán không khớp hoàn toàn review_id: len(a)={len(df_a)}, len(b)={len(df_b)}, merged={len(merged)}"
        )
    if not (merged["y_true_a"].to_numpy() == merged["y_true_b"].to_numpy()).all():
        raise ValueError("y_true giữa hai file a và b không đồng nhất sau khi merge theo review_id.")

    merged["y_true"] = merged["y_true_a"]
    resolved_strata = None
    if strata is not None:
        resolved_strata = np.asarray(strata)
    elif strata_col is not None:
        s_cols = [strata_col] if isinstance(strata_col, str) else list(strata_col)
        for c in s_cols:
            if c not in merged.columns and f"{c}_a" in merged.columns:
                merged[c] = merged[f"{c}_a"]
        resolved_strata = make_strata_key(merged, s_cols)

    stratum_members = _stratum_members(resolved_strata) if resolved_strata is not None else None
    if stratum_members is not None:
        grp = None
    elif groups is not None:
        grp = np.asarray(groups)
    else:
        g_col = group_col
        if g_col is not None and f"{g_col}_a" in merged.columns:
            merged[g_col] = merged[f"{g_col}_a"]
        else:
            for cand in ("group_id", "product_id"):
                if f"{cand}_a" in merged.columns:
                    merged[cand] = merged[f"{cand}_a"]
        grp = _normalize_group_ids(merged, group_col=g_col)

    yt = merged["y_true"].to_numpy()
    metric_fn, needs_prob = _make_metric_fn(metric, labels=labels, pos_label=resolved_pos)
    if needs_prob:
        s1 = merged["p_a"].to_numpy(dtype=float)
        s2 = merged["p_b"].to_numpy(dtype=float)
    else:
        s1 = (
            merged["y_pred_a"].to_numpy()
            if "y_pred_a" in merged.columns
            else np.where(merged["p_a"].to_numpy(float) >= threshold, resolved_pos, neg_lab)
        )
        s2 = (
            merged["y_pred_b"].to_numpy()
            if "y_pred_b" in merged.columns
            else np.where(merged["p_b"].to_numpy(float) >= threshold, resolved_pos, neg_lab)
        )

    if isinstance(metric, str):
        cluster_of_row, n_clusters = (
            (np.arange(len(yt), dtype=np.int64), len(yt))
            if stratum_members is not None
            else _cluster_encoding(len(yt), grp)
        )
        eval_a = _build_fast_weighted_eval(metric, yt, s1, labels, resolved_pos, cluster_of_row)
        eval_b = _build_fast_weighted_eval(metric, yt, s2, labels, resolved_pos, cluster_of_row)
        ones_c = np.ones(n_clusters, dtype=np.int64)
        ones_w = np.ones(len(yt), dtype=np.int64)
        est_a, est_b = eval_a(ones_c, ones_w), eval_b(ones_c, ones_w)
        rng_b = np.random.default_rng(seed)
        diffs: list[float] = []
        for _ in range(n_boot):
            if stratum_members is not None:
                w_row = _stratified_row_weights(len(yt), stratum_members, rng_b)
                d = eval_a(w_row, w_row) - eval_b(w_row, w_row)
            else:
                pick = rng_b.integers(0, n_clusters, n_clusters)
                counts = np.bincount(pick, minlength=n_clusters)
                w_row = counts[cluster_of_row]
                d = eval_a(counts, w_row) - eval_b(counts, w_row)
            if not np.isnan(d):
                diffs.append(float(d))
        d_arr = np.asarray(diffs, dtype=float)
        lo, hi = np.quantile(d_arr, [alpha / 2.0, 1.0 - alpha / 2.0])
        out = {
            "mode": "paired",
            "metric": metric,
            "estimate_a": float(est_a),
            "estimate_b": float(est_b),
            "diff": float(est_a - est_b),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "se": float(np.std(d_arr)),
            "p_value_le_0": float(np.mean(d_arr <= 0.0)),
            "significant": bool(lo > 0.0 or hi < 0.0),
            "n_boot_valid": int(len(d_arr)),
            "n_clusters": int(n_clusters),
            "n_rows": int(len(yt)),
            "seed": int(seed),
            "bootstrap_type": (
                "stratified_row" if stratum_members is not None else ("cluster" if grp is not None else "row")
            ),
        }
        if stratum_members is not None:
            out["n_strata"] = int(len(stratum_members))
        return out

    res = paired_bootstrap_diff(
        yt,
        s1,
        s2,
        metric_fn,
        n_boot=n_boot,
        alpha=alpha,
        groups=grp,
        strata=resolved_strata,
        seed=seed,
        require_both_classes=needs_prob,
    )
    res["mode"] = "paired"
    res["metric"] = getattr(metric, "__name__", "custom")
    res["estimate_a"] = float(metric_fn(yt, s1))
    res["estimate_b"] = float(metric_fn(yt, s2))
    res.setdefault("bootstrap_type", "cluster" if grp is not None else "row")
    return res


def log_run(
    run_id: str,
    nguoi: str,
    buoc: str | int,
    tang: str,
    mo_hinh: str,
    phien_ban_du_lieu: str,
    hash_du_lieu: str,
    tap_danh_gia: str,
    macro_f1: float,
    f1_tung_lop: dict[str, float] | str,
    notebook: str,
    duong_dan_artifact: str,
    sieu_tham_so: dict[str, Any] | str | None = None,
    seed: int | None = None,
    seed_val: int | None = None,
    checkpoint_sha256: str = "",
    ghi_chu: str = "",
    ngay: str | None = None,
    log_path: str | Path = DEFAULT_LOG_PATH,
    upsert: bool = False,
) -> pd.DataFrame:
    """Ghi 1 dòng vào nhật ký thực nghiệm đúng 17 cột theo Kế hoạch §16."""
    if tap_danh_gia not in {"oof", "val", "test"}:
        raise ValueError(f"tap_danh_gia phải thuộc {{oof, val, test}}, nhận: {tap_danh_gia!r}")

    resolved_seed = SEED if (seed is None and seed_val is None) else int(seed if seed is not None else seed_val)
    row = {
        "run_id": str(run_id),
        "ngay": ngay or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nguoi": str(nguoi),
        "buoc": str(buoc),
        "tang": str(tang),
        "mo_hinh": str(mo_hinh),
        "phien_ban_du_lieu": str(phien_ban_du_lieu),
        "hash_du_lieu": str(hash_du_lieu),
        "seed": resolved_seed,
        "sieu_tham_so": (
            json.dumps(sieu_tham_so or {}, ensure_ascii=False, sort_keys=True)
            if isinstance(sieu_tham_so, dict)
            else str(sieu_tham_so or "{}")
        ),
        "tap_danh_gia": tap_danh_gia,
        "macro_f1": round(float(macro_f1), 6),
        "f1_tung_lop": (
            json.dumps({k: round(float(v), 6) for k, v in f1_tung_lop.items()}, ensure_ascii=False, sort_keys=True)
            if isinstance(f1_tung_lop, dict)
            else str(f1_tung_lop)
        ),
        "notebook": str(notebook),
        "checkpoint_sha256": str(checkpoint_sha256),
        "ghi_chu": str(ghi_chu),
        "duong_dan_artifact": str(duong_dan_artifact),
    }

    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    row_str = [str(row[col]) for col in LOG_COLUMNS]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(row_str)
    serialized_line = buf.getvalue().rstrip("\r\n")

    if target.exists() and target.stat().st_size > 0:
        existing = pd.read_csv(target, dtype=str, keep_default_na=False)
        if list(existing.columns) != LOG_COLUMNS:
            raise ValueError(f"Header CSV hiện tại không khớp 17 cột chuẩn §16: {list(existing.columns)}")
        if upsert and (existing["run_id"].astype(str) == str(run_id)).any():
            raw_lines = target.read_text(encoding="utf-8").splitlines()
            kept_lines = [raw_lines[0]]
            for ln in raw_lines[1:]:
                if not ln.strip():
                    continue
                rid = next(csv.reader([ln]))[0]
                if rid != str(run_id):
                    kept_lines.append(ln)
            kept_lines.append(serialized_line)
            target.write_text("\n".join(kept_lines) + "\n", encoding="utf-8", newline="\n")
        else:
            needs_nl = target.read_bytes()[-1:] not in (b"\n", b"\r")
            with open(target, "a", encoding="utf-8", newline="\n") as f:
                if needs_nl:
                    f.write("\n")
                f.write(serialized_line + "\n")
    else:
        header_line = ",".join(LOG_COLUMNS)
        target.write_text(f"{header_line}\n{serialized_line}\n", encoding="utf-8", newline="\n")
    return pd.read_csv(target)
