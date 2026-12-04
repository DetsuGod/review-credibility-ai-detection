"""Độ đo phân loại nhị phân, đa lớp và hiệu chỉnh xác suất dùng chung (Task 13).

Nguồn công thức & quy ước:
- Notebook GV `DS317_C7_he_thong_phan_loai_van_dung_do_an.ipynb` (§4.1–4.4, §5.1–5.3).
- `KE_HOACH_DO_AN_DS317.md` Mục 10.1 (Accuracy, Precision, Recall, F1, Macro-F1,
  Balanced Accuracy, MCC, Cohen's kappa, ROC-AUC, PR-AUC [Average Precision],
  FPR tố oan, ECE/Brier).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_div(a: float, b: float) -> float:
    """Phép chia an toàn: 0/0 -> 0 (tương đương zero_division=0). Nguồn: Notebook GV C7 §4.1."""
    return float(a / b) if b else 0.0


def binary_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Đếm (TP, FP, FN, TN) từ hai vector nhãn 0/1; lớp dương là 1. Nguồn: Notebook GV C7 §4.1."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    return (
        int(np.sum((yt == 1) & (yp == 1))),
        int(np.sum((yt == 0) & (yp == 1))),
        int(np.sum((yt == 1) & (yp == 0))),
        int(np.sum((yt == 0) & (yp == 0))),
    )


def binary_metrics(tp: int, fp: int, fn: int, tn: int, beta: float = 2.0) -> dict[str, float]:
    """Các độ đo nhị phân từ 4 ô ma trận nhầm lẫn. Nguồn: Notebook GV C7 §4.1."""
    n = tp + fp + fn + tn
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "Accuracy": _safe_div(tp + tn, n),
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "FPR": _safe_div(fp, fp + tn),
        "NPV": _safe_div(tn, tn + fn),
        "F1": _safe_div(2 * prec * rec, prec + rec),
        f"F{beta:g}": _safe_div((1 + beta ** 2) * prec * rec, beta ** 2 * prec + rec),
        "Balanced Acc": (rec + spec) / 2.0,
        "MCC": _safe_div(tp * tn - fp * fn, den),
    }


def _sorted_counts(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sắp điểm giảm dần, gom các mẫu trùng điểm thành một ngưỡng. Nguồn: Notebook GV C7 §4.2."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    s, yy = score[order], y[order]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tps = np.cumsum(yy)[last]
    fps = (last + 1) - tps
    return s[last], tps, fps


def roc_points(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Các điểm (FPR, TPR, threshold) khi quét ngưỡng giảm dần. Nguồn: Notebook GV C7 §4.2."""
    thr, tps, fps = _sorted_counts(y, score)
    return np.r_[0.0, fps / fps[-1]], np.r_[0.0, tps / tps[-1]], np.r_[np.inf, thr]


def auc_trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    """Diện tích hình thang dưới đường cong. Nguồn: Notebook GV C7 §4.2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def auc_rank(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC theo Mann-Whitney U (xử lý điểm trùng bằng average rank). Nguồn: Notebook GV C7 §4.2."""
    y = np.asarray(y).astype(int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(np.asarray(score, float)).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_points(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Các điểm (Recall, Precision, threshold) trên đường PR. Nguồn: Notebook GV C7 §4.2."""
    thr, tps, fps = _sorted_counts(y, score)
    return tps / tps[-1], tps / (tps + fps), thr


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """PR-AUC theo Average Precision = sum((R_n - R_{n-1}) * P_n). Nguồn: Notebook GV C7 §4.2 & §5.2."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return float("nan")
    rec, prec, _ = pr_points(y, score)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def confusion_matrix_k(y_true: Any, y_pred: Any, labels: list[Any]) -> np.ndarray:
    """Ma trận nhầm lẫn K x K (hàng=thực tế, cột=dự đoán). Nguồn: Notebook GV C7 §4.4."""
    pos = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(y_true, y_pred):
        cm[pos[a], pos[b]] += 1
    return cm


def ovr_table(cm: np.ndarray, labels: list[Any] | None = None) -> pd.DataFrame:
    """Bảng One-vs-Rest cho từng lớp. Nguồn: Notebook GV C7 §4.4."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    t, p = cm.sum(axis=1), cm.sum(axis=0)
    prec = np.divide(tp, p, out=np.zeros_like(tp), where=p > 0)
    rec = np.divide(tp, t, out=np.zeros_like(tp), where=t > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    idx = labels if labels is not None else list(range(len(cm)))
    return pd.DataFrame(
        {
            "TP": tp,
            "FN": t - tp,
            "FP": p - tp,
            "TN": cm.sum() - t - p + tp,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "support": t,
        },
        index=idx,
    )


def multiclass_metrics(cm: np.ndarray) -> dict[str, float]:
    """Accuracy, Macro/Weighted/Micro, Balanced Acc, MCC (Gorodkin), Cohen's kappa. Nguồn: Notebook GV C7 §4.4."""
    cm = np.asarray(cm, dtype=float)
    o = ovr_table(cm)
    s, c = cm.sum(), np.trace(cm)
    t, p = cm.sum(axis=1), cm.sum(axis=0)
    den = np.sqrt((s ** 2 - (p ** 2).sum()) * (s ** 2 - (t ** 2).sum()))
    pe = (t * p).sum() / (s ** 2) if s > 0 else 0.0
    micro_p = _safe_div(o.TP.sum(), o.TP.sum() + o.FP.sum())
    micro_r = _safe_div(o.TP.sum(), o.TP.sum() + o.FN.sum())
    return {
        "Accuracy": _safe_div(c, s),
        "Macro-P": float(o.Precision.mean()),
        "Macro-R": float(o.Recall.mean()),
        "Macro-F1": float(o.F1.mean()),
        "Weighted-F1": float((o.F1 * o.support).sum() / s) if s > 0 else 0.0,
        "Micro-F1": _safe_div(2.0 * micro_p * micro_r, micro_p + micro_r),
        "Balanced Acc": float(o.Recall.mean()),
        "MCC": float((c * s - (p * t).sum()) / den) if den > 0 else 0.0,
        "Kappa": float((c / s - pe) / (1.0 - pe)) if (s > 0 and pe < 1.0) else 0.0,
    }


def s_perf(m: dict[str, float]) -> float:
    """Điểm tổng hợp S_perf (TEMPO-DQ). Nguồn: Notebook GV C7 §4.4."""
    return float((m["Macro-F1"] * m["Balanced Acc"] * ((m["MCC"] + 1.0) / 2.0) * ((m["Kappa"] + 1.0) / 2.0)) ** 0.25)


def brier_score(y_true_01: np.ndarray, prob_pos: np.ndarray) -> float:
    """Brier score nhị phân = mean((p - y)^2)."""
    yt = np.asarray(y_true_01, dtype=float)
    pp = np.asarray(prob_pos, dtype=float)
    return float(np.mean((pp - yt) ** 2))


def expected_calibration_error(y_true_01: np.ndarray, prob_pos: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) với `n_bins` khoảng đều trên [0, 1]."""
    yt = np.asarray(y_true_01, dtype=float)
    pp = np.clip(np.asarray(prob_pos, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (pp >= lo) & (pp <= hi if i == n_bins - 1 else pp < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(yt[mask])) - float(np.mean(pp[mask])))
    return float(ece)
