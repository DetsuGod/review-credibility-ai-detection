"""AccTEMPO (plan mục 7.3; công thức đúng Notebook GV C4 §2.5, §4.3, (B.1)–(B.4)).

S_perf = (MacroF1 · BalancedAcc · (MCC+1)/2 · (κ+1)/2)^(1/4)
S_san+ = (s_nan · s_maj/jsd · s_ent · s_drift · s_eff · s_leak)^(1/6)
M3 = S_perf^0,6 · S_san+^0,4;  M2 = trung bình M3 trên hội đồng mô hình;  M1 = Σ w_p · M2(p).
Mặt phẳng chẩn đoán: x = S_san+, y = S_perf, ngưỡng (0,75; 0,70).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

LN2 = np.log(2)
SAN_KEYS = ["s_nan", "s_maj/jsd", "s_ent", "s_drift", "s_eff", "s_leak"]
W_PHASE = (0.4, 0.3, 0.2, 0.1)


def clip_renorm(P, delta=1e-10):
    P = np.clip(np.asarray(P, dtype=float), delta, None)
    return P / P.sum(axis=1, keepdims=True)


def jsd(p, q) -> float:
    p, q = np.asarray(p, float) / np.sum(p), np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2

    def kl(a, b):
        k = a > 0
        return float(np.sum(a[k] * np.log(a[k] / b[k])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def perf(y_true, y_pred) -> dict:
    return {"MacroF1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "BalancedAcc": balanced_accuracy_score(y_true, y_pred),
            "MCC": matthews_corrcoef(y_true, y_pred), "kappa": cohen_kappa_score(y_true, y_pred)}


def s_perf(p: dict) -> float:
    return float((p["MacroF1"] * p["BalancedAcc"] * (p["MCC"] + 1) / 2 * (p["kappa"] + 1) / 2) ** 0.25)


def s_nan(P, eps=1e-3) -> float:
    P = np.asarray(P, float)
    return float(np.isfinite(P).all() and np.max(np.abs(P.sum(axis=1) - 1)) <= eps)


def s_jsd(P, ref) -> float:
    return float(1 - jsd(clip_renorm(P).mean(axis=0), ref) / LN2)


def s_ent(P) -> float:
    P = clip_renorm(P)
    h = -(P * np.log(P)).sum(axis=1) / np.log(P.shape[1])
    return float(1 - min(abs(float(np.median(h)) - 0.5) / 0.5, 1))


s_drift = s_jsd   # cùng công thức, tham chiếu = phân phối nhãn thật của tập đánh giá


def s_leak(miss_tr, y_tr, miss_ev, y_ev) -> float:
    """1 − AUC của LR chỉ học trên chỉ báo thiếu (1 = thiếu); mặt nạ hằng -> 0,5 (không có lối tắt)."""
    miss_tr, miss_ev = np.asarray(miss_tr, float), np.asarray(miss_ev, float)
    if miss_tr.size == 0 or miss_tr.std(axis=0).max() == 0:
        return 0.5
    pr = LogisticRegression(max_iter=1000).fit(miss_tr, y_tr).predict_proba(miss_ev)[:, 1]
    return float(1 - roc_auc_score(y_ev, pr))


def s_san(sub: dict) -> float:
    return float(np.prod([sub[k] for k in SAN_KEYS]) ** (1 / 6))


def m3(Sp: float, Ss: float, alpha=0.6, beta=0.4) -> float:
    return float(Sp ** alpha * Ss ** beta)


def levels(tbl: pd.DataFrame, phases=("P1", "P2", "P3", "P4"), w_phase=W_PHASE):
    """tbl có cột version, model, phase, M3 -> (M2 theo pha, M1 theo phiên bản)."""
    M2 = tbl.groupby(["version", "phase"])["M3"].mean().unstack()[list(phases)]
    M1 = (M2 * pd.Series(dict(zip(phases, w_phase)))).sum(axis=1)
    return M2, M1


def quadrant(x: float, y: float, x0=0.75, y0=0.70) -> str:
    if x >= x0:
        return "Q1" if y >= y0 else "Q4"
    return "Q2" if y >= y0 else "Q3"


def config_row(y_ev, P, prior_tr, s_eff_val: float, s_leak_val: float) -> dict:
    """Một ô (phiên bản × mô hình × pha) từ xác suất 2 lớp ``P`` trên tập đánh giá."""
    y_ev = np.asarray(y_ev, int)
    pr = perf(y_ev, P.argmax(axis=1))
    ref_ev = np.bincount(y_ev, minlength=P.shape[1]) / len(y_ev)
    sub = {"s_nan": s_nan(P), "s_maj/jsd": s_jsd(P, prior_tr), "s_ent": s_ent(P),
           "s_drift": s_drift(P, ref_ev), "s_eff": s_eff_val, "s_leak": s_leak_val}
    Sp, Ss = s_perf(pr), s_san(sub)
    return {**pr, **sub, "S_perf": Sp, "S_san": Ss, "M3": m3(Sp, Ss), "quadrant": quadrant(Ss, Sp)}
