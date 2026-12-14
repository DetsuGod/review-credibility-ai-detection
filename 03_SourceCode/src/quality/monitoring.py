"""Step 8 Model & Data Drift Monitoring Module (Task 46 — `v1_opspam` & `v1_deception`).

Implements Plan §11.1, §11.2, Decision `06/12/2026` (`KE_HOACH_DOI_DU_LIEU_T2.md`), and
C4/C7/C10 guidelines:
- Replaces time-based PSI with **simulated batch (`0..9`)**, **hotel entity (`entity`)**, and
  **cross-domain (`domain`)** drift monitoring (because S1 lacks review timestamps).
- Computes **PSI** (reusing `src.quality.psi`), **Jensen-Shannon Divergence** (`src.quality.acctempo.jsd`),
  and **Kolmogorov-Smirnov two-sample test** (`scipy.stats.ks_2samp`) on pure-text features,
  S2 `rating`, and prediction score distributions (`p_AI`, `p_Gia`).
- Applies hierarchical alerts (`GREEN < 0.10`, `YELLOW 0.10..0.25`, `RED >= 0.25`) with explicit
  `C10 §9 Error #7` guard (high PSI on an isolated hotel/source does not automatically imply retraining).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.paths import MODEL, PROCESSED_DATA, RESULTS
from src.quality import psi
from src.quality.acctempo import jsd as acctempo_jsd
from src.quality.bi_metrics import VALID_BENCHMARKS, clean_batch_for_comparison, load_safe_split_df

B8_DIR = RESULTS / "b8_giam_sat"

PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25

_WORD_RE = re.compile(r"[A-Za-z']+")
_PRON_1SG = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'll", "i'd"}

MONITORED_NUMERIC_FEATURES: tuple[tuple[str, str], ...] = (
    ("word_count", "Độ dài từ (word_count)"),
    ("char_len", "Độ dài ký tự (char_len)"),
    ("avg_word_len", "Độ dài trung bình từ"),
    ("digit_ratio", "Tỷ lệ chữ số (chống FP)"),
    ("upper_word_ratio", "Tỷ lệ từ IN HOA (cảnh báo định kiến)"),
    ("pron_1sg_ratio", "Tỷ lệ đại từ ngôi 1 (I/my)"),
    ("excl_ratio", "Tỷ lệ dấu chấm than (!)"),
)


def classify_psi_level(val: float) -> str:
    """Classify PSI according to Plan §11.1 thresholds (`<0.10`, `0.10-0.25`, `>=0.25`)."""
    if not np.isfinite(val):
        return "NOT_MEASURABLE"
    if val >= PSI_ALERT_THRESHOLD:
        return "RED"
    if val >= PSI_WARN_THRESHOLD:
        return "YELLOW"
    return "GREEN"


def psi_badge_text(level: str) -> str:
    """Return human-readable Vietnamese badge label for a PSI alert level."""
    mapping = {
        "GREEN": "Ổn định (< 0.10)",
        "YELLOW": "Cảnh báo (0.10 - 0.25)",
        "RED": "Báo động (>= 0.25)",
        "NOT_MEASURABLE": "Không đủ mẫu",
    }
    return mapping.get(level, level)


def _single_text_monitor_stats(text: str) -> tuple[float, float, float, float, float, float, float]:
    s = str(text or "")
    n_chars = max(len(s), 1)
    words = _WORD_RE.findall(s)
    wc = float(len(words))
    denom_w = max(wc, 1.0)
    avg_wl = float(sum(len(w) for w in words) / denom_w) if words else 0.0
    digits = sum(1 for ch in s if ch.isdigit()) / n_chars
    upper_w = sum(1 for w in words if len(w) >= 2 and w.isupper()) / denom_w
    p1sg = sum(1 for w in words if w.lower() in _PRON_1SG) / denom_w
    excl = s.count("!") / n_chars
    return (wc, float(len(s)), avg_wl, float(digits), float(upper_w), float(p1sg), float(excl))


def extract_monitoring_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract normalized pure-text monitoring features + optional `rating`, `p_AI`, `p_Gia`."""
    cleaned = clean_batch_for_comparison(df) if "text" in df.columns else df.copy()
    texts = cleaned["text"].fillna("").astype(str)
    stats = [_single_text_monitor_stats(t) for t in texts]
    out = pd.DataFrame(
        stats,
        columns=[name for name, _ in MONITORED_NUMERIC_FEATURES],
        index=df.index,
    )
    for col in ("rating", "p_AI", "p_Gia", "p_ai", "p_gia"):
        if col in df.columns:
            norm_name = {"p_ai": "p_AI", "p_gia": "p_Gia"}.get(col, col)
            out[norm_name] = pd.to_numeric(df[col], errors="coerce")
    return out


def compute_jsd_aligned(
    ref_series: pd.Series,
    cur_series: pd.Series,
    numeric: bool = True,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute base-e Jensen-Shannon Divergence aligned on quantile/category buckets."""
    ref_clean = ref_series.dropna()
    cur_clean = cur_series.dropna()
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return float("nan")
    if numeric:
        r_f = ref_clean.astype(float).to_numpy()
        c_f = cur_clean.astype(float).to_numpy()
        edges = np.unique(np.quantile(r_f, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 2:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        p = pd.Series(pd.cut(r_f, edges)).value_counts(normalize=True, sort=False).to_numpy(dtype=float) + eps
        q = pd.Series(pd.cut(c_f, edges)).value_counts(normalize=True, sort=False).to_numpy(dtype=float) + eps
    else:
        cats = sorted(set(ref_clean.astype(str)) | set(cur_clean.astype(str)))
        p = ref_clean.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy(dtype=float) + eps
        q = cur_clean.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy(dtype=float) + eps
    return float(acctempo_jsd(p, q))


def compute_drift_metrics(
    ref_series: pd.Series,
    cur_series: pd.Series,
    numeric: bool = True,
    bins: int = 10,
) -> dict[str, Any]:
    """Compute PSI (via `src.quality.psi`), JSD (`acctempo.jsd`), KS test, and alert tier."""
    r = ref_series.dropna()
    c = cur_series.dropna()
    if len(r) < 5 or len(c) < 5:
        return {
            "n_ref": int(len(r)),
            "n_cur": int(len(c)),
            "ref_mean": float(r.astype(float).mean()) if numeric and len(r) else float("nan"),
            "cur_mean": float(c.astype(float).mean()) if numeric and len(c) else float("nan"),
            "psi": float("nan"),
            "jsd": float("nan"),
            "ks_stat": float("nan"),
            "ks_pvalue": float("nan"),
            "alert_level": "NOT_MEASURABLE",
            "status_vi": "Không đủ mẫu (< 5)",
        }

    if numeric:
        r_use = r.astype(float)
        c_use = c.astype(float)
        psi_val = float(psi(r_use, c_use, bins=bins, numeric=True))
        jsd_val = compute_jsd_aligned(r_use, c_use, numeric=True, bins=bins)
        ks_res = ks_2samp(r_use.to_numpy(), c_use.to_numpy())
        ks_stat = float(ks_res.statistic)
        ks_p = float(ks_res.pvalue)
        ref_mean = float(r_use.mean())
        cur_mean = float(c_use.mean())
    else:
        r_use = r.astype(str)
        c_use = c.astype(str)
        psi_val = float(psi(r_use, c_use, bins=bins, numeric=False))
        jsd_val = compute_jsd_aligned(r_use, c_use, numeric=False, bins=bins)
        ks_stat, ks_p = float("nan"), float("nan")
        ref_mean, cur_mean = float("nan"), float("nan")

    level = classify_psi_level(psi_val)
    return {
        "n_ref": int(len(r)),
        "n_cur": int(len(c)),
        "ref_mean": ref_mean,
        "cur_mean": cur_mean,
        "psi": psi_val,
        "jsd": jsd_val,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_p,
        "alert_level": level,
        "status_vi": psi_badge_text(level),
    }


def _suggested_feature_action(feat_key: str, level: str) -> str:
    if level == "GREEN":
        return "Theo dõi định kỳ; giữ nguyên ngưỡng hiện hành."
    if feat_key in {"p_AI", "p_Gia"}:
        if level == "RED":
            return "PSI xác suất >= 0.25: kiểm mẫu vùng xám A6, đối chiếu nhãn >= 200 mẫu; kích hoạt Champion-Challenger nếu Macro-F1 tụt > 5 điểm."
        return "Cảnh báo trôi điểm số dự đoán: kiểm tra tỷ lệ hàng đợi A6 và khiếu nại tố oan KPI-03."
    if feat_key == "upper_word_ratio":
        return "Cảnh báo định kiến chữ IN HOA (mẫu S1b_2402): kiểm soát chuẩn hóa/kẹp trần trước khi retrain."
    if feat_key in {"word_count", "char_len"}:
        if level == "RED":
            return "Độ dài lệch mạnh (>= 0.25): kiểm C10 Lỗi 7 (khác biệt tự nhiên theo khách sạn/lĩnh vực hay chuyển phân bố review ngắn AI)."
        return "Theo dõi tỷ lệ review ngắn (< 200 ký tự) lọt T1 và nhóm neg|ngan ở T2."
    if level == "RED":
        return "Điều tra nguồn dữ liệu / kiểm CLDL 6 khía cạnh & kiểm tra lệch lĩnh vực (domain shift)."
    return "Tiếp tục theo dõi trên 3 lô liên tiếp trước khi kích hoạt huấn luyện lại."


def try_score_t2_pp2a_live(df: pd.DataFrame, benchmark: str = "v1_opspam") -> tuple[pd.Series | None, str]:
    """Optional live scoring of `p_Gia` using locked `PP #2a` Task 39 checkpoint if present on disk."""
    ckpt = MODEL / "tier2" / "stability_5seed" / f"v1_{benchmark}_pp2a_hybrid_svc_seed2028.joblib"
    if not ckpt.exists():
        return None, "Chưa có checkpoint cục bộ `v1_*_pp2a_hybrid_svc_seed2028.joblib`"
    try:
        import joblib

        clf = joblib.load(ckpt)
        probs = clf.predict_proba(df)[:, 1].astype(float)
        return pd.Series(probs, index=df.index, name="p_Gia"), f"Đã chấm live `p_Gia` bằng `{ckpt.name}`"
    except Exception as exc:
        return None, f"Không thể chấm `p_Gia` live ({exc})"


def load_reference_score_distribution(
    benchmark: str = "v1_opspam",
    layer: str = "T2_pp2a",
) -> pd.Series:
    """Load OOF reference score distribution (`train`-derived only) from Task 13/32 parquets or checkpoint."""
    if layer == "T1_lr" and benchmark == "v1_opspam":
        p = RESULTS / "b6_mo_hinh" / "id13_outputs" / "oof_tier1_baseline_v1_opspam_s2.parquet"
        if p.exists():
            return pd.read_parquet(p)["p"].astype(float)
    p2 = RESULTS / "b6_mo_hinh" / "id32_outputs" / "local_parquets" / f"oof_{benchmark}_pp2a_hybrid_svc.parquet"
    if p2.exists():
        return pd.read_parquet(p2)["p"].astype(float)
    p14 = RESULTS / "b6_mo_hinh" / "id14_outputs" / f"oof_{benchmark}_tfidf_text.parquet"
    if p14.exists():
        return pd.read_parquet(p14)["p"].astype(float)
    return pd.Series(dtype=float)


def evaluate_monitoring_batch(
    cur_df: pd.DataFrame,
    benchmark: str = "v1_opspam",
    ref_df: pd.DataFrame | None = None,
    scope_type: str = "batch",
    score_t2_live: bool = False,
) -> dict[str, Any]:
    """Compute full Step 8 drift report (`PSI`, `JSD`, `KS`) for a live/sliced batch vs `train`."""
    if benchmark not in VALID_BENCHMARKS:
        raise ValueError(f"Unsupported benchmark={benchmark!r}")
    ref_frame = load_safe_split_df("train", benchmark=benchmark) if ref_df is None else ref_df.copy()

    # For S1-only hotel comparisons on v1_opspam, compare against train S1 baseline (avoid S2 artifact)!
    ref_subset_note = f"`{benchmark}/train` (N={len(ref_frame):,})"
    if benchmark == "v1_opspam" and "source" in cur_df.columns and (cur_df["source"].astype(str) == "S1").all():
        s1_ref = ref_frame[ref_frame["source"] == "S1"].reset_index(drop=True)
        if len(s1_ref) >= 50:
            ref_frame = s1_ref
            ref_subset_note = f"`v1_opspam/train S1` (N={len(ref_frame):,}, đối chiếu chuẩn thuần S1)"

    ref_feats = extract_monitoring_features(ref_frame)
    cur_work = cur_df.copy()
    score_note = ""
    if score_t2_live and "p_Gia" not in cur_work.columns and "p_gia" not in cur_work.columns:
        s_gia, score_note = try_score_t2_pp2a_live(cur_work, benchmark=benchmark)
        if s_gia is not None:
            cur_work["p_Gia"] = s_gia

    cur_feats = extract_monitoring_features(cur_work)
    rows: list[dict[str, Any]] = []

    for feat_key, feat_label in MONITORED_NUMERIC_FEATURES:
        m = compute_drift_metrics(ref_feats[feat_key], cur_feats[feat_key], numeric=True, bins=10)
        rows.append(
            {
                "feature": feat_key,
                "mo_ta": feat_label,
                "nhom": "Văn bản & Văn phong",
                **m,
                "hanh_dong": _suggested_feature_action(feat_key, m["alert_level"]),
            }
        )

    # Optional S2 rating
    if "rating" in cur_feats.columns and "rating" in ref_feats.columns:
        if cur_feats["rating"].dropna().shape[0] >= 10 and ref_feats["rating"].dropna().shape[0] >= 10:
            m_rat = compute_drift_metrics(ref_feats["rating"], cur_feats["rating"], numeric=False)
            rows.append(
                {
                    "feature": "rating_S2",
                    "mo_ta": "Phân phối số sao S2 (rating)",
                    "nhom": "Metadata S2",
                    **m_rat,
                    "hanh_dong": _suggested_feature_action("rating_S2", m_rat["alert_level"]),
                }
            )

    # Prediction score distributions (`p_AI`, `p_Gia`)
    for col, ref_layer, desc in [
        ("p_AI", "T1_lr", "Xác suất Tầng 1 (`p_AI`: AI vs Người)"),
        ("p_Gia", "T2_pp2a", "Xác suất Tầng 2 (`p_Gia`: Giả vs Thật)"),
    ]:
        if col in cur_feats.columns and cur_feats[col].dropna().shape[0] >= 10:
            ref_sc = load_reference_score_distribution(benchmark=benchmark, layer=ref_layer)
            if len(ref_sc) >= 20:
                m_sc = compute_drift_metrics(ref_sc, cur_feats[col], numeric=True, bins=10)
                rows.append(
                    {
                        "feature": col,
                        "mo_ta": desc,
                        "nhom": "Phân phối Xác suất Mô hình",
                        **m_sc,
                        "hanh_dong": _suggested_feature_action(col, m_sc["alert_level"]),
                    }
                )

    drift_df = pd.DataFrame(rows)
    valid_psi = drift_df["psi"].dropna()
    max_psi = float(valid_psi.max()) if len(valid_psi) else 0.0
    n_red = int((drift_df["alert_level"] == "RED").sum())
    n_yellow = int((drift_df["alert_level"] == "YELLOW").sum())

    score_rows = drift_df[drift_df["nhom"] == "Phân phối Xác suất Mô hình"]
    score_red = bool((score_rows["alert_level"] == "RED").any()) if not score_rows.empty else False

    verdict = assess_monitoring_verdict(
        max_psi=max_psi,
        n_red=n_red,
        n_yellow=n_yellow,
        score_red=score_red,
        scope_type=scope_type,
        benchmark=benchmark,
    )
    return {
        "benchmark": benchmark,
        "n_cur": int(len(cur_work)),
        "ref_note": ref_subset_note,
        "score_note": score_note,
        "drift_table": drift_df,
        "ref_features": ref_feats,
        "cur_features": cur_feats,
        "max_psi": max_psi,
        "n_red": n_red,
        "n_yellow": n_yellow,
        "verdict": verdict,
    }


def assess_monitoring_verdict(
    max_psi: float,
    n_red: int,
    n_yellow: int,
    score_red: bool = False,
    scope_type: str = "batch",
    benchmark: str = "v1_opspam",
) -> dict[str, str]:
    """Hierarchical alert + C10 §9 Error #7 anti-overreaction check."""
    if score_red or (n_red >= 3 and scope_type == "upload"):
        return {
            "level": "RED",
            "title": "BÁO ĐỘNG ĐỎ (PSI >= 0.25): Nguy cơ trôi phân phối / lệch miền thật — Cần kiểm tra kích hoạt Retrain",
            "action": (
                "1) Đưa ca biên vào hàng đợi A6; 2) Đối chiếu CLDL V0->V2; "
                "3) Lấy >= 200 mẫu hậu kiểm có nhãn thật; chỉ retrain + Champion-Challenger 2 tuần nếu Macro-F1 giảm > 5 điểm hoặc FPR > 10%."
            ),
            "c10_note": "Kiểm tra phân biệt trôi thật vs nhiễu thực thể (C10 §9 Lỗi 7) trước khi huấn luyện lại.",
        }
    if n_red >= 1:
        if scope_type in {"entity", "domain"} or benchmark == "v1_deception":
            return {
                "level": "YELLOW",
                "title": f"CẢNH BÁO PHÂN TẦNG C10 §9 LỖI 7 (Max PSI = {max_psi:.3f} >= 0.25 ở lát cắt {scope_type}): CHƯA huấn luyện lại ngay",
                "action": (
                    "PSI cao xuất phát từ đặc thù văn phong của một khách sạn (`entity`) hoặc lĩnh vực (`doctor`/`restaurant`), "
                    "không đồng nghĩa mô hình tổng thể bị hỏng. Kiểm tra tỷ lệ tố oan `FPR` và tăng biên vùng xám A6 nếu cần."
                ),
                "c10_note": "Áp dụng đúng C10 §9 Lỗi 7: PSI đơn biến cao trên tập con nhỏ không tự động kích hoạt Retrain.",
            }
        return {
            "level": "RED",
            "title": f"BÁO ĐỘNG (Max PSI = {max_psi:.3f} >= 0.25): Có {n_red} chỉ số vượt ngưỡng đỏ",
            "action": "Điều tra nguồn nạp lô mới, chạy cổng CLDL (Trang 04 Tab 2) và theo dõi đủ 3 lô liên tiếp trước khi kích hoạt quy trình Retrain.",
            "c10_note": "Tuân thủ C10 §9 Lỗi 7: kiểm CLDL trước, retrain khi kéo dài hoặc chất lượng mô hình suy giảm.",
        }
    if n_yellow >= 1 or max_psi >= PSI_WARN_THRESHOLD:
        return {
            "level": "YELLOW",
            "title": f"CẢNH BÁO VÀNG (0.10 <= Max PSI = {max_psi:.3f} < 0.25): Có {n_yellow} chỉ số trôi nhẹ",
            "action": "Giữ nguyên mô hình đương nhiệm; tiếp tục giám sát trên 3 lô kế tiếp và ưu tiên mẫu vùng xám ở Trang 02.",
            "c10_note": "Trong vùng đệm 0.10–0.25 theo Plan §11.1 — tuyệt đối chưa huấn luyện lại.",
        }
    return {
        "level": "GREEN",
        "title": f"TRẠNG THÁI ỔN ĐỊNH (Max PSI = {max_psi:.3f} < 0.10): Dữ liệu & điểm dự đoán đồng nhất với `train`",
        "action": "Duy trì giám sát định kỳ mỗi lô và kiểm toán mẫu hậu kiểm hằng tuần.",
        "c10_note": "Không có dấu hiệu trôi phân phối.",
    }


def build_drift_probe_csv(benchmark: str = "v1_opspam", scenario: str = "short_caps_shift", seed: int = 317) -> pd.DataFrame:
    """Build a safe `val`-derived CSV simulating realistic drift scenarios (never opens `test`)."""
    val_df = load_safe_split_df("val", benchmark=benchmark)
    keep = [c for c in ("review_id", "source", "domain", "entity", "polarity", "rating", "label_raw", "text") if c in val_df.columns]
    if scenario == "doctor_domain" and benchmark == "v1_deception":
        sub = val_df[val_df["domain"] == "doctor"].copy()
        return sub[keep].reset_index(drop=True)
    if scenario == "sofitel_hotel" and benchmark == "v1_opspam":
        sub = val_df[(val_df["source"] == "S1") & (val_df["entity"] == "sofitel")].copy()
        return sub[keep].reset_index(drop=True)

    # Synthetic LLM/stylometry drift probe built strictly from val rows (e.g. short noisy + ALL CAPS shift)
    base = val_df.sample(n=min(120, len(val_df)), random_state=seed)[keep].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    for i in range(len(base)):
        words = str(base.loc[i, "text"]).split()
        short = " ".join(words[: max(8, min(18, len(words) // 3))])
        if i % 3 == 0:
            short = short.upper() + "!!!"
        elif rng.random() < 0.5:
            short = f"My stay was awesome! {short}"
        base.loc[i, "text"] = short
        base.loc[i, "review_id"] = f"DRIFT_PROBE_{i:03d}"
    return base


def get_monitoring_plan_table() -> pd.DataFrame:
    """Return simplified Step 8 Monitoring Plan table without Markdown punctuation."""
    rows = [
        (
            "M-01",
            "Độ trôi văn bản đầu vào (PSI 7 chỉ số văn phong và độ dài)",
            "Cảnh báo: 0.10 - 0.25 | Báo động: >= 0.25",
            "Mỗi lô, mỗi khách sạn, mỗi lĩnh vực",
            "Theo dõi trong 3 lô; nếu vẫn đỏ hoặc điểm dữ liệu < 0.95 thì kiểm tra nguyên nhân và chuẩn bị huấn luyện lại",
        ),
        (
            "M-02",
            "Độ trôi xác suất dự đoán (Tầng 1 AI và Tầng 2 Giả)",
            "Cảnh báo: 0.10 - 0.25 | Báo động: >= 0.25",
            "Mỗi lô suy luận",
            "Kiểm tra tỷ lệ ca rơi vào vùng xám; hậu kiểm tối thiểu 200 mẫu có nhãn để đánh giá thay thế mô hình",
        ),
        (
            "M-03",
            "Điểm chất lượng dữ liệu sạch (6 khía cạnh)",
            "Cảnh báo: < 0.95 | Chặn lô: < 0.85",
            "Trước khi chấm điểm mỗi lô",
            "Tự động chặn lô lỗi định dạng, trùng lặp hoặc thiếu cột; bảo đảm không rò rỉ nhãn",
        ),
        (
            "M-04",
            "Tỷ lệ chuyển vào hàng đợi vùng xám",
            "> 20% số bài hoặc vượt tải người duyệt",
            "Mỗi lô / Hằng ngày",
            "Nới hoặc siết biên vùng xám quanh ngưỡng Tầng 1 và Tầng 2 để cân bằng tải kiểm duyệt viên",
        ),
        (
            "M-05",
            "Macro-F1 3 lớp trên mẫu hậu kiểm (>= 200 mẫu)",
            "Giảm > 5% so với mốc chuẩn (hoặc < 0.85)",
            "Hằng tuần",
            "Chạy thử song song mô hình ứng viên mới trong 2 tuần để kiểm chứng mức cải thiện",
        ),
        (
            "M-06",
            "Tỷ lệ tố oan khách thật (KPI-03)",
            "> 10.0%",
            "Hằng tuần",
            "Tăng ngưỡng Tầng 2 hoặc chuyển thêm ca biên vào hàng đợi; rà soát nhóm bài ngắn và viết IN HOA toàn bài",
        ),
    ]
    return pd.DataFrame(rows, columns=["Ma_CHI_SO", "Chi_so_Giam_sat", "Nguong_Canh_bao", "Tan_suat_Truc_do", "Hanh_dong_Khac_phuc"])


def get_failure_modes_table() -> pd.DataFrame:
    """Return 6 concise failure modes without Markdown punctuation."""
    rows = [
        (
            "FM-01",
            "Rò rỉ thời gian",
            "Thiết kế hệ thống",
            "Dữ liệu gốc không có ngày đăng thật; dễ học nhầm ngữ cảnh nếu trộn theo thời gian giả.",
            "Không tạo đặc trưng ngày từ nguồn gốc; lưu thời điểm chấm thực tế để chia theo thứ tự thời gian.",
        ),
        (
            "FM-02",
            "Thiếu dữ liệu và lệch định dạng",
            "Kiểm soát đầu vào",
            "Nguồn gốc thiếu điểm sao hoặc cảm xúc; nhiều khoảng trắng thừa hoặc bài viết IN HOA toàn bộ.",
            "Chuẩn hóa văn bản đồng bộ, khử trùng lặp qua 4 bước làm sạch trước khi đưa vào mô hình.",
        ),
        (
            "FM-03",
            "Trôi phân phối và LLM đời mới",
            "Giám sát mô hình",
            "Dữ liệu AI cũ hơn chu kỳ 2 năm; bài AI quá ngắn (< 200 ký tự) dễ lọt Tầng 1 khi văn phong đổi.",
            "Đo PSI từng lô trên văn bản và xác suất; thu thập thêm mẫu LLM đời mới trước khi huấn luyện lại.",
        ),
        (
            "FM-04",
            "Nhãn nhiễu và mất cân bằng thực tế",
            "Hiệu chuẩn xác suất",
            "Tập huấn luyện cân bằng 50/50 trong khi thực tế chỉ 5% - 15% bài xấu; dễ tố oan nếu chưa hiệu chuẩn.",
            "Duy trì hiệu chuẩn nhiệt độ và ngưỡng đã khóa; hiệu chỉnh lại ngưỡng khi tỷ lệ bài xấu thực tế đổi.",
        ),
        (
            "FM-05",
            "Lệch lĩnh vực và địa điểm mới",
            "Kiểm chứng chéo miền",
            "Bài ở lĩnh vực bác sĩ, nhà hàng hoặc khách sạn chưa gặp từng có tỷ lệ tố oan cao (tới 27.5%).",
            "Đo PSI riêng theo từng lĩnh vực và địa điểm; mở rộng hàng đợi vùng xám khi xuất hiện miền mới.",
        ),
        (
            "FM-06",
            "Ngụy trang phong cách tinh vi",
            "Phân tích lỗi",
            "Người có chuyên môn viết giả cài số liệu cụ thể giống khách thật (tỷ lệ bỏ sót 19.6%).",
            "Theo dõi tỷ lệ bỏ sót trên nhóm bài ngắn/tiêu cực và bổ sung tín hiệu xác thực giao dịch khi vận hành.",
        ),
    ]
    return pd.DataFrame(rows, columns=["Ma_Che_do", "Ten_Che_do_Loi", "Nguon_Yeu_cau", "Dau_hieu_Nhan_biet_v1", "Hanh_dong_Khac_phuc"])


def get_retraining_policy_table() -> pd.DataFrame:
    """Return 3 concise Retraining Policy modes without Markdown punctuation."""
    rows = [
        (
            "Định kỳ hằng tháng",
            "Mỗi 30 ngày",
            "Tích lũy đủ dữ liệu hậu kiểm mới",
            "Huấn luyện cập nhật mô hình chính và hiệu chuẩn lại ngưỡng để giữ tỷ lệ tố oan <= 10%.",
        ),
        (
            "Theo kích hoạt cảnh báo",
            "Ngay khi vượt ngưỡng ở lô hoặc tuần",
            "PSI >= 0.25 kéo dài 3 lô, hoặc F1 giảm > 5%, hoặc tố oan > 10%",
            "Kiểm tra chất lượng dữ liệu trước; nếu lỗi do lệch mô hình thì gom tối thiểu 500 mẫu mới để huấn luyện lại.",
        ),
        (
            "Thử nghiệm song song (Champion - Challenger)",
            "Chạy song song tối thiểu 14 ngày",
            "Bắt buộc trước khi thay mô hình chính thức",
            "Đánh giá đồng thời trên cùng luồng bài viết; chỉ thay thế khi mô hình mới vượt trội về F1 và giữ tố oan <= 10%.",
        ),
    ]
    return pd.DataFrame(rows, columns=["Co_che", "Tan_suat_Thoi_luong", "Dieu_kien_Kich_hoat_Thay_the", "Quy_trinh_Thuc_thi"])
