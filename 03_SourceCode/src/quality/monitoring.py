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
    """Return official Step 8 Monitoring Plan synced with §11.1, Decision 06/12/2026 & PRE_REGISTRATION v1."""
    rows = [
        (
            "M-01",
            "PSI đặc trưng văn bản & phong cách (7 chỉ số `text_only` + `rating` S2 nếu có)",
            "Vàng `0.10–0.25` | Đỏ **`>= 0.25`**",
            "Mỗi lô giả lập `0..9`, mỗi khách sạn `entity`, mỗi lĩnh vực `domain` *(bỏ trục ngày S1)*",
            "Kiểm C10 Lỗi 7; nếu đỏ kéo dài `>= 3` lô hoặc `DQ < 0.95` thì điều tra trôi & chuẩn bị Retrain",
        ),
        (
            "M-02",
            "PSI / JSD / KS phân phối xác suất `p_AI` (T1) & `p_Gia` (T2 Primary `SYS-05` / `#2a`)",
            "Vàng `0.10–0.25` | Đỏ **`>= 0.25`**",
            "Mỗi lô suy luận",
            "Kiểm tỷ lệ rơi vào vùng xám; đối chiếu nhãn hậu kiểm `>= 200` mẫu; kích hoạt Champion-Challenger",
        ),
        (
            "M-03",
            "Điểm CLDL 6 khía cạnh (Quality Gate Bronze -> Silver, Bước 4)",
            "`DQ_5dim < 0.95` *(Warn `<0.95`, Block `<0.85`)*",
            "Mỗi lô trước khi suy luận",
            "Cổng CLDL chặn lô lỗi (HTML/khoảng trắng/trùng/mất cột); kiểm tra `s_leak = 0.500`",
        ),
        (
            "M-04",
            "Tỷ lệ gắn cờ & Kích thước Hàng đợi vùng xám `A6` (`margin = ±0.05`)",
            "`Queue > 20.0%` hoặc vượt năng lực duyệt",
            "Mỗi lô / Mỗi ngày vận hành",
            "Nới/siết biên vùng xám quanh `tau1=0.50`, `tau2*=0.550` cân bằng tải kiểm duyệt viên",
        ),
        (
            "M-05",
            "Macro-F1 3 lớp trên mẫu hậu kiểm đã có nhãn (`>= 200` mẫu)",
            "Giảm **`> 5.0` điểm %** so với mốc chốt *(hoặc `< 0.85` KPI-01)*",
            "Hằng tuần",
            "Kích hoạt ngay quy trình **Champion–Challenger** 2 tuần với ngưỡng Bootstrap `CI95 > 0`",
        ),
        (
            "M-06",
            "Tỷ lệ tố oan thực tế `FPR` (`Thật -> Giả/AI`) từ khiếu nại & hậu kiểm",
            "**`> 10.0%`** (`KPI-03 alpha = 0.10`)",
            "Hằng tuần",
            "Nâng `tau2*` (hoặc đưa thêm ca biên `neg|ngan` vào A6); kiểm lệch `domain` & định kiến `ALL CAPS`",
        ),
    ]
    return pd.DataFrame(rows, columns=["Ma_CHI_SO", "Chi_so_Giam_sat", "Nguong_Canh_bao", "Tan_suat_Truc_do", "Hanh_dong_Khac_phuc"])


def get_failure_modes_table() -> pd.DataFrame:
    """Return 6 documented failure modes (§11.2 + Decision 06/12/2026 Domain Shift + Task 45 findings)."""
    rows = [
        (
            "FM-01",
            "Rò rỉ thời gian (Temporal Leakage)",
            "Bắt buộc §11.2",
            "S1 OpSpam (2011) & Deception (2013) không có timestamp; mô hình triển khai dễ học nhầm ngữ cảnh tương lai nếu trộn lô mới.",
            "Cấm tạo đặc trưng ngày từ S1; áp dụng kiểm `group_id`/`entity` split & lưu trữ lô theo thời điểm chấm hệ thống (`dim_time`) để chia out-of-time khi có log thực.",
        ),
        (
            "FM-02",
            "Thiếu dữ liệu & Bất nhất nguồn (Schema/Formatting Drift)",
            "Bắt buộc §11.2",
            "S1 thiếu `rating`/`category`; S2 thiếu `polarity` (`Completeness=0.84` ở V0); 41% S2 có khoảng trắng đôi; phân tích lỗi phát hiện định kiến viết IN HOA toàn bài (`S1b_2402`, `upper_word_ratio=1.0`).",
            "Ép mọi đầu vào qua `src.serve.preprocess` (`text_only`), cổng Quality Gate A7 + 4 cải thiện của Lên trước inference; kẹp trần `upper_word_ratio` ở thế hệ mô hình kế tiếp.",
        ),
        (
            "FM-03",
            "Trôi phân phối & LLM thế hệ mới (Concept & Covariate Drift)",
            "Bắt buộc §11.2",
            "`Timeliness = 0.0` (GPT-2 2019 cũ hơn chu kỳ LLM 2 năm); review AI ngắn `< 200 ký tự` lọt T1 (`~1.1–1.5%`); phân phối độ dài/từ vựng biến đổi mạnh (`PSI >= 0.25`).",
            "Giám sát PSI/JSD/KS từng lô cho độ dài + 7 biến văn phong + `p_AI`/`p_Gia`; thu thập mẫu LLM đời mới có nhãn; loại trừ giả dương bằng quy tắc `C10 §9 Lỗi 7` trước khi Retrain.",
        ),
        (
            "FM-04",
            "Nhãn nhiễu, mất cân bằng & Lệch Prior thực tế (`5%–15%` vs `50%`)",
            "Bắt buộc §11.2 & Quy đổi chi phí",
            "OpSpam cân bằng `50/50` khác thực tế sàn (`5–15%` review xấu); phân tích lỗi phát hiện nhiễu nhãn cực tính gốc (`S1_neg_t_monaco_6`, `S1b_1499`); nếu không hiệu chuẩn sẽ nổ tố oan `FPR`.",
            "Giữ nguyên `Temperature Scaling (T*=0.7696) + Asymmetric Focal + OOF tau2*=0.550` (`SYS-05`); ưu tiên `PR-AUC` & theo dõi tỷ lệ khiếu nại hằng tuần; hiệu chỉnh lại `tau2*` khi prior dịch.",
        ),
        (
            "FM-05",
            "Lệch lĩnh vực & Thực thể chưa từng gặp (Domain & Entity Shift)",
            "Đổi dữ liệu T2 (06/12/2026)",
            "Review ngoài khách sạn (`doctor`, `restaurant`): ở `T45`, `PP #2a` vấp `doctor FPR = 27.5%`, ngay cả `H2-M2_cal` dù đã cắt giảm vẫn còn `doctor FPR = 27.5%` và OpSpam `sofitel FPR = 27.5%` (`#2a`), gấp đôi `monaco`.",
            "Theo dõi PSI riêng theo từng `entity` & `domain` (thay trục ngày); cảnh báo phân tầng khi tỷ lệ `doctor`/lĩnh vực mới tăng; bật hàng đợi `A6` (`margin=0.10–0.15`) cắt `50%` lỗi chéo miền.",
        ),
        (
            "FM-06",
            "Ngụy trang phong cách & Nhân viên nội bộ (`Employee Mimicry`)",
            "Mở rộng từ phân tích lỗi (Hải & Khánh)",
            "Review giả do nhân viên viết (`writer_type=employee` trong Deception, `FN=19.64%` gấp `4.5x` `turker`) hoặc cài mốc thời gian/số tiền thật (`S1b_0959`) qua mặt mô hình thuần văn bản.",
            "Theo dõi tỷ lệ `FN` trên mẫu hậu kiểm phân tầng theo độ dài (`neg|ngan`) & token chuyên ngành; kết hợp tín hiệu hành vi xác thực giao dịch ngoài phạm vi `text_only` ở giai đoạn sản xuất.",
        ),
    ]
    return pd.DataFrame(rows, columns=["Ma_Che_do", "Ten_Che_do_Loi", "Nguon_Yeu_cau", "Dau_hieu_Nhan_biet_v1", "Hanh_dong_Khac_phuc"])


def get_retraining_policy_table() -> pd.DataFrame:
    """Return 3-mode Retraining Policy (Periodic, Triggered, Champion-Challenger) synced with §11.2."""
    rows = [
        (
            "Định kỳ (Scheduled)",
            "Mỗi tháng 1 lần (chu kỳ 30 ngày)",
            "Không cần ngưỡng vi phạm; dùng dữ liệu hậu kiểm mới tích lũy",
            "Fine-tune `SYS-05 (DeBERTa CE + H2-M2_cal)` trên cửa sổ dữ liệu mới + giữ 100% khung OOF calibration (`T*`, `tau2*` giữ `FPR <= 10%`).",
        ),
        (
            "Theo kích hoạt (Event-Driven)",
            "Liên tục theo lô / Hằng tuần",
            "1) `PSI_p_score >= 0.25` hoặc `PSI >= 0.25` ở `>= 2` biến kéo dài 3 lô **VÀ** đã loại trừ `C10 §9 Lỗi 7`; HOẶC 2) `Macro-F1` mẫu `>= 200` giảm `> 5 điểm`; HOẶC 3) `FPR > 10%` (`KPI-03`).",
            "Khẩn cấp kiểm CLDL -> thu thập tối thiểu `500` review gán nhãn mới theo đúng phân tầng `domain/polarity` -> huấn luyện ứng viên Challenger.",
        ),
        (
            "Champion–Challenger",
            "Chạy song song tối thiểu 14 ngày (2 tuần)",
            "Mọi phiên bản Challenger trước khi thay thế Champion (`SYS-05`) trên production",
            "Đánh giá đồng thời trên cùng luồng traffic bằng **paired bootstrap phân tầng (`B=2.000, seed=317`)**: chỉ thay thế khi `CI95(Δ Macro-F1) > 0`, `FPR <= 10%`, `Recall_Gia >= 80%`, `ECE <= 0.05`.",
        ),
    ]
    return pd.DataFrame(rows, columns=["Co_che", "Tan_suat_Thoi_luong", "Dieu_kien_Kich_hoat_Thay_the", "Quy_trinh_Thuc_thi"])
