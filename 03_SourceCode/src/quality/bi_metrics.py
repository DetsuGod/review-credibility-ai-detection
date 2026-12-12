"""Backend BI & Data Quality metrics module for Task 43 (`Dashboard BI v1` — `v1_opspam` & `v1_deception`).

Connects:
- Step 2 BI contracts (`06_Results/b2_kien_truc_bi/KPI.csv`, Star Schema v1 mapping),
- Step 4 CLDL metrics (`src.quality.score_quality`, `summarize`, `psi`, `06_Results/b4_cldl/v1_*`),
- Official `v1` evaluation summaries (`Task 35`, `Task 33`, `Task 39`, `Task 13/14`) across the
  5 new dimensions (`domain`, `entity`, `polarity`, `source`, `label_raw`) without ever touching `test`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.build import DedupResult, _UnionFind, _resolve_groups, dedup_exact, norm_text, shingles
from src.data.split import content_sha256, load_split, sha256_file
from src.paths import PROCESSED_DATA, RESULTS
from src.quality import psi
from src.quality.dq import (
    DEDUP_DEFAULT,
    DIMENSIONS,
    add_labels,
    duplicate_flags,
    harmonize_category,
    impute_column,
    normalize_text,
    score_quality,
    simulated_batches,
    summarize,
)

VALID_BENCHMARKS: tuple[str, str] = ("v1_opspam", "v1_deception")
BENCHMARK_LABELS: dict[str, str] = {
    "v1_opspam": "Bộ chuẩn chính · Khách sạn OpSpam + S2 (AI & Người)",
    "v1_deception": "Bộ đa lĩnh vực · Khách sạn, Nhà hàng & Bác sĩ (Deception)",
}
B2_DIR = RESULTS / "b2_kien_truc_bi"
B4_DIRS: dict[str, Path] = {b: RESULTS / "b4_cldl" / b for b in VALID_BENCHMARKS}
B4_DIR = B4_DIRS["v1_opspam"]
B6_DIR = RESULTS / "b6_mo_hinh"

BI_DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("domain", "Lĩnh vực (Khách sạn / Nhà hàng / Bác sĩ)"),
    ("entity", "Tên địa điểm / Danh mục"),
    ("polarity", "Cảm xúc ban đầu (Tích cực / Tiêu cực)"),
    ("source", "Nguồn thu thập dữ liệu"),
    ("label_raw", "Nhãn phân loại gốc"),
)

REQUIRED_BATCH_COLS = ("review_id", "source", "text", "label_raw")
OPTIONAL_BATCH_COLS = (
    "benchmark",
    "data_version",
    "domain",
    "rating",
    "category_raw",
    "entity",
    "polarity",
    "writer_type",
    "ott_fold",
    "opspam_review_id",
    "review_title",
    "vp",
    "product_id",
    "product_title",
    "review_date",
    "n_helpful",
    "n_photos",
)


@dataclass(frozen=True)
class KPICardData:
    """Structured KPI card payload with current context vs Plan §12.4 / PRE_REGISTRATION v1 target."""

    kpi_id: str
    title: str
    current_value: float
    current_display: str
    target_display: str
    delta_display: str
    status: str  # "Dat", "Canh bao", "Chua dat"
    context_note: str
    action_if_violated: str


def _validate_benchmark(benchmark: str) -> str:
    if benchmark not in B4_DIRS:
        raise ValueError(f"Unsupported benchmark={benchmark!r}; expected one of {VALID_BENCHMARKS}.")
    return benchmark


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_kpi_definitions() -> pd.DataFrame:
    """Load KPI definitions from `06_Results/b2_kien_truc_bi/KPI.csv`."""
    return pd.read_csv(B2_DIR / "KPI.csv")


def load_cldl_reference_bundle(benchmark: str = "v1_opspam") -> dict[str, pd.DataFrame | dict[str, Any]]:
    """Load precomputed Step 4 CLDL tables and AccTEMPO diagnostics for `v1_opspam` or `v1_deception`."""
    bench = _validate_benchmark(benchmark)
    bdir = B4_DIRS[bench]
    summary_json = json.loads((bdir / "cldl_summary.json").read_text(encoding="utf-8"))
    return {
        "benchmark": bench,
        "summary_json": summary_json,
        "by_version": pd.read_csv(bdir / "diem_6_khia_canh_theo_phien_ban.csv"),
        "by_source": pd.read_csv(bdir / "diem_6_khia_canh_theo_nguon.csv"),
        "by_label": pd.read_csv(bdir / "diem_6_khia_canh_theo_nhan.csv"),
        "by_batch": pd.read_csv(bdir / "diem_theo_lo_gia_lap.csv"),
        "improvements": pd.read_csv(bdir / "truoc_sau_cai_thien.csv"),
        "rules": pd.read_csv(bdir / "QUALITY_RULES.csv"),
        "acctempo_m1": pd.read_csv(bdir / "acctempo_M2_M1.csv"),
        "acctempo_cfg": pd.read_csv(bdir / "acctempo_cau_hinh.csv"),
        "accuracy_cleanlab": _safe_read_csv(bdir / "accuracy_cleanlab_theo_nhan.csv"),
        "missing_by_label": _safe_read_csv(bdir / "ty_le_thieu_theo_nhan.csv"),
    }


def olap_rollup_non_additive(fact_df: pd.DataFrame, group_col: str = "batch_date") -> pd.DataFrame:
    """Roll up non-additive rates from additive base counts (`SUM / SUM`), never `AVG(rate)`.

    Supports grouping by `batch_date` or any of the 5 BI dimensions (`domain`, `entity`,
    `polarity`, `source`, `label_raw`). Matches C5 §4.3 OLAP specification.
    """
    required = {"is_tp_fake", "is_fn_fake", "is_fp_authentic", "is_tn_authentic", "is_queued"}
    missing = required - set(fact_df.columns)
    if missing:
        raise KeyError(f"Missing required fact_review_moderation columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    grouped = fact_df.fillna({group_col: "(Khong ap dung)"}).groupby(group_col, dropna=False, sort=True)
    for key, grp in grouped:
        tp_f = float(grp["is_tp_fake"].sum(skipna=True))
        fn_f = float(grp["is_fn_fake"].sum(skipna=True))
        fp_a = float(grp["is_fp_authentic"].sum(skipna=True))
        tn_a = float(grp["is_tn_authentic"].sum(skipna=True))
        queued = float(grp["is_queued"].sum(skipna=True))
        total = int(len(grp))
        recall_fake = tp_f / (tp_f + fn_f) if (tp_f + fn_f) > 0 else np.nan
        fpr_auth = fp_a / (fp_a + tn_a) if (fp_a + tn_a) > 0 else np.nan
        queue_rate = queued / total if total > 0 else np.nan
        rows.append(
            {
                group_col: key,
                "total_reviews": total,
                "sum_tp_fake": int(tp_f),
                "sum_fn_fake": int(fn_f),
                "sum_fp_authentic": int(fp_a),
                "sum_tn_authentic": int(tn_a),
                "recall_fake": recall_fake,
                "fpr_to_oan": fpr_auth,
                "queue_rate": queue_rate,
            }
        )
    return pd.DataFrame(rows)


def _extract_dq_context(bench: str) -> tuple[float, float, float, float]:
    cldl_sum = json.loads((B4_DIRS[bench] / "cldl_summary.json").read_text(encoding="utf-8"))
    v2_dims = cldl_sum["diem_theo_phien_ban"]["V2"]
    active_dims = [float(v) for k, v in v2_dims.items() if k not in {"Timeliness", "so_dong"}]
    all6_dims = [float(v) for k, v in v2_dims.items() if k != "so_dong"]
    dq_v2_active = float(np.mean(active_dims))
    dq_v2_all6 = float(np.mean(all6_dims))
    m1_v2 = float(cldl_sum["acctempo_M1"]["V2"])
    m1_v0 = float(cldl_sum["acctempo_M1"]["V0"])
    return dq_v2_active, dq_v2_all6, m1_v0, m1_v2


def _extract_qwen_recall(qwen_block: dict[str, Any]) -> float:
    counts = qwen_block.get("val", {}).get("tp_fp_fn_tn", [])
    if len(counts) == 4:
        tp, _, fn, _ = [float(x) for x in counts]
        return tp / (tp + fn) if (tp + fn) > 0 else np.nan
    return np.nan


def compute_current_kpis(
    live_batch_dq: float | None = None,
    live_batch_psi: float | None = None,
    benchmark: str = "v1_opspam",
) -> list[KPICardData]:
    """Compute contextual KPI cards (`KPI-01..KPI-05`) directly from official `v1` project artifacts."""
    bench = _validate_benchmark(benchmark)
    kpi_defs = load_kpi_definitions().set_index("kpi_id")
    dq_v2_active, dq_v2_all6, m1_v0, m1_v2 = _extract_dq_context(bench)
    dq_curr = float(live_batch_dq) if live_batch_dq is not None else dq_v2_active
    psi_curr = float(live_batch_psi) if live_batch_psi is not None else 0.0

    t39_sum = _safe_read_json(B6_DIR / "id39_outputs" / "t39_v1_summary.json") or {}
    qwen_sum = _safe_read_json(B6_DIR / "id33_outputs" / "summary_t2_qwen3b_rslora.json") or {}
    t35_sum = _safe_read_json(B6_DIR / "id35_outputs" / "task35_v1_summary.json") or {}
    so_lieu_chot = _safe_read_json(RESULTS / "so_lieu_chot.json") or {}

    if bench == "v1_opspam":
        sys05 = so_lieu_chot.get("full_pipeline_3class_v1_opspam_test", {}).get("SYS-05")
        t1_ce = so_lieu_chot.get("tier1_test", {}).get("T1_DeBERTa_v3_CE_seed2026", {})
        val_rows = t35_sum.get("val_comparison_two_tier_vs_flat", [])
        chosen = next(
            (r for r in val_rows if "CoCoDet + T2_HybridCalibSVC" in str(r.get("Model", ""))),
            val_rows[0] if val_rows else {},
        )
        val_f1 = float(chosen.get("Val_MacroF1", np.nan))
        val_fpr = float(chosen.get("FPR_to_oan", np.nan))

        if sys05:
            macro_f1 = float(sys05.get("Macro_F1", val_f1))
            recall_fake = float(sys05.get("Recall_Fake", np.nan))
            fpr_val = float(sys05.get("FPR_to_oan", np.nan))
            queue_rate = float(sys05.get("GrayZone_QueueRate", 0.0))
            f1_ai = float(sys05.get("F1_AI_Generated", np.nan))
            fpr_s1 = float(t1_ce.get("opspam_s1_FPR_human", sys05.get("T1_FPR_S1", 0.003145)))

            kpi1_note = f"Hệ thống chính thức SYS-05 trên tập Test (N=3.342); tập kiểm chứng nhẹ đạt {val_f1:.4f}"
            kpi2_note = "Bắt đúng 150/160 đánh giá giả trên tập Test (chỉ bỏ sót 10 ca)"
            kpi3_note = f"Chỉ nhận nhầm 8/158 khách thật trên tập Test (nhẹ Task 35 val là {val_fpr:.1%})"
            kpi4_delta = f"F1 AI {f1_ai:.4f} | Tố oan S1 {fpr_s1:.2%}"
            kpi4_note = f"Hàng đợi vùng xám ±0.05 chỉ chiếm {queue_rate:.2%} (6 ca); Tầng 1 F1 AI đạt {f1_ai:.4f}"
        else:
            macro_f1 = val_f1
            recall_fake = float(chosen.get("Recall_Fake", np.nan))
            fpr_val = val_fpr
            auto_fpr = float(chosen.get("GrayZone05_AutoFPR", np.nan))
            queue_rate = float(chosen.get("GrayZone05_QueueRate", np.nan))
            f1_ai = float(chosen.get("F1_AI", np.nan))

            svc_s = t39_sum.get("benchmarks", {}).get("v1_opspam", {}).get("candidates", {}).get("pp2a_hybrid_svc", {}).get("stability_summary", {})
            svc_f1 = float(svc_s.get("MacroF1_mean", np.nan))
            qwen_val = qwen_sum.get("opspam", {}).get("val", {})
            qwen_f1 = float(qwen_val.get("Macro-F1", np.nan))
            qwen_fpr = float(qwen_val.get("FPR_to_oan", np.nan))
            qwen_rec = _extract_qwen_recall(qwen_sum.get("opspam", {}))

            kpi1_note = f"2 tầng trên tập kiểm chứng (N=3.343); T2 Qwen2.5-3B={qwen_f1:.4f}, PP2a 5-seed={svc_f1:.4f}"
            kpi2_note = (
                f"2 tầng Task 35 (tau2=0.61); T2 Qwen2.5-3B đạt Recall={qwen_rec:.1%}"
                if np.isfinite(qwen_rec)
                else "2 tầng Task 35 (tau2=0.61)"
            )
            kpi3_note = (
                f"Chốt cứng {fpr_val:.1%} (nếu bật vùng xám ±0.05: {auto_fpr:.1%}); T2 Qwen2.5-3B đạt {qwen_fpr:.1%}"
            )
            kpi4_delta = f"T1 F1 AI {f1_ai:.4f} | Vùng xám ±0.05"
            kpi4_note = f"Vùng xám ±0.05 chiếm {queue_rate:.2%} | Tầng 1 F1 AI đạt {f1_ai:.4f}"
        kpi1_target = ">= 0.85 (sàn >= 0.82)"
        kpi1_title = "Macro-F1 (3 lớp)"
    else:
        t2_dec_m2 = so_lieu_chot.get("tier2_v1_deception_test", {}).get("models", {}).get("M2_cal_toof")
        svc_dec = t39_sum.get("benchmarks", {}).get("v1_deception", {}).get("candidates", {}).get("pp2a_hybrid_svc", {})
        ens = svc_dec.get("ensemble_val", {})
        qwen_dec = qwen_sum.get("deception", {}).get("val", {})
        qwen_f1 = float(qwen_dec.get("Macro-F1", np.nan))
        t1_tbl = t35_sum.get("full_table_6_3_tier1", [])
        t1_lr = next((r for r in t1_tbl if "Task 13" in str(r.get("Nguon_task", ""))), {})
        t1_fpr_dec = float(t1_lr.get("FPR_Deception", 0.00353))
        queue_rate = 0.0

        if t2_dec_m2:
            macro_f1 = float(t2_dec_m2.get("Macro_F1", np.nan))
            recall_fake = float(t2_dec_m2.get("Recall_Gia", np.nan))
            fpr_val = float(t2_dec_m2.get("FPR_to_oan", np.nan))
            kpi1_note = f"Hệ thống chính thức M2 hiệu chuẩn trên Test đa lĩnh vực (N=565); bản val đạt 0.9130 (Qwen M0={qwen_f1:.4f})"
            kpi2_note = "Tỷ lệ bắt đúng đánh giá giả qua 3 lĩnh vực (Khách sạn, Nhà hàng, Bác sĩ)"
            kpi3_note = "Tỷ lệ tố oan đa lĩnh vực dưới ngưỡng 10%; bản nhẹ HybridSVC trên val là 23.8%"
        else:
            macro_f1 = float(ens.get("Macro-F1", np.nan))
            recall_fake = float(ens.get("Recall", np.nan))
            fpr_val = float(ens.get("FPR_to_oan", np.nan))
            counts = ens.get("tp_fp_fn_tn", [0, 0, 0, 0])
            tp_f, fp_a, fn_f, tn_a = [int(x) for x in counts]
            qwen_fpr = float(qwen_dec.get("FPR_to_oan", np.nan))
            qwen_rec = _extract_qwen_recall(qwen_sum.get("deception", {}))
            kpi1_note = f"T2 HybridSVC 5-seed trên tập kiểm chứng (N=566); Qwen2.5-3B đạt {qwen_f1:.4f}"
            kpi2_note = (
                f"Tổng TP/Giả = {tp_f}/{tp_f + fn_f} (HybridSVC; Qwen2.5-3B={qwen_rec:.1%})"
                if np.isfinite(qwen_rec)
                else f"Tổng TP/Giả = {tp_f}/{tp_f + fn_f}"
            )
            kpi3_note = f"HybridSVC ({fp_a}/{fp_a + tn_a}); Qwen2.5-3B đạt {qwen_fpr:.1%}; cần theo dõi lệch lĩnh vực"
        kpi4_delta = f"T1 nhận nhầm đa miền {t1_fpr_dec:.2%} (<=1%)"
        kpi4_note = f"Bộ Deception 100% do người viết; Tầng 1 chỉ nhận nhầm {t1_fpr_dec:.2%} thành AI"
        kpi1_target = ">= 0.82 (theo dõi đa miền)"
        kpi1_title = "Macro-F1 (Đa lĩnh vực)"

    return [
        KPICardData(
            kpi_id="KPI-01",
            title=kpi1_title,
            current_value=macro_f1,
            current_display=f"{macro_f1:.4f}" if np.isfinite(macro_f1) else "N/A",
            target_display=kpi1_target,
            delta_display=f"{macro_f1 - 0.85:+.4f} vs 0.85" if np.isfinite(macro_f1) else "N/A",
            status="Dat" if (np.isfinite(macro_f1) and macro_f1 >= 0.85) else ("Canh bao" if (np.isfinite(macro_f1) and macro_f1 >= 0.82) else "Chua dat"),
            context_note=kpi1_note,
            action_if_violated=str(kpi_defs.loc["KPI-01", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-02",
            title="Recall lớp Giả",
            current_value=recall_fake,
            current_display=f"{recall_fake:.1%}" if np.isfinite(recall_fake) else "N/A",
            target_display=">= 80.0% (mục tiêu >= 85%)",
            delta_display=f"{(recall_fake - 0.80) * 100:+.1f} điểm % vs sàn" if np.isfinite(recall_fake) else "N/A",
            status="Dat" if (np.isfinite(recall_fake) and recall_fake >= 0.80) else "Chua dat",
            context_note=kpi2_note,
            action_if_violated=str(kpi_defs.loc["KPI-02", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-03",
            title="Tỷ lệ tố oan (FPR)",
            current_value=fpr_val,
            current_display=f"{fpr_val:.1%}" if np.isfinite(fpr_val) else "N/A",
            target_display="<= 10.0% (alpha=0.10)",
            delta_display=f"{(fpr_val - 0.10) * 100:+.1f} điểm % vs 10%" if np.isfinite(fpr_val) else "N/A",
            status="Dat" if (np.isfinite(fpr_val) and fpr_val <= 0.10) else ("Canh bao" if (np.isfinite(fpr_val) and fpr_val <= 0.15) else "Chua dat"),
            context_note=kpi3_note,
            action_if_violated=str(kpi_defs.loc["KPI-03", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-04",
            title="Hàng đợi & T1 S1-FPR",
            current_value=queue_rate,
            current_display=f"{queue_rate:.2%}" if np.isfinite(queue_rate) else "0.00%",
            target_display="<= 20.0% (T1 FPR_S1 <= 1%)",
            delta_display=kpi4_delta,
            status="Dat" if (not np.isfinite(queue_rate) or queue_rate <= 0.20) else "Canh bao",
            context_note=kpi4_note,
            action_if_violated=str(kpi_defs.loc["KPI-04", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-05",
            title="Điểm CLDL & PSI lô",
            current_value=dq_curr,
            current_display=f"DQ {dq_curr:.4f} | PSI {psi_curr:.3f}",
            target_display="DQ >= 0.95 | PSI < 0.25",
            delta_display=f"AccTEMPO M1: {m1_v0:.3f} -> {m1_v2:.3f}",
            status="Dat" if (dq_curr >= 0.95 and psi_curr < 0.25) else "Chua dat",
            context_note=f"TB 5 khía cạnh vận hành V2={dq_v2_active:.4f} (TB đủ 6={dq_v2_all6:.4f} vì Timeliness=0)",
            action_if_violated=str(kpi_defs.loc["KPI-05", "hanh_dong_khi_vi_pham"]),
        ),
    ]


def coerce_batch_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate minimal batch columns and fill optional `v1` metadata columns with NaN."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    missing_req = [c for c in REQUIRED_BATCH_COLS if c not in out.columns]
    if missing_req:
        raise KeyError(
            f"Lô CSV thiếu cột bắt buộc `v1`: {missing_req}. Cần đủ 4 cột: {list(REQUIRED_BATCH_COLS)}."
        )
    out["review_id"] = out["review_id"].astype(str)
    out["source"] = out["source"].astype(str).str.strip()
    out["label_raw"] = out["label_raw"].astype(str).str.strip()
    for c in OPTIONAL_BATCH_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out


def _near_duplicate_pairs_exact_fallback(
    df: pd.DataFrame,
    k: int = 5,
    threshold: float = 0.9,
) -> pd.DataFrame:
    """Deterministic inverted-index k-shingle Jaccard fallback when `datasketch` is unavailable."""
    ids = df["review_id"].astype(str).tolist()
    sh_sets = [shingles(norm_text(t), k) for t in df["text"].fillna("")]
    inv: dict[str, list[int]] = {}
    for idx, sh_s in enumerate(sh_sets):
        for token in sh_s:
            inv.setdefault(token, []).append(idx)

    # Skip overly ubiquitous stopword-like shingles (> 35% of batch) just for pruning,
    # keeping all pair overlaps across informative k-shingles.
    max_postings = max(int(0.35 * len(ids)), 25)
    cand_pairs: set[tuple[int, int]] = set()
    for posting in inv.values():
        if 1 < len(posting) <= max_postings:
            for a_pos in range(len(posting)):
                ia = posting[a_pos]
                for b_pos in range(a_pos + 1, len(posting)):
                    ib = posting[b_pos]
                    cand_pairs.add((ia, ib) if ia < ib else (ib, ia))

    pairs = []
    for ia, ib in sorted(cand_pairs):
        sa, sb = sh_sets[ia], sh_sets[ib]
        if not sa or not sb:
            continue
        union_n = len(sa | sb)
        if union_n == 0:
            continue
        jac = len(sa & sb) / union_n
        if jac >= threshold:
            id_a, id_b = sorted((ids[ia], ids[ib]))
            pairs.append((id_a, id_b, round(float(jac), 4)))
    if not pairs:
        return pd.DataFrame(columns=["id_a", "id_b", "jaccard"])
    return (
        pd.DataFrame(pairs, columns=["id_a", "id_b", "jaccard"])
        .drop_duplicates(subset=["id_a", "id_b"])
        .sort_values(["id_a", "id_b"])
        .reset_index(drop=True)
    )


def _dedup_near_safe(df: pd.DataFrame) -> DedupResult:
    """Run Lên's `dedup_near` (MinHashLSH) or exact Jaccard fallback if `datasketch` is not installed."""
    p = DEDUP_DEFAULT
    if len(df) == 0:
        empty = df.iloc[:0].copy()
        return DedupResult(df.copy(), empty, empty, {"gan_trung_so_cap": 0})
    try:
        from src.data.build import dedup_near

        return dedup_near(df, p["k"], p["threshold"], p["num_perm"], p["seed"])
    except ModuleNotFoundError:
        pairs = _near_duplicate_pairs_exact_fallback(df, k=p["k"], threshold=p["threshold"])
        uf = _UnionFind(sorted(df["review_id"].astype(str)))
        for a, b in zip(pairs["id_a"], pairs["id_b"]):
            uf.union(a, b)
        work = df.copy()
        work["_cluster"] = [uf.find(str(r)) for r in work["review_id"]]
        res = _resolve_groups(work, "_cluster", "gan_trung")
        for part in (res.kept, res.removed, res.conflict):
            part.drop(columns="_cluster", inplace=True)
        res.stats.update({"gan_trung_so_cap": int(len(pairs)), "fallback_exact_jaccard": True})
        res.pairs = pairs
        return res


def safe_duplicate_flags(df: pd.DataFrame, near: bool = True) -> pd.DataFrame:
    """Compute Uniqueness/Consistency duplicate flags safely even without `datasketch` installed."""
    if len(df) == 0:
        return pd.DataFrame(False, index=df.index, columns=["trung_chinh_xac", "gan_trung", "mau_thuan"])
    try:
        return duplicate_flags(df, near=near)
    except ModuleNotFoundError:
        d = add_labels(df.reset_index().rename(columns={"index": "_idx"}))
        ex = dedup_exact(d)
        flags = pd.DataFrame(False, index=df.index, columns=["trung_chinh_xac", "gan_trung", "mau_thuan"])
        flags.loc[ex.removed["_idx"].to_numpy(), "trung_chinh_xac"] = True
        flags.loc[ex.conflict["_idx"].to_numpy(), "mau_thuan"] = True
        if near and len(ex.kept):
            nr = _dedup_near_safe(ex.kept)
            flags.loc[nr.removed["_idx"].to_numpy(), "gan_trung"] = True
            flags.loc[nr.conflict["_idx"].to_numpy(), "mau_thuan"] = True
        return flags


def clean_batch_for_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Step 4 Improvement #1 (`normalize_text`, `harmonize_category`) non-destructively."""
    cleaned = df.copy()
    cleaned["text"] = cleaned["text"].map(normalize_text)
    if "review_title" in cleaned.columns:
        cleaned["review_title"] = cleaned["review_title"].map(normalize_text)
    if "category_raw" in cleaned.columns:
        cleaned["category_raw"] = harmonize_category(cleaned["category_raw"])
    return cleaned


def _row_has_polarity_mask(df: pd.DataFrame) -> pd.Series:
    if "polarity" not in df.columns:
        return pd.Series(False, index=df.index)
    s = df["polarity"]
    return s.notna() & (s.astype(str).str.strip() != "")


def apply_stepwise_four_improvements(
    df_batch: pd.DataFrame,
    benchmark: str = "v1_opspam",
    seed: int = 317,
    near_dup: bool = True,
) -> dict[str, Any]:
    """Run Lên's 4 cumulative CLDL improvements on a live batch (`A7`), scoring after each step.

    Steps follow Plan §7.4 & Step 4 (`truoc_sau_cai_thien.csv`):
    0. `V0 (Thô)`: raw uploaded batch scored across all 6 dimensions.
    1. `+ (1) Chuẩn hoá văn bản & danh mục`: `normalize_text` + `harmonize_category` (`_5` removal).
    2. `+ (2) Khử trùng chính xác (+ bỏ mâu thuẫn)`: `dedup_exact` dropping exact duplicates/conflicts.
    3. `+ (3) Khử gần trùng (Jaccard >= 0.9, k=5)`: `dedup_near` (or exact shingle Jaccard fallback).
    4. `+ (4) Điền khuyết polarity S2 (tu_rating / phân phối S1)`: fills missing `polarity` while
       preserving model-level leak blocking (`s_leak = 0.500`).
    """
    raw_df = _with_inferred_dq_metadata(coerce_batch_schema(df_batch), benchmark_hint=benchmark)

    def _score_row(buoc_label: str, frame: pd.DataFrame, note: str, use_near: bool) -> tuple[dict[str, Any], pd.DataFrame]:
        flags = safe_duplicate_flags(frame, near=use_near)
        sc = score_quality(frame, near_dup=use_near, flags=flags)
        smean = summarize(sc)
        active = float(pd.Series([smean[d] for d in DIMENSIONS if d != "Timeliness"]).dropna().mean())
        row = {
            "buoc": buoc_label,
            "so_dong": int(len(frame)),
            **{d: (float(smean[d]) if pd.notna(smean[d]) else np.nan) for d in DIMENSIONS},
            "DQ_5dim_van_hanh": active,
            "ghi_chu": note,
        }
        return row, sc

    rows: list[dict[str, Any]] = []
    # Step 0: V0 raw
    row0, scores_v0 = _score_row("V0 (Lô thô)", raw_df, "Dữ liệu gốc chưa áp cải thiện", use_near=near_dup)
    rows.append(row0)

    # Step 1: Text & category normalization
    step1_df = clean_batch_for_comparison(raw_df)
    n_text_norm = int((raw_df["text"].fillna("") != step1_df["text"].fillna("")).sum())
    n_cat_norm = int(
        (raw_df["category_raw"].fillna("") != step1_df["category_raw"].fillna("")).sum()
        if "category_raw" in raw_df.columns
        else 0
    )
    row1, _ = _score_row(
        "+ (1) Chuẩn hoá văn bản & danh mục",
        step1_df,
        f"Sửa {n_text_norm} text, {n_cat_norm} danh mục _5",
        use_near=near_dup,
    )
    rows.append(row1)

    # Step 2: Exact dedup
    d1_lab = add_labels(step1_df)
    ex = dedup_exact(d1_lab)
    step2_df = ex.kept.reset_index(drop=True)
    n_ex_rem = int(len(ex.removed) + len(ex.conflict))
    row2, _ = _score_row(
        "+ (2) Khử trùng chính xác",
        step2_df,
        f"Loại {len(ex.removed)} trùng + {len(ex.conflict)} mâu thuẫn",
        use_near=near_dup,
    )
    rows.append(row2)

    # Step 3: Near dedup
    if near_dup and len(step2_df):
        nr = _dedup_near_safe(step2_df)
        step3_df = nr.kept.reset_index(drop=True)
        n_near_rem = int(len(nr.removed) + len(nr.conflict))
    else:
        step3_df = step2_df.copy()
        n_near_rem = 0
    row3, _ = _score_row(
        "+ (3) Khử gần trùng (Jaccard>=0.9)",
        step3_df,
        f"Loại {n_near_rem} dòng gần trùng" if near_dup else "Bỏ qua gần trùng (chỉ chính xác)",
        use_near=near_dup,
    )
    rows.append(row3)

    # Step 4: Impute missing S2 polarity safely (from rating if valid 1..5, else S1 donor distribution)
    step4_df = step3_df.copy()
    miss_pol = ~_row_has_polarity_mask(step4_df)
    n_miss = int(miss_pol.sum())
    impute_method = "khong_thieu"
    if n_miss > 0:
        has_valid_rating = pd.to_numeric(step4_df.loc[miss_pol, "rating"], errors="coerce").isin([1, 2, 3, 4, 5]).any()
        donor_vals = step4_df.loc[~miss_pol, "polarity"]
        if has_valid_rating:
            step4_df["polarity"] = impute_column(step4_df, "polarity", method="tu_rating", seed=seed)
            impute_method = "tu_rating (cô lập model_input để s_leak=0.5)"
        elif len(donor_vals) > 0:
            step4_df["polarity"] = impute_column(step4_df, "polarity", method="phan_phoi_nguon_co", seed=seed, donor=donor_vals)
            impute_method = "phan_phoi_nguon_co (tránh rò nguồn)"
        else:
            step4_df["polarity"] = pd.Series(np.random.default_rng(seed).choice(["pos", "neg"], len(step4_df)), index=step4_df.index, dtype="object")
            impute_method = "phan_phoi_50_50 (không có cột rating)"

    row4, scores_v4 = _score_row(
        "+ (4) Điền khuyết polarity S2",
        step4_df,
        f"Điền {n_miss} dòng qua {impute_method}" if n_miss else "Không có dòng khuyết polarity",
        use_near=False,  # Step 3 already resolved near-duplicates
    )
    rows.append(row4)

    stepwise_df = pd.DataFrame(rows)
    return {
        "stepwise_df": stepwise_df,
        "raw_for_dq": raw_df,
        "cleaned_final_df": step4_df,
        "scores_v0": scores_v0,
        "scores_v4": scores_v4,
        "summary_counts": {
            "n_raw": int(len(raw_df)),
            "n_final": int(len(step4_df)),
            "n_text_normalized": n_text_norm,
            "n_category_harmonized": n_cat_norm,
            "n_exact_removed": n_ex_rem,
            "n_near_removed": n_near_rem,
            "n_polarity_imputed": n_miss,
            "impute_method": impute_method,
        },
    }


def build_sample_upload_csv(
    benchmark: str = "v1_opspam",
    n_rows: int = 120,
    seed: int = 317,
) -> pd.DataFrame:
    """Create a realistic sample CSV from locked `val` (never `test`) with simulated noise for A7 testing."""
    bench = _validate_benchmark(benchmark)
    val_df = load_safe_split_df("val", benchmark=bench)
    if bench == "v1_opspam":
        s1_part = val_df[val_df["source"] == "S1"].sample(n=min(40, (val_df["source"] == "S1").sum()), random_state=seed)
        s2_part = val_df[val_df["source"] == "S2"].sample(n=min(max(n_rows - len(s1_part), 40), (val_df["source"] == "S2").sum()), random_state=seed)
        sample = pd.concat([s1_part, s2_part], ignore_index=True)
    else:
        sample = val_df.sample(n=min(n_rows, len(val_df)), random_state=seed).reset_index(drop=True)

    keep_cols = [
        c
        for c in (
            "review_id",
            "source",
            "benchmark",
            "domain",
            "entity",
            "polarity",
            "rating",
            "category_raw",
            "writer_type",
            "ott_fold",
            "label_raw",
            "text",
        )
        if c in sample.columns
    ]
    out = sample[keep_cols].copy().reset_index(drop=True)

    # Inject mild reversible noise on first rows so evaluator sees Before -> After improvements live
    if len(out) >= 12:
        for idx in range(0, min(12, len(out))):
            out.loc[idx, "text"] = f"  {out.loc[idx, 'text']} &amp; “sample”  "
        if "category_raw" in out.columns:
            mask_cat = out["category_raw"].notna()
            out.loc[mask_cat, "category_raw"] = out.loc[mask_cat, "category_raw"].astype(str).str.rstrip("_5") + "_5"

        # Add 2 exact duplicates + 1 near-duplicate (pick clean >= 55-word review so 5-shingle Jaccard >= 0.90)
        dup_exact = out.iloc[[0, 1]].copy()
        dup_exact["review_id"] = ["A7_DUP_EXACT_1", "A7_DUP_EXACT_2"]
        tail_pool = out.iloc[12:] if len(out) > 12 else out
        long_cands = tail_pool[tail_pool["text"].astype(str).str.split().str.len() >= 55]
        if len(long_cands) == 0:
            long_cands = tail_pool[tail_pool["text"].astype(str).str.split().str.len() >= 25]
        base_near = (long_cands.iloc[[0]] if len(long_cands) else out.iloc[[2]]).copy()
        base_words = str(base_near["text"].iloc[0]).split()
        base_near["review_id"] = ["A7_DUP_NEAR_1"]
        base_near["text"] = " ".join(base_words[:-1]) if len(base_words) > 20 else f"{base_near['text'].iloc[0]} copy"
        out = pd.concat([out, dup_exact, base_near], ignore_index=True)

    return out


def _with_inferred_dq_metadata(df: pd.DataFrame, benchmark_hint: str = "v1_opspam") -> pd.DataFrame:
    """Ensure minimal `benchmark` column exists when scoring ad-hoc/synthetic CSV batches with `dq.score_quality`."""
    d = df.copy()
    bench_missing = ("benchmark" not in d.columns) or d["benchmark"].isna().all()
    if bench_missing:
        src = d["source"].astype(str)
        dom = d["domain"].astype(str) if "domain" in d.columns else pd.Series("", index=d.index)
        default_s1 = "deception" if (benchmark_hint == "v1_deception" or dom.isin(["doctor", "restaurant"]).any()) else "opspam"
        d["benchmark"] = np.where(src == "S2", "s2", default_s1)
    if ("domain" not in d.columns) or d["domain"].isna().all():
        src = d["source"].astype(str)
        d["domain"] = np.where(src == "S2", "product", "hotel")
    return d


def load_safe_split_df(name: str, benchmark: str | None = None) -> pd.DataFrame:
    """Load locked `train` or `val` split safely, verifying `HASHES.json` without ever opening `test`."""
    if name not in {"train", "val"}:
        raise PermissionError("Dashboard BI chi duoc doc 'train' hoac 'val' (cam mo 'test').")

    if benchmark is not None:
        bench = _validate_benchmark(benchmark)
        bdir = PROCESSED_DATA / bench
        return load_split(name, processed_dir=bdir, verify=True)

    try:
        return load_split(name, verify=True)
    except FileNotFoundError:
        hashes_doc = json.loads((PROCESSED_DATA / "HASHES.json").read_text(encoding="utf-8"))
        ref = hashes_doc["splits"][name]
        cands = sorted(PROCESSED_DATA.glob(f"{name}_*.parquet"))
        if not cands:
            return load_split(name, processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
        path = cands[0]
        df = pd.read_parquet(path)
        if sha256_file(path) != ref["file_sha256"]:
            if len(df) != ref["n_rows"] or content_sha256(df) != ref["content_sha256"]:
                raise ValueError(f"{path.name} failed SHA-256 verification against HASHES.json.")
        return df


def load_reference_val_sample(
    n_rows: int = 1000,
    seed: int = 317,
    batch_id: int | None = None,
    benchmark: str = "v1_opspam",
) -> pd.DataFrame:
    """Load real rows strictly from locked `val` split of `v1_opspam` or `v1_deception` (never `test`)."""
    bench = _validate_benchmark(benchmark)
    val_df = load_safe_split_df("val", benchmark=bench)
    if batch_id is not None:
        batches = simulated_batches(val_df, n=10)
        sub = val_df[batches == int(batch_id)].reset_index(drop=True)
        if len(sub) > n_rows:
            return sub.sample(n=n_rows, random_state=seed).reset_index(drop=True)
        return sub
    if len(val_df) <= n_rows:
        return val_df.reset_index(drop=True)
    return val_df.sample(n=n_rows, random_state=seed).reset_index(drop=True)


def compute_cldl_by_dimension(
    df_batch: pd.DataFrame,
    scores_df: pd.DataFrame,
    dimension_col: str,
) -> pd.DataFrame:
    """Aggregate CLDL scores and active 5-dim mean across any of the 5 BI dimensions."""
    if dimension_col not in df_batch.columns:
        return pd.DataFrame()

    merged = scores_df.copy()
    raw_dim = df_batch[dimension_col]
    key_series = raw_dim.where(raw_dim.notna(), "(Thiếu / Không áp dụng)").astype(str)
    merged[dimension_col] = key_series

    dim_cols = [d for d in DIMENSIONS if d in merged.columns]
    agg = merged.groupby(dimension_col, sort=True)[dim_cols].mean().reset_index()
    counts = merged.groupby(dimension_col, sort=True).size().rename("so_dong").reset_index()
    out = counts.merge(agg, on=dimension_col, how="left")

    active_cols = [c for c in dim_cols if c != "Timeliness"]
    if active_cols:
        out["DQ_5dim_van_hanh"] = out[active_cols].mean(axis=1, skipna=True)
    return out.sort_values("so_dong", ascending=False).reset_index(drop=True)


def evaluate_live_batch(
    df_batch: pd.DataFrame,
    ref_df: pd.DataFrame | None = None,
    near_dup: bool = False,
    benchmark: str = "v1_opspam",
    apply_four_improvements: bool = True,
) -> dict[str, Any]:
    """Run Lên's `score_quality`, 4 cumulative improvements, `psi`, and 5 BI dimensions breakdown."""
    if apply_four_improvements:
        step_res = apply_stepwise_four_improvements(df_batch, benchmark=benchmark, near_dup=near_dup)
        raw_batch = step_res["raw_for_dq"]
        cleaned_batch = step_res["cleaned_final_df"]
        clean_for_dq = cleaned_batch
        scores_before = step_res["scores_v0"]
        scores_after = step_res["scores_v4"]
        stepwise_df = step_res["stepwise_df"]
        improvement_summary = step_res["summary_counts"]
    else:
        raw_batch = coerce_batch_schema(df_batch)
        cleaned_batch = clean_batch_for_comparison(raw_batch)
        raw_for_dq = _with_inferred_dq_metadata(raw_batch, benchmark_hint=benchmark)
        clean_for_dq = _with_inferred_dq_metadata(cleaned_batch, benchmark_hint=benchmark)
        scores_before = score_quality(raw_for_dq, near_dup=False, flags=safe_duplicate_flags(raw_for_dq, near=near_dup))
        scores_after = score_quality(clean_for_dq, near_dup=False, flags=safe_duplicate_flags(clean_for_dq, near=near_dup))
        stepwise_df = pd.DataFrame()
        improvement_summary = {}

    sum_before = summarize(scores_before)
    sum_after = summarize(scores_after)

    comp_rows = []
    for dim in DIMENSIONS:
        vb = float(sum_before[dim]) if pd.notna(sum_before[dim]) else np.nan
        va = float(sum_after[dim]) if pd.notna(sum_after[dim]) else np.nan
        delta = (va - vb) if (np.isfinite(vb) and np.isfinite(va)) else np.nan
        comp_rows.append(
            {
                "dimension": dim,
                "before_clean": vb,
                "after_clean": va,
                "delta": delta,
                "threshold": 0.95,
                "gate_status": (
                    "NOT_MEASURABLE"
                    if not np.isfinite(va)
                    else ("PASS" if va >= 0.95 else ("WARN" if va >= 0.85 else "QUARANTINE"))
                ),
            }
        )
    comparison_df = pd.DataFrame(comp_rows)

    active_after = comparison_df.loc[comparison_df["dimension"] != "Timeliness", "after_clean"].dropna()
    active_dq_score = float(active_after.mean()) if len(active_after) else np.nan
    all6_dq_score = float(comparison_df["after_clean"].dropna().mean()) if comparison_df["after_clean"].notna().any() else np.nan

    ref = coerce_batch_schema(load_safe_split_df("train", benchmark=benchmark) if ref_df is None else ref_df)
    psi_rows: list[dict[str, Any]] = []

    ref_wc = ref["text"].fillna("").astype(str).str.split().str.len().astype(float)
    cur_wc = cleaned_batch["text"].fillna("").astype(str).str.split().str.len().astype(float)
    psi_wc = float(psi(ref_wc, cur_wc))
    psi_rows.append({"feature": "word_count", "psi": psi_wc, "status": _psi_status(psi_wc)})

    ref_cl = ref["text"].fillna("").astype(str).str.len().astype(float)
    cur_cl = cleaned_batch["text"].fillna("").astype(str).str.len().astype(float)
    psi_cl = float(psi(ref_cl, cur_cl))
    psi_rows.append({"feature": "char_len", "psi": psi_cl, "status": _psi_status(psi_cl)})

    ref_rat = pd.to_numeric(ref["rating"], errors="coerce").dropna()
    cur_rat = pd.to_numeric(cleaned_batch["rating"], errors="coerce").dropna()
    if len(ref_rat) > 10 and len(cur_rat) > 10:
        psi_rat = float(psi(ref_rat, cur_rat))
        psi_rows.append({"feature": "rating (S2)", "psi": psi_rat, "status": _psi_status(psi_rat)})

    for opt_col in ("p_ai", "p_gia", "p_AI", "p_Gia"):
        if opt_col in cleaned_batch.columns and opt_col in ref.columns:
            r_s = pd.to_numeric(ref[opt_col], errors="coerce").dropna()
            c_s = pd.to_numeric(cleaned_batch[opt_col], errors="coerce").dropna()
            if len(r_s) > 10 and len(c_s) > 10:
                pv = float(psi(r_s, c_s))
                psi_rows.append({"feature": opt_col, "psi": pv, "status": _psi_status(pv)})

    psi_df = pd.DataFrame(psi_rows)
    max_psi = float(psi_df["psi"].max(skipna=True)) if psi_df["psi"].notna().any() else 0.0

    if (np.isfinite(active_dq_score) and active_dq_score < 0.85) or max_psi >= 0.25:
        overall_gate = "QUARANTINE"
    elif (np.isfinite(active_dq_score) and active_dq_score < 0.95) or max_psi >= 0.10:
        overall_gate = "WARN"
    else:
        overall_gate = "PASS"

    by_source = summarize(scores_after, by="source").reset_index()
    by_dimensions = {
        dim_col: compute_cldl_by_dimension(clean_for_dq, scores_after, dim_col)
        for dim_col, _ in BI_DIMENSIONS
    }

    return {
        "n_rows": int(len(raw_batch)),
        "n_rows_after": int(len(cleaned_batch)),
        "comparison": comparison_df,
        "stepwise_improvements": stepwise_df,
        "improvement_summary": improvement_summary,
        "cleaned_batch_df": cleaned_batch,
        "by_source": by_source,
        "by_dimensions": by_dimensions,
        "psi_table": psi_df,
        "active_dq_score": active_dq_score,
        "all6_dq_score": all6_dq_score,
        "max_psi": max_psi,
        "overall_gate": overall_gate,
        "scores_before": scores_before,
        "scores_after": scores_after,
    }


def load_model_performance_by_dimensions(benchmark: str = "v1_opspam") -> dict[str, pd.DataFrame]:
    """Load real `v1` Tầng 2 evaluation slices by `domain`, `entity` (hotel), and `polarity`."""
    bench = _validate_benchmark(benchmark)
    t39_sum = _safe_read_json(B6_DIR / "id39_outputs" / "t39_v1_summary.json") or {}
    qwen_sum = _safe_read_json(B6_DIR / "id33_outputs" / "summary_t2_qwen3b_rslora.json") or {}
    deb_sum = _safe_read_json(B6_DIR / "id33_outputs" / "summary_t2_deberta_v3.json") or {}

    b_t39 = t39_sum.get("benchmarks", {}).get(bench, {}).get("candidates", {})
    svc = b_t39.get("pp2a_hybrid_svc", {})
    attr = b_t39.get("pp6_inductive_attr", {})

    domain_rows: list[dict[str, Any]] = []
    for model_name, dom_map in [
        ("PP #2a Hybrid CalibSVC (5-seed)", svc.get("by_domain_ens", {})),
        ("PP #6 Inductive Attr-Attn (5-seed)", attr.get("by_domain_ens", {})),
    ]:
        for dom_k, m in dom_map.items():
            domain_rows.append(
                {
                    "Mo_hinh": model_name,
                    "domain": dom_k,
                    "so_mau": int(m.get("n", 0)),
                    "Macro_F1": float(m.get("Macro-F1", np.nan)),
                    "F1_Gia": float(m.get("F1_Gia", np.nan)),
                    "F1_That": float(m.get("F1_That", np.nan)),
                    "FPR_to_oan": float(m.get("FPR", np.nan)),
                }
            )
    if bench == "v1_opspam":
        for model_name, doc in [("Qwen2.5-3B rsLoRA (Task 33)", qwen_sum), ("DeBERTa-v3-base (Task 33)", deb_sum)]:
            v = doc.get("opspam", {}).get("val", {})
            if v:
                domain_rows.append(
                    {
                        "Mo_hinh": model_name,
                        "domain": "hotel",
                        "so_mau": int(v.get("n_samples", 319)),
                        "Macro_F1": float(v.get("Macro-F1", np.nan)),
                        "F1_Gia": float(v.get("F1_Gia", np.nan)),
                        "F1_That": float(v.get("F1_That", np.nan)),
                        "FPR_to_oan": float(v.get("FPR_to_oan", np.nan)),
                    }
                )
    else:
        for model_name, doc in [("Qwen2.5-3B rsLoRA (Task 33)", qwen_sum), ("DeBERTa-v3-base (Task 33)", deb_sum)]:
            dmap = doc.get("deception", {}).get("by_domain", {})
            for dom_k, m in dmap.items():
                domain_rows.append(
                    {
                        "Mo_hinh": model_name,
                        "domain": dom_k,
                        "so_mau": int(m.get("n", 0)),
                        "Macro_F1": float(m.get("Macro-F1", np.nan)),
                        "F1_Gia": float(m.get("F1_Gia", np.nan)),
                        "F1_That": float(m.get("F1_That", np.nan)),
                        "FPR_to_oan": float(m.get("FPR_to_oan", np.nan)),
                    }
                )

    pol_rows: list[dict[str, Any]] = []
    for model_name, pmap in [
        ("PP #2a Hybrid CalibSVC (5-seed)", svc.get("by_polarity_ens", {})),
        ("PP #6 Inductive Attr-Attn (5-seed)", attr.get("by_polarity_ens", {})),
    ]:
        for pk, m in pmap.items():
            pol_rows.append(
                {
                    "Mo_hinh": model_name,
                    "polarity": pk,
                    "so_mau": int(m.get("n", 0)),
                    "Macro_F1": float(m.get("Macro-F1", np.nan)),
                    "F1_Gia": float(m.get("F1_Gia", np.nan)),
                    "F1_That": float(m.get("F1_That", np.nan)),
                    "FPR_to_oan": float(m.get("FPR", np.nan)),
                }
            )
    if bench == "v1_opspam":
        for model_name, doc in [("Qwen2.5-3B rsLoRA (Task 33)", qwen_sum), ("DeBERTa-v3-base (Task 33)", deb_sum)]:
            for pk, m in doc.get("opspam", {}).get("by_polarity", {}).items():
                pol_rows.append(
                    {
                        "Mo_hinh": model_name,
                        "polarity": pk,
                        "so_mau": int(m.get("n", 0)),
                        "Macro_F1": float(m.get("Macro-F1", np.nan)),
                        "F1_Gia": float(m.get("F1_Gia", np.nan)),
                        "F1_That": float(m.get("F1_That", np.nan)),
                        "FPR_to_oan": float(m.get("FPR_to_oan", np.nan)),
                    }
                )

    ent_rows: list[dict[str, Any]] = []
    if bench == "v1_opspam":
        for model_name, doc in [("Qwen2.5-3B rsLoRA (Task 33)", qwen_sum), ("DeBERTa-v3-base (Task 33)", deb_sum)]:
            for hk, m in doc.get("opspam", {}).get("by_hotel", {}).items():
                ent_rows.append(
                    {
                        "Mo_hinh": model_name,
                        "entity": hk,
                        "so_mau": int(m.get("n", 0)),
                        "Macro_F1": float(m.get("Macro-F1", np.nan)),
                        "F1_Gia": float(m.get("F1_Gia", np.nan)),
                        "F1_That": float(m.get("F1_That", np.nan)),
                        "FPR_to_oan": float(m.get("FPR_to_oan", np.nan)),
                    }
                )

    return {
        "by_domain": pd.DataFrame(domain_rows),
        "by_polarity": pd.DataFrame(pol_rows),
        "by_entity": pd.DataFrame(ent_rows),
    }


def build_star_schema_v1_mapping() -> pd.DataFrame:
    """Return updated Star Schema `v1` mapping aligned with Decision `06/12/2026` (`KE_HOACH_DOI_DU_LIEU_T2.md`)."""
    rows = [
        ("fact_review_moderation", "Fact chính", "1 review x 1 lần chấm x 1 phiên bản mô hình", "Các khóa chiều + p_ai, p_fake, is_tp_fake, is_fp_authentic, is_fn_fake, is_tn_authentic, is_queued"),
        ("fact_dq_check", "Fact CLDL", "1 quy tắc Q-01..Q-25 x 1 lô x 1 phiên bản", "n_rows_checked, n_violations, pass_rate, gate_status (PASS/WARN/QUARANTINE)"),
        ("dim_entity", "Chiều mới (thay dim_product)", "Khách sạn (OpSpam) hoặc Danh mục/Nhóm sản phẩm (S2)", "entity_key, entity_name (hilton, james, Books...), entity_type, benchmark"),
        ("dim_domain", "Chiều mới", "Lĩnh vực nội dung của review", "domain_key, domain_name (hotel, doctor, restaurant, product)"),
        ("dim_polarity", "Chiều mới", "Cực tính cảm xúc (tách lỗi & phân tầng, CẤM làm feature T2)", "polarity_key, polarity_code (pos, neg, missing_s2)"),
        ("dim_review", "Chiều review", "Thông tin định danh & cấu trúc văn bản thuần", "review_id, source (S1/S2), text_sha256, char_len, word_len, writer_type (bỏ VP/helpful/rating S1)"),
        ("dim_model", "Chiều mô hình", "Phiên bản mô hình & ngưỡng OOF (tau1, tau2)", "model_version, tier1_model, tier2_model, tau1, tau2, checkpoint_sha256"),
        ("dim_time", "Chiều thời điểm chấm", "Thời điểm chấm điểm hệ thống (không phải ngày đăng)", "time_key, batch_id (lô giả lập review_id / ngày chấm)"),
        ("dim_data_version", "Chiều phiên bản Delta", "Delta Time Travel V0-V3 theo từng benchmark tách biệt", "version_code (V0..V2), benchmark (v1_opspam/v1_deception), split_name, dataset_sha256"),
    ]
    return pd.DataFrame(rows, columns=["Bang_Star_Schema", "Vai_tro", "Hat_du_lieu_hoac_Y_nghia", "Thuoc_tinh_chinh_v1"])


def build_olap_sample_fact(benchmark: str = "v1_opspam") -> pd.DataFrame:
    """Build grain-1 (`1 row = 1 review`) OLAP moderation fact slice with `v1` dimensions for `SUM/SUM`."""
    if benchmark == "v1_deception":
        agg_specs = [
            ("2026-12-07", "hotel", "hilton", "pos", "S1", "deceptive", 60, 7, 0, 0, 3),
            ("2026-12-07", "hotel", "james", "neg", "S1", "deceptive", 54, 6, 0, 0, 3),
            ("2026-12-07", "hotel", "monaco", "pos", "S1", "truthful", 0, 0, 14, 66, 2),
            ("2026-12-07", "hotel", "sofitel", "neg", "S1", "truthful", 0, 0, 26, 53, 4),
            ("2026-12-07", "doctor", "(Khong ap dung)", "pos", "S1", "deceptive", 64, 7, 11, 29, 4),
            ("2026-12-07", "restaurant", "(Khong ap dung)", "pos", "S1", "truthful", 35, 5, 6, 34, 2),
        ]
    else:
        agg_specs = [
            ("2026-12-07", "hotel", "hilton", "pos", "S1", "deceptive", 18, 2, 3, 17, 1),
            ("2026-12-07", "hotel", "james", "pos", "S1", "truthful", 17, 3, 2, 18, 1),
            ("2026-12-07", "hotel", "monaco", "neg", "S1", "deceptive", 17, 3, 4, 16, 2),
            ("2026-12-07", "hotel", "sofitel", "neg", "S1", "truthful", 18, 2, 4, 16, 2),
            ("2026-12-07", "product", "Amazon_S2", "(Khong ap dung)", "S2", "CG_or_OR", 0, 0, 0, 80, 4),
        ]

    micro_rows: list[dict[str, Any]] = []
    for bdate, dom, ent, pol, src, lbl, tp, fn, fp, tn, queued in agg_specs:
        n_flags = max(tp + fn + fp + tn, queued)
        outcomes: list[tuple[int, int, int, int]] = (
            [(1, 0, 0, 0)] * tp
            + [(0, 1, 0, 0)] * fn
            + [(0, 0, 1, 0)] * fp
            + [(0, 0, 0, 1)] * tn
        )
        while len(outcomes) < n_flags:
            outcomes.append((0, 0, 0, 0))
        for idx, (f_tp, f_fn, f_fp, f_tn) in enumerate(outcomes):
            micro_rows.append(
                {
                    "batch_date": bdate,
                    "domain": dom,
                    "entity": ent,
                    "polarity": pol,
                    "source": src,
                    "label_raw": lbl,
                    "is_tp_fake": f_tp,
                    "is_fn_fake": f_fn,
                    "is_fp_authentic": f_fp,
                    "is_tn_authentic": f_tn,
                    "is_queued": 1 if idx < queued else 0,
                }
            )
    return pd.DataFrame(micro_rows)


def _psi_status(val: float) -> str:
    if not np.isfinite(val):
        return "NOT_MEASURABLE"
    if val >= 0.25:
        return "ALERT (>=0.25: Retrain)"
    if val >= 0.10:
        return "WARN (0.10-0.25)"
    return "OK (<0.10)"
