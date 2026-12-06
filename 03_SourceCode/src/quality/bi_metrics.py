"""Backend BI & Data Quality metrics module for Task 43 (`Dashboard BI v1`).

Connects Step 2 BI contracts (`06_Results/b2_kien_truc_bi/KPI.csv`, `STAR_SCHEMA_DDL.sql`),
Step 4 CLDL metrics (`src.quality.score_quality`, `summarize`, `psi`, `06_Results/b4_cldl/*`),
and Pipeline/Model evaluation summaries without ever touching the locked `test` split.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.split import content_sha256, load_split, sha256_file
from src.paths import PROCESSED_DATA, RESULTS
from src.quality.dq import (
    DIMENSIONS,
    harmonize_category,
    normalize_text,
    score_quality,
    simulated_batches,
    summarize,
)
from src.quality import psi

B2_DIR = RESULTS / "b2_kien_truc_bi"
B4_DIR = RESULTS / "b4_cldl" / "v1_opspam"  # task 21 v1 (bản v0 ở b4_cldl/_v0_s1_hollenbeck/)
B6_DIR = RESULTS / "b6_mo_hinh"

REQUIRED_BATCH_COLS = ("review_id", "source", "text", "rating", "label_raw")
OPTIONAL_BATCH_COLS = (
    "review_title",
    "vp",
    "category_raw",
    "product_id",
    "product_title",
    "review_date",
    "n_helpful",
    "n_photos",
)


@dataclass(frozen=True)
class KPICardData:
    """Structured KPI card payload with current context vs Plan §12.4 target."""

    kpi_id: str
    title: str
    current_value: float
    current_display: str
    target_display: str
    delta_display: str
    status: str  # "Dat", "Canh bao", "Chua dat"
    context_note: str
    action_if_violated: str


def load_kpi_definitions() -> pd.DataFrame:
    """Load KPI definitions from `06_Results/b2_kien_truc_bi/KPI.csv`."""
    return pd.read_csv(B2_DIR / "KPI.csv")


def load_cldl_reference_bundle() -> dict[str, pd.DataFrame | dict[str, Any]]:
    """Load precomputed Step 4 CLDL tables and AccTEMPO diagnostics from `06_Results/b4_cldl/`."""
    summary_json = json.loads((B4_DIR / "cldl_summary.json").read_text(encoding="utf-8"))
    by_version = pd.read_csv(B4_DIR / "diem_6_khia_canh_theo_phien_ban.csv")
    by_source = pd.read_csv(B4_DIR / "diem_6_khia_canh_theo_nguon.csv")
    by_label = pd.read_csv(B4_DIR / "diem_6_khia_canh_theo_nhan.csv")
    by_batch = pd.read_csv(B4_DIR / "diem_theo_lo_gia_lap.csv")
    improvements = pd.read_csv(B4_DIR / "truoc_sau_cai_thien.csv")
    rules = pd.read_csv(B4_DIR / "QUALITY_RULES.csv")
    acctempo_m1 = pd.read_csv(B4_DIR / "acctempo_M2_M1.csv")
    acctempo_cfg = pd.read_csv(B4_DIR / "acctempo_cau_hinh.csv")
    return {
        "summary_json": summary_json,
        "by_version": by_version,
        "by_source": by_source,
        "by_label": by_label,
        "by_batch": by_batch,
        "improvements": improvements,
        "rules": rules,
        "acctempo_m1": acctempo_m1,
        "acctempo_cfg": acctempo_cfg,
    }


def olap_rollup_non_additive(fact_df: pd.DataFrame, group_col: str = "batch_date") -> pd.DataFrame:
    """Roll up non-additive rates from additive base counts (`SUM / SUM`), never `AVG(rate)`.

    Matches `STAR_SCHEMA_DDL.sql` rule (Notebook GV C5 §4.3).
    """
    required = {"is_tp_fake", "is_fn_fake", "is_fp_authentic", "is_tn_authentic", "is_queued"}
    missing = required - set(fact_df.columns)
    if missing:
        raise KeyError(f"Missing required fact_review_moderation columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for key, grp in fact_df.groupby(group_col, dropna=False, sort=True):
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


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def compute_current_kpis(live_batch_dq: float | None = None, live_batch_psi: float | None = None) -> list[KPICardData]:
    """Compute contextual KPI cards (`KPI-01..KPI-05`) from real project artifacts."""
    kpi_defs = load_kpi_definitions().set_index("kpi_id")
    pipe_v0 = _safe_read_json(B6_DIR / "id26_outputs" / "pipeline_v0_summary.json") or {}
    p0_meta = pipe_v0.get("pipeline_v0_meta", {})
    macro_f1_v0 = float(p0_meta.get("Macro-F1", np.nan))
    recall_fake_v0 = float(p0_meta.get("Recall_Fake", np.nan))
    fpr_v0 = float(p0_meta.get("FPR_to_oan", np.nan))

    # Derive non-additive queue rate directly from pipeline_v0 counts
    action_counts = pipe_v0.get("val_action_counts_all", {})
    n_total_v0 = sum(int(v) for v in action_counts.values()) if action_counts else int(pipe_v0.get("n_val_total", 0))
    n_queued_v0 = int(action_counts.get("Hang doi", 0))
    queue_rate_v0 = (n_queued_v0 / n_total_v0) if n_total_v0 > 0 else 0.0

    # Check latest Tier-2 S1 best for contextual sub-note
    t2_note = ""
    t39_path = B6_DIR / "id39_outputs" / "t39_stability_summary.csv"
    t32_path = B6_DIR / "id32_outputs" / "t32_val_summary.csv"
    if t39_path.exists():
        t39 = pd.read_csv(t39_path)
        best_r = t39.sort_values("MacroF1_mean", ascending=False).iloc[0]
        t2_note = f"; T2 S1 5-seed top ({best_r['candidate_id']}): F1={best_r['MacroF1_mean']:.4f}, FPR={best_r['FPR_mean']:.1%}"
    elif t32_path.exists():
        t32 = pd.read_csv(t32_path)
        best_r = t32.sort_values("Val_MacroF1", ascending=False).iloc[0]
        t2_note = f"; T2 S1 top (Task 32): F1={best_r['Val_MacroF1']:.4f}, FPR={best_r['Val_FPR']:.1%}"

    cldl_sum = json.loads((B4_DIR / "cldl_summary.json").read_text(encoding="utf-8"))
    v2_dims = cldl_sum["diem_theo_phien_ban"]["V2"]
    active_dims = [v for k, v in v2_dims.items() if k != "Timeliness"]
    dq_v2_active = float(np.mean(active_dims))
    dq_v2_all6 = float(np.mean(list(v2_dims.values())))
    m1_v2 = float(cldl_sum["acctempo_M1"]["V2"])
    m1_v0 = float(cldl_sum["acctempo_M1"]["V0"])

    dq_curr = float(live_batch_dq) if live_batch_dq is not None else dq_v2_active
    psi_curr = float(live_batch_psi) if live_batch_psi is not None else 0.0

    cards = [
        KPICardData(
            kpi_id="KPI-01",
            title="Macro-F1 (3 lớp)",
            current_value=macro_f1_v0,
            current_display=f"{macro_f1_v0:.4f}" if np.isfinite(macro_f1_v0) else "N/A",
            target_display=">= 0.85 (sàn >= 0.80)",
            delta_display=f"{macro_f1_v0 - 0.85:+.4f} vs mục tiêu" if np.isfinite(macro_f1_v0) else "N/A",
            status="Dat" if (np.isfinite(macro_f1_v0) and macro_f1_v0 >= 0.85) else "Chua dat",
            context_note=f"Pipeline v0 `val` (N=10.369){t2_note}",
            action_if_violated=str(kpi_defs.loc["KPI-01", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-02",
            title="Recall lớp Giả",
            current_value=recall_fake_v0,
            current_display=f"{recall_fake_v0:.1%}" if np.isfinite(recall_fake_v0) else "N/A",
            target_display=">= 80.0%",
            delta_display=f"{(recall_fake_v0 - 0.80)*100:+.1f} điểm %" if np.isfinite(recall_fake_v0) else "N/A",
            status="Dat" if (np.isfinite(recall_fake_v0) and recall_fake_v0 >= 0.80) else "Chua dat",
            context_note="SUM(TP_Fake) / (TP_Fake + FN_Fake) = 4.947 / 5.387 (Pipeline v0)",
            action_if_violated=str(kpi_defs.loc["KPI-02", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-03",
            title="Tỷ lệ tố oan (FPR)",
            current_value=fpr_v0,
            current_display=f"{fpr_v0:.1%}" if np.isfinite(fpr_v0) else "N/A",
            target_display="<= 15.0% (alpha=0.15)",
            delta_display=f"{(fpr_v0 - 0.15)*100:+.1f} điểm %" if np.isfinite(fpr_v0) else "N/A",
            status="Dat" if (np.isfinite(fpr_v0) and fpr_v0 <= 0.15) else "Chua dat",
            context_note=f"Pipeline v0 τ2=0.5 (1.418/1.958 ca Thật){t2_note}; chờ tinh chỉnh τ2 Task 35",
            action_if_violated=str(kpi_defs.loc["KPI-03", "hanh_dong_khi_vi_pham"]),
        ),
        KPICardData(
            kpi_id="KPI-04",
            title="Tỷ lệ vào hàng đợi",
            current_value=queue_rate_v0,
            current_display=f"{queue_rate_v0:.1%}",
            target_display="<= 20.0% (năng lực T&S)",
            delta_display=f"margin=0 ở v0 ({n_queued_v0}/{n_total_v0})",
            status="Dat" if queue_rate_v0 <= 0.20 else "Canh bao",
            context_note="Pipeline v0 tắt vùng xám (margin=0); sẽ kích hoạt vùng xám quanh τ1, τ2 ở Task 35",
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
            context_note=(
                f"TB 5 khía cạnh vận hành V2={dq_v2_active:.4f} (TB đủ 6={dq_v2_all6:.4f} vì Timeliness GPT-2=0.000)"
            ),
            action_if_violated=str(kpi_defs.loc["KPI-05", "hanh_dong_khi_vi_pham"]),
        ),
    ]
    return cards


def coerce_batch_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate minimal batch columns and fill optional metadata columns with NaN so `score_quality` works."""
    missing_req = [c for c in REQUIRED_BATCH_COLS if c not in df.columns]
    if missing_req:
        raise KeyError(f"Batch missing required columns: {missing_req}")
    out = df.copy()
    for c in OPTIONAL_BATCH_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out


def clean_batch_for_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Apply non-destructive Step 4 cleaning (`normalize_text`, `harmonize_category`) for Before/After comparison."""
    cleaned = df.copy()
    cleaned["text"] = cleaned["text"].map(normalize_text)
    if "review_title" in cleaned.columns:
        cleaned["review_title"] = cleaned["review_title"].map(normalize_text)
    if "category_raw" in cleaned.columns:
        cleaned["category_raw"] = harmonize_category(cleaned["category_raw"])
    return cleaned


def load_safe_split_df(name: str) -> pd.DataFrame:
    """Load locked `train` or `val` split safely, verifying `HASHES.json` even with versioned filenames."""
    if name not in {"train", "val"}:
        raise PermissionError("Dashboard BI chi duoc doc 'train' hoac 'val' (cam mo 'test').")
    try:
        return load_split(name, verify=True)
    except FileNotFoundError:
        hashes_doc = json.loads((PROCESSED_DATA / "HASHES.json").read_text(encoding="utf-8"))
        ref = hashes_doc["splits"][name]
        cands = sorted(PROCESSED_DATA.glob(f"{name}_*.parquet"))
        if not cands:
            raise FileNotFoundError(f"Missing {name}.parquet or {name}_*.parquet in {PROCESSED_DATA}")
        path = cands[0]
        df = pd.read_parquet(path)
        if sha256_file(path) != ref["file_sha256"]:
            if len(df) != ref["n_rows"] or content_sha256(df) != ref["content_sha256"]:
                raise ValueError(f"{path.name} failed SHA-256 verification against HASHES.json.")
        return df


def load_reference_val_sample(n_rows: int = 1000, seed: int = 317, batch_id: int | None = None) -> pd.DataFrame:
    """Load real rows strictly from locked `val` split (never `test`) for interactive live DQ scoring."""
    val_df = load_safe_split_df("val")
    if batch_id is not None:
        batches = simulated_batches(val_df, n=10)
        sub = val_df[batches == int(batch_id)].reset_index(drop=True)
        if len(sub) > n_rows:
            return sub.sample(n=n_rows, random_state=seed).reset_index(drop=True)
        return sub
    if len(val_df) <= n_rows:
        return val_df.reset_index(drop=True)
    return val_df.sample(n=n_rows, random_state=seed).reset_index(drop=True)


def evaluate_live_batch(
    df_batch: pd.DataFrame,
    ref_df: pd.DataFrame | None = None,
    near_dup: bool = False,
) -> dict[str, Any]:
    """Run Lên's `score_quality`, `summarize`, and `psi` on a live batch (before vs after CLDL cleaning)."""
    raw_batch = coerce_batch_schema(df_batch)
    cleaned_batch = clean_batch_for_comparison(raw_batch)

    scores_before = score_quality(raw_batch, near_dup=near_dup)
    scores_after = score_quality(cleaned_batch, near_dup=near_dup)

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

    # Active operational DQ mean (excludes Timeliness=0 structural limitation unless checking strict 6-dim mean)
    active_after = comparison_df.loc[comparison_df["dimension"] != "Timeliness", "after_clean"].dropna()
    active_dq_score = float(active_after.mean()) if len(active_after) else np.nan
    all6_dq_score = float(comparison_df["after_clean"].dropna().mean()) if comparison_df["after_clean"].notna().any() else np.nan

    # PSI against reference split (`train` when not passed)
    ref = coerce_batch_schema(load_safe_split_df("train") if ref_df is None else ref_df)
    psi_rows: list[dict[str, Any]] = []
    ref_wc = ref["text"].fillna("").astype(str).str.split().str.len().astype(float)
    cur_wc = cleaned_batch["text"].fillna("").astype(str).str.split().str.len().astype(float)
    psi_wc = float(psi(ref_wc, cur_wc))
    psi_rows.append({"feature": "word_count", "psi": psi_wc, "status": _psi_status(psi_wc)})

    ref_rat = pd.to_numeric(ref["rating"], errors="coerce").dropna()
    cur_rat = pd.to_numeric(cleaned_batch["rating"], errors="coerce").dropna()
    psi_rat = float(psi(ref_rat, cur_rat)) if (len(ref_rat) > 10 and len(cur_rat) > 10) else np.nan
    psi_rows.append({"feature": "rating", "psi": psi_rat, "status": _psi_status(psi_rat)})

    for opt_col in ("p_ai", "p_gia", "p_AI", "p_Gia"):
        if opt_col in cleaned_batch.columns and opt_col in ref.columns:
            r_s = pd.to_numeric(ref[opt_col], errors="coerce").dropna()
            c_s = pd.to_numeric(cleaned_batch[opt_col], errors="coerce").dropna()
            if len(r_s) > 10 and len(c_s) > 10:
                pv = float(psi(r_s, c_s))
                psi_rows.append({"feature": opt_col, "psi": pv, "status": _psi_status(pv)})

    psi_df = pd.DataFrame(psi_rows)
    max_psi = float(psi_df["psi"].max(skipna=True)) if psi_df["psi"].notna().any() else 0.0

    # Overall gate following Silver gate contract (C4 §7.7)
    if (np.isfinite(active_dq_score) and active_dq_score < 0.85) or max_psi >= 0.25:
        overall_gate = "QUARANTINE"
    elif (np.isfinite(active_dq_score) and active_dq_score < 0.95) or max_psi >= 0.10:
        overall_gate = "WARN"
    else:
        overall_gate = "PASS"

    by_source = summarize(scores_after, by="source").reset_index()

    return {
        "n_rows": int(len(raw_batch)),
        "comparison": comparison_df,
        "by_source": by_source,
        "psi_table": psi_df,
        "active_dq_score": active_dq_score,
        "all6_dq_score": all6_dq_score,
        "max_psi": max_psi,
        "overall_gate": overall_gate,
        "scores_before": scores_before,
        "scores_after": scores_after,
    }


def _psi_status(val: float) -> str:
    if not np.isfinite(val):
        return "NOT_MEASURABLE"
    if val >= 0.25:
        return "ALERT (>=0.25: Retrain)"
    if val >= 0.10:
        return "WARN (0.10-0.25)"
    return "OK (<0.10)"
