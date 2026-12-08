"""Task 47 (v1) — Business Value Conversion on per-10,000-review scale (val; T6-ready).

Usage (from repository root):
    py 03_SourceCode/scripts/14_task47_gia_tri_nghiep_vu.py

Reads ONLY verified `val` summaries & predictions (Task 13, 14, 40, 41 — NEVER touches `test.parquet`).
Converts model performance into per-10,000-review operational metrics under explicit real-world
prevalence assumptions (5%, 10%, 15% bad reviews) and explicit cost/time assumptions (C_FN, C_FP,
C_review, moderation hours), plus sensitivity analysis over C_FP / C_FN ratios.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.logger import get_logger  # noqa: E402
from src.paths import INTERIM_DATA, RESULTS  # noqa: E402

OUT_DIR = RESULTS / "b7_danh_gia" / "id47_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = RESULTS / "b7_danh_gia" / "ID_47_gia_tri_nghiep_vu_v1.md"
HUB_README_PATH = RESULTS / "b7_danh_gia" / "README.md"

logger = get_logger("task47_v1")

# --------------------------------------------------------------------------- Explicit Business Assumptions
BATCH_N = 10_000
PREVALENCE_SCENARIOS = [0.05, 0.10, 0.15]  # 5%, 10%, 15% total bad reviews (Human_Fake + AI_Generated)
SHARE_FAKE_IN_BAD = 0.70  # Within bad reviews: 70% Human_Fake, 30% AI_Generated (explicit assumption)
SHARE_AI_IN_BAD = 0.30

MINUTES_PER_REVIEW = 1.5  # Human moderator average inspection time (minutes/review => 40 reviews/hour)
HUMAN_QUEUE_ACCURACY = 0.90  # Human moderator resolves 90% of grey-zone cases accurately

# Cost matrix in standardized Cost Units (CU) aligned with C4 §8.2 (1-10-100 escalation logic):
# 1 CU = cost of manually reviewing 1 grey-zone review (e.g., ~$0.50 at $20/hr & 40 rev/hr).
C_REVIEW = 1.0  # Manual review cost per queued item
C_FN_BASE = 10.0  # Missed fake/AI review published on platform (10x prevention cost)
C_FP_BASE = 20.0  # Authentic customer falsely blocked/accused (20x prevention cost; ratio C_FP/C_FN = 2:1)
SENSITIVITY_FP_RATIOS = [1.0, 2.0, 3.0, 5.0]  # C_FP / C_FN ratio sweep at 10% prevalence


@dataclass(frozen=True)
class SystemRates:
    """Conditional decision probabilities per true class (estimated from `val`, never `test`)."""

    system_id: str
    label: str
    source_note: str
    # Human_Authentic -> auto_block (FP), queue, allow
    auth_block: float
    auth_queue: float
    # Human_Fake -> auto_block (TP), queue, allow (FN)
    fake_block: float
    fake_queue: float
    # AI_Generated -> auto_block (TP), queue, allow (FN)
    ai_block: float
    ai_queue: float


def load_system_rates_from_val() -> list[SystemRates]:
    """Build exact per-class action rates from verified `val` artifacts (Task 13, 14, 40, 41)."""
    t13 = json.loads((RESULTS / "b6_mo_hinh/id13_outputs/tier1_baseline_v1_summary.json").read_text(encoding="utf-8"))
    t14 = json.loads((RESULTS / "b6_mo_hinh/id14_outputs/tier2_baseline_v1_summary.json").read_text(encoding="utf-8"))
    t40 = json.loads((RESULTS / "b6_mo_hinh/id40_outputs/summary_t40_t2_qwen3b_rslora.json").read_text(encoding="utf-8"))
    t41_df = pd.read_parquet(INTERIM_DATA / "id41_v1/val_pipeline_v1_final_3class.parquet")

    # Task 13 v1 Tier-1 LR baseline rates
    t13_rec_ai = float(t13["v1_opspam"]["val_s2"]["Recall"])
    t13_fpr_s1 = float(t13["v1_opspam"]["s1_opspam_domain_shift_fpr"]["fpr"])

    # Task 14 v1 Tier-2 rule baseline (replaces retired VP=N) & LR text baseline
    t14_rule_rec = float(t14["v1_opspam"]["models"]["rule_val"]["Recall"])
    t14_rule_fpr = float(t14["v1_opspam"]["models"]["rule_val"]["FPR_to_oan"])
    t14_lr_rec = float(t14["v1_opspam"]["models"]["tfidf_text_val"]["Recall"])
    t14_lr_fpr = float(t14["v1_opspam"]["models"]["tfidf_text_val"]["FPR_to_oan"])

    # Task 41 locked pipeline v1 (`DeBERTa-CE seed_2026 + T2_HybridSVC`, val N=3,343)
    def _class_rates(sub: pd.DataFrame, use_gray_zone: bool) -> tuple[float, float]:
        if use_gray_zone:
            blk = float(sub["action_code"].isin(["block_ai", "block_fake"]).mean())
            q = float((sub["action_code"] == "queue").mean())
            return blk, q
        blk = float(sub["y_pred"].isin(["AI_Generated", "Human_Fake"]).mean())
        return blk, 0.0

    auth_df = t41_df[t41_df["y_true"] == "Human_Authentic"]
    fake_df = t41_df[t41_df["y_true"] == "Human_Fake"]
    ai_df = t41_df[t41_df["y_true"] == "AI_Generated"]

    t41_auto_auth_b, _ = _class_rates(auth_df, False)
    t41_auto_fake_b, _ = _class_rates(fake_df, False)
    t41_auto_ai_b, _ = _class_rates(ai_df, False)

    t41_gz_auth_b, t41_gz_auth_q = _class_rates(auth_df, True)
    t41_gz_fake_b, t41_gz_fake_q = _class_rates(fake_df, True)
    t41_gz_ai_b, t41_gz_ai_q = _class_rates(ai_df, True)

    # Task 41 T1 CE seed_2026 rates + Task 40 T2 Qwen2.5-3B 5-seed Ensemble @ t*_oof = 0.530 (analytical pairing)
    ce_rec_ai = float((ai_df["p_t1"] >= 0.50).mean())
    ce_fpr_s1 = float((t41_df[t41_df["source"] == "S1"]["p_t1"] >= 0.50).mean())
    q40_rec_gia = float(t40["opspam"]["ensemble_5seed_toof"]["Recall_Gia"])
    q40_fpr_t2 = float(t40["opspam"]["ensemble_5seed_toof"]["FPR_to_oan"])

    # Analytical 2-tier composition: blocked if T1 flags AI OR (T1 passes & T2 flags Fake)
    def _compose_2tier(fpr_t1_s1: float, rec_t2: float, fpr_t2: float, rec_ai: float) -> tuple[float, float, float]:
        auth_blk = fpr_t1_s1 + (1.0 - fpr_t1_s1) * fpr_t2
        fake_blk = fpr_t1_s1 + (1.0 - fpr_t1_s1) * rec_t2
        ai_blk = rec_ai  # conservative lower bound (ignoring extra AI caught at T2)
        return auth_blk, fake_blk, ai_blk

    b14_auth, b14_fake, b14_ai = _compose_2tier(t13_fpr_s1, t14_lr_rec, t14_lr_fpr, t13_rec_ai)
    sota_auth, sota_fake, sota_ai = _compose_2tier(ce_fpr_s1, q40_rec_gia, q40_fpr_t2, ce_rec_ai)

    return [
        SystemRates(
            system_id="no_moderation",
            label="0. Không kiểm duyệt (Đăng 100%)",
            source_note="Mốc không can thiệp",
            auth_block=0.0,
            auth_queue=0.0,
            fake_block=0.0,
            fake_queue=0.0,
            ai_block=0.0,
            ai_queue=0.0,
        ),
        SystemRates(
            system_id="random_manual_15pct",
            label="1. Kiểm duyệt thủ công ngẫu nhiên (15% lô)",
            source_note="Hiện trạng lấy mẫu ngẫu nhiên q=15% (KPI-04 <= 20%)",
            auth_block=0.0,
            auth_queue=0.15,
            fake_block=0.0,
            fake_queue=0.15,
            ai_block=0.0,
            ai_queue=0.15,
        ),
        SystemRates(
            system_id="t14_rule_baseline",
            label="2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N)",
            source_note="Task 14 `rule_val` (FPR=45.28%, Recall=62.50%)",
            auth_block=t14_rule_fpr,
            auth_queue=0.0,
            fake_block=t14_rule_rec,
            fake_queue=0.0,
            ai_block=t14_rule_rec,  # conservative proxy when no T1 detector is deployed
            ai_queue=0.0,
        ),
        SystemRates(
            system_id="baseline_2tier_t13_t14",
            label="3. Baseline 2 tầng v1 (T13 LR + T14 LR text)",
            source_note="Task 13 + Task 14 `val` (τ=0.50)",
            auth_block=b14_auth,
            auth_queue=0.0,
            fake_block=b14_fake,
            fake_queue=0.0,
            ai_block=b14_ai,
            ai_queue=0.0,
        ),
        SystemRates(
            system_id="t41_pipeline_auto",
            label="4. Pipeline v1 khoá Task 41 (Auto, không vùng xám)",
            source_note="T41_pipeline_v1_final: DeBERTa-CE + T2_HybridSVC (val N=3.343)",
            auth_block=t41_auto_auth_b,
            auth_queue=0.0,
            fake_block=t41_auto_fake_b,
            fake_queue=0.0,
            ai_block=t41_auto_ai_b,
            ai_queue=0.0,
        ),
        SystemRates(
            system_id="t41_pipeline_grayzone",
            label="5. Pipeline v1 khoá Task 41 + Hàng đợi vùng xám (±0.05)",
            source_note="T41_pipeline_v1_final + A6 Queue (val N=3.343)",
            auth_block=t41_gz_auth_b,
            auth_queue=t41_gz_auth_q,
            fake_block=t41_gz_fake_b,
            fake_queue=t41_gz_fake_q,
            ai_block=t41_gz_ai_b,
            ai_queue=t41_gz_ai_q,
        ),
        SystemRates(
            system_id="sota_t41_ce_plus_t40_qwen3b",
            label="6. Pipeline SOTA giải tích (T1 DeBERTa-CE + T2 Qwen2.5-3B Ens)",
            source_note="Ghép giải tích T1 Task 41 (seed 2026) + T2 Task 40 Qwen3B @0.530",
            auth_block=sota_auth,
            auth_queue=0.0,
            fake_block=sota_fake,
            fake_queue=0.0,
            ai_block=sota_ai,
            ai_queue=0.0,
        ),
    ]


def simulate_business_value(
    sys_rates: SystemRates,
    prevalence_bad: float,
    batch_n: int = BATCH_N,
    c_fn: float = C_FN_BASE,
    c_fp: float = C_FP_BASE,
    c_review: float = C_REVIEW,
    minutes_per_review: float = MINUTES_PER_REVIEW,
    human_queue_acc: float = HUMAN_QUEUE_ACCURACY,
) -> dict[str, Any]:
    """Compute exact expected counts, moderation hours, and total business cost per `batch_n` reviews."""
    n_bad = batch_n * prevalence_bad
    n_fake = n_bad * SHARE_FAKE_IN_BAD
    n_ai = n_bad * SHARE_AI_IN_BAD
    n_auth = batch_n - n_bad

    # Auto decisions + queued items
    q_auth = n_auth * sys_rates.auth_queue
    q_fake = n_fake * sys_rates.fake_queue
    q_ai = n_ai * sys_rates.ai_queue
    queue_size = q_auth + q_fake + q_ai

    # Final effective outcomes after human moderators inspect the queue with `human_queue_acc`
    fake_caught_auto = n_fake * sys_rates.fake_block
    ai_caught_auto = n_ai * sys_rates.ai_block
    fake_caught_total = fake_caught_auto + q_fake * human_queue_acc
    ai_caught_total = ai_caught_auto + q_ai * human_queue_acc
    bad_caught_total = fake_caught_total + ai_caught_total
    bad_missed_fn = n_bad - bad_caught_total

    auth_fp_auto = n_auth * sys_rates.auth_block
    auth_fp_total = auth_fp_auto + q_auth * (1.0 - human_queue_acc)

    mod_hours = queue_size * minutes_per_review / 60.0
    cost_fn = bad_missed_fn * c_fn
    cost_fp = auth_fp_total * c_fp
    cost_mod = queue_size * c_review
    total_cost = cost_fn + cost_fp + cost_mod

    return {
        "system_id": sys_rates.system_id,
        "system_label": sys_rates.label,
        "prevalence_bad": prevalence_bad,
        "batch_n": batch_n,
        "n_auth": round(n_auth, 1),
        "n_fake": round(n_fake, 1),
        "n_ai": round(n_ai, 1),
        "bad_caught_total": round(bad_caught_total, 1),
        "fake_caught_total": round(fake_caught_total, 1),
        "ai_caught_total": round(ai_caught_total, 1),
        "bad_catch_rate": round(bad_caught_total / max(n_bad, 1.0), 4),
        "bad_missed_fn": round(bad_missed_fn, 1),
        "auth_fp_auto": round(auth_fp_auto, 1),
        "auth_fp_total": round(auth_fp_total, 1),
        "effective_fpr": round(auth_fp_total / max(n_auth, 1.0), 4),
        "queue_size": round(queue_size, 1),
        "queue_rate": round(queue_size / batch_n, 4),
        "moderation_hours": round(mod_hours, 2),
        "c_fn": c_fn,
        "c_fp": c_fp,
        "cost_fn_cu": round(cost_fn, 1),
        "cost_fp_cu": round(cost_fp, 1),
        "cost_mod_cu": round(cost_mod, 1),
        "total_cost_cu": round(total_cost, 1),
    }


def _plot_business_value(df_main: pd.DataFrame, df_sens: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)

    # Panel A: Total Cost (CU) across 5%, 10%, 15% prevalence for key systems
    show_ids = [
        "no_moderation",
        "random_manual_15pct",
        "t14_rule_baseline",
        "baseline_2tier_t13_t14",
        "t41_pipeline_auto",
        "t41_pipeline_grayzone",
        "sota_t41_ce_plus_t40_qwen3b",
    ]
    short_lbls = {
        "no_moderation": "Không kiểm duyệt",
        "random_manual_15pct": "Ngẫu nhiên 15%",
        "t14_rule_baseline": "Quy tắc T14",
        "baseline_2tier_t13_t14": "Baseline 2T (T13+14)",
        "t41_pipeline_auto": "T41 Auto",
        "t41_pipeline_grayzone": "T41 + Vùng xám",
        "sota_t41_ce_plus_t40_qwen3b": "SOTA CE + Qwen3B",
    }
    sub10 = df_main[(df_main["prevalence_bad"] == 0.10) & (df_main["system_id"].isin(show_ids))].copy()
    sub10["ord"] = sub10["system_id"].map({k: i for i, k in enumerate(show_ids)})
    sub10 = sub10.sort_values("ord")

    y = np.arange(len(sub10))
    ax1.barh(y, sub10["cost_fn_cu"], color="#F59E0B", label="Chi phí lọt Giả/AI (C_FN)")
    ax1.barh(y, sub10["cost_fp_cu"], left=sub10["cost_fn_cu"], color="#EF4444", label="Chi phí tố oan (C_FP)")
    ax1.barh(
        y,
        sub10["cost_mod_cu"],
        left=sub10["cost_fn_cu"] + sub10["cost_fp_cu"],
        color="#3B82F6",
        label="Chi phí kiểm duyệt hàng đợi (C_mod)",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([short_lbls[s] for s in sub10["system_id"]], fontsize=8.5)
    ax1.set_xlabel("Tổng chi phí nghiệp vụ / 10.000 review (Cost Units — thấp hơn là tốt hơn)")
    ax1.set_title("A. Cơ cấu chi phí tại tỷ lệ Giả/AI = 10% (C_FP : C_FN = 2 : 1)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Sensitivity to C_FP / C_FN ratio at 10% prevalence
    palette = {
        "no_moderation": "#64748B",
        "random_manual_15pct": "#8B5CF6",
        "baseline_2tier_t13_t14": "#F59E0B",
        "t41_pipeline_auto": "#EF4444",
        "t41_pipeline_grayzone": "#2563EB",
        "sota_t41_ce_plus_t40_qwen3b": "#10B981",
    }
    for sid, col in palette.items():
        s = df_sens[df_sens["system_id"] == sid].sort_values("fp_fn_ratio")
        ax2.plot(s["fp_fn_ratio"], s["total_cost_cu"], marker="o", linewidth=2.0, color=col, label=short_lbls[sid])
    ax2.set_xlabel("Tỷ số chi phí tố oan / bỏ sót (C_FP / C_FN)")
    ax2.set_ylabel("Tổng chi phí / 10.000 review (CU)")
    ax2.set_title("B. Độ nhạy tổng chi phí theo C_FP / C_FN (tỷ lệ xấu = 10%)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t47_business_value_cost_analysis.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    systems = load_system_rates_from_val()

    # 1) Main scenario table (5%, 10%, 15% bad prevalence)
    main_rows: list[dict[str, Any]] = []
    for prev in PREVALENCE_SCENARIOS:
        for s in systems:
            main_rows.append(simulate_business_value(s, prevalence_bad=prev))
    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(OUT_DIR / "t47_business_value_10k_scenarios.csv", index=False, encoding="utf-8")

    # 2) Sensitivity analysis over C_FP / C_FN at 10% prevalence
    sens_rows: list[dict[str, Any]] = []
    for ratio in SENSITIVITY_FP_RATIOS:
        for s in systems:
            rec = simulate_business_value(s, prevalence_bad=0.10, c_fn=C_FN_BASE, c_fp=C_FN_BASE * ratio)
            rec["fp_fn_ratio"] = ratio
            sens_rows.append(rec)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "t47_cost_sensitivity_ratios.csv", index=False, encoding="utf-8")

    # 3) Save full JSON summary + assumptions (for T6 reproducibility)
    summary = {
        "task": 47,
        "eval_source": "val_v1_opspam (T6 se thay bang test sau Task 51)",
        "assumptions": {
            "batch_n": BATCH_N,
            "prevalence_scenarios": PREVALENCE_SCENARIOS,
            "share_fake_in_bad": SHARE_FAKE_IN_BAD,
            "share_ai_in_bad": SHARE_AI_IN_BAD,
            "minutes_per_review": MINUTES_PER_REVIEW,
            "human_queue_accuracy": HUMAN_QUEUE_ACCURACY,
            "cost_units": {"C_review": C_REVIEW, "C_FN_base": C_FN_BASE, "C_FP_base": C_FP_BASE},
            "retired_rule": "Bo quy tac VP=N theo chot Doi du lieu T2 06/12/2026; dung baseline Task 14",
        },
        "system_rates": [s.__dict__ for s in systems],
    }
    (OUT_DIR / "t47_business_value_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_business_value(df_main, df_sens)

    # 4) Write Task 47 Report
    today_str = date.today().strftime("%d/%m/%Y")
    df10 = df_main[df_main["prevalence_bad"] == 0.10].copy()
    df05 = df_main[df_main["prevalence_bad"] == 0.05].copy()
    df15 = df_main[df_main["prevalence_bad"] == 0.15].copy()

    def _by_id(df: pd.DataFrame, sid: str) -> pd.Series:
        return df[df["system_id"] == sid].iloc[0]

    r_rule10 = _by_id(df10, "t14_rule_baseline")
    r_b14_10 = _by_id(df10, "baseline_2tier_t13_t14")
    r_t41a_10 = _by_id(df10, "t41_pipeline_auto")
    r_t41g_10 = _by_id(df10, "t41_pipeline_grayzone")
    r_sota_10 = _by_id(df10, "sota_t41_ce_plus_t40_qwen3b")
    r_rand10 = _by_id(df10, "random_manual_15pct")

    lines = [
        "# Báo cáo Task [47] — Quy đổi Giá trị Nghiệp vụ trên `val` (`v1_opspam`, quy mô 10.000 review)",
        "",
        f"> **Ngày lập:** {today_str} | **Người phụ trách:** Lâm | **Nguồn số liệu:** Chỉ dùng kết quả `val` (Task `13`, `14`, `40`, `41`, `45`; **tuyệt đối không mở `test.parquet`** — sẽ cập nhật bằng số `test` ở Tuần T6 sau Task `51`).",
        "",
        "---",
        "",
        "## 1. Các giả định nghiệp vụ & chi phí (ghi rõ minh bạch theo `06/12/2026` & `C4 §8.2`)",
        "",
        "Do bộ OpSpam có tỷ lệ nhãn Giả/Thật cân bằng `50%/50%` (khác thực tế vận hành sàn thương mại điện tử / du lịch), bài toán quy đổi áp dụng định lý xác suất có điều kiện từ tỷ lệ thực đo trên `val` sang **3 kịch bản tỷ lệ review xấu thực tế** trên mỗi **`N = 10.000` review mới**:",
        "",
        "- **Tỷ lệ review xấu giả định (`Human_Fake + AI_Generated`):** **`5%`** (`500` ca), **`10%`** (`1.000` ca — mốc phân tích chính), và **`15%`** (`1.500` ca — đợt tấn công). Trong nhóm review xấu giả định tỷ trọng **`70%` Người viết giả + `30%` AI tạo sinh**.",
        "- **Bỏ mốc `VP = N`** theo quyết định Đổi dữ liệu T2 (`06/12/2026`); dùng **quy tắc 1 đặc trưng Task 14 (`rule_val`)**, **kiểm duyệt thủ công ngẫu nhiên (`15%` lô)** và **Baseline 2 tầng `T13 + T14` (`LR text`)** làm mốc đối chứng.",
        "- **Thời gian kiểm duyệt thủ công (giả định):** **`1,5` phút / review** (`40` review/giờ); độ chính xác của kiểm duyệt viên xử lý ca biên vùng xám giả định **`90%`**.",
        "- **Ma trận chi phí chuẩn hoá theo quy tắc `1-10-100` (`C4 §8.2`, đơn vị `CU` — Cost Unit; ví dụ `1 CU ≈ $0,50` chi phí kiểm duyệt 1 ca biên):**",
        "  - `C_review = 1 CU` / review đưa vào hàng đợi kiểm duyệt thủ công.",
        "  - `C_FN = 10 CU` / review giả hoặc AI bị bỏ sót được đăng công khai (làm sai lệch xếp hạng, mất niềm tin khách hàng).",
        "  - `C_FP = 20 CU` / khách hàng thật bị chặn oan (`C_FP : C_FN = 2 : 1` — phản ánh đúng lý do siết trần `KPI-03: FPR <= 10%`).",
        "",
        "---",
        "",
        "## 2. Bảng quy đổi trên mỗi `10.000` review tại kịch bản chuẩn (`10%` review xấu = `700` Giả + `300` AI; `9.000` Thật)",
        "",
        "| Hệ thống kiểm duyệt | Giả/AI bắt được (`/1.000`) | Tỷ lệ bắt xấu | Khách thật bị tố oan (`/9.000`) | `FPR` hiệu dụng | Hàng đợi (`review`) | Giờ kiểm duyệt | Tổng chi phí (`CU`, `2:1`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df10.iterrows():
        lines.append(
            f"| {r['system_label']} | **{r['bad_caught_total']:.1f}** | `{r['bad_catch_rate']*100:.1f}%` | "
            f"**{r['auth_fp_total']:.1f}** | `{r['effective_fpr']*100:.2f}%` | {r['queue_size']:.0f} (`{r['queue_rate']*100:.1f}%`) | "
            f"`{r['moderation_hours']:.1f}h` | **`{r['total_cost_cu']:,.1f}`** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. So sánh tổng chi phí (`CU`) qua 3 kịch bản tỷ lệ Giả/AI (`5%`, `10%`, `15%`)",
            "",
            "| Hệ thống kiểm duyệt | Kịch bản `5%` xấu (`500` ca) | Kịch bản `10%` xấu (`1.000` ca) | Kịch bản `15%` xấu (`1.500` ca) | Giảm chi phí vs Quy tắc T14 (mốc `10%`) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for s in systems:
        c05 = float(_by_id(df05, s.system_id)["total_cost_cu"])
        c10 = float(_by_id(df10, s.system_id)["total_cost_cu"])
        c15 = float(_by_id(df15, s.system_id)["total_cost_cu"])
        save_pct = (1.0 - c10 / float(r_rule10["total_cost_cu"])) * 100.0
        lines.append(f"| {s.label} | `{c05:,.1f}` | **`{c10:,.1f}`** | `{c15:,.1f}` | `{save_pct:+.1f}%` |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3b. Phân tích độ nhạy theo tỷ số chi phí `C_FP : C_FN` (mốc `10%` review xấu, `C_FN = 10 CU`)",
            "",
            "| Hệ thống kiểm duyệt | `1 : 1` (`C_FP=10`) | `2 : 1` (`C_FP=20`, chuẩn) | `3 : 1` (`C_FP=30`) | `5 : 1` (`C_FP=50`) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for s in systems:
        vals = {}
        for ratio in SENSITIVITY_FP_RATIOS:
            sub = df_sens[(df_sens["system_id"] == s.system_id) & (df_sens["fp_fn_ratio"] == ratio)]
            vals[ratio] = float(sub.iloc[0]["total_cost_cu"])
        lines.append(
            f"| {s.label} | `{vals[1.0]:,.1f}` | **`{vals[2.0]:,.1f}`** | `{vals[3.0]:,.1f}` | `{vals[5.0]:,.1f}` |"
        )

    sota_1to1 = float(
        df_sens[(df_sens["system_id"] == "sota_t41_ce_plus_t40_qwen3b") & (df_sens["fp_fn_ratio"] == 1.0)].iloc[0][
            "total_cost_cu"
        ]
    )
    nomod_1to1 = float(
        df_sens[(df_sens["system_id"] == "no_moderation") & (df_sens["fp_fn_ratio"] == 1.0)].iloc[0]["total_cost_cu"]
    )
    rand_1to1 = float(
        df_sens[(df_sens["system_id"] == "random_manual_15pct") & (df_sens["fp_fn_ratio"] == 1.0)].iloc[0][
            "total_cost_cu"
        ]
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Nhận định nghiệp vụ & Hàm ý ra quyết định (`C7 §8`)",
            "",
            f"1. **Vượt trội hoàn toàn so với hiện trạng quy tắc đơn giản (`Task 14 rule_val`):** Tại mốc `10%` review xấu (`C_FP:C_FN = 2:1`), quy tắc đơn giản tố oan tới **`{r_rule10['auth_fp_total']:.0f}` khách thật** (`FPR = {r_rule10['effective_fpr']*100:.2f}%`, chi phí `{r_rule10['total_cost_cu']:,.1f} CU`), trong khi kiểm duyệt thủ công ngẫu nhiên `15%` tốn **`{r_rand10['moderation_hours']:.1f}` giờ công / 10k review** (`1.500` ca) nhưng bỏ sót tới `{(1 - r_rand10['bad_catch_rate'])*100:.1f}%` review xấu.",
            f"2. **Tác động trực tiếp của hàng đợi vùng xám (`A6`) trên `T41_pipeline_v1_final`:** Kích hoạt vùng xám `±0,05` chỉ cần **`{r_t41g_10['moderation_hours']:.1f}` giờ kiểm duyệt** (`{r_t41g_10['queue_size']:.0f}` ca = `{r_t41g_10['queue_rate']*100:.1f}%` lô, nằm xa dưới trần `KPI-04 <= 20%`), nhưng cắt giảm số khách bị tố oan từ **`{r_t41a_10['auth_fp_total']:.0f}` xuống `{r_t41g_10['auth_fp_total']:.0f}` ca** (`FPR` hiệu dụng giảm từ `{r_t41a_10['effective_fpr']*100:.2f}%` còn `{r_t41g_10['effective_fpr']*100:.2f}%`), tiết kiệm **`{r_t41a_10['total_cost_cu'] - r_t41g_10['total_cost_cu']:,.1f} CU`** so với chặn tự động thuần (`{r_t41g_10['total_cost_cu']:,.1f}` vs `{r_t41a_10['total_cost_cu']:,.1f} CU`) và thấp hơn cả Baseline `T13+T14` (`{r_b14_10['total_cost_cu']:,.1f} CU`).",
            f"3. **Giá trị kinh tế của việc nâng cấp Tầng 2 lên `Qwen2.5-3B + rsLoRA` (`Task 40`):** Ghép giải tích `T1 DeBERTa-CE + T2 Qwen2.5-3B Ensemble @ 0,530` đạt đồng thời tỷ lệ bắt xấu **`{r_sota_10['bad_catch_rate']*100:.1f}%`** (`{r_sota_10['bad_caught_total']:.0f}/1.000` ca) và giảm tố oan xuống **`{r_sota_10['auth_fp_total']:.0f}` ca** (`FPR = {r_sota_10['effective_fpr']*100:.2f}% <= 10%`), đạt **chi phí thấp nhất trong nhóm các hệ thống kiểm duyệt tự động** (`{r_sota_10['total_cost_cu']:,.1f} CU` ở `2:1`, giảm **`{(1 - r_sota_10['total_cost_cu']/r_rule10['total_cost_cu'])*100:.1f}%`** so với quy tắc `T14` và giảm **`{(1 - r_sota_10['total_cost_cu']/r_t41a_10['total_cost_cu'])*100:.1f}%`** so với `T41 Auto`). Tại mức chi phí đối xứng `1:1`, `SOTA CE + Qwen2.5-3B` đạt **`{sota_1to1:,.1f} CU`** — **rẻ hơn cả Không kiểm duyệt (`{nomod_1to1:,.1f} CU`) lẫn Ngẫu nhiên 15% (`{rand_1to1:,.1f} CU`)**.",
            "4. **Điểm hoà vốn kinh tế & khuyến nghị vận hành thực tế (`5%` xấu hoặc `C_FP / C_FN >= 2:1`):** Do lớp Khách thật chiếm đa số áp đảo (`9.000` vs `1.000` ca ở mốc `10%`), khi phạt tố oan gấp đôi bỏ sót (`C_FP:C_FN = 2:1`), ngưỡng hoà vốn toán học để *chặn tự động cứng* rẻ hơn *Không kiểm duyệt* đòi hỏi `FPR < (p_xấu / p_thật) × (Recall × C_FN / C_FP) ≈ 5,3%`. Vì vậy, ở chế độ vận hành thực tế (`C_FP:C_FN >= 2:1` hoặc tỷ lệ xấu thấp `5%`), **không nên chặn cứng tự động toàn bộ ca dự đoán Giả ở `FPR ~ 10–16%`**, mà cần triển khai **hành động mềm + hàng đợi vùng xám (`C_review = 1 CU << C_FP = 20 CU`)**: chỉ chặn cứng các ca xác suất cực cao (`FPR <= 3–5%`) và chuyển ca trung bình-cao cho kiểm duyệt viên / gắn cờ hạ thứ hạng.",
            "5. **Kế hoạch cập nhật ở Tuần T6 (sau Task `51`):** Toàn bộ bảng trên hiện dựa trên tập `val` (`v1_opspam`). Khi mở `test` đúng 1 lần ở Task `51` (`06_Results/so_lieu_chot.json`), sẽ thay thế số `val` bằng số `test` chính thức trên cùng kịch bản giả định.",
            "",
            "![Phân tích chi phí và độ nhạy nghiệp vụ Task 47](id47_outputs/t47_business_value_cost_analysis.png)",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    # 5) Link Task 47 cleanly inside 06_Results/b7_danh_gia/README.md (idempotent replace)
    if HUB_README_PATH.exists():
        hub_txt = HUB_README_PATH.read_text(encoding="utf-8")
        t47_marker = "## 3. Quy đổi Giá trị Nghiệp vụ (Task [47])"
        t47_block = (
            f"{t47_marker}\n\n"
            + "- **Báo cáo đầy đủ:** [ID_47_gia_tri_nghiep_vu_v1.md](ID_47_gia_tri_nghiep_vu_v1.md) (`id47_outputs/`).\n"
            + f"- **Tóm tắt tại mốc `10%` review xấu / `10.000` review (`C_FP:C_FN = 2:1`):** `T41 + Vùng xám` giảm tố oan từ `{r_t41a_10['auth_fp_total']:.0f}` xuống `{r_t41g_10['auth_fp_total']:.0f}` ca (cần `{r_t41g_10['moderation_hours']:.1f}h` kiểm duyệt), còn ghép giải tích `DeBERTa-CE + Qwen2.5-3B Ensemble` đạt chi phí thấp nhất nhóm kiểm duyệt tự động (`{r_sota_10['total_cost_cu']:,.1f} CU` ở `2:1`; `{sota_1to1:,.1f} CU` ở `1:1` — rẻ hơn Không kiểm duyệt `{nomod_1to1:,.1f} CU`; `FPR = {r_sota_10['effective_fpr']*100:.2f}% <= 10%`, bắt `{r_sota_10['bad_catch_rate']*100:.1f}%` review xấu).\n"
        )
        if t47_marker in hub_txt:
            hub_txt = hub_txt[: hub_txt.index(t47_marker)].rstrip() + "\n\n" + t47_block
        else:
            hub_txt = hub_txt.rstrip() + "\n\n---\n\n" + t47_block
        HUB_README_PATH.write_text(hub_txt, encoding="utf-8")

    logger.info("Completed Task 47 business-value analysis -> %s", REPORT_PATH)


if __name__ == "__main__":
    main()
