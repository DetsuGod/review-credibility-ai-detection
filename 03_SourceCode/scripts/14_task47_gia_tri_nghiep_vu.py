"""Task 47 (v1 — T6 Official TEST Update) — Business Value Conversion on per-10,000-review scale.

Usage (from repository root):
    py 03_SourceCode/scripts/14_task47_gia_tri_nghiep_vu.py

Completes Task 47 Step 3 (T6): replaces pre-T6 `val` rates with official 1-shot `TEST` results
from `06_Results/so_lieu_chot.json` and `06_Results/test_predictions/sys-*_3class_test.parquet`
(never re-opens raw `test.parquet`), comparing `SYS-01..SYS-05` (Primary `SYS-05: C5-M2_cal`,
auto & grey-zone `±0.05`) against No Moderation, Random 15%, and Task 14 single-feature rule
(replaces retired `VP=N`) across 3 prevalence scenarios (5%, 10%, 15%) and C_FP/C_FN ratios (1:1..5:1).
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
from src.paths import RESULTS  # noqa: E402

OUT_DIR = RESULTS / "b7_danh_gia" / "id47_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = RESULTS / "b7_danh_gia" / "ID_47_gia_tri_nghiep_vu_v1.md"
HUB_README_PATH = RESULTS / "b7_danh_gia" / "README.md"
TEST_PREDS_DIR = RESULTS / "test_predictions"
SO_LIEU_CHOT_PATH = RESULTS / "so_lieu_chot.json"

logger = get_logger("task47_t6_test")

# --------------------------------------------------------------------------- Explicit Business Assumptions
BATCH_N = 10_000
PREVALENCE_SCENARIOS = [0.05, 0.10, 0.15]  # 5%, 10%, 15% total bad reviews (Human_Fake + AI_Generated)
SHARE_FAKE_IN_BAD = 0.70  # Within bad reviews: 70% Human_Fake, 30% AI_Generated
SHARE_AI_IN_BAD = 0.30

MINUTES_PER_REVIEW = 1.5  # Human moderator average inspection time (40 reviews/hour)
HUMAN_QUEUE_ACCURACY = 0.90  # Human moderator resolves 90% of grey-zone cases accurately

# Cost matrix in standardized Cost Units (CU) aligned with C4 §8.2 (1-10-100 logic):
C_REVIEW = 1.0  # Manual review cost per queued item
C_FN_BASE = 10.0  # Missed fake/AI review published on platform
C_FP_BASE = 20.0  # Authentic customer falsely blocked/accused (C_FP : C_FN = 2 : 1)
SENSITIVITY_FP_RATIOS = [1.0, 2.0, 3.0, 5.0]


@dataclass(frozen=True)
class SystemRates:
    """Conditional decision probabilities per true class (measured on official `TEST` predictions)."""

    system_id: str
    label: str
    short_label: str
    source_note: str
    auth_block: float
    auth_queue: float
    fake_block: float
    fake_queue: float
    ai_block: float
    ai_queue: float


def _rates_from_3c_parquet(parquet_path: Path, use_gray_zone: bool) -> tuple[float, float, float, float, float, float]:
    df = pd.read_parquet(parquet_path)

    def _cls(lbl: str) -> tuple[float, float]:
        sub = df[df["y_true"] == lbl]
        if use_gray_zone:
            blk = float(sub["action_code"].isin(["block_ai", "block_fake"]).mean())
            q = float((sub["action_code"] == "queue").mean())
            return blk, q
        blk = float(sub["y_pred"].isin(["AI_Generated", "Human_Fake"]).mean())
        return blk, 0.0

    ab, aq = _cls("Human_Authentic")
    fb, fq = _cls("Human_Fake")
    aib, aiq = _cls("AI_Generated")
    return ab, aq, fb, fq, aib, aiq


def load_system_rates_from_official_test() -> list[SystemRates]:
    """Load official 1-shot TEST per-class rates from `06_Results/test_predictions/` + Task 14 rule benchmark."""
    if not SO_LIEU_CHOT_PATH.exists():
        raise FileNotFoundError(f"Missing official Task 51 output: {SO_LIEU_CHOT_PATH}")
    t14 = json.loads((RESULTS / "b6_mo_hinh/id14_outputs/tier2_baseline_v1_summary.json").read_text(encoding="utf-8"))
    t14_rule_rec = float(t14["v1_opspam"]["models"]["rule_val"]["Recall"])
    t14_rule_fpr = float(t14["v1_opspam"]["models"]["rule_val"]["FPR_to_oan"])

    specs = [
        ("sys01_baseline_lr", "3. SYS-01 Baseline 2 tầng (LR + LR, TEST)", "SYS-01 LR", "sys-01_3class_test.parquet", False, "Task 51 TEST (N=3.342)"),
        ("sys02_t41_auto", "4. SYS-02 Pipeline nhẹ T41 (CE + HybridSVC, Auto, TEST)", "SYS-02 T41 Auto", "sys-02_3class_test.parquet", False, "Task 51 TEST (N=3.342)"),
        ("sys02_t41_grayzone", "5. SYS-02 Pipeline nhẹ T41 + Vùng xám (±0.05, TEST)", "SYS-02 + Vùng xám", "sys-02_3class_test.parquet", True, "Task 51 TEST + A6 (N=3.342)"),
        ("sys03_c5_m0", "6. SYS-03 C5(M0 @0.530 — SOTA Cơ bản, TEST)", "SYS-03 C5(M0)", "sys-03_toof_3class_test.parquet", False, "Task 51 TEST (N=3.342)"),
        ("sys04_c5_m1", "7. SYS-04 C5(M1 @0.50 — Hướng 2 Gated+CE, TEST)", "SYS-04 C5(M1)", "sys-04_3class_test.parquet", False, "Task 51 TEST (N=3.342)"),
        ("sys05_c5_m2_cal_auto", "8. SYS-05 [PRIMARY] C5(M2_cal @0.550, Auto, TEST)", "SYS-05 M2_cal", "sys-05_3class_test.parquet", False, "Task 51 PRIMARY TEST (N=3.342)"),
        ("sys05_c5_m2_cal_grayzone", "9. SYS-05 [PRIMARY] C5(M2_cal) + Vùng xám (±0.05, TEST)", "SYS-05 + Vùng xám", "sys-05_3class_test.parquet", True, "Task 51 PRIMARY TEST + A6 (N=3.342)"),
    ]

    systems: list[SystemRates] = [
        SystemRates(
            system_id="no_moderation",
            label="0. Không kiểm duyệt (Đăng 100%)",
            short_label="Không kiểm duyệt",
            source_note="Mốc không can thiệp",
            auth_block=0.0, auth_queue=0.0, fake_block=0.0, fake_queue=0.0, ai_block=0.0, ai_queue=0.0,
        ),
        SystemRates(
            system_id="random_manual_15pct",
            label="1. Kiểm duyệt thủ công ngẫu nhiên (15% lô)",
            short_label="Ngẫu nhiên 15%",
            source_note="Hiện trạng lấy mẫu ngẫu nhiên q=15% (KPI-04 <= 20%)",
            auth_block=0.0, auth_queue=0.15, fake_block=0.0, fake_queue=0.15, ai_block=0.0, ai_queue=0.15,
        ),
        SystemRates(
            system_id="t14_rule_baseline",
            label="2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N)",
            short_label="Quy tắc T14",
            source_note="Mốc quy tắc lịch sử Task 14 `rule_val` (FPR=45.28%, Recall=62.50%)",
            auth_block=t14_rule_fpr, auth_queue=0.0, fake_block=t14_rule_rec, fake_queue=0.0, ai_block=t14_rule_rec, ai_queue=0.0,
        ),
    ]

    for sid, lbl, slbl, fname, use_gz, note in specs:
        ab, aq, fb, fq, aib, aiq = _rates_from_3c_parquet(TEST_PREDS_DIR / fname, use_gray_zone=use_gz)
        systems.append(
            SystemRates(
                system_id=sid,
                label=lbl,
                short_label=slbl,
                source_note=note,
                auth_block=ab, auth_queue=aq,
                fake_block=fb, fake_queue=fq,
                ai_block=aib, ai_queue=aiq,
            )
        )
    return systems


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

    q_auth = n_auth * sys_rates.auth_queue
    q_fake = n_fake * sys_rates.fake_queue
    q_ai = n_ai * sys_rates.ai_queue
    queue_size = q_auth + q_fake + q_ai

    fake_caught_total = n_fake * sys_rates.fake_block + q_fake * human_queue_acc
    ai_caught_total = n_ai * sys_rates.ai_block + q_ai * human_queue_acc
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


def _plot_business_value(systems: list[SystemRates], df_main: pd.DataFrame, df_sens: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=160)

    short_map = {s.system_id: s.short_label for s in systems}
    order_ids = [s.system_id for s in systems]
    sub10 = df_main[df_main["prevalence_bad"] == 0.10].copy()
    sub10["ord"] = sub10["system_id"].map({k: i for i, k in enumerate(order_ids)})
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
    ax1.axvline(10_000.0, color="#0F172A", linestyle=":", linewidth=1.3, label="Mốc Không kiểm duyệt (10.000 CU)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([short_map[s] for s in sub10["system_id"]], fontsize=8.3)
    ax1.set_xlabel("Tổng chi phí nghiệp vụ / 10.000 review (CU — thấp hơn là tốt hơn)")
    ax1.set_title("A. Cơ cấu chi phí trên TEST (10% Giả/AI, C_FP : C_FN = 2 : 1)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.8)

    palette = {
        "no_moderation": "#64748B",
        "random_manual_15pct": "#8B5CF6",
        "sys01_baseline_lr": "#F59E0B",
        "sys02_t41_auto": "#EF4444",
        "sys03_c5_m0": "#06B6D4",
        "sys04_c5_m1": "#2563EB",
        "sys05_c5_m2_cal_auto": "#10B981",
    }
    for sid, col in palette.items():
        s = df_sens[df_sens["system_id"] == sid].sort_values("fp_fn_ratio")
        lw = 2.8 if sid == "sys05_c5_m2_cal_auto" else 1.8
        ax2.plot(s["fp_fn_ratio"], s["total_cost_cu"], marker="o", linewidth=lw, color=col, label=short_map[sid])
    ax2.set_xlabel("Tỷ số chi phí tố oan / bỏ sót (C_FP / C_FN)")
    ax2.set_ylabel("Tổng chi phí / 10.000 review (CU)")
    ax2.set_title("B. Độ nhạy tổng chi phí theo C_FP / C_FN trên TEST (10% xấu)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "t47_business_value_cost_analysis.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    systems = load_system_rates_from_official_test()

    main_rows = [simulate_business_value(s, prevalence_bad=prev) for prev in PREVALENCE_SCENARIOS for s in systems]
    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(OUT_DIR / "t47_business_value_10k_scenarios.csv", index=False, encoding="utf-8")

    sens_rows = []
    for ratio in SENSITIVITY_FP_RATIOS:
        for s in systems:
            rec = simulate_business_value(s, prevalence_bad=0.10, c_fn=C_FN_BASE, c_fp=C_FN_BASE * ratio)
            rec["fp_fn_ratio"] = ratio
            sens_rows.append(rec)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "t47_cost_sensitivity_ratios.csv", index=False, encoding="utf-8")

    so_lieu = json.loads(SO_LIEU_CHOT_PATH.read_text(encoding="utf-8"))
    summary = {
        "task": 47,
        "stage": "T6_official_test_updated_after_Task51",
        "eval_source": "06_Results/so_lieu_chot.json + 06_Results/test_predictions/ (Task 51, 1-shot official test)",
        "pre_registration_sha256_lf": so_lieu["meta"]["pre_registration_sha256_lf"],
        "assumptions": {
            "batch_n": BATCH_N,
            "prevalence_scenarios": PREVALENCE_SCENARIOS,
            "share_fake_in_bad": SHARE_FAKE_IN_BAD,
            "share_ai_in_bad": SHARE_AI_IN_BAD,
            "minutes_per_review": MINUTES_PER_REVIEW,
            "human_queue_accuracy": HUMAN_QUEUE_ACCURACY,
            "cost_units": {"C_review": C_REVIEW, "C_FN_base": C_FN_BASE, "C_FP_base": C_FP_BASE},
            "retired_rule": "Bo quy tac VP=N theo chot Doi du lieu T2 06/12/2026; dung baseline Task 14 + 5 he thong TEST SYS-01..05",
        },
        "system_rates": [s.__dict__ for s in systems],
    }
    (OUT_DIR / "t47_business_value_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    _plot_business_value(systems, df_main, df_sens)

    today_str = date.today().strftime("%d/%m/%Y")
    df05 = df_main[df_main["prevalence_bad"] == 0.05]
    df10 = df_main[df_main["prevalence_bad"] == 0.10]
    df15 = df_main[df_main["prevalence_bad"] == 0.15]

    def _by_id(df: pd.DataFrame, sid: str) -> pd.Series:
        return df[df["system_id"] == sid].iloc[0]

    r_nomod10 = _by_id(df10, "no_moderation")
    r_rand10 = _by_id(df10, "random_manual_15pct")
    r_rule10 = _by_id(df10, "t14_rule_baseline")
    r_s02a_10 = _by_id(df10, "sys02_t41_auto")
    r_s02g_10 = _by_id(df10, "sys02_t41_grayzone")
    r_s03_10 = _by_id(df10, "sys03_c5_m0")
    r_s05a_10 = _by_id(df10, "sys05_c5_m2_cal_auto")
    r_s05g_10 = _by_id(df10, "sys05_c5_m2_cal_grayzone")
    r_s05a_15 = _by_id(df15, "sys05_c5_m2_cal_auto")
    r_nomod15 = _by_id(df15, "no_moderation")

    s05_1to1 = float(df_sens[(df_sens["system_id"] == "sys05_c5_m2_cal_auto") & (df_sens["fp_fn_ratio"] == 1.0)].iloc[0]["total_cost_cu"])
    nomod_1to1 = float(df_sens[(df_sens["system_id"] == "no_moderation") & (df_sens["fp_fn_ratio"] == 1.0)].iloc[0]["total_cost_cu"])

    lines = [
        "# Báo cáo Task [47] — Quy đổi Giá trị Nghiệp vụ trên `TEST` Chính thức (`v1_opspam`, quy mô 10.000 review)",
        "",
        f"> **Cập nhật Bước 3 (Tuần T6):** {today_str} | **Người phụ trách:** Lâm | **Nguồn số liệu:** Số `TEST` chính thức 1 lần từ **`06_Results/so_lieu_chot.json`** & `06_Results/test_predictions/` (Task `51`; giữ mốc quy tắc lịch sử Task `14` thay `VP = N`).",
        "",
        "---",
        "",
        "## 1. Các giả định nghiệp vụ & chi phí (theo chốt `06/12/2026` & `C4 §8.2`)",
        "",
        "Do bộ OpSpam có tỷ lệ nhãn Giả/Thật cân bằng `50%/50%` khác thực tế vận hành sàn thương mại điện tử / du lịch, bài toán áp dụng xác suất có điều kiện từ kết quả `TEST` chính thức sang **3 kịch bản tỷ lệ review xấu thực tế** trên mỗi **`N = 10.000` review mới**:",
        "",
        "- **Tỷ lệ review xấu giả định (`Human_Fake + AI_Generated`):** **`5%`** (`500` ca), **`10%`** (`1.000` ca — mốc phân tích chính), và **`15%`** (`1.500` ca — đợt tấn công), với tỷ trọng **`70%` Người viết giả + `30%` AI tạo sinh**.",
        "- **Bỏ quy tắc `VP = N`** theo quyết định Đổi dữ liệu T2 (`06/12/2026`); dùng **quy tắc 1 đặc trưng Task 14 (`rule_val`)**, **kiểm duyệt ngẫu nhiên (`15%` lô)** và **5 hệ thống `TEST` chính thức `SYS-01..SYS-05`** làm đối chứng.",
        "- **Thời gian kiểm duyệt thủ công (giả định):** **`1,5` phút / review** (`40` review/giờ); độ chính xác của kiểm duyệt viên vùng xám giả định **`90%`**.",
        "- **Ma trận chi phí chuẩn hoá theo `C4 §8.2` (`1-10-100`, đơn vị `CU` — Cost Unit; ví dụ `1 CU ≈ $0,50`):** `C_review = 1 CU`, `C_FN = 10 CU` (lọt Giả/AI), `C_FP = 20 CU` (tố oan khách thật — tỷ số chuẩn `C_FP : C_FN = 2 : 1`).",
        "",
        "---",
        "",
        "## 2. Bảng quy đổi trên mỗi `10.000` review tại kịch bản chuẩn (`10%` xấu = `700` Giả + `300` AI; `9.000` Thật)",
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
        vals = {
            ratio: float(df_sens[(df_sens["system_id"] == s.system_id) & (df_sens["fp_fn_ratio"] == ratio)].iloc[0]["total_cost_cu"])
            for ratio in SENSITIVITY_FP_RATIOS
        }
        lines.append(
            f"| {s.label} | `{vals[1.0]:,.1f}` | **`{vals[2.0]:,.1f}`** | `{vals[3.0]:,.1f}` | `{vals[5.0]:,.1f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Nhận định nghiệp vụ & Hàm ý ra quyết định từ số `TEST` chính thức (`C7 §8`)",
            "",
            f"1. **Đột phá kinh tế của Hệ thống Chính thức `SYS-05 [PRIMARY]: C5(M2_cal)` trên `TEST`:** Với `FPR` chỉ **`{r_s05a_10['effective_fpr']*100:.2f}%`** (`{r_s05a_10['auth_fp_total']:.0f}/9.000` khách thật) và tỷ lệ bắt xấu **`{r_s05a_10['bad_catch_rate']*100:.1f}%`** (`{r_s05a_10['bad_caught_total']:.0f}/1.000` ca), **`SYS-05` đạt tổng chi phí `{r_s05a_10['total_cost_cu']:,.1f} CU` — RẺ HƠN CẢ KHÔNG KIỂM DUYỆT (`{r_nomod10['total_cost_cu']:,.1f} CU`) NGAY TẠI TỶ SỐ PHẠT TỐ OAN GẤP ĐÔI (`C_FP:C_FN = 2:1`)!** Đây là **hệ thống duy nhất trong cả 5 hệ thống `SYS-01..SYS-05`** vượt qua điểm hoà vốn `FPR < 5,3%` ở tỷ số `2:1` (giảm **`{(1 - r_s05a_10['total_cost_cu']/r_rule10['total_cost_cu'])*100:.1f}%`** so với quy tắc `T14`, giảm **`{(1 - r_s05a_10['total_cost_cu']/r_s02a_10['total_cost_cu'])*100:.1f}%`** so với `SYS-02 T41`, và tiết kiệm **`{r_s03_10['total_cost_cu'] - r_s05a_10['total_cost_cu']:,.1f} CU`** so với SOTA Cơ bản `SYS-03 M0`).",
            f"2. **Tại mức chi phí đối xứng `1:1` (`C_FP = C_FN = 10 CU`):** `SYS-05` chỉ tốn **`{s05_1to1:,.1f} CU`** — giảm gần một nửa (`{(1 - s05_1to1/nomod_1to1)*100:.1f}%`) so với Không kiểm duyệt (`{nomod_1to1:,.1f} CU`), trong khi kiểm duyệt ngẫu nhiên `15%` tốn **`{r_rand10['moderation_hours']:.1f}h`** mà bỏ sót tới **`{(1 - r_rand10['bad_catch_rate'])*100:.1f}%`** review xấu.",
            f"3. **Hiệu quả hàng đợi vùng xám (`A6`, `±0,05`):** Trên `SYS-02 (T41)`, bật vùng xám giảm khách bị tố oan từ **`{r_s02a_10['auth_fp_total']:.0f}` → `{r_s02g_10['auth_fp_total']:.0f}` ca** (tiết kiệm **`{r_s02a_10['total_cost_cu'] - r_s02g_10['total_cost_cu']:,.1f} CU`** với `{r_s02g_10['moderation_hours']:.1f}h` duyệt). Trên `SYS-05`, nhờ xác suất đã hiệu chuẩn rất sắc nét (`ECE = 0,0046`), vùng xám `±0,05` cực gọn (`{r_s05g_10['queue_size']:.0f}` ca = `{r_s05g_10['queue_rate']*100:.1f}%`, chỉ `{r_s05g_10['moderation_hours']:.1f}h` kiểm duyệt) vẫn giữ tổng chi phí **`{r_s05g_10['total_cost_cu']:,.1f} CU < 10.000 CU`**.",
            f"4. **Khuyến nghị vận hành theo ngữ cảnh (`5%` xấu hoặc `C_FP/C_FN >= 3:1`):** Tại đợt tấn công `15%` review xấu, `SYS-05` tiết kiệm tới **`{r_nomod15['total_cost_cu'] - r_s05a_15['total_cost_cu']:,.1f} CU`** so với Không kiểm duyệt (`{r_s05a_15['total_cost_cu']:,.1f}` vs `{r_nomod15['total_cost_cu']:,.1f} CU`). Ngược lại, khi tỷ lệ xấu thấp (`5%`) hoặc sàn phạt tố oan rất nặng (`>= 3:1`), nên mở rộng vùng xám (`±0,10` theo khuyến nghị Task 45) và dùng hành động mềm (gắn cờ / hạ thứ hạng chờ kiểm duyệt) thay vì chặn cứng tự động.",
            "",
            "![Phân tích chi phí và độ nhạy nghiệp vụ Task 47 (TEST chính thức)](id47_outputs/t47_business_value_cost_analysis.png)",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    # Sync 06_Results/b7_danh_gia/README.md with Task 47 (TEST), Task 51, and Task 52
    if HUB_README_PATH.exists():
        hub_txt = HUB_README_PATH.read_text(encoding="utf-8")
        t47_marker = "## 3. Quy đổi Giá trị Nghiệp vụ (Task [47])"
        tail_block = (
            f"{t47_marker}\n\n"
            + "- **Báo cáo đầy đủ (đã cập nhật số `TEST` chính thức Bước 3 T6):** [ID_47_gia_tri_nghiep_vu_v1.md](ID_47_gia_tri_nghiep_vu_v1.md) (`id47_outputs/`).\n"
            + f"- **Tóm tắt tại mốc `10%` xấu / `10.000` review (`C_FP:C_FN = 2:1`):** Hệ thống chính thức **`SYS-05: C5(M2_cal)`** đạt **`{r_s05a_10['total_cost_cu']:,.1f} CU`** (bắt `{r_s05a_10['bad_catch_rate']*100:.1f}%` xấu, `FPR = {r_s05a_10['effective_fpr']*100:.2f}%`) — **rẻ hơn cả Không kiểm duyệt (`10,000.0 CU`) ngay ở tỷ số `2:1`** và giảm `{(1 - r_s05a_10['total_cost_cu']/r_rule10['total_cost_cu'])*100:.1f}%` so với quy tắc `T14`.\n\n"
            + "---\n\n"
            + "## 4. Kết quả Mở `TEST` Chính thức 1 Lần (Task [51]) & Hoàn thiện Demo A5/A1–A9 (Task [52])\n\n"
            + "- **Task [51] — Chấm `TEST` chính thức:** [ID_51_ket_qua_test_chot_v1.md](ID_51_ket_qua_test_chot_v1.md) (`id51_outputs/`), nguồn duy nhất [so_lieu_chot.json](../so_lieu_chot.json), nhật ký [TEST_ACCESS_LOG.csv](../TEST_ACCESS_LOG.csv) (`1` lần mở duy nhất). Primary **`SYS-05: C5(M2_cal)`** đạt **`Macro-F1 = 0.92651`**, **`Recall_Giả = 93.75%`**, **`FPR = 5.06%`**, **`F1_AI = 0.9937`**, **`ECE = 0.0046`** (đạt đủ `KPI-01..04`).\n"
            + "- **Task [52] — Demo A5 (khớp 100%) & A1–A9:** [ID_52_demo_a5_va_checklist_a1_a9_v1.md](ID_52_demo_a5_va_checklist_a1_a9_v1.md) — tái tính khớp `54/54` độ đo & `13/13` SHA-256 (`0.21s`), đạt trọn bộ `A1–A9` (`≤ 3 phút`) sẵn sàng cho Task `56` & Task `59`.\n"
        )
        if t47_marker in hub_txt:
            hub_txt = hub_txt[: hub_txt.index(t47_marker)].rstrip() + "\n\n" + tail_block
        else:
            hub_txt = hub_txt.rstrip() + "\n\n---\n\n" + tail_block
        HUB_README_PATH.write_text(hub_txt, encoding="utf-8")

    logger.info("Completed Task 47 (T6 TEST update) -> %s", REPORT_PATH)


if __name__ == "__main__":
    main()
