"""Task 10 — dựng bộ dữ liệu hợp nhất S1 + S2 và audit rò lối tắt.

Chạy từ thư mục gốc DoAnFinal:

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/00_build_dataset.py            # v1-opspam (mặc định, đổi dữ liệu T2)
                                    # -> 04_Data/interim/dataset_t10_opspam.parquet, 06_Results/b3_eda/v1_opspam/
    python 03_SourceCode/scripts/00_build_dataset.py --data-version v0   # bản S1 Hollenbeck cũ (đầu ra bên dưới)
    python 03_SourceCode/scripts/00_build_dataset.py --strict-real   # biến thể lớp Thật chặt
                                    # -> *_strict_real.parquet, b3_eda/bien_the_strict_real/

Đầu ra:
- 04_Data/interim/dataset_t10.parquet       (không commit; task 11 đọc để chia tập)
- 06_Results/b3_eda/log_invalid.csv, log_conflict.csv, log_duplicates.csv, near_pairs.csv, s_leak.csv, build_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, seed  # noqa: E402
from src.data.build import build_dataset  # noqa: E402
from src.data.build_deception import build_deception  # noqa: E402
from src.data.build_v1 import build_dataset_v1  # noqa: E402
from src.data.leak import leak_features_v1, s_leak_table  # noqa: E402
from src.data.raw import sha256_file  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.paths import INTERIM_DATA, RESULTS, ROOT  # noqa: E402

OUT_DATA = INTERIM_DATA / "dataset_t10.parquet"
OUT_RESULTS = RESULTS / "b3_eda"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--strict-real", action="store_true", default=None,
                    help="lớp Thật loại thêm sản phẩm fake_review_product=True")
    ap.add_argument("--no-leak", action="store_true", help="bỏ qua audit s_leak")
    ap.add_argument("--data-version", choices=["v1", "v0", "deception"], default="v1",
                    help="v1 = OpSpam + S2 (mặc định); deception = S1b Li 2014 (file riêng); v0 = S1 Hollenbeck + S2 (bản cũ)")
    args = ap.parse_args(argv)

    log = get_logger("build_dataset").info
    cfg = load_config("data")
    if args.data_version == "deception":
        return main_deception(cfg, log)
    if args.data_version == "v1":
        return main_v1(cfg, args, log)
    res = build_dataset(cfg, strict_real=args.strict_real, log=log)

    # Biến thể khác cấu hình (vd. --strict-real) ghi ra chỗ riêng, không đè bản chính.
    variant = res.summary["strict_real"] != bool(cfg["s1_label"]["strict_real"])
    out_data = OUT_DATA.with_name("dataset_t10_strict_real.parquet") if variant else OUT_DATA
    out_res = OUT_RESULTS / "bien_the_strict_real" if variant else OUT_RESULTS
    INTERIM_DATA.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)
    res.data.to_parquet(out_data, index=False)
    res.duplicates.to_csv(out_res / "log_duplicates.csv", index=False, encoding="utf-8")
    res.near_pairs.to_csv(out_res / "near_pairs.csv", index=False, encoding="utf-8")
    res.invalid.to_csv(out_res / "log_invalid.csv", index=False, encoding="utf-8")
    res.conflicts.to_csv(out_res / "log_conflict.csv", index=False, encoding="utf-8")

    summary = res.summary
    summary["output"] = {"file": out_data.relative_to(out_data.parents[2]).as_posix(),
                         "sha256": sha256_file(out_data)}
    log(f"[out] {summary['output']}")

    if not args.no_leak:
        s_leak = s_leak_table(res.data, folds=cfg["leak_audit"]["folds"], seed=seed())
        s_leak.to_csv(out_res / "s_leak.csv", index=False, encoding="utf-8")
        top = s_leak[s_leak["muc_rui_ro"] != "thap"][["dich", "dac_diem", "auc"]]
        log("[s_leak] đặc điểm AUC >= 0.65:\n" + top.to_string(index=False))

    with open(out_res / "build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main_v1(cfg: dict, args, log) -> dict:
    """v1-opspam: ghi ra tên mới, không đè artifact v0 (CONTRIBUTION, quy tắc đổi bộ dữ liệu 6)."""
    vc = cfg["v1_opspam"]
    out_data, out_res = ROOT / vc["output"], ROOT / vc["results_dir"]
    res = build_dataset_v1(cfg, log=log)
    out_data.parent.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)
    res.data.to_parquet(out_data, index=False)
    res.duplicates.to_csv(out_res / "log_duplicates.csv", index=False, encoding="utf-8")
    res.near_pairs.to_csv(out_res / "near_pairs.csv", index=False, encoding="utf-8")
    res.invalid.to_csv(out_res / "log_invalid.csv", index=False, encoding="utf-8")
    res.conflicts.to_csv(out_res / "log_conflict.csv", index=False, encoding="utf-8")
    summary = res.summary
    summary["output"] = {"file": vc["output"], "sha256": sha256_file(out_data)}
    log(f"[out] {summary['output']}")
    if not args.no_leak:
        s_leak = s_leak_table(res.data, folds=cfg["leak_audit"]["folds"], seed=seed(),
                              features=leak_features_v1)
        s_leak.to_csv(out_res / "s_leak.csv", index=False, encoding="utf-8")
        top = s_leak[s_leak["muc_rui_ro"] != "thap"][["dich", "dac_diem", "auc"]]
        log("[s_leak] đặc điểm AUC >= 0.65:\n" + top.to_string(index=False))
    with open(out_res / "build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary



def main_deception(cfg: dict, log) -> dict:
    """S1b Deception: file riêng, không gộp với v1-opspam. Không chạy s_leak (một nguồn, một lớp người viết)."""
    vc = cfg["v1_deception"]
    out_data, out_res = ROOT / vc["output"], ROOT / vc["results_dir"]
    res = build_deception(cfg, log=log)
    out_data.parent.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)
    res.data.to_parquet(out_data, index=False)
    res.duplicates.to_csv(out_res / "log_duplicates.csv", index=False, encoding="utf-8")
    res.near_pairs.to_csv(out_res / "near_pairs.csv", index=False, encoding="utf-8")
    res.invalid.to_csv(out_res / "log_invalid.csv", index=False, encoding="utf-8")
    res.conflicts.to_csv(out_res / "log_conflict.csv", index=False, encoding="utf-8")
    summary = res.summary
    summary["output"] = {"file": vc["output"], "sha256": sha256_file(out_data)}
    log(f"[out] {summary['output']}")
    with open(out_res / "build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    main()
