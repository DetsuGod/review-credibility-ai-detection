"""Task 11 — chia tập 1 lần (70/15/15, nhóm theo sản phẩm / cụm, seed 317) và khoá hash.

Chạy từ thư mục gốc DoAnFinal (sau 00_build_dataset.py):

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/01_split_dataset.py                    # v1-opspam (mặc định)
    python 03_SourceCode/scripts/01_split_dataset.py --data-version v0  # bản S1 Hollenbeck cũ

v1 ghi vào 04_Data/processed/v1_opspam/ và 06_Results/b3_eda/v1_opspam/, không đè bản v0.

Đầu ra:
- 04_Data/processed/{train,val,test}.parquet   (không commit; bản khoá chia sẻ qua Drive)
- 04_Data/processed/HASHES.json                (hash file + hash nội dung + phiên bản thư viện)
- 04_Data/processed/row_hashes.csv.gz          (sổ hash từng dòng theo review_id)
- 06_Results/b3_eda/split_strata.csv, split_psi.csv, split_summary.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import pyarrow  # noqa: E402
import sklearn  # noqa: E402

from src.config import load_config, seed  # noqa: E402
from src.data.raw import sha256_file  # noqa: E402
from src.data.split import (SPLITS, HASHES_FILE, check_split, check_split_v1,  # noqa: E402
                            content_sha256, make_split, make_split_v1, psi_table, row_hashes, stratum, stratum_share)
from src.data.split_deception import (check_split_deception, deception_stratum,  # noqa: E402
                                      make_split_deception)
from src.logger import get_logger  # noqa: E402
from src.paths import PROCESSED_DATA, RESULTS, ROOT  # noqa: E402

OUT_RESULTS = RESULTS / "b3_eda"


def _write_locked(splits: dict, out_dir: Path, log, strat=None) -> tuple[dict, pd.DataFrame]:
    """Ghi 3 file parquet + sổ hash từng dòng; trả về mục HASHES cho từng tập."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries, ledgers = {}, []
    for name in SPLITS:
        part = splits[name]
        path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=False)
        rh = row_hashes(part)
        ledgers.append(pd.DataFrame({"review_id": rh.index, "split": name, "row_sha256_16": rh.str[:16].to_numpy()}))
        entries[name] = {"file": f"{name}.parquet", "file_sha256": sha256_file(path),
                         "content_sha256": content_sha256(part), "n_rows": len(part),
                         "n_groups": int(part["group_id"].nunique()),
                         "strata": {k: int(v) for k, v in (strat or stratum)(part).value_counts().sort_index().items()}}
        log(f"[out] {name}: {len(part)} dòng, sha256={entries[name]['file_sha256']}")
    ledger = pd.concat(ledgers).sort_values("review_id", kind="mergesort")
    ledger.to_csv(out_dir / "row_hashes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return entries, ledger


def _lib_versions() -> dict:
    return {"python": platform.python_version(), "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__, "scikit-learn": sklearn.__version__}


def main_v1(args) -> dict:
    log = get_logger("split_dataset_v1").info
    cfg = load_config("data")["split_v1"]
    s = seed()
    src = ROOT / cfg["input"]
    got = sha256_file(src)
    if got != cfg["input_sha256"]:
        raise SystemExit(
            f"[dừng] {cfg['input']} sha256={got} khác configs/data.yaml ({cfg['input_sha256']}). "
            "Lưu ý: nếu chạy lại 01_build_dataset trên phiên bản pandas/pyarrow khác lúc khóa "
            "(pandas==2.3.3, pyarrow==25.0.1), byte footer Parquet sẽ đổi dù nội dung dòng khớp; "
            "hãy dùng đúng bộ split đã khóa tải từ Drive theo 04_Data/processed/README.md."
        )
    df = pd.read_parquet(src)
    log(f"[input] {len(df)} dòng, sha256 khớp")
    # S2: split từ sổ hash v0 (không mở test.parquet), fold từ train.parquet v0.
    ledger_v0 = pd.read_csv(ROOT / cfg["s2_split_ledger"], usecols=["review_id", "split"])
    s2_split = ledger_v0.set_index("review_id")["split"]
    s2_fold = pd.read_parquet(ROOT / cfg["s2_fold_source"], columns=["review_id", "fold"]).set_index("review_id")["fold"]
    splits, meta = make_split_v1(df, s2_split, s2_fold, cfg, s)
    checks = check_split_v1(splits, n_input=len(df))
    log(f"[check] {json.dumps(checks, ensure_ascii=False)}")
    log(f"[meta] {json.dumps(meta, ensure_ascii=False)}")
    if not checks["ok"]:
        raise SystemExit("[dừng] kiểm tra sau khi chia không đạt, không ghi file.")

    out_dir = Path(args.out) if args.out else ROOT / cfg["out_dir"]
    entries, _ = _write_locked(splits, out_dir, log)
    hashes = {
        "task": 11, "nguoi_tao": "Lên", "data_version": "v1-opspam",
        "mo_ta": ("Split v1-opspam khoá 1 lần (phương án B, PR #38). Không chia lại; đọc qua "
                  "src.data.load_split(name, processed_dir='04_Data/processed/v1_opspam')."),
        "input": {"file": cfg["input"], "sha256": got, "n_rows": len(df)},
        "seed": s,
        "cach_chia": {"s1": ("fold Ott nguyên khối; rng(seed).permutation(fold Ott) -> phần tử đầu test, "
                             "thứ hai val, còn lại train; fold OOF: khách sạn train sắp theo tên, xáo rng(seed), "
                             f"cắt {cfg['s1_oof_sizes']}"),
                      "s2": "giữ split và fold v0 theo review_id", **meta},
        "splits": entries,
        "row_hashes": {"file": "row_hashes.csv.gz", "cot": "review_id, split, row_sha256_16"},
        "thu_vien": _lib_versions(),
    }
    with open(out_dir / HASHES_FILE, "w", encoding="utf-8") as f:
        json.dump(hashes, f, ensure_ascii=False, indent=2)
        f.write("\n")

    res_dir = ROOT / cfg["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    stratum_share(splits).to_csv(res_dir / "split_strata.csv", encoding="utf-8")
    s1 = {k: v[v["source"] == "S1"] for k, v in splits.items()}
    pd.concat({k: v.groupby(["entity", "polarity", "y_t2"]).size() for k, v in s1.items()}, names=["split"]) \
        .rename("n").reset_index().to_csv(res_dir / "split_s1_khach_san.csv", index=False, encoding="utf-8")
    summary = {"checks": checks, "meta": meta, "hashes": {k: v["file_sha256"] for k, v in entries.items()},
               "content": {k: v["content_sha256"] for k, v in entries.items()}}
    with open(res_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main_deception(args) -> dict:
    """Deception (S1b): OpSpam giữ tập v1-opspam, phần còn lại phân tầng lĩnh vực × nhãn."""
    log = get_logger("split_dataset_deception").info
    cfg = load_config("data")["split_deception"]
    s = seed()
    src = ROOT / cfg["input"]
    got = sha256_file(src)
    if got != cfg["input_sha256"]:
        raise SystemExit(
            f"[dừng] {cfg['input']} sha256={got} khác configs/data.yaml ({cfg['input_sha256']}). "
            "Lưu ý: nếu chạy lại 01_build_dataset trên phiên bản pandas/pyarrow khác lúc khóa "
            "(pandas==2.3.3, pyarrow==25.0.1), byte footer Parquet sẽ đổi dù nội dung dòng khớp; "
            "hãy dùng đúng bộ split đã khóa tải từ Drive theo 04_Data/processed/README.md."
        )
    df = pd.read_parquet(src)
    log(f"[input] {len(df)} dòng, sha256 khớp")
    # Tập của OpSpam lấy từ sổ hash v1-opspam (không mở test.parquet), fold từ train.parquet v1-opspam.
    op_split = pd.read_csv(ROOT / cfg["opspam_split_ledger"], usecols=["review_id", "split"]).set_index("review_id")["split"]
    op_fold = pd.read_parquet(ROOT / cfg["opspam_fold_source"], columns=["review_id", "fold"]).set_index("review_id")["fold"]
    splits, meta = make_split_deception(df, op_split, op_fold, cfg, s)
    checks = check_split_deception(splits, len(df), op_split)
    log(f"[check] {json.dumps(checks, ensure_ascii=False)}")
    if not checks["ok"]:
        raise SystemExit("[dừng] kiểm tra sau khi chia không đạt, không ghi file.")
    out_dir = Path(args.out) if args.out else ROOT / cfg["out_dir"]
    entries, _ = _write_locked(splits, out_dir, log, strat=deception_stratum)
    hashes = {
        "task": 11, "nguoi_tao": "Lên", "data_version": "v1-deception",
        "mo_ta": ("Split Deception khoá 1 lần. Đọc qua src.data.load_split(name, "
                  "processed_dir='04_Data/processed/v1_deception')."),
        "input": {"file": cfg["input"], "sha256": got, "n_rows": len(df)},
        "seed": s,
        "cach_chia": {"opspam": "giữ tập và fold OOF của v1-opspam theo opspam_review_id",
                      "con_lai": f"ngẫu nhiên phân tầng lĩnh vực × nhãn, tỉ lệ {cfg['ratios']}, fold OOF chia đều theo tầng",
                      **meta},
        "splits": entries,
        "row_hashes": {"file": "row_hashes.csv.gz", "cot": "review_id, split, row_sha256_16"},
        "thu_vien": _lib_versions(),
    }
    with open(out_dir / HASHES_FILE, "w", encoding="utf-8") as f:
        json.dump(hashes, f, ensure_ascii=False, indent=2)
        f.write(chr(10))
    res_dir = ROOT / cfg["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checks": checks, "meta": meta, "hashes": {k: v["file_sha256"] for k, v in entries.items()},
               "content": {k: v["content_sha256"] for k, v in entries.items()}}
    with open(res_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-version", choices=["v1", "v0", "deception"], default="v1")
    ap.add_argument("--out", default=None, help="thư mục ghi split (mặc định theo data-version)")
    args = ap.parse_args(argv)
    if args.data_version == "deception":
        return main_deception(args)
    if args.data_version == "v1":
        return main_v1(args)
    out_dir = Path(args.out) if args.out else PROCESSED_DATA

    log = get_logger("split_dataset").info
    cfg = load_config("data")["split"]
    s = seed()

    src = ROOT / cfg["input"]
    got = sha256_file(src)
    if got != cfg["input_sha256"]:
        raise SystemExit(f"[dừng] {cfg['input']} sha256={got} khác configs/data.yaml "
                         f"({cfg['input_sha256']}). Chạy lại 00_build_dataset.py đúng cấu hình.")
    df = pd.read_parquet(src)
    log(f"[input] {len(df)} dòng, {df['group_id'].nunique()} nhóm, sha256 khớp")

    splits = make_split(df, cfg, s)
    checks = check_split(splits, cfg, n_input=len(df))
    log(f"[check] {json.dumps(checks, ensure_ascii=False)}")
    if not checks["ok"]:
        raise SystemExit("[dừng] kiểm tra sau khi chia không đạt, không ghi file.")

    out_dir.mkdir(parents=True, exist_ok=True)
    entries, ledgers = {}, []
    for name in SPLITS:
        part = splits[name]
        path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=False)
        rh = row_hashes(part)
        ledgers.append(pd.DataFrame({"review_id": rh.index, "split": name, "row_sha256_16": rh.str[:16].to_numpy()}))
        entries[name] = {
            "file": f"{name}.parquet",
            "file_sha256": sha256_file(path),
            "content_sha256": content_sha256(part),
            "n_rows": len(part),
            "n_groups": int(part["group_id"].nunique()),
            "strata": {k: int(v) for k, v in stratum(part, cfg["or_stratum"]).value_counts().sort_index().items()},
        }
        log(f"[out] {name}: {entries[name]['n_rows']} dòng, sha256={entries[name]['file_sha256']}")

    ledger = pd.concat(ledgers).sort_values("review_id", kind="mergesort")
    ledger.to_csv(out_dir / "row_hashes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    hashes = {
        "task": 11,
        "nguoi_tao": "Lên",
        "mo_ta": "Split khoá 1 lần (plan 3.5). Không chia lại; đọc qua src.data.load_split(name).",
        "input": {"file": cfg["input"], "sha256": got, "n_rows": len(df)},
        "seed": s,
        "cach_chia": {**{k: cfg[k] for k in ("method", "assign", "n_inner", "or_stratum")},
                      "mo_ta": ("greedy_group_assign: xáo nhóm theo seed, sắp ổn định theo số dòng giảm dần; "
                                "mỗi nhóm vào phần có điểm sum_s dòng[s]*(quota[s]-đã_có[s])/quota[s] lớn nhất, "
                                "hoà -> phần chỉ số nhỏ nhất (thứ tự train, val, test); fold OOF: cùng cách, 5 phần bằng nhau "
                                "trên train, cùng seed.")},
        "splits": entries,
        "row_hashes": {"file": "row_hashes.csv.gz",
                       "cot": ("review_id, split, row_sha256_16 = 16 ký tự đầu sha256 giá trị chuỗi các cột theo thứ tự tên "
                               "(src.data.split.row_hashes); content_sha256 tính trên hash đầy đủ")},
        "thu_vien": {"python": platform.python_version(), "pandas": pd.__version__,
                     "pyarrow": pyarrow.__version__, "scikit-learn": sklearn.__version__},
    }
    with open(out_dir / HASHES_FILE, "w", encoding="utf-8") as f:
        json.dump(hashes, f, ensure_ascii=False, indent=2)
        f.write("\n")

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    stratum_share(splits).to_csv(OUT_RESULTS / "split_strata.csv", encoding="utf-8")
    psi_table(splits, cfg["psi_bins"]).to_csv(OUT_RESULTS / "split_psi.csv", index=False, encoding="utf-8")
    summary = {"checks": checks, "hashes": {k: v["file_sha256"] for k, v in entries.items()},
               "content": {k: v["content_sha256"] for k, v in entries.items()}}
    with open(OUT_RESULTS / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    main()
