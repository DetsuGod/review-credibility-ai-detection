"""Task 11 — chia tập 1 lần (70/15/15, nhóm theo sản phẩm / cụm, seed 317) và khoá hash.

Chạy từ thư mục gốc DoAnFinal (sau 00_build_dataset.py):

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/01_split_dataset.py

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
from src.data.split import (SPLITS, HASHES_FILE, check_split, content_sha256,  # noqa: E402
                            make_split, psi_table, row_hashes, stratum, stratum_share)
from src.logger import get_logger  # noqa: E402
from src.paths import PROCESSED_DATA, RESULTS, ROOT  # noqa: E402

OUT_RESULTS = RESULTS / "b3_eda"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(PROCESSED_DATA), help="thư mục ghi split (mặc định 04_Data/processed)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)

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
