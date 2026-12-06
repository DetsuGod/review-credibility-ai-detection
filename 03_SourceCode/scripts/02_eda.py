"""Task 12 — từ điển dữ liệu, EDA 9 hình, bảng tiền xử lý, báo cáo EDA.

Chạy từ thư mục gốc DoAnFinal (sau 01_split_dataset.py hoặc sau khi tải bản khoá):

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/02_eda.py                    # v1-opspam (mặc định) -> 06_Results/b3_eda/v1_opspam/
    python 03_SourceCode/scripts/02_eda.py --data-version v0  # bản S1 Hollenbeck cũ -> 06_Results/b3_eda/_v0_s1_hollenbeck/

Chỉ đọc train (qua load_split, có kiểm hash). Hình 1 dùng split_strata.csv của task 11.
Đầu ra trong 06_Results/b3_eda/: eda_01..09_*.png, eda_08_ngram_contrast.csv,
tu_dien_du_lieu.csv, tien_xu_ly.csv, eda_summary.json, BAO_CAO_EDA.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from src.data import load_split  # noqa: E402
from src.data.split import HASHES_FILE  # noqa: E402
from src.eda.eda import run_eda  # noqa: E402
from src.eda.eda_deception import run_eda_deception  # noqa: E402
from src.eda.eda_v1 import run_eda_v1  # noqa: E402
from src.paths import PROCESSED_DATA, RESULTS  # noqa: E402

OUT = RESULTS / "b3_eda"
OUT_V0 = OUT / "_v0_s1_hollenbeck"  # artifact v0 chuyển vào đây (CONTRIBUTION.md, quy tắc đổi dữ liệu mục 6)


def _meta(proc, extra: str = "") -> dict:
    hashes = json.loads((proc / HASHES_FILE).read_text(encoding="utf-8"))
    return {"task": 12, "nguoi_tao": "Lên", "train_sha256": hashes["splits"]["train"]["file_sha256"],
            "thu_vien": f"Python {platform.python_version()}, pandas {pd.__version__}, "
                        f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}{extra}"}


def main_v1() -> dict:
    import nltk
    proc, out = PROCESSED_DATA / "v1_opspam", OUT / "v1_opspam"
    train = load_split("train", processed_dir=proc)
    s = run_eda_v1(train, out, out / "split_strata.csv", out / "split_s1_khach_san.csv",
                   _meta(proc, f", nltk {nltk.__version__} (VADER)"), s_leak_csv=out / "s_leak.csv")
    print(f"Đã ghi {len([k for k in s if k.startswith('eda_')])} hình và báo cáo vào {out}")
    return s


def main_deception() -> dict:
    proc, out = PROCESSED_DATA / "v1_deception", OUT / "v1_deception"
    train = load_split("train", processed_dir=proc)
    summ = json.loads((out / "split_summary.json").read_text(encoding="utf-8"))
    s = run_eda_deception(train, summ, out)
    print(f"Đã ghi {len(s)} hình và báo cáo vào {out}")
    return s


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", choices=["v1", "v0", "deception"], default="v1")
    dv = ap.parse_args(argv).data_version
    if dv == "deception":
        return main_deception()
    if dv == "v1":
        return main_v1()
    train = load_split("train")
    hashes = json.loads((PROCESSED_DATA / HASHES_FILE).read_text(encoding="utf-8"))
    meta = {"task": 12, "nguoi_tao": "Lên",
            "train_sha256": hashes["splits"]["train"]["file_sha256"],
            "thu_vien": f"Python {platform.python_version()}, pandas {pd.__version__}, "
                        f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}"}
    s = run_eda(train, OUT_V0, OUT / "split_strata.csv", meta, s_leak_csv=OUT_V0 / "s_leak.csv")
    print(f"Đã ghi {len([k for k in s if k.startswith('eda_')])} hình và báo cáo vào {OUT_V0}")
    return s


if __name__ == "__main__":
    main()
