"""Task 12 — từ điển dữ liệu, EDA 9 hình, bảng tiền xử lý, báo cáo EDA.

Chạy từ thư mục gốc DoAnFinal (sau 01_split_dataset.py hoặc sau khi tải bản khoá):

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/02_eda.py

Chỉ đọc train (qua load_split, có kiểm hash). Hình 1 dùng split_strata.csv của task 11.
Đầu ra trong 06_Results/b3_eda/: eda_01..09_*.png, eda_08_ngram_contrast.csv,
tu_dien_du_lieu.csv, tien_xu_ly.csv, eda_summary.json, BAO_CAO_EDA.md.
"""
from __future__ import annotations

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
from src.paths import PROCESSED_DATA, RESULTS  # noqa: E402

OUT = RESULTS / "b3_eda"


def main() -> dict:
    train = load_split("train")
    hashes = json.loads((PROCESSED_DATA / HASHES_FILE).read_text(encoding="utf-8"))
    meta = {"task": 12, "nguoi_tao": "Lên",
            "train_sha256": hashes["splits"]["train"]["file_sha256"],
            "thu_vien": f"Python {platform.python_version()}, pandas {pd.__version__}, "
                        f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}"}
    s = run_eda(train, OUT, OUT / "split_strata.csv", meta, s_leak_csv=OUT / "s_leak.csv")
    print(f"Đã ghi {len([k for k in s if k.startswith('eda_')])} hình và báo cáo vào {OUT}")
    return s


if __name__ == "__main__":
    main()
