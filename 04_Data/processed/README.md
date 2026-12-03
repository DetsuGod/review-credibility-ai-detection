# 04_Data/processed — split đã khoá (task 11)

Chia **một lần** từ `04_Data/interim/dataset_t10.parquet` (task 10) bằng `03_SourceCode/scripts/01_split_dataset.py`. **Không ai chia lại.**

| File | Trong Git? | Nội dung |
|---|---|---|
| `train.parquet` | Không (Drive) | 62.534 dòng; có cột `fold` 0–4 cho OOF |
| `val.parquet` | Không (Drive) | 13.402 dòng; chọn mô hình, epoch, siêu tham số |
| `test.parquet` | Không (Drive) | 13.401 dòng; **chỉ đọc 1 lần ở T6 (task 51)** |
| `HASHES.json` | Có | SHA-256 file, hash nội dung, số dòng, số mỗi tầng, cách chia, phiên bản thư viện |
| `row_hashes.csv.gz` | Có | Sổ hash từng dòng: `review_id, split, row_sha256_16` |

## Lấy file

**Cách 1 (khuyến nghị): tải bản đã khoá từ Drive**, thư mục `DoAnFinal/04_Data/processed/`: https://drive.google.com/drive/folders/1U-d01PgiLiMPByoxBNIOJmN8Gk7Jrzsf (tải lên 03/12/2026, Lên, task 11, v1).

| Tên trên Drive | Đổi tên trên máy thành | Kích thước (byte) |
|---|---|---|
| `train_Len_20261203_task11_v1.parquet` | `train.parquet` | 13.650.279 |
| `val_Len_20261203_task11_v1.parquet` | `val.parquet` | 2.922.373 |
| `test_Len_20261203_task11_v1.parquet` | `test.parquet` | 2.975.736 |

Lưu vào thư mục này với đúng tên gốc ở cột giữa, vì `load_split` đọc theo tên gốc. SHA-256 từng file nằm trong `HASHES.json`.

**Cách 2: tự tạo lại.**
- Chạy `00_build_dataset.py` rồi `01_split_dataset.py`.
- Byte file có thể khác nếu phiên bản pyarrow khác bản khoá (xem `HASHES.json` → `thu_vien`). `load_split` vẫn chấp nhận nếu nội dung khớp.

## Đọc

```python
from src.data import load_split
tr = load_split("train")
```

- Byte khớp → đọc bình thường.
- Byte lệch nhưng nội dung khớp → cảnh báo rồi vẫn đọc.
- Nội dung lệch → `ValueError`, dừng.
