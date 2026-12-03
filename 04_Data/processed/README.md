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

**Cách 1 (khuyến nghị): tải bản đã khoá từ Drive**, thư mục `04_Data/processed`.
- Lưu vào đây và **đổi tên về đúng `train.parquet`, `val.parquet`, `test.parquet`**. Trên Drive, tên file có thêm tiền tố người tạo/ngày/task theo quy định đặt tên.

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
