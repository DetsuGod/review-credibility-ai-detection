# 04_Data/processed — split đã khoá (task 11)

> **[LƯU Ý 06/12/2026 — ĐÃ ĐỔI DATASET TẦNG 2]**
> Bản ở thư mục gốc (`train.parquet` 62.534 dòng bên dưới) là bản cũ **`v0-s1-hollenbeck` ĐÃ NGHỈ HƯU** (chỉ giữ để đối chiếu).
> **Mọi task làm mới / làm lại từ 06/12/2026 BẮT BUỘC dùng hai bản mới ở hai mục bên dưới:**
> - **`v1_opspam/`** (benchmark chính: OpSpam + S2) → `load_split(name, processed_dir="04_Data/processed/v1_opspam")`
> - **`v1_deception/`** (benchmark thứ hai đo riêng: Deception Li 2014) → `load_split(name, processed_dir="04_Data/processed/v1_deception")`

## Bản v0-s1-hollenbeck (ĐÃ NGHỈ HƯU — không dùng cho task mới)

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

## Bản v1-opspam (task 11, phương án B)

> Tên `v1-opspam` / `v1_opspam` nghĩa là S1 OpSpam **+ S2**, không phải chỉ OpSpam. Chữ "opspam" cho biết benchmark Tầng 2 ghép với S2 (khi có Deception sẽ có bản `deception` riêng, theo kế hoạch đổi dữ liệu T2).

Thư mục `04_Data/processed/v1_opspam/`. Tải từ cùng thư mục Drive ở trên (tải lên 05/12/2026, Lên), đổi tên rồi lưu vào `v1_opspam/`:

| Tên trên Drive | Đổi tên thành | Kích thước (byte) |
|---|---|---|
| `train_Len_20261205_task11_v1opspam.parquet` | `train.parquet` | 6.639.641 |
| `val_Len_20261205_task11_v1opspam.parquet` | `val.parquet` | 1.482.886 |
| `test_Len_20261205_task11_v1opspam.parquet` | `test.parquet` | 1.505.917 |

Đọc: `load_split("train", processed_dir="04_Data/processed/v1_opspam")`. S1: test = fold Ott 3, val = fold Ott 1 (12/4/4 khách sạn); S2 giữ split và fold v0. Tự tạo lại: `01_split_dataset.py` (mặc định v1).

## Bản v1-deception (task 11, S1b Li 2014)

Chỉ có Deception, không có S2; đo riêng, không gộp với v1-opspam để học. Cách chia (Lên chốt 06/12/2026):

- 1.596 dòng OpSpam (`opspam_review_id` có giá trị) giữ **đúng tập và fold OOF** của v1-opspam, nên review OpSpam ở test bên này cũng là test bên kia.
- 1.236 dòng còn lại (nhân viên khách sạn, nhà hàng, bác sĩ) chia ngẫu nhiên phân tầng lĩnh vực × nhãn, 60/20/20, seed 317; fold OOF 0–4 chia đều theo tầng.

| Tập | Số dòng | Trong đó OpSpam | Tên trên Drive | Bytes |
|---|---|---|---|---|
| train | 1.701 | 959 | `train_Len_20261206_task11_v1deception.parquet` (https://drive.google.com/file/d/1skcif849bDPrRATMQf9BDFR58N5nKKgf/view) | 739.457 |
| val | 566 | 319 | `val_Len_20261206_task11_v1deception.parquet` (https://drive.google.com/file/d/1kDuBrJqVdVrZUgssPa-ADwODRlBaBG2_/view) | 252.524 |
| test | 565 | 318 | `test_Len_20261206_task11_v1deception.parquet` (https://drive.google.com/file/d/1Ch2uSL2Y_FCpZMvvRadLFC27Rz5brHlP/view) | 261.375 |

Tải về đặt vào `04_Data/processed/v1_deception/` với tên `train.parquet`, `val.parquet`, `test.parquet`; đọc bằng `load_split(name, processed_dir="04_Data/processed/v1_deception")` (kiểm hash theo `HASHES.json`).
