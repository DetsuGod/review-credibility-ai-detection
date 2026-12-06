# Phiếu tái lập Tầng 1 — Phương pháp #4 (DL): TextCNN (Kim, 2014) — bản `v1`

- **Mã phương pháp (Bảng 6.3):** `#4` (Họ Deep Learning nhẹ)
- **Người phụ trách:** Lâm (Task 24)
- **Bài báo gốc:** Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP 2014.

## 1. Nguồn code & Thiết kế trên `v1`
- **Trạng thái nguồn:** Cài đặt lại chuẩn PyTorch tại `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` (đã cập nhật cho `v1_opspam` + `v1_deception`).
- **Kiến trúc & Siêu tham số:** `nn.Embedding(vocab <= 30000, dim=128)` -> `Dropout(0.2)` -> 3 nhánh `Conv1d(128, 100, kernel_size in [3, 4, 5])` + `ReLU` + `MaxOverTimePool` -> `Dropout(0.5)` -> `Linear(300, 2)` (`max_len=256`, `epochs=6`, `batch_size=128`, `lr=1e-3`).
- **Phạm vi dữ liệu `v1`:**
  - Huấn luyện **chỉ trên nguồn `S2`** (`28.259` dòng `train` S2 của `v1_opspam`, chia 5-fold OOF theo `group_id`) -> chấm trên `S2 val` (`6.057`), `val_all` (`6.376`).
  - Đo thêm **FPR lệch lĩnh vực** trên `OpSpam S1 val` (`319`) và `v1_deception val` (`566`).
  - Chuẩn hoá `text_clean` đồng nhất với `src.serve.preprocess.normalize_text`, tự checkpoint từng fold (`checkpoint_state.json`) và `auto_resume=True`.

## 2. Trạng thái thực nghiệm `v1` (`seed = 317`)
- **Trạng thái hiện tại:** **Chờ chạy lại trên Kaggle GPU (`v1_opspam` + `v1_deception`)** — toàn bộ code/cell trong `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` đã được sinh mới cho `v1` và kiểm tra cú pháp AST thành công.
- Sau khi chạy xong trên Kaggle, số liệu `OOF S2`, `Val S2`, `OpSpam S1 FPR`, `Deception FPR` và `checkpoint_sha256` sẽ được cập nhật trực tiếp vào bảng kết quả dưới đây và `06_Results/nhat_ky_thuc_nghiem.csv`.

| Split | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR S2` | `FPR OpSpam S1` | `FPR Deception` | `ECE` |
|---|---|---|---|---|---|---|---|---|
| `oof S2` (`N=28.259`) | *Chờ chạy Kaggle `v1`* | — | — | — | — | — | — | — |
| `val S2` (`N=6.057`) | *Chờ chạy Kaggle `v1`* | — | — | — | — | — | — | — |
