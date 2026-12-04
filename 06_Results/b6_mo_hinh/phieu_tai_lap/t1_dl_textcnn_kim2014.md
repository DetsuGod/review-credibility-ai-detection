# Phiếu tái lập Tầng 1 — Phương pháp #4 (DL phi-Transformer): TextCNN (Kim, 2014)

- **Mã phương pháp (Bảng 6.3):** `#4` (Bổ sung họ DL phi-Transformer còn thiếu)
- **Người phụ trách:** Lâm (Task 24 đóng gói notebook Kaggle; chạy Kaggle GPU T4 → tổng hợp số ở Task 35)
- **Bài báo gốc:** Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP 2014.

## 1. Nguồn code & Cấu hình
- **Notebook tái lập sẵn sàng chạy Kaggle:** `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` (dựa trên quy chuẩn `_mau.ipynb`: kiểm SHA-256 `HASHES.json`, `seed = 317`, chống rò metadata T1, `text_clean` chuẩn hoá như `src.serve.preprocess`, auto-resume theo fold).
- **Kiến trúc:** `Embedding(max_vocab=30.000, dim=128)` → 3 nhánh `Conv1d(128, 100, kernel_size ∈ {3, 4, 5})` → `ReLU` → `GlobalMaxPool1d` → `Dropout(0,5)` → `Linear(300, 2)`.
- **Siêu tham số:** `max_len = 256`, `epochs = 6`, `batch_size = 128`, `AdamW(lr=1e-3, weight_decay=1e-2)`, CosineAnnealingLR, AMP `fp16`.

## 2. Điểm khác bài gốc & Lý do
- Không dùng từ điển nhúng tĩnh GoogleNews 300d để tránh tải file nhị phân nặng `1,5 GB` và mất khớp OOV đặc trưng review thương mại điện tử; thay bằng Embedding học trực tiếp trong từng fold của `train` (không rò vocab từ `val`).
- Đánh giá trên `Macro-F1`, `F1_AI`, `FPR tố oan`, xuất đủ `oof_preds_textcnn.parquet` (5-fold) và `val_preds_textcnn.parquet`.

## 3. Trạng thái
- Đã hoàn thiện notebook & kiểm tra cú pháp; sẵn sàng chạy trên Kaggle GPU (~10–15 phút). Số liệu `val`/`OOF` sẽ cập nhật sau phiên chạy Kaggle trước Task 35.
