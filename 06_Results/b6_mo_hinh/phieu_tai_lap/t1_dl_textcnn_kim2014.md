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

## 3. Kết quả thực nghiệm trên split khoá (Kaggle GPU, `seed = 317`)
- **Checkpoint SHA-256 (`05_Model/tier1/best_textcnn.pt`):** `01067df8d2c6396d089da36cc92409004d31f138f8a63d45b6e37d7a8631e877`

| Thiết lập | `Macro-F1` | `F1_AI` | `F1_Nguoi` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` |
|---|---|---|---|---|---|---|---|
| **5-fold OOF (`train`, N=62.534)** | `0,94419` | `0,91369` | `0,97469` | `0,98796` | `0,97186` | `2,68%` | `0,01384` |
| **`val` (N=13.402)** | **`0,94876`** (`CI95 [0,9438, 0,9533]`) | **`0,92078`** | `0,97674` | `0,98904` | `0,97515` | `2,50%` | `0,01511` |

- **Kiểm định bootstrap ghép cặp theo `group_id` (`B = 2.000`, `seed = 317`, `6.341` cụm):** So với Baseline `TF-IDF+LR clean` (`0,93644`), `TextCNN` vượt rõ **`+0,01232`** (`CI95 = [+0,00723, +0,01768]`, `p <= 0 = 0,0`). Ngưỡng $\tau_1$ mặc định `0,5` đang có `FPR = 2,50%`, sẽ được quét lưới siết về `<= 1,00%` ở Task 35.
