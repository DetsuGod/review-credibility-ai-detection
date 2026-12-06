# Phiếu tái lập Tầng 1 — Phương pháp #4 (DL): TextCNN (Kim, 2014) — bản `v1`

- **Mã phương pháp (Bảng 6.3):** `#4` (Họ Deep Learning nhẹ)
- **Người phụ trách:** Lâm (Task 24)
- **Bài báo gốc:** Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP 2014.

## 1. Nguồn code & Thiết kế trên `v1`
- **Trạng thái nguồn:** Cài đặt lại chuẩn PyTorch tại `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` (chạy trên Kaggle GPU `cuda` trong `1,8` phút).
- **Kiến trúc & Siêu tham số:** `nn.Embedding(vocab <= 30000, dim=128)` -> `Dropout(0.2)` -> 3 nhánh `Conv1d(128, 100, kernel_size in [3, 4, 5])` + `ReLU` + `MaxOverTimePool` -> `Dropout(0.5)` -> `Linear(300, 2)` (`max_len=256`, `epochs=6`, `batch_size=128`, `lr=1e-3`, `AdamW + CosineAnnealingLR + AMP`).
- **Phạm vi dữ liệu `v1`:** Train/OOF 5-fold **chỉ trên `S2`** (`28.259` train / `6.057` val S2 của `v1_opspam`), đo thêm **FPR lệch lĩnh vực** trên `OpSpam S1 val` (`319`) & `v1_deception val` (`566`).
- **Checkpoint SHA-256 (`best_textcnn_v1.pt`):** `b517865f4d789beabf8353974132315441d4bedfcfef6f2fdd05b2c7dd46bbc2`.

## 2. Đối chiếu kết quả thực nghiệm `v1` (`seed = 317`)

| Split | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR S2` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) | `ECE` |
|---|---|---|---|---|---|---|---|---|
| **5-fold OOF S2 (`N=28.259`)** | `0,92152` | `0,92298` | `0,97759` | `0,97975` | `9,84%` | — | — | `0,02698` |
| **`val` S2 (`N=6.057`)** | `0,92945` (`[0,9226, 0,9362]`) | `0,93132` | `0,98337` | `0,98524` | `9,83%` | `1,25%` (`4/319`) | `1,06%` (`6/566`) | `0,03738` |

- `Val All Macro-F1` (`v1_opspam` S2+S1, `N = 6.376`): `0,93236`.
- So với Baseline `TF-IDF+LR` (`0,93477`): `delta = -0,00532`, `CI95 = [-0,0123, +0,0018]` (không vượt có ý nghĩa thống kê).
- Bootstrap phân tầng FPR lệch lĩnh vực:
  - `OpSpam S1`: `0,0125` (`4/319`, `CI95 = [0,0031, 0,0251]`).
  - `Deception Li 2014`: `0,0106` (`6/566`, `CI95 = [0,0035, 0,0194]`; `doctor = 0/111`, `hotel = 6/375`, `restaurant = 0/80`).
- **Nhận xét:** Khi bỏ `S1` khỏi tập train T1 (`v1`), `TextCNN` train từ đầu trên `28.259` dòng `S2` có thiên hướng nhạy lớp AI hơn ở ngưỡng `0,5` (`FPR S2 = 9,83%`) và FPR lệch miền (`1,06%–1,25%`) cao hơn nhóm GBDT/tuyến tính (`0,00%–0,71%`).
