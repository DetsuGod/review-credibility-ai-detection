# Phiếu tái lập Tầng 1 — Phương pháp #5 (Transformer): DeBERTa-v3-base + CrossEntropy (`TV1`)

- **Mã phương pháp (Bảng 6.3):** `#5` (`TV1_DEBERTA_CE` — đối chứng chuẩn CE Loss cho họ Transformer)
- **Người phụ trách:** Vũ Đình Hải (Task 25 — chạy trên Kaggle GPU Tesla T4)
- **Bài báo gốc:** He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*. ICLR 2023.
- **Phiên bản dữ liệu:** `v1-opspam` (khoá 05/12/2026; Tầng 1 chỉ huấn luyện trên S2 `28.259` dòng, chấm `val` S2 `6.057` dòng + kiểm tra chéo `FPR_OpSpam_Human` trên `319` dòng OpSpam).

## 1. Nguồn code & Cấu hình
- **Notebook tái lập Kaggle (đã chạy đủ output):** `03_SourceCode/kaggle/ID_25_t1_deberta_v3_ce.ipynb` (kiểm SHA-256 `v1_opspam/HASHES.json`, `seed = 317`, `text_clean` đồng nhất `src.serve.preprocess`, master weights `float32` + AMP `fp16`, auto-resume theo fold/epoch).
- **Kiến trúc:** `AutoModelForSequenceClassification("microsoft/deberta-v3-base", num_labels=2)` + `CrossEntropyLoss`.
- **Siêu tham số:** `max_len = 256`, `batch_size = 16`, `grad_accum = 1`, `epochs = 3`, `AdamW(lr=2e-5, weight_decay=0.01)`, cosine warmup `10%`, dynamic padding, `seed = 317`.

## 2. Điểm khác đồ án cũ & Lý do
- Đồ án cũ chạy 3 lớp phẳng trên `SPLIT_CHUAN`; bản `v1-opspam` chuyển sang nhị phân `AI` (`S2-CG`) vs `Nguoi` (`S2-OR`), chỉ dùng văn bản đã chuẩn hoá khoảng trắng/Unicode/HTML (`normalize_text`), bỏ toàn bộ metadata nguồn để chống rò rỉ.
- Bổ sung 5-fold OOF trên `train` S2 (bàn giao Lâm chọn $\tau_1$ ở Task 35), đo `FPR_OpSpam_Human` trên `319` review OpSpam và chạy ablation bỏ dấu câu cuối theo Quyết định 05/12/2026.

## 3. Kết quả thực nghiệm trên split khoá `v1-opspam` (Kaggle T4, `seed = 317`)
- **Checkpoint SHA-256 (`05_Model/tier1/best_deberta_v3_ce.pt`, `703,61 MB`):** `6f3ded02d681ba01b584ca7dc7a846ff913c2bd7ef2766ffc02b61670fdee237`
- **Link Drive checkpoint:** `<DIEN_LINK_DRIVE_SAU_KHI_UPLOAD>`
- **Thời gian chạy Kaggle T4:** 5-fold OOF ~`145,9 phút` (~`29,2 phút/fold`) + full-train `36,2 phút` (best epoch `1/3`).

| Thiết lập | `Macro-F1` | `F1_AI` | `F1_Nguoi` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **5-fold OOF (`train` S2, N=28.259)** | `0,97536` | `0,97575` | `0,97498` | `0,99809` | `0,99797` | `4,15%` | `0,02218` |
| **`val` S2 (N=6.057, KPI-04)** | **`0,98151`** (`CI95 [0,9780, 0,9849]`) | **`0,98154`** | **`0,98148`** | **`0,99864`** | **`0,99868`** | **`2,18%`** | **`0,00949`** |
| **`val` S2 — Ablation bỏ dấu câu cuối** | `0,95437` | `0,95608` | `0,95266` | `0,99750` | `0,99763` | `8,44%` | `0,04084` |

- **Ma trận nhầm lẫn trên `val` S2 (`N = 6.057`, ngưỡng `0,50`):** `TN = 2.967`, `FP = 66` (`FPR = 2,18%`), `FN = 46`, `TP = 2.978` (`Accuracy = 0,98151`, `Balanced Acc = 0,98151`, `MCC = 0,96304`, `Brier = 0,01428`).
- **FPR chéo lĩnh vực trên `val` S1 OpSpam (319 review Người):** **`0,31%`** (`1/319` review bị tố oan AI; khi bỏ dấu câu cuối: `1,25%`, tức `4/319`).
- **Bootstrap CI95 theo `group_id` (`B = 2.000`, `seed = 317`, `5.940` cụm):** `Macro-F1 = 0,98151`, `CI95 = [0,97797, 0,98493]` (`SE = 0,00177`).
- **Ghi chú cho Task 35 (Lâm):** Mô hình đạt hiệu năng cao nhất và hiệu chỉnh xác suất tốt nhất (`ECE = 0,00949`) trong cả 3 Transformer Tầng 1; với `ROC-AUC = 0,99864`, quét ngưỡng $\tau_1 > 0,50$ trên OOF sẽ siết `FPR_S2` về `<= 1,00%` (KPI-04) mà vẫn giữ `F1_AI > 0,97`.
