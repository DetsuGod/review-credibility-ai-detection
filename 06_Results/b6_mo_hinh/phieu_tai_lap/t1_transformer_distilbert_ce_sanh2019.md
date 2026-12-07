# Phiếu tái lập Tầng 1 — Phương pháp #7 (Transformer nhẹ): DistilBERT-base-uncased + CrossEntropy (`TV3`)

- **Mã phương pháp (Bảng 6.3):** `#7` (`TV3_DISTILBERT` — mốc Transformer chưng cất nhẹ đối chứng chi phí suy luận CPU/GPU cho demo)
- **Người phụ trách:** Vũ Đình Hải (Task 25 — chạy trên Kaggle GPU Tesla T4)
- **Bài báo gốc:** Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS EMC² Workshop 2019.
- **Phiên bản dữ liệu:** `v1-opspam` (khoá 05/12/2026; Tầng 1 chỉ huấn luyện trên S2 `28.259` dòng, chấm `val` S2 `6.057` dòng + kiểm tra chéo `FPR_OpSpam_Human` trên `319` dòng OpSpam).

## 1. Nguồn code & Cấu hình
- **Notebook tái lập Kaggle (đã chạy đủ output):** `03_SourceCode/kaggle/ID_25_t1_distilbert_ce.ipynb` (kiểm SHA-256 `v1_opspam/HASHES.json`, `seed = 317`, `text_clean` đồng nhất `src.serve.preprocess`, master weights `float32` + AMP `fp16`, auto-resume theo fold/epoch).
- **Kiến trúc:** `AutoModelForSequenceClassification("distilbert-base-uncased", num_labels=2)` + `CrossEntropyLoss` (66M tham số, nhẹ hơn ~2,8× so với DeBERTa-v3-base).
- **Siêu tham số:** `max_len = 256`, `batch_size = 32`, `grad_accum = 1`, `epochs = 3`, `AdamW(lr=3e-5, weight_decay=0.01)`, cosine warmup `10%`, dynamic padding, `seed = 317`.

## 2. Điểm khác đồ án cũ & Lý do
- Chuyển từ bài toán 3 lớp phẳng sang nhị phân `AI` (`S2-CG`) vs `Nguoi` (`S2-OR`) trên split khoá `v1-opspam`, chỉ dùng `text_clean` đã chuẩn hoá khoảng trắng/Unicode/HTML.
- Đóng vai trò đối chứng tốc độ suy luận CPU/GPU cho yêu cầu demo `<= 3 phút` (Plan §11.3 A9).

## 3. Kết quả thực nghiệm trên split khoá `v1-opspam` (Kaggle T4, `seed = 317`)
- **Checkpoint SHA-256 (`05_Model/tier1/best_distilbert_ce.pt`, `255,46 MB`):** `336c5be7fde10607e01304fd3d98af3a8bae96bf747e6e90bd1cdac6196d9f2a`
- **Link Drive checkpoint:** `<DIEN_LINK_DRIVE_SAU_KHI_UPLOAD>`
- **Thời gian chạy Kaggle T4:** 5-fold OOF ~`34,1 phút` (~`6,8 phút/fold` — **nhanh gấp ~4,2× DeBERTa-v3**) + full-train `8,4 phút` (best epoch `2/3`).

| Thiết lập | `Macro-F1` | `F1_AI` | `F1_Nguoi` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **5-fold OOF (`train` S2, N=28.259)** | **`0,97721`** | **`0,97736`** | **`0,97706`** | `0,99736` | `0,99700` | **`3,06%`** | **`0,01715`** |
| **`val` S2 (N=6.057, KPI-04)** | `0,97606` (`CI95 [0,9721, 0,9797]`) | `0,97637` | `0,97574` | `0,99849` | `0,99862` | `3,86%` | `0,01904` |
| **`val` S2 — Ablation bỏ dấu câu cuối** | `0,95321` | `0,95496` | `0,95147` | `0,99705` | `0,99723` | `8,54%` | `0,04238` |

- **Ma trận nhầm lẫn trên `val` S2 (`N = 6.057`, ngưỡng `0,50`):** `TN = 2.916`, `FP = 117` (`FPR = 3,86%`), `FN = 28`, `TP = 2.996` (`Accuracy = 0,97606`, `Balanced Acc = 0,97608`, `MCC = 0,95253`, `Brier = 0,02044`).
- **FPR chéo lĩnh vực trên `val` S1 OpSpam (319 review Người):** `1,57%` (`5/319` review bị tố oan AI; khi bỏ dấu câu cuối: `5,02%`, tức `16/319`).
- **Bootstrap CI95 theo `group_id` (`B = 2.000`, `seed = 317`, `5.940` cụm):** `Macro-F1 = 0,97606`, `CI95 = [0,97212, 0,97967]` (`SE = 0,00193`).
- **Nhận xét chi phí/hiệu năng:** Đạt **`OOF Macro-F1 = 0,97721`** (cao nhất trên OOF) và `Val PR-AUC = 0,99862` trong khi checkpoint chỉ `255,46 MB` và huấn luyện nhanh gấp `4,2×` so với `DeBERTa-v3` — ứng viên dự phòng cực mạnh cho triển khai CPU Demo A9.
