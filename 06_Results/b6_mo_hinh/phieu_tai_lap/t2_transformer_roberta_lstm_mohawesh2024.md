# Phiếu tái lập — Tầng 2 (PP 5): `RoBERTa-base + Enhanced LSTM`

> **Mã phương pháp:** `T2_ROBERTA_LSTM` · **Người phụ trách:** Vũ Đình Hải · **Task:** 23 (đã đối chiếu bài gốc & đo GPU) → 33 (chạy S1 T3) → 40 (5-seed T4 nếu vào top-2)

---

## 1. Thông tin bài báo gốc & nguồn mã

- **Bài báo chính:** Mohawesh, R., Salameh, H. B., Jararweh, Y., Alkhalaileh, M., & Maqsood, S. (2024). *Fake review detection using transformer-based enhanced LSTM and RoBERTa*. **International Journal of Cognitive Computing in Engineering** (Elsevier, Q1), 5, 250–258.
  - **DOI / PDF (Open Access):** https://doi.org/10.1016/j.ijcce.2024.06.001
- **Bài tham khảo bổ trợ (xử lý mất cân bằng lớp & giải thích):** Shahariar et al. (2024), *Bengali fake reviews: A benchmark dataset and detection system* (**Neurocomputing**, Elsevier Q1, DOI: https://doi.org/10.1016/j.neucom.2024.127732, GitHub: https://github.com/shahariar-shibli/Bengali-Fake-Reviews-A-Benchmark-Dataset-and-Detection-System).
- **Nguồn code tái lập:** Tự cài chuẩn bằng PyTorch + Hugging Face `transformers` (`roberta-base` + 2-layer BiLSTM `hidden=256` + Masked Attention Pooling + LayerNorm + Dropout `0.2`, tổng **128.326.403 tham số**) trên khung `03_SourceCode/kaggle/_mau.ipynb`.
- **Notebook chứng minh (có đầy đủ output):**
  - Benchmark 100 bước: `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb`
  - Đối chiếu bài gốc (OpSpam): `03_SourceCode/kaggle/ID_23_t2_roberta_lstm_opspam.ipynb`

---

## 2. Thiết lập trong bài báo gốc

| Thành phần | Cấu hình bài báo gốc (Mohawesh et al., 2024) |
|---|---|
| Kiến trúc | `RoBERTa` trích xuất chuỗi vector ngữ cảnh → tầng `Enhanced LSTM` (LSTM hai chiều tăng cường dropout/regularization) → tầng phân loại nhị phân + giải thích SHAP |
| Dữ liệu gốc | OpSpam (Ott et al., 1.600 review khách sạn) và Deception dataset |
| Đầu vào | Văn bản review (`text`) |
| Kết quả bài báo | **OpSpam:** Accuracy = 96,03%, Precision = 91,48%, Recall = 99,31%, F1 = 95,36%; **Deception dataset:** Accuracy = 93,15% |

---

## 3. Các điểm khác bài gốc & lý do

| Hạng mục | Khác biệt của nhóm | Lý do kỹ thuật / ràng buộc đồ án |
|---|---|---|
| **Cơ chế tổng hợp chuỗi LSTM** | Dùng `2-layer BiLSTM (hidden=256)` kèm `Masked Attention Pooling` + `LayerNorm` + `Dropout(0.2)` | Giữ trọn tín hiệu lừa dối trên toàn bộ chuỗi văn bản và bỏ qua token padding bằng `attention_mask`. |
| **Differential Learning Rate** | `lr_backbone = 2e-5` cho `roberta-base` và `lr_head = 1e-4` cho cụm `BiLSTM + Attention + Linear` | Giúp cụm LSTM mới khởi tạo hội tụ kịp mà không làm lệch trọng số tiền huấn luyện của RoBERTa. |
| **Chiều dài đầu vào & phân chia đối chiếu** | Chạy đối chiếu ở `max_len=256`, 4 epoch, đánh giá trên Stratified fold 0 (train 1.280 / val 320, seed 317), không tăng cường dữ liệu | Khớp cấu hình đo GPU dùng chung ở Task 23; ở Task 33 sẽ quét lưới `max_len ∈ {256, 512}` trên S1. |
| **Xử lý lệch lớp S1 & chuẩn hoá** | `CrossEntropyLoss` có trọng số lớp nghịch đảo tần suất trên `train` + `normalize_text_common` (gộp khoảng trắng liền, đổi nháy cong → nháy thẳng) | Khớp yêu cầu xử lý S1 lệch lớp (`Thật/Giả ≈ 0,36`) và chống lối tắt định dạng (`thay_doi_so_voi_plan.md` #12, #15). |
| **Hai phiên bản đầu vào S1** | Chạy 2 bản: (a) `text_only` (`text`) và (b) `text_meta` (`text`, `review_title`, `n_helpful`, `n_photos`) | Tuân thủ lược đồ S1 mới (`thay_doi_so_voi_plan.md` #3–4). |
| **Tách bước giải thích SHAP** | Tách phần giải thích SHAP sang **Task 45 (T5)** | Đúng phân chia tuần trong kế hoạch (T2–T3 tập trung tái lập & OOF; T5 phân tích lỗi & giải thích). |

---

## 4. Bảng đối chiếu kết quả (Bài báo gốc vs Nhóm thực nghiệm)

| Thiết lập | Tập đánh giá | Accuracy | Macro-F1 | Balanced Acc | F1 (Thật / Giả) | FPR tố oan | Ghi chú / Giải thích chênh lệch |
|---|---|---|---|---|---|---|---|
| **Bài báo gốc** (Mohawesh et al., 2024) | OpSpam (1.600) | 0,9603 | 0,9536 | — | — | — | Số báo cáo gốc |
| **Nhóm — Đối chiếu bài gốc** *(ĐÃ CHẠY, `T23-roberta-lstm-opspam-f0`)* | OpSpam (Stratified fold 0: train 1.280 / val 320, seed 317, best epoch 3/4) | **0,9250** | **0,9250** | **0,9250** | **0,9255 / 0,9245** | **0,0688** | **Chênh −3,53% Acc / −2,86% F1 so với bài báo gốc** do nhóm chạy 1 fold duy nhất (20% val = 320 mẫu), `max_len=256` (cắt bớt phần đuôi review khách sạn dài > 256 token), chỉ 4 epoch và không dùng tinh chỉnh siêu tham số / tăng cường. Tuy nhiên đạt **92,50% Macro-F1** với **FPR tố oan thấp nhất cả 3 PP (`6,88%`)**, xác nhận kiến trúc hoạt động ổn định. |
| **Nhóm — Bản (a) `text_only`** | S1 `val` (seed 317) | *(chờ T3 — Task 33)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | Chỉ văn bản (`train` 34.275 dòng S1) |
| **Nhóm — Bản (b) `text_meta`** | S1 `val` (seed 317) | *(chờ T3 — Task 33)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | Văn bản + `review_title`, `n_helpful`, `n_photos` |

---

## 5. Truy vết tái lập & Chi phí GPU thực tế (Kaggle Tesla T4 15,64 GB)

- **Benchmark 100 bước trên S1 train (`L=256, B=16×1, fp16`, seed 317 — từ `ID_23_t2_benchmark_100steps.ipynb`):**
  - Thời gian 100 bước: **`24,85` giây** *(nhanh nhất trong 3 PP!)* | VRAM đỉnh: **`3,60` GB** *(nhẹ nhất trong 3 PP!)*
  - Ước lượng 1 epoch/fold S1 (27.420 dòng): **`7,10` phút** | 1 fold (3 epoch): **`0,39` giờ** | 5-fold OOF + full-train: **`2,44` giờ**
- **Lượt chạy đối chiếu OpSpam (`ID_23_t2_roberta_lstm_opspam.ipynb`):**
  - `run_id`: `T23-roberta-lstm-opspam-f0` · Thời gian tổng (4 epoch): `89,6` giây (~1,5 phút) · Best epoch: `3`
  - `checkpoint_sha256` (`best_checkpoint.pt`): `cddb7d000d60ccfb70fb66a63cfe2a38cfe66608e5a359b3180d770352ab23a7`
  - Artifact đầu ra: `T23-roberta-lstm-opspam-f0_opspam_val_preds.parquet` (320 dòng), `checkpoint_lock_entry.json`, `nhat_ky_row.csv`.
