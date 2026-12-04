# Phiếu tái lập — Tầng 2 (PP 4): `DeBERTa-v3-base` Fine-tune

> **Mã phương pháp:** `T2_DEBERTA_V3` · **Người phụ trách:** Vũ Đình Hải · **Task:** 23 (đã đối chiếu bài gốc & đo GPU) → 33 (chạy S1 T3) → 40 (5-seed T4 nếu vào top-2)

---

## 1. Thông tin bài báo gốc & nguồn mã

- **Bài báo chính:** Geetha, S., Elakiya, E., Sujithra Kanmani, R., & Das, Manas Kamal (2025). *High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm*. **Scientific Reports** (Nature Portfolio, Q1), 15(1), 7445.
  - **DOI / PDF (Open Access):** https://doi.org/10.1038/s41598-025-89453-8
- **Bài nền tảng kế thừa:**
  - Kennedy et al. (2019), *Fact or Factitious? Contextualized Opinion Spam Detection* (ACL 2019 SRW, repo: https://github.com/CPSSD/LUCAS).
  - Catelli et al. (2022), *Deceptive reviews and sentiment polarity: Effective link by exploiting BERT* (ESWA Q1, DOI: https://doi.org/10.1016/j.eswa.2022.118290).
- **Nguồn code tái lập:** Tự cài chuẩn bằng PyTorch + Hugging Face `transformers` (`microsoft/deberta-v3-base`, **184.423.682 tham số**) trên khung notebook dùng chung `03_SourceCode/kaggle/_mau.ipynb`.
- **Notebook chứng minh (có đầy đủ output):**
  - Benchmark 100 bước: `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb`
  - Đối chiếu bài gốc (OpSpam): `03_SourceCode/kaggle/ID_23_t2_deberta_v3_opspam.ipynb`

---

## 2. Thiết lập trong bài báo gốc

| Thành phần | Cấu hình bài báo gốc (Geetha et al., 2025) |
|---|---|
| Kiến trúc | Pretrained DeBERTa + tầng phân loại nhị phân (tối ưu siêu tham số bằng Monarch Butterfly Optimization — MBO) |
| Dữ liệu gốc | Amazon (21.000), Fake Review (40.000), Deceptive Opinion Spam / OpSpam (1.600) |
| Đầu vào | Văn bản review (`text`) |
| Kết quả bài báo | Tổng hợp Acc lên tới 98% (trên **OpSpam**: Acc = 91,00%, P = 91,00%, R = 90,00%, F1 = 90,00% theo tổng hợp *Information Fusion* 2026) |

---

## 3. Các điểm khác bài gốc & lý do

| Hạng mục | Khác biệt của nhóm | Lý do kỹ thuật / ràng buộc đồ án |
|---|---|---|
| **Backbone chuẩn hoá** | Dùng `microsoft/deberta-v3-base` (cased, SentencePiece) | Phiên bản v3 (RTD pre-training) cho biểu diễn ngữ nghĩa mạnh hơn DeBERTa v1, giữ chữ hoa/thường theo phát hiện của Catelli et al. (2022). |
| **Tinh chỉnh siêu tham số** | Thay MBO bằng lưới nhỏ có kiểm soát trên `val` (`lr ∈ {1e-5, 2e-5, 3e-5}`, `max_len ∈ {256, 512}`, `epochs ∈ {3, 4}`, warmup 10%) | Tuân thủ đúng yêu cầu Task 33 (lưới nhỏ trên `val` để phù hợp quota Kaggle GPU và tái lập với seed 317). |
| **Xử lý lệch lớp S1** | Dùng `CrossEntropyLoss` có trọng số lớp nghịch đảo tần suất trên tập `train` (`[1.0, 1.0]` trên OpSpam cân bằng) | S1 mới lệch mạnh (`Thật/Giả ≈ 0,36`); cần tối ưu **Macro-F1** & kiểm soát **FPR tố oan** (`thay_doi_so_voi_plan.md` #12). |
| **Chống lối tắt định dạng** | Áp dụng `normalize_text_common` (gộp khoảng trắng liền, đổi nháy cong → nháy thẳng) | Chặn lối tắt 2 khoảng trắng liền (Thật 88% vs Giả 56% trong S1, `thay_doi_so_voi_plan.md` #15). |
| **Hai phiên bản đầu vào S1** | Chạy đủ 2 bản: (a) `text_only` (`text`) và (b) `text_meta` (`text`, `review_title`, `n_helpful`, `n_photos`) | S1 mới không có `VP`/`category`/`reviewer_id` và `rating` luôn = 5 (`thay_doi_so_voi_plan.md` #3–4). |
| **AMP Mixed Precision** | Giữ master weights ở `float32` (`.float().to(DEVICE)`) + `torch.amp.autocast("cuda", fp16)` + gradient clipping `1.0` | Tránh lỗi `Attempting to unscale FP16 gradients` trên bản `transformers` mới của Kaggle và tăng tốc ~2× trên Tesla T4. |

---

## 4. Bảng đối chiếu kết quả (Bài báo gốc vs Nhóm thực nghiệm)

| Thiết lập | Tập đánh giá | Accuracy | Macro-F1 | Balanced Acc | F1 (Thật / Giả) | FPR tố oan | Ghi chú / Giải thích chênh lệch |
|---|---|---|---|---|---|---|---|
| **Bài báo gốc** (Geetha et al., 2025) | OpSpam (1.600) | 0,9100 | 0,9000 | — | — | — | Số báo cáo gốc |
| **Nhóm — Đối chiếu bài gốc** *(ĐÃ CHẠY, `T23-deberta-v3-opspam-f0`)* | OpSpam (Stratified fold 0: train 1.280 / val 320, seed 317, best epoch 3/4) | **0,9313** | **0,9312** | **0,9313** | **0,9299 / 0,9325** | **0,0875** | **Vượt bài báo gốc (+2,13% Acc, +3,12% F1)** nhờ dùng `DeBERTa-v3-base` (RTD) + linear warmup 10% + AdamW `lr=2e-5` + chuẩn hoá văn bản. Xác nhận code tái lập chính xác! |
| **Nhóm — Bản (a) `text_only`** | S1 `val` (seed 317) | *(chờ T3 — Task 33)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | Chỉ văn bản (`train` 34.275 dòng S1) |
| **Nhóm — Bản (b) `text_meta`** | S1 `val` (seed 317) | *(chờ T3 — Task 33)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | Văn bản + `review_title`, `n_helpful`, `n_photos` |

---

## 5. Truy vết tái lập & Chi phí GPU thực tế (Kaggle Tesla T4 15,64 GB)

- **Benchmark 100 bước trên S1 train (`L=256, B=16×1, fp16`, seed 317 — từ `ID_23_t2_benchmark_100steps.ipynb`):**
  - Thời gian 100 bước: **`37,76` giây** | VRAM đỉnh: **`6,94` GB**
  - Ước lượng 1 epoch/fold S1 (27.420 dòng): **`10,79` phút** | 1 fold (3 epoch): **`0,59` giờ** | 5-fold OOF + full-train: **`3,71` giờ**
- **Lượt chạy đối chiếu OpSpam (`ID_23_t2_deberta_v3_opspam.ipynb`):**
  - `run_id`: `T23-deberta-v3-opspam-f0` · Thời gian tổng (4 epoch): `157,8` giây (~2,6 phút) · Best epoch: `3`
  - `checkpoint_sha256` (`best_checkpoint.pt`): `a1ccceb8d908ab57b0a693ab653ad4a25923cb566cb6b9a6a5bd6767d1065723`
  - Artifact đầu ra: `T23-deberta-v3-opspam-f0_opspam_val_preds.parquet` (320 dòng), `checkpoint_lock_entry.json`, `nhat_ky_row.csv`.
