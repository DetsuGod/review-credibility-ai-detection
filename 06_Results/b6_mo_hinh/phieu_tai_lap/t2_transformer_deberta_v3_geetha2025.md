# Phiếu tái lập — Tầng 2 (PP 4): `DeBERTa-v3-base` Fine-tune

> **Mã phương pháp:** `T2_DEBERTA_V3` · **Người phụ trách:** Vũ Đình Hải · **Task:** 23 (đối chiếu bài gốc & đo GPU) → **33 (ĐÃ HOÀN THÀNH bản `v1-opspam` & `v1-deception`)** → 40 (5-seed Top-2 trên `v1-opspam`)

---

## 1. Thông tin bài báo gốc & nguồn mã

- **Bài báo chính:** Geetha, S., Elakiya, E., Sujithra Kanmani, R., & Das, Manas Kamal (2025). *High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm*. **Scientific Reports** (Nature Portfolio, Q1), 15(1), 7445.
  - **DOI / PDF (Open Access):** https://doi.org/10.1038/s41598-025-89453-8
- **Bài nền tảng kế thừa:**
  - Kennedy et al. (2019), *Fact or Factitious? Contextualized Opinion Spam Detection* (ACL 2019 SRW, repo: https://github.com/CPSSD/LUCAS).
  - Catelli et al. (2022), *Deceptive reviews and sentiment polarity: Effective link by exploiting BERT* (ESWA Q1, DOI: https://doi.org/10.1016/j.eswa.2022.118290).
- **Nguồn code tái lập:** PyTorch + Hugging Face `transformers` (`microsoft/deberta-v3-base`, **184.423.682 tham số**) chạy trên Kaggle Tesla T4 (`15,64 GB` VRAM).
- **Notebook chứng minh (có đầy đủ output):**
  - Task 23 (đối chiếu bài gốc & benchmark 100 bước): `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb`, `03_SourceCode/kaggle/ID_23_t2_deberta_v3_opspam.ipynb`
  - **Task 33 (bản `v1` chính thức):** `03_SourceCode/kaggle/ID_33_t2_deberta_v3_v1.ipynb`

---

## 2. Thiết lập trong bài báo gốc

| Thành phần | Cấu hình bài báo gốc (Geetha et al., 2025) |
|---|---|
| Kiến trúc | Pretrained DeBERTa + tầng phân loại nhị phân (tối ưu siêu tham số bằng Monarch Butterfly Optimization — MBO) |
| Dữ liệu gốc | Amazon (21.000), Fake Review (40.000), Deceptive Opinion Spam / OpSpam (1.600) |
| Đầu vào | Văn bản review (`text`) |
| Kết quả bài báo | Trên **OpSpam**: Acc = `91,00%`, P = `91,00%`, R = `90,00%`, F1 = `90,00%` (tổng hợp *Information Fusion* 2026) |

---

## 3. Các điểm khác bài gốc & lý do (cập nhật theo Quyết định đổi dữ liệu `05–06/12/2026`)

| Hạng mục | Khác biệt của nhóm | Lý do kỹ thuật / ràng buộc đồ án |
|---|---|---|
| **Backbone chuẩn hóa** | Dùng `microsoft/deberta-v3-base` (cased, SentencePiece) | Phiên bản v3 (RTD pre-training) giàu ngữ nghĩa hơn v1, giữ chữ hoa/thường theo Catelli et al. (2022). |
| **Chế độ đầu vào `text_only`** | Thuần văn bản 100% qua `normalize_text` khớp `src.serve.preprocess`; **không** dùng `polarity` hay metadata làm đầu vào | Theo Quyết định `05/12/2026` #2 (`KE_HOACH_DOI_DU_LIEU_T2.md`), loại bỏ hoàn toàn rò lối tắt; `polarity` chỉ dùng tách lỗi & bootstrap. |
| **Tách 2 benchmark độc lập** | Train, chọn lưới siêu tham số và đánh giá riêng biệt trên `v1-opspam` (`959/319`) và `v1-deception` (`1.701/566`), **không chạm `test.parquet`** | Tránh trộn phân phối giữa OpSpam đơn miền và Deception đa miền; giữ nguyên khóa split Task 11. |
| **Tinh chỉnh lưới nhỏ thay MBO** | Lưới 6 cấu hình (`lr ∈ {1e-5, 2e-5, 3e-5}` × `max_len ∈ {256, 512}`, 4 epoch, warmup 10%, `batch_eff=16`) chọn theo `Val Macro-F1` | Đúng yêu cầu Task 33, tái lập hoàn toàn với `seed = 317` và phù hợp quota Kaggle T4. |
| **Xử lý mất cân bằng trên `v1-deception`** | Dùng `CrossEntropyLoss` có trọng số lớp nghịch đảo tần suất tính trên từng `train` fold | `v1-opspam` cân bằng (`50/50`), còn `v1-deception` lệch (`57,7% Giả / 42,3% Thật`). |
| **AMP Mixed Precision** | Giữ master weights `float32` + `autocast(fp16)` + gradient clipping `1.0` | Khắc phục lỗi `unscale FP16` trên `transformers` mới và tối ưu tốc độ trên Tesla T4. |

---

## 4. Bảng đối chiếu kết quả (Bài báo gốc vs Task 23 vs Task 33 `v1`)

| Thiết lập | Tập đánh giá | Accuracy | Macro-F1 | Balanced Acc | F1 (`Giả` / `Thật`) | ROC-AUC / PR-AUC | FPR tố oan | ECE | Ghi chú / Giải thích chênh lệch |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Bài báo gốc** (Geetha et al., 2025) | OpSpam (1.600) | `0,9100` | `0,9000` | — | — | — | — | — | 5-fold / 80–20 toàn bộ 1.600 review |
| **Task 23 (đối chiếu 1 fold gốc)** | OpSpam fold 0 (`1.280 / 320`, seed 317) | `0,9313` | `0,9312` | `0,9313` | `0,9325 / 0,9299` | — | `8,75%` | — | Vượt bài gốc `+2,13%` Acc trên thiết lập 80/20 cũ (chỉ dùng đối chiếu code, không dùng chọn mô hình). |
| **Task 33 — `v1-opspam` OOF** | 5-fold OOF (`N=959`, `lr=2e-5, L=256, ep=2`) | `0,86861` | `0,86789` | `0,86854` | `0,8777 / 0,8581` | `0,9452 / 0,9255` | `20,46%` | `0,07768` | Train chỉ còn 12 khách sạn (959 dòng, mỗi fold ~767 dòng) nên thấp hơn thiết lập 1.280 dòng. |
| **Task 33 — `v1-opspam` Val** | `val` (`N=319`, `ott_fold=1`, **CI95 `[0,8416, 0,9089]`**) | **`0,87774`** | **`0,87650`** | `0,87744` | `0,8889 / 0,8641` | **`0,9570 / 0,9513`** | `22,01%` | `0,10394` | Vượt Baseline T14 (`0,8527`) `+2,38%` F1 & vượt `RoBERTa+LSTM` (`0,8273`, `CI95 > 0`). Dịch ngưỡng OOF `t=0,925` đạt **`0,89952`** (`FPR 13,84%`). |
| **Task 33 — `v1-opspam` 4-fold Ott CV** | `train+val` sạch (`N=1.278`, folds `{1,2,4,5}`, bỏ fold 3 `test`) | `0,89045` | **`0,89005 ± 0,00975`** | — | — | — | `15,83%` | — | `f1=0,8834, f2=0,8932, f4=0,8812, f5=0,9024`. Chỉ kém bài gốc ~`1,0%` dù mất hẳn 1 fold (20% dữ liệu train). |
| **Task 33 — Cross-domain** | Train `v1-opspam` → Val `Deception` `rest+doc` (`N=191`, 0 trùng) | `0,75916` | `0,74249` | — | — | `0,9218 / 0,9364` | `52,50%` | — | `restaurant = 0,8331`, `doctor = 0,6309`. Xếp hạng tốt (`AUC 0,922`) nhưng lệch ngưỡng mạnh khi sang miền bác sĩ. |
| **Task 33 — `v1-deception` OOF** | 5-fold OOF (`N=1.701`, `lr=3e-5, L=256, ep=2`) | `0,88066` | `0,87611` | `0,87187` | `0,8999 / 0,8524` | `0,9393 / 0,9449` | `18,50%` | `0,08456` | Mạnh hơn ML/DL Task 22 (`0,8313`) `+4,48%` OOF. |
| **Task 33 — `v1-deception` Val** | `val` (`N=566`, **CI95 `[0,8189, 0,8776]`**) | `0,85866` | `0,84858` | `0,83883` | `0,8876 / 0,8095` | `0,9456 / 0,9509` | `28,87%` | `0,12559` | Theo miền: `restaurant 0,8994`, `doctor 0,8423`, `hotel 0,8369`. Vượt T14 balanced (`0,7943`) `+5,43%` & ML Task 22 (`0,8079`) `+4,07%`. |

- **Tách lỗi theo cực tính (`v1-opspam` val):** `neg (n=159): Macro-F1 = 0,85302, FPR = 26,58%` · `pos (n=160): Macro-F1 = 0,89943, FPR = 17,50%`.
- **Tách lỗi theo khách sạn (`v1-opspam` val):** `hilton 0,89975`, `sofitel 0,87302`, `monaco 0,87175`, `james 0,86074`.
- **Chi tiết lưới siêu tham số:** lưu tại `06_Results/b6_mo_hinh/id33_outputs/grid_{opspam,deception}_t2_deberta_v3.csv`.

---

## 5. Truy vết tái lập & Khóa checkpoint (Task 33 `v1`)

- **Môi trường:** Kaggle GPU Tesla T4 (`15,64 GB` VRAM), `seed = 317`, AMP `fp16`.
- **Checkpoint `v1-opspam`:** `best_t2_deberta_v3_Hai_20261207_task33_v1opspam.pt` (`703,59 MB`, Google Drive `05_Model/tier2/`)
  - **SHA-256:** `b560a5ee264466b10ac342ff9e2b166002764a707bf718954451d0848bcab2d9`
- **Checkpoint `v1-deception`:** `best_t2_deberta_v3_Hai_20261207_task33_v1deception.pt` (`703,59 MB`, Google Drive `05_Model/tier2/`)
  - **SHA-256:** `7aa41e511a6e29c395fe75d4098de00524d7c160edd3f08cd2c2162deb8b0d83`
- **Tokenizer & dự đoán bàn giao (Google Drive):** `tokenizer_t2_deberta_v3_Hai_20261207_task33_v1.zip` (`05_Model/tier2/`) và 5 file `.parquet` (`oof`/`val` OpSpam, `cross`, `oof`/`val` Deception tại `06_Results/b6_mo_hinh/`).
- **Nhật ký thực nghiệm:** 5 dòng `T33_t2_deberta_v3_*` trong `06_Results/nhat_ky_thuc_nghiem.csv`.
- **Kết luận cho Task 40:** Đạt **Hạng 2** trên benchmark chính `v1-opspam`, **đề xuất vào Top-2 chạy 5 seed (`2026–2030`)** ở Task 40.
