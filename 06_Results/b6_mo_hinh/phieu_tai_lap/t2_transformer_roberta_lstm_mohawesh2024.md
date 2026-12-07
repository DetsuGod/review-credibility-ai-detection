# Phiếu tái lập — Tầng 2 (PP 5): `RoBERTa-base + Enhanced LSTM`

> **Mã phương pháp:** `T2_ROBERTA_LSTM` · **Người phụ trách:** Vũ Đình Hải · **Task:** 23 (đối chiếu bài gốc & đo GPU) → **33 (ĐÃ HOÀN THÀNH bản `v1-opspam` & `v1-deception`)** → bàn giao OOF/Val cho Task 35 & 37

---

## 1. Thông tin bài báo gốc & nguồn mã

- **Bài báo chính:** Mohawesh, R., Salameh, H. B., Jararweh, Y., Alkhalaileh, M., & Maqsood, S. (2024). *Fake review detection using transformer-based enhanced LSTM and RoBERTa*. **International Journal of Cognitive Computing in Engineering** (Elsevier, Q1), 5, 250–258.
  - **DOI / PDF (Open Access):** https://doi.org/10.1016/j.ijcce.2024.06.001
- **Bài tham khảo bổ trợ:** Shahariar et al. (2024), *Bengali fake reviews: A benchmark dataset and detection system* (**Neurocomputing**, Elsevier Q1, DOI: https://doi.org/10.1016/j.neucom.2024.127732).
- **Nguồn code tái lập:** PyTorch + Hugging Face `transformers` (`roberta-base` + 2-layer BiLSTM `hidden=256` + Masked Attention Pooling + LayerNorm + Dropout `0.2`, tổng **128.326.403 tham số**) chạy trên Kaggle Tesla T4.
- **Notebook chứng minh (có đầy đủ output):**
  - Task 23 (đối chiếu bài gốc & benchmark 100 bước): `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb`, `03_SourceCode/kaggle/ID_23_t2_roberta_lstm_opspam.ipynb`
  - **Task 33 (bản `v1` chính thức):** `03_SourceCode/kaggle/ID_33_t2_roberta_lstm_v1.ipynb`

---

## 2. Thiết lập trong bài báo gốc

| Thành phần | Cấu hình bài báo gốc (Mohawesh et al., 2024) |
|---|---|
| Kiến trúc | `RoBERTa` trích xuất chuỗi vector ngữ cảnh → tầng `Enhanced LSTM` (BiLSTM tăng cường regularization) → phân loại nhị phân + giải thích SHAP |
| Dữ liệu gốc | OpSpam (1.600 review khách sạn) và Deception dataset |
| Đầu vào | Văn bản review (`text`) |
| Kết quả bài báo | **OpSpam:** Accuracy = `96,03%`, Precision = `91,48%`, Recall = `99,31%`, F1 = `95,36%`; **Deception dataset:** Accuracy = `93,15%` |

---

## 3. Các điểm khác bài gốc & lý do (cập nhật theo Quyết định đổi dữ liệu `05–06/12/2026`)

| Hạng mục | Khác biệt của nhóm | Lý do kỹ thuật / ràng buộc đồ án |
|---|---|---|
| **Cơ chế tổng hợp chuỗi** | `2-layer BiLSTM (hidden=256)` + `Masked Attention Pooling` + `LayerNorm` + `Dropout(0.2)` | Giữ tín hiệu toàn chuỗi review và che hoàn toàn token padding theo `attention_mask`. |
| **Differential Learning Rate** | `lr_backbone ∈ {1e-5, 2e-5, 3e-5}` và `lr_head = 5 × lr_backbone` | Giúp cụm BiLSTM/Attention mới khởi tạo hội tụ đồng bộ với backbone `roberta-base`. |
| **Chế độ đầu vào `text_only` & tách 2 benchmark** | Thuần văn bản 100% qua `normalize_text` khớp `src.serve.preprocess`, không dùng `polarity` đầu vào; tách riêng `v1-opspam` và `v1-deception`, **không mở `test.parquet`** | Tuân thủ Quyết định `05–06/12/2026` (`KE_HOACH_DOI_DU_LIEU_T2.md`) và khóa chia cụm theo khách sạn (`entity`) chống rò rỉ. |
| **Lưới siêu tham số nhỏ** | 6 cấu hình (`lr ∈ {1e-5, 2e-5, 3e-5}` × `max_len ∈ {256, 512}`, 4 epoch, warmup 10%, `batch_eff=16`), chọn trên `val` riêng từng bộ | Đúng yêu cầu Task 33, giữ đầy đủ bảng lưới trong `id33_outputs/grid_*.csv`. |
| **Tách bước giải thích SHAP** | Tách SHAP sang Task 45 (T5) | Đúng phân chia tiến độ của đồ án. |

---

## 4. Bảng đối chiếu kết quả (Bài báo gốc vs Task 23 vs Task 33 `v1`)

| Thiết lập | Tập đánh giá | Accuracy | Macro-F1 | Balanced Acc | F1 (`Giả` / `Thật`) | ROC-AUC / PR-AUC | FPR tố oan | ECE | Ghi chú / Giải thích chênh lệch |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Bài báo gốc** (Mohawesh et al., 2024) | OpSpam (1.600) / Deception | `0,9603` / `0,9315` | `0,9536` / — | — | — | — | — | — | Chia ngẫu nhiên (không tách khách sạn) nên dễ rò đặc trưng khách sạn hơn split của nhóm. |
| **Task 23 (đối chiếu 1 fold gốc)** | OpSpam fold 0 (`1.280 / 320`, seed 317) | `0,9250` | `0,9250` | `0,9250` | `0,9245 / 0,9255` | — | `6,88%` | — | Xác nhận kiến trúc hoạt động ổn định trên 80/20 chuẩn bài báo. |
| **Task 33 — `v1-opspam` OOF** | 5-fold OOF (`N=959`, `lr=3e-5, L=512, ep=2`) | **`0,89468`** | **`0,89448`** | `0,89464` | `0,8991 / 0,8899` | **`0,9619 / 0,9590`** | `14,82%` | `0,08140` | Rất mạnh trên 5-fold OOF (đứng #2, chỉ sau Qwen2.5-3B `0,9030`). |
| **Task 33 — `v1-opspam` Val** | `val` (`N=319`, `ott_fold=1`, **CI95 `[0,7885, 0,8665]`**) | `0,83072` | `0,82728` | `0,83029` | `0,8517 / 0,8029` | `0,9552 / 0,9563` | `30,82%` | `0,16622` | `ROC-AUC = 0,9552` rất cao nhưng xác suất lệch mạnh về lớp `Giả` trên đúng 4 khách sạn của `fold 1` (`FPR 30,82%`, `neg F1 = 0,7788`). |
| **Task 33 — `v1-opspam` 4-fold Ott CV** | `train+val` sạch (`N=1.278`, folds `{1,2,4,5}`, bỏ fold 3 `test`) | `0,88727` | `0,88620 ± 0,04993` | — | — | — | `15,85%` | — | `f1=0,8172, f2=0,8871, f4=0,9062, f5=0,9343` — phương sai giữa cụm khách sạn lớn (`±0,050`), riêng fold 1 khó nhất với kiến trúc này. |
| **Task 33 — Cross-domain** | Train `v1-opspam` → Val `Deception` `rest+doc` (`N=191`, 0 trùng) | `0,74346` | `0,72279` | — | — | `0,8907 / 0,9018` | `55,00%` | — | `restaurant = 0,7917`, `doctor = 0,6406`; nhạy cảm với dịch chuyển miền & lệch ngưỡng. |
| **Task 33 — `v1-deception` OOF** | 5-fold OOF (`N=1.701`, `lr=3e-5, L=256, ep=3`) | `0,87596` | `0,87129` | `0,86724` | `0,8958 / 0,8468` | `0,9301 / 0,9323` | `18,92%` | `0,05439` | Ổn định và hiệu chỉnh OOF tốt (`ECE = 0,0544`). |
| **Task 33 — `v1-deception` Val** | `val` (`N=566`, **CI95 `[0,8445, 0,9001]`**) | **`0,87633`** | **`0,87266`** | `0,87101` | `0,8943 / 0,8511` | `0,9466 / 0,9579` | `16,32%` | `0,10297` | **Đứng #2 trên `v1-deception`!** Đặc biệt xuất sắc ở miền **`doctor` (`0,91892` — cao nhất cả 3 PP)**, `restaurant = 0,8871`, `hotel = 0,8557`. Chỉnh ngưỡng OOF `t=0,860` đạt `0,87927` (`FPR 12,13%`). |

- **Tách lỗi theo cực tính (`v1-opspam` val):** `neg (n=159): Macro-F1 = 0,77881, FPR = 39,24%` · `pos (n=160): Macro-F1 = 0,87374, FPR = 22,50%`.
- **Tách lỗi theo khách sạn (`v1-opspam` val):** `monaco 0,89793`, `james 0,81947`, `hilton 0,80889`, `sofitel 0,78174`.
- **Giải thích chênh lệch so với Mohawesh et al. (2024):** Bài báo gốc công bố `96,03%` Acc (OpSpam) và `93,15%` Acc (Deception) trên chia ngẫu nhiên (cho phép cùng khách sạn xuất hiện ở cả `train` và `test`), còn nhóm áp dụng chia nhóm sạch theo khách sạn (`ott_fold`, bỏ `fold 3` làm `test`) chỉ còn `959` mẫu train OpSpam — và ngay trên các fold thuận lợi (`f4 = 0,9062`, `f5 = 0,9343`), mô hình đã tiệm cận sát kết quả bài báo.

---

## 5. Truy vết tái lập & Khóa checkpoint (Task 33 `v1`)

- **Môi trường:** Kaggle GPU Tesla T4 (`15,64 GB` VRAM), `seed = 317`, AMP `fp16`.
- **Checkpoint `v1-opspam`:** `best_t2_roberta_lstm_Hai_20261207_task33_v1opspam.pt` (`489,60 MB`, Google Drive `05_Model/tier2/`)
  - **SHA-256:** `3b1ce63754bec4b5bcfc6f403f80cd97620499f2a4b0cdc31195aff1741df35f`
- **Checkpoint `v1-deception`:** `best_t2_roberta_lstm_Hai_20261207_task33_v1deception.pt` (`489,60 MB`, Google Drive `05_Model/tier2/`)
  - **SHA-256:** `3c0ee0ffb3b8dbb1b55c87f056f4f7796e2d2f7c68b10bc2b662f268e7168703`
- **Tokenizer & dự đoán bàn giao (Google Drive):** `tokenizer_t2_roberta_lstm_Hai_20261207_task33_v1.zip` (`05_Model/tier2/`) và 5 file `.parquet` (`06_Results/b6_mo_hinh/`).
- **Nhật ký thực nghiệm:** 5 dòng `T33_t2_roberta_lstm_*` trong `06_Results/nhat_ky_thuc_nghiem.csv`.
- **Vai trò tiếp theo:** Không chọn vào Top-2 cho Task 40 trên `v1-opspam` (do phương sai theo khách sạn cao hơn `DeBERTa-v3`), nhưng **rất giá trị cho Stacking (Task 37)** nhờ OOF OpSpam cao (`0,8945`) và dẫn đầu miền `doctor` (`0,9189`) trên `v1-deception`.
