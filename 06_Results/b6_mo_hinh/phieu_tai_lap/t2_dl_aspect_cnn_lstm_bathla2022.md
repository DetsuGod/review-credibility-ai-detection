# Phiếu tái lập Tầng 2 — Phương pháp #5 (DL phụ trợ thuần văn bản): `Aspect–Sentiment CNN–LSTM` (Bathla et al., NCAA 2022)

- **Mã phương pháp (Bảng 6.2):** `#5` (DL lai thuần văn bản nhẹ — ứng viên phụ trợ không dùng pretrained Transformer lớn)
- **Người phụ trách:** Khánh (Task 22 bản `v1`: `5-fold OOF + Val` trên `v1_opspam` & `v1_deception` CPU → mở rộng `GloVe + Aspect-SentiWordNet` Kaggle GPU ở Task 32)
- **Bài báo gốc:** Bathla, G., Singh, P., Singh, R. K., Cambria, E., & Tiwari, R. (2022). *Intelligent fake reviews detection based on aspect extraction and analysis using deep learning*. Neural Computing and Applications, 34, 20213–20229. DOI: `https://doi.org/10.1007/s00521-022-07531-8` (`bathla2022.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài bằng PyTorch** (bài dùng Keras 2.3.0, không công bố repo GitHub riêng).
- **Module chuẩn hóa & chạy bản `v1`:** [aspect_cnn_lstm.py](../../../03_SourceCode/src/models/tier2/aspect_cnn_lstm.py) & [repro_v1.py](../../../03_SourceCode/src/models/tier2/repro_v1.py) (`BathlaCNNLSTMNet`, `AspectCNNLSTMClassifier`), kiểm chứng trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](../../../03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb).
- **Notebook Kaggle GPU T4 mở rộng `Aspect/SentiWordNet + GloVe` (Task 32):** `03_SourceCode/kaggle/ID_32_t2_dl_bathla_cnn_lstm_kaggle.ipynb`.

---

## 2. Cấu hình trong bài báo gốc
- **Trích xuất khía cạnh & cực tính:** Tiền xử lý NLTK (`POS tagging` tách danh từ/cụm danh từ làm *aspect*; tính từ/trạng từ/động từ tra `SentiWordNet` lấy *aspect polarity*), mã hóa bằng `GloVe`.
- **Kiến trúc mạng lai CNN–LSTM:**
  - `Conv1D(filters=32, kernel=3, ReLU)` → `MaxPool1D(2)` → `Dropout(0.25)`
  - `Conv1D(filters=64, kernel=3, ReLU)` → `Dropout(0.25)` → `MaxPool1D(2)`
  - `Conv1D(filters=64, kernel=2, ReLU)` → `LSTM(50 memory units, Dropout=0.25)` → `Dense + Softmax`
  - Optimizer `Adam`, `binary_crossentropy`, `40 epoch`.
- **Dữ liệu gốc:** Ott (`1.600` review) và Yelp Filter Restaurant (`58.517` review, `14,3%` giả), chia `80:20` ở các ngưỡng kích thước `20/40/60/80%`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Ràng buộc dữ liệu `v1` (`06/12/2026`) |
|---|---|
| **Chuẩn hóa lỗi font kích thước kernel `393`, `292` trong PDF sang `Conv1D` kernel `3` và `2`** | File PDF xuất lỗi dấu `×` thành `393` (`3×3`) và `292` (`2×2`); với chuỗi 1D văn bản, cài chuẩn `Conv1d(kernel_size=3)` và `Conv1d(kernel_size=2)` theo đúng tên tầng trong kiến trúc. |
| **Thống nhất lớp dương = `Giả` (`1`) & thuần văn bản `feature_mode="text_only"`** | Bảng 4 bài gốc quy ước `Fake = Negative`; để đồng bộ với `src/eval/`, chuẩn hóa logit về `p = P(Gia) ∈ [0, 1]`. Không dùng `polarity` hay metadata làm đầu vào (`KE_HOACH_DOI_DU_LIEU_T2.md`). |
| **Chạy full 5-fold OOF + Val trên CPU với embedding từ đầu (`60,32s` & `105,17s`); giữ `GloVe + NLTK SentiWordNet + 40 epoch` cho Kaggle GPU ở Task 32** | Cấu hình chạy thật trên `v1` dùng `max_len=160, embed_dim=64, dropout=0.25, lr=2e-3, epochs=15` (`pos_weight` theo tỷ lệ lớp trên `v1_deception`). Kết quả scratch trên tập `959–1.701` mẫu thấp hơn hẳn mô hình dùng pretrained `GloVe` + trích khía cạnh; đây là điểm kiểm chứng quan trọng cho việc có giữ hay loại `#5` ở vòng nâng cấp Kaggle T4. |

---

## 4. Bảng đối chiếu kết quả (`v1` Task 22 — Bản mới 06/12/2026)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc / Baseline | Kết quả nhóm (đã chạy thật, `seed=317`) | Ghi chú |
|---|---|---|---|---|
| **Ott (`1.600` review), Split 8:2** *(đối chiếu lịch sử CPU embedding từ đầu)* | Accuracy / Prec / F1 | Bathla 2022 (`80%` sample): **Acc `95,5%` \| Prec `89,5%` \| F1 `87,0%`** | **Acc `70,62%` \| Prec `79,46%` \| Recall `55,62%` \| F1 `0,6544` \| ROC-AUC `0,7589`** | Chênh rõ do thiếu pretrained `GloVe` & bước trích `Aspect-SentiWordNet`. |
| **`v1_opspam` OTT 4-fold sạch (`folds [1,2,4,5]`, `N=1.278`)** | Mean Macro-F1 ± std | *Kiểm tra 4-fold không chạm `fold 3`* | **`0,5289 ± 0,0810`** *(Acc TB `0,5462`)* | Kiến trúc `Conv1D + MaxPool + LSTM` học từ đầu không hội tụ ổn định khi tập train chỉ ~959 mẫu. |
| **`v1_opspam` (`N=959 train / 319 val`, `text_only`, CPU `60,32s`)** | Macro-F1 / AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,8527` \| FPR `15,09%`* | **OOF `0,5500` \| Val `0,6297` (`CI95 [0,5787, 0,6786]`) \| BalAcc `0,6300` \| AUC `0,6533` \| FPR `40,25%` \| ECE `0,2442`** | Kém T14 rõ rệt (`Δ=-0,2230`, `sig=True`); mất ổn định giữa các fold do cỡ mẫu nhỏ và không có `GloVe`. |
| **`v1_deception` (`N=1.701 train / 566 val`, `text_only`, CPU `105,17s`)** | Macro-F1 / AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,7508` \| FPR `47,70%`* | **OOF `0,6407` \| Val `0,6427` (`CI95 [0,6009, 0,6792]`) \| BalAcc `0,6438` \| AUC `0,6658` \| FPR `55,65%` \| ECE `0,1960`** | Kém T14 (`Δ=-0,1081`, `sig=True`), thấp nhất trong 6 mô hình Task 22; `hotel 0,6504` / `rest 0,6313` / `doctor 0,6122`. |
| **Cross-Domain (`Train v1_opspam → Non-OpSpam v1_deception val, N=247`)** | Macro-F1 / AUC / FPR | *Kiểm tra tổng quát chéo miền* | **`0,5172` \| `AUC 0,5745` \| `FPR 40,00%`** (`Rest 0,5747`, `Doc 0,4774`, `Hotel Emp 0,3563`) | Không tổng quát chéo miền ở cấu hình học nhúng từ đầu. |
| **Task 32 Optuna 20 trials (`v1_opspam` & `v1_deception`, scratch CPU `text_only`)** | Val Macro-F1 / PR-AUC / FPR / ECE | *Bathla 2022 (GloVe): Acc `95,5%`, F1 `87,0%`* | **`v1_opspam`: OOF `0,6271` \| Val `0,6995` (`PR 0,7207`, `FPR 38,99%`)**<br>**`v1_deception`: OOF `0,6549` \| Val `0,7430` (`PR 0,8060`, `FPR 31,80%`)** | Tăng `+0,070` (`opspam`) và `+0,100` (`deception`) sau tinh chỉnh Optuna, nhưng xếp #6 do học từ đầu thiếu pretrained `GloVe`. |

- **Artifact Task 22 & 32 (`v1`):** `tier2_task22_v1_summary.json`, `tier2_task32_v1_summary.json`, `optuna_trials_v1_*_pp5_cnn_lstm.csv`; `.joblib` khóa SHA-256 trong `05_Model/tier2/checkpoint_lock.json` (`291c245618fa` / `d38279526e94`).
