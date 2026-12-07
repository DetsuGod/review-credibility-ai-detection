# Phiếu tái lập Tầng 2 — Phương pháp #2 (ML Cổ điển): Hybrid Feature Engineering + `CalibLinearSVC` / `LightGBM` (Optuna)

- **Mã phương pháp (Bảng 6.2):** `#2` (Nhánh ML cổ điển — Kế thừa kinh điển: `#2a CalibLinearSVC` & `#2b LightGBM`)
- **Người phụ trách:** Khánh (Task 22 bản `v1` → tối ưu Optuna trên `v1_opspam` & `v1_deception` ở Task 32)
- **Công trình nền tảng:**
  - **Ott, Choi, Cardie & Hancock (ACL 2011):** *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*
  - **Jindal & Liu (WSDM 2008):** *Opinion Spam and Analysis*
  - **Rayana & Akoglu (KDD 2015):** *Collective Opinion Spam Detection: Bridging Review Networks and Metadata (`SpLite`)*

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài** bằng `scikit-learn` / `LightGBM` / `Optuna` (Ott 2011 dùng SVMlight/LIWC không mở mã nguồn phần trích đặc trưng LIWC; Jindal & Liu 2008 và Rayana & Akoglu 2015 không có repo Python tương thích trực tiếp với lược đồ S1).
- **Mã chuẩn hóa (Task 22 `v1`):** `03_SourceCode/src/models/tier2/repro_v1.py`, [features.py](../../../03_SourceCode/src/models/tier2/features.py) (22 đặc trưng `PSYLING_SPLITE_TEXT_COLS`), [ml_hybrid.py](../../../03_SourceCode/src/models/tier2/ml_hybrid.py) (`HybridCalibratedSVCClassifier`, `HybridLGBMClassifier`), kiểm chứng trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](../../../03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb).
- **Mở rộng Tuning (Task 32):** `run_optuna_hybrid_lgbm` trong `03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb` (chạy tiếp trên `v1_opspam` & `v1_deception`).

---

## 2. Cấu hình trong các bài báo gốc
- **Ott et al. (2011):** Biểu diễn văn bản bằng Unigram + Bigram + 80 chiều đặc trưng tâm lý-ngôn ngữ `LIWC`, phân loại bằng `Linear SVM` / `Naive Bayes`, đánh giá `5-fold CV` lồng theo từng cụm khách sạn trên Ott Corpus (`1.600` review).
- **Jindal & Liu (2008):** Đặc trưng cặp review/sản phẩm (độ dài, tỷ lệ chữ hoa, con số, độ tương đồng tiêu đề–nội dung — loại bỏ hành vi cấp sản phẩm bị cấm gây rò rỉ).
- **SpLite (Rayana & Akoglu, 2015):** Phân nhóm đặc trưng hành vi review (nổi bật về độ dài, tính cực đoan ngôn ngữ, mức hữu ích, ảnh đính kèm; bỏ `rating` vì S1 cố định `5 sao`).

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Ràng buộc dữ liệu `v1` (`06/12/2026`) |
|---|---|
| **Thay `LIWC` bản quyền bằng bộ 22 đặc trưng `PsyLing + SpLite` mở (`features.py`)** | `LIWC` là từ điển thương mại; dùng 22 cột `PSYLING_SPLITE_TEXT_COLS` thuần văn bản (đại từ ngôi 1 số ít/số nhiều, ngôi 2/3, phủ định, từ chỉ thời gian, không gian, cực đoan, từ loại trừ, tỷ lệ chữ hoa/ALL-CAPS/số/dấu câu/`TTR`) bảo đảm tái lập 100% miễn phí trên CPU. |
| **Thuần văn bản 100% (`feature_mode="text_only"`), bỏ metadata & `polarity` khỏi đầu vào** | Tuân thủ `KE_HOACH_DOI_DU_LIEU_T2.md` Quyết định #2: bỏ toàn bộ `text_meta` (`vp`, `rating`, `product_id`, `review_date`, `review_title`) và **không dùng `polarity`** làm đặc trưng (`polarity` chỉ dùng phân tầng bootstrap & tách lỗi). Tiền xử lý qua `src.serve.preprocess.preprocess`. |
| **Cân bằng nhánh `dense_weight = 0.08` (`CalibLinearSVC`, `max_iter=5000`) & Hybrid SVD (`64 word + 32 char`) cho `LightGBM`** | Ghép thẳng `StandardScaler(PsyLing)` với TF-IDF L2-norm khiến `LinearSVC` dễ chậm hội tụ; đặt `dense_weight = 0.08, C = 1.0` cho `#2a` và `svd_word_k=64, svd_char_k=32` (`n_estimators=250, lr=0.05, num_leaves=23`) cho `#2b`. Tự bật `class_weight="balanced"` trên `v1_deception` (lệch lớp `57,7% Giả / 42,3% Thật`), giữ `None` trên `v1_opspam` (`50/50`). |
| **Đo độc lập 2 benchmark & dùng `Macro-F1`, `Balanced Acc`, `PR-AUC`, `FPR tố oan`, `ECE`** | Tách riêng `v1_opspam` (`959 train / 319 val`) và `v1_deception` (`1.701 train / 566 val`), tuyệt đối không gộp train và không chạm `test.parquet`. |

---

## 4. Bảng đối chiếu kết quả (`v1` Task 22 — Bản mới 06/12/2026)

| Bộ dữ liệu & Thiết lập | Độ đo chính | Kết quả bài báo gốc / Baseline | Kết quả nhóm (đã chạy thật, `seed=317`) | Ghi chú & Giải thích |
|---|---|---|---|---|
| **Ott Corpus (`1.600` review), 5-fold StratifiedCV** — `TF-IDF(1-2g) + LinearSVC` *(bảng đối chiếu lịch sử)* | Accuracy / F1 | Ott 2011: **Acc `89,6%`** (bigram SVM); **`89,8%`** (LIWC+bigram) | **Acc `88,88%` \| F1 `0,8901` \| ROC-AUC `0,9581` \| PR-AUC `0,9606`** | Khớp sát bài gốc dù không dùng LIWC thương mại. *(Lưu ý: chạm `fold 3`, chỉ dùng đối chiếu bài báo trong [ott_ml_cv_results.csv](../id22_outputs/ott_ml_cv_results.csv)).* |
| **Ott Corpus (`1.600` review), 5-fold GroupKFold (`hotel`)** — `TF-IDF(1-2g) + LinearSVC` | Accuracy / F1 | — | **Acc `88,75%` \| F1 `0,8876` \| ROC-AUC `0,9543`** | Không rò tên khách sạn vẫn giữ `88,75%`. |
| **`v1_opspam` OTT 4-fold sạch (`folds [1,2,4,5]`, `N=1.278`) — PP `#2a` / `#2b`** | Mean Macro-F1 ± std | *Đối chiếu bài báo trên phần sạch không chạm test* | **`#2a`: `0,8713 ± 0,0227`** \| **`#2b`: `0,8454 ± 0,0342`** | Ít hơn 1 fold train (~959 mẫu/vòng) nên thấp hơn ~2,5 điểm so với 5-fold toàn phần. |
| **`v1_opspam` (`N=959 train / 319 val`) — PP `#2a` `Hybrid CalibLinearSVC` (`text_only`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,8527` \| AUC `0,9149` \| FPR `15,09%` \| ECE `0,2499`* | **OOF `0,8643` \| Val `0,8483` (`CI95 [0,8091, 0,8835]`) \| BalAcc `0,8493` \| AUC `0,9101` \| PR-AUC `0,9036` \| FPR `23,90%` \| ECE `0,0712`** | Sát sao T14 (`Δ=-0,0044`, `CI95=[-0,0377, +0,0276]`, `sig=False`), giảm mạnh sai lệch xác suất (`ECE` từ `0,2499` xuống `0,0712`). Neg/Pos F1: `0,8341 / 0,8620`. |
| **`v1_opspam` (`N=959 train / 319 val`) — PP `#2b` `Hybrid LightGBM` (`text_only`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,8527`* | **OOF `0,8550` \| Val `0,8082` (`CI95 [0,7668, 0,8491]`) \| BalAcc `0,8086` \| AUC `0,8910` \| PR-AUC `0,8948` \| FPR `24,53%` \| ECE `0,1037`** | `Δ=-0,0445` (`sig=True`); cây quyết định đơn thuần khó khai thác n-gram thưa bằng tuyến tính ở cỡ `959` mẫu. |
| **`v1_deception` (`N=1.701 train / 566 val`) — PP `#2a` `Hybrid CalibLinearSVC` (`text_only`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,7508` \| AUC `0,8873` \| FPR `47,70%` \| ECE `0,1876`* | **OOF `0,8313` \| Val `0,8079` (`CI95 [0,7752, 0,8395]`) \| BalAcc `0,8033` \| AUC `0,8936` \| PR-AUC `0,9216` \| FPR `28,03%` \| ECE `0,1134`** | **Đứng #1 Task 22 trên `v1_deception`! Vượt T14 có ý nghĩa thống kê (`Δ=+0,0571`, `CI95=[+0,0217, +0,0917]`, giảm FPR `-19,67` điểm %)**. Domain: `hotel 0,8017` / `rest 0,8614` / `doctor 0,7755`. |
| **`v1_deception` (`N=1.701 train / 566 val`) — PP `#2b` `Hybrid LightGBM` (`text_only`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,7508` \| FPR `47,70%`* | **OOF `0,8183` \| Val `0,7882` (`CI95 [0,7540, 0,8203]`) \| BalAcc `0,7860` \| AUC `0,8834` \| PR-AUC `0,9109` \| FPR `27,20%` \| ECE `0,0779`** | **Vượt T14 có ý nghĩa thống kê (`Δ=+0,0374`, `CI95=[+0,0014, +0,0751]`)**, nổi bật ở miền `restaurant` (**`0,8999`**). |
| **Cross-Domain (`Train v1_opspam → Chấm ngoài OpSpam trong v1_deception val, N=247`)** | Macro-F1 / AUC / `Rest+Doc` | *Kiểm chứng tổng quát chéo miền* | **`#2a`: `0,7061` (`AUC 0,7653`, `Rest+Doc 0,7632`, `Rest 0,8485`, `Doc 0,6820`)**<br>**`#2b`: `0,6730` (`AUC 0,7702`, `Rest+Doc 0,7487`, `Rest 0,8232`, `Doc 0,6873`)** | Suy giảm rõ khi chuyển sang văn phong bác sĩ (`0,68`) và nhân viên khách sạn (`0,38`), xác nhận cần mô hình đa miền `v1_deception` & Transformer ở Task 23/32. |
| **Task 32 Optuna#50 (`v1_opspam` & `v1_deception`, `text_only`)** | Val Macro-F1 / PR-AUC / FPR / ECE | *T14: `0,8527` (`opspam`), `0,7508` (`deception`)* | **`#2a`: `v1_opspam` OOF `0,8697` \| Val `0,8679` (`PR 0,9222`, `FPR 18,87%`, `ECE 0,0685`); `v1_deception` OOF `0,8480` \| Val `0,8328` (`Δ=+0,0820` vs T14 `sig=True`, `PR 0,9336`, `FPR 23,85%`, `ECE 0,0581`)**<br>**`#2b`: `v1_opspam` `0,8148`; `v1_deception` `0,8028` (`Δ=+0,0520` `sig=True`)** | **PP `#2a` xếp #1 toàn Task 32 trên cả 2 bộ** (`OTT 4-fold 0,8739 ± 0,0204`; Cross-domain `Rest+Doc N=191: 0,7666`), được chọn vào **Top-2 Task 39**. |

- **Artifact Task 22 & 32 (`v1`):** `tier2_task22_v1_summary.json` (`id22_outputs/`), `tier2_task32_v1_summary.json`, `optuna_trials_v1_*.csv` (`id32_outputs/`), và khóa SHA-256 trong `05_Model/tier2/checkpoint_lock.json` (`#2a` `c2beff229b40` / `63333aa7ae28`; `#2b` `9421be9290ec` / `e5d40c77a061`).
