# Phiếu tái lập Tầng 2 — Phương pháp #2 (ML Cổ điển): Hybrid Feature Engineering + `CalibLinearSVC` / `LightGBM` (Optuna)

- **Mã phương pháp (Bảng 6.2):** `#2` (Nhánh ML cổ điển — Kế thừa kinh điển: `#2a CalibLinearSVC` & `#2b LightGBM`)
- **Người phụ trách:** Khánh (Task 22 → hoàn thiện S1 & Optuna 50 lượt ở Task 32)
- **Công trình nền tảng:**
  - **Ott, Choi, Cardie & Hancock (ACL 2011):** *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*
  - **Jindal & Liu (WSDM 2008):** *Opinion Spam and Analysis*
  - **Rayana & Akoglu (KDD 2015):** *Collective Opinion Spam Detection: Bridging Review Networks and Metadata (`SpLite`)*

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài** bằng `scikit-learn` / `LightGBM` / `Optuna` (Ott 2011 dùng SVMlight/LIWC không mở mã nguồn phần trích đặc trưng LIWC; Jindal & Liu 2008 và Rayana & Akoglu 2015 không có repo Python tương thích trực tiếp với lược đồ S1).
- **Mã khởi động (Task 22):** Cell 4 & Cell 6 trong `03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb`.
- **Module hoàn chỉnh (Task 32):** `03_SourceCode/src/models/tier2/features.py` (22 đặc trưng `PSYLING_SPLITE_TEXT_COLS` + 5 tương tác `SPLITE_META_INTERACT_COLS`) và `03_SourceCode/src/models/tier2/ml_hybrid.py` (`HybridCalibratedSVCClassifier`, `HybridLGBMClassifier`, `run_optuna_hybrid_lgbm`), chạy đầy đủ trong `03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb`.

---

## 2. Cấu hình trong các bài báo gốc
- **Ott et al. (2011):** Biểu diễn văn bản bằng Unigram + Bigram + 80 chiều đặc trưng tâm lý-ngôn ngữ `LIWC`, phân loại bằng `Linear SVM` / `Naive Bayes`, đánh giá `5-fold CV` lồng theo từng cụm khách sạn trên Ott Corpus (`1.600` review).
- **Jindal & Liu (2008):** Đặc trưng cặp review/sản phẩm (độ dài, tỷ lệ chữ hoa, con số, độ tương đồng tiêu đề–nội dung — loại bỏ hành vi cấp sản phẩm bị cấm gây rò rỉ).
- **SpLite (Rayana & Akoglu, 2015):** Phân nhóm đặc trưng hành vi review (nổi bật về độ dài, tính cực đoan ngôn ngữ, mức hữu ích, ảnh đính kèm; bỏ `rating` vì S1 cố định `5 sao`).

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Ràng buộc dữ liệu S1 |
|---|---|
| **Thay `LIWC` bản quyền bằng bộ 22 đặc trưng `PsyLing + SpLite` mở (`features.py`)** | `LIWC` là từ điển thương mại; từ bản 19 chiều ở Task 22 mở rộng lên 22 cột `PSYLING_SPLITE_TEXT_COLS` (đại từ ngôi 1 số ít/số nhiều, ngôi 2/3, phủ định, từ chỉ thời gian dùng thật, không gian, cực đoan, từ loại trừ, tỷ lệ chữ hoa/ALL-CAPS/số/dấu câu/`TTR`) + 5 tương tác `SPLITE_META_INTERACT_COLS` cho bản `text_meta`, bảo đảm tái lập 100% miễn phí trên CPU. |
| **Bỏ toàn bộ đặc trưng cấp sản phẩm thô hoặc bị rò ở S1 (`asin`, số review/SP, `review_date`, `vp`, `rating`)** | `S1` gán nhãn ở mức sản phẩm (`0/1.898` sản phẩm có cả 2 nhãn), `vp` trống 100%, `rating = 5` hằng số, `review_date` có AUC `0,70` theo luật lấy mẫu chiến dịch (`NGUON.md`). Bản **`text_only`** chỉ dùng `TF-IDF/SVD-96 + PsyLing/SpLite`; bản **`text_meta`** chỉ dùng thêm `review_title`, `n_helpful`, `n_photos`, độ dài, `title_missing`, `helpful_missing` qua `src.serve.preprocess.preprocess`. |
| **Tách hệ số nhánh `dense_weight = 0.25` cho `CalibLinearSVC` (`max_iter=5000`) & tối ưu `LightGBM` bằng Optuna 50 lượt (`TPESampler(seed=317)`)** | Trên Task 22, ghép thẳng `StandardScaler(PsyLing)` với TF-IDF L2-norm khiến `LinearSVC(max_iter=1000)` gặp `ConvergenceWarning`. Task 32 giảm tỷ trọng nhánh dày (`0.25`), tăng `max_iter=5000` cho PP `#2a`, đồng thời dùng PP `#2b Hybrid LGBM` kết hợp `SVD-96` (`word 1-2g` + `char 3-5`) + `22` đặc trưng `PsyLing/SpLite` + `11` đặc trưng `MetaS1` (tổng `118d text_only`, `153d text_meta`), dò 50 thử nghiệm Optuna (`scale_pos_weight` xử lý lệch `73,3% / 26,7%`), kèm bản đối chứng hiệu chỉnh `spw = 1.0`. |
| **Độ đo chính là `Macro-F1`, `Balanced Acc`, `PR-AUC`, `FPR tố oan`, `ECE`** | Tập S1 lệch lớp mạnh (đoán toàn Giả đã đạt Accuracy `73,3%`), khác với Ott Corpus cân bằng `50/50`. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Task 22 Ott vs Task 32 S1)

| Bộ dữ liệu & Thiết lập | Độ đo chính | Kết quả bài báo gốc | Kết quả nhóm (đã chạy thật) | Ghi chú & Giải thích chênh lệch |
|---|---|---|---|---|
| **Ott Corpus (`1.600` review), 5-fold StratifiedCV** — `TF-IDF(1-2g) + LinearSVC` | Accuracy / F1 | Ott 2011: **Acc `89,6%`** (bigram SVM); **`89,8%`** (LIWC+bigram) | **Acc `88,88%` \| F1 `0,8901` \| ROC-AUC `0,9581` \| PR-AUC `0,9606`** | Khớp rất sát bài gốc (chênh `< 0,8` điểm % dù chưa dùng LIWC). |
| **Ott Corpus (`1.600` review), 5-fold GroupKFold (`hotel`)** — `TF-IDF(1-2g) + LinearSVC` | Accuracy / F1 | — | **Acc `88,75%` \| F1 `0,8876` \| ROC-AUC `0,9543`** | Không rò tên khách sạn vẫn giữ vững `88,75%`. |
| **S1 `val` (Task 32 — PP `#2a` Hybrid `CalibLinearSVC`, Bản a `text_only`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_only`: `0,56923 / 0,57112 / 79,93% / 0,84696`* | **OOF `0,64754` \| Val `0,58959` \| BalAcc `0,58492` \| FPR `74,92%` \| PR-AUC `0,84311` \| ECE `0,03239`** | Vượt T14 có ý nghĩa thống kê (`Δ=+0,02035`, `CI95=[+0,0028, +0,0337]`); tại ngưỡng `OOF_t*=0,63` đạt **`Val F1=0,63135`, `FPR=55,72%`**. |
| **S1 `val` (Task 32 — PP `#2a` Hybrid `CalibLinearSVC`, Bản b `text_meta`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_meta`: `0,60900 / 0,60054 / 71,91% / 0,86095`* | **OOF `0,62992` \| Val `0,56404` \| BalAcc `0,56736` \| FPR `80,64%` \| PR-AUC `0,85201` \| ECE `0,01684`** | Xác suất hiệu chỉnh rất tốt (`ECE=0,01684`) nhưng cắt cứng `0,50` bị kéo về lớp đa số Giả; khi quét ngưỡng `OOF_t*=0,64` nhảy lên **`Val F1=0,62929`, `FPR=57,41%`**. |
| **S1 `val` (Task 32 — PP `#2b` Hybrid `LightGBM Optuna#50`, Bản a `text_only`, Trial `#30`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_only`: `0,56923` \| FPR `79,93%`* | **OOF `0,66914` \| Val `0,64174` \| BalAcc `0,65056` \| FPR `46,63%` \| PR-AUC `0,85048` \| ROC-AUC `0,70492` \| ECE `0,14869`** | **Vượt T14 mạnh (`Δ=+0,07251`, `CI95=[+0,0155, +0,1210]`, `Sig=True`), giảm `FPR` tới `-33,30` điểm %!** Chênh so với Ott `88,88%` do đặc thù S1 (100% 5 sao, chia tách `asin` không rò tên khách sạn/sản phẩm, nhiễu nhãn chiến dịch). |
| **S1 `val` (Task 32 — PP `#2b` Hybrid `LightGBM Optuna#50`, Bản b `text_meta`, Trial `#5`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_meta`: `0,60900` \| FPR `71,91%`* | **OOF `0,67749` \| Val `0,64786` \| BalAcc `0,65561` \| FPR `46,53%` \| PR-AUC `0,86178` \| ROC-AUC `0,71568` \| ECE `0,16083`** | `Δ=+0,03885` (`CI95=[-0,0044, +0,0766]`, giảm `FPR -25,38%`); **ứng viên Top-2 cho Task 39** & giải thích SHAP Task 45. |
| **S1 `val` (Task 32 — PP `#2b` `Hybrid LightGBM Calibrated spw=1.0`, Bản b `text_meta`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Đối chứng hiệu chỉnh phục vụ Task 35 (Lâm)* | **OOF `0,65321` \| Val `0,60568` \| BalAcc `0,59807` \| FPR `73,85%` \| PR-AUC `0,86242` \| ROC-AUC `0,71616` \| ECE `0,02754`** *(OOF ECE `0,0038`)* | Giữ độ tin cậy xác suất rất tốt (`ECE=0,0275`); tại `OOF_t*=0,65` đạt **`Val F1=0,64169`, `FPR=58,84%`**. |

- **Artifact Task 32:** Checkpoints `t2_hybrid_svc_{text,meta}.joblib`, `t2_hybrid_lgbm_optuna_{text,meta}.joblib`, `t2_hybrid_lgbm_cal_meta.joblib` trong `05_Model/tier2/`; bảng Optuna `06_Results/b6_mo_hinh/id32_outputs/optuna_trials_lgbm_text_{only,meta}.csv` & `oof_t2_hybrid_*.parquet` / `val_t2_hybrid_*.parquet`.
