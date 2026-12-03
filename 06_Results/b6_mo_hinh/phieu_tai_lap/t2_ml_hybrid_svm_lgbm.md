# Phiếu tái lập Tầng 2 — Phương pháp #2 (ML Cổ điển): Hybrid Feature Engineering + Linear SVM / HistGBDT–LightGBM

- **Mã phương pháp (Bảng 6.2):** `#2` (Nhánh ML cổ điển — Kế thừa kinh điển)
- **Người phụ trách:** Khánh (Task 22 → hoàn thiện S1 & Optuna ở Task 32)
- **Công trình nền tảng:**
  - **Ott, Choi, Cardie & Hancock (ACL 2011):** *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*
  - **Jindal & Liu (WSDM 2008):** *Opinion Spam and Analysis*
  - **Rayana & Akoglu (KDD 2015):** *Collective Opinion Spam Detection: Bridging Review Networks and Metadata (`SpLite`)*

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài** bằng `scikit-learn` / `LightGBM` / `Optuna` (Ott 2011 dùng SVMlight/LIWC không mở mã nguồn phần trích đặc trưng LIWC; Jindal & Liu 2008 và Rayana & Akoglu 2015 không có repo Python tương thích trực tiếp với lược đồ S1).
- **Mã khởi động của nhóm:** Cell 4 & Cell 6 trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb) (bộ trích xuất 19 đặc trưng tâm lý–ngôn ngữ + `CalibratedClassifierCV(LinearSVC)` + `TruncatedSVD` + `HistGradientBoostingClassifier`).
- **Thư mục module mục tiêu (Task 32):** `03_SourceCode/src/models/tier2/ml_hybrid.py`

---

## 2. Cấu hình trong các bài báo gốc
- **Ott et al. (2011):** Biểu diễn văn bản bằng Unigram + Bigram + 80 chiều đặc trưng tâm lý-ngôn ngữ `LIWC`, phân loại bằng `Linear SVM` / `Naive Bayes`, đánh giá `5-fold CV` lồng theo từng cụm khách sạn trên Ott Corpus (1.600 review).
- **Jindal & Liu (2008):** Đặc trưng cặp review/sản phẩm (độ dài, tỷ lệ chữ hoa, con số, độ tương đồng nội dung — loại bỏ hành vi cấp sản phẩm bị cấm gây rò rỉ).
- **SpLite (Rayana & Akoglu, 2015):** Phân nhóm đặc trưng hành vi review (nổi bật về phân bố rating cực trị, độ dài, tính cực đoan ngôn ngữ, mức hữu ích).

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Ràng buộc dữ liệu S1 |
|---|---|
| **Thay `LIWC` bản quyền bằng bộ 19 đặc trưng tâm lý-ngôn ngữ mở (`PsyLing`)** | `LIWC` là từ điển thương mại; bộ tự cài trích tỷ lệ đại từ ngôi thứ nhất (`I/my` vs `we/our`), đại từ ngôi 2/3, từ phủ định, từ chỉ thời gian dùng thật (`months`, `years`, `purchased` — phát hiện tại `eda_08`), không gian, dấu `!`/`?`, tỷ lệ viết hoa/số và TTR, bảo đảm tái lập 100% miễn phí trong demo CPU. |
| **Bỏ toàn bộ đặc trưng cấp sản phẩm thô hoặc bị rò ở S1 (`asin`, số review/SP, `review_date`, `vp`, `rating`)** | `S1` gán nhãn ở mức sản phẩm (`0/1.898` sản phẩm có cả 2 nhãn), `vp` trống 100%, `rating = 5` hằng số, `review_date` có AUC `0.70` với nhãn chiến dịch (`NGUON.md`). Bản **chỉ văn bản** chỉ dùng `TF-IDF + PsyLing`; bản **văn bản + metadata** chỉ dùng thêm `review_title`, `n_helpful`, `n_photos`, `title_missing`, `helpful_missing` (`tu_dien_du_lieu.csv`). |
| **Tăng `max_iter=5000` & chuẩn hóa tỷ trọng nhánh thưa–dày / chuyển sang `LightGBM` + Optuna (Task 32)** | Thực nghiệm khởi động cho thấy ghép thẳng `StandardScaler(PsyLing)` với `TF-IDF` khiến `LinearSVC(max_iter=1000)` gặp `ConvergenceWarning` và giảm Acc trên Ott (`88,88% -> 85,75%`). Task 32 cần hệ số scale độc lập giữa nhánh sparse TF-IDF và dense metadata, đồng thời tối ưu ngưỡng/trọng số lớp (`73,3% Giả / 26,7% Thật`) bằng Optuna (`50` trials, `seed=317`). |
| **Độ đo chính chuyển sang `Macro-F1`, `Balanced Acc`, `PR-AUC`, `FPR tố oan`** | Tập S1 lệch lớp mạnh (đoán toàn Giả đã đạt Accuracy `73,3%`), khác với Ott Corpus cân bằng `50/50`. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Nhóm)

| Bộ dữ liệu & Thiết lập | Độ đo chính | Kết quả bài báo gốc | Kết quả nhóm (đã chạy / chờ T3) | Ghi chú |
|---|---|---|---|---|
| **Ott Corpus (`1.600` review), 5-fold StratifiedCV** — `TF-IDF(1-2g) + LinearSVC` | Accuracy / F1 | Ott 2011: **Acc `89,6%`** (bigram SVM); **`89,8%`** (LIWC+bigram) | **Acc `88,88%` \| F1 `0,8901` \| ROC-AUC `0,9581` \| PR-AUC `0,9606`** | Khớp rất sát bài gốc (chênh `< 0,8` điểm % dù chưa dùng LIWC). |
| **Ott Corpus (`1.600` review), 5-fold GroupKFold (`hotel`)** — `TF-IDF(1-2g) + LinearSVC` | Accuracy / F1 | — | **Acc `88,75%` \| F1 `0,8876` \| ROC-AUC `0,9543`** | Không rò tên khách sạn vẫn giữ vững `88,75%`. |
| **Ott Corpus (`1.600` review), Split 8:2** — `Hybrid TF-IDF + PsyLing + CalibLinearSVC` | Accuracy / F1 | — | **Acc `84,38%` \| F1 `0,8485` \| ROC-AUC `0,9275`** | Cần chỉnh scale giữa nhánh dense và sparse. |
| **Ott Corpus, 5-fold StratifiedCV** — `SVD-64 + PsyLing + HistGBDT` | Accuracy / F1 | — | **Acc `84,69%` \| F1 `0,8428` \| ROC-AUC `0,9279`** | Nền thử nghiệm cho nhánh GBDT/LightGBM. |
| **S1 `val` (Task 32 — Chờ chạy T3):** Bản (a) Chỉ văn bản | Macro-F1 / Balanced Acc / FPR / PR-AUC | *So với Baseline T14: `0,56923 / 0,57112 / 79,93% / 0,84696`* | *(Điền sau khi chạy Task 32)* | Optuna 50 lượt + SHAP giải thích cho Task 45. |
| **S1 `val` (Task 32 — Chờ chạy T3):** Bản (b) Văn bản + Metadata | Macro-F1 / Balanced Acc / FPR / PR-AUC | *So với Baseline T14: `0,60900 / 0,60054 / 71,91% / 0,86095`* | *(Điền sau khi chạy Task 32)* | CI95 ghép cặp theo `group_id` so với Task 14. |
