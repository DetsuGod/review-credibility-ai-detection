# Phiếu tái lập Tầng 2 — Phương pháp #4 (DL #2): `Multi-View Representation + DL & Late Fusion Stacking` (Melleng et al., RANLP 2023)

- **Mã phương pháp (Bảng 6.2):** `#4` (Ưu tiên #2 — Họ DL đa góc nhìn + Stacking Ensemble)
- **Người phụ trách:** Khánh (Task 22 → hoàn thiện full S1 & 8-view `roberta-large` trên Kaggle ở Task 32)
- **Bài báo gốc:** Melleng, A., Loughrey, A.-J., & Deepak P. (2023). *Data Fusion for Better Fake Reviews Detection*. Proceedings of Recent Advances in Natural Language Processing (RANLP 2023), tr. 730–738. DOI: `https://doi.org/10.26615/978-954-452-092-2_079` (`khánh/Data Fusion for Better Fake Reviews Detection.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài** bằng `SentenceTransformers` (`roberta-large-nli-stsb-mean-tokens`), `spaCy`, `PyTorch` và `scikit-learn` (bài không công bố link repo GitHub riêng, nhưng mô tả rõ ràng pipeline 8 góc nhìn + 5 base model + Stacking RF/SVM).
- **Mã cài đặt khởi động đã kiểm chứng:** Cell 10 (Mục 5.1) trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb) gồm `MultiViewMLP`, `MultiViewCNN1D`, 4 góc nhìn văn bản SVD + OOF Stacking `RandomForestClassifier` / `LogisticRegression`.
- **Thư mục module mục tiêu (Task 32):** `03_SourceCode/src/models/tier2/multiview_stacking.py`.

---

## 2. Cấu hình trong bài báo gốc
- **Trích xuất 8 góc nhìn (mỗi vector 1024 chiều dùng mô hình đóng băng `roberta-large-nli-stsb-mean-tokens`):**
  1. Document embedding (trung bình các câu)
  2. Noun Phrase (trích bằng `spaCy`)
  3. Emotion (lọc từ theo từ điển `DepecheMood`)
  4–8. `Unigram`, `Bigram`, `Trigram`, `uni_big`, `uni_bi_tri`
- **5 kiến trúc học sâu cơ sở:** `MLP` (2 tầng ẩn Dense), `CNN` (`Conv1D + MaxPooling1D`), `Bi-LSTM`, `LSTM`, `GRU` (`Binary Cross-Entropy`, `Adam`).
- **Chiến lược hợp nhất:** So sánh **Early Fusion** (nối các vector đầu vào) với **Late Fusion**: Majority Voting, **Stacking Random Forest**, và **Stacking SVM**.
- **Dữ liệu & giao thức đánh giá gốc:** Amazon cũ (`21.000`), Ott Hotel (`1.600`), Restaurant (`110`), YelpNYC (`50.000`) chạy `15-fold CV`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Tương thích đồ án |
|---|---|
| **KHÔNG dùng bộ Amazon cũ `21k` làm dữ liệu chính; chỉ giữ thiết lập của bài để áp sang `S1` mới (`He et al., 2022`)** | Bộ `amazon_reviews.txt` (21k) không có giấy phép rõ ràng và rò VP (`AUC = 0,783`, `08_QuanLyNhom/thay_doi_so_voi_plan.md`), không phản ánh đúng bài toán thực tế. |
| **Bản khởi động CPU dùng 4-view SVD surrogate (`uni`, `bi_tri`, `char 3-5`, `PsyLing`); Kaggle Task 32 dùng embedding `roberta-large-nli-stsb-mean-tokens` cache theo `review_id`** | Trên máy CPU offline chưa cài `sentence-transformers` / `spaCy` / `DepecheMood`, nhóm dùng 4-view SVD 96-d + PsyLing để kiểm chứng kiến trúc Early vs Late Fusion Stacking trên Ott (`8:2`) trước. Lên Kaggle GPU, chỉ cần encode S1 một lần và cache theo `review_id` (tiết kiệm tối đa quỹ giờ GPU). |
| **Chuyển từ `15-fold CV` sang đúng `5-fold` khóa `fold` (Task 11) chia theo `asin`** | Bảo đảm các tầng meta-learner (`RF / SVM / LogisticRegression`) chỉ học trên xác suất **OOF 5-fold đúng ranh giới `group_id`**, triệt tiêu 100% nguy cơ rò nhãn theo sản phẩm ở tầng stacking. |
| **Tích hợp mượt Bản (a) Chỉ văn bản & Bản (b) Văn bản + Metadata ở tầng Meta-Stacking** | Ở Late Fusion, có thể giữ nguyên các base model thuần văn bản cho Bản (a), và đưa thêm vector metadata S1 hợp lệ (`review_title`, `n_helpful`, `n_photos`, độ dài) trực tiếp vào meta-learner cho Bản (b) mà không phải huấn luyện lại toàn bộ các nhánh biểu diễn văn bản. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Nhóm)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (đã chạy / chờ T3) | Ghi chú |
|---|---|---|---|---|
| **Ott Hotel (`1.600` review), Split 8:2** — `Early Fusion MLP` *(4-view SVD surrogate)* | Accuracy / F1 / AUC | Melleng 2023 (Hotel, 15-fold): Acc TB `0,806` | **Acc `88,75%` \| F1 `0,8889` \| ROC-AUC `0,9588` \| PR-AUC `0,9617`** | Hiệu quả rất cao và ổn định (`75,01s` CPU cho cả 5-fold meta OOF + các base model). |
| **Ott Hotel (`1.600` review), Split 8:2** — `Late Fusion Stacking (Random Forest)` *(5-fold OOF nội bộ)* | Accuracy / F1 / AUC | Melleng 2023 (Hotel RF Stacking): **F1 `0,891`** | **Acc `88,12%` \| F1 `0,8812` \| ROC-AUC `0,9591` \| PR-AUC `0,9620`** | Gần **khớp nguyên văn số `0,891`** của bài báo dù mới dùng 4 góc nhìn SVD thay cho `roberta-large`! |
| **Ott Hotel (`1.600` review), Split 8:2** — `Late Fusion Stacking (LogisticRegression)` | Accuracy / F1 / AUC | — | **Acc `88,75%` \| F1 `0,8889` \| ROC-AUC `0,9596` \| PR-AUC `0,9615`** | Meta-learner tuyến tính cho xác suất hiệu chỉnh mượt nhất cho bước đặt ngưỡng/cleanlab. |
| **S1 `val` (Task 32 — Chờ chạy T3):** Bản (a) Chỉ văn bản (`roberta-large` multi-view cache + DL + Stacking) | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Mục tiêu: vượt Baseline T14 (`0,56923`)* | *(Điền sau khi chạy Task 32)* | Chú ý giữ OOF sạch theo cột `fold`. |
| **S1 `val` (Task 32 — Chờ chạy T3):** Bản (b) Văn bản + Metadata S1 ở Meta-Learner | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Mục tiêu: vượt Baseline T14 (`0,60900`)* | *(Điền sau khi chạy Task 32)* | Đối chứng ghép cặp CI95 qua `bootstrap_ci`. |
