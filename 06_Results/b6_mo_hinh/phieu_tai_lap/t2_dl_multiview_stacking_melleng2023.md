# Phiếu tái lập Tầng 2 — Phương pháp #4 (DL #2): `Multi-View Representation + DL & Late Fusion Stacking` (Melleng et al., RANLP 2023)

- **Mã phương pháp (Bảng 6.2):** `#4` (Ưu tiên #2 — Họ DL đa góc nhìn + Stacking Ensemble)
- **Người phụ trách:** Khánh (Task 22 → hoàn thiện `5-fold OOF` + Optuna 50 lượt trên `S1` + đóng gói `8-view RoBERTa` Kaggle ở Task 32)
- **Bài báo gốc:** Melleng, A., Loughrey, A.-J., & Deepak P. (2023). *Data Fusion for Better Fake Reviews Detection*. Proceedings of Recent Advances in Natural Language Processing (RANLP 2023), tr. 730–738. DOI: `https://doi.org/10.26615/978-954-452-092-2_079` (`Data Fusion for Better Fake Reviews Detection.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài** bằng `PyTorch`, `scikit-learn`, `LightGBM`, `Optuna` (cộng `SentenceTransformers` / `roberta-large-nli-stsb-mean-tokens` trong bản Kaggle GPU).
- **Mã khởi động (Task 22):** Cell 10 (Mục 5.1) trong `03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb`.
- **Module hoàn chỉnh (Task 32):** `03_SourceCode/src/models/tier2/multiview_stacking.py` (`MultiViewMLP`, `MultiViewCNN1D`, `MultiViewStackingClassifier`, `run_optuna_stacking_meta`), đã chạy toàn bộ trên `S1` trong `03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb`.
- **Notebook Kaggle GPU T4 mở rộng 8-view `roberta-large-nli-stsb-mean-tokens`:** `03_SourceCode/kaggle/ID_32_t2_dl_multiview_roberta_kaggle.ipynb`.

---

## 2. Cấu hình trong bài báo gốc
- **Trích xuất 8 góc nhìn (mỗi vector 1024 chiều dùng mô hình đóng băng `roberta-large-nli-stsb-mean-tokens`):** Document embedding, Noun Phrase (`spaCy`), Emotion (`DepecheMood`), cùng 5 góc nhìn n-gram (`Unigram`, `Bigram`, `Trigram`, `uni_big`, `uni_bi_tri`).
- **5 kiến trúc học sâu cơ sở:** `MLP`, `CNN (Conv1D + MaxPool1D)`, `Bi-LSTM`, `LSTM`, `GRU` (`BCE`, `Adam`).
- **Chiến lược hợp nhất:** So sánh **Early Fusion** với **Late Fusion**: Majority Voting, **Stacking Random Forest**, và **Stacking SVM**.
- **Dữ liệu & giao thức đánh giá gốc:** Amazon cũ (`21.000`), Ott Hotel (`1.600`), Restaurant (`110`), YelpNYC (`50.000`) chạy `15-fold CV`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Tương thích đồ án |
|---|---|
| **KHÔNG dùng bộ Amazon cũ `21k` làm dữ liệu chính; áp dụng lên `S1` mới (`He et al., 2022`)** | Bộ `amazon_reviews.txt` (21k) không có giấy phép rõ ràng và rò VP (`AUC = 0,783`, `08_QuanLyNhom/thay_doi_so_voi_plan.md`). |
| **Thực thi `4-view SVD + PsyLing` (`uni`, `bi_tri`, `char 3-5`, `PsyLing`) trên CPU cục bộ S1 & đóng gói `8-view roberta-large` sang Kaggle T4** | Máy cục bộ không có GPU để chạy `roberta-large` trên `41.620` review; do đó trong Task 32 trên CPU nhóm cài hoàn chỉnh `MultiViewStackingClassifier` học `OOF 5-fold` của `MultiViewMLP` + `MultiViewCNN1D` + từng view chuẩn hóa (`6` kênh `text_only`, `7` kênh `text_meta`), đồng thời chuẩn bị sẵn `ID_32_t2_dl_multiview_roberta_kaggle.ipynb` để cache embedding `roberta-large` khi lên T4 GPU. |
| **Chuyển `15-fold CV` sang `5-fold` khóa `fold` (Task 11) chia theo `asin` + Mở rộng Meta-Learner Optuna (`lgbm / rf / lr`)** | Bảo đảm toàn bộ OOF đầu vào tầng stacking tuân thủ ranh giới sản phẩm `group_id = asin`, triệt tiêu rò rỉ nhãn theo sản phẩm. Optuna (`50` lượt, `TPESampler(seed=317)`) tự động dò cả 3 họ meta-learner (`lgbm`, `rf`, `lr`), trong đó **`lgbm` thống trị 36/50 lượt** và đạt điểm cao nhất trên cả 2 bản. |
| **Thực nghiệm đối chứng trực tiếp Early Fusion vs Late Fusion ngay trên `S1`** | Chạy ablation `Early-MLP (text_only)` ngay trên cùng ma trận đặc trưng `S1` để đối chiếu định lượng với `Late Fusion Stacking`. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Task 22 Ott vs Task 32 S1)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (đã chạy thật) | Ghi chú & Giải thích chênh lệch |
|---|---|---|---|---|
| **Ott Hotel (`1.600` review), Split 8:2** — `Early Fusion MLP` *(4-view SVD surrogate)* | Accuracy / F1 / AUC | Melleng 2023 (Hotel, 15-fold): Acc TB `0,806` | **Acc `88,75%` \| F1 `0,8889` \| ROC-AUC `0,9588` \| PR-AUC `0,9617`** | Hiệu quả cao trên tập cân bằng 50/50 (`75,01s` CPU). |
| **Ott Hotel (`1.600` review), Split 8:2** — `Late Fusion Stacking (RF / LR)` | Accuracy / F1 / AUC | Melleng 2023 (Hotel RF Stacking): **F1 `0,891`** | RF: **Acc `88,12%` \| F1 `0,8812` \| PR-AUC `0,9620`**<br>LR: **Acc `88,75%` \| F1 `0,8889` \| ROC-AUC `0,9596`** | Gần khớp nguyên văn `0,891` của bài báo. |
| **S1 `val` Ablation (Task 32): `Early-MLP` (`text_only`)** | Macro-F1 / PR-AUC | *Kiểm chứng Early vs Late Fusion trên S1* | **Val `Macro-F1 = 0,60372` \| `PR-AUC = 0,84529`** | Thấp hơn **`-0,03178`** so với Late Fusion Stacking (`0,63550`), xác nhận kết luận bài báo Melleng 2023 trên dữ liệu thực tế `S1`. |
| **S1 `val` (Task 32): PP `#4 MultiView Stacking Optuna#50` — Bản (a) `text_only` (`Trial #41, meta=lgbm`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_only`: `0,56923` \| FPR `79,93%`* | **OOF `0,67648` \| Val `0,63550` \| BalAcc `0,63987` \| FPR `50,31%` \| PR-AUC `0,85090` \| ROC-AUC `0,70312` \| ECE `0,15384`** | Base 5-fold chạy trong `379,1s` CPU; **vượt T14 có ý nghĩa thống kê (`Δ=+0,06627`, `CI95=[+0,0245, +0,1012]`, `Sig=True`, `ΔFPR=-29,62%`)**. |
| **S1 `val` (Task 32): PP `#4 MultiView Stacking Optuna#50` — Bản (b) `text_meta` (`Trial #13, meta=lgbm`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_meta`: `0,60900` \| FPR `71,91%`* | **OOF `0,68492` \| Val `0,64681` \| BalAcc `0,64462` \| FPR `53,42%` \| PR-AUC `0,85452` \| ROC-AUC `0,70802` \| ECE `0,12403`** | Base 5-fold chạy trong `1.296,7s` CPU; đạt **`OOF Macro-F1` cao nhất toàn bộ Task 32 (`0,68492`)** và **là PP duy nhất đạt `Sig=True` đồng thời cả `text_only` lẫn `text_meta` trước T14** (`Δ=+0,03781`, `CI95=[+0,0146, +0,0619]`, `ΔFPR=-18,49%`). |
| **S1 `8-view RoBERTa-large` (Kaggle T4)** | Macro-F1 / PR-AUC | *Nâng cấp vector từ 4-view SVD lên 8-view `roberta-large`* | **Đã đóng gói `03_SourceCode/kaggle/ID_32_t2_dl_multiview_roberta_kaggle.ipynb` — Chờ chạy GPU Kaggle** | Có cơ chế cache embedding theo `review_id` tối ưu quỹ giờ T4. |

- **Artifact Task 32:** Checkpoints `t2_multiview_stacking_{text,meta}.joblib`; Optuna CSVs `optuna_trials_multiview_stacking_{text,meta}.csv`; xác suất `oof_t2_multiview_stacking_*.parquet`, `val_t2_multiview_stacking_*.parquet` và ablation `val_t2_multiview_early_mlp_text.parquet`.
