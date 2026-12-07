# Phiếu tái lập Tầng 2 — Phương pháp #4 (DL #2): `Multi-View Representation + DL & Late Fusion Stacking` (Melleng et al., RANLP 2023)

- **Mã phương pháp (Bảng 6.2):** `#4` (Ưu tiên #2 — Họ DL đa góc nhìn + Stacking Ensemble)
- **Người phụ trách:** Khánh (Task 22 bản `v1`: `5-fold OOF + Val` trên `v1_opspam` & `v1_deception` → Optuna & `8-view RoBERTa` Kaggle GPU ở Task 32)
- **Bài báo gốc:** Melleng, A., Loughrey, A.-J., & Deepak P. (2023). *Data Fusion for Better Fake Reviews Detection*. Proceedings of Recent Advances in Natural Language Processing (RANLP 2023), tr. 730–738. DOI: `https://doi.org/10.26615/978-954-452-092-2_079` (`Data Fusion for Better Fake Reviews Detection.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài** bằng `PyTorch`, `scikit-learn`, `LightGBM`, `Optuna` (cộng `SentenceTransformers` / `roberta-large-nli-stsb-mean-tokens` trong bản Kaggle GPU).
- **Module chuẩn hóa & chạy bản `v1`:** [multiview_stacking.py](../../../03_SourceCode/src/models/tier2/multiview_stacking.py) & [repro_v1.py](../../../03_SourceCode/src/models/tier2/repro_v1.py) (`MultiViewMLP`, `MultiViewCNN1D`, `MultiViewStackingClassifier`), kiểm chứng trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](../../../03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb).
- **Notebook Kaggle GPU T4 mở rộng 8-view `roberta-large` (Task 32):** `03_SourceCode/kaggle/ID_32_t2_dl_multiview_roberta_kaggle.ipynb`.

---

## 2. Cấu hình trong bài báo gốc
- **Trích xuất 8 góc nhìn (mỗi vector 1024 chiều dùng mô hình đóng băng `roberta-large-nli-stsb-mean-tokens`):** Document embedding, Noun Phrase (`spaCy`), Emotion (`DepecheMood`), cùng 5 góc nhìn n-gram (`Unigram`, `Bigram`, `Trigram`, `uni_big`, `uni_bi_tri`).
- **5 kiến trúc học sâu cơ sở:** `MLP`, `CNN (Conv1D + MaxPool1D)`, `Bi-LSTM`, `LSTM`, `GRU` (`BCE`, `Adam`).
- **Chiến lược hợp nhất:** So sánh **Early Fusion** với **Late Fusion**: Majority Voting, **Stacking Random Forest**, và **Stacking SVM**.
- **Dữ liệu & giao thức đánh giá gốc:** Amazon cũ (`21.000`), Ott Hotel (`1.600`), Restaurant (`110`), YelpNYC (`50.000`) chạy `15-fold CV`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Tương thích dữ liệu `v1` (`06/12/2026`) |
|---|---|
| **KHÔNG dùng bộ Amazon cũ `21k`; đánh giá tách biệt trên `v1_opspam` & `v1_deception` (`text_only` 100%)** | Tuân thủ `KE_HOACH_DOI_DU_LIEU_T2.md`: bỏ `text_meta`, bỏ `polarity` khỏi đầu vào, chỉ giữ các view thuần văn bản từ `src.serve.preprocess.preprocess`. |
| **Thực thi `4-view SVD + PsyLing` (`uni`, `bi_tri`, `char 3-5`, `PsyLing`, `svd_dim=48, dl_epochs=10`) trên CPU; đóng gói `8-view roberta-large` cho Kaggle T4 ở Task 32** | Máy cục bộ không có GPU để chạy `roberta-large`; trong Task 22 (`v1`), `MultiViewStackingClassifier` chạy đủ 5-fold OOF của `MultiViewMLP` + `MultiViewCNN1D` + từng view chuẩn hóa kết hợp tầng meta `LogisticRegression(C=1.0)` trên CPU trong `93,68s` (`v1_opspam`) và `161,69s` (`v1_deception`). |
| **Chuyển `15-fold CV` sang `5-fold` khóa `fold` gốc của từng tập** | Bảo đảm toàn bộ OOF đầu vào stacking không rò rỉ giữa `train / val / test` và không chạm `test.parquet`. |

---

## 4. Bảng đối chiếu kết quả (`v1` Task 22 — Bản mới 06/12/2026)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc / Baseline | Kết quả nhóm (đã chạy thật, `seed=317`) | Ghi chú & Giải thích |
|---|---|---|---|---|
| **Ott Hotel (`1.600` review), Split 8:2** — `Early Fusion MLP` & `Late Fusion Stacking (RF/LR)` *(đối chiếu lịch sử)* | Accuracy / F1 / AUC | Melleng 2023 (Hotel 15-fold): Early Acc `0,806`; **RF Stacking F1 `0,891`** | Early MLP: **Acc `88,75%` \| F1 `0,8889` \| AUC `0,9588`**<br>Late RF/LR: **RF `0,8812` \| LR `0,8889` (`AUC 0,9596`)** | Khớp rất sát kết quả `0,891` trong bài báo gốc (`ott_public_benchmark_results.csv`). |
| **`v1_opspam` OTT 4-fold sạch (`folds [1,2,4,5]`, `N=1.278`)** | Mean Macro-F1 ± std | *Kiểm tra 4-fold không chạm `fold 3`* | **`0,8596 ± 0,0326`** *(Acc TB `0,8599`)* | Rất sát PP `#2a` (`0,8713`), ổn định cao. |
| **`v1_opspam` (`N=959 train / 319 val`, `text_only`, CPU `93,68s`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,8527` \| FPR `15,09%` \| ECE `0,2499`* | **OOF `0,8602` \| Val `0,8240` (`CI95 [0,7848, 0,8646]`) \| BalAcc `0,8243` \| AUC `0,9010` \| PR-AUC `0,8992` \| FPR `22,64%` \| ECE `0,0604`** | Đạt **`ECE = 0,0604` thấp nhất trên `v1_opspam`** (tốt hơn nhiều so với `0,2499` của T14), nhưng F1 nhỉnh thấp hơn T14 (`Δ=-0,0287`, `CI95=[-0,0584, -0,0001]`). |
| **`v1_deception` (`N=1.701 train / 566 val`, `text_only`, CPU `161,69s`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,7508` \| FPR `47,70%` \| ECE `0,1876`* | **OOF `0,8167` \| Val `0,7894` (`CI95 [0,7551, 0,8213]`) \| BalAcc `0,7913` \| AUC `0,8663` \| PR-AUC `0,8895` \| FPR `22,18%` \| ECE `0,0541`** | **Xếp #2 toàn Task 22 trên `v1_deception`**, đạt **`FPR = 22,18%` & `ECE = 0,0541` thấp nhất cả nhóm**, dẫn đầu miền **`doctor` (`0,8024`)**, `restaurant 0,8875`, `hotel 0,7619`. (`Δ=+0,0386`, `CI95=[-0,0029, +0,0788]`). |
| **Cross-Domain (`Train v1_opspam → Non-OpSpam v1_deception val, N=247`)** | Macro-F1 / AUC / `Rest+Doc` | *Kiểm tra tổng quát chéo miền* | **`0,6842` \| `AUC 0,7697` \| `FPR 36,25%`** (`Rest+Doc F1 0,7512` \| **`AUC 0,8536`** cao nhất nhóm) | Giữ năng lực xếp hạng tốt khi chuyển miền sang `restaurant+doctor` (`AUC=0,8536`, `Rest F1=0,8369`). |
| **Task 32 Optuna#50 (`v1_opspam` & `v1_deception`, `text_only` + Early-MLP ablation)** | Val Macro-F1 / PR-AUC / FPR / ECE | *T14: `0,8527` (`opspam`), `0,7508` (`deception`)* | **`v1_opspam`: OOF `0,8534` \| Val `0,8244` (`FPR 15,72%`, `ECE 0,0589`, `Early-MLP 0,8300`)**<br>**`v1_deception`: OOF `0,8228` \| Val `0,8066` (`Δ=+0,0558` `sig=True`, `ECE 0,0261`, `Early-MLP 0,7977`)** | Đạt `ECE` thấp nhất cả 2 bộ (`0,0589 / 0,0261`), cross-domain `Rest+Doc 0,7462` (`AUC 0,8419`, `Rest 0,8500`), đứng #3 toàn Task 32. |

- **Artifact Task 22 & 32 (`v1`):** `tier2_task22_v1_summary.json`, `tier2_task32_v1_summary.json`, `optuna_trials_v1_*_pp4_stacking.csv`; `.joblib` khóa SHA-256 trong `05_Model/tier2/checkpoint_lock.json` (`99383787fe95` / `aa931619ddee`).
