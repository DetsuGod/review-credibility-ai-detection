# [Task 22] Chốt danh sách phương pháp Tầng 2 nhánh ML/DL (Bảng 6.2), Phiếu tái lập & Đối chiếu bài gốc

- **Mã công việc:** `[22]` (Tuần T2: 14–20/12/2026 — Mục plan `6.1`, `6.2`)
- **Người phụ trách:** Khánh
- **Phụ thuộc:**
  - Task 14 ([ID_14_baseline_t2.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/03_SourceCode/src/eval/ID_14_baseline_t2.md), [ID_14_baseline_t2.ipynb](file:///d:/VS%20CODE/DS317/ds317-nhom4/03_SourceCode/src/eval/ID_14_baseline_t2.ipynb))
  - Task 15 ([ID_15_khao_sat_sota_tang2.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b6_mo_hinh/ID_15_khao_sat_sota_tang2.md))
- **Notebook khởi động tái lập & đối chiếu bài gốc (đã chạy sạch, giữ output):** [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb)
- **Thư mục phiếu tái lập:** [phieu_tai_lap/](file:///d:/VS%20CODE/DS317/khánh/phieu_tai_lap/)
- **Kết quả phục vụ trực tiếp cho:** Task 32 *(T3: Tái lập hoàn chỉnh Tầng 2 ML/DL trên `S1` và tinh chỉnh Optuna)*.

---

## 1. Quyết định chốt danh sách phương pháp Tầng 2 — Nhánh ML/DL (Bảng 6.2)

Dựa trên kết quả đánh giá 12 công trình theo 5 tiêu chí Mục 6.1 tại [ID_15_khao_sat_sota_tang2.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b6_mo_hinh/ID_15_khao_sat_sota_tang2.md), kết hợp với thực tế dữ liệu `S1` mới (`34,275` train / `7,345` val, `73.3%` Giả / `26.7%` Thật, `vp` trống 100%, `rating = 5`, chia nhóm theo `asin`), chốt **Bảng 6.2 (phần Khánh + baseline Task 14)**:

| # | Phương pháp (paper) | Họ | Phương thức học | Người | Kết quả bài báo | Trạng thái tái lập & Phiếu |
|---|---|---|---|---|---|---|
| **0** | **Baseline nghiệp vụ:** Quy tắc độ dài `word_count >= 40 -> Giả` *(thay `VP = N` do `vp` trống 100% ở S1)* | Quy tắc | — | Khánh | — *(Thực nghiệm Val S1 Task 14: `Macro-F1 = 0,55104`, `FPR = 41,16%`)* | **Đã chạy ở T1** (`ID_14_baseline_t2.ipynb`) |
| **1** | **Baseline mô hình đơn giản:** `TF-IDF (1–2 gram) + LogisticRegression` — Bản (a) Chỉ văn bản & Bản (b) Văn bản + Metadata S1 | ML tuyến tính | Giám sát | Khánh | — *(Val S1 Task 14: Bản (a) `Macro-F1 = 0,56923`; Bản (b) `0,60900`)* | **Đã chạy ở T1** (`ID_14_baseline_t2.ipynb`) |
| **2** | **Chốt ML cổ điển:** **Hybrid Feature Engineering (`TF-IDF + Tâm lý-Ngôn ngữ Ott 2011 + Hành vi S1/SpLite`) + `LinearSVC / LightGBM` (Optuna)** *(kế thừa Ott et al., ACL 2011; Jindal & Liu, WSDM 2008; Rayana & Akoglu, KDD 2015)* | ML cổ điển & GBDT | Giám sát | Khánh | **Ott 2011:** Acc **89,6%–89,8%** (5-fold CV); **Jindal & Liu 2008:** AUC 78%; **SpLite 2015:** vượt văn bản thuần trên Yelp | **Chốt & bắt đầu tái lập (T2)** → [t2_ml_hybrid_svm_lgbm.md](file:///d:/VS%20CODE/DS317/khánh/phieu_tai_lap/t2_ml_hybrid_svm_lgbm.md) |
| **3** | **Chốt DL #1 (Ưu tiên #1):** **`PosAtt-BiLSTM`** (`Word/RoBERTa Emb + NN-SPE + BiLSTM + HAM [Global + Local m=30 + Gate] + MLP`) *(Chen et al., Journal of Big Data 2025)* | DL tuần tự + Attention | Giám sát *(hỗ trợ ghép embedding RoBERTa)* | Khánh | **Ott Spam (8:2):** Acc **88,75%**, F1 **89,22%**; **Yelp Hotel:** F1 76,39% (ghép RoBERTa **82,67%**); **Yelp Rest:** F1 77,30% | **Chốt & bắt đầu tái lập (T2)** → [t2_dl_posatt_bilstm_chen2025.md](file:///d:/VS%20CODE/DS317/khánh/phieu_tai_lap/t2_dl_posatt_bilstm_chen2025.md) |
| **4** | **Chốt DL #2 (Ưu tiên #2):** **`Multi-View Representation + DL (MLP/CNN/Bi-LSTM) & Late Fusion Stacking`** *(Melleng et al., RANLP 2023)* | DL đa góc nhìn + Stacking Ensemble | Giám sát + Meta-Stacking | Khánh | **Ott Hotel (1,6k):** RF Stacking **F1 0,891**; **Amazon (21k):** F1 1,0; **Restaurant:** F1 0,864; **Yelp (50k):** Stacking SVM vượt early fusion | **Chốt & bắt đầu tái lập (T2)** → [t2_dl_multiview_stacking_melleng2023.md](file:///d:/VS%20CODE/DS317/khánh/phieu_tai_lap/t2_dl_multiview_stacking_melleng2023.md) |
| **5** | **Chốt DL #3 / Phụ trợ nhẹ thuần văn bản:** **`Aspect–Sentiment CNN–LSTM`** (`Conv1D 32/64/64 + LSTM 50`) *(Bathla et al., NCAA 2022)* | DL lai (CNN + LSTM) | Giám sát | Khánh | **Ott (80%):** Acc **95,5%**, Prec 89,5%, **F1 87,0%**; **Yelp Filter (58,5k):** Acc **89,5%**, Prec 88,7%, **F1 87,2%** | **Chốt dự phòng / thuần văn bản nhẹ (T2)** → [t2_dl_aspect_cnn_lstm_bathla2022.md](file:///d:/VS%20CODE/DS317/khánh/phieu_tai_lap/t2_dl_aspect_cnn_lstm_bathla2022.md) |
| **6** | **Mở rộng tùy chọn (bản Metadata S1 Inductive):** **`Burst-Aware Attribute–Temporal Attention`** *(rút gọn inductive từ Jain & Jain, RRRAI 2026)* | Hybrid DL (Attr MLP + Temporal GRU + Attention Fusion + Weighted BCE) | Giám sát *(inductive, không nối cạnh xuyên split)* | Khánh | **YelpChi (DGL):** Acc **95,2%**, Prec **0,973**, Recall **0,798**, **F1 0,832** | **Dự phòng nhánh metadata S1 (T2)** → [t2_dl_attr_temporal_jain2026.md](file:///d:/VS%20CODE/DS317/khánh/phieu_tai_lap/t2_dl_attr_temporal_jain2026.md) |
| **7+** | *Nhánh Transformer/LLM Tầng 2 (`DeBERTa/RoBERTa`, `LLM LoRA/zero-shot`)* | Transformer / LLM | Fine-tune / LoRA / Zero-shot | Hải *(Task 23)* | *(Hải chốt & điền ở Task 23)* | Chờ Task 23 |

---

## 2. Kết quả đối chiếu bài gốc trên dữ liệu công khai `deceptive-opinion.csv` (Ott Corpus, 1.600 dòng)

Tất cả các phương pháp nhánh ML/DL chạy trên review tiếng Anh có thể kiểm chứng ngay trên bộ **Ott Deceptive Opinion Spam Corpus** (`data/deceptive-opinion.csv`: `800` truthful + `800` deceptive, `20` khách sạn) trong notebook [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb) (`seed = 317`):

### 2.1 Đối chiếu Cross-Validation 5-Fold & GroupKFold (`hotel`) — Nhánh ML (Ott 2011 + Hybrid)

| Thiết lập đánh giá | Mô hình | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC | Thời gian (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **5-fold StratifiedCV** | `Ott Baseline: TF-IDF(1-2gram) + LinearSVC` | **0.8888** | 0.8793 | 0.9012 | **0.8901** | 0.8887 | **0.9581** | **0.9606** | 1.82 |
| **5-fold StratifiedCV** | `Hybrid ML: TF-IDF + PsyLing + CalibLinearSVC` | 0.8575 | 0.8381 | 0.8862 | 0.8615 | 0.8574 | 0.9307 | 0.9298 | 4.59 |
| **5-fold StratifiedCV** | `Hybrid GBDT: SVD-64 + PsyLing + HistGBDT` | 0.8469 | 0.8656 | 0.8212 | 0.8428 | 0.8468 | 0.9279 | 0.9288 | 11.47 |
| **5-fold GroupKFold (`hotel`)** | `Ott Baseline: TF-IDF(1-2gram) + LinearSVC` | **0.8875** | 0.8865 | 0.8888 | **0.8876** | 0.8875 | 0.9543 | 0.9574 | 1.68 |
| **5-fold GroupKFold (`hotel`)** | `Hybrid ML: TF-IDF + PsyLing + CalibLinearSVC` | 0.8588 | 0.8475 | 0.8750 | 0.8610 | 0.8587 | 0.9281 | 0.9280 | 4.13 |
| **5-fold GroupKFold (`hotel`)** | `Hybrid GBDT: SVD-64 + PsyLing + HistGBDT` | 0.8425 | 0.8914 | 0.7800 | 0.8320 | 0.8419 | 0.9280 | 0.9285 | 7.39 |

- **Đối chiếu bài gốc Ott et al. (2011):** `TF-IDF(1–2 gram) + LinearSVC` đạt `Acc = 88.88%` (khớp sát `89.6%` bigram SVM của bài gốc dù chưa dùng LIWC thương mại) và giữ vững `88.75%` ngay cả khi chia `GroupKFold(hotel)`. Phát hiện kỹ thuật: khi ghép đặc trưng dày `PsyLing` chưa chuẩn hóa tỷ trọng với ma trận TF-IDF thưa L2-norm, `LinearSVC` báo `ConvergenceWarning` tại `max_iter=1000` -> cần tăng `max_iter=5000` và tách hệ số tỷ trọng (hoặc dùng `LightGBM / HistGBDT`) ở Task 32.

### 2.2 Đối chiếu Split `8:2` (`1,280` train / `320` test) — So sánh bài gốc ML & DL trên CPU offline

| Mô hình (chạy tại nhóm, CPU offline, `seed=317`) | Số nhóm: Acc | Số nhóm: F1 | ROC-AUC | PR-AUC | Số báo cáo bài gốc (trên Ott) | Giải thích chênh lệch khi khởi động offline |
|---|---:|---:|---:|---:|---|---|
| **Hybrid ML (`TF-IDF + PsyLing + CalibLinearSVC`)** | `0.8438` | `0.8485` | `0.9275` | `0.9307` | Ott 2011: Acc `89.6%–89.8%` | Khớp sát nếu bỏ `PsyLing` thô chưa chỉnh scale (`88.88%` ở 5-fold CV). |
| **Melleng 2023 — `Early Fusion MLP`** *(4-view SVD surrogate)* | **`0.8875`** | **`0.8889`** | `0.9588` | `0.9617` | Melleng 2023 (Hotel): **F1 `0.891`** | Gần như **khớp nguyên văn `0.891`** ngay cả khi thay `roberta-large` bằng SVD 4-view trên CPU. |
| **Melleng 2023 — `Late Fusion Stacking (RF)`** | `0.8812` | `0.8812` | `0.9591` | **`0.9620`** | Melleng 2023 (Hotel): **F1 `0.891`** | Khớp sát bài gốc (~`-0.01` F1); trên Kaggle GPU Task 32 sẽ thay bằng 8-view `roberta-large`. |
| **Melleng 2023 — `Late Fusion Stacking (LR)`** | **`0.8875`** | **`0.8889`** | **`0.9596`** | `0.9615` | Melleng 2023 (Hotel): **F1 `0.891`** | Khớp sát bài gốc, PR-AUC và ROC-AUC đạt cao nhất `~0.96`. |
| **Chen 2025 — `PosAtt-BiLSTM`** *(nhúng học từ đầu trên 1.120 mẫu)* | `0.7594` | `0.7729` | `0.8387` | `0.8285` | Chen 2025 (Spam): Acc `88.75%`, F1 `89.22%` | Bản khởi động CPU học embedding từ đầu trên 1.120 mẫu (thiếu `Word2Vec 300d` / `RoBERTa`), cơ chế `HAM` giải thích được từ khóa hợp lệ; Task 32 trên Kaggle sẽ nạp pretrained embedding theo Bảng 6 bài báo. |
| **Bathla 2022 — `CNN(32/64/64)+LSTM(50)`** *(chưa GloVe/SentiWordNet)* | `0.7062` | `0.6544` | `0.7589` | `0.7835` | Bathla 2022 (Ott 80%): Acc `95.5%`, F1 `87.0%` | Thiếu vector `GloVe` tiền huấn luyện & đặc trưng `Aspect + SentiWordNet`, mạng CNN 3 tầng tự học trên 1.120 mẫu bị underfit; sẽ bổ sung ở Task 32 nếu chạy bản phụ trợ. |

---

## 3. Kiểm thử sẵn sàng cho `S1` & Bước tiếp theo (Task 32)

- **Smoke check `S1 + Harness Task 13`:** Đã kiểm chứng trên `1,000` mẫu `train (S1)` trong Cell 12 của [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb): toàn bộ pipeline đặc trưng tâm lý-ngôn ngữ (`1,000 × 19`) và forward pass của `PosAtt-BiLSTM` trả về `p = P(Gia) ∈ [0, 1]` khớp trực tiếp với `evaluate(..., pos_label="Gia", neg_label="That")`.
- **Lộ trình sang Task 32 (Tuần T3):**
  1. Hoàn thiện nhánh ML cổ điển (`TF-IDF + Psycholinguistic + Behavioral S1 OOF + LightGBM / CalibLinearSVC`, tinh chỉnh 50 lượt Optuna trên `val`, dùng `class_weight` / hiệu chỉnh ngưỡng cho mất cân bằng `73,3% / 26,7%`).
  2. Chạy `PosAtt-BiLSTM` (kèm pretrained Word2Vec/RoBERTa + `pos_weight` cho BCE) và `Multi-View DL + Late Fusion Stacking` trên 5 fold OOF + `val` của `S1` trên Kaggle GPU, xuất đủ 2 bản (*chỉ văn bản* và *văn bản + metadata S1 hợp lệ*) để so sánh ghép cặp CI95 bằng `bootstrap_ci`.
