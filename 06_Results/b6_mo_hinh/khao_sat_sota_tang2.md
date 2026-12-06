# [Task 15] Khảo sát bài công nghệ Tầng 2 — Nhánh ML/DL (theo 5 tiêu chí chọn SOTA)

- **ID công việc:** 15 (`CHI_TIET_CONG_VIEC_THEO_ID.md`, Tuần T1 — cập nhật `v1` theo Quyết định 05–06/12/2026)
- **Người phụ trách:** Khánh
- **Mục plan liên quan:** 6.1, 6.2 (`KE_HOACH_DO_AN_DS317.md`)
- **Đầu vào kế thừa:** Task 5 (`Plan_ID 5.xlsx` — các bài kinh điển Tầng 2) và 4 tài liệu PDF công nghệ đạt chuẩn trong thư mục `khánh/` (`bathla2022.pdf`, `Data Fusion for Better Fake Reviews Detection.pdf`, `s40537-025-01130-9.pdf`, `Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection.pdf`)
- **Đầu ra phục vụ:** Task 20 (Thuyết minh v1 — phần SOTA & khoảng trống Tầng 2 ML/DL) và Task 22 (Chốt danh sách phương pháp Tầng 2 ML/DL ở Bảng 6.2 & viết phiếu tái lập)

---

## 1. Bối cảnh bài toán Tầng 2 và 5 tiêu chí chọn SOTA (Mục 6.1)

### 1.1. Ràng buộc bài toán Tầng 2 của đồ án (cập nhật `v1` theo Quyết định 05–06/12/2026)
- **Mục tiêu Tầng 2 ($g_2$):** Phân loại nhị phân ở mức **từng review** nhằm tách `That` (`Human_Authentic`) và `Gia` (`Human_Fake`) trên nhánh review do người viết.
- **Đầu ra & triển khai:** Xuất xác suất $p_{\text{Giả}} \in [0,1]$ phục vụ ghép ngưỡng $(\tau_1, \tau_2)$ và hành động kiểm duyệt (*Đăng / Hàng đợi / Chặn*), kèm lý do giải thích cho kiểm duyệt viên; Demo chạy trên CPU ($\le 3$ phút/lượt), huấn luyện và chạy 5 seed ổn định trên Kaggle GPU (30 giờ/tuần/tài khoản).
- **Thiết kế 2 benchmark đo riêng bản `v1` (`08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`, `04_Data/processed/README.md`):**
  - **Benchmark chính — `v1_opspam` (`S1a`, Ott OpSpam v1.4):** `1.596` review khách sạn sau khử 4 cặp trùng; chia **tất định theo khách sạn (`entity`) 12/4/4 (`seed=317`)**: `train = 959` (`480 Giả / 479 Thật`, 5 fold trong train), `val = 319` (`160 Giả / 159 Thật`, Ott fold 1), `test = 318` (Ott fold 3 — **chưa mở**). Cho phép đối chiếu **4-fold theo `ott_fold`** trong `train + val` (`folds [1, 2, 4, 5]`).
  - **Benchmark thứ hai — `v1_deception` (`S1b`, Li et al. 2014):** `2.832` review đa lĩnh vực (`hotel 62%`, `doctor`, `restaurant`, gồm cả giả do nhân viên viết): `train = 1.701` (`982 Giả / 719 Thật`), `val = 566` (`327 Giả / 239 Thật`), `test = 565` (**chưa mở**). Giữ nguyên phần OpSpam cùng tập giữa 2 bộ và **tuyệt đối không gộp `v1_opspam` với `v1_deception` để huấn luyện**. Cho phép thí nghiệm **chéo lĩnh vực** (`train v1_opspam -> chấm phần ngoài OpSpam của v1_deception`, `N_val = 247`).
  - **Ràng buộc đặc trưng & chuẩn hoá (Quyết định `05/12/2026` #2):** Cả `v1_opspam` và `v1_deception` đều **không có metadata hành vi** (`vp`, `rating`, `review_date`, `reviewer_id`, `review_title`), vì vậy **bỏ hoàn toàn bản `văn bản + metadata` ở Tầng 2** (chỉ chạy thuần văn bản chuẩn hoá qua `src.serve.preprocess.preprocess_text_series`). Riêng cột **`polarity` không dùng làm đặc trưng đầu vào**, chỉ dùng để **phân tầng bootstrap (`entity/domain × y_t2 × polarity`)** và **tách lỗi**.
  - **Mốc baseline Task 14 (`v1`) cần vượt:** `TF-IDF + LR (text_only)` đạt `Val Macro-F1 = 0.8527` (`ROC-AUC = 0.9149`, `FPR = 15.09%`) trên `v1_opspam`, và `0.7508` (`class_weight='balanced' = 0.7943`, `FPR = 25.52%`, `ROC-AUC = 0.8877`) trên `v1_deception`.

### 1.2. Năm tiêu chí chấm chọn SOTA (Mục 6.1)
1. **TC1 — Bình duyệt & tính thời sự:** Đã qua bình duyệt tại hội nghị/tạp chí uy tín, ưu tiên công trình công nghệ $\le 5$ năm (2021–2026); bài kinh điển (2008–2015) dùng làm mốc nền tảng; preprint phải ghi rõ.
2. **TC2 — Đúng bài toán Tầng 2:** Giải quyết đúng bài toán phân biệt review Thật vs Giả **do người viết** ở mức từng review (tránh lệch sang bài toán phát hiện văn bản AI hoặc thuần xếp hạng tài khoản mà thiếu suy luận ở mức review).
3. **TC3 — Dữ liệu gần đề tài:** Thử nghiệm trên dữ liệu review tiếng Anh chuẩn cùng miền với `v1_opspam` (Ott OpSpam / TripAdvisor) và `v1_deception` (đa lĩnh vực Yelp / khách sạn / nhà hàng / bác sĩ).
4. **TC4 — Tái lập được:** Có mã nguồn công khai, hoặc bài báo mô tả đầy đủ kiến trúc, đặc trưng, tiền xử lý và siêu tham số để tự cài đặt theo đúng chuẩn `03_SourceCode/src/models/tier2/`.
5. **TC5 — Khả thi trên Kaggle GPU / CPU & khớp thiết kế `v1`:** Chi phí phù hợp Kaggle GPU/CPU, **thuần văn bản (`text_only`)**, không dùng cột rò rỉ hoặc `polarity` làm đầu vào, không nối cạnh xuyên ranh giới `entity`/`fold`, và suy luận được cho 1 review độc lập (inductive).

---

## 2. Phân tích chi tiết 4 tài liệu PDF trong thư mục `khánh/`

### 2.1. `Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection` (Jain & Jain, RRRAI 2026)
- **Thông tin công bố:** Ruchi Jain & Ajit Kumar Jain, *Proceedings of the International Conference on Responsible, Risk-aware, and Regulated AI (RRRAI 2026)*, Advances in Intelligent Systems Research, vol. 210, tr. 163–174. DOI: `https://doi.org/10.2991/978-94-6239-723-1_15`.
- **Ý tưởng & kiến trúc (ML/DL):**
  - Biểu diễn review bằng 32 đặc trưng thủ công từ SpEagle (nhóm hành vi & văn bản ở mức User/Product và Review, Bảng 3) qua **Attribute Encoder** (MLP 2 tầng, `hidden=128`, ReLU).
  - Mô hình hóa bằng chứng tập thể trên đồ thị đa quan hệ (`R-U-R`: cùng user, `R-S-R`: cùng cửa hàng & cùng số sao, `R-T-R`: cùng cửa hàng & cùng bucket thời gian) bằng **RelGNN** (kiểu R-GCN, 2 tầng, `hidden=128`, `dropout=0.3`, LayerNorm).
  - Mô hình hóa tính bùng nổ theo thời gian (**Temporal/Burst GRU**, `hidden=128`, cửa sổ `W=1` tháng trên YelpChi hoặc `{1,2,3}` tháng; `7/14/30` ngày khi có timestamp thật như YelpNYC).
  - Hợp nhất 3 vector qua **Attention fusion**, đầu ra MLP 1 tầng + Sigmoid; xử lý mất cân bằng lớp bằng **Weighted BCE** (`pos_weight=5.9`) / **Focal Loss**; tối ưu Adam (`lr=1e-3, wd=1e-4`), `200` epoch, early stopping `patience=20` theo val F1, `5` seed `{1..5}`.
- **Dữ liệu & kết quả báo cáo:** DGL `FraudYelpDataset` (YelpChi: 45.954 review — 6.677 spam / 39.277 thật, tỷ lệ 1:5,9; 98.630 cạnh `R-U-R`, 6.805.486 cạnh `R-S-R`, 1.147.232 cạnh `R-T-R`) và YelpNYC (359.052 review). Trên YelpChi (Bảng 4): **Accuracy 95,2%**, **Precision 0,973**, **Recall 0,798**, **F1 0,832** (vượt GraphConsis, CARE-GNN, HHLN-GNN, CNN-GAN, Symmetrical GAN-CNN 2025).
- **Đánh giá 5 tiêu chí:**
  - *TC1:* Đạt (hội nghị 2026). Tuy nhiên mục 6e ghi rõ số của các baseline lấy từ bài gốc ("reported rather than reproduced") và hứa bản camera-ready sẽ bổ sung `mean ± std` 5 seed.
  - *TC2:* Đạt — phân loại nhị phân đúng ở mức node review, xử lý mất cân bằng lớp tốt.
  - *TC3:* Đạt một phần — chạy trên Yelp, khác tập `v1_opspam` / `v1_deception` ở chỗ thiếu hoàn toàn metadata user và timestamp.
  - *TC4:* Đạt ở mức thiết kế (tự cài lại theo bài) — **không nêu link code công khai**, nhưng Bảng 2 & Bảng 3 ghi đủ kiến trúc, 32 tên đặc trưng và siêu tham số.
  - *TC5 & tương thích `v1` (`v1_opspam` / `v1_deception`):* **Loại nhánh Graph/Temporal transductive; giữ tùy chọn rút gọn thuần văn bản Inductive.** Trên `v1_opspam` và `v1_deception` **không có** `reviewer_id`, `review_date`, `rating` và từng khách sạn (`entity`) được tách rời giữa `train/val/test`, do đó các cạnh `R-U-R`/`R-S-R`/`R-T-R` lẫn Temporal/Burst GRU đều **không khả dụng**. Nếu kế thừa cho `v1`, chỉ có thể rút gọn phần **Inductive Attribute–Attention + Weighted/Focal BCE** thuần văn bản (`Lexical SVD + PsyLing/SpLite`) để hỗ trợ mất cân bằng lớp trên `v1_deception`.

---

### 2.2. `Data Fusion for Better Fake Reviews Detection` (Melleng, Loughrey & Deepak P, RANLP 2023)
- **Thông tin công bố:** Alimuddin Melleng, Anna-Jurek Loughrey & Deepak P (Queen's University Belfast), *Proceedings of Recent Advances in Natural Language Processing (RANLP 2023)*, Varna, tr. 730–738. DOI: `https://doi.org/10.26615/978-954-452-092-2_079`.
- **Ý tưởng & kiến trúc (ML/DL):**
  - Trích **8 góc nhìn biểu diễn văn bản** thành các vector embedding **1024 chiều** dùng mô hình đóng băng `roberta-large-nli-stsb-mean-tokens` (`SentenceTransformers`): (1) Document embedding (trung bình embedding câu), (2) Noun Phrase (trích bằng `spaCy`), (3) Emotion (từ điển `DepecheMood`), (4) Unigram, (5) Bigram, (6) Trigram, (7) `uni_big`, (8) `uni_bi_tri`.
  - Huấn luyện **5 kiến trúc học sâu cơ sở**: `Bi-LSTM`, `LSTM`, `GRU`, `CNN` (Conv1D + MaxPooling1D), `MLP` (2 tầng Dense ẩn), loss `Binary Cross-Entropy`, optimizer `Adam`, đánh giá bằng `15-fold CV` ($K=15$).
  - So sánh **Early Fusion** (nối trực tiếp 8 vector) với **Late Fusion** (Majority Voting, **Stacking Random Forest**, **Stacking SVM**).
- **Dữ liệu & kết quả báo cáo:**
  - Chạy trên 4 bộ: **Amazon** (`lievgarcia/amazon-reviews`, 21.000 review cân bằng — *chính là bộ S1 cũ trong thuyết minh!*), **Hotel** (Ott op-spam, 1.600 cân bằng), **Restaurant** (Gutierrez-Espinoza 2020, 110 review), **Yelp** (YelpNYC lọc review 3–30 câu còn 50.000 từ 358.922 review).
  - Kết quả: Late Fusion bằng **Stacking Random Forest** vượt trội hẳn biểu diễn đơn lẻ và Early Fusion — **Hotel đạt F1 0,891** (MLP/CNN + RF; mean Acc đơn lẻ 0,806), **Restaurant đạt F1 0,864** (MLP + RF), **Amazon đạt F1 tới 1,0** trên 4/5 mô hình khi dùng RF stacking (CNN, Bi-LSTM, GRU, MLP; trừ LSTM), còn trên **Yelp** thì Stacking SVM nhỉnh nhẹ hơn Stacking RF.
- **Đánh giá 5 tiêu chí:**
  - *TC1:* Đạt — công bố tại RANLP 2023 (hội nghị NLP quốc tế bình duyệt, $\le 5$ năm).
  - *TC2:* Đạt — phân loại nhị phân `fake / genuine` ở mức từng review, thuần văn bản.
  - *TC3:* **Đạt xuất sắc** — thử nghiệm trực tiếp trên chính **Hotel (Ott op-spam, 1.600)** (`v1_opspam`), **Restaurant** và **YelpNYC** (50.000).
  - *TC4:* Đạt (tự cài theo bài) — không có link repo GitHub riêng, nhưng thư viện (`SentenceTransformers`, `spaCy`, `DepecheMood`, `scikit-learn`, `Keras/PyTorch`) và cấu hình 8 góc nhìn + 5 base model + Stacking RF/SVM được mô tả rõ ràng, rất dễ chuẩn hóa vào `src/models/tier2/`.
  - *TC5 & tương thích `v1`:* **Đạt xuất sắc.** Hoạt động **100% thuần văn bản**, không lệ thuộc metadata hay đồ thị. Với quy mô `v1_opspam` (`959` train) & `v1_deception` (`1.701` train), cả bản `4-view SVD + DL + Late Fusion Stacking` trên CPU lẫn `8-view roberta-large` cache theo `review_id` trên Kaggle GPU đều chạy rất nhanh, tuân thủ ranh giới `fold` và mở rộng trực tiếp sang đối chứng chéo lĩnh vực.

---

### 2.3. `Intelligent fake reviews detection based on aspect extraction and analysis using deep learning` (Bathla et al., NCAA 2022 — `bathla2022.pdf`)
- **Thông tin công bố:** Gourav Bathla, Pardeep Singh, Rahul Kumar Singh, Erik Cambria & Rajeev Tiwari, *Neural Computing and Applications* (Springer, Q1/SCIE), Vol. 34, tr. 20213–20229, xuất bản online 20/07/2022. DOI: `https://doi.org/10.1007/s00521-022-07531-8`.
- **Ý tưởng & kiến trúc (ML/DL):**
  - Thay vì đưa toàn bộ câu dễ gây nhiễu và tốn chi phí, mô hình trích **khía cạnh (Aspect — danh từ/cụm danh từ)** bằng POS tagging (`NLTK`) và **cực tính theo khía cạnh (Sentiment Polarity — tính từ/trạng từ/động từ + `SentiWordNet`)** dựa trên nhận xét người viết giả thường lặp khía cạnh và đảo cực tính khen/chê.
  - Biểu diễn bằng **GloVe**, đưa qua mạng lai **CNN** (tầng 1: `32` filter `k=3`, ReLU, MaxPool `2`, Dropout `0.25`; tầng 2: `64` filter `k=3`, ReLU, Dropout `0.25`, MaxPool `2`; tầng 3: `64` filter `k=2`, ReLU) → **LSTM** (`50` memory units, Dropout `0.25`) → Dense + Softmax, loss `binary_crossentropy`, optimizer `Adam`, `40` epoch (thực nghiệm trên Google Colab GPU bằng `Keras 2.3.0`).
- **Dữ liệu & kết quả báo cáo:**
  - Thử nghiệm trên **Ott Deceptive Opinion Spam Corpus** (`1.600` review cân bằng 800 thật / 800 giả) và **Yelp Filter Restaurant** (`58.517` review: `50.149` thật / `8.368` giả, mất cân bằng `14,3%` giả), đánh giá tại các tỷ lệ mẫu `20/40/60/80%` (split `80:20`).
  - Tại kích thước mẫu `80%`: trên **Ott** đạt Accuracy **95,5%** (vượt `Shahariar et al. 2019` 94,1% và `Chen et al. 2015` 91,1%), Precision **89,5%**, F-measure **87,0%**; trên **Yelp Filter** đạt Accuracy **89,5%**, Precision **88,7%**, F-measure **87,2%** (vượt `MLP`, `NB`, `ELM` trong các bảng 7–10).
- **Đánh giá 5 tiêu chí:**
  - *TC1:* Đạt — tạp chí uy tín bình duyệt (Springer, 2022, $\le 5$ năm).
  - *TC2:* Đạt — phân loại nhị phân `Fake / Genuine` ở mức từng review, **100% thuần văn bản**.
  - *TC3:* **Đạt xuất sắc** — chạy trực tiếp trên **Ott Deceptive Opinion Spam Corpus (1.600)** (`v1_opspam`) và Yelp Filter Restaurant (58,5k).
  - *TC4:* Đạt có điều kiện (tự cài theo bài) — bài **không nêu link code công khai**; khi tái lập cần ghi rõ trong phiếu 2 điểm chuẩn hóa: (i) sửa lỗi font ký hiệu kernel (`393`, `292` trong PDF từ `3×3`, `2×2` thành `Conv1D` kernel `3` và `2` cho văn bản), và (ii) chuẩn hóa bước mã hóa vector nối `(Aspect + cực tính token SentiWordNet)` trên văn bản (lưu ý chỉ trích tín hiệu cực tính nội tại từ văn bản token, không dùng nhãn `polarity` bảng dữ liệu làm feature), đồng thời thống nhất lớp dương là `Giả` theo `src/eval/`.
  - *TC5 & tương thích `v1`:* **Đạt rất tốt.** Mạng `Conv1D (32/64/64) + LSTM (50)` gọn nhẹ, thuần văn bản 100%, chạy được cả 5-fold OOF trên `v1_opspam` (`959` mẫu) và `v1_deception` (`1.701` mẫu) mà không cần metadata hành vi. *(Điểm thuận lợi mới ở `v1`: khác với `S1 cũ` toàn 5 sao, `v1_opspam` cân bằng `pos/neg` nên các đặc trưng khía cạnh–cảm xúc phát huy tác dụng tự nhiên hơn.)*

---

### 2.4. `Attention-based BiLSTM with positional embeddings for fake review detection` (`PosAtt-BiLSTM`, Chen et al., Journal of Big Data 2025 — `s40537-025-01130-9.pdf`)
- **Thông tin công bố:** Jindong Chen, Tian Zhang, Zhihua Yan, Zhichao Zheng, Wen Zhang & Jian Zhang, *Journal of Big Data* (Springer Open Access, Q1), `(2025) 12:83`, nhận bài 13/11/2024, chấp nhận 11/03/2025. DOI: `https://doi.org/10.1186/s40537-025-01130-9`.
- **Ý tưởng & kiến trúc (ML/DL):**
  - **Word Embedding:** `Word2Vec CBOW 300 chiều` (Google News `word2vec-GoogleNews-vectors`), đồng thời kiểm chứng khả năng ghép với biểu diễn động từ `RoBERTa / ALBERT / BERT` (Bảng 6).
  - **Positional Encoding không âm (`NN-SPE`):** Chuyển đổi mã hóa vị trí sinusoidal về miền không âm `[0, 1]` để cộng trực tiếp vào word vector ($V'_i = V_i + PE(\text{pos})$), tránh giá trị âm bị triệt tiêu qua hàm kích hoạt và giúp BiLSTM phân biệt cùng một từ ở các ngữ cảnh vị trí khác nhau trong review dài.
  - **BiLSTM + Linear giảm chiều** → **Hybrid Attention Mechanism (`HAM`):** Kết hợp *Global Attention* ($\text{softmax}(QK^T/\sqrt{d_k})V$) và *Local Attention* (cửa sổ láng giềng $m=30$) qua cổng học được $g_i = \sigma(W h_i)$, tạo vector biểu diễn tổng hợp $O_i = (1-g_i)\cdot \text{Att}_{\text{global}} + g_i\cdot \text{Att}_{\text{local}}$ → **MLP classifier**.
  - **Siêu tham số tối ưu bằng Bayesian Optimization (Bảng 2):** `Epoch=20`, `Batch size=256`, `lr=0.001`, `Dropout=0.4`, `m=30`, `Adam`.
- **Dữ liệu & kết quả báo cáo:**
  - **Spam** (Ott 1.600, chia `8:2`): Accuracy **88,75%**, F1 **89,22%** (vượt `DenyBERT` 88,07% / 84,59% và `CNN+BiLSTM` 86,43% / 87,86%).
  - **Yelp Hotel** (Mukherjee, `5.854` review, chia `9:1`): Accuracy **77,02%**, F1 **76,39%** (vượt `DenyBERT` F1 `71,15%`, `CNN+BiLSTM` F1 `74,66%`). Khi ghép `RoBERTa + PosAtt-BiLSTM` (Bảng 6) tăng lên **Acc 82,54% / F1 82,67%**; `ALBERT + PosAtt-BiLSTM` đạt **Acc 82,43% / F1 82,89%**.
  - **Yelp Restaurant** (Mukherjee, `61.541` review, chia `9:1`): Accuracy **77,52%**, F1 **77,30%**.
  - Đầy đủ **Ablation Study** (Bảng 7), kiểm định **ANOVA** ($p = 8,8\times 10^{-9}$, Bảng 8) và khảo sát độ dài chuỗi $l \in [50..500]$.
- **Đánh giá 5 tiêu chí:**
  - *TC1:* **Đạt xuất sắc** — *Journal of Big Data* (Springer Q1, 2025).
  - *TC2:* **Đạt xuất sắc** — phân loại nhị phân ở mức từng review đơn lẻ, thuần văn bản.
  - *TC3:* **Đạt xuất sắc** — đánh giá trực tiếp trên **Ott Spam (`1.600`)**, **Yelp Hotel (`5.854`)** và **Yelp Restaurant (`61.541`)**, khớp trực tiếp miền khách sạn & nhà hàng của `v1_opspam` và `v1_deception`.
  - *TC4:* **Đạt tốt** — bài không dẫn link GitHub riêng, nhưng công thức (Eq. 1–10), kiến trúc 5 tầng và toàn bộ bảng siêu tham số (Bảng 2) rất rõ ràng, chuẩn mực PyTorch để tự cài vào `src/models/tier2/`. *(Ghi chú nhỏ khi cài: Eq. 4 tr. 7 in nhầm chữ `sin` ở cả nhánh $2i+1$ và thiếu ngoặc ngoài so với đồ thị `[0,1]` ở Fig. 2 — cần cài chuẩn $\frac{1}{2}(\sin(\dots)+1)$ và $\frac{1}{2}(\cos(\dots)+1)$ để nằm gọn trong `[0,1]`.)*
  - *TC5 & tương thích `v1`:* **Đạt xuất sắc.** Thuần văn bản 100%, không rò `entity`/`fold`/`polarity`, dễ chạy 5-fold OOF và 5 seed trên cả `v1_opspam` (`959` mẫu) lẫn `v1_deception` (`1.701` mẫu), đồng thời **trọng số Attention của HAM tô sáng được từ khóa quan trọng** (như Fig. 5), xuất lý do trực quan cho Demo A4!

---

## 3. Bảng tổng hợp đánh giá ứng viên Tầng 2 — Nhánh ML/DL (Task 5 + Task 15)

Bảng dưới đây tổng hợp **12 công trình** (gồm **8 bài kinh điển** từ Task 5 trong `Plan_ID 5.xlsx` và **4 bài công nghệ mới 2022–2026** trong thư mục `khánh/`, vượt yêu cầu tối thiểu $\ge 8$ bài), đánh giá theo đúng các cột quy định tại Task 15 và Mục 6.1. *(Lưu ý: `Cheng et al. 2024` ở STT 9 trong `Plan_ID 5.xlsx` thuộc phần khảo sát của Hải và dùng dữ liệu diễn đàn tiếng Trung không công khai nên không xếp vào danh sách của Khánh.)*

| # | Paper | Năm | Nơi công bố | Họ | Dữ liệu | Kết quả bài báo | Có code không | Chi phí | Chọn / Loại | Lý do (theo 5 tiêu chí 6.1 & dữ liệu `v1_opspam` / `v1_deception`) |
|---|---|---:|---|---|---|---|---|---|---|---|
| 1 | **Jindal & Liu** (*Opinion Spam and Analysis*) | 2008 | WSDM *(bình duyệt, kinh điển)* | ML (LR, SVM, NB) | Amazon crawl 06/2006 (5,8M review; gán tay 470 + trùng lặp) | Loại 2+3: AUC 98,7%; loại 1: AUC 78% (chỉ văn bản 63%) | Không (dữ liệu không công khai) | Rất thấp (CPU) | **Loại làm SOTA chính** *(kế thừa đặc trưng văn bản)* | Bài kinh điển mở đầu 3 loại spam; không có code và dùng nhãn heuristic; chỉ kế thừa nhóm đặc trưng văn bản (tỷ lệ chữ hoa, số, độ dài) do `v1` không có metadata sản phẩm. |
| 2 | **Ott, Choi, Cardie & Hancock** (*Finding Deceptive Opinion Spam by Any Stretch of the Imagination*) | 2011 | ACL *(bình duyệt, kinh điển)* | ML (Linear SVM, NB + LIWC + n-gram) | TripAdvisor Chicago (800 / 1.600 review cân bằng) | SVM LIWC+bigram đạt **Acc 89,8%** (bigram 89,6%) | Có dữ liệu công khai; dùng SVMlight/R (dễ tự cài sklearn) | Rất thấp (CPU, vài giây–phút) | **CHỌN (nền cho ứng viên ML cổ điển `#2`)** | Chính là công trình tạo **OpSpam (`v1_opspam`)**; thuần văn bản, tái lập 100% bằng `TF-IDF (word+char) + PSYLING_SPLITE_TEXT_COLS` với `LinearSVC / LightGBM` trên cả `v1_opspam` và `v1_deception`. |
| 3 | **Li, Huang, Yang & Zhu** (*Learning to Identify Review Spam*) | 2011 | IJCAI *(bình duyệt, kinh điển)* | ML bán giám sát (NB, SVM, LR, Co-training) | Epinions (6.000 review gán nhãn tay từ 60k) | NB F=0,583; Co-training (2 góc nhìn) **F=0,631** | Không (WEKA; dữ liệu không công khai) | Thấp (CPU) | **Loại** | F-score còn thấp, phụ thuộc nhãn thủ công; `v1_opspam` & `v1_deception` đã có nhãn đầy đủ trên `train`. |
| 4 | **Wang, Xie, Liu & Yu** (*Review Graph based Online Store Review Spammer Detection*) | 2011 | ICDM *(bình duyệt, kinh điển)* | Graph không giám sát (lặp kiểu HITS) | resellerratings.com (408k review, không nhãn) | Top-100 Precision 49%, $\kappa=60,3\%$ | Không | Trung bình ($O(k(N_r+N_v))$) | **Loại** | Không dùng nội dung văn bản, xếp hạng mức cửa hàng/reviewer mà `v1_opspam` / `v1_deception` không có `reviewer_id`. |
| 5 | **Mukherjee, Liu & Glance** (*Spotting Fake Reviewer Groups — GSRank*) | 2012 | WWW *(bình duyệt, kinh điển)* | Khai phá luật + Graph nhóm không giám sát | Amazon (109.518 review, 2.431 nhóm gán tay) | **AUC 0,93** (0,5) / **0,95** (0,7) | Không (SVMlight/WEKA; nhãn nhóm đóng) | Trung bình–cao (FIM + lặp) | **Loại** | Bài toán phát hiện **nhóm reviewer** cùng đánh giá $\ge 3$ SP, khác đơn vị từng review và thiếu `reviewer_id` trên `v1`. |
| 6 | **Xie, Wang, Lin & Yu** (*Review Spam Detection via Temporal Pattern Discovery*) | 2012 | KDD *(bình duyệt, kinh điển)* | Chuỗi thời gian (Bayesian change point + LCS burst) | resellerratings.com (408k review, không nhãn) | Đánh giá thủ công (vd. 17/53 cửa hàng nghi vấn) | Không | Thấp–trung bình | **Loại** | Cần chuỗi timestamp theo cửa hàng; `v1_opspam` và `v1_deception` không có `review_date`. |
| 7 | **Xu, Zhang, Chang & Long** (*Uncovering Collusive Spammers in Chinese Review Websites*) | 2013 | CIKM *(bình duyệt, kinh điển)* | ML + Graph (KNN+, Pairwise Markov Network) | Amazon.cn (1,2M review; 5.055 ứng viên) | Phương pháp đồ thị **F1 0,85–0,94** | Không (dữ liệu đóng) | Cao | **Loại** | Bài toán phân loại reviewer thông đồng tiếng Trung trên mạng quan hệ nhóm; không khớp thiết lập 1 review tiếng Anh `v1`. |
| 8 | **Rayana & Akoglu** (*SpEagle / SpLite*) | 2015 | KDD *(bình duyệt, kinh điển)* | Graph + Probabilistic (MRF + Loopy BP) | YelpChi (67k), YelpNYC (359k), YelpZip (608k) | AP/AUC cao nhất so với FraudEagle/Wang trên cả 3 bộ Yelp | Không repo chính thức (có bộ dữ liệu ODDS) | Trung bình ($O(|E|)$ mỗi vòng lặp) | **Loại làm model Graph** *(kế thừa đặc trưng văn bản `SpLite`)* | Khung MRF trên mạng user–review–product mang tính transductive; chỉ trích nhóm đặc trưng cấu trúc/tâm lý-ngôn ngữ thuần văn bản (`PSYLING_SPLITE_TEXT_COLS`) cho PP `#2`. |
| 9 | **Bathla, Singh, Singh, Cambria & Tiwari** (*Aspect Extraction + CNN-LSTM*) | 2022 | Neural Computing & Applications *(bình duyệt, $\le 5$ năm)* | **DL lai (CNN + LSTM)** trên Aspect + SentiWordNet + GloVe | Ott (1,6k cân bằng), Yelp Filter Restaurant (58,5k; 14,3% giả) | Mẫu 80%: Ott **Acc 95,5%, F1 87,0%**; Yelp **Acc 89,5%, F1 87,2%** | Không repo riêng *(rõ tham số CNN 32/64/64 + LSTM 50)* | **Thấp** (40 epoch trên Colab/Kaggle GPU) | **CHỌN (Ứng viên DL `#5` — thuần văn bản nhẹ)** | Thuần văn bản 100%, chạy trực tiếp trên **Ott (`v1_opspam`)** và **Yelp Filter (`v1_deception`)**, không phụ thuộc metadata. |
| 10 | **Melleng, Loughrey & Deepak P** (*Data Fusion for Better Fake Reviews Detection*) | 2023 | RANLP *(bình duyệt, $\le 5$ năm)* | **DL + Ensemble Stacking** (RoBERTa frozen 8-view + Bi-LSTM/LSTM/GRU/CNN/MLP + RF/SVM Stacking) | **Amazon (21k)**, Hotel (1,6k), Restaurant (110), YelpNYC (50k) | **Hotel F1 0,891**; **Restaurant F1 0,864**; **Amazon F1 1,0** (RF stacking); Yelp SVM/RF stacking vượt early fusion | Không repo riêng *(tự cài sạch bằng SentenceTransformers + PyTorch/sklearn)* | **Thấp–trung bình** (cache embedding 1 lần, train classifier trên Kaggle GPU nhanh) | **CHỌN (Ứng viên DL `#4`)** | Đạt cả 5 tiêu chí: chạy trực tiếp trên **Ott Hotel (`v1_opspam`)** & **Restaurant** (`v1_deception`), **thuần văn bản 100%**, không rò `entity`/`fold`. |
| 11 | **Chen, Zhang, Yan, Zheng, Zhang & Zhang** (*PosAtt-BiLSTM*) | 2025 | Journal of Big Data *(bình duyệt, Q1, $\le 5$ năm)* | **DL tuần tự + Attention** (Word2Vec CBOW + NN-SPE + BiLSTM + HAM Global/Local + MLP) | Ott Spam (1,6k), Yelp Hotel (5,85k), Yelp Restaurant (61,5k) | Spam **Acc 88,75% / F1 89,22%**; Yelp Rest **F1 77,30%**; ghép RoBERTa trên Hotel **F1 82,67%** | Không repo riêng *(đủ công thức & Bảng 2 siêu tham số)* | **Thấp–trung bình** (20 epoch, batch 256, chạy nhanh Kaggle GPU & CPU demo) | **CHỌN (Ứng viên DL `#3`)** | Mới (2025), kiểm chứng trực tiếp trên Ott & Hotel/Restaurant, thuần văn bản 100%, có `HAM` giải thích từ khóa cho Demo A4. |
| 12 | **Jain & Jain** (*Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection*) | 2026 | RRRAI *(bình duyệt, $\le 5$ năm)* | **Hybrid Graph + Temporal DL** (Attr MLP + RelGNN + GRU + Attention Fusion + Weighted BCE) | DGL FraudYelpDataset / YelpChi (45.954), YelpNYC (359.052) | YelpChi: **Acc 95,2%, Precision 0,973, Recall 0,798, F1 0,832** | Không repo riêng *(đủ siêu tham số trong Bảng 2 & 3)* | **Trung bình–cao** (full-batch R-S-R 6,8M cạnh nặng; cần mini-batch / rút gọn) | **Loại Graph/Temporal; giữ rút gọn `InductiveAttr(text_only)` (`#6`)** | `v1_opspam` & `v1_deception` không có `reviewer_id`, `review_date` nên bỏ RelGNN/Temporal GRU; chỉ giữ rút gọn Attention + Focal BCE thuần văn bản (`Lexical + PsyLing`) làm đối chứng lệch lớp cho `v1_deception`. |

---

## 4. Đề xuất ứng viên chốt cho Task 22 (Tầng 2 — nhánh ML/DL trên `v1_opspam` & `v1_deception`)

Để đáp ứng Mục 6 *(mỗi tầng có $\ge 3$ phương pháp và $1$ baseline, phủ đủ các họ từ ML đến DL, chạy **thuần văn bản `text_only` không dùng `polarity` hay metadata** trên cả 2 benchmark đo riêng `v1_opspam` và `v1_deception`, đáp ứng 5 tiêu chí Mục 6.1)*, đề xuất chốt danh sách cho Task 22:

### Ứng viên ML cổ điển đối chứng trực tiếp baseline (`#2a` & `#2b`):
- **`HybridCalibratedSVC` & `HybridLGBM` (`TF-IDF word+char + PSYLING_SPLITE_TEXT_COLS`):** Kế thừa trực tiếp bộ bài kinh điển **Ott et al. (2011)**, **Jindal & Liu (2008)** và **SpLite (Rayana & Akoglu, 2015)**, thuần văn bản 100%, giải thích đặc trưng trực tiếp bằng trọng số tuyến tính / **SHAP** (Task 45) và vượt lên trên baseline `TF-IDF+LR(text_only)` của Task 14 (`0,8527` trên `v1_opspam`; `0,7508 / 0,7943` trên `v1_deception`).

### Ứng viên 1 (Họ DL tuần tự + Attention): **Chen et al. (*Journal of Big Data*, 2025) — `PosAtt-BiLSTM`** (`#3`)
- Thuần văn bản 100%, kiểm chứng trực tiếp trên **Ott Spam (`1.600`)**, **Yelp Hotel**, **Yelp Restaurant**. Tái lập chuẩn PyTorch (`NN-SPE [0, 1] + BiLSTM + HAM Global/Local m=30 + Gate + MLP`), giữ nguyên ranh giới `fold` và hỗ trợ trực quan hóa từ khóa chú ý `HAM` cho Demo A4.

### Ứng viên 2 (Họ DL + Ensemble Late Fusion): **Melleng et al. (*RANLP*, 2023) — `Multi-View + DL & Late Fusion Stacking`** (`#4`)
- Kiểm chứng trực tiếp trên **Ott Hotel (`1.600`, F1 `0,891`)** và **Restaurant (`0,864`)** — trùng miền với `v1_opspam` và `v1_deception`. Cài `4-view SVD + PsyLing` (`uni`, `bi_tri`, `char`, `PSYLING_SPLITE_TEXT_COLS`) → OOF `MultiViewMLP` + `MultiViewCNN1D` + LR từng view → Meta-Stacking (`LR / RF / LGBM`) ở bản CPU/offline, và mở rộng `8-view roberta-large` trên Kaggle T4 ở Task 32.

### Ứng viên 3 (Họ DL lai thuần văn bản nhẹ): **Bathla et al. (*NCAA*, 2022) — `Aspect–Sentiment CNN–LSTM`** (`#5`)
- Kiểm chứng trực tiếp trên **Ott (`1.600`)** và **Yelp Filter (`58,5k`)** với kiến trúc `Conv1D(32/64/64) + LSTM(50)` kết hợp token-level aspect/sentiment flags trích thuần túy từ văn bản (tuyệt đối không dùng cột `polarity` của bảng làm đặc trưng).

### Mở rộng tùy chọn đối chứng mất cân bằng (`v1_deception`): **Jain & Jain (*RRRAI*, 2026 — bản rút gọn `InductiveAttr(text_only)`)** (`#6`)
- Không dùng RelGNN/Temporal GRU (vì `v1` không có `reviewer_id`/`review_date` và tách riêng khách sạn giữa các split), chỉ trích phần **Attention Fusion (`Lexical SVD + PsyLing`) + Focal BCE** thuần văn bản để đối chứng xử lý lệch lớp `57,7% / 42,3%` trên `v1_deception`.

---

## 5. Khuyến nghị bước tiếp theo cho Task 20 & Task 22 (`v1`)

1. **Cho Task 20 (Thuyết minh v1):** Cập nhật Bảng 12 công trình mục 3 cho SOTA & khoảng trống Tầng 2 ML/DL theo bối cảnh `v1_opspam` & `v1_deception` (nhấn mạnh việc loại phương pháp transductive/phụ thuộc metadata người dùng và loại `polarity` khỏi đặc trưng đầu vào).
2. **Cho Task 22 (Chốt Bảng 6.2, phiếu tái lập & chạy lại trên split `v1`):**
   - Chốt các phương pháp ML/DL thuần văn bản (`#2a/#2b Hybrid ML`, `#3 PosAtt-BiLSTM`, `#4 Multi-View Stacking`, `#5 Aspect CNN-LSTM` + `#6 InductiveAttr(text_only)` đối chứng) vào `06_Results/b6_mo_hinh/ID_22_bang_6_2_va_chot_sota_t2.md` và `phieu_tai_lap/t2_*.md`.
   - Chạy lại **tách riêng** trên `v1_opspam` (`train 959 / val 319`, kèm 4-fold OTT `train+val` `folds [1,2,4,5]`) và `v1_deception` (`train 1.701 / val 566`), kiểm chứng chéo lĩnh vực (`v1_opspam -> v1_deception` ngoài OpSpam `N = 247`), đo CI95 phân tầng ghép cặp với Task 14 `v1`, và lưu đối chiếu bài gốc `Ott 1.600` chỉ với vai trò tái lập bài báo (không dùng chọn mô hình do CV 1.600 dòng có chạm `fold 3`).
3. **Đồng bộ với Hải (Task 16 & Task 23):** Hải phụ trách nhánh Transformer/LLM (`DeBERTa-v3-base`, `RoBERTa-base + Enhanced LSTM`, `LLM rsLoRA`), hoàn toàn không trùng với các ứng viên ML/DL trên.


---

# [Task 16] Phần 2: Khảo sát bài công nghệ Tầng 2 — Nhánh Transformer / LLM (Hải)

- **ID công việc:** 16 (`CHI_TIET_CONG_VIEC_THEO_ID.md`, Tuần T1)
- **Người phụ trách:** Vũ Đình Hải
- **Mục plan liên quan:** 6.1, 6.2, 16 (`KE_HOACH_DO_AN_DS317.md`)
- **Đầu vào kế thừa:** Task 6 (`BibTex_Hai_task06.md` & `Plan.xlsx` — 5 bài kinh điển Tầng 2 nhánh Transformer/LLM)
- **Đầu ra phục vụ:** Task 20 (Thuyết minh v1 — phần SOTA & khoảng trống Tầng 2 Transformer/LLM), Task 23 (Chốt danh sách phương pháp nhánh Transformer/LLM ở Bảng 6.2, phiếu tái lập & lịch GPU Kaggle), và notebook mẫu dùng chung `03_SourceCode/kaggle/_mau.ipynb`

---

## 6. Tiêu chí đánh giá SOTA áp dụng cho nhánh Transformer / LLM (Mục 6.1)

1. **Uy tín công bố (TC1):** Đã qua bình duyệt ở hội nghị/tạp chí uy tín (ưu tiên Q1, CORE A\*/A, ACL Anthology, 5 năm gần đây 2021–2026; 5 bài kinh điển làm mốc).
2. **Đúng bài toán Tầng 2 (TC2):** Phân biệt review thật và review giả **do con người viết** (không nhầm sang Tầng 1 phát hiện văn bản AI sinh).
3. **Dữ liệu gần đề tài (TC3):** Review sản phẩm, khách sạn, nhà hàng, ẩm thực (ưu tiên Amazon, Yelp, Ott/OpSpam).
4. **Tái lập được (TC4):** Có mã nguồn công khai (GitHub/GitLab) hoặc mô tả đủ kiến trúc, siêu tham số, tiền xử lý; tương thích lược đồ dữ liệu S1 mới (`text`, `review_title`, `n_helpful`, `n_photos` — **không có** `VP`, `reviewer_id`, `category`; `rating` luôn = 5).
5. **Chạy được trên Kaggle GPU (TC5):** Phù hợp giới hạn phần cứng Kaggle (GPU T4×2 / P100, 30 giờ/tuần/tài khoản, 12 giờ/phiên; dùng mô hình mã nguồn mở, không phụ thuộc API trả phí).

---

## 7. Bảng khảo sát tổng hợp Tầng 2 — Nhánh Transformer / LLM (10 bài: 5 kinh điển Task 6 + 5 công nghệ mới Task 16)

*Phân bổ 5 bài công nghệ mới (#6–#10): **3 bài nhánh Transformer** (#6 RoBERTa+LSTM, #7 Weighted Multi-Transformer Ensemble, #8 DeBERTa) và **2 bài nhánh LLM** (#9 LLaMA-3.1/Gemma-2 Fine-tuning, #10 Open-weight LLM + rsLoRA). Tổng số bài có repo mã nguồn chính thức: **4/10 bài** (#1, #5, #7, #10); 5/5 bài công nghệ mới đều đạt đủ TC1–TC5 và hoàn toàn không trùng với 12 bài nhánh ML/DL của Khánh ở Phần 1.*

| # | Paper | Năm | Nơi công bố | Họ | Dữ liệu | Kết quả bài báo | Có code không | Chi phí (Kaggle GPU) | Chọn / Loại | Lý do (theo 5 tiêu chí mục 6.1 & tương thích S1 mới) |
|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Kennedy et al.** — *Fact or Factitious? Contextualized Opinion Spam Detection* *(Kinh điển)* | 2019 | ACL 2019 SRW | Transformer (BERT) | Ott OpSpam (1.600), Yelp (156.692) | OpSpam: BERT TF 90,5% Bootstrap / 89,1% 5-Fold (PyTorch 86,7% / 86,2%) | Có (`github.com/CPSSD/LUCAS`) | Thấp (~15–20 phút/fold trên T4) | **Chọn (Mốc nền tảng)** | Đạt TC2–TC5; bài mở đường BERT cho Tầng 2, chỉ dùng `text`, khớp 100% bản chỉ văn bản của S1. |
| **2** | **Barsever, Singh & Neftci** — *Building a Better Lie Detector with BERT* *(Kinh điển)* | 2020 | IJCNN 2020 (IEEE) | Transformer + DL (BERT-BiLSTM-Attn) | Ott OpSpam (1.600) | Accuracy = 93,6% (vượt Ott 89,8%, Xu & Zhao 91,6%); phân tích POS & swing sentences | Không có repo riêng (dùng `pytorch-pretrained-BERT`) | Thấp (~20 phút/fold trên T4) | **Chọn (Tham khảo / Ứng viên phụ)** | Đạt TC2–TC5; kiến trúc BERT + BiLSTM + Attention dễ cài lại bằng PyTorch, hữu ích cho phân tích lỗi (Task 45). |
| **3** | **Catelli et al.** — *Deceptive reviews and sentiment polarity: Effective link by exploiting BERT* *(Kinh điển Q1)* | 2022 | *Expert Systems with Applications* (Elsevier, Q1) | Transformer (BERT / DistilBERT cased) | DOSC/Ott (1.600), YelpNYC (23.832 cân bằng) | DOSC: Acc 93,75%, F1_d 93,98%; YelpNYC: F1_d 73,49%, Acc_d 72,32% (+5,03% F1 vs Single-label) | Không có repo (mô tả đủ kiến trúc/siêu tham số) | Thấp (~15–25 phút/fold trên T4) | **Chọn (Mốc Transformer cased)** | Đạt TC1–TC5; Q1 uy tín, chứng minh `cased` vượt `uncased`. Lưu ý: S1 mới toàn 5 sao nên không suy cực cảm xúc từ `rating`, thích nghi bằng fine-tune trên `text` & `text+metadata`. |
| **4** | **Markowitz & Hancock** — *Generative AI Are More Truth-Biased Than Humans* *(Kinh điển Q1)* | 2024 | *J. of Language and Social Psychology* (Q1) | LLM (Zero-shot: GPT-3.5, LaMDA, GPT-4) | 3 tập (N=300), gồm Ott hotel reviews | Neutral prompt: Acc 51,42%, Truth-Bias 99,36%, Deception Acc 1,05%; Base-rate 50/50: Acc 61,33% | Không có code (zero-shot API) | Không cần train (nhưng API trả phí) | **Loại tái lập (Cơ sở lý thuyết)** | Đạt TC1–TC3 nhưng dùng API trả phí và chứng minh zero-shot LLM bị Truth-Bias nặng → cơ sở lập luận trực tiếp để chọn **fine-tune LoRA** (#9, #10). |
| **5** | **Zhou et al.** — *Hypothesis Generation with Large Language Models (HypoGeniC)* *(Kinh điển LLM)* | 2024 | NLP4Science @ EMNLP 2024 | LLM Reasoning (Claude-2.1, Mixtral, GPT-3.5) | Ott Deceptive Reviews, Li et al. (2013) OOD | In-dist (train 200): Claude-2.1 75,3%, Mixtral 68,0%; OOD: 74,7% (+4,7%) | Có (`github.com/ChicagoHAI/hypothesis-generation`) | Trung bình–Cao (nhiều lượt suy luận LLM) | **Loại tái lập chính (Tham khảo Ch.2)** | Đạt TC2–TC4, có code & 185 trích dẫn, nhưng hiệu năng in-dist thấp hơn fine-tune và suy luận lặp tốn quota trên 48.965 dòng S1. |
| **6** | **Mohawesh et al.** — *Fake review detection using transformer-based enhanced LSTM and RoBERTa* *(Công nghệ — Transformer)* | 2024 | *Int. J. of Cognitive Computing in Engineering* (Elsevier, Q1) | Transformer Hybrid (`RoBERTa + Enhanced LSTM + SHAP`) | OpSpam (Ott), Deception dataset | OpSpam: Acc = 96,03%, F1 = 95,36%; Deception dataset: Acc = 93,15%; tích hợp giải thích SHAP | Open Access; không có repo riêng (kiến trúc RoBERTa + LSTM + SHAP chuẩn PyTorch/HF) | Trung bình (~25–35 phút/fold trên T4 fp16) | **Chọn (Ứng viên 2 — Transformer Hybrid)** | **Đạt cả 5/5 tiêu chí TC1–TC5**; tạp chí Q1 (92 trích dẫn), chỉ dùng `text` (khớp 100% S1 mới) và tích hợp sẵn hướng giải thích SHAP cho Task 45. |
| **7** | **Shahariar et al.** — *Bengali fake reviews: A benchmark dataset and detection system* *(Công nghệ — Transformer)* | 2024 | *Neurocomputing* (Elsevier, Q1) | Transformer Ensemble (Weighted Multi-Transformer + LIME) | BFRD (9.049 review ẩm thực thực tế, mất cân bằng lớp + tăng cường) | Weighted F1 = 0,9843 với tổ hợp trọng số 4 Transformer; giải thích cục bộ LIME | **Có GitHub chính thức** (`shahariar-shibli/Bengali-Fake-Reviews-A-Benchmark-Dataset-and-Detection-System`, đủ thư mục `Codes/`) | Trung bình (~20–30 phút/mô hình/fold trên T4 fp16) | **Chọn (Tham khảo kỹ thuật Ensemble & xử lý mất cân bằng)** | **Đạt cả 5/5 tiêu chí TC1–TC5**; tạp chí Q1, có mã nguồn GitHub đầy đủ; cơ chế **Weighted Multi-Transformer Ensemble** + xử lý lệch lớp khớp bối cảnh S1 (73% Fake / 27% Real), chuyển thẳng backbone sang tiếng Anh (`DeBERTa-v3`, `RoBERTa`, `BERT`). |
| **8** | **Geetha et al.** — *High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm* *(Công nghệ — Transformer)* | 2025 | *Scientific Reports* (Nature Portfolio, Q1) | Transformer (`DeBERTa` + tối ưu siêu tham số + FGSM) | Amazon (21.000), Fake Review (40.000), OpSpam (1.600) | Đạt Acc lên tới 98% (OpSpam Acc 91,0%, F1 90,0%); kiểm chứng độ bền vững trước nhiễu đối kháng FGSM | Open Access; không có repo riêng (chuẩn Hugging Face `DeBERTa` + tối ưu siêu tham số) | Thấp–Trung bình (~20–30 phút/fold trên T4 fp16) | **Chọn (Ứng viên 1 — SOTA Transformer Encoder)** | **Đạt cả 5/5 tiêu chí TC1–TC5**; Q1 Nature Portfolio (33 trích dẫn), đánh giá trực tiếp trên cả Amazon lẫn OpSpam; `DeBERTa-v3-base` là backbone encoder mạnh nhất, nhanh, khớp hoàn toàn S1 mới (cả text-only lẫn text+metadata). |
| **9** | **Miah, Anika, Shi & Huang** — *Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings* *(Công nghệ — LLM)* | 2025 | **ACL 2025** Main Conference (CORE A\*, Long Paper) | LLM Fine-tuning (`LLaMA 3.1`, `Gemma 2`) vs Few-shot / CoT | **OpSpam** (hotel deceptive reviews), RLTD, MU3D | OpSpam (text-only): `LLaMA 3.1 Finetuning` **Acc 92,25%, F1 92,24%**; `Gemma 2 Finetuning` **Acc 90,25%, F1 90,18%** — bỏ xa `LLaMA 3.1 Few-shot` (62,93%) & `GPT-4o Few-shot` (74,50%) | Open Access ACL Anthology; không có repo riêng (fine-tune chuẩn HF `transformers`/`peft`) | Trung bình–Cao (~40–60 phút/fold với QLoRA 4-bit trên T4×2) | **Chọn (Ứng viên 3 — SOTA họ LLM)** | **Đạt cả 5/5 tiêu chí TC1–TC5**; hội nghị CORE A\* hàng đầu NLP, chứng minh thực nghiệm ngay trên OpSpam rằng **fine-tune LLM mã nguồn mở** vượt xa zero-shot/few-shot/CoT (kể cả GPT-4o). |
| **10** | **Papantoniou, Papadakos & Plexousakis** — *Evaluating LLMs on Deceptive Text Across Cultures* *(Công nghệ — LLM)* | 2025 | **RANLP 2025** (ACL Anthology) | LLM + PEFT (`rsLoRA`: `Mistral-7B`, `LLaMA-3.1-8B`, `Gemma-2-9B`, `Phi-3`) | Review giả đa ngôn ngữ & đa văn hóa (gồm review khách sạn tiếng Anh) | So sánh hệ thống Zero-shot, One-shot và **Rank-Stabilized LoRA (`rsLoRA`, `r=16, α=8, dropout=0.05`)** trên toàn bộ tầng linear, chứng minh fine-tune cải thiện mạnh phát hiện lừa dối | **Có GitLab chính thức** (`gitlab.isl.ics.forth.gr/papanton/evaluating-llms-on-deceptive-text`) | Trung bình–Cao (~40–60 phút/fold với QLoRA/rsLoRA 4-bit trên T4×2) | **Chọn (Công thức PEFT/rsLoRA cho Ứng viên 3)** | **Đạt cả 5/5 tiêu chí TC1–TC5**; công bố ACL Anthology 2025, có mã nguồn công khai và cấu hình **rsLoRA** chuẩn hóa (rank `r=16`, `α=8`, `AdamW`), áp dụng trực tiếp cho fine-tune LLM trên Kaggle T4×2. |

---

## 8. Đề xuất 3 ứng viên nhánh Transformer / LLM để chốt ở Task 23 (T2)

Đáp ứng định nghĩa **đạt SOTA (mục 6)**: mỗi tầng có **≥ 3 phương pháp + baseline**, phủ **≥ 4 họ** (Khánh lo ML + DL ở Phần 1; Hải lo **Transformer + LLM** ở Phần 2), đều chạy **2 bản** (chỉ văn bản `text` và văn bản + metadata S1 mới `review_title`, `n_helpful`, `n_photos`):

1. **Ứng viên 1 (Họ Transformer Encoder — SOTA chuẩn):** **`DeBERTa-v3-base` fine-tune** *(dựa trên Geetha et al., 2025 — Scientific Reports Q1, kế thừa nền tảng Kennedy et al., 2019 & Catelli et al., 2022)*.
   - **Ưu điểm:** Kiến trúc Disentangled Attention nắm ngữ cảnh review dài tốt hơn BERT, chạy nhanh và ổn định trên Kaggle T4, thuận tiện sinh OOF 5-fold bàn giao cho Kiệt (stacking Bước 5, Task 37) và Lâm (chọn $\tau_2$, Task 35).
2. **Ứng viên 2 (Họ Transformer Hybrid — SOTA Q1):** **`RoBERTa-base + Enhanced LSTM`** *(tái lập theo Mohawesh et al., 2024 — IJCCE Q1; tham khảo kỹ thuật trọng số & xử lý lệch lớp từ Shahariar et al., 2024 — Neurocomputing Q1 có mã nguồn GitHub)*.
   - **Ưu điểm:** Kết hợp biểu diễn ngữ cảnh RoBERTa với tầng tuần tự LSTM trên review dài; dễ cài chuẩn bằng PyTorch + Hugging Face, thời gian chạy gọn, tương thích tốt với giải thích SHAP/LIME ở Task 45.
3. **Ứng viên 3 (Họ LLM — Fine-tune QLoRA / rsLoRA 4-bit):** **`Qwen2.5-3B-Instruct` hoặc `LLaMA-3.1-8B-Instruct` fine-tune `rsLoRA` 4-bit** *(dựa trên Miah et al., 2025 — ACL 2025 CORE A\* và cấu hình `rsLoRA` `r=16, α=8, dropout=0.05` có mã nguồn từ Papantoniou et al., 2025 — RANLP 2025, khắc phục Truth-Bias từ Markowitz & Hancock, 2024)*.
   - **Ưu điểm:** Phủ trọn **họ LLM** (100% mã nguồn mở, chạy trên Kaggle T4×2 bằng `peft` + `bitsandbytes` 4-bit, không dùng API trả phí), kiểm chứng trực tiếp sức mạnh của LLM fine-tune so với Transformer encoder trên S1 (~48.965 dòng).
   - **Lưu ý quota GPU:** Ở Task 23 (T2) chạy thử 100 bước để đo chính xác thời gian GPU và chốt dứt điểm bản 3B hay 8B cho phù hợp quota 30 giờ/tuần.
