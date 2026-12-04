# [Task 15] Khảo sát bài công nghệ Tầng 2 — Nhánh ML/DL (theo 5 tiêu chí chọn SOTA)

- **ID công việc:** 15 (`CHI_TIET_CONG_VIEC_THEO_ID.md`, Tuần T1)
- **Người phụ trách:** Khánh
- **Mục plan liên quan:** 6.1, 6.2 (`KE_HOACH_DO_AN_DS317.md`)
- **Đầu vào kế thừa:** Task 5 (`Plan_ID 5.xlsx` — các bài kinh điển Tầng 2) và 4 tài liệu PDF công nghệ đạt chuẩn trong thư mục `khánh/` (`bathla2022.pdf`, `Data Fusion for Better Fake Reviews Detection.pdf`, `s40537-025-01130-9.pdf`, `Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection.pdf`)
- **Đầu ra phục vụ:** Task 20 (Thuyết minh v1 — phần SOTA & khoảng trống Tầng 2 ML/DL) và Task 22 (Chốt danh sách phương pháp Tầng 2 ML/DL ở Bảng 6.2 & viết phiếu tái lập)

---

## 1. Bối cảnh bài toán Tầng 2 và 5 tiêu chí chọn SOTA (Mục 6.1)

### 1.1. Ràng buộc bài toán Tầng 2 của đồ án
- **Mục tiêu Tầng 2 ($g_2$):** Phân loại nhị phân ở mức **từng review** nhằm tách `Human_Authentic` (Thật) và `Human_Fake` (Giả) trên nhánh review do người viết.
- **Đầu ra & triển khai:** Xuất xác suất $p_{\text{Giả}} \in [0,1]$ phục vụ ghép ngưỡng $(\tau_1, \tau_2)$ và hành động kiểm duyệt (*Đăng / Hàng đợi / Chặn*), kèm lý do giải thích cho kiểm duyệt viên; Demo chạy trên CPU ($\le 3$ phút/lượt), huấn luyện và chạy 5 seed ổn định trên Kaggle GPU (30 giờ/tuần/tài khoản).
- **Lưu ý quan trọng về dữ liệu nguồn S1 (cập nhật 03/12/2026 trong `04_Data/raw/NGUON.md` và `08_QuanLyNhom/nhat_ky_thay_doi.md`):**
  - *S1 cũ* (`lievgarcia/amazon-reviews`, 21.000 dòng) đang được đề xuất thay bằng *S1 mới* (`fake-reviews-data` của He, Hollenbeck, Overgoor, Proserpio & Tosyali, PNAS 2022, giấy phép MIT: 381.734 review thô, luật nhãn trực tiếp 5 sao cho **36.093 Giả / 13.728 Thật**, tỷ lệ ~72% Giả / 28% Thật).
  - S1 mới **có** `asin` (mã sản phẩm), `reviewer_id`, `review_date`, `review_text`, `review_title`, `number_of_helpful`, `number_of_photos`, nhưng **không có** `VERIFIED_PURCHASE` và `category`.
  - Theo mục 3.5, tập `train/val/test` (70/15/15) được chia theo **nhóm `PRODUCT_ID` (`asin`)**: tức là **mọi sản phẩm ở `val`/`test` chưa từng xuất hiện trong `train`**. Đồng thời theo mục 3.1 & 4, Tầng 2 luôn phải báo cáo **2 bản** (*chỉ văn bản* và *văn bản + metadata*), và khi thiếu metadata ở inference thì dùng mô hình dự phòng chỉ văn bản.

### 1.2. Năm tiêu chí chấm chọn SOTA (Mục 6.1)
1. **TC1 — Bình duyệt & tính thời sự:** Đã qua bình duyệt tại hội nghị/tạp chí uy tín, ưu tiên công trình công nghệ $\le 5$ năm (2021–2026); bài kinh điển (2008–2015) dùng làm mốc nền tảng; preprint phải ghi rõ.
2. **TC2 — Đúng bài toán Tầng 2:** Giải quyết đúng bài toán phân biệt review Thật vs Giả **do người viết** ở mức review (tránh lệch sang bài toán phát hiện văn bản AI hoặc thuần xếp hạng tài khoản mà thiếu suy luận ở mức review).
3. **TC3 — Dữ liệu gần đề tài:** Thử nghiệm trên dữ liệu review TMĐT/dịch vụ (Amazon, Yelp, TripAdvisor/Hotel…), ưu tiên bài chạy trên dữ liệu Amazon hoặc bộ gần với S1.
4. **TC4 — Tái lập được:** Có mã nguồn công khai, hoặc bài báo mô tả đầy đủ kiến trúc, đặc trưng, tiền xử lý và siêu tham số để tự cài đặt theo đúng chuẩn `03_SourceCode/src/`.
5. **TC5 — Khả thi trên Kaggle GPU & khớp thiết kế đồ án:** Chi phí huấn luyện/suy luận phù hợp GPU Kaggle, không vướng rò rỉ dữ liệu qua `asin`/`review_date` và suy luận được cho từng review mới (inductive).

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
  - *TC3:* Đạt một phần — chạy trên Yelp (nhà hàng/khách sạn), chưa chạy trên Amazon.
  - *TC4:* Đạt ở mức thiết kế (tự cài lại theo bài) — **không nêu link code công khai**, nhưng Bảng 2 & Bảng 3 ghi đủ kiến trúc, 32 tên đặc trưng và siêu tham số.
  - *TC5 & tương thích đồ án:* **Đạt có điều kiện.** Trên YelpChi chỉ 45.954 node nhưng `R-S-R` đã tới **6,8 triệu cạnh**, bài tự nêu hạn chế về chi phí tính toán khi full-batch ở quy mô lớn (cần mini-batch sampling). Quan trọng hơn, trên S1 mới chia tập theo `asin` (và gán nhãn ở mức sản phẩm), cạnh `R-S-R`/`R-T-R` **không thể nối qua tập `val/test`** nếu không cô lập rủi ro rò nhãn theo `asin`; do đó khi áp dụng vào đồ án cần dùng biến thể **inductive + mini-batch** (hoặc trích phần **Attribute Encoder MLP + Temporal/Burst GRU + Attention Fusion + Weighted BCE/Focal Loss** làm nhánh DL metadata mà không nối cạnh xuyên split).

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
  - *TC3:* **Đạt xuất sắc** — thử nghiệm trực tiếp trên Amazon 21k review (cùng miền thương mại điện tử với S1 mới của He et al. 2022) lẫn Hotel và YelpNYC.
  - *TC4:* Đạt (tự cài theo bài) — không có link repo GitHub riêng, nhưng thư viện (`SentenceTransformers`, `spaCy`, `DepecheMood`, `scikit-learn`, `Keras/PyTorch`) và cấu hình 8 góc nhìn + 5 base model + Stacking RF/SVM được mô tả rõ ràng, rất dễ chuẩn hóa vào `src/models/tier2/`.
  - *TC5 & tương thích đồ án:* **Đạt rất tốt.** Vì `roberta-large-nli-stsb-mean-tokens` chỉ dùng để trích embedding (không cần fine-tune trên 8 nhánh), việc encode có thể cache theo `review_id`; huấn luyện 5 base classifier (đặc biệt `MLP` / `CNN` / `Bi-LSTM`) + Stacking RF/SVM tốn rất ít giờ GPU trên Kaggle, chạy 5 seed rất nhanh và **hoạt động hoàn toàn độc lập với metadata (`asin`, `VP`, `reviewer_id`)** → đáp ứng trọn vẹn bản **Tầng 2 chỉ văn bản** và dễ mở rộng ghép metadata ở bước stacking (meta-classifier), cũng như suy luận từng review đơn lẻ khi demo. *(Lưu ý: nếu làm SOTA nhánh DL, cần dùng split theo `asin` để tránh rò rỉ và đảm bảo tính công bằng so với kết quả 1,0 trên S1 cũ vốn nghi có dấu hiệu rò VP/ngôn ngữ.)*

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
  - *TC3:* Đạt — chạy trên 2 bộ tiếng Anh chuẩn (Ott và Yelp Filter 58,5k review có lệch lớp); áp dụng thẳng được sang review sản phẩm Amazon mà không lệ thuộc metadata.
  - *TC4:* Đạt có điều kiện (tự cài theo bài) — bài **không nêu link code công khai**; khi tái lập cần ghi rõ trong phiếu 2 điểm chuẩn hóa: (i) sửa lỗi font ký hiệu kernel (`393`, `292` trong PDF từ `3×3`, `2×2` thành `Conv1D` kernel `3` và `2` cho văn bản), và (ii) chuẩn hóa bước mã hóa vector nối `(Aspect GloVe + điểm SentiWordNet)` đưa vào CNN-LSTM, đồng thời thống nhất lớp dương là `Giả` theo `src/eval/` (vì Bảng 4 của bài quy ước `Fake = Negative`).
  - *TC5 & tương thích đồ án:* **Đạt rất tốt.** Chính tác giả chạy trên Colab GPU với 40 epoch; mạng CNN-LSTM 50 units rất gọn nhẹ, chạy 5-fold OOF và 5 seed cực nhanh trên Kaggle GPU, dự đoán 1 review mới trên CPU mất mili-giây và hoàn toàn không rò `asin`. *(Lưu ý kiểm chứng khi chạy S1 mới: vì cả 2 lớp của S1 mới đều là 5 sao, tín hiệu đảo cực tính khen/chê của aspect có thể dịu hơn bộ Ott/Yelp.)*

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
  - *TC3:* Đạt — kiểm chứng trên 3 bộ review tiếng Anh chuẩn có độ dài phân bố từ ngắn đến dài (trung bình 137–160 từ).
  - *TC4:* **Đạt tốt** — bài không dẫn link GitHub riêng, nhưng công thức (Eq. 1–10), kiến trúc 5 tầng và toàn bộ bảng siêu tham số (Bảng 2) rất rõ ràng, chuẩn mực PyTorch để tự cài vào `src/models/tier2/`. *(Ghi chú nhỏ khi cài: Eq. 4 tr. 7 in nhầm chữ `sin` ở cả nhánh $2i+1$ và thiếu ngoặc ngoài so với đồ thị `[0,1]` ở Fig. 2 — cần cài chuẩn $\frac{1}{2}(\sin(\dots)+1)$ và $\frac{1}{2}(\cos(\dots)+1)$ để nằm gọn trong `[0,1]`.)*
  - *TC5 & tương thích đồ án:* **Đạt xuất sắc.** `Batch=256`, `20 epoch` rất nhẹ trên Kaggle GPU (đủ chạy 5-fold OOF và 5 seed nhanh chóng), suy luận 1 review đơn lẻ trên CPU tức thời, **không bị rò `asin`**, đáp ứng chuẩn bản **Tầng 2 chỉ văn bản** (và mở rộng thêm metadata ở lớp MLP cuối). Điểm cộng đặc biệt: **trọng số Attention của HAM tô sáng được từ khóa quan trọng** (như Fig. 5), giúp xuất lý do trực quan cho Demo A4!

---

## 3. Bảng tổng hợp đánh giá ứng viên Tầng 2 — Nhánh ML/DL (Task 5 + Task 15)

Bảng dưới đây tổng hợp **12 công trình** (gồm **8 bài kinh điển** từ Task 5 trong `Plan_ID 5.xlsx` và **4 bài công nghệ mới 2022–2026** trong thư mục `khánh/`, vượt yêu cầu tối thiểu $\ge 8$ bài), đánh giá theo đúng các cột quy định tại Task 15 và Mục 6.1. *(Lưu ý: `Cheng et al. 2024` ở STT 9 trong `Plan_ID 5.xlsx` thuộc phần khảo sát của Hải và dùng dữ liệu diễn đàn tiếng Trung không công khai nên không xếp vào danh sách của Khánh.)*

| # | Paper | Năm | Nơi công bố | Họ | Dữ liệu | Kết quả bài báo | Có code không | Chi phí | Chọn / Loại | Lý do (theo 5 tiêu chí 6.1 & dữ liệu S1) |
|---|---|---:|---|---|---|---|---|---|---|---|
| 1 | **Jindal & Liu** (*Opinion Spam and Analysis*) | 2008 | WSDM *(bình duyệt, kinh điển)* | ML (LR, SVM, NB) | Amazon crawl 06/2006 (5,8M review; gán tay 470 + trùng lặp) | Loại 2+3: AUC 98,7%; loại 1: AUC 78% (chỉ văn bản 63%) | Không (dữ liệu không công khai) | Rất thấp (CPU) | **Loại làm SOTA chính** *(kế thừa bộ đặc trưng)* | Bài kinh điển mở đầu 3 loại spam; không có code và dùng nhãn heuristic trùng lặp gây nhiễu, nhưng bộ đặc trưng review/product rất hữu ích cho bản ML. |
| 2 | **Ott, Choi, Cardie & Hancock** (*Finding Deceptive Opinion Spam by Any Stretch of the Imagination*) | 2011 | ACL *(bình duyệt, kinh điển)* | ML (Linear SVM, NB + LIWC + n-gram) | TripAdvisor Chicago (800 / 1.600 review cân bằng) | SVM LIWC+bigram đạt **Acc 89,8%** (bigram 89,6%) | Có dữ liệu công khai; dùng SVMlight/R (dễ tự cài sklearn) | Rất thấp (CPU, vài giây–phút) | **Chọn (nền cho ứng viên ML cổ điển)** | Đúng bài toán Tầng 2 **chỉ văn bản** mức từng review; đơn giản, tái lập 100% bằng `scikit-learn`, giải thích được; nâng cấp với TF-IDF + đặc trưng tâm lý/hành vi + Optuna trên S1. |
| 3 | **Li, Huang, Yang & Zhu** (*Learning to Identify Review Spam*) | 2011 | IJCAI *(bình duyệt, kinh điển)* | ML bán giám sát (NB, SVM, LR, Co-training) | Epinions (6.000 review gán nhãn tay từ 60k) | NB F=0,583; Co-training (2 góc nhìn) **F=0,631** | Không (WEKA; dữ liệu không công khai) | Thấp (CPU) | **Loại** | F-score còn thấp, phụ thuộc nhãn thủ công chủ quan, S1 đã có sẵn nhãn nên không cần co-training kiểu Epinions. |
| 4 | **Wang, Xie, Liu & Yu** (*Review Graph based Online Store Review Spammer Detection*) | 2011 | ICDM *(bình duyệt, kinh điển)* | Graph không giám sát (lặp kiểu HITS) | resellerratings.com (408k review, không nhãn) | Top-100 Precision 49%, $\kappa=60,3\%$ | Không | Trung bình ($O(k(N_r+N_v))$) | **Loại** | Không dùng nội dung văn bản, xếp hạng mức cửa hàng/reviewer, không có ground truth và Precision còn thấp. |
| 5 | **Mukherjee, Liu & Glance** (*Spotting Fake Reviewer Groups — GSRank*) | 2012 | WWW *(bình duyệt, kinh điển)* | Khai phá luật + Graph nhóm không giám sát | Amazon (109.518 review, 2.431 nhóm gán tay) | **AUC 0,93** (0,5) / **0,95** (0,7) | Không (SVMlight/WEKA; nhãn nhóm đóng) | Trung bình–cao (FIM + lặp) | **Loại** | Bài toán phát hiện **nhóm reviewer** cùng đánh giá $\ge 3$ SP, khác bài toán phân loại từng review đơn lẻ và S1 có đa số reviewer chỉ viết 1 review. |
| 6 | **Xie, Wang, Lin & Yu** (*Review Spam Detection via Temporal Pattern Discovery*) | 2012 | KDD *(bình duyệt, kinh điển)* | Chuỗi thời gian (Bayesian change point + LCS burst) | resellerratings.com (408k review, không nhãn) | Đánh giá thủ công (vd. 17/53 cửa hàng nghi vấn) | Không | Thấp–trung bình | **Loại** | Cần chuỗi thời gian đầy đủ cho từng cửa hàng và đánh giá chủ quan, không phân loại được từng review đơn lẻ khi thiếu ngữ cảnh thời gian. |
| 7 | **Xu, Zhang, Chang & Long** (*Uncovering Collusive Spammers in Chinese Review Websites*) | 2013 | CIKM *(bình duyệt, kinh điển)* | ML + Graph (KNN+, Pairwise Markov Network) | Amazon.cn (1,2M review; 5.055 ứng viên) | Phương pháp đồ thị **F1 0,85–0,94** | Không (dữ liệu đóng) | Cao | **Loại** | Bài toán phân loại reviewer thông đồng tiếng Trung trên mạng quan hệ nhóm; dữ liệu đóng, không khớp thiết lập 1 review độc lập trên S1 tiếng Anh. |
| 8 | **Rayana & Akoglu** (*SpEagle / SpLite*) | 2015 | KDD *(bình duyệt, kinh điển)* | Graph + Probabilistic (MRF + Loopy BP) | YelpChi (67k), YelpNYC (359k), YelpZip (608k) | AP/AUC cao nhất so với FraudEagle/Wang trên cả 3 bộ Yelp | Không repo chính thức (có bộ dữ liệu ODDS) | Trung bình ($O(|E|)$ mỗi vòng lặp) | **Loại làm model chính** *(kế thừa bộ 32 đặc trưng `SpEagle/SpLite`)* | Khung MRF kinh điển trên mạng user–review–product; bản thân SpEagle mang tính transductive, nhưng **bộ đặc trưng hành vi-văn bản (`SpEagle/SpLite`)** là nền đầu vào cho nhánh ML và Jain & Jain (2026). |
| 9 | **Bathla, Singh, Singh, Cambria & Tiwari** (*Aspect Extraction + CNN-LSTM*) | 2022 | Neural Computing & Applications *(bình duyệt, $\le 5$ năm)* | **DL lai (CNN + LSTM)** trên Aspect + SentiWordNet + GloVe | Ott (1,6k cân bằng), Yelp Filter Restaurant (58,5k; 14,3% giả) | Mẫu 80%: Ott **Acc 95,5%, F1 87,0%**; Yelp **Acc 89,5%, F1 87,2%** | Không repo riêng *(rõ tham số CNN 32/64/64 + LSTM 50)* | **Thấp** (40 epoch trên Colab/Kaggle GPU) | **CHỌN CÓ ĐIỀU KIỆN (Ứng viên DL phụ trợ)** | Thuần văn bản ở mức từng review, rất nhẹ và không rò `asin`; cần tự chuẩn hóa phần ghép tensor aspect+polarity và kiểm chứng hiệu lực trên S1 mới vốn đều 5 sao. |
| 10 | **Melleng, Loughrey & Deepak P** (*Data Fusion for Better Fake Reviews Detection*) | 2023 | RANLP *(bình duyệt, $\le 5$ năm)* | **DL + Ensemble Stacking** (RoBERTa frozen 8-view + Bi-LSTM/LSTM/GRU/CNN/MLP + RF/SVM Stacking) | **Amazon (21k)**, Hotel (1,6k), Restaurant (110), YelpNYC (50k) | **Hotel F1 0,891**; **Restaurant F1 0,864**; **Amazon F1 1,0** (RF stacking); Yelp SVM/RF stacking vượt early fusion | Không repo riêng *(tự cài sạch bằng SentenceTransformers + PyTorch/sklearn)* | **Thấp–trung bình** (cache embedding 1 lần, train classifier trên Kaggle GPU nhanh) | **CHỌN (Ứng viên #2)** | Đạt cả 5 tiêu chí: đúng Tầng 2 mức từng review, có kết quả trên Amazon, tái lập rõ ràng, chạy nhẹ trên Kaggle GPU và tương thích **100% cả bản chỉ văn bản lẫn bản ghép metadata**. |
| 11 | **Chen, Zhang, Yan, Zheng, Zhang & Zhang** (*PosAtt-BiLSTM*) | 2025 | Journal of Big Data *(bình duyệt, Q1, $\le 5$ năm)* | **DL tuần tự + Attention** (Word2Vec CBOW + NN-SPE + BiLSTM + HAM Global/Local + MLP) | Ott Spam (1,6k), Yelp Hotel (5,85k), Yelp Restaurant (61,5k) | Spam **Acc 88,75% / F1 89,22%**; Yelp Rest **F1 77,30%**; ghép RoBERTa trên Hotel **F1 82,67%** | Không repo riêng *(đủ công thức & Bảng 2 siêu tham số)* | **Thấp–trung bình** (20 epoch, batch 256, chạy nhanh Kaggle GPU & CPU demo) | **CHỌN (Ứng viên #1)** | Mới (2025), chuẩn Tầng 2 thuần văn bản mức từng review, nhẹ, không bị rò `asin`, sẵn cơ chế Attention `HAM` giải thích từ khóa cho Demo A4 và kết hợp mượt với RoBERTa/metadata. |
| 12 | **Jain & Jain** (*Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection*) | 2026 | RRRAI *(bình duyệt, $\le 5$ năm)* | **Hybrid Graph + Temporal DL** (Attr MLP + RelGNN + GRU + Attention Fusion + Weighted BCE) | DGL FraudYelpDataset / YelpChi (45.954), YelpNYC (359.052) | YelpChi: **Acc 95,2%, Precision 0,973, Recall 0,798, F1 0,832** | Không repo riêng *(đủ siêu tham số trong Bảng 2 & 3)* | **Trung bình–cao** (full-batch R-S-R 6,8M cạnh nặng; cần mini-batch / rút gọn) | **CHỌN CÓ ĐIỀU KIỆN (Ứng viên #3 cho bản metadata)** | Đạt TC1, TC2, TC4 và xử lý tốt mất cân bằng lớp (`pos_weight` / Focal Loss) + chuỗi burst. Khi áp lên S1 mới (chia split theo `asin`) cần dùng bản **mini-batch inductive** hoặc trích nhánh `Attr MLP + Temporal/Burst GRU + Attention Fusion`. |

---

## 4. Đề xuất ứng viên chốt cho Task 22 (Tầng 2 — nhánh ML/DL)

Để đáp ứng mục 6 *(mỗi tầng có $\ge 3$ phương pháp và $1$ baseline, phủ đủ các họ từ ML đến DL, chạy được cả 2 bản chỉ văn bản và văn bản + metadata, đáp ứng 5 tiêu chí ở mục 6.1)*, đề xuất chốt **3 ứng viên công nghệ DL chủ lực** *(chọn 2–3 bài khi họp Task 22)* đi cùng **1 nhánh ML cổ điển đối chứng trực tiếp baseline**:

### Ứng viên 1 (Ưu tiên #1 — Họ DL tuần tự + Attention): **Chen et al. (*Journal of Big Data*, 2025) — `PosAtt-BiLSTM`**
- **Lý do chọn:**
  1. Thuần văn bản ở mức 1 review đơn lẻ, hoàn toàn **miễn nhiễm rò rỉ `asin`/`reviewer_id`** khi chia split theo sản phẩm ở Task 11, đồng thời dễ đưa thêm vector metadata vào tầng MLP cuối cho bản *văn bản + metadata*.
  2. Tái lập rất sạch bằng PyTorch từ Bảng 2 (`CBOW Word2Vec 300-d → NN-SPE → BiLSTM → Linear → HAM (Global + Local m=30 + Gate g_i) → MLP`, `Epoch=20`, `Batch=256`, `lr=1e-3`, `Dropout=0.4`, `Adam`); chi phí train 5-fold OOF & 5 seed trên Kaggle GPU thấp, suy luận 1 review trên CPU rất nhanh.
  3. Trọng số chú ý `HAM` trực quan hóa được từ khóa góp phần dự đoán Giả/Thật — hỗ trợ trực tiếp tiêu chí giải thích ở Demo A4 và Task 45.

### Ứng viên 2 (Ưu tiên #2 — Họ DL + Ensemble Late Fusion): **Melleng et al. (*RANLP*, 2023) — `Multi-View Embedding + DL & Stacking`**
- **Lý do chọn:**
  1. Kiểm chứng trực tiếp trên Amazon (`21k`) lẫn Yelp/Hotel; giữ nguyên điểm mạnh **Late Fusion Stacking (Random Forest / SVM)** trên nhiều góc nhìn biểu diễn (`Document`, `Noun Phrase`, `Emotion`, `n-gram`).
  2. Vì `roberta-large-nli-stsb-mean-tokens` đóng băng khi trích embedding (có thể cache theo `review_id`), việc huấn luyện các base model nhẹ (`MLP`, `CNN`, `Bi-LSTM`) theo 5 fold OOF và ghép thêm metadata S1 (`rating`, `number_of_helpful`, `number_of_photos`, độ dài tiêu đề…) ở tầng meta-classifier rất thuận tiện và an toàn trước nguy cơ rò nhãn.
  3. Có thể kết hợp mượt xác suất OOF từ mô hình Transformer của Hải ở giai đoạn tổng hợp nếu cần.

### Ứng viên 3 (Mở rộng / Dự phòng theo thiết lập dữ liệu — chọn 1 trong 2 hoặc chạy cả 2):
- **3a. Nhánh DL thuần văn bản nhẹ (`CNN + LSTM` theo Aspect–Sentiment): Bathla et al. (*NCAA*, 2022)**
  - Phù hợp nếu ưu tiên **bộ mô hình DL thuần văn bản hoàn toàn độc lập với pretrained Transformer/metadata**: trích Aspect (`POS tagging`) + cực tính (`SentiWordNet`) + `GloVe` → `Conv1D (32/64/64) + LSTM (50)` (`40` epoch trên Kaggle GPU). Cần đối chứng cẩn thận trên S1 mới vì các review đều 5 sao.
- **3b. Nhánh Hybrid Temporal/Graph DL (bản *văn bản + metadata* trên S1 mới): Jain & Jain (*RRRAI*, 2026 — phiên bản Inductive)**
  - Dùng khi nhóm xác nhận dùng **S1 mới** (`He et al., 2022` có `reviewer_id`, `review_date` và lệch 72%/28%): khai thác `Attribute Encoder MLP + Temporal/Burst GRU + Attention Fusion + Weighted BCE/Focal Loss`. **Ràng buộc chống rò rỉ:** tuyệt đối không nối cạnh `R-S-R`/`R-T-R` xuyên qua ranh giới `asin` giữa `train` và `val/test`, chỉ chạy `mini-batch inductive` hoặc nhánh `Attribute + Temporal GRU` độc lập theo thời gian hợp lệ.

### Nhánh ML cổ điển đối chứng trực tiếp baseline (bắt buộc để phủ đủ họ ML trong Mục 6):
- **Hybrid Feature Engineering ML (`LightGBM / Linear SVM` với Optuna):** Kế thừa trực tiếp bộ bài kinh điển trong `Plan_ID 5.xlsx` (**Ott et al. 2011** [n-gram + đặc trưng tâm lý-ngôn ngữ], **Jindal & Liu 2008**, **SpLite — Rayana & Akoglu 2015**), vượt lên trên 2 baseline đơn giản của Task 14, chạy rất nhanh 5 seed trên CPU và giải thích rõ từng đặc trưng bằng **SHAP** (Task 45).

---

## 5. Khuyến nghị bước tiếp theo cho Task 20 & Task 22

1. **Cho Task 20 (Thuyết minh v1):** Cập nhật Bảng 12 công trình mục 3 làm phần khảo sát & khoảng trống SOTA Tầng 2 nhánh ML/DL (nhấn mạnh việc loại bỏ các phương pháp transductive/phụ thuộc đồ thị dày hoặc sai đơn vị phân tích để đảm bảo suy luận 1 review đơn lẻ và chia split không rò theo `asin`).
2. **Cho Task 22 (Chốt Bảng 6.2 & viết phiếu tái lập):** Chốt tối thiểu **3 phương pháp** phủ cả 2 họ **ML** và **DL**:
   - **ML cổ điển:** `LightGBM / Linear SVM (TF-IDF + Psycholinguistic & SpLite Features, Optuna)` *(Ott et al., 2011; Jindal & Liu, 2008; Rayana & Akoglu, 2015)*.
   - **DL tuần tự + Attention:** `PosAtt-BiLSTM` *(Chen et al., Journal of Big Data 2025)*.
   - **DL + Ensemble Fusion:** `Multi-View Embedding + DL & Late Fusion Stacking` *(Melleng et al., RANLP 2023)*.
   - *(Bổ sung thêm nếu đủ quỹ giờ GPU Kaggle: `Aspect-Sentiment CNN-LSTM` của Bathla et al. 2022 cho bản văn bản nhẹ, hoặc `Attr-Temporal GRU` rút gọn từ Jain & Jain 2026 cho bản metadata S1 mới.)*
3. **Đồng bộ với Hải (Task 16):** Hải phụ trách nhánh Transformer/LLM cho Tầng 2 (`DeBERTa/RoBERTa fine-tune`, `LLM LoRA/zero-shot`), hoàn toàn không trùng với 4 ứng viên ML/DL trên.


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
