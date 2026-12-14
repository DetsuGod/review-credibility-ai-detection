# CHƯƠNG 4. PHƯƠNG PHÁP ĐỀ XUẤT

## 4.3. Thiết kế mô hình Tầng 2 nhánh học máy và học sâu thuần văn bản

### 4.3.1. Nguyên tắc thiết kế đầu vào thuần văn bản và bộ 22 đặc trưng tâm lý ngôn ngữ

Ở Tầng 2, bài toán đặt trọng tâm phân biệt đánh giá do người thật viết sau khi đã trải nghiệm dịch vụ với đánh giá giả mạo được thuê viết. Để chống rò rỉ nguồn dữ liệu, toàn bộ mô hình nhánh machine learning và deep learning chỉ nhận đầu vào duy nhất là văn bản đã qua chuẩn hóa. Các cột siêu dữ liệu dễ lộ nguồn như số sao, ngày đăng, mã sản phẩm, tiêu đề hay cờ người viết bị loại bỏ hoàn toàn; cột cực tính `polarity` không được đưa vào vector đặc trưng mà chỉ sử dụng để phân tầng khi lấy mẫu kiểm định bootstrap và tách lát cắt phân tích lỗi. Nhờ vậy, mọi mô hình đều vận hành ở chế độ quy nạp độc lập trên từng văn bản đơn lẻ, sẵn sàng chấm điểm cho đánh giá mới ngoài hệ thống.

Nhằm thay thế bộ từ điển tâm lý thương mại LIWC của Ott và cộng sự [1] bằng giải pháp mở, tái lập được và miễn phí hoàn toàn, nghiên cứu xây dựng bộ 22 đặc trưng tâm lý ngôn ngữ và phong cách thuần văn bản (gọi tắt là `PsyLing + SpLite`). Bộ đặc trưng đo lường trực tiếp năm nhóm tín hiệu: mật độ đại từ theo ngôi (ngôi thứ nhất số ít, ngôi thứ nhất số nhiều, ngôi thứ hai, ngôi thứ ba), tín hiệu nhận thức và trải nghiệm (từ chỉ không gian, mốc thời gian thực, từ loại trừ, từ phủ định, từ tột bậc, tỷ lệ từ cảm xúc), mật độ chi tiết thực tế (tỷ lệ chữ số, độ dài câu và độ dài từ trung bình), dấu hiệu nhấn mạnh phong cách (tỷ lệ chữ hoa, tỷ lệ từ viết hoa toàn bộ, tỷ lệ dấu chấm than, dấu hỏi, dấu phẩy, dấu chấm) và độ phong phú từ vựng (TTR, tỷ lệ từ ngắn, log độ dài). Các đặc trưng này chỉ được khớp chuẩn hóa bên trong từng phân đoạn train của 5-fold cross-validation để chống rò rỉ thống kê từ tập thẩm định.

### 4.3.2. Kiến trúc sáu phương pháp nhánh học máy và học sâu Tầng 2

Bên cạnh mốc đối chứng đơn giản TF-IDF kết hợp hồi quy logistic thuần văn bản, sáu mô hình nhánh machine learning và deep learning được chuẩn hóa thống nhất qua giao diện.

1. **Phương pháp #2a (`HybridCalibratedSVCClassifier`):** Kết hợp ba khối biểu diễn song song gồm TF-IDF n-gram từ, TF-IDF n-gram ký tự 3 đến 4 và nhánh 22 đặc trưng tâm lý ngôn ngữ nhân hệ số cân bằng `dense_weight`. Mô hình lõi dùng `LinearSVC` tối ưu lề tuyến tính, bọc trong `CalibratedClassifierCV` (chọn phương pháp hiệu chuẩn isotonic hoặc sigmoid theo Optuna) để xuất xác suất đáng tin cậy thay vì khoảng cách biên thô. Trên tập `deception` có phân bố lớp lệch (57,7% Giả so với 42,3% Thật), cấu hình giữ trọng số cân bằng lớp.

2. **Phương pháp #2b (`HybridLGBMClassifier`):** Nén hai ma trận TF-IDF từ và ký tự xuống vector đặc trưng dày đặc bằng `TruncatedSVD` (64 chiều từ và 32 chiều ký tự), sau đó ghép với 22 đặc trưng tâm lý (tổng cộng 118 đặc trưng đầu vào) để huấn luyện bộ phân loại LightGBM [2].

3. **Phương pháp #3 (`PosAttBiLSTMClassifier`):** Cài đặt lại hoàn chỉnh kiến trúc của Chen và cộng sự [3] bằng PyTorch, trong đó hiệu chỉnh chuẩn công thức mã hóa vị trí không âm NN-SPE về đoạn `[0, 1]` theo công thức (4.1) và (4.2) nhằm khắc phục lỗi in lặp hàm sin ở nhánh chỉ số lẻ trong tài liệu gốc.

[EQ:(4.1)] PE(pos, 2i) = 0,5 * (sin(pos / 10000^(2i / d_model)) + 1)

[EQ:(4.2)] PE(pos, 2i + 1) = 0,5 * (cos(pos / 10000^(2i / d_model)) + 1)

Trong hai công thức (4.1) và (4.2), `pos` là vị trí từ trong câu và `d_model` là số chiều nhúng từ. Chuỗi sau khi qua lớp BiLSTM và lớp chiếu tuyến tính được đưa vào khối chú ý lai HAM tính trọng số kết hợp động giữa chú ý toàn cục và chú ý cục bộ trong local_window = 30. Trọng số chú ý tại từng token được lưu lại để hỗ trợ giải thích trực quan các từ khóa nghi vấn.

4. **Phương pháp #4 (`MultiViewStackingClassifier`):** Tách văn bản thành bốn góc nhìn bổ trợ (unigram, bigram-trigram, character n-gram 3 đến 4 và 22 đặc trưng tâm lý) [4]. Ở bản chạy CPU cục bộ, mỗi góc nhìn n-gram được nén SVD 48 chiều; từng góc nhìn trong bốn góc nhìn được huấn luyện bằng một bộ hồi quy logistic riêng, đồng thời bốn góc nhìn được ghép nối thành đầu vào hợp nhất đưa qua hai kiến trúc mạng học sâu là `MultiViewMLP` và `MultiViewCNN1D` theo cơ chế kiểm định chéo nội bộ để tạo tổng cộng sáu cột dự đoán ngoài fold OOF sạch. Tầng meta tổng hợp toàn bộ sáu cột xác suất OOF thông qua LightGBM hoặc hồi quy logistic.

5. **Phương pháp #5 (`AspectCNNLSTMClassifier`):** Triển khai lại kiến trúc lai ba lớp tích chập `Conv1D` (lần lượt 32 bộ lọc kernel 3, 64 bộ lọc kernel 3 và 64 bộ lọc kernel 2) nối tiếp tầng gộp cực đại, tầng Dropout và một lớp LSTM [5]. Quy ước đầu ra được chuẩn hóa thống nhất với lớp dương `p = P(Gia)` thuộc `[0, 1]`.

6. **Phương pháp #6 (`InductiveAttrClassifier`):** Cài đặt biến thể quy nạp an toàn rút gọn từ Jain và Jain [6], giữ lại hai nhánh thuần văn bản là nhánh từ vựng nén SVD (`lex_svd_dim`) và nhánh 22 đặc trưng tâm lý ngôn ngữ qua bộ mã hóa phi tuyến 2 tầng, hợp nhất qua cổng chú ý mềm tạo cặp trọng số động `(w_lex, w_psy)` tổng bằng 1 cho từng đánh giá và tối ưu bằng hàm mất mát `FocalBCELoss` (4.3).

[EQ:(4.3)] L_focal(p_t) = -w_y * (1 - p_t)^gamma * log(p_t)

Trong công thức (4.3), `p_t` là xác suất dự đoán cho đúng nhãn thật `y` của mẫu, `gamma` là tham số điều chỉnh độ tập trung vào các ca khó ở vùng ranh giới, và trọng số lớp bất đối xứng đặt `w_1 = pos_weight` cho lớp dương Giả (`y = 1`) và `w_0 = 1` cho lớp Thật (`y = 0`). Theo kết quả tinh chỉnh ở Bảng 4.1, trên `v1_opspam` cấu hình tối ưu cho `focal_gamma = 0,0` (hàm mất mát suy biến về Weighted BCE) cùng `pos_weight < 1` ở cả hai tập nhằm giảm phạt sai dương tính và kiềm chế tỷ lệ tố oan.

### 4.3.3. Không gian tinh chỉnh siêu tham số bằng Optuna và cấu hình tối ưu

Nhóm áp dụng trình tối ưu hóa Bayes TPE của thư viện Optuna độc lập trên hai bộ dữ liệu opspam và deception với seed 317. Số lượt thử nghiệm được đặt là 50 trials cho các mô hình nhanh (`PP #2a`, `PP #2b`, `PP #4`, `PP #6`), 20 trials cho `PP #5` và 12 trials cho `PP #3` phù hợp ngân sách tính toán trên CPU. Song song với việc tối ưu siêu tham số bằng `macro_f1` trên `val`, nhóm thực hiện quét ngưỡng xác suất `t*` thuần túy trên phân phối dự đoán `OOF` nhằm tách biệt bước chọn ngưỡng khỏi tập thẩm định; tuy vậy, do siêu tham số được tìm trực tiếp trên `val`, kết quả đánh giá lại trên các phân vùng chứa `val` cần được diễn giải kèm lưu ý về độ lạc quan nhẹ. Bảng 4.1 tổng hợp cấu hình tốt nhất thu được sau quá trình tinh chỉnh ở Task 32.

*Bảng 4.1. Bộ siêu tham số tối ưu qua Optuna cho các mô hình Tầng 2 nhánh học máy và học sâu (Task 32)*

| Mô hình | Số trials | Bộ siêu tham số tối ưu trên `v1_opspam` | Bộ siêu tham số tối ưu trên `v1_deception` |
|---|---:|---|---|
| PP #2a: Hybrid CalibLinearSVC | 50 | `C = 4,2863`, `dense_weight = 0,0174`, `word_ngram_max = 2`, `char_min_df = 15`, hiệu chuẩn `isotonic` (`cv = 3`), `class_weight = None` | `C = 1,5494`, `dense_weight = 0,0533`, `word_ngram_max = 3`, `char_min_df = 15`, hiệu chuẩn `sigmoid` (`cv = 5`), `class_weight = balanced` |
| PP #2b: Hybrid LightGBM | 50 | `n_estimators = 350`, `lr = 0,0810`, `num_leaves = 62`, `max_depth = 6`, `min_child_samples = 140`, `subsample = 0,7062`, `colsample = 0,8135`, `reg_lambda = 0,3418` | `n_estimators = 400`, `lr = 0,1313`, `num_leaves = 41`, `max_depth = 4`, `min_child_samples = 75`, `subsample = 0,6576`, `colsample = 0,5705`, `reg_lambda = 0,2284` |
| PP #3: PosAtt-BiLSTM | 12 | `embed_dim = 64`, `lstm_hidden = 64`, `proj_dim = 48`, `dropout = 0,2109`, `lr = 0,00082`, `epochs = 18`, `max_len = 128`, `local_window = 30` | `embed_dim = 48`, `lstm_hidden = 64`, `proj_dim = 64`, `dropout = 0,3498`, `lr = 0,00348`, `epochs = 16`, `max_len = 128`, `local_window = 30` |
| PP #4: Multi-View Stacking | 50 | `meta_family = lgbm`, `n_estimators = 120`, `lr = 0,0534`, `num_leaves = 18`, `min_child_samples = 50`, `reg_lambda = 8,6643` | `meta_family = lgbm`, `n_estimators = 160`, `lr = 0,0200`, `num_leaves = 18`, `min_child_samples = 89`, `reg_lambda = 7,0374` |
| PP #5: Aspect-CNN-LSTM | 20 | `embed_dim = 64`, `dropout = 0,4205`, `lr = 0,00124`, `epochs = 16`, `pos_weight = 1,0757`, `batch_size = 64` | `embed_dim = 96`, `dropout = 0,3588`, `lr = 0,00284`, `epochs = 16`, `pos_weight = 1,0477`, `batch_size = 128` |
| PP #6: Inductive Attr-Attn | 50 | `lex_svd_dim = 96`, `hidden_dim = 96`, `dropout = 0,3443`, `lr = 0,00078`, `epochs = 14`, `focal_gamma = 0,0`, `pos_weight = 0,7565` | `lex_svd_dim = 96`, `hidden_dim = 48`, `dropout = 0,3342`, `lr = 0,00300`, `epochs = 22`, `focal_gamma = 2,0`, `pos_weight = 0,5027` |

## Tài liệu tham khảo phần Chương 4 của Khánh (gộp vào `REF_TaiLieuThamKhao.md` khi ghép)

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[2] S. Rayana and L. Akoglu, "Collective opinion spam detection: Bridging review networks and metadata," in Proc. 21th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD), Sydney, Australia, 2015, pp. 985-994, doi: 10.1145/2783258.2783370.

[3] J. Chen, T. Zhang, Z. Yan, Z. Zheng, W. Zhang, and J. Zhang, "Attention-based BiLSTM with positional embeddings for fake review detection," J. Big Data, vol. 12, Art. no. 83, 2025, doi: 10.1186/s40537-025-01130-9.

[4] A. Melleng, A.-J. Loughrey, and Deepak P., "Data fusion for better fake reviews detection," in Proc. Int. Conf. Recent Adv. Nat. Lang. Process. (RANLP), Varna, Bulgaria, 2023, pp. 730-738, doi: 10.26615/978-954-452-092-2_079.

[5] G. Bathla, P. Singh, R. K. Singh, E. Cambria, and R. Tiwari, "Intelligent fake reviews detection based on aspect extraction and analysis using deep learning," Neural Comput. Appl., vol. 34, pp. 20213-20229, 2022, doi: 10.1007/s00521-022-07531-8.

[6] R. Jain and A. K. Jain, "Burst-aware hybrid temporal-graph model for Yelp fraud detection," in Proc. RRRAI, Adv. Intell. Syst. Res., vol. 210, 2026, pp. 163-174, doi: 10.2991/978-94-6239-723-1_15.
