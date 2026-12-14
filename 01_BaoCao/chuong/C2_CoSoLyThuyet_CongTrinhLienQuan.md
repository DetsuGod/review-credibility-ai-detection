# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG TRÌNH LIÊN QUAN

## 2.2. Phương thức học và các thuật toán nhánh học máy, học sâu Tầng 2

Bài toán phát hiện đánh giá giả do người viết ở Tầng 2 thuộc nhóm bài toán phân loại nhị phân có giám sát trên dữ liệu văn bản phi cấu trúc, gán nhãn mỗi đánh giá thuộc một trong hai lớp là Thật và Giả. Để tránh lệ thuộc vào một họ mô hình duy nhất và bảo đảm tính đối chiếu công bằng giữa phương pháp truyền thống với deep learning, nghiên cứu phân chia các thuật toán triển khai ở Tầng 2 thành ba nhóm phương thức học chính theo Bảng 2.1.

*Bảng 2.1. Phân loại phương thức học của các thuật toán Tầng 2 (nhánh học máy và học sâu)*

| Nhóm phương thức học | Thuật toán áp dụng | Đầu vào đặc trưng | Cơ chế ra quyết định |
|---|---|---|---|
| Học có giám sát tuyến tính và cây tăng cường | TF-IDF + Logistic Regression; Hybrid Calibrated LinearSVC; Hybrid LightGBM | N-gram từ, n-gram ký tự, nén SVD và 22 đặc trưng tâm lý ngôn ngữ | Siêu phẳng phân tách lề cực đại hoặc tập hợp cây quyết định tăng cường gradient kèm hiệu chuẩn xác suất |
| Học sâu tuần tự và tích chập có chú ý | PosAtt-BiLSTM; Aspect-CNN-LSTM | Chuỗi chỉ số từ nhúng kèm mã hóa vị trí không âm | Trích xuất ngữ cảnh tuần tự hai chiều, bộ lọc cục bộ đa kích thước và cổng chú ý lai toàn cục - cục bộ |
| Học kết hợp đa góc nhìn và quy nạp | Multi-View Stacking; Inductive Attribute-Attention | Nhiều góc nhìn n-gram kết hợp nhánh tâm lý ngôn ngữ | Học biểu diễn song song từng góc nhìn và tổng hợp xác suất qua tầng meta hoặc cổng chú ý mềm |

### 2.2.1. Nguyên lý thuật toán tuyến tính hiệu chuẩn và tăng cường gradient lai

Nhóm phương pháp lai truyền thống kết hợp biểu diễn túi từ TF-IDF (n-gram từ bậc 1 đến bậc 2 hoặc bậc 3 và n-gram ký tự 3 đến 4 ký tự) với vector 22 đặc trưng tâm lý ngôn ngữ và phong cách thuần văn bản. Ở mô hình Hybrid Calibrated LinearSVC [1], [2], không gian đặc trưng thưa TF-IDF được nối trọng số với các đặc trưng tâm lý đã chuẩn hóa Z-score, tìm siêu phẳng phân tách tuyến tính bằng hàm mất mát bản lề bình phương có điều chuẩn L2 và ánh xạ khoảng cách tới siêu phẳng thành xác suất hậu kiểm qua hồi quy Platt hoặc hồi quy đẳng trương theo kiểm định chéo. Mô hình có độ phức tạp huấn luyện tỷ lệ gần tuyến tính với số mẫu và số chiều khác không, suy luận rất nhanh và không đòi hỏi GPU, tuy nhiên khả năng nắm bắt quan hệ ngữ nghĩa tầm xa còn hạn chế.

Ở mô hình Hybrid LightGBM, ma trận TF-IDF chiều cao được nén bằng TruncatedSVD thành các thành phần từ vựng và ký tự rồi ghép trực tiếp với 22 đặc trưng tâm lý để huấn luyện tập hợp cây quyết định tăng cường gradient theo chiến lược mở rộng lá có giới hạn độ sâu [2]. Ưu điểm của hướng tiếp cận này là bắt được các tương tác phi tuyến giữa độ dài, tỷ lệ chữ số và thành phần ngữ nghĩa nén, đồng thời hỗ trợ giải thích trực tiếp bằng TreeSHAP; nhược điểm là dễ mất chi tiết từ khóa hiếm do bước nén SVD khi tập huấn luyện có quy mô nhỏ.

### 2.2.2. Nguyên lý các kiến trúc học sâu cho phát hiện đánh giá giả

Mô hình PosAtt-BiLSTM của Chen và cộng sự [3] xử lý văn bản theo trình tự với ba khối chính: nhúng từ kết hợp Non-Negative Sinusoidal Positional Encoding đưa tọa độ hình sin và cos về khoảng `[0, 1]`, mạng hồi tiếp hai chiều BiLSTM nén xuống không gian chiếu thấp hơn, và cơ chế chú ý lai HAM trộn giữa chú ý toàn cục và chú ý cục bộ trong cửa sổ `[i - m, i + m]` thông qua cổng sigmoid học được. Ưu điểm là giữ được trật tự từ và trích ra được trọng số chú ý tại từng từ nghi vấn; nhược điểm là độ phức tạp tính toán bậc hai theo độ dài chuỗi ở tầng chú ý và dễ quá khớp khi thiếu nhúng tiền huấn luyện trên dữ liệu nhỏ.

Mô hình Multi-View Stacking của Melleng và cộng sự [4] tách văn bản đầu vào thành bốn góc nhìn bổ trợ (unigram, bigram-trigram, n-gram ký tự 3 đến 4 và 22 đặc trưng tâm lý). Ở tầng cơ sở theo cơ chế kiểm định chéo nội bộ, từng góc nhìn được huấn luyện bằng bộ phân loại hồi quy logistic riêng biệt, đồng thời hợp nhất bốn góc nhìn qua mạng MLP đa tầng và mạng tích chập một chiều CNN1D để sinh sáu cột dự đoán ngoài tập huấn luyện, trước khi tầng meta tổng hợp bằng hồi quy logistic hoặc LightGBM.

Mô hình Aspect-CNN-LSTM của Bathla và cộng sự [5] kết hợp ba tầng tích chập một chiều kernel kích thước 3 và 2 kèm gộp cực đại để rút trích cụm từ cục bộ, sau đó đưa qua mạng LSTM để tổng hợp phụ thuộc trình tự. Kiến trúc gọn nhẹ, nhưng khi chỉ dùng từ điển cảm xúc rút gọn và chưa dùng bộ từ điển SentiWordNet đầy đủ cùng nhúng tiền huấn luyện quy mô lớn trên tập cỡ vài trăm đến hơn một nghìn mẫu, độ ổn định giữa các fold thấp hơn các mô hình lai.

Mô hình Inductive Attribute-Attention rút gọn an toàn từ Jain và Jain [6] loại bỏ hoàn toàn cả nhánh đồ thị người dùng - sản phẩm (`RelGNN`) dễ gây rò rỉ dữ liệu suy luận lẫn nhánh thời gian (`Temporal GRU`) do tập dữ liệu chuẩn hóa không có dấu thời gian, nhằm giữ tính quy nạp độc lập theo từng bài đánh giá. Mô hình gồm hai nhánh song song là nhánh từ vựng nén SVD và nhánh thuộc tính tâm lý ngôn ngữ, hợp nhất qua cổng chú ý mềm tạo trọng số đóng góp động cho từng mẫu và tối ưu bằng hàm mất mát Focal BCE kết hợp trọng số lớp nhằm kiềm chế tỷ lệ tố oan.

*Bảng 2.2. So sánh các thuật toán Tầng 2 nhánh học máy và học sâu theo khung năm tiêu chí*

| Thuật toán | Biểu diễn dữ liệu | Hàm mục tiêu / Tối ưu | Độ phức tạp chính | Điểm mạnh nổi bật | Hạn chế khi dùng thuần văn bản |
|---|---|---|---|---|---|
| Hybrid Calibrated LinearSVC | TF-IDF từ, ký tự + 22 đặc trưng tâm lý | Hinge L2 + Hiệu chuẩn xác suất | Tỷ lệ với số mẫu và số đặc trưng khác không | Hiệu năng cao và ổn định trên tập nhỏ | Dễ tố oan câu ngắn thiếu từ khóa neo |
| Hybrid LightGBM | SVD từ/ký tự + 22 đặc trưng tâm lý | Binary Log-loss GBDT | `O(T * N * d_svd * log N)` | Bắt tương tác phi tuyến, giải thích bằng TreeSHAP | Mất thông tin từ vựng hiếm qua SVD |
| PosAtt-BiLSTM | Nhúng chuỗi + mã hóa vị trí `[0, 1]` | BCE + Adam | `O(L * d^2 + L^2 * d)` | Nắm ngữ cảnh hai chiều, có trọng số chú ý HAM | Chậm trên CPU, dễ quá khớp khi học nhúng từ đầu |
| Multi-View Stacking | Bốn góc nhìn n-gram (từ + ký tự 3-4) và tâm lý qua LR từng góc nhìn + MLP/CNN hợp nhất | Log-loss/BCE tầng cơ sở + Meta OOF | Tổng các mô hình cơ sở theo fold nội bộ | Hiệu chuẩn xác suất ECE thấp nhất | Chi phí huấn luyện nhiều nhánh và meta |
| Aspect-CNN-LSTM | Chuỗi nhúng + Conv1D + LSTM | BCE + Adam | `O(L * k * d^2)` | Bắt mẫu cụm từ cục bộ gọn nhẹ | Kém ổn định trên tập nhỏ thiếu nhúng sẵn |
| Inductive Attribute-Attention | Nhánh Lexical SVD + nhánh 22 đặc trưng tâm lý | Weighted Focal BCE + Adam | `O(N * d_hidden^2)` | Hoàn toàn quy nạp, giảm tố oan và chỉnh trọng số nhánh động | Suy giảm Recall khi gặp bài giả viết tiết chế |

## 2.4. Cơ sở lý thuyết kiến trúc BI và giám sát độ trôi dữ liệu

Kiến trúc kho dữ liệu doanh nghiệp phục vụ hệ thống kiểm duyệt đánh giá được thiết kế theo mô hình Delta Lakehouse đa tầng gồm ba lớp Bronze, Silver và Gold [7]. Khác với kiến trúc Lambda phải duy trì hai luồng mã nguồn tách biệt cho dữ liệu lô và dữ liệu luồng, hoặc kiến trúc Kappa phụ thuộc vào thời gian lưu giữ hàng đợi thông điệp, Delta Lakehouse thống nhất xử lý lô và luồng trên cùng bảng dữ liệu có giao dịch ACID, thực thi kiểm soát lược đồ tại cổng chất lượng và hỗ trợ cơ chế du hành thời gian để truy vết các phiên bản dữ liệu từ V0 đến V3. Ở lớp Gold, dữ liệu được tổ chức theo lược đồ hình sao gồm bảng sự kiện ghi nhận từng lần chấm điểm ở mức hạt nhỏ nhất (một đánh giá trong một lần chấm bởi một phiên bản mô hình) kết nối với các bảng chiều độc lập. Các chỉ số hiệu quả như Macro-F1, Recall hay FPR là độ đo không cộng được, do đó khi tổng hợp OLAP theo chiều bất kỳ phải cộng dồn các biến đếm TP, FP, FN, TN gốc trước khi chia tỷ lệ [7].

Để theo dõi độ ổn định phân phối dữ liệu đầu vào và đầu ra xác suất theo thời gian thực hoặc theo từng lô kiểm định, nghiên cứu sử dụng Chỉ số ổn định phân phối PSI theo công thức (2.1), kết hợp phân kỳ Jensen-Shannon và kiểm định Kolmogorov-Smirnov.

[EQ:(2.1)] PSI = sum_{b=1..B} (p_cur,b - p_ref,b) * ln(p_cur,b / p_ref,b)

Trong công thức (2.1), `B` là số khoảng chia phân vị tính trên tập tham chiếu huấn luyện, `p_ref,b` là tỷ trọng mẫu tập tham chiếu rơi vào khoảng thứ `b`, và `p_cur,b` là tỷ trọng tương ứng trên lô dữ liệu hiện tại. Theo quy chuẩn giám sát vận hành, `PSI < 0,10` biểu thị phân phối ổn định, khoảng `0,10` đến dưới `0,25` là ngưỡng cảnh báo vàng cần theo dõi phân tầng, và `PSI >= 0,25` là ngưỡng cảnh báo đỏ cần điều tra độ trôi hoặc đánh giá điều kiện huấn luyện lại mô hình.

## 2.5. Công trình liên quan nhánh Tầng 2 (học máy, học sâu và làm giàu hành vi)

Các nghiên cứu nền tảng cho Tầng 2 đi theo bốn hướng phát triển chính được tổng hợp trong Bảng 2.4. Ott và cộng sự [1] đặt nền móng cho bộ dữ liệu OpSpam và chỉ ra sự kết hợp giữa n-gram với nhóm từ tâm lý ngôn ngữ vượt xa khả năng nhận diện của người đọc thông thường (đạt 89,8% trên OpSpam). Jindal và Liu [8] xác định các dấu hiệu hành vi và cấu trúc văn bản bất thường trong đánh giá sản phẩm, còn Rayana và Akoglu [2] hệ thống hóa bộ đặc trưng SpLite mô tả đặc điểm độ dài, cực đoan ngôn ngữ và hành vi trên mạng lưới đánh giá. Trên hướng học sâu tuần tự và đa góc nhìn, Bathla và cộng sự [5] kết hợp trích xuất khía cạnh với mạng CNN-LSTM; Melleng và cộng sự [4] chứng minh hợp nhất muộn nhiều góc nhìn qua stacking cải thiện mạnh độ tin cậy dự đoán; Chen và cộng sự [3] đưa mã hóa vị trí không âm cùng cơ chế chú ý lai toàn cục - cục bộ vào BiLSTM giúp cải thiện độ chính xác trên cả OpSpam và Yelp. Gần đây hơn, Jain và Jain [6] kết hợp biểu diễn thuộc tính hành vi, mạng đồ thị và yếu tố thời gian bùng nổ với hàm mất mát Focal Loss để xử lý lệch lớp nặng trên Yelp.

*Bảng 2.4. Đối chiếu các công trình liên quan nhánh học máy và học sâu Tầng 2*

| Công trình | Phương pháp chính | Dữ liệu và kịch bản | Khoảng trống giải quyết trong đề tài |
|---|---|---|---|
| Ott và cộng sự (2011) [1] | N-gram + LIWC + Linear SVM | OpSpam 1.600 đánh giá, 5-fold | Thay LIWC thương mại bằng 22 đặc trưng mở, khóa chia theo khách sạn chống rò rỉ tên thực thể |
| Rayana và Akoglu (2015) [2] | SpLite + đồ thị mạng đánh giá | YelpNYC, YelpZip | Loại bỏ siêu dữ liệu nhạy cảm rò rỉ, giữ các tín hiệu thuần văn bản cho Tầng 2 |
| Bathla và cộng sự (2022) [5] | Aspect-Sentiment CNN-LSTM | OpSpam, Yelp Restaurant | Chuẩn hóa đánh giá đa bộ dữ liệu tách biệt kèm kiểm thử tái lập trên thuần văn bản |
| Melleng và cộng sự (2023) [4] | Multi-View MLP/CNN + Late Stacking | Amazon cũ, Ott Hotel, Yelp | Loại bộ Amazon cũ gây thiên lệch, chạy stacking chuẩn OOF 5 fold không rò rỉ |
| Chen và cộng sự (2025) [3] | PosAtt-BiLSTM với NN-SPE và HAM | Ott Spam, Yelp | Hiệu chỉnh lỗi công thức mã hóa vị trí, đo đầy đủ PR-AUC, FPR tố oan và ECE |
| Jain và Jain (2026) [6] | Attribute + RelGNN + Temporal GRU | FraudYelpDataset, YelpNYC | Cắt nhánh đồ thị và nhánh thời gian phụ thuộc lô để giữ tính quy nạp độc lập cho từng đánh giá mới |

## Tài liệu tham khảo phần Chương 2 của Khánh (gộp vào `REF_TaiLieuThamKhao.md` khi ghép)

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[2] S. Rayana and L. Akoglu, "Collective opinion spam detection: Bridging review networks and metadata," in Proc. 21th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD), Sydney, Australia, 2015, pp. 985-994, doi: 10.1145/2783258.2783370.

[3] J. Chen, T. Zhang, Z. Yan, Z. Zheng, W. Zhang, and J. Zhang, "Attention-based BiLSTM with positional embeddings for fake review detection," J. Big Data, vol. 12, Art. no. 83, 2025, doi: 10.1186/s40537-025-01130-9.

[4] A. Melleng, A.-J. Loughrey, and Deepak P., "Data fusion for better fake reviews detection," in Proc. Int. Conf. Recent Adv. Nat. Lang. Process. (RANLP), Varna, Bulgaria, 2023, pp. 730-738, doi: 10.26615/978-954-452-092-2_079.

[5] G. Bathla, P. Singh, R. K. Singh, E. Cambria, and R. Tiwari, "Intelligent fake reviews detection based on aspect extraction and analysis using deep learning," Neural Comput. Appl., vol. 34, pp. 20213-20229, 2022, doi: 10.1007/s00521-022-07531-8.

[6] R. Jain and A. K. Jain, "Burst-aware hybrid temporal-graph model for Yelp fraud detection," in Proc. RRRAI, Adv. Intell. Syst. Res., vol. 210, 2026, pp. 163-174, doi: 10.2991/978-94-6239-723-1_15.

[7] M. Armbrust, T. Das, L. Sun, B. Yavuz, S. Zhu, M. Murthy, J. Torres, H. van Hovell, A. Ionescu, A. Luszczak, M. Switakowski, M. Ueshin, X. Li, M. Szafranski, P. Sen, M. Moldovan, A. Ghodsi, R. Xin, and M. Zaharia, "Delta Lake: High-performance ACID table storage over cloud object stores," Proc. VLDB Endow., vol. 13, no. 12, pp. 3411-3424, 2020.

[8] N. Jindal and B. Liu, "Opinion spam and analysis," in Proc. Int. Conf. Web Search Data Min. (WSDM), Palo Alto, CA, USA, 2008, pp. 219-230.
