# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG TRÌNH LIÊN QUAN

## 2.1. Khái niệm nền tảng

### 2.1.1. Phân cấp hai tầng và cơ chế kiểm duyệt vùng xám

Hai dạng gian lận phổ biến trong đánh giá trực tuyến có bản chất sinh dữ liệu khác nhau rõ rệt. Văn bản do mô hình ngôn ngữ lớn tạo sinh để lại dấu ấn thống kê ở phân bố xác suất từ, độ mượt câu cú và tính đồng đều cấu trúc cú pháp [1]. Ngược lại, đánh giá giả do con người viết bộc lộ mâu thuẫn tinh tế ở chiều tâm lý ngôn ngữ như giảm chi tiết không gian cụ thể, tăng đại từ ngôi thứ nhất số ít và thiên về chi tiết ngoại lai quanh chuyến đi hoặc người thân [2]. Nếu gộp cả ba lớp (AI, Người-Giả, Người-Thật) vào một bộ phân loại phẳng, tín hiệu tạo sinh mạnh ở lớp AI dễ lấn át ranh giới tâm lý tinh tế giữa Người-Giả và Người-Thật.

Do đó, đề tài tổ chức bài toán theo kiến trúc phân cấp hai tầng thuần văn bản: Tầng 1 tách văn bản AI khỏi văn bản người viết, chỉ những đánh giá được gán nhãn Người mới đi tiếp xuống Tầng 2 để phân biệt Người-Giả và Người-Thật. Vì tổn thất khi chặn nhầm khách hàng thật lớn hơn nhiều so với bỏ sót một bài giả, hệ thống tích hợp cơ chế vùng xám đối xứng quanh ngưỡng quyết định ở cả hai tầng; các đánh giá rơi vào dải bất định này được chuyển sang hàng đợi kiểm duyệt viên nhằm kiểm soát chặt tỷ lệ tố oan.

### 2.1.2. Chất lượng dữ liệu sáu khía cạnh và khung chẩn đoán AccTEMPO

Chất lượng dữ liệu được đo theo mức độ phù hợp đối với mục tiêu khai phá dữ liệu ở mức hạt từng bản ghi qua sáu khía cạnh chuẩn gồm tính đầy đủ, tính chính xác, tính nhất quán, tính hợp lệ, tính duy nhất và tính kịp thời [3]. Khi thiếu đối chiếu thực địa trực tiếp cho tính chính xác, đề tài kết hợp quy tắc kiểm tra mâu thuẫn nội tại với phương pháp học tự tin nhằm ước lượng tỷ lệ nghi ngờ nhiễu nhãn trên tập huấn luyện [4].

Để kiểm chứng làm sạch dữ liệu có thực sự cải thiện mô hình thay vì tạo hiệu năng ảo do rò rỉ, đề tài sử dụng khung chẩn đoán AccTEMPO kết hợp điểm hiệu năng phân loại tổng hợp với điểm vệ sinh dữ liệu mở rộng (gồm sáu tiêu chí khuyết thiếu, độ lệch phân phối, độ hỗn loạn nhãn, độ trôi, hiệu lực định dạng và kiểm toán chống rò rỉ):

[EQ:(2.1)] M3 = S_{perf}^{0,6} · S_{san+}^{0,4}

Trong đó: M3 là chỉ số liên hợp của khung AccTEMPO (không đơn vị, từ 0 đến 1); S_{perf} là điểm hiệu năng phân loại tổng hợp từ Macro-F1, độ chính xác cân bằng, MCC và Kappa (từ 0 đến 1); S_{san+} là điểm vệ sinh dữ liệu mở rộng (từ 0 đến 1). Cấu trúc nhân lũy thừa trong công thức (2.1) bảo đảm mọi sai sót nghiêm trọng về vệ sinh dữ liệu hoặc rò rỉ lối tắt đều kéo giảm mạnh chỉ số liên hợp. M3 được tính cho từng tổ hợp mô hình và mốc độ dài đọc (25%, 50%, 75% và 100% văn bản), sau đó lấy trung bình theo mô hình thành M2 của từng mốc và cộng có trọng số 0,4, 0,3, 0,2 và 0,1 thành chỉ số tổng hợp M1 của mỗi phiên bản dữ liệu.

## 2.2. Phân loại phương thức học và các họ thuật toán áp dụng

Để tránh thiên kiến của một họ mô hình đơn lẻ, toàn bộ nghiên cứu đối chứng năm phương thức học chính như tổng hợp trong Bảng 2.1.

*Bảng 2.1. Phân loại phương thức học của các thuật toán áp dụng trong đề tài*

| Phương thức học | Vai trò trong hệ thống | Các thuật toán và kiến trúc tiêu biểu |
|---|---|---|
| Học không giám sát | Khai phá cấu trúc tự nhiên, phát hiện ngoại lai và thiết kế làm giàu | K-Means, GMM, Ward, HDBSCAN; Isolation Forest, LOF, quy tắc khoảng tứ phân vị |
| Học có giám sát truyền thống | Mô hình cơ sở và động cơ suy luận CPU gọn nhẹ ở cả hai tầng | TF-IDF kết hợp Hồi quy logistic, NBSVM, LinearSVC hiệu chuẩn, LightGBM |
| Học sâu có giám sát từ đầu | Đối chứng mạng nơ-ron không tiền huấn luyện trên chuỗi từ và ký tự | TextCNN, Char-CNN, BiLSTM, PosAtt-BiLSTM |
| Học chuyển giao tinh chỉnh toàn phần | Mô hình chủ lực Tầng 1 và ứng viên Transformer Tầng 2 | DeBERTa-v3-base (entropy chéo và CoCoDet), DistilBERT-base, RoBERTa-base |
| Học chuyển giao hiệu quả tham số | Mô hình chủ lực Tầng 2 và nhánh hợp nhất có cổng trên GPU bộ nhớ hạn chế | Qwen2.5-3B-Instruct 4-bit kết hợp rsLoRA và đầu trộn có cổng |

### 2.2.1. Học không giám sát: gom cụm và phát hiện ngoại lai

Nhóm học không giám sát khai thác không gian đặc trưng đầu vào không dùng nhãn qua bốn họ thuật toán: K-Means phân hoạch theo tâm cụm [5], mô hình hỗn hợp Gaussian ước lượng bằng thuật toán tối đa hóa kỳ vọng [6], gom cụm phân cấp Ward tối thiểu hóa phương sai nội cụm [7] và HDBSCAN phát hiện cụm theo mật độ phân cấp có khả năng tách điểm nhiễu [8]. Chất lượng gắn kết nội bộ được đánh giá bằng hệ số Silhouette [9]. Song song đó, ba phương pháp phát hiện ngoại lai gồm Isolation Forest [10], nhân tố ngoại lai cục bộ LOF [11] và quy tắc khoảng tứ phân vị được phối hợp để nhận diện các đánh giá cực ngắn, cực dài hoặc lệch phong cách.

### 2.2.2. Học có giám sát truyền thống và học sâu từ đầu ở hai tầng

Ở Tầng 1, bên cạnh mốc cơ sở TF-IDF kết hợp Hồi quy logistic, đề tài triển khai NBSVM kết hợp tỷ số logarit Naive Bayes với bộ phân loại tuyến tính điều chuẩn L2 [12], LinearSVC hiệu chuẩn năm phân đoạn và LightGBM trên không gian nén ngữ nghĩa ghép mười hai đặc trưng văn phong [13]. Nhánh học sâu từ đầu sử dụng TextCNN tích chập đa cửa sổ [14], đặt cạnh đối chứng hộp trắng không huấn luyện lại bằng GPT-2.

Ở Tầng 2 thuần văn bản, nhánh học máy lai kết hợp TF-IDF mức từ và ký tự với hai mươi hai đặc trưng tâm lý ngôn ngữ và văn phong qua hai đại diện là LinearSVC lai hiệu chuẩn và LightGBM lai. Nhánh học sâu từ đầu triển khai PosAtt-BiLSTM [15] kết hợp mã hóa vị trí hình sin không âm với mạng hồi tiếp hai chiều có chú ý, đối chứng trực tiếp với TextCNN và Char-CNN.

### 2.2.3. Học chuyển giao nhánh Transformer và Mô hình ngôn ngữ lớn

Chiến lược tinh chỉnh toàn phần áp dụng trên các bộ mã hóa hai chiều như DeBERTa-v3-base với cơ chế chú ý tách rời nội dung và vị trí tương đối cùng tiền huấn luyện kiểu ELECTRA [16] và DistilBERT-base. Ở Tầng 1, bên cạnh entropy chéo tiêu chuẩn, nhóm đối chứng biến thể CoCoDet sử dụng hàm mất mát biên góc nhạy chi phí nhằm mở rộng vùng bảo vệ lớp Người-Thật [17].

Chiến lược tinh chỉnh hiệu quả tham số áp dụng trên Qwen2.5-3B-Instruct lượng tử hóa bốn bit kèm nhánh thích nghi hạng thấp ổn định hạng rsLoRA [18], chia hệ số cập nhật cho căn bậc hai của hạng để ổn định gradient khi mở rộng dung lượng biểu diễn. Bảng 2.2 đối chiếu bảy họ thuật toán cốt lõi theo khung năm tiêu chí chuẩn.

*Bảng 2.2. So sánh các họ thuật toán chính theo khung năm tiêu chí*

| Họ thuật toán | Loại mô hình | Ý tưởng cốt lõi | Quy mô và phức tạp | Ưu điểm chính | Nhược điểm chính |
|---|---|---|---|---|---|
| K-Means, Ward, HDBSCAN | Học không giám sát | Phân hoạch theo tâm, phương sai phân cấp hoặc mật độ cục bộ | Tuyến tính đến bậc hai theo số mẫu | Không cần nhãn, phát hiện cấu trúc tự nhiên và nhiễu | Nhạy thang đo và số chiều; không tối ưu trực tiếp cho nhãn |
| Isolation Forest, LOF | Phát hiện ngoại lai | Cô lập bằng cây ngẫu nhiên hoặc mật độ láng giềng cục bộ | Tuyến tính logarit đến bậc hai | Tách tốt đánh giá cực ngắn, cực dài hoặc lệch văn phong | Ngưỡng ngoại lai cần hiệu chỉnh theo miền |
| NBSVM, Hybrid LinearSVC | Học máy tuyến tính | Tối đa hóa biên tuyến tính trên túi từ ghép văn phong | Thấp (đặc trưng thưa chiều cao) | Suy luận CPU gần tức thời, ít quá khớp | Hạn chế khi nắm bắt ẩn ý và ngữ cảnh dài |
| LightGBM lai | Cây tăng cường gradient | Chuỗi cây quyết định trên ngữ nghĩa nén và tâm lý ngôn ngữ | Trung bình (vài trăm cây) | Bắt tương tác phi tuyến tốt, giải thích minh bạch | Phụ thuộc chất lượng đặc trưng thiết kế thủ công |
| TextCNN, PosAtt-BiLSTM | Học sâu từ đầu | Tích chập đa cửa sổ hoặc hồi tiếp hai chiều kèm chú ý vị trí | Vài triệu tham số | Tự học cụm từ và mạch câu không cần kỹ thuật đặc trưng dày | Đòi hỏi dữ liệu lớn, kém ổn định trên tập vừa |
| DeBERTa-v3-base, RoBERTa-LSTM | Transformer tinh chỉnh toàn phần | Chú ý tách rời nội dung với vị trí hoặc ghép hồi tiếp | 184,42 triệu (DeBERTa) và 128,33 triệu tham số | Hiệu năng rất cao ở cả hai tầng, nhạy dấu vết cú pháp | Cần GPU khi huấn luyện, giới hạn độ dài chuỗi |
| Qwen2.5-3B kết hợp rsLoRA | LLM tinh chỉnh 4-bit | Lượng tử hóa 4-bit kèm thích nghi hạng thấp ổn định hạng | 3,12 tỷ tham số (huấn luyện 29,94 triệu, tức 0,96%) | Suy luận ngữ nghĩa sâu mạnh ở Tầng 2, chạy trên GPU tầm trung | Độ trễ cao hơn mô hình nhẹ, cần hiệu chuẩn xác suất |

## 2.3. Hệ thống độ đo đánh giá, hiệu chuẩn xác suất và kiểm định thống kê

Do tính bất đối xứng chi phí trong kiểm duyệt đánh giá trực tuyến, nhóm sử dụng bộ mười hai nhóm độ đo gắn với mục tiêu nghiệp vụ, hiệu chuẩn xác suất và kiểm định thống kê như trình bày trực tiếp trong Bảng 2.3. Biểu thức toán học chi tiết của các độ đo này được tổng hợp đầy đủ tại Phụ lục F.

*Bảng 2.3. Hệ thống độ đo đánh giá, hiệu chuẩn xác suất và kiểm định thống kê áp dụng trong đề tài*

| Độ đo / Phương pháp | Ý nghĩa và công dụng chính | Vai trò và ngưỡng mục tiêu |
|---|---|---|
| Macro-F1 | Trung bình không trọng số F1 trên tất cả các lớp | Độ đo chính chọn mô hình (sàn từ 0,82, mục tiêu từ 0,85) |
| Precision và F1 từng lớp | Đo độ chính xác dương và cân bằng từng lớp AI, Người-Giả, Người-Thật | Theo dõi chất lượng chi tiết ở cả hai tầng |
| Recall lớp Giả | Tỷ lệ đánh giá giả phát hiện đúng trên tổng số bài giả thực tế | Độ đo nghiệp vụ cốt lõi (tối thiểu 80%; mục tiêu từ 85%) |
| FPR tố oan | Tỷ lệ đánh giá thật bị chặn nhầm thành Giả hoặc AI | Ràng buộc rủi ro (tối đa 10% toàn hệ thống; tối đa 1% ở Tầng 1) |
| Độ chính xác cân bằng và Kappa | Đo hiệu năng trung bình lớp và độ đồng thuận vượt ngẫu nhiên | Thành phần cấu tạo điểm hiệu năng trong AccTEMPO |
| Hệ số MCC | Độ đo cân bằng cả bốn ô ma trận nhầm lẫn khi lớp lệch | Kiểm tra độ ổn định giữa các miền dữ liệu |
| ROC-AUC và PR-AUC | Năng lực xếp hạng xác suất trên toàn miền ngưỡng | So sánh năng lực tổng thể giữa các họ mô hình |
| Silhouette và ARI | Đánh giá gắn kết nội bộ cụm và tương đồng với nhãn ngoài | Đánh giá gom cụm không giám sát ở giai đoạn làm giàu dữ liệu |
| ECE và Co giãn nhiệt độ | Đo độ lệch xác suất và hiệu chuẩn nhiệt độ ngoài phân đoạn [19] | Bảo đảm độ tin cậy xác suất cho vùng xám trước khi khóa ngưỡng |
| PSI, phân kỳ JSD và KS | Đo mức độ trôi phân phối đầu vào và xác suất dự đoán | Giám sát vận hành (PSI dưới 0,10 ổn định; trên 0,25 báo động) |
| Tổng chi phí kiểm duyệt | Quy đổi tổn thất tố oan, bỏ sót và vùng xám trên 10.000 đánh giá | Đánh giá giá trị kinh tế và độ nhạy theo tỷ lệ chi phí phạt |
| Bootstrap ghép cặp và McNemar | Tái lấy mẫu 2.000 lần tính CI95 và kiểm định ghép cặp mức 0,05 [20] | Điều kiện bắt buộc cho mọi khẳng định vượt trội so với cơ sở |

## 2.4. Lý thuyết hợp nhất có cổng mô hình ngôn ngữ lớn, làm giàu dữ liệu và giám sát độ trôi

### 2.4.1. Hợp nhất có cổng giữa mô hình ngôn ngữ lớn Qwen2.5-3B và đặc trưng tâm lý ngôn ngữ Ott

Kiến trúc nâng cao cho Tầng 2 thuần văn bản kết hợp năm nền tảng lý thuyết bổ trợ trực tiếp: (1) lý thuyết dấu ấn tâm lý ngôn ngữ của Ott và cộng sự [2] với mười hai tín hiệu phản ánh khác biệt hành vi viết giả (đại từ ngôi thứ nhất và thứ ba, từ không gian, từ ngoại lai, tính từ cực đại, từ tương phản, chữ số, đa dạng từ vựng, độ dài câu, dấu câu và chữ in hoa); (2) tinh chỉnh hiệu quả tham số bốn bit ổn định hạng QLoRA và rsLoRA [18] trên Qwen2.5-3B; (3) cơ chế hợp nhất đa nguồn có cổng (Gated Semantic-Psycholinguistic Fusion) tự động điều tiết tỷ trọng giữa biểu diễn ngữ nghĩa sâu và vector tâm lý ngôn ngữ cho từng đánh giá; (4) hàm mất mát tập trung nhạy chi phí bất đối xứng (Asymmetric Focal Loss) tập trung vào mẫu khó gần ranh giới và phạt nặng hơn lỗi tố oan khách thật; và (5) hiệu chuẩn xác suất bằng co giãn nhiệt độ ngoài phân đoạn [19] trước khi áp ngưỡng vùng xám.

### 2.4.2. Lý thuyết làm giàu dữ liệu, kho dữ liệu Lakehouse và giám sát độ trôi

Làm giàu dữ liệu gồm làm giàu chiều ngang (đặc trưng văn phong, cụm ẩn, giá trị hồi quy) và chiều dọc (dữ liệu ngoại sinh). Do đặc trưng thêm vào có nguy cơ gây quá khớp hoặc rò rỉ trên tập quy mô vừa, đề tài đối chứng trực tiếp giữa dữ liệu gốc và dữ liệu làm giàu qua bốn cổng sàng lọc định lượng G1 đến G4 (chống rò rỉ, trung thực nhãn, hữu ích có ý nghĩa thống kê và ổn định phân phối). Ở tầng triển khai doanh nghiệp, kho dữ liệu kế thừa kiến trúc Delta Lakehouse [21] kết hợp lưu trữ linh hoạt với toàn vẹn giao dịch ACID, lược đồ hình sao OLAP cho các chỉ số tỷ lệ không cộng được và cơ chế giám sát trôi đa trục bằng PSI, JSD và kiểm định KS (chi tiết tại Chương 6).

## 2.5. Khảo sát công trình liên quan và khoảng trống nghiên cứu

Nhóm thực hiện khảo sát có hệ thống cho cả hai tầng bài toán xuyên suốt bốn họ thuật toán từ học máy truyền thống, học sâu từ đầu, Transformer tinh chỉnh đến mô hình ngôn ngữ lớn.

Ở Tầng 1, Salminen và cộng sự (2022) [1] xây dựng bộ 40.432 đánh giá sản phẩm kèm văn bản GPT-2 và đối chứng NBSVM với RoBERTa, trong khi Chen và cộng sự [17] đề xuất hàm mất mát biên góc bất đối xứng CoCoDet nhằm giảm tỷ lệ nhận nhầm người thành AI; tuy nhiên các công trình này dừng ở bài toán nhị phân độc lập và chưa đánh giá tố oan ngoài miền khi ghép nối tiếp với đánh giá dịch vụ người thật.

Ở Tầng 2, Ott và cộng sự (2011, 2013) [2] cùng Li và cộng sự (2014) [22] thiết lập chuẩn OpSpam và đa lĩnh vực Deception bằng đặc trưng n-gram và tâm lý ngôn ngữ, trong khi Jindal và Liu (2008) [23], Rayana và Akoglu (2015) [24], Melleng và cộng sự (2023) [30], Bathla và cộng sự (2022) [31] cùng Jain và Jain (2026) [32] bổ sung đặc trưng hành vi, khía cạnh và đồ thị nhưng hạn chế với tài khoản mới thiếu lịch sử. Nhánh học sâu từ đầu gồm PosAtt-BiLSTM của Chen và cộng sự [15], còn nhánh Transformer gồm BERT, RoBERTa-LSTM và DeBERTa của Kennedy và cộng sự [26], Barsever và cộng sự [33], Catelli và cộng sự [34], Mohawesh và cộng sự [25] và Geetha và cộng sự [27]. Ở nhánh mô hình ngôn ngữ lớn, Markowitz và Hancock (2024) [28] cùng Papantoniou và cộng sự (2025) [35] chỉ ra thiên kiến tin thật cực cao (lên tới 99,36%) ở chế độ không tinh chỉnh, trong khi Miah và cộng sự (2025) [29] chứng minh tinh chỉnh LLaMA-3.1 vượt trội nhắc mẫu GPT-4o nhưng chưa kết hợp đầu trộn có cổng tâm lý ngôn ngữ và hàm mất mát bất đối xứng. Bảng 2.4 tổng hợp đối chiếu các công trình tiêu biểu và khoảng trống mà đề tài giải quyết.

*Bảng 2.4. Đối chiếu các công trình liên quan theo hai tầng bài toán, từng họ thuật toán và đóng góp của đề tài*

| Tầng và họ thuật toán | Công trình tiêu biểu | Phạm vi và tiếp cận | Hạn chế còn tồn tại | Đóng góp khắc phục của đề tài |
|---|---|---|---|---|
| Tầng 1, Học máy và Transformer | Salminen và cộng sự (2022) [1] | 40.432 đánh giá AI và Người; NBSVM và RoBERTa | Chưa tách Người-Giả, chưa đo tố oan ngoài miền dịch vụ | Đưa vào Tầng 1 kèm ràng buộc tố oan ngoài miền dưới 1% |
| Tầng 1, Transformer nhạy chi phí | Chen và cộng sự [17] | Hàm mất mát biên góc bất đối xứng CoCoDet | Chưa kiểm định đa hạt giống và chưa ghép hai tầng | Đối chứng trực tiếp với DeBERTa entropy chéo trên năm hạt giống |
| Tầng 2, Học máy và hành vi | Ott và cộng sự [2]; Li và cộng sự [22]; Rayana và Akoglu [24] | OpSpam, Deception và đồ thị; SVM, tâm lý, SAGE | Phụ thuộc hành vi hoặc chưa khóa chia theo khách sạn | Thuần văn bản 100%, khóa chia theo khách sạn, mở rộng ba lớp |
| Tầng 2, Học sâu từ đầu | Chen và cộng sự [15] | Đánh giá giả thuần văn bản; PosAtt-BiLSTM | Thiếu đối chứng đa phương thức, vùng xám và quy đổi chi phí | Đối chứng năm phương thức học, bổ sung vùng xám và Demo |
| Tầng 2, Transformer tinh chỉnh | Kennedy [26]; Catelli [34]; Mohawesh [25]; Geetha [27] | Đánh giá giả thuần văn bản; BERT, RoBERTa-LSTM, DeBERTa | Nguy cơ lộ thực thể, thiếu kiểm định năm hạt giống và giám sát | Khóa chia thực thể, năm hạt giống, mở kiểm thử một lần và giám sát |
| Tầng 2, LLM không tinh chỉnh | Markowitz và Hancock [28]; Papantoniou [35] | Phát hiện gian dối không tinh chỉnh và đa văn hóa | Thiên kiến tin thật rất cao (tới 99,36%), dễ bỏ sót bài giả | Không dùng nhắc mẫu đơn thuần; tinh chỉnh có giám sát kiểm soát FPR |
| Tầng 2, LLM tinh chỉnh | Miah và cộng sự (2025) [29] | Tinh chỉnh LLaMA-3.1 so với nhắc mẫu GPT-4o | Chưa có đầu trộn có cổng tâm lý, mất mát bất đối xứng và hiệu chuẩn | Qwen2.5-3B 4-bit ghép cổng 12 đặc trưng Ott, mất mát bất đối xứng và OOF |

Tổng hợp từ Bảng 2.4, đề tài lấp đầy bảy khoảng trống chính: thống nhất bài toán ba lớp thuần văn bản hai tầng; gắn vùng xám với kiểm soát tố oan và chi phí nghiệp vụ; kiểm toán rò rỉ và khóa chia theo thực thể; kiểm định năm hạt giống kèm hiệu chuẩn OOF và mở tập kiểm thử một lần; hợp nhất có cổng Qwen2.5-3B với 12 đặc trưng tâm lý ngôn ngữ; báo cáo minh bạch kết quả đóng hướng làm giàu bảng; và khép kín bằng Web Demo hai chế độ CPU/GPU cùng kiến trúc Lakehouse và giám sát độ trôi.
