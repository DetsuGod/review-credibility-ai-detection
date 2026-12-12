<!-- Nháp phần của Lâm trong Chương 2 (Task 44 do Kiệt tổng hợp). Gồm: một tiểu mục cho 2.1 (kiến trúc phân cấp hai tầng và hàng đợi vùng xám), một tiểu mục cho 2.2 (các họ thuật toán Tầng 1 kèm các dòng cho Bảng 2.2 khung 5 tiêu chí) và phần cốt lõi cho 2.3 (hệ thống độ đo đánh giá, hiệu chuẩn xác suất ECE, hiệu chuẩn nhiệt độ và kiểm định bootstrap ghép cặp phân tầng). Người ghép C2_CoSoLyThuyet_CongTrinhLienQuan.md dán từng phần vào đúng vị trí, đánh lại số tiểu mục, bảng và công thức (2.L1) đến (2.L6) theo thứ tự xuất hiện toàn chương, gộp tài liệu tham khảo vào REF_TaiLieuThamKhao.md rồi xóa tệp này. -->

## Phần cho mục 2.1. Khái niệm nền tảng

### 2.1.x. Phân cấp hai tầng và cơ chế kiểm duyệt vùng xám

Trong kiểm duyệt đánh giá trực tuyến hiện đại, hai dạng gian lận phổ biến nhất có bản chất sinh dữ liệu hoàn toàn khác nhau: văn bản do mô hình ngôn ngữ lớn tạo sinh thường mang dấu ấn thống kê ở mức phân bố xác suất từ vựng, độ lặp cấu trúc và mật độ dấu câu, trong khi đánh giá giả do con người viết thuê lại bộc lộ qua các tín hiệu tâm lý ngôn ngữ như tần suất đại từ ngôi thứ nhất, mức độ thiếu chi tiết không gian cụ thể và tính một chiều về cảm xúc. Khi dữ liệu huấn luyện cho hai hiện tượng này đến từ các nguồn khác lĩnh vực, cách tiếp cận phân loại phẳng ba lớp trong cùng một mô hình rất dễ học lối tắt phân biệt chủ đề nguồn thay vì học tín hiệu gian lận thực thụ.

Phân loại có giám sát phân cấp hai tầng khắc phục trực tiếp nhược điểm này bằng cách tách bài toán thành hai bộ phân loại nhị phân nối tiếp: Tầng 1 chỉ tách văn bản do AI tạo sinh khỏi văn bản của con người trên cùng một miền dữ liệu thống nhất; chỉ các đánh giá vượt qua Tầng 1 mới được định tuyến sang Tầng 2 để phân tách giữa người viết giả và khách hàng thật. Cấu trúc này cho phép kiểm soát độc lập hai trần sai số khác nhau về bản chất nghiệp vụ: giữ tỷ lệ nhận nhầm người thành AI ở mức cực thấp (không quá 1,0%) và giữ tỷ lệ tố oan khách hàng thật toàn hệ thống trong giới hạn cho phép (không quá 10,0%). Bên cạnh quyết định tự động, cơ chế vùng xám thiết lập một dải bất định hẹp xung quanh ngưỡng quyết định để chuyển các trường hợp ranh giới sang hàng đợi kiểm duyệt thủ công có sắp xếp ưu tiên, cân bằng giữa chi phí nhân lực duyệt với chi phí bất đối xứng của hai loại sai lầm tự động.

## Phần cho mục 2.2. Phương thức học và thuật toán

### 2.2.x. Các họ thuật toán phân loại văn bản Tầng 1

Các mô hình triển khai cho Tầng 1 bao phủ đủ ba phương thức học chính là học có giám sát truyền thống trên biểu diễn túi từ và văn phong, học sâu có giám sát từ đầu, và học chuyển giao thông qua tinh chỉnh mô hình ngôn ngữ tiền huấn luyện (cùng đối chứng đánh giá không tinh chỉnh hộp trắng).

Hồi quy logistic và máy vectơ hỗ trợ tuyến tính có hiệu chuẩn xác suất (Calibrated LinearSVC) hoạt động trên không gian TF-IDF n-gram chiều cao, tìm siêu phẳng phân tách tối ưu với điều chuẩn L2. Biến thể NBSVM [1] nhân vectơ đặc trưng với tỷ số log-count của mô hình Naive Bayes trước khi đưa vào bộ phân loại tuyến tính, giúp cân bằng độ nhạy với các từ khóa hiếm mang tín hiệu mạnh. Đối với họ cây quyết định tăng cường độ dốc, LightGBM [2] sử dụng thuật toán phân nhánh theo biểu đồ tần suất và phát triển theo lá (leaf-wise) trên biểu diễn nén TruncatedSVD kết hợp nhóm đặc trưng văn phong (độ dài, tỷ lệ dấu câu, chữ số, chữ viết hoa và độ đa dạng từ vựng TTR), cho khả năng nắm bắt tương tác phi tuyến mượt mà và hỗ trợ giải thích chính xác bằng TreeSHAP.

Ở nhóm học sâu và mô hình ngôn ngữ, TextCNN [3] áp dụng các bộ lọc tích chập một chiều với nhiều kích thước cửa sổ khác nhau để trích xuất cụm n-gram cục bộ mà không cần tiền huấn luyện. Phương pháp hộp trắng GPT-2 Zero-shot sử dụng trực tiếp điểm log-likelihood trung bình và entropy từng token do mô hình ngôn ngữ sinh tính ra để nhận diện văn bản có xác suất xuất hiện quá trơn tru; tuy không cần nhãn huấn luyện cho bộ trích xuất, phương pháp này phụ thuộc chặt vào họ mô hình sinh và dễ lệch khi văn bản người thay đổi lĩnh vực. Cuối cùng, nhóm học chuyển giao tinh chỉnh DeBERTa-v3-base [4] khai thác cơ chế chú ý tách biệt giữa biểu diễn nội dung và vị trí tương đối cùng mục tiêu tiền huấn luyện thay thế token kiểu ELECTRA, giúp nắm bắt sắc thái ngữ nghĩa và cấu trúc cú pháp sâu. Bên cạnh hàm mất mát entropy chéo tiêu chuẩn, biến thể CoCoDet [5] bổ sung hàm mất mát biên nhạy chi phí (CSM-Loss) trên không gian cosine chuẩn hóa với biên phạt lớn hơn cho lớp Người so với lớp AI nhằm ép giảm trực tiếp tỷ lệ tố oan văn bản của con người.

*Bảng 2.2 (bổ sung). So sánh khung năm tiêu chí của các thuật toán phân loại Tầng 1*

| Thuật toán | Phương thức học | Nguyên lý cốt lõi | Ưu điểm chính | Nhược điểm chính | Độ phức tạp huấn luyện / suy luận |
|---|---|---|---|---|---|
| TF-IDF + Hồi quy logistic | Học có giám sát tuyến tính | Tối ưu hàm hợp lý cực đại có điều chuẩn L2 trên không gian TF-IDF | Nhanh, tất định, dễ diễn giải trọng số từ vựng | Không nắm bắt thứ tự từ xa và tương tác phi tuyến | O(n * d_nnz) / O(d_nnz) |
| NBSVM [1] | Học có giám sát tuyến tính | Tái trọng số TF-IDF bằng tỷ số log-count Naive Bayes trước phân loại tuyến tính | Bền vững trên văn bản ngắn, bảo thủ với dương tính giả ngoài miền | Phụ thuộc từ vựng bề mặt, bỏ qua ngữ cảnh câu dài | O(n * d_nnz) / O(d_nnz) |
| Calibrated LinearSVC | Học có giám sát tuyến tính | Tối đa hóa lề phân tách kèm hiệu chuẩn xác suất sigmoid ngoài fold | Biên phân tách vững ở chiều cao, xác suất đầu ra tin cậy | Thiếu khả năng mô hình hóa ngữ nghĩa ẩn | O(n * d_nnz) / O(d_nnz) |
| LightGBM (SVD + văn phong) [2] | Học có giám sát (GBDT) | Cây tăng cường độ dốc theo lá trên không gian SVD nén và đặc trưng văn phong | Nắm bắt phi tuyến, suy luận CPU nhanh, giải thích TreeSHAP chính xác | Bước nén SVD làm mất một phần chi tiết từ vựng hiếm và độ dài thô | O(T * n * d_svd * log n) / O(T * D) |
| TextCNN [3] | Học sâu có giám sát | Tích chập một chiều đa cửa sổ kết hợp gộp cực đại theo thời gian | Huấn luyện nhanh trên GPU, bắt cụm từ địa phương tốt | Nhạy cỡ mẫu khi huấn luyện từ đầu, dễ tăng tố oan khi chuyển miền | O(n * L * k * d_emb * C) / O(L * k * d_emb * C) |
| DeBERTa-v3-base (CE / CoCoDet) [4], [5] | Học chuyển giao (Transformer) | Tự chú ý tách biệt nội dung và vị trí; tùy chọn biên nhạy chi phí CSM-Loss | Độ chính xác cao nhất trên văn bản AI, khái quát chéo miền rất vững | Chi phí GPU huấn luyện cao, độ trễ suy luận CPU lớn hơn học máy cổ điển | O(n * L^2 * d_h) / O(L^2 * d_h) |

## Phần cho mục 2.3. Hệ thống độ đo đánh giá, hiệu chuẩn và kiểm định thống kê

Do bài toán có sự mất cân bằng lớp nghiêm trọng trong thực tế và chi phí giữa hai loại sai lầm bất đối xứng (chặn oan khách thật tốn kém hơn bỏ sót một bài giả), đề tài không dùng độ chính xác tổng thể làm tiêu chí chọn mô hình mà xây dựng hệ thống độ đo đa chiều.

Độ đo chính toàn đường ống là Macro-F1, trung bình cộng không trọng số của điểm F1 trên tất cả K lớp (công thức 2.L1), bảo đảm các lớp thiểu số như Người viết thật và Người viết giả đóng góp ngang bằng với lớp AI chiếm đa số. Độ phủ lớp giả (Recall_Gia, công thức 2.L2) đo tỷ lệ đánh giá giả bị phát hiện trong tổng số đánh giá giả thực tế, còn tỷ lệ tố oan khách hàng thật (FPR_to_oan, công thức 2.L3) đo tỷ lệ đánh giá chân thực bị hệ thống gắn nhầm sang lớp Giả hoặc lớp AI.

[EQ:(2.L1)] Macro-F1 = (1 / K) * sum_{k=1..K} (2 * TP_k) / (2 * TP_k + FP_k + FN_k)

[EQ:(2.L2)] Recall_Gia = TP_Gia / (TP_Gia + FN_Gia)

[EQ:(2.L3)] FPR_to_oan = FP_That_bi_chan / (TN_That + FP_That_bi_chan)

Bên cạnh ba độ đo cốt lõi gắn với KPI nghiệp vụ, hệ thống theo dõi thêm hệ số tương quan Matthews (MCC, công thức 2.L4) để đánh giá cân bằng cả bốn ô của ma trận nhầm lẫn ngay cả khi phân phối lớp lệch, cùng diện tích dưới đường cong Precision-Recall (PR-AUC) và ROC-AUC để đo năng lực xếp hạng độc lập với ngưỡng quyết định.

[EQ:(2.L4)] MCC = (TP * TN - FP * FN) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))

Vì ngưỡng quyết định và vùng xám vận hành trực tiếp trên xác suất đầu ra, chất lượng hiệu chuẩn xác suất được đo bằng sai số hiệu chuẩn kỳ vọng ECE [6] chia theo M khoảng xác suất (công thức 2.L5). Một mô hình có điểm ECE càng gần 0 thì mức độ tự tin dự đoán càng khớp với tần suất đúng thực tế. Khi mạng nơ-ron sâu có xu hướng tự tin thái quá, phương pháp hiệu chuẩn nhiệt độ (Temperature Scaling [6], công thức 2.L6) tối ưu một tham số dương duy nhất T* trên tập ngoài fold bằng cách cực tiểu hóa hàm mất mát logarit âm mà không làm thay đổi thứ tự xếp hạng hay điểm ROC-AUC của mô hình.

[EQ:(2.L5)] ECE = sum_{m=1..M} (|B_m| / N) * |acc(B_m) - conf(B_m)|

[EQ:(2.L6)] p_cal(x) = sigmoid(z(x) / T*)

Cuối cùng, để kết luận một mô hình A thực sự vượt trội mô hình B thay vì do may rủi trên cỡ mẫu kiểm thử hữu hạn, nghiên cứu sử dụng kiểm định bootstrap ghép cặp phân tầng [7] với B = 2.000 lượt lấy mẫu có hoàn lại giữ nguyên tỷ lệ từng tầng dữ liệu (nguồn, thực thể, nhãn và cực tính). Tại mỗi lượt b, hiệu số độ đo `delta_b = Macro-F1(A) - Macro-F1(B)` được tính trên cùng tập mẫu rút lại; một cải thiện chỉ được công nhận có ý nghĩa thống kê ở mức 95% khi cận dưới của khoảng tin cậy phân vị 2,5% đến 97,5% lớn hơn hẳn 0.

## Tài liệu tham khảo của phần Lâm trong Chương 2 (Kiệt ghép vào `REF_TaiLieuThamKhao.md`, đánh lại số rồi xóa mục này)

[1] S. Wang and C. D. Manning, "Baselines and bigrams: Simple, good sentiment and topic classification," in Proc. 50th Annu. Meeting Assoc. Comput. Linguistics (ACL), Jeju Island, Korea, 2012, pp. 90-94.

[2] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, Long Beach, CA, USA, 2017, pp. 3146-3154.

[3] Y. Kim, "Convolutional neural networks for sentence classification," in Proc. 2014 Conf. Empir. Methods Nat. Lang. Process. (EMNLP), Doha, Qatar, 2014, pp. 1746-1751.

[4] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in Proc. 11th Int. Conf. Learn. Represent. (ICLR), Kigali, Rwanda, 2023.

[5] Y. Chen et al., "CoCoNUTS / CoCoDet: Cost-Sensitive Margin Learning for AI-Generated Text Detection," in Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL), 2026.

[6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. 34th Int. Conf. Mach. Learn. (ICML), Sydney, Australia, 2017, pp. 1321-1330.

[7] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall/CRC, 1993.
