# THUYẾT MINH ĐỀ TÀI ĐỒ ÁN MÔN HỌC DS317

## Phần A. Thông tin hành chính

| Mục | Nội dung |
|:---|:---|
| Tên đề tài (tiếng Việt) | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Tên đề tài (tiếng Anh) | Credibility Analysis and AI-Generated Content Detection in Online Reviews |
| Nhóm thực hiện | Nhóm 4, Lớp DS317.R11<br>Huỳnh Văn Lên (24520948, 24520948@gm.uit.edu.vn) - Thành viên<br>Trần Duy Khánh (24520798, 24520798@gm.uit.edu.vn) - Thành viên<br>Vũ Đình Hải (24520444, 24520444@gm.uit.edu.vn) - Thành viên<br>Ngô Bảo Lâm (24520931, 24520931@gm.uit.edu.vn) - Thành viên |
| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn, SĐT: 0934727105) |
| Giảng viên hướng dẫn | ThS. Nguyễn Thị Anh Thư |
| Thời gian thực hiện | Trong thời gian học bộ môn DS317 |

## Phần B. Nội dung chuyên môn

### Mục 1. Bối cảnh và lý do chọn đề tài

Trên các nền tảng thương mại điện tử và dịch vụ trực tuyến (khách sạn, nhà hàng, phòng khám), bài đánh giá của khách hàng đóng vai trò then chốt trong quyết định mua sắm và lựa chọn dịch vụ. Tuy nhiên, sự gia tăng của hai nguồn đánh giá sai lệch gồm bài đánh giá giả do người viết thuê tạo ra và bài đánh giá sinh tự động bằng các mô hình ngôn ngữ lớn (AI) đang làm suy giảm nghiêm trọng độ tin cậy của hệ thống. Đề tài đặt trong bối cảnh giả định một nền tảng tiếp nhận đánh giá theo lô mỗi ngày, dùng lô chuẩn 10.000 đánh giá khi quy đổi giá trị nghiệp vụ. Bộ phận kiểm duyệt nội dung là nơi sử dụng kết quả để quyết định Đăng, chuyển vào Hàng đợi hoặc Chặn từng bài. Hiện nay, quy trình kiểm duyệt thủ công kết hợp các luật lọc từ khóa cố định không theo kịp khối lượng đánh giá tiếp nhận theo lô hằng ngày. Khi mô phỏng bằng quy tắc dựa trên mật độ đại từ ngôi thứ nhất trên tập khách sạn OpSpam, tỷ lệ bỏ sót bài giả lên tới 37,50% trong khi tỷ lệ chặn nhầm bài thật lên tới 45,28%.

Hậu quả của hai loại sai sót trong kiểm duyệt mang tính bất đối xứng rõ rệt. Bỏ sót bài gian lận làm người tiêu dùng bị dẫn dắt sai lệch và xói mòn niềm tin dài hạn, nhưng chặn nhầm bài đánh giá thật của khách hàng lại gây khiếu nại tức thì và mất người dùng ngay lập tức. Khai phá dữ liệu văn bản kết hợp học máy có giám sát và kiểm soát ngưỡng quyết định là hướng tiếp cận phù hợp nhất vì cho phép tự động sàng lọc lô đánh giá lớn chỉ từ nội dung văn bản (không phụ thuộc siêu dữ liệu tài khoản độc quyền), tách riêng hai dạng gian lận và khống chế chặt trần tỷ lệ tố oan khách hàng thật.

### Mục 2. Mục tiêu đề tài

Mục tiêu tổng quát của đề tài là xây dựng hệ thống phân loại phân cấp hai tầng thuần văn bản có khả năng phát hiện chính xác bài đánh giá do AI tạo sinh và bài đánh giá giả do con người viết, kèm cơ chế vùng xám kiểm duyệt và giám sát độ trôi phân phối bằng chỉ số ổn định tổng thể (PSI) trong vận hành thực tế.

Mục tiêu tổng quát được cụ thể hóa thành bốn mục tiêu đo lường được gắn với các sản phẩm bàn giao rõ ràng: (1) Hoàn thiện bộ dữ liệu sạch đã chuẩn hóa, khử trùng lặp, chia tập chống rò rỉ theo thực thể khách sạn và đánh giá đầy đủ sáu khía cạnh chất lượng dữ liệu (bàn giao mã nguồn tiền xử lý và báo cáo chất lượng dữ liệu). (2) Xây dựng và đánh giá hệ thống phân loại hai tầng thuần văn bản vượt mô hình cơ sở hồi quy logistic (0,7401), đạt Macro-F1 ba lớp tối thiểu 0,85, độ phủ (Recall) lớp Người-Giả từ 80% trở lên và giữ tỷ lệ tố oan (FPR) tối đa 10% trên tập kiểm chuẩn OpSpam (bàn giao mô hình và nhật ký thực nghiệm). (3) Kiểm chứng định lượng nhánh phân tích không giám sát và làm giàu dữ liệu thuần văn bản qua bốn cổng kiểm định chống rò rỉ, đồng thời đánh giá khả năng chuyển lĩnh vực sang nhà hàng và bác sĩ (bàn giao báo cáo thực nghiệm năm hạt giống). (4) Đóng gói ứng dụng demo tương tác trên nền web tích hợp kiểm duyệt đơn lẻ, xử lý lô, bảng điều khiển chỉ số nghiệp vụ và giám sát độ trôi PSI (bàn giao ứng dụng demo và báo cáo đồ án).

### Mục 3. Phát biểu bài toán khai phá dữ liệu

Đề tài thuộc nhóm bài toán phân loại có giám sát phân cấp ba lớp (kết hợp bài toán bổ trợ gom cụm, phát hiện ngoại lai và hồi quy cực tính ở nhánh phân tích và làm giàu dữ liệu). Hai phương án phẳng ba lớp và phân cấp hai tầng đã được kiểm chứng nhanh và thẩm định tính khả thi ở Bảng PL.1, trong đó phương án hai tầng được chọn (Hình PL.1). Bài toán được phát biểu theo cấu trúc chuẩn như sau:

- Cho trước: Tập văn bản đánh giá tiếng Anh công khai gồm 40.432 bài đánh giá sản phẩm (AI và Người), 1.600 bài đánh giá khách sạn OpSpam (Người-Thật và Người-Giả, chia tách theo 12/4/4 khách sạn) và 2.836 bài đa lĩnh vực Deception dùng để đo riêng, trong đó kiểm định chéo lĩnh vực chỉ dùng phần ngoài OpSpam.
- Cần tìm: Hàm phân loại phân cấp hai tầng xác định mỗi bài đánh giá thuộc một trong ba lớp gồm AI (do trí tuệ nhân tạo tạo sinh), Người-Giả (do con người viết giả) hoặc Người-Thật (do khách hàng thật viết).
- Đầu vào của mô hình: Nội dung văn bản thuần sau chuẩn hóa (UTF-8, giải mã HTML, gộp khoảng trắng) cho cả hai tầng. Riêng tầng hai kết hợp thêm 12 đặc trưng tâm lý ngôn ngữ trích trực tiếp từ văn bản. Mọi cột siêu dữ liệu có nguy cơ lộ nguồn hay lộ nhãn bị cấm đưa vào mô hình.
- Đầu ra của mô hình: Xác suất tầng một thuộc lớp AI và xác suất tầng hai thuộc lớp Người-Giả nằm trong đoạn [0, 1], nhãn phân loại ba lớp cuối cùng cùng khuyến nghị hành động Đăng, Hàng đợi kiểm duyệt (vùng xám ±0,05 quanh ngưỡng) hoặc Chặn kèm giải thích cục bộ.
- Ràng buộc: Tỷ lệ tố oan (FPR) trên Người-Thật không quá 10% trên OpSpam, FPR tầng một trên văn bản người viết ngoài miền không quá 1%, huấn luyện trên GPU Kaggle T4 miễn phí, xử lý xong lô đánh giá mới ngay trong ngày trên CPU và thời gian chạy trọn quy trình trình diễn Demo dưới 3 phút, tái lập với hạt giống 317 (và năm hạt giống 2026 đến 2030 khi so sánh), khóa tập kiểm thử chỉ mở duy nhất một lần. Mỗi bài bị Chặn hoặc vào Hàng đợi phải chỉ ra được yếu tố chính dẫn đến dự đoán.
- Ngoài phạm vi: Đánh giá không phải tiếng Anh, văn bản sinh bởi các mô hình thế hệ mới từ GPT-4 trở đi, phân tích đồ thị mạng lưới tài khoản và yêu cầu phản hồi thời gian thực mức mili giây.

### Mục 4. Tổng quan các công trình liên quan

Nhóm đã khảo sát 46 công trình học thuật và chọn lọc bảy nghiên cứu tiêu biểu nhất liên quan trực tiếp đến hai tầng phân loại để đối chiếu phương pháp, dữ liệu, kết quả và hạn chế như tổng hợp trong Bảng 1.

| Công trình | Dữ liệu và phạm vi | Phương pháp chính | Kết quả chính | Hạn chế còn tồn tại |
|:---|:---|:---|:---|:---|
| Ott và cộng sự [1, 8] | OpSpam 1.600 bài khách sạn (tích cực và tiêu cực) | Đặc trưng n-gram, tâm lý ngôn ngữ và SVM | Độ chính xác 89,8% khi tách khách sạn | Chưa xét lớp AI và chuyển lĩnh vực |
| Li và cộng sự [2] | Deception 2.836 bài đa miền | Mô hình chủ đề SAGE và đặc trưng tổng quát | Suy giảm mạnh ở lĩnh vực bác sĩ | Chưa khai thác biểu diễn sâu từ LLM |
| Salminen và cộng sự [3] | Fake Reviews 40.432 bài sản phẩm | Tinh chỉnh RoBERTa phân loại AI và Người | Độ chính xác khoảng 96% | Không phân tách lớp Người-Giả |
| Mohawesh và cộng sự [4] | OpSpam và dữ liệu đánh giá giả | Mô hình lai RoBERTa kết hợp LSTM tăng cường | F1 đạt 94 đến 95% trên OpSpam | Chia ngẫu nhiên 80/20 gây lộ tên khách sạn |
| Geetha và cộng sự [5] | Đánh giá trực tuyến nhiều miền | DeBERTa tiền huấn luyện tối ưu siêu tham số kiểu bướm chúa | Vượt chuẩn BERT và BiLSTM | Chưa đặt trần FPR và hàng đợi vùng xám |
| Miah và cộng sự [6] | Dữ liệu lừa dối đa phương thức | Đánh giá khả năng phát hiện gian dối của các LLM | Chứng minh ưu thế của LLM tinh chỉnh so với nhắc mẫu | Chủ yếu khảo sát đa phương thức, chưa ghép tín hiệu tâm lý cho văn bản đánh giá |
| Chen và cộng sự [7] | Phản biện khoa học do AI tạo sinh (CoCoNUTS) | Tách nội dung khỏi phong cách bề mặt gây nhiễu | Cải thiện phát hiện văn bản AI khi lệch phong cách | Chỉ giải quyết tầng một trên miền phản biện khoa học |

*Bảng 1. Tổng quan bảy công trình nghiên cứu liên quan trực tiếp đến đề tài*

Từ Bảng 1, đề tài tập trung giải quyết ba khoảng trống chính: (1) Hợp nhất bài toán phát hiện văn bản AI và đánh giá giả do người viết vào một kiến trúc hai tầng thống nhất thay vì xử lý tách rời. (2) Siết chặt chia tách theo thực thể khách sạn và thuần văn bản để loại bỏ rò rỉ thông tin tên thực thể. (3) Kết hợp hiệu chuẩn xác suất với trần FPR tối đa 10%, vùng xám kiểm duyệt và giám sát độ trôi PSI khép kín.

### Mục 5. Mô tả dữ liệu

Trong đồ án, Tập 1 là bộ hợp nhất giữa nguồn khách sạn OpSpam (S1a) và nguồn sản phẩm Fake Reviews (S2), còn Tập 2 là bộ đa lĩnh vực Deception (S1b). Sáu thành phần mô tả dữ liệu được trình bày tại Bảng 2, kèm bảng kiểm kê bảy tiêu chí ở Bảng PL.2 và từ điển dữ liệu từng thuộc tính ở Bảng PL.3.

| Thành phần | Nội dung mô tả tổng hợp |
|:---|:---|
| Nguồn dữ liệu | Ba nguồn công khai: OpSpam v1.4 (https://myleott.com/op_spam_v1.4.zip, CC BY-NC-SA 3.0, 05/12/2026) [1, 8], Deception (https://deception-archive.net/datasets/li-2014, công khai học thuật, 06/12/2026) [2] và Fake Reviews (https://osf.io/tyue9/, CC-BY 4.0, 03/12/2026) [3]. Cách thu thập: Bài giả của OpSpam do người viết thuê trên Amazon Mechanical Turk viết, bài thật lấy từ TripAdvisor và các trang đặt phòng. Deception bổ sung bài do nhân viên viết và hai lĩnh vực nhà hàng, bác sĩ. Fake Reviews gồm đánh giá Amazon do người viết và văn bản sinh bằng GPT-2. |
| Quy mô | OpSpam gồm 1.600 tệp văn bản (1,17 MB nén), Deception gồm 2.836 dòng x 14 cột (2,45 MB, trong đó 1.600 mẫu trùng OpSpam) và Fake Reviews gồm 40.432 dòng x 4 cột (15,32 MB). Không có ngày đăng từng bài (thu thập giai đoạn 2011 đến 2019). |
| Từ điển dữ liệu | Lược đồ hợp nhất của Tập 1 gồm 19 thuộc tính chuẩn hóa (nội dung đánh giá, nhãn gốc, nhãn tầng 1, nhãn tầng 2, nhãn ba lớp, nguồn, bộ kiểm chuẩn, lĩnh vực, thực thể, số sao, danh mục thô, loại người viết, cực tính, phân đoạn gốc, mã đánh giá, mã nhóm chia, phân đoạn kiểm định, mã cụm gần trùng, phiên bản dữ liệu). Tập 2 gồm 16 thuộc tính, có thêm mã đối chiếu với OpSpam. Kiểu dữ liệu, ý nghĩa, miền giá trị và tỷ lệ thiếu của từng thuộc tính nằm ở Bảng PL.3 và tệp DataInventory. |
| Biến mục tiêu | Nhãn có sẵn từ cách thu thập của nguồn công bố, nhóm không tự gán. Tầng 1: AI (20.157) so với Người (20.215) trên S2. Tầng 2: Người-Giả (800) so với Người-Thật (796) trên OpSpam, còn Deception gồm 1.636 Giả và 1.196 Thật sau lọc trùng. Đánh giá ba lớp loại nhóm người viết S2 vì không có nhãn thật giả. |
| Chất lượng dữ liệu | Chất lượng dữ liệu (CLDL) được đo bằng 25 quy tắc trên sáu khía cạnh: trước xử lý Tập 1 đạt Tính đầy đủ 0,8397, Tính duy nhất 0,9985, Tính kịp thời 0,0000, Tính hợp lệ 0,9274, Tính chính xác 0,9914, Tính nhất quán 0,7595 và 1 lỗi chặn rò rỉ cột loại người viết. Sau bốn bước làm sạch và cổng chặn siêu dữ liệu, Tính đầy đủ đạt 1,0000, Tính duy nhất 1,0000, Tính hợp lệ 0,9999, Tính chính xác 0,9914, Tính nhất quán 0,9996 và 0 lỗi chặn (riêng Tính kịp thời bằng 0,0000 do giới hạn năm thu thập nguồn học thuật 2011 đến 2019). |
| Khảo sát ban đầu | Ba phát hiện nổi bật từ khảo sát dữ liệu: (a) văn bản S2 ngắn hơn hẳn OpSpam (trung vị 35 đến 43 từ so với 128 đến 130 từ) tạo nguy cơ lệch lĩnh vực nếu trộn phẳng, (b) đánh giá giả dùng đại từ ngôi thứ nhất số ít nhiều hơn rõ rệt (4,70 so với 2,70 trên 100 từ) trong khi đánh giá thật giàu từ không gian và chữ số cụ thể, (c) bước làm sạch nâng năm trên sáu khía cạnh lên sát 1,00. |

*Bảng 2. Mô tả sáu thành phần cốt lõi của tài sản dữ liệu nghiên cứu*

Hình 1, Hình 2 và Hình 3 minh họa trực quan ba phát hiện khảo sát nổi bật rút ra từ quá trình tìm hiểu và phân tích dữ liệu (chênh lệch độ dài giữa hai nguồn, phân hóa năm tín hiệu tâm lý ngôn ngữ Ott trên lớp Giả và Thật, cùng cải thiện sáu khía cạnh chất lượng dữ liệu trên Tập 1).

![Hình 1. Phân bố độ dài văn bản giữa nguồn sản phẩm S2 và nguồn khách sạn OpSpam trên tập huấn luyện](../../06_Results/b3_eda/v1_opspam/eda_03_length_sources.png)

![Hình 2. Tần suất năm tín hiệu tâm lý ngôn ngữ của Ott trên 100 từ giữa lớp Giả và lớp Thật](../../06_Results/b3_eda/v1_opspam/eda_05_ott_signals.png)

![Hình 3. Diễn biến sáu khía cạnh chất lượng dữ liệu trước và sau bốn bước cải thiện trên Tập 1](../../06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png)

### Mục 6. Phương pháp tiền xử lý dữ liệu

Quy trình tiền xử lý được thiết kế nhất quán giữa huấn luyện và suy luận theo nguyên tắc tuyệt đối không chỉnh sửa nhãn gốc. Thứ nhất, về xử lý lỗi định dạng và trùng lặp, toàn bộ văn bản đi qua bước giải mã thực thể HTML, chuẩn hóa Unicode NFC, gộp khoảng trắng đôi và chuẩn hóa dấu nháy cong (xử lý dứt điểm 21.180 dòng vi phạm ở S2), đồng thời hài hòa hậu tố thừa của tên danh mục. Tiếp đó hệ thống loại bỏ bản ghi trùng chính xác và gần trùng bằng MinHash năm từ (ngưỡng Jaccard 0,9, hạt giống 317), loại 4 bài ở OpSpam, 4 bài ở Deception và 60 bài ở S2. Kiểm tra cùng nội dung nhưng khác nhãn không phát hiện nhóm mâu thuẫn nào. Thứ hai, về xử lý giá trị khuyết và ngoại lai, cột cực tính khuyết trên S2 chỉ dùng cho thống kê mô tả (suy từ điểm sao để giảm rò rỉ nguồn) và bị chặn hoàn toàn khỏi mô hình, còn ngoại lai độ dài văn bản được phát hiện bằng quy tắc khoảng tứ phân vị và không xóa mẫu để bảo toàn phân bố thực tế. Thứ ba, về biến đổi dữ liệu, văn bản được biểu diễn bằng TF-IDF hoặc bộ tách từ của mô hình tiền huấn luyện, đồng thời tạo mới 12 đặc trưng tâm lý ngôn ngữ và chuẩn hóa về cùng thang đo. Nhóm không mã hóa biến phân loại hay rời rạc hóa vì siêu dữ liệu không được đưa vào mô hình. Thứ tư, về mất cân bằng lớp, ở tầng hai Deception áp dụng cân bằng trọng số lớp hoặc hàm mất mát tiêu điểm bất đối xứng để phạt nặng lỗi tố oan. Mọi bước biến đổi (TF-IDF, giảm chiều SVD 128, gom cụm, chuẩn hóa đặc trưng) chỉ khớp trên tập huấn luyện và chỉ trích đặc trưng từ văn bản thuần.

### Mục 7. Phương pháp khai phá dữ liệu dự kiến

Nhóm dự kiến thử nghiệm có hệ thống bốn họ phương pháp đại diện từ mô hình cơ sở cổ điển đến mô hình ngôn ngữ lớn như đối chiếu trong Bảng 3.

| Phương pháp | Ý tưởng cốt lõi | Ưu điểm | Nhược điểm | Độ phức tạp và lý do phù hợp |
|:---|:---|:---|:---|:---|
| TF-IDF kết hợp Hồi quy Logistic (Mô hình cơ sở) | Biểu diễn n-gram (1 đến 2 từ) và học siêu phẳng tuyến tính cực tiểu hàm mất mát logarit | Huấn luyện rất nhanh trên CPU (dưới 2 giây), dễ giải thích trọng số từ, dễ tái lập | Không nắm bắt tốt ngữ nghĩa sâu và suy giảm khi chuyển lĩnh vực | Tuyến tính theo số mẫu và đặc trưng, phù hợp làm mô hình cơ sở bắt buộc và vận hành demo CPU nhẹ |
| Calibrated LinearSVC và HistGBDT | Học biên cực đại tuyến tính kèm hiệu chuẩn xác suất sigmoid hoặc cây tăng cường gradient trên SVD | Cải thiện biên phân loại và độ hiệu chuẩn xác suất so với mô hình cơ sở tuyến tính | Phụ thuộc đặc trưng thủ công, mất thông tin khi nén chiều SVD | Nhanh trên CPU, phù hợp làm nhóm đối chứng học máy cổ điển mạnh |
| DeBERTa-v3-base (Transformer) | Cơ chế chú ý tách biệt nội dung và vị trí tiền huấn luyện trên kho văn bản lớn | Hiểu ngữ cảnh sâu, nhận diện rất mạnh văn bản AI ở tầng một | Cần GPU để tinh chỉnh, độ trễ suy luận cao hơn học máy cổ điển | Bậc hai theo độ dài chuỗi, phù hợp làm bộ phân loại chính tầng một |
| Qwen2.5-3B rsLoRA kết hợp Hợp nhất có cổng 12 đặc trưng Ott | Tinh chỉnh tham số thấp bốn bit mô hình ngôn ngữ ba tỷ tham số, kết hợp cổng học tự động với 12 đặc trưng tâm lý ngôn ngữ và hàm mất mát bất đối xứng | Khai thác đồng thời ngữ nghĩa sâu và tín hiệu tâm lý bất biến miền, cắt giảm mạnh FPR khi chuyển lĩnh vực | Yêu cầu GPU T4 và quy trình hiệu chuẩn nhiệt độ ngoài phân đoạn | Tiết kiệm VRAM nhờ lượng tử hóa bốn bit, phù hợp nhất làm bộ phân loại chính tầng hai |

*Bảng 3. So sánh bốn họ phương pháp khai phá dữ liệu dự kiến thử nghiệm trong đồ án*

Về chiến lược tinh chỉnh siêu tham số và công cụ, nhóm sử dụng bộ thư viện scikit-learn, LightGBM, Optuna, PyTorch, Transformers và PEFT. Các siêu tham số được tối ưu trên kiểm chứng chéo năm phân đoạn (hoặc bốn phân đoạn tách khách sạn trên OpSpam), sau đó hiệu chuẩn nhiệt độ xác suất và quét lưới cặp ngưỡng tầng một, tầng hai trên dự đoán ngoài phân đoạn để thỏa mãn trần FPR tối đa 10%.

### Mục 8. Kịch bản thực nghiệm và tiêu chí đánh giá

Quy trình chia dữ liệu khóa chặt bằng mã băm SHA-256 theo ba quy tắc (Hình 4): (a) OpSpam chia theo thực thể khách sạn gồm 12 khách sạn huấn luyện (959 bài), 4 khách sạn thẩm định (319 bài) và 4 khách sạn kiểm thử (318 bài). (b) Nguồn S2 chia theo nhóm tiền tố văn bản thành 28.259, 6.057 và 6.056 bài. (c) Bộ Deception đo riêng (1.701, 566 và 565 bài) cùng phép thử chéo miền trên phần ngoài OpSpam. Tập kiểm thử được niêm phong chỉ mở duy nhất một lần cho hệ thống đề xuất cuối cùng. Mọi so sánh mô hình chạy trên năm hạt giống (2026 đến 2030) và kiểm định bằng Bootstrap ghép cặp phân tầng 2.000 lượt (hạt giống 317).

![Hình 4. Sơ đồ chia dữ liệu khóa mã băm và quy trình huấn luyện, thẩm định, kiểm thử một lần](hinh_so_do_chia_du_lieu.png)

Do tập thẩm định ba lớp có tới 90,46% bài AI (3.024 trên 3.343 mẫu), nhóm không dùng độ chính xác tổng thể đơn lẻ mà chốt hệ độ đo kỹ thuật và quy đổi sang giá trị nghiệp vụ kèm ngưỡng chấp nhận trong Bảng 4.

| Mã | Độ đo kỹ thuật | Lý do lựa chọn | Quy đổi độ đo nghiệp vụ | Ngưỡng chấp nhận |
|:---|:---|:---|:---|:---|
| KPI-01 | Macro-F1 ba lớp toàn đường ống | Cân bằng trọng số ba lớp, tránh ảo giác điểm cao do lớp AI chiếm 90,46% | Chất lượng phân loại tổng thể cân bằng cả ba nhánh xử lý | Tối thiểu 0,85 (vượt mô hình cơ sở 0,7401 ít nhất 11 điểm %) |
| KPI-02 | Độ phủ lớp Người-Giả | Đo trực tiếp năng lực bắt bài giả do người viết | Tỷ lệ bài gian lận bị bỏ sót lọt lên sàn dưới 20% | Sàn bắt buộc từ 80% (mục tiêu từ 85%) |
| KPI-03 | Tỷ lệ tố oan (FPR) trên Người-Thật | Kiểm soát trực tiếp rủi ro chặn nhầm khách hàng thật | Giảm khiếu nại và tổn thất mất khách hàng tức thời | Tối đa 10,0% (giảm mạnh từ mô hình cơ sở 15,72%) |
| KPI-04 | F1 lớp AI và FPR tầng một ngoài miền | Ngăn bài AI lọt xuống tầng hai và không tố oan bài dịch vụ | Bảo đảm độ sạch của bộ lọc tự động tầng đầu | F1 lớp AI từ 0,95 và FPR ngoài miền tối đa 1,0% |
| Bổ trợ | Sai số hiệu chuẩn kỳ vọng (ECE) và kích thước hàng đợi vùng xám | Đo độ tin cậy xác suất và tải công việc nhân sự | Khối lượng bài cần kiểm duyệt viên rà soát mỗi ngày | ECE không quá 0,05 và hàng đợi không quá 20% lô |

*Bảng 4. Bảng độ đo kỹ thuật, quy đổi giá trị nghiệp vụ và ngưỡng chấp nhận đề tài*

### Mục 9. Sản phẩm dự kiến và phương án ứng dụng

Sản phẩm bàn giao của đồ án gồm năm nhóm: (1) Kho mã nguồn tái lập hoàn chỉnh kèm bộ kiểm thử tự động. (2) Các mô hình đã huấn luyện và tệp khóa mã băm trọng số. (3) Báo cáo đồ án đầy đủ và nhật ký thực nghiệm. (4) Ứng dụng web demo Streamlit gồm sáu trang chức năng (dự đoán đơn lẻ có giải thích cục bộ, xử lý lô CSV kèm hàng đợi vùng xám, kiểm chứng độ đo kiểm thử, bảng điều khiển BI và chất lượng dữ liệu, phân tích làm giàu dữ liệu và giám sát độ trôi) hỗ trợ song song chế độ CPU gọn nhẹ và chế độ GPU trực tiếp. (5) Bộ slide và video trình diễn.

Trong vận hành hằng ngày, lô đánh giá mới đi qua cổng kiểm định chất lượng dữ liệu 25 quy tắc trên sáu khía cạnh và kiểm tra độ trôi PSI. Các bài đạt chuẩn đi vào đường ống hai tầng để tự động Đăng bài Người-Thật chắc chắn, Chặn bài AI hoặc Người-Giả chắc chắn và đẩy các ca nằm trong vùng xám (±0,05 quanh ngưỡng) vào Hàng đợi kiểm duyệt ưu tiên kèm giải thích lý do. Kiến trúc triển khai gồm bảy thành phần được phác thảo ở Hình PL.2. Hệ thống tích hợp kế hoạch giám sát sáu chế độ lỗi (rò rỉ thời gian, thiếu và bất nhất nguồn, trôi phân phối LLM mới, lệch tỷ lệ nền, lệch lĩnh vực và ngụy trang nhân viên) với ngưỡng cảnh báo PSI (vàng 0,10, đỏ 0,25) và quy trình huấn luyện lại song song Champion và Challenger trong 14 ngày.

### Mục 10. Kế hoạch thực hiện

Kế hoạch thực hiện đồ án kéo dài tám tuần được phân rã chi tiết theo từng tuần, người phụ trách chính, sản phẩm đầu ra và mốc nghiệm thu trong Bảng 5.

| Tuần | Nội dung công việc chính | Người phụ trách | Sản phẩm đầu ra | Mốc nghiệm thu |
|:---:|:---|:---|:---|:---|
| Tuần 1 | Rà soát tài sản dữ liệu, khảo sát tổng quan, chốt kiến trúc hệ thống và đăng ký trước KPI | Lên, Kiệt, Hải, Khánh, Lâm | Kế hoạch, bảng kiểm kê, tài liệu đăng ký trước | Chốt dữ liệu và bốn KPI |
| Tuần 2 | Tiền xử lý, chia tập khóa mã băm 12/4/4, khảo sát EDA, đo sáu khía cạnh CLDL và hoàn thiện Thuyết minh | Lên, Kiệt | Tập dữ liệu sạch, báo cáo EDA, CLDL, Thuyết minh | 0 lỗi chặn CLDL, duyệt Thuyết minh |
| Tuần 3 | Huấn luyện mô hình cơ sở TF-IDF kết hợp LR, học máy cổ điển hai tầng và dựng khung đường ống hai tầng | Khánh, Lâm | Mô hình cơ sở CPU, đường ống hai tầng, báo cáo cơ sở | Tái lập hạt giống 317, kiểm thử đạt |
| Tuần 4 | Phân tích gom cụm, ngoại lai, xây dựng đặc trưng làm giàu và đánh giá trước và sau làm giàu | Lên, Kiệt | Báo cáo phân tích, bốn cổng G1 đến G4, bảng năm hạt giống | Chốt kết luận làm giàu khoa học |
| Tuần 5 | Huấn luyện Transformer DeBERTa-v3 tầng 1 và mô hình ngôn ngữ Qwen2.5-3B tầng 2 trên GPU Kaggle | Hải, Lâm | Trọng số T1 và T2, bảng so sánh năm hạt giống | T1 đạt F1 từ 0,95, T2 vượt mô hình cơ sở |
| Tuần 6 | Triển khai nhánh nâng cao hợp nhất có cổng 12 đặc trưng Ott, hiệu chuẩn nhiệt độ và phân tích lỗi | Kiệt, Hải, Lâm | Hệ thống đề xuất, báo cáo phân tích lỗi và cơ chế | Đạt trọn KPI-01 đến KPI-04 trên tập thẩm định |
| Tuần 7 | Xây dựng kế hoạch giám sát sáu chế độ lỗi, mở tập kiểm thử duy nhất 1 lần và hoàn thiện Web Demo | Khánh, Lâm, Lên | Trang BI, Giám sát, Làm giàu, báo cáo kiểm thử | 100% kiểm thử tự động đạt, demo dưới 3 phút |
| Tuần 8 | Kiểm định tái lập máy sạch, ghép báo cáo đồ án cuối kỳ, quay video demo và hoàn thiện slide bảo vệ | Kiệt và cả nhóm | Báo cáo PDF và DOCX, slide, video, biên bản tái lập | Đóng gói nộp đồ án hoàn chỉnh |

*Bảng 5. Kế hoạch thực hiện đồ án theo từng tuần trong tám tuần*

### Mục 11. Phân công nhiệm vụ

Khối lượng công việc được phân bổ đồng đều 20% cho cả năm thành viên theo thế mạnh chuyên môn và có cơ chế kiểm tra chéo lẫn nhau như thể hiện ở Bảng 6.

| Thành viên | Nhiệm vụ chính | Sản phẩm phụ trách | Tỷ lệ đóng góp dự kiến |
|:---|:---|:---|:---:|
| Huỳnh Châu Kiệt (24520899) | Điều phối nhóm, duyệt mốc, viết Thuyết minh, đánh giá trước và sau làm giàu dữ liệu, phân tích cơ chế nhánh nâng cao, kiểm thử tái lập máy sạch | Thuyết minh, Báo cáo làm giàu và phân tích cơ chế, Biên bản tái lập, Chương 1, 2 và tổng hợp báo cáo | 20% |
| Huỳnh Văn Lên (24520948) | Chuẩn hóa dữ liệu, chia tập khóa mã băm, khảo sát EDA, đo lường 25 quy tắc CLDL, gom cụm và phát hiện ngoại lai, trang Làm giàu trên Demo | Dữ liệu sạch, Notebook EDA, CLDL, Gom cụm, Chương 3 và phần Chương 4 báo cáo | 20% |
| Trần Duy Khánh (24520798) | Xây dựng bộ đánh giá chuẩn và mô hình cơ sở, huấn luyện ML/DL tầng 2, xây dựng kế hoạch giám sát PSI và sáu chế độ lỗi, Dashboard BI và tích hợp Demo | Bộ đánh giá, Mô hình ML/DL tầng 2, Module giám sát, Giao diện Web Demo, phần Chương 2, 4, 5, 6 | 20% |
| Vũ Đình Hải (24520444) | Tổng hợp khảo sát tài liệu tham khảo, huấn luyện mô hình Transformer và mô hình ngôn ngữ lớn Qwen2.5-3B tầng 2 trên GPU Kaggle, quay video demo | Bảng khảo sát tài liệu, Trọng số Transformer và LLM, Video demo, phần Chương 2, 4, 5 | 20% |
| Ngô Bảo Lâm (24520931) | Thiết kế kiến trúc BI bảy thành phần, huấn luyện mô hình tầng 1, đường ống hai tầng, tối ưu ngưỡng, quy đổi chi phí nghiệp vụ, mở tập kiểm thử duy nhất 1 lần và trang Kiểm thử Demo | Kiến trúc BI, Đường ống hai tầng, Báo cáo kiểm thử và giá trị nghiệp vụ, Chương 5, 6 và Phụ lục | 20% |

*Bảng 6. Bảng phân công nhiệm vụ và tỷ lệ đóng góp dự kiến của năm thành viên*

### Mục 12. Rủi ro và phương án dự phòng

Bốn rủi ro kỹ thuật và vận hành trọng yếu cùng biện pháp phòng ngừa tương ứng được lập kế hoạch trước trong Bảng 7.

| Rủi ro | Mức ảnh hưởng | Khả năng xảy ra | Biện pháp xử lý và phương án dự phòng |
|:---|:---:|:---:|:---|
| Đặc trưng làm giàu không cải thiện mô hình ngôn ngữ lớn | Trung bình | Cao | Kiểm định nghiêm ngặt qua bốn cổng G1 đến G4 và năm hạt giống, chuẩn bị sẵn nhánh nâng cao hợp nhất có cổng 12 đặc trưng tâm lý ngôn ngữ trên Qwen2.5-3B |
| Tăng tỷ lệ tố oan khi chuyển sang lĩnh vực ngoài khách sạn (nhà hàng, bác sĩ) | Cao | Cao | Tách giám sát PSI theo từng lĩnh vực, dùng hàm mất mát bất đối xứng và mở rộng biên vùng xám lên 0,10 đến 0,15 cho miền mới |
| Hết hạn mức GPU miễn phí trên Kaggle trong giai đoạn tinh chỉnh LLM | Cao | Trung bình | Phân bổ năm tài khoản Kaggle trong nhóm, dùng lượng tử hóa bốn bit và lưu trọng số kèm mã băm sau mỗi hạt giống |
| Sai lệch môi trường khi chạy lại trên máy sạch hoặc trễ tiến độ thành viên | Trung bình | Thấp | Ghim chặt phiên bản thư viện trong tệp yêu cầu môi trường, duy trì kiểm thử tự động và kiểm tra tiến độ cố định hai lần mỗi tuần |

*Bảng 7. Danh mục bốn rủi ro trọng yếu và phương án dự phòng*

### Mục 13. Tài liệu tham khảo

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding Deceptive Opinion Spam by Any Stretch of the Imagination," in Proc. 49th Annual Meeting of the Association for Computational Linguistics (ACL), 2011, pp. 309-319.

[2] J. Li, M. Ott, C. Cardie, and E. Hovy, "Towards a General Rule for Identifying Deceptive Opinion Spam," in Proc. 52nd Annual Meeting of the Association for Computational Linguistics (ACL), 2014, pp. 1566-1576.

[3] J. Salminen, C. Kandpal, A. M. Kamel, S.-G. Jung, and B. J. Jansen, "Creating and Detecting Fake Reviews of Online Products," Journal of Retailing and Consumer Services, vol. 64, 102771, 2022.

[4] R. Mohawesh, H. B. Salameh, Y. Jararweh, M. Alkhalaileh, and S. Maqsood, "Fake review detection using transformer-based enhanced LSTM and RoBERTa," International Journal of Cognitive Computing in Engineering, vol. 5, pp. 250-258, 2024.

[5] S. Geetha, E. Elakiya, R. S. Kanmani, and M. K. Das, "High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm," Scientific Reports, vol. 15, 7445, 2025.

[6] M. M. M. Miah, A. Anika, X. Shi, and R. Huang, "Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings," in Proc. 63rd Annual Meeting of the Association for Computational Linguistics (ACL), 2025, pp. 31013-31034.

[7] Y. Chen, J. Chen, G. Mo, X. Chen, B. He, X. Han, and L. Sun, "CoCoNUTS: Concentrating on Content while Neglecting Uninformative Textual Styles for AI-Generated Peer Review Detection," in Proc. 64th Annual Meeting of the Association for Computational Linguistics (ACL), 2026, pp. 26921-26950.

[8] M. Ott, C. Cardie, and J. T. Hancock, "Negative Deceptive Opinion Spam," in Proc. NAACL-HLT, 2013, pp. 497-501.

\pagebreak

## PHỤ LỤC

![Hình PL.1. Sơ đồ hàm phân loại phân cấp hai tầng thuần văn bản và các miền quyết định vận hành](../../08_QuanLyNhom/ThuyetMinh/hinh_ham_f_x_2_tang.png)

![Hình PL.2. Kiến trúc hệ thống bảy thành phần Delta Lakehouse tích hợp cổng 25 quy tắc chất lượng dữ liệu và giám sát BI](../../06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png)

\pagebreak

| Nhóm kiểm tra | Phương án 1: Phẳng ba lớp | Phương án 2: Phân cấp hai tầng |
|:---|:---|:---|
| Khả thi về dữ liệu | Đạt. Đủ quy mô và nhãn, nhưng lớp AI và lớp người viết nằm ở hai lĩnh vực khác nhau | Đạt. Đủ quy mô và nhãn cho từng tầng, chia theo khách sạn để chặn rò rỉ |
| Khả thi về kỹ thuật | Đạt. Mô hình cơ sở có Macro-F1 0,8983, FPR trên OpSpam 18,87% | Đạt. Mô hình cơ sở có Macro-F1 0,9348 ở tầng một, 0,8527 ở tầng hai và 0,7401 khi ghép, FPR trên OpSpam 15,72% |
| Khả thi về nguồn lực | Đạt. Huấn luyện nhanh trên CPU | Đạt. Phù hợp năm thành viên trong tám tuần, dùng GPU Kaggle miễn phí |
| Khả thi về đạo đức và pháp lý | Không đạt. Xếp nhầm 52,23% bài người viết ngoài OpSpam thành AI, dễ tố oan khách hàng | Đạt. Nguồn công khai có trích dẫn, chỉ xếp nhầm 0,40% bài người viết ngoài OpSpam thành AI |
| Kết luận | Loại, giữ làm mốc đối chứng | Chọn |

*Bảng PL.1. Thẩm định tính khả thi của hai phương án bài toán*

| Tiêu chí | Kết quả rà soát trên ba nguồn dữ liệu | Đánh giá | Biện pháp xử lý |
|:---|:---|:---:|:---|
| Nguồn gốc | Ba nguồn học thuật công khai (OpSpam CC BY-NC-SA 3.0, Deception không nêu giấy phép riêng nên chỉ dùng học thuật, Fake Reviews CC-BY 4.0) | Đạt | Trích dẫn đầy đủ nguồn và giới hạn phi thương mại với OpSpam |
| Quy mô | OpSpam 1.600 bài (1,17 MB), Deception 2.836 dòng x 14 cột (2,45 MB), Fake Reviews 40.432 dòng x 4 cột (15,32 MB). Sau làm sạch: Tập 1 có 41.968 dòng (21.753 dòng có nhãn ba lớp), Tập 2 có 2.832 dòng | Đạt | Đủ cỡ mẫu cho hai tầng, dùng Bootstrap ghép cặp 2.000 lượt cho Tầng 2 |
| Cấu trúc | Văn bản đánh giá phi cấu trúc, siêu dữ liệu có cấu trúc chuẩn hóa về lược đồ 19 thuộc tính | Đạt | Chuẩn hóa thống nhất về định dạng Parquet khóa SHA-256 |
| Nhãn | Tầng 1: AI (20.157) và Người (20.215), Tầng 2 OpSpam: 800 Giả / 796 Thật, Deception: 1.636 Giả / 1.196 Thật | Đạt | Giữ nguyên nhãn gốc, không tự ý sửa nhãn |
| Chất lượng | Văn bản thiếu 0%. Trùng lặp: Tập 1 có 64 dòng (31 trùng chính xác, 33 gần trùng), Tập 2 có 4 dòng. Mâu thuẫn nhãn: 0. Tập thẩm định ba lớp mất cân bằng, lớp AI chiếm 90,46% | Cần lưu ý | Khử trùng trước khi chia tập, chặn siêu dữ liệu lộ nguồn, đánh giá bằng Macro-F1 thay cho độ chính xác |
| Thời gian | Không có ngày đăng từng bài, thu thập giai đoạn 2011 đến 2019 (Tính kịp thời 0,0000) | Cần lưu ý | Chia tập khóa theo nhóm thực thể khách sạn và tiền tố, giám sát trôi PSI |
| Tính riêng tư | Không có cột định danh người viết (họ tên, email, số điện thoại). Một số bài nhắc tên khách sạn hoặc bác sĩ trong nội dung | Cần lưu ý | Che tên riêng khi trích ví dụ, chỉ công bố kết quả tổng hợp |

*Bảng PL.2. Kiểm kê tài sản dữ liệu theo bảy tiêu chí*

\pagebreak

| Thuộc tính | Kiểu dữ liệu | Ý nghĩa nghiệp vụ | Miền giá trị | Thiếu ở Tập 1 (S1 / S2) | Thiếu ở Tập 2 |
|:---|:---|:---|:---|:---:|:---:|
| text | Chuỗi văn bản (phi cấu trúc) | Nội dung bài đánh giá trực tuyến của khách hàng hoặc AI | Tập 1: Chuỗi ký tự tự do, OpSpam tối thiểu 150 ký tự<br>Tập 2: Chuỗi ký tự tự do, phần OpSpam tối thiểu 150 ký tự | 0% / 0% | 0% |
| label_raw | Phân loại (chuỗi) | Nhãn ban đầu từ nguồn công bố | Tập 1: Thật, Giả (S1), Người, AI (S2)<br>Tập 2: Thật, Giả | 0% / 0% | 0% |
| y_t1 | Phân loại nhị phân | Nhãn Tầng 1 phân biệt văn bản AI và người viết | AI, Người | 0% / 0% | Không có cột |
| y_t2 | Phân loại nhị phân | Nhãn Tầng 2 phân biệt đánh giá thật và giả của người | Tập 1: Thật, Giả (trống với S2)<br>Tập 2: Thật, Giả | 0% / 100% | 0% |
| y_3lop | Phân loại ba lớp | Nhãn mục tiêu tổng hợp toàn đường ống | AI, Người-Giả, Người-Thật (trống với nhóm Người S2) | 0% / 50% | Không có cột |
| source | Phân loại (chuỗi) | Định danh nguồn thu thập gốc | Tập 1: S1 (OpSpam), S2 (Fake Reviews)<br>Tập 2: S1 | 0% / 0% | 0% |
| benchmark | Phân loại (chuỗi) | Tên bộ kiểm chuẩn tương ứng | Tập 1: opspam, s2<br>Tập 2: deception | 0% / 0% | 0% |
| domain | Phân loại (chuỗi) | Nhóm ngành dịch vụ hoặc sản phẩm | Tập 1: Khách sạn, Sản phẩm Amazon<br>Tập 2: Khách sạn, Nhà hàng, Bác sĩ | 0% / 0% | 0% |
| entity | Chuỗi ký tự | Tên khách sạn (S1) hoặc danh mục sản phẩm (S2) | Tập 1: 20 khách sạn Chicago, 10 danh mục sản phẩm<br>Tập 2: 20 khách sạn Chicago (chỉ có ở phần OpSpam) | 0% / 0% | 44% |
| rating | Số nguyên | Điểm đánh giá sao do người dùng chấm | 1 đến 5 sao (trống với S1) | 100% / 0% | Không có cột |
| category_raw | Chuỗi ký tự | Mã danh mục gốc trong bộ Amazon | 10 mã danh mục sản phẩm (trống với S1) | 100% / 0% | Không có cột |
| writer_type | Phân loại (chuỗi) | Phân loại tác giả bài viết | Tập 1: Người viết thuê, Khách hàng, GPT-2<br>Tập 2: Khách hàng, Người viết thuê, Nhân viên, Người viết thuê hoặc nhân viên | 0% / 0% | 0% |
| polarity | Phân loại nhị phân | Sắc thái tích cực hoặc tiêu cực của đánh giá | Tập 1: Tích cực, Tiêu cực (trống với S2)<br>Tập 2: Tích cực, Tiêu cực | 0% / 100% | 0% |
| ott_fold | Số nguyên | Năm phân đoạn gốc tách biệt theo khách sạn | 1 đến 5 (mỗi phân đoạn gồm 4 khách sạn) | 0% / 100% | 44% |
| review_id | Chuỗi định danh | Khóa duy nhất cho từng bài đánh giá | Chuỗi định danh duy nhất trên toàn bộ dữ liệu | 0% / 0% | 0% |
| group_id | Chuỗi định danh | Nhóm thực thể khóa chống tách giữa các tập | Tập 1: Tên khách sạn (S1) hoặc cụm tiền tố (S2)<br>Tập 2: Tên khách sạn (phần OpSpam) hoặc mã riêng từng bài (phần còn lại) | 0% / 0% | 0% |
| fold | Số nguyên | Mã phân đoạn phục vụ kiểm định chéo năm lần | 0 đến 4 (chỉ có ở tập huấn luyện) | 0% / 0% | 0% |
| cluster_dup_id | Chuỗi định danh | Nhóm các đánh giá có độ tương đồng cao | Tập 1: Mã cụm gần trùng (trống với S1)<br>Tập 2: Mã cụm gần trùng | 100% / 0% | 0% |
| data_version | Chuỗi hằng số | Nhãn phiên bản tập dữ liệu đã khóa | Tập 1: v1-opspam<br>Tập 2: v1-deception | 0% / 0% | 0% |
| opspam_review_id | Chuỗi định danh | Mã bài tương ứng trong OpSpam, dùng để loại phần trùng khi đánh giá chéo | Mã bài OpSpam | Không có cột | 44% |

*Bảng PL.3. Từ điển dữ liệu của Tập 1 và Tập 2*
