# CHƯƠNG 1. TỔNG QUAN

## 1.1. Bối cảnh doanh nghiệp và vấn đề nghiệp vụ

Trong thương mại điện tử và dịch vụ trực tuyến, đánh giá của người dùng ảnh hưởng trực tiếp tới quyết định mua hàng của khách mới và thứ hạng hiển thị của nhà cung cấp. Tuy nhiên, sự phổ biến của dịch vụ viết đánh giá thuê kết hợp với các công cụ trí tuệ nhân tạo tạo sinh đang làm gia tăng hai dạng nội dung thiếu tin cậy trên cùng nền tảng: đánh giá giả do con người viết dàn dựng và đánh giá do mô hình ngôn ngữ lớn tạo sinh hàng loạt với chi phí rất thấp.

Đối với bộ phận vận hành an toàn nền tảng và đội ngũ kiểm duyệt nội dung, bài toán kiểm duyệt mang tính đánh đổi chi phí bất đối xứng sâu sắc. Bỏ sót đánh giá giả làm xói mòn niềm tin sàn giao dịch, nhưng chặn nhầm đánh giá chân thực của khách hàng thật (tố oan) gây mất khách hàng trung thành và phát sinh chi phí giải quyết khiếu nại cao hơn nhiều lần. Thực tế vận hành cho thấy bộ lọc quy tắc cứng dễ tạo tỷ lệ tố oan lớn, trong khi kiểm duyệt thủ công toàn bộ không khả thi với hàng chục nghìn đánh giá mỗi ngày. Ngoài ra, nhiều tình huống như tài khoản mới tạo hoặc nền tảng ẩn danh không có sẵn siêu dữ liệu hành vi, đòi hỏi giải pháp vận hành thuần dựa trên văn bản đánh giá.

Đề tài "Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến" (Credibility Analysis and AI-Generated Content Detection in Online Reviews) xây dựng hệ thống khai phá dữ liệu khép kín từ kiểm soát chất lượng dữ liệu, huấn luyện mô hình phân loại ba lớp thuần văn bản đến ứng dụng kiểm duyệt tương tác và kế hoạch giám sát vận hành phục vụ kiểm duyệt viên và quản trị viên nền tảng.

## 1.2. Mục tiêu đề tài và hệ thống chỉ số đánh giá

Mục tiêu tổng quát của đồ án là xây dựng, kiểm định và triển khai thử nghiệm hệ thống phân cấp hai tầng thuần văn bản tách biệt đồng thời ba lớp đánh giá (AI, Người-Giả và Người-Thật), tối ưu hiệu quả kinh tế của quy trình kiểm duyệt. Bốn mục tiêu cụ thể gồm: (1) chuẩn bị dữ liệu, đánh giá chất lượng sáu khía cạnh, kiểm toán chống rò rỉ lối tắt và khóa chia tập theo nhóm thực thể; (2) đối chứng công bằng năm phương thức học ở hai tầng, đánh giá minh bạch lợi ích làm giàu dữ liệu và phát triển kiến trúc hợp nhất có cổng giữa mô hình ngôn ngữ lớn với đặc trưng tâm lý ngôn ngữ; (3) kiểm định hệ thống đăng ký trước trên tập kiểm thử đúng một lần duy nhất, phân tích lỗi, giải thích mô hình và quy đổi chi phí nghiệp vụ trên 10.000 đánh giá; (4) đóng gói ứng dụng Web Demo hỗ trợ song song chế độ CPU gọn nhẹ và chế độ GPU chạy trực tiếp hệ thống mạnh nhất, gắn với kiến trúc dữ liệu lớn và giám sát độ trôi.

Toàn bộ kết quả được ràng buộc định lượng qua năm chỉ số hiệu năng trọng yếu (KPI) như trình bày trong Bảng 1.1.

*Bảng 1.1. Hệ thống năm chỉ số đánh giá trọng yếu (KPI) và ngưỡng chấp nhận của đề tài*

| Mã KPI | Chỉ số đo lường | Ngưỡng chấp nhận và mục tiêu | Ý nghĩa nghiệp vụ |
|---|---|---|---|
| KPI-01 | Macro-F1 ba lớp toàn hệ thống | Sàn từ 0,82; mục tiêu từ 0,85 (nâng cao từ 0,88) | Bảo đảm hiệu năng cân bằng cả ba lớp AI, Người-Giả và Người-Thật |
| KPI-02 | Recall lớp Người-Giả | Sàn từ 80,0%; mục tiêu từ 85,0% | Không đánh đổi giảm tố oan bằng cách bỏ sót quá 20% đánh giá giả |
| KPI-03 | Tỷ lệ tố oan khách thật (FPR) | Không vượt quá 10,0% toàn hệ thống | Bảo vệ trải nghiệm khách hàng thật và hạn chế chi phí khiếu nại |
| KPI-04 | Hiệu năng Tầng 1 và vùng xám | F1 lớp AI từ 0,95; tố oan ngoài miền tối đa 1,0%; vùng xám dưới 20,0% | Giảm sai số truyền tầng và bảo đảm tải duyệt thủ công khả thi |
| KPI-05 | Chất lượng dữ liệu và độ trôi | Điểm chất lượng lô đầu vào từ 0,95; chỉ số PSI dưới 0,25 | Phát hiện sớm suy giảm chất lượng dữ liệu và trôi phân phối |

## 1.3. Phát biểu bài toán khai phá dữ liệu

Bài toán chính của đề tài thuộc lớp phân loại có giám sát phân cấp hai tầng ba lớp trên văn bản phi cấu trúc, được hỗ trợ bởi gom cụm và phát hiện ngoại lai không giám sát ở bước làm giàu. Năm thành phần chuẩn của bài toán được tóm tắt trong Bảng 1.2 và minh họa cơ chế ánh xạ tại Hình 1.1.

*Bảng 1.2. Phát biểu chuẩn năm thành phần của bài toán khai phá dữ liệu*

| Thành phần | Mô tả kỹ thuật áp dụng trong đồ án |
|---|---|
| Dữ liệu cho trước | Tập đánh giá hợp nhất từ ba kho học thuật công khai đã ẩn danh: OpSpam v1.4 (1.600 đánh giá khách sạn), Deception (2.836 đánh giá ba lĩnh vực) và Fake Reviews (40.432 đánh giá sản phẩm Amazon, một nửa do GPT-2 tạo sinh), khóa chia tập phân tầng theo nhóm thực thể |
| Mục tiêu tìm kiếm | Hàm phân loại phân cấp hai tầng kèm cặp ngưỡng quyết định và vùng xám đối xứng nhằm cực đại hóa Macro-F1 ba lớp trên thực thể chưa từng gặp, đồng thời giữ FPR tố oan không quá 10,0% và Recall lớp Giả tối thiểu 80,0% |
| Đầu vào mô hình | Duy nhất chuỗi văn bản đánh giá đã chuẩn hóa đồng nhất giữa huấn luyện và phục vụ; loại bỏ hoàn toàn số sao, mã nguồn, tên thực thể, cực tính và siêu dữ liệu hành vi để triệt tiêu rò rỉ |
| Đầu ra hệ thống | Nhãn ba lớp (AI, Người-Giả, Người-Thật), cặp xác suất hậu nghiệm đã hiệu chuẩn ở hai tầng (từ 0 đến 1), quyết định hành động bốn mức (cho đăng, chuyển vùng xám, cảnh báo AI, cảnh báo giả mạo) và danh sách tín hiệu giải thích cục bộ |
| Ràng buộc bắt buộc | Thuần văn bản 100%, không rò rỉ dữ liệu giữa các tập chia, cố định hạt giống tái lập, kiểm định ổn định năm hạt giống độc lập, mở tập kiểm thử chính thức đúng một lần duy nhất và thời gian chạy demo dưới 3 phút |

![Hình 1.1. Sơ đồ hàm phân loại phân cấp hai tầng thuần văn bản và các miền quyết định vận hành](../../08_QuanLyNhom/ThuyetMinh/hinh_ham_f_x_2_tang.png)

## 1.4. Phạm vi, giới hạn, đóng góp chính và bố cục báo cáo

Về phạm vi và giới hạn, nghiên cứu tập trung vào đánh giá trực tuyến tiếng Anh thuần văn bản không dùng lịch sử tài khoản hay đồ thị mạng xã hội. Nguồn văn bản AI đến từ GPT-2 (năm 2019) và bộ OpSpam có tỷ lệ nhãn cân bằng 50/50; sai khác so với thực tế thương mại được lượng hóa qua mô phỏng độ nhạy tỷ lệ gian lận và tỷ lệ chi phí phạt ở Chương 5 cùng kế hoạch giám sát vận hành ở Chương 6.

Bốn đóng góp chính của đồ án gồm: (1) kiến trúc phân cấp hai tầng thuần văn bản triệt tiêu rò rỉ lĩnh vực (giảm tỷ lệ nhận nhầm người thành AI ngoài miền từ 47,77% đến 83,40% của mô hình phẳng xuống còn 0,31% đến 0,63% trên OpSpam và 0,40% trên Deception); (2) đối chứng minh bạch giữa làm giàu bảng (đóng có bằng chứng qua bốn cổng kiểm định) với kiến trúc hợp nhất có cổng giữa Qwen2.5-3B 4-bit và 12 đặc trưng tâm lý ngôn ngữ kèm hàm mất mát bất đối xứng và hiệu chuẩn nhiệt độ ngoài phân đoạn; (3) kiểm thử chính thức một lần duy nhất đạt trọn 7 trên 7 tiêu chí KPI-01 đến KPI-04 (Macro-F1 0,92651, Recall lớp Giả 93,75%, FPR 5,06%) và vượt điểm hòa vốn kinh tế trên 10.000 đánh giá; (4) hoàn thiện Web Demo hai chế độ CPU và GPU gắn với kiến trúc Lakehouse và giám sát độ trôi.

Phần còn lại của báo cáo gồm sáu chương: Chương 2 trình bày cơ sở lý thuyết và khảo sát công trình liên quan; Chương 3 mô tả dữ liệu, chất lượng dữ liệu và phân tích khám phá; Chương 4 trình bày phương pháp đề xuất và kịch bản kiểm thử; Chương 5 báo cáo kết quả thực nghiệm, giải thích mô hình và quy đổi chi phí; Chương 6 giới thiệu ứng dụng Web Demo, kiến trúc dữ liệu lớn và giám sát vận hành; Chương 7 tổng kết kết quả, hạn chế và hướng phát triển.
