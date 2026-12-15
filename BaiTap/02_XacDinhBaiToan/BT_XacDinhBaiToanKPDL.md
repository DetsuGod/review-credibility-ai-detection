# BÀI TẬP: XÁC ĐỊNH BÀI TOÁN KHAI PHÁ DỮ LIỆU

| Mục thông tin | Chi tiết |
|:---|:---|
| Môn học | DS317 - Khai phá dữ liệu trong doanh nghiệp |
| Đề tài thực hiện | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Tên tiếng Anh | Credibility Analysis and AI-Generated Content Detection in Online Reviews |
| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn) |
| Các thành viên | Huỳnh Văn Lên (24520948, 24520948@gm.uit.edu.vn)<br>Trần Duy Khánh (24520798, 24520798@gm.uit.edu.vn)<br>Vũ Đình Hải (24520444, 24520444@gm.uit.edu.vn)<br>Ngô Bảo Lâm (24520931, 24520931@gm.uit.edu.vn) |
| Ngày hoàn thành | 13/12/2026 |

## Bước 1. Rà soát tài sản dữ liệu (Data Inventory)

### 1.1. Tổng quan ba nguồn dữ liệu đầu vào

Trước khi thiết kế mô hình phân loại, nhóm khảo sát các kho lưu trữ học thuật công khai để tìm kiếm nguồn dữ liệu có nhãn tin cậy cho hai dạng đánh giá sai lệch phổ biến hiện nay là nội dung do con người viết giả và nội dung do mô hình ngôn ngữ tạo sinh. Ba tập dữ liệu đáp ứng yêu cầu minh bạch học thuật và khả năng tái lập được liệt kê trong Bảng 1.

| Tên tập dữ liệu | Nội dung và phạm vi mẫu | Địa chỉ nguồn | Điều khoản sử dụng | Thời điểm truy xuất | Đơn vị quan sát |
|:---|:---|:---|:---|:---:|:---|
| OpSpam v1.4 (S1a) | Tập 1.600 nhận xét về 20 khách sạn tại Chicago, phân bổ đồng đều giữa thật và giả cũng như giữa khen và chê | https://myleott.com/op_spam_v1.4.zip | CC BY-NC-SA 3.0 | 05/12/2026 | Một nhận xét khách sạn |
| Deception (S1b) | Tập 2.836 nhận xét khách sạn, nhà hàng và bác sĩ; trong đó 1.600 mẫu trùng hoàn toàn với OpSpam và 1.236 mẫu thuộc hai lĩnh vực còn lại | https://deception-archive.net/datasets/li-2014 | CC BY-NC-SA 3.0 (nhánh OpSpam); Công khai học thuật (Deception Archive) | 06/12/2026 | Một nhận xét dịch vụ |
| Fake Reviews (S2) | Tập 40.432 nhận xét sản phẩm trên Amazon gồm hai nhóm văn bản do GPT-2 sinh ra và văn bản người viết | https://osf.io/tyue9/ | CC-BY 4.0 | 03/12/2026 | Một nhận xét sản phẩm |

*Bảng 1. Thống kê ba nguồn dữ liệu công khai phục vụ phân tích bài toán*

### 1.2. Đánh giá hiện trạng dữ liệu trước khi làm sạch

Nhằm nhận diện sớm các khiếm khuyết về định dạng, trùng lặp, tính riêng tư và giới hạn pháp lý, cả ba tập dữ liệu đều được kiểm kê ở trạng thái nguyên bản theo bảy phương diện chuẩn. Kết quả rà soát trước tiền xử lý được tổng hợp tại Bảng 2.

| Phương diện | Hiện trạng ghi nhận ở trạng thái nguyên bản | Mức đánh giá |
|:---|:---|:---:|
| Tính pháp lý và nguồn gốc | Cả ba tập đều được phát hành công khai cho mục đích nghiên cứu với giấy phép rõ ràng như ở Bảng 1, cho phép trích dẫn và công bố kết quả học thuật. | Đạt |
| Dung lượng và số lượng | OpSpam gồm 1.600 tệp văn bản nén ở mức 1,17 MB; Deception lưu trong một bảng 2.836 bản ghi với 14 trường (2,45 MB); Fake Reviews lưu trong một bảng 40.432 bản ghi với 4 trường (15,32 MB). | Đạt |
| Định dạng lưu trữ | Văn bản tiếng Anh lưu dưới dạng tệp TXT đối với OpSpam và bảng CSV có cấu trúc đối với hai nguồn còn lại; ba nguồn không có chung khóa định danh người viết hay sản phẩm. | Đạt |
| Hiện trạng gán nhãn | Nhãn phân loại được cung cấp đầy đủ ở cấp từng nhận xét: OpSpam cân đối 800 mẫu Người-Thật và 800 mẫu Người-Giả; Deception gồm 1.200 mẫu Người-Thật và 1.636 mẫu Người-Giả; Fake Reviews cân đối 20.216 mẫu AI và 20.216 mẫu Người. | Đạt |
| Tình trạng nhiễu và trùng lặp | Toàn bộ văn bản đều có nội dung, không bị trống; tuy nhiên có 4 bản ghi trùng chính xác ở OpSpam, 4 bản ghi trùng ở Deception và 20 bản ghi trùng thô ở Fake Reviews; riêng nguồn S2 có xấp xỉ 41 phần trăm văn bản chứa lỗi hai khoảng trắng liền nhau. | Cần lưu ý |
| Thông tin thời gian | Không có nguồn nào ghi nhận ngày giờ đăng tải từng nhận xét (hai bộ dịch vụ thu thập trong giai đoạn 2011 đến 2014, bộ sản phẩm thu thập giai đoạn 2018 đến 2019), do đó không áp dụng được chiến lược chia tập theo trục thời gian. | Cần lưu ý |
| Bảo vệ thông tin cá nhân | Không tồn tại cột định danh cá nhân như tên thật, địa chỉ thư điện tử hay số điện thoại người viết; tuy nhiên một số nhận xét có nhắc tên riêng trong nội dung văn bản (như tên khách sạn hoặc bác sĩ). | Cần lưu ý |

*Bảng 2. Kết quả kiểm kê hiện trạng ba tập dữ liệu ở giai đoạn trước tiền xử lý*

### 1.3. Tổng kết khả năng khai thác của dữ liệu

Qua quá trình kiểm kê, nguồn tài sản dữ liệu hiện tại cho phép huấn luyện bộ phân loại nhận xét gian lận chỉ dựa trên nội dung văn bản và chia tách nghiêm ngặt theo nhóm khách sạn trên OpSpam (12 khách sạn huấn luyện, 4 khách sạn thẩm định và 4 khách sạn kiểm thử) để đo thực chất năng lực dự đoán trên cơ sở lưu trú mới. Đối với bộ Deception, do chứa trọn 1.600 mẫu của OpSpam nên đây không phải nguồn độc lập; nhóm chỉ sử dụng phần 1.236 mẫu ngoài OpSpam để kiểm định khả năng chuyển lĩnh vực sang nhà hàng và bác sĩ mà không gộp chung khi huấn luyện. Ở chiều hạn chế, dữ liệu không cho phép khai thác hành vi tài khoản, dấu thời gian hay văn bản từ các mô hình ngôn ngữ đời mới. Thách thức lớn nhất là toàn bộ bài AI đều xoay quanh sản phẩm còn bài Thật và Giả đều thuộc dịch vụ, dễ khiến mô hình học theo chủ đề thay vì dấu hiệu ngôn ngữ; vì vậy tầng phát hiện AI phải được huấn luyện tách biệt trên S2 kèm giám sát chặt tỷ lệ nhận nhầm người viết ngoài miền.

## Bước 2. Xác định bối cảnh và nhu cầu của doanh nghiệp

### 2.1. Phân tích bối cảnh vận hành

Nhóm đặt bài toán trong bối cảnh giả định một nền tảng thương mại điện tử và đánh giá dịch vụ trực tuyến (khách sạn, nhà hàng, phòng khám) muốn nâng cấp hệ thống kiểm duyệt nhận xét hằng ngày từ dữ liệu văn bản thuần. Sáu thành tố cấu thành bối cảnh nghiệp vụ và hệ chỉ số mục tiêu được hệ thống hóa trong Bảng 3.

| Thành tố bối cảnh | Mô tả chi tiết |
|:---|:---|
| Môi trường ứng dụng | Nền tảng thương mại điện tử tiếp nhận đánh giá cho cả sản phẩm và dịch vụ trực tuyến, mô phỏng trên ba bộ dữ liệu học thuật công khai. |
| Đối tượng sử dụng kết quả | Đội ngũ kiểm duyệt viên xử lý bài hằng ngày và cấp quản lý bộ phận kiểm duyệt phụ trách theo dõi chỉ số chất lượng cùng ngưỡng vận hành. |
| Hành động nghiệp vụ | Phân luồng từng bài trong lô đánh giá mới mỗi ngày vào ba nhánh: cho đăng tự động, giữ lại trong hàng đợi kiểm duyệt thủ công hoặc chặn hiển thị. |
| Quy trình hiện hành | Vận hành bằng bộ luật lọc cứng kết hợp rà soát ngẫu nhiên; khi mô phỏng bằng quy tắc dựa trên mật độ đại từ ngôi thứ nhất trên OpSpam, độ phủ chỉ đạt 62,5 phần trăm (bỏ sót 37,50 phần trăm bài giả) trong khi tỷ lệ chặn nhầm lên tới 45,28 phần trăm. |
| Đánh đổi chi phí sai sót | Để lọt bài gian lận gây sai lệch quyết định người mua nhưng vẫn có thể gỡ bỏ sau khi nhận báo cáo; ngược lại, chặn nhầm bài thật gây khiếu nại ngay lập tức và làm mất khách hàng. Do đó hệ thống ưu tiên giữ trần tỷ lệ tố oan (FPR) tối đa 10 phần trăm và tách các ca biên vào hàng đợi thủ công. |
| Mục tiêu nghiệp vụ (KPI) | Giảm tỷ lệ bài gian lận bị bỏ sót xuống dưới 20 phần trăm; giữ tỷ lệ bài thật bị chặn nhầm không vượt quá 10 phần trăm; giới hạn tỷ lệ bài chuyển vào hàng đợi kiểm duyệt thủ công ở mức tối đa 20 phần trăm tổng lô mỗi ngày. |

*Bảng 3. Phân tích bối cảnh vận hành và chỉ số mục tiêu nghiệp vụ*

### 2.2. Phát biểu nhu cầu nghiệp vụ

Để nâng cao độ tin cậy của hệ thống đánh giá mà không làm quá tải nhân sự kiểm duyệt, bộ phận kiểm duyệt nội dung cần một giải pháp phân loại theo lô hằng ngày có thể nhận diện chính xác nhận xét do AI tạo sinh và nhận xét do con người viết giả. Giải pháp này hỗ trợ đưa ra quyết định Đăng, chuyển vào Hàng đợi hoặc Chặn cho từng bài, qua đó kéo tỷ lệ bài gian lận bị bỏ sót xuống dưới 20 phần trăm trong khi không chặn nhầm quá 10 phần trăm bài thật và giữ lượng bài vào hàng đợi không quá 20 phần trăm tổng lô.

## Bước 3. Chuyển bài toán nghiệp vụ thành bài toán khai phá dữ liệu

Từ yêu cầu nghiệp vụ đã chốt ở Bước 2, nhóm chuyển đổi thành hai kịch bản hình thức hóa bài toán khai phá dữ liệu có chung đơn vị phân tích và ràng buộc vận hành nhưng khác nhau về cách tổ chức mô hình phân loại. Bảng 4 đối chiếu chi tiết mười hạng mục kỹ thuật giữa hai kịch bản.

| Hạng mục kỹ thuật | Kịch bản A: Mô hình phẳng ba lớp | Kịch bản B: Kiến trúc phân cấp hai tầng (Lựa chọn) |
|:---|:---|:---|
| Bản chất bài toán | Học có giám sát đa lớp: huấn luyện một bộ phân loại duy nhất để dự đoán trực tiếp cả ba lớp đầu ra. | Học có giám sát phân cấp: nối tiếp hai bộ phân loại nhị phân để ghép thành ba lớp, kèm nhánh bổ trợ làm giàu bằng gom cụm, phát hiện ngoại lai và hồi quy cực tính. |
| Hạt phân tích | Từng bài đánh giá riêng lẻ. | Từng bài đánh giá riêng lẻ, trong đó tầng hai chỉ xử lý những bài chưa bị tầng một xếp vào lớp AI. |
| Dữ liệu huấn luyện | Trộn trực tiếp phần văn bản AI của S2 với toàn bộ OpSpam (chia 12/4/4 khách sạn); giữ riêng Deception để kiểm định chéo lĩnh vực. | Tách biệt nguồn theo từng tầng: tầng một dùng 40.432 bài của S2, tầng hai dùng 1.600 bài OpSpam (chia 12/4/4 khách sạn); dùng Deception tương tự Kịch bản A. |
| Câu hỏi dự đoán | Bài đánh giá này thuộc lớp AI, Người-Giả hay Người-Thật. | Trước hết xác định bài có do AI tạo sinh hay không; nếu thuộc nhóm người viết thì phân định tiếp giữa Người-Giả và Người-Thật. |
| Thiết kế nhãn mục tiêu | Gán trực tiếp nhãn ba lớp (AI từ S2, Người-Giả và Người-Thật từ OpSpam); loại nhóm người viết của S2 (S2-OR) do thiếu nhãn thật và giả. | Tầng một phân tách AI với Người trên S2; tầng hai phân tách Người-Giả với Người-Thật trên OpSpam và Deception. Đánh giá ba lớp tổng thể dùng chung tập nhãn như Kịch bản A. |
| Đặc trưng đầu vào | Văn bản tiếng Anh đã chuẩn hóa khoảng trắng, biểu diễn bằng TF-IDF hoặc mô hình ngôn ngữ tiền huấn luyện. | Văn bản đã chuẩn hóa ở cả hai tầng; riêng tầng hai bổ sung 12 đặc trưng tâm lý ngôn ngữ trích từ văn bản và các đặc trưng làm giàu (cụm, điểm ngoại lai, độ dài, cực tính ngoài mẫu) khi vượt qua bốn cổng kiểm định G1 đến G4. |
| Dạng kết quả đầu ra | Ba xác suất có tổng bằng 1 cùng nhãn dự đoán cuối cùng. | Xác suất ở từng tầng trong đoạn [0, 1], nhãn ba lớp và khuyến nghị Đăng, Hàng đợi (vùng biên ±0,05 quanh ngưỡng) hoặc Chặn kèm lý do giải thích cục bộ. |
| Điều kiện ràng buộc | Giữ FPR tối đa 10 phần trăm trên OpSpam; huấn luyện trên GPU T4 Kaggle, suy luận lô trên CPU; tái lập hạt giống 317 (5 hạt giống 2026 đến 2030 khi so sánh); mở tập kiểm thử đúng một lần. | Kế thừa ràng buộc Kịch bản A, đồng thời yêu cầu FPR tầng một trên bài người viết ngoài S2 tối đa 1 phần trăm và chọn cặp ngưỡng trên dự đoán ngoài mẫu để thỏa trần FPR tối đa 10 phần trăm. |
| Giới hạn phạm vi | Không bao phủ đánh giá ngoài tiếng Anh, văn bản từ GPT-4 trở đi, đồ thị tài khoản hay yêu cầu độ trễ mili giây. | Giữ nguyên giới hạn phạm vi của Kịch bản A. |
| Mức độ khớp nhu cầu | Đáp ứng một phần vì khó đặt trần FPR độc lập cho từng loại gian lận và thiếu vùng biên linh hoạt cho hàng đợi kiểm duyệt. | Đáp ứng trực tiếp nhờ kiểm soát ngưỡng rủi ro riêng từng tầng và ánh xạ tự nhiên sang ba hành động Đăng, Hàng đợi, Chặn. |

*Bảng 4. So sánh hai kịch bản hình thức hóa bài toán khai phá dữ liệu*

Về thời điểm suy luận và cơ chế phòng chống rò rỉ dữ liệu, mô hình chỉ vận hành khi tiếp nhận lô nhận xét mới và chỉ đọc duy nhất nội dung văn bản của chính bài viết đó. Tập OpSpam được chia chặt theo khách sạn để không có khách sạn nào nằm đồng thời ở hai tập con. Mọi cột siêu dữ liệu như tên khách sạn, cực tính gốc, lĩnh vực, nguồn và cột nhãn đều bị cấm đưa vào đặc trưng huấn luyện; dấu vết định dạng như khoảng trắng kép trên S2 bắt buộc phải chuẩn hóa để tránh mô hình học vẹt nguồn dữ liệu. Toàn bộ thao tác khớp tham số (vectơ hóa, chuẩn hóa, gom cụm và chọn ngưỡng) chỉ được thực hiện trên tập huấn luyện.

## Bước 4. Thẩm định tính khả thi

### 4.1. Thực nghiệm kiểm chứng nhanh trên dữ liệu thật

Nhóm tiến hành đủ ba bước kiểm chứng nhanh trên dữ liệu thực tế với hạt giống tái lập 317. Ở bước một, việc dựng biến mục tiêu cho thấy Kịch bản A chịu mất cân bằng lớp rất mạnh (tập thẩm định ba lớp có 3.024 bài AI so với 160 bài Người-Giả và 159 bài Người-Thật), trong khi Kịch bản B giữ cân bằng xấp xỉ 50/50 ở cả tầng một (S2) lẫn tầng hai (OpSpam). Ở bước hai, sau khử trùng lặp chính xác và gần trùng, quy mô sạch còn 1.596 bài OpSpam, 2.832 bài Deception và 40.372 bài Fake Reviews, tạo thành tập thẩm định ba lớp gồm 3.343 mẫu hợp lệ (sau khi loại 3.033 bài người viết của S2).

Ở bước ba, cả hai kịch bản được chạy thử trên CPU bằng hồi quy logistic kết hợp TF-IDF. Trên tập thẩm định ba lớp 3.343 mẫu, Kịch bản A cân bằng lớp đạt Macro-F1 bằng 0,8983 với FPR trên OpSpam là 18,87 phần trăm (bản mặc định đạt 0,8734 và FPR 28,30 phần trăm), nhìn qua cao hơn Kịch bản B ghép hai tầng (Macro-F1 bằng 0,7401, độ phủ Người-Giả 85,63 phần trăm, FPR 15,72 phần trăm). Tuy nhiên, khi kiểm định chéo miền trên 247 bài Deception ngoài OpSpam, Kịch bản A cân bằng lớp xếp nhầm tới 52,23 phần trăm bài do con người viết thành AI và đẩy FPR lên 75,00 phần trăm (bản mặc định tới 95,00 phần trăm), phơi bày việc mô hình phẳng chủ yếu học khác biệt chủ đề giữa hàng hóa và dịch vụ. Trái lại, Kịch bản B chỉ xếp nhầm 0,40 phần trăm bài người viết ngoài OpSpam thành AI với FPR 37,50 phần trăm; riêng tầng một đạt Macro-F1 0,9348 trên S2 (FPR ngoài miền chỉ 0,31 phần trăm trên OpSpam và 0,35 phần trăm trên Deception), còn tầng hai đạt 0,8527 trên OpSpam (FPR 15,09 phần trăm), 0,7943 trên Deception (FPR 25,52 phần trăm) và 0,6789 trên tập chéo lĩnh vực (độ phủ 74,85 phần trăm). Kết quả xác nhận dữ liệu chứa tín hiệu rõ rệt vượt xa quy tắc hiện trạng, đồng thời định hướng hai mục tiêu nâng cấp trọng tâm cho Kịch bản B là kéo FPR trên OpSpam từ 15,72 phần trăm xuống dưới 10 phần trăm và cải thiện năng lực chuyển lĩnh vực.

### 4.2. Đánh giá tổng hợp theo bốn trụ cột khả thi

Tổng hợp bằng chứng từ kiểm kê dữ liệu, thực nghiệm kiểm chứng nhanh và điều kiện nguồn lực của năm thành viên, nhóm thẩm định hai kịch bản trên bốn nhóm tiêu chí cốt lõi như trình bày trong Bảng 5.

| Kịch bản | Khả thi dữ liệu | Khả thi kỹ thuật | Khả thi nguồn lực | Pháp lý và đạo đức | Quyết định |
|:---|:---|:---|:---|:---|:---:|
| Kịch bản A (Phẳng ba lớp) | Đạt: đủ quy mô mẫu và nhãn, nhưng lớp AI và lớp người viết nằm ở hai lĩnh vực khác nhau. | Đạt: mô hình cơ sở chạy ổn trên CPU, đạt Macro-F1 0,8983 nhưng FPR trên OpSpam còn 18,87 phần trăm cần tiếp tục giảm. | Đạt: chi phí tính toán thấp, huấn luyện nhanh trên CPU. | Không đạt: học theo sự khác biệt chủ đề, xếp nhầm 52,23 phần trăm bài người viết ngoài OpSpam thành AI, gây rủi ro tố oan nghiêm trọng. | Loại, giữ làm mốc đối chứng |
| Kịch bản B (Phân cấp hai tầng) | Đạt: có 1.596 bài OpSpam, 2.832 bài Deception và 40.372 bài S2 sau lọc trùng; chia theo khách sạn giúp chặn rò rỉ thực thể. | Đạt: mô hình cơ sở chạy tốt trên CPU, đạt Macro-F1 0,9348 ở tầng một, 0,8527 ở tầng hai và 0,7401 khi ghép ba lớp; sẵn lộ trình nâng cấp để kéo FPR dưới 10 phần trăm. | Đạt: phù hợp 5 thành viên trong 8 tuần; dùng GPU Kaggle miễn phí, không phát sinh chi phí API; demo CPU hoàn tất nhanh. | Đạt: sử dụng nguồn công khai có trích dẫn, chỉ xếp nhầm 0,40 phần trăm bài người viết ngoài OpSpam thành AI, kiểm soát trần FPR 10 phần trăm và minh bạch công cụ AI. | Đề nghị chọn |

*Bảng 5. Đánh giá tổng hợp tính khả thi của hai kịch bản theo bốn trụ cột*

### 4.3. Kiến nghị phương án và kế hoạch quản trị rủi ro

Dựa trên kết quả ở Bảng 5, nhóm đề nghị chọn Kịch bản B (kiến trúc phân cấp hai tầng thuần văn bản) vì đây là phương án duy nhất vượt qua cả bốn trụ cột thẩm định, giảm thiểu phụ thuộc vào chủ đề và cho phép thiết lập ngưỡng kiểm soát riêng cho từng loại gian lận. Kịch bản A tuy có Macro-F1 cơ sở cao hơn nhưng phạm lỗi xếp nhầm quá nửa số bài người viết ngoài miền thành AI nên chỉ giữ lại làm mốc đối chứng. Để kiểm soát hai rủi ro lớn nhất là đặc trưng làm giàu không mang lại lợi ích trên mô hình ngôn ngữ lớn và nguy cơ tăng FPR khi chuyển sang lĩnh vực mới như bác sĩ, nhóm áp dụng bốn cổng kiểm định G1 đến G4 cho nhánh làm giàu đồng thời dự phòng phương án nâng cao kết hợp 12 đặc trưng tâm lý ngôn ngữ có cơ chế cổng và hàm mất mát bất đối xứng trên nền mô hình ngôn ngữ lớn mã nguồn mở Qwen2.5-3B.
