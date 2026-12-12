# BÀI TẬP: XÁC ĐỊNH BÀI TOÁN KHAI PHÁ DỮ LIỆU

| Mục thông tin | Chi tiết |
|:---|:---|
| Môn học | DS317 - Khai phá dữ liệu trong doanh nghiệp |
| Đề tài thực hiện | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn) |
| Các thành viên | Huỳnh Văn Lên (24520948, 24520948@gm.uit.edu.vn)<br>Trần Duy Khánh (24520798, 24520798@gm.uit.edu.vn)<br>Vũ Đình Hải (24520444, 24520444@gm.uit.edu.vn)<br>Ngô Bảo Lâm (24520931, 24520931@gm.uit.edu.vn) |
| Ngày hoàn thành | 12/12/2026 |

## Bước 1. Rà soát tài sản dữ liệu (Data Inventory)

### 1.1. Tổng quan ba nguồn dữ liệu đầu vào

Trước khi thiết kế mô hình phân loại, nhóm tiến hành khảo sát các kho lưu trữ học thuật công khai nhằm tìm kiếm nguồn dữ liệu có nhãn tin cậy cho cả hai hình thức đánh giá sai lệch hiện nay là nội dung do con người viết giả và nội dung do mô hình ngôn ngữ tạo sinh. Ba tập dữ liệu đáp ứng yêu cầu về tính minh bạch học thuật và khả năng tái lập được liệt kê trong Bảng 1.

| Tên tập dữ liệu | Nội dung và phạm vi mẫu | Địa chỉ nguồn | Điều khoản sử dụng | Thời điểm truy xuất | Đơn vị quan sát |
|:---|:---|:---|:---|:---:|:---|
| OpSpam v1.4 (S1a) | Tập 1.600 nhận xét về 20 khách sạn tại Chicago, phân bổ đồng đều giữa thật và giả cũng như giữa khen và chê | https://myleott.com/op_spam_v1.4.zip | CC BY-NC-SA 3.0 | 05/12/2026 | Một nhận xét khách sạn |
| Deception (S1b) | Tập 2.836 nhận xét trải rộng trên ba nhóm dịch vụ khách sạn, nhà hàng và bác sĩ nhằm thử nghiệm ngoài miền | https://deception-archive.net/datasets/li-2014 | CC BY-NC-SA 3.0 (nhánh OpSpam); Công khai học thuật (Deception Archive) | 06/12/2026 | Một nhận xét dịch vụ |
| Fake Reviews (S2) | Tập 40.432 nhận xét sản phẩm trên Amazon gồm hai nhóm văn bản do AI sinh ra và văn bản người viết | https://osf.io/tyue9/ | CC-BY 4.0 | 03/12/2026 | Một nhận xét sản phẩm |

*Bảng 1. Thống kê ba nguồn dữ liệu công khai phục vụ phân tích bài toán*

### 1.2. Đánh giá hiện trạng dữ liệu trước khi làm sạch

Nhằm nhận diện sớm các khiếm khuyết về định dạng, độ đầy đủ và giới hạn pháp lý, cả ba tập dữ liệu đều được kiểm tra ở trạng thái nguyên bản theo bảy phương diện đánh giá tài sản dữ liệu. Kết quả kiểm kê chi tiết được tổng hợp tại Bảng 2.

| Phương diện | Hiện trạng ghi nhận ở trạng thái nguyên bản | Mức đánh giá |
|:---|:---|:---:|
| Tính pháp lý và nguồn gốc | Cả ba tập đều được phát hành công khai cho mục đích nghiên cứu với giấy phép rõ ràng (CC BY-NC-SA 3.0, công khai học thuật và CC-BY 4.0), cho phép trích dẫn và công bố kết quả học thuật. | Đạt |
| Dung lượng và số lượng | OpSpam gồm 1.600 tệp văn bản nén ở mức 1,17 MB; Deception lưu trong một bảng 2.836 bản ghi với 14 trường (2,45 MB); Fake Reviews lưu trong một bảng 40.432 bản ghi với 4 trường (15,32 MB). | Đạt |
| Định dạng lưu trữ | Dữ liệu ở dạng văn bản thuần TXT đối với OpSpam và bảng CSV có cấu trúc đối với hai nguồn còn lại; mỗi đơn vị bản ghi chứa nội dung nhận xét đi kèm nhãn và siêu dữ liệu cơ bản. | Đạt |
| Hiện trạng gán nhãn | Nhãn phân loại được cung cấp đầy đủ ở cấp từng nhận xét: OpSpam cân đối 800 mẫu Người-Thật và 800 mẫu Người-Giả; Fake Reviews cân đối 20.216 mẫu AI và 20.216 mẫu Người; Deception gồm 1.636 mẫu Người-Giả và 1.200 mẫu Người-Thật. | Đạt |
| Tình trạng nhiễu và trùng lặp | Toàn bộ văn bản đều có nội dung, không bị trống; tuy nhiên xuất hiện 4 bản ghi trùng ở OpSpam, 4 bản ghi trùng ở Deception và 20 bản ghi trùng ở Fake Reviews; riêng nguồn S2 có xấp xỉ 41 phần trăm văn bản chứa lỗi hai khoảng trắng liền nhau. | Cần lưu ý |
| Thông tin thời gian | Không có nguồn nào ghi nhận ngày giờ đăng tải từng nhận xét (hai bộ dịch vụ thu thập trong giai đoạn 2011 đến 2014, bộ sản phẩm thu thập trong giai đoạn 2018 đến 2019), do đó không áp dụng được chiến lược chia tập theo dòng thời gian. | Cần lưu ý |
| Bảo vệ thông tin cá nhân | Không tồn tại dữ liệu định danh cá nhân như tên thật, địa chỉ thư điện tử hay số điện thoại của người viết trong bất kỳ tệp nào. | Đạt |

*Bảng 2. Kết quả kiểm kê hiện trạng ba tập dữ liệu ở giai đoạn trước tiền xử lý*

### 1.3. Tổng kết khả năng khai thác của dữ liệu

Qua quá trình kiểm kê, có thể khẳng định nguồn tài sản dữ liệu hiện tại đủ chất lượng để huấn luyện bộ phân loại nhận xét gian lận chỉ dựa trên nội dung văn bản. Điểm mạnh nổi bật là khả năng tách biệt chặt chẽ theo đơn vị khách sạn trên OpSpam (12 khách sạn huấn luyện, 4 khách sạn thẩm định và 4 khách sạn kiểm thử) để đo thực chất năng lực nhận diện trên cơ sở lưu trú mới, đồng thời tận dụng Deception làm phép thử độc lập trên hai lĩnh vực nhà hàng và bác sĩ. Ở chiều ngược lại, sự vắng mặt của lịch sử tài khoản, số sao đồng nhất và dấu thời gian đồng nghĩa hệ thống không thể khai thác đặc trưng hành vi người dùng ở tầng phân biệt người thật với người giả. Ngoài ra, khác biệt rõ rệt về miền nội dung giữa đánh giá hàng hóa (S2) và đánh giá dịch vụ (OpSpam, Deception) đòi hỏi bước lọc văn bản AI phải được huấn luyện riêng trên S2 và kiểm soát chặt tỷ lệ nhận nhầm trên văn bản người viết ngoài miền ở mức tối đa 1 phần trăm.

## Bước 2. Xác định bối cảnh và nhu cầu của doanh nghiệp

### 2.1. Phân tích bối cảnh vận hành

Nhóm đặt bài toán trong bối cảnh một sàn thương mại điện tử và đánh giá dịch vụ trực tuyến (khách sạn, nhà hàng, phòng khám) muốn nâng cấp quy trình sàng lọc đánh giá gian lận chỉ từ văn bản đầu vào. Sáu thành tố cấu thành bối cảnh nghiệp vụ và hệ thước đo đánh giá được hệ thống hóa trong Bảng 3.

| Thành tố bối cảnh | Mô tả chi tiết |
|:---|:---|
| Môi trường ứng dụng | Hệ thống thương mại điện tử và nền tảng tổng hợp đánh giá dịch vụ trực tuyến (mô phỏng thực tế từ ba nguồn dữ liệu học thuật công khai). |
| Đối tượng sử dụng kết quả | Đội ngũ kiểm duyệt nội dung và cấp quản lý rủi ro vận hành phụ trách rà soát đánh giá hằng ngày. |
| Hành động nghiệp vụ | Phân luồng từng lô đánh giá mới tiếp nhận mỗi ngày vào ba nhánh xử lý: cho đăng tự động, giữ lại trong hàng đợi kiểm duyệt viên hoặc chặn hiển thị. |
| Quy trình hiện hành | Vận hành thủ công kết hợp bộ luật lọc từ khóa cố định trên văn bản, chưa khai thác mô hình học máy và không dựa vào dữ liệu tài khoản nội bộ. |
| Đánh đổi chi phí sai sót | Để lọt nhận xét AI hoặc Người-Giả gây sai lệch quyết định mua hàng và giảm uy tín nền tảng về lâu dài; ngược lại, chặn nhầm nhận xét Người-Thật gây bức xúc tức thì và khiến khách hàng rời bỏ sàn. Do tổn thất từ việc tố oan xảy ra ngay lập tức, hệ thống ưu tiên khống chế tỷ lệ tố oan (FPR) không quá 10 phần trăm và tách các ca chưa rõ ràng sang hàng đợi kiểm duyệt. |
| Mục tiêu nghiệp vụ (KPI) | Giảm tỷ lệ nhận xét gian lận (gồm AI và Người-Giả) lọt qua kiểm duyệt xuống dưới mức 15 đến 20 phần trăm; duy trì tỷ lệ tố oan khách thật (FPR) ở mức tối đa 10 phần trăm; giới hạn lượng bài đổ về hàng đợi thủ công không vượt quá 20 phần trăm tổng lô mỗi ngày nhằm đảm bảo tải công việc của nhân sự. |

*Bảng 3. Phân tích bối cảnh vận hành và chỉ số mục tiêu nghiệp vụ*

### 2.2. Phát biểu nhu cầu nghiệp vụ

Để bảo vệ độ tin cậy của hệ thống đánh giá mà không gây quá tải cho đội ngũ kiểm duyệt, bộ phận kiểm duyệt nội dung cần một công cụ hỗ trợ phân loại theo lô hằng ngày có khả năng nhận diện chính xác nhận xét do AI sinh ra và nhận xét do người viết giả. Công cụ này giúp định tuyến đúng các trường hợp nghi vấn vào hàng đợi rà soát thủ công, qua đó giữ tỷ lệ đánh giá gian lận bị đăng tải ở dưới ngưỡng 20 phần trăm, đồng thời bảo đảm tỷ lệ chặn nhầm đánh giá thật không vượt quá 10 phần trăm và khối lượng kiểm duyệt thủ công không vượt quá 20 phần trăm tổng số bài tiếp nhận trong ngày.

## Bước 3. Chuyển bài toán nghiệp vụ thành bài toán khai phá dữ liệu

Từ yêu cầu nghiệp vụ đã chốt ở Bước 2, nhóm xây dựng hai kịch bản hình thức hóa bài toán khai phá dữ liệu khác nhau về cấu trúc phân loại nhưng cùng hướng tới mục tiêu kiểm soát rủi ro tố oan và hỗ trợ phân luồng kiểm duyệt. Bảng 4 trình bày sự đối chiếu toàn diện giữa hai kịch bản này.

| Hạng mục kỹ thuật | Kịch bản A: Mô hình phẳng ba lớp | Kịch bản B: Kiến trúc phân cấp hai tầng (Lựa chọn) |
|:---|:---|:---|
| Bản chất bài toán | Học có giám sát đa lớp: huấn luyện một bộ phân loại duy nhất để phân tách trực tiếp ba nhãn đầu ra. | Học có giám sát phân cấp: nối tiếp hai bộ phân loại nhị phân để tạo quyết định ba lớp, kết hợp kiểm chứng các tín hiệu làm giàu từ gom cụm, phát hiện ngoại lai và hồi quy cực tính. |
| Hạt phân tích | Từng bài đánh giá riêng lẻ. | Từng bài đánh giá riêng lẻ, trong đó tầng sau chỉ xử lý những bài chưa bị tầng đầu gắn nhãn AI. |
| Dữ liệu huấn luyện | Trộn trực tiếp phần văn bản AI của S2 với toàn bộ tập OpSpam (tách 12/4/4 khách sạn); giữ riêng Deception để kiểm chứng. | Tách biệt nguồn theo từng tầng: tầng một dùng trọn 40.432 bài của S2, tầng hai dùng 1.600 bài OpSpam (tách 12/4/4 khách sạn); giữ riêng 2.836 bài Deception cho kiểm định ngoài miền. |
| Câu hỏi dự đoán | Bài đánh giá này thuộc nhóm AI, Người-Giả hay Người-Thật. | Trước hết xác định bài có phải do AI tạo ra hay không; nếu thuộc nhóm người viết thì phân định tiếp giữa Người-Giả và Người-Thật. |
| Thiết kế nhãn mục tiêu | Gán nhãn trực tiếp vào ba lớp (AI lấy từ S2, Người-Giả và Người-Thật lấy từ OpSpam/Deception); bỏ nhóm người viết thuộc S2 (S2-OR) do thiếu nhãn phân biệt thật và giả. | Tầng một phân tách AI với Người trên S2; tầng hai phân tách Người-Giả với Người-Thật trên OpSpam/Deception. Phép đánh giá ba lớp tổng thể dùng chung tập nhãn như Kịch bản A (không tính S2-OR). |
| Đặc trưng đầu vào | Văn bản tiếng Anh đã chuẩn hóa khoảng trắng, biểu diễn qua TF-IDF hoặc mô hình ngôn ngữ tiền huấn luyện. | Văn bản đã chuẩn hóa ở cả hai tầng; riêng tầng hai bổ sung 12 chỉ báo tâm lý ngôn ngữ trích từ văn bản và các đặc trưng làm giàu (cụm, điểm ngoại lai, độ dài, cực tính dự đoán ngoài mẫu) với điều kiện vượt qua cả bốn cổng kiểm tra G1 đến G4. |
| Dạng kết quả đầu ra | Véctơ xác suất ba lớp cùng nhãn có xác suất cao nhất. | Xác suất ở tầng một, xác suất ở tầng hai (nếu chưa chạm ngưỡng tầng một), nhãn cuối cùng trong ba lớp và khuyến nghị xử lý Đăng, Hàng đợi (vùng biên ±0,05 quanh ngưỡng) hoặc Chặn đi kèm giải thích cục bộ. |
| Điều kiện ràng buộc | Giữ FPR tối đa 10 phần trăm trên OpSpam; huấn luyện bằng GPU T4 miễn phí trên Kaggle; bản demo chạy lô hằng ngày trên CPU; cố định hạt giống 317 (và 5 hạt giống 2026 đến 2030 khi đối chiếu); niêm phong tập kiểm thử chỉ mở duy nhất một lần. | Kế thừa toàn bộ ràng buộc của Kịch bản A, đồng thời yêu cầu FPR của tầng một trên văn bản người viết ngoài S2 không quá 1 phần trăm và hiệu chỉnh ngưỡng hai tầng trên dự đoán ngoài mẫu để thỏa trần FPR tối đa 10 phần trăm. |
| Giới hạn phạm vi | Không xử lý ngôn ngữ ngoài tiếng Anh, không bao phủ văn bản từ các mô hình thế hệ mới (từ GPT-4 trở về sau), không phân tích mạng lưới tài khoản và không tối ưu độ trễ mili giây. | Giữ nguyên giới hạn phạm vi của Kịch bản A. |
| Mức độ khớp nhu cầu | Đáp ứng hạn chế vì khó tách biệt ngân sách sai số giữa hai loại gian lận và thiếu cơ chế tạo vùng biên linh hoạt cho hàng đợi kiểm duyệt. | Đáp ứng trọn vẹn nhờ kiểm soát độc lập ngưỡng rủi ro ở từng tầng và ánh xạ tự nhiên sang ba trạng thái Đăng, Hàng đợi, Chặn. |

*Bảng 4. So sánh hai kịch bản hình thức hóa bài toán khai phá dữ liệu*

Về nguyên tắc chống rò rỉ thông tin tại thời điểm suy luận, mô hình chỉ vận hành khi lô nhận xét mới được đẩy vào hệ thống và chỉ được phép đọc nội dung văn bản của chính bài viết đó. Do không có mốc thời gian đăng bài, tập OpSpam được chia tách chặt theo danh sách khách sạn nhằm bảo đảm không có thực thể khách sạn nào xuất hiện lặp lại giữa tập huấn luyện và tập đánh giá. Toàn bộ các trường siêu dữ liệu như tên khách sạn, cực tính gốc, lĩnh vực, nguồn gốc, mã phân đoạn và cột nhãn đều bị loại bỏ khỏi tập đầu vào; trường cực tính chỉ phục vụ mục đích giữ cân bằng tỷ lệ khi chia tập và làm biến mục tiêu cho bước hồi quy ngoài mẫu. Ngoài ra, lỗi hai khoảng trắng và xuống dòng là đặc trưng kỹ thuật chỉ xuất hiện trên S2 nên phải được làm sạch triệt để để ngăn mô hình dựa vào dấu vết định dạng. Mọi bộ biến đổi dữ liệu, từ điển vectơ hóa, mô hình gom cụm và ngưỡng phân loại đều chỉ được khớp tham số trên tập huấn luyện.

## Bước 4. Thẩm định tính khả thi

### 4.1. Thực nghiệm kiểm chứng nhanh trên dữ liệu gốc

Để xác minh tính khả thi trước khi đầu tư xây dựng mô hình phức tạp, nhóm triển khai ba phép kiểm chứng nhanh trên dữ liệu thực tế với hạt giống tái lập 317. Ở phép kiểm tra thứ nhất, sau khi định nghĩa biến mục tiêu theo Bước 3, tỷ lệ lớp đạt mức cân bằng 50/50 ở cả tầng một (S2) lẫn tầng hai (OpSpam). Ở phép kiểm tra thứ hai, quy trình khử trùng lặp chính xác và gần trùng giữ lại 1.596 bài OpSpam, 2.832 bài Deception và 40.372 bài Fake Reviews; khi tổng hợp đánh giá ba lớp trên tập thẩm định (đã loại S2-OR), thu được 3.343 mẫu sạch hợp lệ.

Ở phép kiểm tra thứ ba, nhóm huấn luyện mô hình cơ sở hồi quy logistic thuần văn bản trên CPU với thời gian thực thi dưới 2 phút. Kết quả cho thấy Kịch bản A thất bại nặng khi đánh giá ngoài lĩnh vực khách sạn do tỷ lệ tố oan tăng vọt từ 65 đến 95 phần trăm vì mô hình ghi nhớ ranh giới ngôn ngữ giữa S2 và S1 thay vì học bản chất gian lận. Trái lại, Kịch bản B mang lại tín hiệu khả quan ở cả hai tầng: tầng một đạt Macro-F1 bằng 0,9348 trên S2 trong khi tỷ lệ nhận nhầm người viết ngoài miền chỉ ở mức 0,31 phần trăm (OpSpam) và 0,35 phần trăm (Deception); tầng hai đạt Macro-F1 bằng 0,8527 trên OpSpam (FPR 15,09 phần trăm), 0,7943 trên Deception và 0,6789 khi kiểm tra chéo lĩnh vực. Khi nối hai tầng trên 3.343 mẫu thẩm định ở ngưỡng mặc định 0,50, hệ thống cơ sở đạt Macro-F1 là 0,7401 và độ phủ lớp Người-Giả đạt 85,63 phần trăm, khẳng định dữ liệu chứa tín hiệu rõ ràng nhưng cần nâng cấp mô hình và tối ưu ngưỡng để kéo FPR từ 15,72 phần trăm xuống dưới mức trần 10 phần trăm.

### 4.2. Đánh giá tổng hợp theo bốn trụ cột khả thi

Tổng hợp từ kết quả rà soát dữ liệu, thực nghiệm kiểm chứng nhanh và điều kiện nguồn lực thực tế của năm thành viên, nhóm tiến hành chấm điểm khả thi cho hai kịch bản trên bốn phương diện cốt lõi như thể hiện ở Bảng 5.

| Kịch bản | Khả thi dữ liệu | Khả thi kỹ thuật | Khả thi nguồn lực | Pháp lý và đạo đức | Quyết định |
|:---|:---|:---|:---|:---|:---:|
| Kịch bản A (Phẳng 3 lớp) | Không đạt: quy mô mẫu đủ lớn nhưng phát sinh xung đột phân phối miền khi trộn chung S2 và S1 trong cùng không gian học. | Không đạt: không vượt qua bài kiểm tra chéo miền do FPR leo thang lên 65 đến 95 phần trăm. | Đạt: chi phí tính toán thấp nhưng không giải quyết được bài toán thực tế. | Không đạt: tiềm ẩn rủi ro thiên lệch lĩnh vực nghiêm trọng và chặn nhầm hàng loạt nhận xét thật. | Không chọn |
| Kịch bản B (Hai tầng) | Đạt: sau lọc trùng có 1.596 mẫu OpSpam (chia 12/4/4 khách sạn), 2.832 mẫu Deception và 40.372 mẫu S2; khóa chặt rò rỉ theo thực thể. | Đạt: mô hình cơ sở chạy CPU dưới 2 phút đạt Macro-F1 0,9348 ở tầng một và 0,8527 ở tầng hai (OpSpam), thuận lợi nâng cấp lên Transformer và LLM. | Đạt: phù hợp năng lực 5 thành viên trong khung 8 tuần; khai thác 5 tài khoản GPU T4 miễn phí trên Kaggle, không phát sinh chi phí API; demo CPU hoàn tất dưới 3 phút. | Đạt: tuân thủ giấy phép công khai của cả ba nguồn, dữ liệu đã ẩn danh, có cơ chế giữ trần FPR tối đa 10 phần trăm và minh bạch việc dùng công cụ AI. | Đề xuất chọn |

*Bảng 5. Đánh giá tổng hợp tính khả thi của hai kịch bản theo bốn trụ cột*

### 4.3. Kiến nghị phương án và kế hoạch phòng ngừa rủi ro

Dựa trên bảng thẩm định trên, nhóm kiến nghị lựa chọn Kịch bản B (kiến trúc phân cấp hai tầng thuần văn bản) vì đây là giải pháp duy nhất đáp ứng đồng thời cả bốn tiêu chí khả thi, cô lập hiệu quả sự khác biệt giữa miền sản phẩm và miền dịch vụ, đồng thời hỗ trợ trực tiếp cơ chế khống chế trần FPR dưới 10 phần trăm kết hợp hàng đợi vùng biên. Hai rủi ro lớn nhất cần quản trị trong giai đoạn triển khai tiếp theo gồm khả năng các đặc trưng làm giàu thuần văn bản không tạo thêm lợi ích rõ rệt khi ghép với mô hình ngôn ngữ lớn, và nguy cơ tăng tỷ lệ tố oan khi áp dụng sang những lĩnh vực mới như nhận xét bác sĩ. Để ứng phó chủ động, nhóm thiết lập bốn cổng kiểm định nghiêm ngặt từ G1 đến G4 cho nhánh làm giàu, đồng thời dự phòng hướng cải tiến kết hợp nhánh 12 đặc trưng tâm lý ngôn ngữ có cơ chế cổng cùng hàm mất mát bất đối xứng trên nền mô hình mã nguồn mở Qwen2.5-3B.
