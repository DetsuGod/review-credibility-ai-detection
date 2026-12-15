# CHƯƠNG 6. ỨNG DỤNG VÀ TRIỂN KHAI

## 6.1. Chương trình Demo Streamlit và xác thực tiêu chí A1 đến A9

Ứng dụng web kiểm duyệt tương tác được xây dựng bằng Streamlit kèm lớp dịch vụ suy luận dùng chung, hỗ trợ hai chế độ linh hoạt: chế độ CPU gọn nhẹ (4 tệp trọng số học máy khoảng 144 MB, phản hồi tức thời và tự chuyển dự phòng an toàn khi thiếu tệp học sâu) và chế độ GPU chạy trực tiếp đường ống chính thức SYS-05 (hạt giống 2026) gồm DeBERTa-v3-base CE ở Tầng 1 và Qwen2.5-3B 4-bit NF4 (đỉnh VRAM khoảng 3,16 GB) ghép 12 đặc trưng tâm lý cùng hiệu chuẩn nhiệt độ (0,769598 cho OpSpam và 0,751671 cho Deception) ở Tầng 2. Toàn bộ ứng dụng dùng chung hàm chuẩn hóa với quá trình huấn luyện và tự động xác thực mã băm SHA-256 trước khi nạp trọng số.

Ứng dụng gồm trang chủ điều hành và sáu trang chức năng phục vụ ba vai trò người dùng qua sáu ca sử dụng chính (Hình 6.1 và Bảng 6.1), đáp ứng trọn vẹn chín tiêu chí A1 đến A9 (Bảng 6.2). Hình 6.2 và Hình 6.3 là ảnh chụp giao diện thực tế của Trang 01 và Trang 03.

![Hình 6.1. Sơ đồ ca sử dụng của ứng dụng Web Demo kiểm duyệt đánh giá trực tuyến](../hinh/so_do_usecase_demo.png)

![Hình 6.2. Giao diện Demo Trang 01 dự đoán một đánh giá qua hai tầng ở chế độ CPU, gồm nhãn, hành động, xác suất hai tầng và giải thích từ ngữ](../hinh/demo_trang01_du_doan.png)

![Hình 6.3. Giao diện Demo Trang 03 tái kiểm định kết quả kiểm thử chính thức, khóa toàn vẹn SHA-256 và ma trận nhầm lẫn của SYS-05](../hinh/demo_trang03_do_do_test.png)

*Bảng 6.1. Đặc tả tóm tắt sáu ca sử dụng chính của ứng dụng Web Demo*

| Mã | Ca sử dụng | Tác nhân chính | Đầu vào chính | Kết quả đầu ra |
|---|---|---|---|---|
| UC-01 | Dự đoán đánh giá đơn lẻ | Chuyên viên kiểm duyệt | Văn bản đánh giá, chọn mô hình hoặc nút SYS-05 | Nhãn 3 lớp, xác suất 2 tầng, hành động, giải thích và CSV |
| UC-02 | Dự đoán lô và vùng xám | Chuyên viên kiểm duyệt | Lô mẫu OpSpam, Deception hoặc tệp CSV | Hàng đợi vùng xám xếp hạng ưu tiên, biểu đồ và CSV |
| UC-03 | Kiểm định độ đo và ngưỡng | Chuyên viên, Chuyên gia dữ liệu | Các tệp dự đoán kiểm thử đã khóa mã băm | Kiểm định SHA-256, 54 độ đo, mô phỏng ngưỡng và chi phí |
| UC-04 | Tra cứu chất lượng dữ liệu | Quản trị viên, Chuyên gia dữ liệu | Dữ liệu chuẩn hoặc tệp CSV lô mới | Bảng điều khiển 5 KPI, 6 khía cạnh CLDL, AccTEMPO |
| UC-05 | So sánh dữ liệu làm giàu | Chuyên gia dữ liệu | Lựa chọn tầng, mô hình và ngữ cảnh D0 đến D3 | Đối chiếu 4 ngữ cảnh và bằng chứng đóng nhánh làm giàu |
| UC-06 | Giám sát độ trôi và cảnh báo | Quản trị viên, Chuyên gia dữ liệu | Lô dữ liệu kiểm tra hoặc kịch bản mô phỏng trôi | Chỉ số PSI, JSD, KS, 6 chế độ lỗi và cảnh báo đỏ |

Cụ thể, Trang 01 hỗ trợ chọn 7 mô hình Tầng 1, 8 lựa chọn Tầng 2 cùng nút chọn nhanh một chạm cho SYS-05 (tự đặt ngưỡng 0,50 / 0,55, biên 0,05), dùng biểu mẫu xác nhận tránh chạy lại thừa và xuất thẻ phán quyết bốn màu kèm giải thích cục bộ. Trang 02 xử lý lô 50 đến 1.000 dòng, tách hàng đợi vùng xám ưu tiên và xuất CSV bàn giao ca. Trang 03 kiểm khớp 13/13 mã băm SHA-256 và tái tính 54/54 độ đo kiểm thử trong 0,21 giây kèm tab mô phỏng ngưỡng và chi phí. Trang 04, 05 và 06 lần lượt cung cấp Dashboard BI chất lượng dữ liệu, đối chứng bốn ngữ cảnh làm giàu và giám sát trôi PSI kèm mô phỏng báo động đỏ. Kiểm thử tự động trên máy cài mới xác nhận 168/168 kiểm thử đạt, tổng thời gian tính toán A1 đến A8 ở chế độ CPU dưới 5 giây và chạy trọn sáu trang Demo hết 37,5 giây.

*Bảng 6.2. Đối chiếu chín tiêu chí vận hành Demo (A1 đến A9) và kết quả kiểm chứng*

| Mã | Yêu cầu kiểm định | Màn hình triển khai | Kết quả kiểm chứng |
|---|---|---|---|
| A1 | Nạp đánh giá đơn lẻ và tải CSV theo lô | Trang 01 và Trang 02 | Đạt: biểu mẫu xác nhận, 4 mẫu thẩm định và 3 nguồn chấm lô |
| A2 | Đồng nhất tuyệt đối tiền xử lý | Lớp tiền xử lý chung | Đạt: khớp 100% trên 500 dòng kiểm thử tự động |
| A3 | Nạp đúng trọng số và kiểm SHA-256 | Dịch vụ Tầng 1 và Tầng 2 | Đạt: xác thực SHA-256 cả nhóm CPU nhẹ và SYS-05 |
| A4 | Nhãn, xác suất hai tầng, hành động, giải thích | Trang 01 | Đạt: thẻ 4 màu, xác suất hai tầng, giải thích từ ngữ và tâm lý |
| A5 | Tái tính độ đo kiểm thử khớp 100% | Trang 03 | Đạt: 54/54 độ đo khớp 100%, 13/13 mã băm trong 0,21 giây |
| A6 | Hàng đợi vùng xám xếp hạng và xuất CSV | Trang 02 | Đạt: xếp hạng theo độ gần ngưỡng, biểu đồ và xuất CSV |
| A7 | Dashboard BI chất lượng dữ liệu và PSI | Trang 04 | Đạt: chấm 25 quy tắc chất lượng và tính PSI trực tiếp lô CSV |
| A8 | Thanh trượt ngưỡng, chọn mô hình, Làm giàu, Giám sát | Trang 01, 02, 03, 05, 06 | Đạt: 7 mô hình T1, 8 lựa chọn T2, nút SYS-05 không đổi số khóa |
| A9 | Thời gian chạy trọn quy trình dưới 3 phút | Toàn ứng dụng | Đạt: tính toán A1 đến A8 dưới 5 giây, trọn sáu trang 37,5 giây |

## 6.2. Kiến trúc dữ liệu lớn bảy thành phần và hệ thống BI

Nhóm thiết kế kiến trúc dữ liệu lớn bảy thành phần theo mô hình Delta Lakehouse ba lớp (Bronze, Silver, Gold) [21] ánh xạ trực tiếp sang năm thành phần hệ thống BI (Hình 6.4 và Bảng 6.3). So với kiến trúc Lambda (phải duy trì hai luồng mã nguồn lô và luồng dễ lệch logic) và Kappa (phải phát lại toàn luồng khi có lỗi), Delta Lakehouse dùng chung một hàm tiền xử lý duy nhất, bảo đảm tính toàn vẹn ACID bằng nhật ký giao dịch và áp cổng chất lượng 25 quy tắc ngay giữa lớp thô và lớp sạch.

![Hình 6.4. Kiến trúc bảy thành phần kết nối quy trình kiểm duyệt hai tầng với kho dữ liệu và giám sát BI](../../06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png)

*Bảng 6.3. Ánh xạ bảy thành phần kiến trúc dữ liệu lớn với hệ thống BI và công nghệ triển khai đề xuất*

| Thành phần kiến trúc | Thành phần BI | Vai trò trong luồng kiểm duyệt | Công nghệ triển khai đề xuất |
|---|---|---|---|
| 1. Nguồn dữ liệu | Nguồn đầu vào | Tiếp nhận luồng đánh giá mới và lịch sử hai nguồn | Sự kiện sàn thương mại và kho lịch sử |
| 2. Thu thập | Thu thập | Nạp tăng dần theo lô có dấu kiểm soát tránh đọc lặp | Kafka, Azure Event Hubs, Data Factory |
| 3. Lưu trữ | Lưu trữ | Ba lớp Bronze (thô), Silver (sạch), Gold (phục vụ) | Delta Lake trên kho đám mây |
| 4. Xử lý | Xử lý | Chuẩn hóa văn bản, khử trùng MinHash/LSH, cổng CLDL | Apache Spark trên Databricks |
| 5. Làm giàu và AI | Phân tích | Trích xuất 12 đặc trưng tâm lý và chấm điểm SYS-05 | Spark ML, PyTorch, MLflow |
| 6. Phục vụ | Trực quan và cung cấp | API suy luận kiểm SHA-256, OLAP và bảng điều khiển | FastAPI, Power BI hoặc Superset |
| 7. Người dùng | Người ra quyết định | Duyệt vùng xám, theo dõi KPI và kích hoạt huấn luyện lại | Kiểm duyệt viên, quản trị an toàn |

Trong phạm vi đồ án môn học, nhóm đã hiện thực hóa trọn vẹn luồng logic ba tầng dữ liệu, kiểm toàn vẹn mã băm SHA-256 trên tệp Parquet, lược đồ hình sao SQLite và giao diện phân tích bằng Python và Streamlit để chạy tái lập cục bộ; các công nghệ như Kafka, Spark, Delta Lake, FastAPI và Power BI trong Bảng 6.3 là kiến trúc tham chiếu đề xuất cho môi trường doanh nghiệp quy mô lớn.

Ở tầng Gold, kho phân tích tổ chức theo lược đồ hình sao gồm hai bảng sự kiện (sự kiện kiểm duyệt lưu xác suất hai tầng, hành động và bốn biến đếm gốc ở mức từng bài; sự kiện kiểm tra chất lượng lưu 25 quy tắc theo lô) nối với năm bảng chiều nền (mở rộng bảy chiều theo thực thể, lĩnh vực và cực tính) như Hình 6.5. Quy tắc OLAP nghiêm cấm lấy trung bình cộng các tỷ lệ không cộng được như Macro-F1 hay FPR mà luôn cộng dồn biến đếm gốc trước khi chia tỷ lệ tổng. Bảng điều khiển Trang 04 theo dõi đồng bộ năm KPI theo bố cục chữ Z tối đa 9 thành phần mỗi màn hình.

![Hình 6.5. Lược đồ hình sao tầng Gold phục vụ phân tích đa chiều OLAP và bảng kiểm chất lượng dữ liệu](../../06_Results/b2_kien_truc_bi/star_schema.png)

## 6.3. Kế hoạch giám sát mô hình, sáu chế độ lỗi và cơ chế huấn luyện lại

Do dữ liệu khách sạn thiếu dấu thời gian từng bài, hệ thống giám sát độ trôi đa trục (10 lô giả lập, 4 khách sạn mới và 3 lĩnh vực) qua PSI, JSD và KS trên bảy đặc trưng văn phong cùng xác suất đầu ra, kết hợp kiểm định chéo chống cảnh báo giả và quản trị sáu chế độ lỗi đã kiểm chứng thực tế (Bảng 6.4).

*Bảng 6.4. Sáu chế độ lỗi vận hành đã kiểm chứng trên dữ liệu thực nghiệm và biện pháp khắc phục*

| Mã lỗi | Tên chế độ lỗi | Dấu hiệu thực nghiệm quan sát được | Biện pháp khắc phục đề xuất |
|---|---|---|---|
| FM-01 | Rò rỉ thời gian | Dữ liệu khách sạn không có mốc thời gian | Ghi thời điểm nạp thực tế, chia theo thời gian khi vận hành |
| FM-02 | Thiếu dữ liệu, bất nhất nguồn | Khuyết đối xứng siêu dữ liệu; 41% bài S2 có khoảng trắng đôi; bài viết hoa toàn bộ | Bắt buộc qua hàm tiền xử lý chung, cổng CLDL và kẹp trần chữ hoa |
| FM-03 | Trôi phân phối và LLM mới | Tính kịp thời bằng 0 (GPT-2); AI ngắn dưới 200 ký tự dễ lọt Tầng 1 | Giám sát PSI/JSD/KS theo lô; hậu kiểm định kỳ chống cảnh báo giả |
| FM-04 | Nhãn nhiễu và lệch tỷ lệ nền | Tỷ lệ giả 50/50 học thuật khác thực tế 5% đến 15% | Dùng Tầng 2 hiệu chuẩn nhiệt độ (ECE 0,0046) và điều chỉnh ngưỡng |
| FM-05 | Lệch lĩnh vực và thực thể mới | Chuyển sang bác sĩ: PSI ngôi thứ nhất 0,6153; khách sạn Sofitel: PSI chữ số 0,7836 | Tách giám sát theo lĩnh vực; nâng biên vùng xám lên 0,10 đến 0,15 |
| FM-06 | Ngụy trang nhân viên nội bộ | Giả nhân viên nội bộ bị bỏ sót 19,64% (gấp 4,5 lần viết thuê) | Theo dõi riêng nhóm sai âm tiêu cực ngắn; bổ sung xác thực giao dịch |

Đo kiểm thực tế xác nhận luồng toàn cục ổn định cao (PSI hợp nhất chỉ 0,0029; chi tiết biểu đồ 10 lô và 4 khách sạn tại Hình F.6, Phụ lục F), trong khi trên phân phối xác suất đầu ra (Hình 6.6), Tầng 1 ổn định trên S2 (PSI 0,0136, JSD 0,0017) nhưng nhảy vọt 3,94 đến 4,27 nếu trộn S1 vào tham chiếu S2 (bắt buộc tách luồng giám sát). Ở Tầng 2, PSI xác suất đạt 0,0929 (OpSpam) và 0,0141 (Deception); khi mô phỏng đánh giá cực ngắn viết hoa toàn bài, PSI vọt lên 1,0368 và 0,7181, kích hoạt chính xác báo động đỏ trên Trang 06. Ba cơ chế huấn luyện lại được tổng hợp trong Bảng 6.5.

![Hình 6.6. Phân phối xác suất dự đoán lớp Giả và kịch bản kích hoạt báo động đỏ khi trôi phân phối](../../06_Results/b8_giam_sat/t46_score_distribution_and_alerts.png)

*Bảng 6.5. Ba cơ chế huấn luyện lại và nâng cấp mô hình sau triển khai*

| Cơ chế | Điều kiện kích hoạt | Quy trình thực hiện và tiêu chuẩn phê duyệt |
|---|---|---|
| Định kỳ | Mỗi 30 ngày vận hành | Huấn luyện lại trên cửa sổ mẫu hậu kiểm mới kèm tái hiệu chuẩn nhiệt độ OOF giữ FPR không quá 10% |
| Theo sự kiện | PSI xác suất từ 0,25, hoặc từ 2 biến văn bản đỏ liên tiếp 3 lô, hoặc Macro-F1 giảm quá 5%, hoặc FPR vượt 10% | Kiểm định chéo chống cảnh báo giả trên hậu kiểm, sau đó kích hoạt đường ống huấn luyện và hiệu chuẩn mới |
| Champion-Challenger | Chạy song song ứng viên mới với SYS-05 tối thiểu 14 ngày | Chỉ thay thế khi Bootstrap 2.000 lượt có CI95 chênh lệch Macro-F1 > 0, FPR ≤ 10%, Recall Giả ≥ 80%, ECE ≤ 0,05 |

## 6.4. Rủi ro vận hành, thiên lệch mô hình và quyền riêng tư

Triển khai thực tế hệ thống thuần văn bản cần kiểm soát ba nhóm rủi ro cốt lõi đã kiểm chứng ở Chương 5 (Bảng 6.6): độ lệch tỷ lệ gian lận và mức phạt tố oan (dùng hành động mềm và mở vùng xám 0,10 khi tỷ lệ phạt từ 3:1 trở lên), thiên lệch lĩnh vực mới và phong cách viết (chạy bóng, mở vùng xám 0,15 cho miền mới và kẹp trần tỷ lệ chữ hoa), và quyền riêng tư (chỉ lưu mã băm SHA-256 văn bản thay vì nguyên văn thô trong nhật ký kiểm toán, giữ con người trong vòng kiểm soát kèm kênh khiếu nại; khai báo sử dụng AI lưu tại Phụ lục E).

*Bảng 6.6. Tổng hợp các rủi ro vận hành, thiên lệch và biện pháp kiểm soát triển khai*

| Nhóm rủi ro | Biểu hiện thực nghiệm | Tác động nghiệp vụ | Biện pháp kiểm soát đề xuất |
|---|---|---|---|
| Lệch tỷ lệ nền và mức phạt | Nền 5% hoặc phạt từ 3:1 làm chặn cứng tốn hơn không kiểm duyệt | Mất khách trung thành, tăng chi phí khiếu nại | Mở rộng vùng xám lên 0,10; ưu tiên hành động mềm |
| LLM đời mới và trôi khái niệm | S2 sinh bởi GPT-2 (kịp thời bằng 0); AI dưới 110 ký tự dễ lọt | Giảm độ phủ phát hiện AI theo thời gian | Giám sát PSI xác suất; cập nhật theo Champion-Challenger |
| Giả nội bộ và bài quá dài | Bỏ sót nhân viên nội bộ 19,64%; bài trên 512 token bị cắt cuối | Bỏ sót chiến dịch thao túng tinh vi | Kết hợp xác thực giao dịch; cắt ghép đầu kết hợp cuối |
| Thiên lệch miền và phong cách | Lệch miền bác sĩ (FPR 27,5% trên thẩm định, 25,0% trên kiểm thử), tiêu cực ngắn, viết hoa toàn bài | Thiếu công bằng giữa ngành hàng và người dùng | Chạy bóng khi mở ngành mới, vùng xám 0,15, kẹp trần chữ hoa |
| Quyền riêng tư và tự động hóa | Đánh giá thực tế có thể chứa dữ liệu định danh cá nhân | Rủi ro lộ lọt dữ liệu cá nhân và pháp lý | Chỉ lưu mã băm SHA-256 trong nhật ký, giữ kiểm duyệt viên và khiếu nại |
