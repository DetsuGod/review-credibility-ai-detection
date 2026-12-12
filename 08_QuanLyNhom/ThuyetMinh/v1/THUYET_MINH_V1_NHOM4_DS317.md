# BẢN ĐỀ XUẤT ĐỀ TÀI - MÔN DS317

## Thông tin chung

| Mục | Nội dung |
|---|---|
| Tên đề tài dự kiến (tiếng Việt) | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Tên đề tài dự kiến (tiếng Anh) | Credibility Analysis and AI-Generated Content Detection in Online Reviews |
| Loại đồ án | Nâng cao |
| Tên nhóm, lớp | Nhóm 4, Lớp DS317 |
| Thành viên (họ tên, MSSV, email) | Huỳnh Văn Lên, 24520948, 24520948@gm.uit.edu.vn<br>Trần Duy Khánh, 24520798, 24520798@gm.uit.edu.vn<br>Vũ Đình Hải, 24520444, 24520444@gm.uit.edu.vn<br>Ngô Bảo Lâm, 24520931, 24520931@gm.uit.edu.vn |
| Nhóm trưởng (họ tên, MSSV, email) | Huỳnh Châu Kiệt, 24520899, 24520899@gm.uit.edu.vn |
| Ngày nộp | 10/12/2026 |

## Phần 1. Rà soát tài sản dữ liệu

### 1.1. Danh sách nguồn dữ liệu

| Nguồn | Mô tả ngắn | Đường dẫn / cách thu thập | Giấy phép | Ngày truy cập | Mỗi dòng là gì |
|---|---|---|---|---|---|
| OpSpam v1.4 (S1a) | 1.600 đánh giá khách sạn Chicago gồm 20 khách sạn, cân bằng Người-Thật/Người-Giả và tích cực/tiêu cực | https://myleott.com/op_spam_v1.4.zip | CC BY-NC-SA 3.0 | 05/12/2026 | Một bài đánh giá khách sạn đơn lẻ |
| Deception (S1b) | 2.836 đánh giá đa lĩnh vực gồm khách sạn, nhà hàng và bác sĩ (dùng kiểm định chéo miền độc lập) | https://deception-archive.net/datasets/li-2014 | CC BY-NC-SA 3.0 (phần OpSpam); Công khai học thuật (Deception Archive) | 06/12/2026 | Một bài đánh giá dịch vụ đơn lẻ |
| Fake Reviews (S2) | 40.432 đánh giá sản phẩm Amazon gồm văn bản AI và văn bản do người viết | https://osf.io/tyue9/ | CC-BY 4.0 | 03/12/2026 | Một bài đánh giá sản phẩm đơn lẻ |

### 1.2. Bảng kiểm kê

| Tiêu chí | Kết quả rà soát (trước xử lý) | Đánh giá |
|---|---|---|
| Nguồn gốc | Ba bộ dữ liệu công khai trên các kho học thuật, giấy phép CC BY-NC-SA 3.0 (OpSpam), công khai học thuật (Deception Archive) và CC-BY 4.0 (Fake Reviews), cho phép nghiên cứu và công bố kết quả kèm trích dẫn. | Đạt |
| Quy mô | Gồm OpSpam (1.600 tệp văn bản, 1,17 MB dạng nén), Deception (1 bảng 2.836 dòng x 14 cột, 2,45 MB) và Fake Reviews (1 bảng 40.432 dòng x 4 cột, 15,32 MB). | Đạt |
| Cấu trúc | Có cấu trúc và bán cấu trúc dạng tệp TXT (OpSpam) và tệp CSV (Deception, Fake Reviews); mỗi tệp hoặc mỗi dòng là một bài đánh giá đơn lẻ kèm nhãn và thông tin nhóm cơ bản. | Đạt |
| Nhãn | Có sẵn nhãn cho từng bài đánh giá, cân bằng 50/50 giữa Người-Thật và Người-Giả trên OpSpam (800/800) và giữa AI và Người trên Fake Reviews (20.216/20.216); Deception gồm 1.636 bài Người-Giả và 1.200 bài Người-Thật. | Đạt |
| Chất lượng | Không bị thiếu nội dung văn bản; có 4 bài trùng trên OpSpam, 4 bài trùng trên Deception và 20 bài trùng trên Fake Reviews; khoảng 41 phần trăm văn bản ở nguồn sản phẩm S2 chứa hai khoảng trắng liên tiếp cần chuẩn hóa. | Cần lưu ý |
| Thời gian | Cả ba nguồn đều không có ngày đăng từng bài (OpSpam và Deception thu thập giai đoạn 2011 đến 2014; Fake Reviews thu thập giai đoạn 2018 đến 2019), nên không thể chia tập theo trục thời gian. | Cần lưu ý |
| Tính riêng tư | Dữ liệu đã ẩn danh hoàn toàn, không chứa họ tên người viết, địa chỉ thư điện tử hay số điện thoại cá nhân. | Đạt |

### 1.3. Nhận định

Dữ liệu hiện có cho phép xây dựng bài toán phân loại đánh giá gian lận thuần văn bản ở mức từng bài đánh giá với độ tin cậy nhãn cao, đồng thời hỗ trợ chia tách nghiêm ngặt theo nhóm 12, 4 và 4 khách sạn trên OpSpam để đo đúng khả năng tổng quát hóa sang khách sạn chưa từng gặp. Bên cạnh đó, bộ Deception cho phép kiểm định độc lập khả năng chuyển lĩnh vực sang nhà hàng và bác sĩ. Ngược lại, dữ liệu không cho phép sử dụng siêu dữ liệu hành vi tài khoản, số sao hay thời điểm đăng bài làm đầu vào cho mô hình ở tầng hai. Giới hạn lớn nhất cần kiểm soát là sự chênh lệch lĩnh vực giữa nguồn sản phẩm S2 và nguồn dịch vụ (OpSpam, Deception); vì vậy bộ lọc phát hiện lớp AI cần huấn luyện tách biệt trên S2 và giám sát FPR trên đánh giá do người viết ngoài miền không vượt quá 1 phần trăm.

## Phần 2. Bối cảnh và nhu cầu của doanh nghiệp

### 2.1. Các yếu tố bối cảnh

| Yếu tố | Nội dung |
|---|---|
| Doanh nghiệp / lĩnh vực | Nền tảng thương mại điện tử và đánh giá dịch vụ trực tuyến gồm khách sạn, nhà hàng, phòng khám (bối cảnh giả định xây dựng trên ba bộ dữ liệu công khai). |
| Chủ thể ra quyết định | Bộ phận kiểm duyệt nội dung, bao gồm trưởng bộ phận quản trị rủi ro và đội ngũ kiểm duyệt viên vận hành hằng ngày. |
| Quyết định cần hỗ trợ | Với mỗi bài đánh giá mới tiếp nhận theo lô hằng ngày: cho phép Đăng tự động, chuyển vào Hàng đợi kiểm duyệt thủ công hay Chặn hiển thị. |
| Hiện trạng | Áp dụng quy tắc lọc cứng thuần văn bản kết hợp kiểm duyệt thủ công ngẫu nhiên do không phụ thuộc thông tin hậu trường tài khoản. |
| Chi phí của việc làm sai | Bỏ sót bài AI hoặc Người-Giả làm người mua bị lừa và xói mòn niềm tin dài hạn; chặn nhầm bài Người-Thật gây khiếu nại và mất khách hàng ngay lập tức. Vì chặn nhầm khách thật gây tổn hại tức thời hơn, hệ thống phải khống chế chặt trần FPR tối đa 10 phần trăm và dùng hàng đợi vùng xám cho các ca ranh giới. |
| Chỉ số nghiệp vụ (KPI) | Tỷ lệ bài gian lận (AI và Người-Giả) bị bỏ sót đăng lên sàn dưới 15 đến 20 phần trăm; tỷ lệ tố oan khách hàng thật (FPR) tối đa 10 phần trăm; tỷ lệ bài chuyển vào hàng đợi kiểm duyệt thủ công tối đa 20 phần trăm tổng lô hằng ngày để phù hợp năng lực đội ngũ. |

### 2.2. Câu phát biểu nhu cầu nghiệp vụ

Bộ phận kiểm duyệt nội dung cần phát hiện, ngay khi bài đánh giá được tiếp nhận theo lô hằng ngày, bài đánh giá nào thuộc lớp AI và bài đánh giá nào thuộc lớp Người-Giả, để đưa đúng các trường hợp nghi ngờ vào hàng đợi kiểm duyệt, nhằm giảm tỷ lệ đánh giá gian lận được đăng tải xuống dưới 20 phần trăm trong khi vẫn giữ FPR không vượt quá 10 phần trăm và kích thước hàng đợi không vượt quá 20 phần trăm tổng lô.

## Phần 3. Phát biểu bài toán khai phá dữ liệu

Nhóm đề xuất hai phương án từ cùng câu nhu cầu ở mục 2.2, dùng chung đơn vị phân tích và ràng buộc nghiệp vụ nhưng khác nhau ở cách tổ chức bài toán.

| Thành phần | Phương án 1: Phân loại phẳng ba lớp | Phương án 2: Phân loại phân cấp hai tầng (Đề nghị) |
|---|---|---|
| Nhóm bài toán | Phân loại đa lớp có giám sát: một mô hình dự đoán trực tiếp ba lớp. | Phân loại có giám sát phân cấp: hai bộ nhị phân nối tiếp ghép thành ba lớp; bổ trợ làm giàu bằng gom cụm, phát hiện ngoại lai và hồi quy cực tính. |
| Đơn vị phân tích | Một bài đánh giá đơn lẻ. | Một bài đánh giá đơn lẻ; tầng hai chỉ xét bài không bị tầng một xếp vào lớp AI. |
| Cho trước | Văn bản tiếng Anh gộp các bài AI từ S2 với toàn bộ OpSpam (chia 12/4/4 khách sạn); Deception đo riêng. | Văn bản tiếng Anh tách nguồn: tầng một học trên S2 (40.432 bài), tầng hai học trên OpSpam (1.600 bài, chia 12/4/4 khách sạn); Deception (2.836 bài) đo riêng. |
| Cần tìm | Mỗi bài đánh giá thuộc lớp AI, Người-Giả hay Người-Thật. | Bài có thuộc lớp AI hay không; nếu do người viết thì thuộc Người-Giả hay Người-Thật. |
| Biến mục tiêu | Nhãn ba lớp (AI từ S2, Người-Giả và Người-Thật từ OpSpam/Deception); loại nhóm bài do người viết của S2 (S2-OR) vì không có nhãn Thật/Giả. | Tầng một: AI so với Người trên S2. Tầng hai: Người-Giả so với Người-Thật trên OpSpam/Deception. Đánh giá tổng ba lớp định nghĩa như Phương án 1 (loại S2-OR). |
| Đầu vào | Văn bản thuần sau chuẩn hóa khoảng trắng (biểu diễn TF-IDF hoặc mô hình ngôn ngữ). | (a) Văn bản thuần sau chuẩn hóa khoảng trắng ở cả hai tầng; (b) Tầng hai: 12 đặc trưng tâm lý ngôn ngữ tính từ văn bản; (c) Đặc trưng làm giàu (cụm, ngoại lai, độ dài, cực tính ngoài mẫu) chỉ giữ khi vượt qua bốn cổng kiểm định G1 đến G4. |
| Đầu ra | Xác suất ba lớp có tổng bằng 1 và nhãn dự đoán trong ba lớp. | Xác suất tầng một, xác suất tầng hai (khi dưới ngưỡng tầng một), nhãn ba lớp và hành động Đăng, Hàng đợi (vùng xám ±0,05 quanh ngưỡng) hoặc Chặn kèm lý do giải thích cục bộ. |
| Ràng buộc | FPR tối đa 10 phần trăm trên OpSpam; huấn luyện trên GPU T4 Kaggle; demo CPU xử lý lô hằng ngày; tái lập seed 317 (5 seed 2026 đến 2030 khi so sánh); khóa tập kiểm thử mở đúng một lần. | Như Phương án 1, bổ sung FPR tầng một trên người viết ngoài S2 tối đa 1 phần trăm; chọn hai ngưỡng trên dự đoán ngoài mẫu để tối ưu phân loại dưới trần FPR tối đa 10 phần trăm. |
| Ngoài phạm vi | Đánh giá ngoài tiếng Anh; văn bản từ LLM thế hệ mới (GPT-4 trở đi); đồ thị tài khoản; suy luận mili giây. | Như Phương án 1. |
| Mức đáp ứng câu nhu cầu | Một phần: không tách được trần FPR riêng giữa lớp AI và Người-Giả, khó thiết kế vùng xám cho hàng đợi kiểm duyệt. | Trực tiếp: kiểm soát riêng trần FPR từng tầng và tạo hàng đợi vùng xám khớp quyết định Đăng, Hàng đợi, Chặn. |

**Thời điểm dự đoán và kiểm soát rò rỉ dữ liệu:** Mô hình chỉ chạy ngay khi tiếp nhận lô bài mới và chỉ dùng văn bản của chính bài đó. Do cả ba nguồn không có ngày đăng, nhóm chia OpSpam theo khách sạn (không khách sạn nào xuất hiện ở hai tập). Các cột tên khách sạn, cực tính gốc, lĩnh vực, nguồn, phân đoạn và mọi cột nhãn bị cấm đưa vào đặc trưng mô hình; riêng cực tính chỉ dùng phân tầng khi chia tập và làm đích hồi quy ngoài mẫu. Khoảng trắng kép và xuống dòng chỉ xuất hiện ở S2 nên bắt buộc chuẩn hóa để tránh mô hình học vẹt nguồn dữ liệu. Mọi bước khớp tham số (vectơ hóa, chuẩn hóa, gom cụm, chọn ngưỡng) chỉ thực hiện trên tập huấn luyện.

## Phần 4. Thẩm định tính khả thi

### 4.1. Kết quả kiểm chứng nhanh

Nhóm đã thực hiện đủ ba bước kiểm chứng nhanh trên dữ liệu thật với seed 317 (truy vết từ các notebook đính kèm). Thứ nhất, việc dựng biến mục tiêu theo quy ước Phần 3 cho phân bố cân bằng 50/50 ở cả tầng một (S2) và tầng hai (OpSpam). Thứ hai, sau bước lọc trùng chính xác và gần trùng, dữ liệu giữ lại 1.596 bài OpSpam, 2.832 bài Deception và 40.372 bài Fake Reviews; khi ghép ba lớp (loại S2-OR), tập thẩm định có 3.343 mẫu hợp lệ. Thứ ba, nhóm chạy mô hình cơ sở hồi quy logistic thuần văn bản trên CPU dưới 2 phút: Phương án 1 gặp lỗi bùng nổ FPR từ 65 đến 95 phần trăm trên tập đa lĩnh vực do học vẹt sự khác biệt nguồn giữa S2 và S1. Với Phương án 2, tầng một đạt Macro-F1 là 0,9348 trên S2 với FPR trên đánh giá người ngoài miền chỉ 0,31 phần trăm (OpSpam) và 0,35 phần trăm (Deception); tầng hai đạt Macro-F1 là 0,8527 trên OpSpam (FPR 15,09 phần trăm), 0,7943 trên Deception và 0,6789 trên tập chéo lĩnh vực. Khi ghép hai tầng trên 3.343 mẫu thẩm định tại ngưỡng 0,50, hệ thống đạt Macro-F1 là 0,7401 và độ phủ lớp Người-Giả là 85,63 phần trăm, xác nhận dữ liệu có tín hiệu tốt đồng thời cho thấy cần nâng cấp mô hình để giảm FPR từ 15,72 phần trăm xuống dưới trần 10 phần trăm.

### 4.2. Bảng tổng hợp thẩm định

| Phương án | Dữ liệu | Kỹ thuật | Nguồn lực | Đạo đức và pháp lý | Kết luận |
|---|---|---|---|---|---|
| PA1 (Phẳng 3 lớp) | Không đạt: đủ số lượng nhưng xung đột phân phối lĩnh vực khi gộp S2 và S1 trong cùng mô hình. | Không đạt: thất bại kiểm chứng nhanh chéo miền do FPR vọt lên từ 65 đến 95 phần trăm. | Đạt: tốn ít tài nguyên huấn luyện nhưng không đáp ứng mục tiêu nghiệp vụ. | Không đạt: rủi ro cao về thiên lệch lĩnh vực và tố oan hàng loạt bài Người-Thật. | Loại |
| PA2 (Phân cấp 2 tầng) | Đạt: 1.596 OpSpam (chia 12/4/4 khách sạn), 2.832 Deception và 40.372 S2 sau lọc trùng; chặn rò rỉ theo khách sạn. | Đạt: baseline hồi quy logistic chạy dưới 2 phút trên CPU, đạt Macro-F1 0,9348 (tầng một) và 0,8527 (tầng hai OpSpam); sẵn lộ trình nâng cấp Transformer và LLM. | Đạt: vừa sức 5 thành viên trong 8 tuần; tận dụng GPU Kaggle T4 miễn phí (5 tài khoản), không dùng API trả phí; demo CPU chạy dưới 3 phút. | Đạt: ba nguồn có giấy phép công khai hợp lệ, ẩn danh hoàn toàn, khống chế trần FPR tối đa 10 phần trăm và khai báo minh bạch công cụ AI. | Đề nghị chọn |

### 4.3. Phương án đề nghị

Nhóm đề nghị chọn Phương án 2 (phân loại phân cấp hai tầng thuần văn bản) vì đây là phương án duy nhất đạt cả bốn nhóm thẩm định, tách biệt triệt để sự chênh lệch lĩnh vực giữa nguồn sản phẩm và dịch vụ, đồng thời cho phép kiểm soát riêng trần FPR dưới 10 phần trăm và hàng đợi vùng xám. Rủi ro lớn nhất là các đặc trưng làm giàu thuần văn bản có thể không mang lại cải thiện rõ rệt trên các mô hình ngôn ngữ lớn, cũng như nguy cơ tăng FPR khi chuyển sang lĩnh vực ngoài khách sạn như bác sĩ. Để dự phòng, nhóm áp dụng bốn cổng kiểm định G1 đến G4 cho nhánh làm giàu và chuẩn bị phương án nâng cao thay thế kết hợp nhánh 12 đặc trưng tâm lý ngôn ngữ có cổng cùng hàm mất mát bất đối xứng trên nền mô hình ngôn ngữ lớn mã nguồn mở Qwen2.5-3B.

\pagebreak

## PHỤ LỤC

### Phụ lục A. Mô hình hóa hàm phân loại f(x) và quy trình nghiệp vụ ứng dụng

Đầu vào của hệ thống là văn bản đánh giá sau khi chuẩn hóa khoảng trắng, ký hiệu là x. Tầng thứ nhất ước lượng xác suất bài thuộc lớp AI; nếu xác suất này lớn hơn hoặc bằng ngưỡng τ₁ thì hệ thống gán nhãn AI. Nếu nhỏ hơn τ₁, bài đánh giá đi qua tầng thứ hai để ước lượng xác suất thuộc lớp Người-Giả và so sánh với ngưỡng τ₂ để phân tách giữa Người-Giả và Người-Thật. Xung quanh mỗi ngưỡng thiết lập vùng xám với nửa độ rộng δ bằng 0,05 nhằm đưa các trường hợp ranh giới vào hàng đợi kiểm duyệt thủ công kèm lời giải thích cục bộ.

![Mô hình hóa hàm phân loại phân cấp hai tầng f(x) và miền quyết định](../hinh_ham_f_x_2_tang.png)

Trong quy trình vận hành hằng ngày, lô bài đánh giá mới trước hết đi qua cổng kiểm định chất lượng dữ liệu sáu khía cạnh và Chỉ số ổn định phân phối (PSI) so với tập huấn luyện; cảnh báo vận hành được kích hoạt khi PSI vượt 0,25 hoặc xuất hiện lệch lĩnh vực. Các bài đạt chuẩn đi qua đường ống hai tầng để tự động Chặn các ca AI và Người-Giả chắc chắn, Đăng các ca Người-Thật chắc chắn và chuyển vùng xám vào Hàng đợi kiểm duyệt ưu tiên kèm giải thích cho kiểm duyệt viên.

### Phụ lục B. Khảo sát tổng quan SOTA, khoảng trống nghiên cứu và so sánh hiệu năng

*Bảng PL.1. Đối chiếu bảy công trình nghiên cứu liên quan trực tiếp đến đề tài*

| Công trình | Dữ liệu và phạm vi | Phương pháp chính | Kết quả công bố | Khoảng trống còn tồn tại |
|---|---|---|---|---|
| Ott và cộng sự (2011, 2013) | Bộ OpSpam 1.600 đánh giá khách sạn | Đặc trưng n-gram, tâm lý ngôn ngữ và SVM | Độ chính xác khoảng 89,8 phần trăm khi tách khách sạn | Chưa xét lớp AI và chuyển lĩnh vực |
| Li và cộng sự (2014) | Bộ Deception 2.836 đánh giá đa miền | Mô hình chủ đề SAGE và đặc trưng tổng quát | Suy giảm mạnh khi chuyển sang lĩnh vực bác sĩ | Chưa khai thác biểu diễn ngữ nghĩa sâu từ LLM |
| Salminen và cộng sự (2022) | Bộ Fake Reviews 40.432 đánh giá sản phẩm | Tinh chỉnh RoBERTa phân loại AI và Người | Độ chính xác khoảng 96 phần trăm | Không phân tách lớp Người-Giả |
| Mohawesh và cộng sự (2024) | Bộ OpSpam và Deception | RoBERTa kết hợp mạng LSTM tăng cường | Điểm F1 đạt 94 đến 95 phần trăm trên OpSpam | Chia ngẫu nhiên 80/20 gây rò rỉ tên khách sạn |
| Geetha và cộng sự (2025) | Đánh giá trực tuyến trên sàn thương mại | Tinh chỉnh DeBERTa-v3 | Vượt chuẩn BERT và BiLSTM cổ điển | Chưa thiết lập trần FPR và vùng xám |
| Miah và cộng sự (2025) | Văn bản lừa dối đa nguồn | Tinh chỉnh mô hình ngôn ngữ lớn bằng LoRA | Cải thiện đáng kể năng lực tổng quát hóa | Chưa ghép tín hiệu tâm lý ngôn ngữ bất biến miền |
| Chen và cộng sự (2026) | Văn bản ngắn thuộc lớp AI | DeBERTa-v3 với hàm mất mát mạch lạc CoCoDet | Nâng độ chính xác nhận diện văn bản AI ngắn | Chỉ giải quyết tầng một, chưa tích hợp tầng hai |

Từ khảo sát trên, nghiên cứu xác định bốn khoảng trống kỹ thuật gồm rò rỉ tên thực thể khi chia ngẫu nhiên, phụ thuộc siêu dữ liệu độc quyền của sàn, thiếu đối chứng xáo trộn và cổng kiểm định rò rỉ khi làm giàu dữ liệu, và suy giảm nặng khi chuyển lĩnh vực; cùng ba khoảng trống ứng dụng gồm tách rời hai bài toán AI và Người-Giả, thiếu cơ chế khống chế trần FPR 10 phần trăm gắn với hàng đợi vùng xám, và thiếu vòng đời giám sát PSI khép kín.

![So sánh hiệu năng các họ mô hình SOTA hai tầng trên tập thẩm định](../hinh_so_sanh_sota_2_tang.png)

### Phụ lục C. Quy đổi KPI sang ngưỡng kỹ thuật, kiến trúc hệ thống và danh mục notebook kiểm chứng

*Bảng PL.2. Quy đổi KPI nghiệp vụ sang ngưỡng chấp nhận kỹ thuật của mô hình trên bộ kiểm chuẩn OpSpam*

| Mã | KPI nghiệp vụ tương ứng | Độ đo kỹ thuật mô hình | Ngưỡng chấp nhận kỹ thuật | Mốc baseline (seed 317) |
|---|---|---|---|---|
| KPI-01 | Chất lượng phân loại tổng thể ba lớp | Macro-F1 ba lớp toàn đường ống | Tối thiểu 0,85 (mục tiêu từ 0,88 trở lên) | 0,7401 |
| KPI-02 | Hạn chế bỏ sót bài Người-Giả lọt sàn | Độ phủ (Recall) lớp Người-Giả | Sàn bắt buộc 0,80 (mục tiêu từ 0,85 trở lên) | 0,8563 |
| KPI-03 | Khống chế tố oan khách hàng thật | Tỷ lệ tố oan (FPR) trên Người-Thật | Tối đa 10,0 phần trăm | 15,72 phần trăm |
| KPI-04 | Lọc chính xác lớp AI, tránh nhiễu tầng hai | F1 lớp AI và FPR tầng một trên người viết | F1 lớp AI từ 0,95 trở lên; FPR ngoài miền tối đa 1,0 phần trăm | 0,9338 và 0,31 phần trăm |

![Kiến trúc hệ thống bảy thành phần của giải pháp đề xuất](../../../06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png)

### Phụ lục D. Bằng chứng rà soát dữ liệu và chi tiết ba bước kiểm chứng nhanh

*Bảng PL.3. Kết quả kiểm chứng nhanh bước 1 và bước 2: lọc trùng, phân bố lớp và chia tập (seed 317)*

| Nguồn dữ liệu | Số dòng thô | Dòng trùng bị loại | Số dòng sau lọc | Phân bố lớp sau lọc | Chia tập (Huấn luyện / Thẩm định / Kiểm thử) |
|---|---|---|---|---|---|
| OpSpam v1.4 (S1a) | 1.600 | 4 (trùng chính xác) | 1.596 | 800 Người-Giả; 796 Người-Thật | 959 / 319 / 318 (tách chặt 12 / 4 / 4 khách sạn) |
| Deception (S1b) | 2.836 | 4 (trùng chính xác) | 2.832 | 1.636 Người-Giả; 1.200 Người-Thật | 1.701 / 566 / 565 (đo riêng đa lĩnh vực) |
| Fake Reviews (S2) | 40.432 | 60 (27 trùng + 33 gần trùng) | 40.372 | 20.157 AI; 20.215 Người | 28.259 / 6.057 / 6.056 (chia theo nhóm văn bản) |
| Ghép 3 lớp thẩm định | 6.376 (val S1a+S2) | Loại 3.033 dòng S2-OR | 3.343 | 3.024 AI; 160 Người-Giả; 159 Người-Thật | Dùng riêng cho đánh giá tổng ba lớp trên tập thẩm định |

*Bảng PL.4. Kết quả kiểm chứng nhanh bước 3: mô hình cơ sở hồi quy logistic thuần văn bản (seed 317)*

| Kịch bản kiểm chứng | Phạm vi đánh giá | Macro-F1 | Độ phủ lớp Người-Giả | FPR (tỷ lệ tố oan) | Nhận định khả thi |
|---|---|---|---|---|---|
| PA1 (Phẳng 3 lớp) | Tập đa lĩnh vực ngoài khách sạn | Suy giảm mạnh | Không ổn định | 65,0 đến 95,0 phần trăm | Không đạt: học vẹt đặc trưng miền S2/S1 |
| PA2 Tầng 1 cơ sở | Tập thẩm định S2 (6.057 bài) | 0,9348 | Không áp dụng (nhị phân AI/Người) | 5,21 phần trăm (S2); 0,31 phần trăm (OpSpam); 0,35 phần trăm (Deception) | Đạt: nhận nhầm trên người ngoài miền dưới 1 phần trăm |
| PA2 Tầng 2 cơ sở | OpSpam thẩm định (319 bài) | 0,8527 | 85,63 phần trăm | 15,09 phần trăm | Có tín hiệu tốt, cần nâng cấp mô hình để giảm FPR |
| PA2 Tầng 2 cơ sở | Deception thẩm định (566 bài) và chéo lĩnh vực | 0,7943 (Deception); 0,6789 (chéo miền) | 82,10 phần trăm | 21,34 phần trăm (Deception) | Khẳng định thách thức chuyển miền sang nhà hàng, bác sĩ |
| PA2 Ghép 2 tầng (ngưỡng 0,50) | Tập thẩm định 3 lớp (3.343 bài) | 0,7401 | 85,63 phần trăm | 15,72 phần trăm | Khả thi về dữ liệu; cần nâng cấp mô hình và tối ưu ngưỡng |

![So sánh phân bố độ dài văn bản giữa nguồn sản phẩm S2 và nguồn dịch vụ S1 trên tập huấn luyện](../../../06_Results/b3_eda/v1_opspam/eda_03_length_sources.png)

**Danh mục notebook kiểm chứng tái lập (chạy nhất quán với seed 317):**
- Chứng minh số liệu Phần 1 (kiểm kê dữ liệu thô, làm sạch, chia tập theo khách sạn, EDA và CLDL): 00_kiem_tra_du_lieu_tho.ipynb, 01_build_dataset.ipynb, 02_split_dataset.ipynb, 03_eda.ipynb và 04_cldl.ipynb.
- Chứng minh kiểm chứng nhanh Phần 4 (baseline hồi quy logistic tầng một, tầng hai và ghép ba lớp): ID_13_harness_baseline_t1.ipynb và ID_14_baseline_t2.ipynb.
