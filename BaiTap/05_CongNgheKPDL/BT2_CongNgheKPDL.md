# BÀI TẬP: CÔNG NGHỆ KHAI PHÁ DỮ LIỆU

| Mục thông tin | Chi tiết |
|:---|:---|
| Học phần | DS317 - Khai phá dữ liệu trong doanh nghiệp |
| Tên đề tài | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn) |
| Các thành viên | Huỳnh Văn Lên (24520948, 24520948@gm.uit.edu.vn)<br>Trần Duy Khánh (24520798, 24520798@gm.uit.edu.vn)<br>Vũ Đình Hải (24520444, 24520444@gm.uit.edu.vn)<br>Ngô Bảo Lâm (24520931, 24520931@gm.uit.edu.vn) |
| Mã nguồn minh chứng | `monitoring.py`, `giam_sat_va_che_do_loi.py`, `test_monitoring.py` |
| Ngày thực hiện | 13/12/2026 |

## 1. Phân loại phương thức học của các thuật toán áp dụng trong đồ án

Bài toán phân loại đánh giá trực tuyến ba lớp gồm bài do trí tuệ nhân tạo tạo sinh (AI), bài do con người viết giả (Người-Giả) và bài do con người viết thật (Người-Thật) được tổ chức theo kiến trúc phân cấp hai tầng thuần văn bản. Tầng thứ nhất tách biệt văn bản do AI tạo sinh khỏi văn bản do con người viết; tầng thứ hai tiếp nhận các bài không bị tầng một gắn nhãn AI để phân định giữa Người-Giả và Người-Thật. Để đảm bảo so sánh công bằng từ mô hình cơ sở nhẹ trên CPU đến mô hình ngôn ngữ lớn trên GPU, đồng thời kiểm chứng có hệ thống nhánh làm giàu đặc trưng, đồ án kết hợp năm phương thức học khác nhau. Toàn bộ danh mục thuật toán, phương thức học tương ứng và vai trò trong hệ thống được tổng hợp trong Bảng 1.

| Phương thức học | Thuật toán áp dụng | Tầng / Nhánh sử dụng | Vai trò kỹ thuật trong đồ án |
|:---|:---|:---|:---|
| Học có giám sát cổ điển | Hồi quy Logistic, Máy véctơ hỗ trợ tuyến tính có hiệu chuẩn xác suất (Calibrated LinearSVC), LightGBM, HistGBDT | Tầng 1 và Tầng 2 | Xây dựng mốc cơ sở trên đặc trưng TF-IDF và đặc trưng văn phong; phục vụ đối chứng làm giàu dữ liệu và vận hành chế độ demo nhẹ trên CPU dưới 3 phút |
| Học có giám sát mạng nơ-ron sâu | Mạng Perceptron đa tầng (MLP), Mạng tích chập văn bản (TextCNN) | Tầng 1 và Tầng 2 | Đánh giá khả năng học biểu diễn phi tuyến từ văn bản và véctơ giảm chiều SVD so với nhóm học máy cổ điển |
| Học chuyển giao trên kiến trúc Transformer | DeBERTa-v3-base (với hàm mất mát Cross-Entropy và CoCoDet) | Tầng 1 (chính) và Tầng 2 (đối chứng) | Bộ phân loại chính ở Tầng 1 nhằm nhận diện văn bản AI ngắn và dài với độ chính xác cao và tỷ lệ nhận nhầm người viết ngoài miền dưới 1 phần trăm |
| Học chuyển giao mô hình ngôn ngữ lớn kèm hợp nhất có cổng | Qwen2.5-3B tinh chỉnh thích nghi tham số thấp (QLoRA) kết hợp nhánh 12 đặc trưng tâm lý ngôn ngữ có cổng và hàm mất mát Focal bất đối xứng | Tầng 2 (chính) | Bộ phân loại chính ở Tầng 2 giúp cân bằng giữa ngữ nghĩa sâu của mô hình ngôn ngữ lớn và tín hiệu tâm lý ngôn ngữ bất biến miền, cắt giảm tỷ lệ tố oan khi chuyển lĩnh vực |
| Học không giám sát | Gom cụm K-Means, Mô hình hỗn hợp Gauss (GMM), Rừng cô lập (Isolation Forest), Hệ số ngoại lai cục bộ (LOF) | Nhánh làm giàu đặc trưng | Tạo đặc trưng cấu trúc cụm và điểm ngoại lai hoàn toàn khớp trên tập huấn luyện nhằm kiểm chứng giả thuyết làm giàu dữ liệu qua bốn cổng kiểm định |
| Suy luận không cần huấn luyện bổ sung (Zero-shot) | Đo độ hỗn loạn ngôn ngữ (Perplexity) bằng GPT-2 | Tầng 1 (đối chứng) | Làm mốc tham chiếu không giám sát cho bài toán phát hiện văn bản AI dựa trên xác suất sinh từ |

*Bảng 1. Phân loại phương thức học và vai trò của các thuật toán áp dụng trong đồ án*

Sự phân tầng phương thức học ở Bảng 1 giúp đồ án giải quyết hai mục tiêu song song. Thứ nhất, việc đối chiếu xuyên suốt từ học máy cổ điển, mạng nơ-ron sâu đến Transformer và mô hình ngôn ngữ lớn chứng minh mức cải thiện thực chất của hệ thống cuối cùng thay vì chỉ báo cáo một mô hình đơn lẻ. Thứ hai, các thuật toán học không giám sát chỉ được phép đưa vào đường ống khi vượt qua bốn cổng kiểm định chống rò rỉ và cải thiện có ý nghĩa thống kê, tránh làm suy giảm năng lực tổng quát hóa của mô hình mạnh.

## 2. Hệ thống độ đo đánh giá mô hình trí tuệ nhân tạo

Để đánh giá toàn diện mô hình phân loại đánh giá gian lận từ chất lượng dự đoán, độ tin cậy xác suất đến tính ổn định khi vận hành trên dữ liệu mới, đồ án hệ thống hóa 14 độ đo chuẩn thuộc ba nhóm chính: nhóm đánh giá hiệu năng phân loại và rủi ro sai sót, nhóm đánh giá khả năng xếp hạng cùng độ hiệu chuẩn xác suất, và nhóm giám sát độ trôi phân phối dữ liệu. Tên gọi, công thức toán học và công dụng của từng độ đo được liệt kê chi tiết trong Bảng 2.

| Nhóm độ đo | Tên độ đo | Công thức toán học | Công dụng thực tiễn |
|:---|:---|:---|:---|
| Phân loại | Độ chính xác tổng thể (Accuracy) | (TP + TN) / (TP + TN + FP + FN) | Đo tỷ lệ dự đoán đúng trên toàn tập mẫu; dễ gây ảo giác cao khi dữ liệu mất cân bằng lớp mạnh |
| Phân loại | Độ chuẩn xác (Precision) | TP / (TP + FP) | Đo tỷ lệ bài bị gắn cờ gian lận thực sự là gian lận; phản ánh độ sạch của cảnh báo gửi cho kiểm duyệt viên |
| Phân loại | Độ phủ (Recall) | TP / (TP + FN) | Đo tỷ lệ bài gian lận thực sự bị hệ thống bắt được; phản ánh khả năng hạn chế bỏ sót bài giả lọt lên sàn |
| Phân loại | Điểm F1 theo lớp (F1-score) | 2 · Precision · Recall / (Precision + Recall) | Trung bình điều hòa cân bằng giữa độ chuẩn xác và độ phủ cho từng lớp riêng biệt |
| Phân loại | Macro-F1 | (1 / C) · Σ F1_c (với c = 1 đến C) | Trung bình không trọng số của F1 trên C lớp, bảo đảm mọi lớp (kể cả lớp thiểu số) có trọng số đánh giá ngang nhau |
| Phân loại | Tỷ lệ tố oan (FPR) | FP / (FP + TN) | Đo tỷ lệ bài Người-Thật bị xếp nhầm thành Người-Giả hoặc AI; chỉ số kiểm soát rủi ro tổn hại trực tiếp đến khách hàng thật |
| Phân loại | Độ chính xác cân bằng (Balanced Accuracy) | (1 / 2) · (TPR + TNR) | Trung bình độ nhạy và độ đặc hiệu, giữ ổn định khi tỷ lệ hai lớp chênh lệch lớn |
| Phân loại | Hệ số tương quan Matthews (MCC) | (TP·TN - FP·FN) / √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)] | Đánh giá đồng thời cả bốn ô của ma trận nhầm lẫn trong đoạn [-1; 1], không bị thiên lệch theo lớp đa số |
| Phân loại | Hệ số Cohen's Kappa (κ) | (p_o - p_e) / (1 - p_e) | Đo mức độ đồng thuận giữa dự đoán và nhãn thật sau khi đã trừ phần trùng khớp ngẫu nhiên |
| Xếp hạng & Hiệu chuẩn | Diện tích đường cong ROC (ROC-AUC) | ∫ TPR(t) dFPR(t) | Đo năng lực tách biệt xác suất giữa hai lớp trên mọi ngưỡng cắt mà không phụ thuộc một ngưỡng cố định |
| Xếp hạng & Hiệu chuẩn | Diện tích đường cong PR (PR-AUC) | ∫ Precision(r) dRecall(r) | Nhạy hơn ROC-AUC khi lớp gian lận chiếm tỷ trọng nhỏ (5 đến 15 phần trăm) trong môi trường vận hành thực tế |
| Xếp hạng & Hiệu chuẩn | Điểm Brier (Brier Score) | (1 / N) · Σ (p_i - y_i)^2 | Đo sai số bình phương trung bình của xác suất dự đoán, phản ánh đồng thời độ tách biệt và độ hiệu chuẩn |
| Xếp hạng & Hiệu chuẩn | Sai số hiệu chuẩn kỳ vọng (ECE) | Σ (|B_m| / N) · |acc(B_m) - conf(B_m)| | Đo độ chênh lệch giữa xác suất mô hình tự tin và tần suất đúng thực tế; quyết định độ tin cậy của vùng xám kiểm duyệt |
| Giám sát trôi | Chỉ số ổn định phân phối (PSI) | Σ (q_k - p_k) · ln(q_k / p_k) | Đo mức độ dịch chuyển phân phối đặc trưng hoặc điểm dự đoán giữa tập hiện tại (q) và tập tham chiếu (p); ngưỡng vàng 0,10 và đỏ 0,25 |

*Bảng 2. Danh mục 14 độ đo đánh giá mô hình phân loại, hiệu chuẩn xác suất và giám sát độ trôi phân phối*

Bên cạnh PSI trong nhóm giám sát trôi, hệ thống còn sử dụng bổ trợ hai thước đo thống kê là phân kỳ Jensen-Shannon (JSD, nằm trong đoạn từ 0 đến 1 và mang tính đối xứng) cùng kiểm định Kolmogorov-Smirnov (KS-test, đo khoảng cách cực đại giữa hai hàm phân phối tích lũy thực nghiệm kèm giá trị p) để xác nhận mức độ thay đổi phân phối xác suất đầu ra giữa tập tham chiếu và lô vận hành mới.

## 3. Lựa chọn độ đo đánh giá dự kiến dựa trên mục tiêu đề tài

Việc lựa chọn bộ độ đo chính không thể thực hiện cảm tính mà phải bám sát cấu trúc dữ liệu và chi phí sai sót nghiệp vụ của bài toán. Trên tập thẩm định ba lớp hợp nhất (3.343 mẫu sau khi loại nhóm người viết không có nhãn thật giả từ nguồn sản phẩm), lớp AI chiếm tới 90,46 phần trăm (3.024 mẫu), trong khi lớp Người-Giả và Người-Thật mỗi lớp chỉ chiếm khoảng 4,77 phần trăm (160 và 159 mẫu). Thực nghiệm cơ sở cho thấy nếu dùng Độ chính xác tổng thể hay ROC-AUC làm thước đo chọn mô hình, một mô hình cơ sở vẫn đạt Accuracy 91,47 phần trăm và ROC-AUC 0,9936 ngay cả khi điểm F1 của lớp Người-Thật chỉ đạt 0,5458 và tỷ lệ tố oan lên tới 15,72 phần trăm. Nguyên nhân là hàng trăm bài AI bị tầng một bỏ sót rơi xuống tầng hai đã áp đảo hoàn toàn quy mô mẫu người viết.

Từ đặc thù đó, nhóm thiết lập bộ bốn chỉ số chấp nhận kỹ thuật (KPI-01 đến KPI-04) đăng ký trước khi tối ưu mô hình và chọn ngưỡng quyết định. Các độ đo được ánh xạ trực tiếp từ mục tiêu nghiệp vụ như tổng hợp trong Bảng 3.

| Mã KPI | Độ đo chính được chọn | Ngưỡng chấp nhận mục tiêu | Mốc cơ sở (Seed 317) | Cơ sở lựa chọn theo mục tiêu đề tài |
|:---|:---|:---|:---|:---|
| KPI-01 | Macro-F1 ba lớp toàn đường ống | Tối thiểu 0,85 (mục tiêu từ 0,88 trở lên) | 0,7401 | Trao trọng số ngang nhau cho cả ba lớp AI, Người-Giả và Người-Thật; triệt tiêu ảo giác điểm cao do lớp AI chiếm 90,46 phần trăm |
| KPI-02 | Độ phủ (Recall) lớp Người-Giả | Sàn bắt buộc từ 80 phần trăm (mục tiêu từ 85 phần trăm) | 85,63 phần trăm | Khống chế tỷ lệ bài đánh giá giả do người viết bị bỏ sót đăng lên sàn không vượt quá 20 phần trăm |
| KPI-03 | Tỷ lệ tố oan (FPR) trên Người-Thật | Tối đa 10,0 phần trăm | 15,72 phần trăm | Bảo vệ trực tiếp trải nghiệm khách hàng thật vì chặn nhầm khách thật gây khiếu nại và mất người dùng ngay lập tức |
| KPI-04 | F1 lớp AI (trên nguồn sản phẩm) và FPR tầng một ngoài miền | F1 lớp AI từ 0,95 trở lên; FPR ngoài miền tối đa 1,0 phần trăm | 0,9338 và 0,31 phần trăm | Giảm tối đa số bài AI lọt xuống tầng hai gây nhiễu phân loại, đồng thời ngăn tầng một gán nhầm bài người viết ở miền dịch vụ thành AI |

*Bảng 3. Bộ bốn chỉ số đánh giá kỹ thuật được lựa chọn theo mục tiêu nghiệp vụ của đề tài*

Ngoài bốn chỉ số chính ở Bảng 3, mọi quyết định chọn mô hình vượt trội đều đi kèm ba yêu cầu bổ trợ: báo cáo điểm ECE (mục tiêu không vượt quá 0,05) để bảo đảm xác suất đầu ra đủ tin cậy cho hàng đợi vùng xám rộng ±0,05 quanh ngưỡng; tính trung bình và độ lệch chuẩn trên năm hạt giống ngẫu nhiên (từ 2026 đến 2030); và kiểm định ý nghĩa thống kê bằng bootstrap phân tầng theo cặp (2.000 lần lặp, hạt giống 317) yêu cầu cận dưới khoảng tin cậy 95 phần trăm của mức cải thiện phải lớn hơn 0.

## 4. Kịch bản thực nghiệm và kế hoạch giám sát mô hình

### 4.1. Kịch bản thực nghiệm có kiểm soát

Kịch bản thực nghiệm được thiết kế theo bốn nguyên tắc kiểm soát chặt chẽ để loại trừ rò rỉ dữ liệu và bảo đảm khả năng tái lập. Thứ nhất, toàn bộ bài toán chỉ sử dụng văn bản thuần sau bước chuẩn hóa đồng nhất khoảng trắng, mã hóa UTF-8 và giải mã thực thể HTML; các cột siêu dữ liệu có nguy cơ lộ nguồn hoặc lộ nhãn (như tên khách sạn, kiểu người viết, danh mục, cực tính gốc) bị chặn hoàn toàn khỏi đầu vào mô hình. Thứ hai, trên tập đánh giá khách sạn OpSpam, nhóm áp dụng chia tập theo thực thể khách sạn (12 khách sạn huấn luyện, 4 khách sạn thẩm định và 4 khách sạn kiểm thử) để không có khách sạn nào xuất hiện ở hai tập; tập đa lĩnh vực Deception được đo độc lập nhằm đánh giá trung thực mức suy giảm khi chuyển sang nhà hàng và bác sĩ.

Thứ ba, quy trình đi theo trình tự chuẩn: thiết lập mốc cơ sở thuần văn bản, so sánh mô hình phẳng ba lớp với kiến trúc phân cấp hai tầng, đối chiếu sáu họ mô hình trên bốn ngữ cảnh làm giàu dữ liệu, hiệu chỉnh nhiệt độ xác suất ngoài mẫu và quét lưới cặp ngưỡng tầng một và tầng hai thỏa mãn trần FPR tối đa 10 phần trăm. Thứ tư, toàn bộ khâu lựa chọn mô hình, siêu tham số và ngưỡng cắt chỉ được thực hiện trên tập huấn luyện và tập thẩm định; tập kiểm thử được niêm phong bằng mã băm SHA-256 và chỉ mở duy nhất một lần cho hệ thống cuối cùng đã chốt (DeBERTa-v3-base kết hợp Qwen2.5-3B có cổng và hiệu chuẩn xác suất).

### 4.2. Kế hoạch giám sát mô hình theo ba trục đo hợp lệ

Do các nguồn dữ liệu đánh giá dịch vụ không có dấu thời gian đăng tải từng bài, kế hoạch giám sát thay thế trục thời gian giả bằng ba trục đo hợp lệ gồm: theo dõi qua 10 lô giả lập liên tiếp theo mã định danh bài viết, theo dõi riêng từng khách sạn chưa từng gặp trên tập thẩm định (Hilton, James, Monaco, Sofitel) và theo dõi theo từng lĩnh vực (khách sạn, nhà hàng, bác sĩ). Sáu chỉ số giám sát vận hành từ M-01 đến M-06 kèm ngưỡng cảnh báo và hành động phản ứng được quy định trong Bảng 4.

| Mã | Chỉ số giám sát | Ngưỡng cảnh báo | Tần suất / Trục đo | Hành động khắc phục |
|:---|:---|:---|:---|:---|
| M-01 | PSI, JSD và KS của bảy đặc trưng văn bản và văn phong (số từ, độ dài ký tự, độ dài từ trung bình, tỷ lệ chữ số, tỷ lệ chữ in hoa, đại từ ngôi thứ nhất, dấu chấm than) | Vàng từ 0,10 đến dưới 0,25; Đỏ từ 0,25 trở lên | Mỗi lô giả lập, mỗi khách sạn và mỗi lĩnh vực | Kiểm tra nguyên tắc tránh báo động giả cục bộ; nếu đỏ từ 3 lô liên tiếp hoặc điểm chất lượng dữ liệu dưới 0,95 thì điều tra nguồn và chuẩn bị huấn luyện lại |
| M-02 | PSI, JSD và KS của phân phối xác suất đầu ra tầng một và tầng hai (đo tách biệt theo từng nguồn) | Vàng từ 0,10 đến dưới 0,25; Đỏ từ 0,25 trở lên | Mỗi lô suy luận | Kiểm tra hàng đợi vùng xám, lấy mẫu hậu kiểm có nhãn tối thiểu 200 bài và kích hoạt đánh giá mô hình ứng viên |
| M-03 | Điểm chất lượng dữ liệu sáu khía cạnh trước suy luận | Cảnh báo dưới 0,95; Chặn lô dưới 0,85 | Trước khi chạy suy luận mỗi lô | Áp dụng bốn bước chuẩn hóa và khử trùng lặp, chặn lô lỗi cấu trúc và giữ chỉ số chống rò rỉ ổn định |
| M-04 | Tỷ lệ gắn cờ và kích thước hàng đợi vùng xám | Vượt quá 20,0 phần trăm tổng lô hoặc vượt tải nhân sự | Mỗi lô hằng ngày | Hiệu chỉnh độ rộng vùng xám quanh cặp ngưỡng quyết định để cân đối năng lực kiểm duyệt viên |
| M-05 | Macro-F1 ba lớp đo trên mẫu hậu kiểm có nhãn (tối thiểu 200 mẫu) | Giảm quá 5,0 điểm phần trăm hoặc tụt dưới 0,85 | Hằng tuần | Kích hoạt ngay quy trình đánh giá song song giữa mô hình đương nhiệm và mô hình ứng viên trong 14 ngày |
| M-06 | Tỷ lệ tố oan thực tế ghi nhận từ khiếu nại và mẫu hậu kiểm | Vượt quá 10,0 phần trăm | Hằng tuần | Nâng ngưỡng quyết định tầng hai hoặc mở rộng vùng xám cho các nhóm bài ngắn và bài lệch lĩnh vực |

*Bảng 4. Kế hoạch giám sát sáu nhóm chỉ số vận hành cho hệ thống phân loại hai tầng*

### 4.3. Danh mục sáu chế độ lỗi và khuyến nghị hành động khắc phục

Để đội ngũ vận hành không chỉ phát hiện bất thường mà còn biết chính xác nguyên nhân gốc và biện pháp xử lý tương ứng, nhóm xây dựng bảng ánh xạ sáu chế độ lỗi trọng yếu (từ FM-01 đến FM-06) dựa trên cả rủi ro lý thuyết lẫn các lỗi thực tế đã quan sát trong quá trình kiểm định mô hình. Chi tiết được tổng hợp tại Bảng 5.

| Mã lỗi | Tên chế độ lỗi | Dấu hiệu nhận biết thực nghiệm | Khuyến nghị hành động khắc phục |
|:---|:---|:---|:---|
| FM-01 | Rò rỉ thời gian | Dữ liệu dịch vụ không có ngày đăng từng bài (thu thập giai đoạn 2011 đến 2014); dễ làm sai lệch đánh giá nếu triển khai thực tế mà không khóa mốc thời gian | Tuyệt đối không tạo đặc trưng thời gian từ dữ liệu cũ; khi vận hành thực tế phải ghi nhận dấu thời gian nạp hệ thống và áp dụng chia tập theo trục thời gian |
| FM-02 | Thiếu dữ liệu và bất nhất định dạng nguồn | Nguồn dịch vụ thiếu cột xếp hạng sao, nguồn sản phẩm thiếu cực tính cảm xúc và có 41 phần trăm bài chứa khoảng trắng đôi; bài viết toàn chữ in hoa dễ gây dự đoán lệch | Bắt buộc đưa mọi đầu vào qua bộ tiền xử lý thuần văn bản và cổng chất lượng dữ liệu sáu khía cạnh; xem xét giới hạn ảnh hưởng của tỷ lệ chữ in hoa ở thế hệ mô hình kế tiếp |
| FM-03 | Trôi phân phối và mô hình sinh thế hệ mới | Nguồn AI huấn luyện thuộc thế hệ GPT-2 (2019), trong khi bài AI ngắn dưới 200 ký tự có xác suất lọt qua tầng một khoảng 1,1 đến 1,5 phần trăm; đặc trưng văn phong dịch chuyển với PSI từ 0,25 trở lên | Theo dõi PSI, JSD và KS từng lô cho bảy đặc trưng văn bản và phân phối xác suất đầu ra; bổ sung dữ liệu hậu kiểm từ mô hình ngôn ngữ mới trước khi huấn luyện lại |
| FM-04 | Nhãn nhiễu, mất cân bằng và lệch tỷ lệ nền | Dữ liệu huấn luyện OpSpam cân bằng 50/50 trong khi tỷ lệ gian lận thực tế chỉ khoảng 5 đến 15 phần trăm; tồn tại một số ca nhiễu nhãn cực tính gốc | Duy trì hiệu chuẩn nhiệt độ xác suất (ECE đạt 0,0319) và hàm mất mát bất đối xứng; ưu tiên theo dõi PR-AUC và điều chỉnh ngưỡng tầng hai khi tỷ lệ nền thay đổi |
| FM-05 | Lệch lĩnh vực và thực thể chưa từng gặp | Khi chuyển sang lĩnh vực bác sĩ, PSI của tỷ lệ đại từ ngôi thứ nhất lên tới 0,6153 và số từ lên 0,3688 kéo FPR lên 27,5 phần trăm; riêng khách sạn Sofitel có PSI tỷ lệ chữ số đạt 0,7836 | Tách giám sát PSI theo từng thực thể và từng lĩnh vực; mở rộng biên vùng xám lên 0,10 đến 0,15 cho miền mới giúp cắt giảm một nửa số lỗi chéo miền |
| FM-06 | Ngụy trang phong cách nhân viên | Nhóm bài giả do nhân viên viết có tỷ lệ bỏ sót lên tới 19,64 phần trăm, cao gấp 4,5 lần nhóm người viết thuê (4,38 phần trăm) do lồng ghép chi tiết vận hành thực tế | Giám sát riêng tỷ lệ bỏ sót trên lát cắt bài tiêu cực ngắn trong mẫu hậu kiểm; bổ sung tín hiệu xác thực giao dịch khi hệ thống được phép mở rộng ngoài ràng buộc thuần văn bản |

*Bảng 5. Danh mục sáu chế độ lỗi trọng yếu, dấu hiệu nhận biết và khuyến nghị hành động khắc phục*

Một nguyên tắc vận hành quan trọng cần nhấn mạnh khi xử lý các chế độ lỗi ở Bảng 5 là không vội vàng kích hoạt huấn luyện lại ngay khi thấy PSI của một đặc trưng đầu vào vượt 0,25 ở một lát cắt nhỏ. Khi sự gia tăng PSI chỉ xảy ra cục bộ do khác biệt tỷ trọng nguồn nạp (như lô 0 trộn lẫn nguồn dịch vụ dài hơn nguồn sản phẩm) hoặc do đặc thù văn phong của một thực thể đơn lẻ (như khách sạn Sofitel hay miền bác sĩ), hệ thống chỉ bật cảnh báo phân tầng màu vàng để điều tra và mở rộng hàng đợi vùng xám. Việc huấn luyện lại chỉ được kích hoạt khi phân phối xác suất dự đoán bị trôi kéo dài hoặc các chỉ số hậu kiểm có nhãn vi phạm ngưỡng KPI.

### 4.4. Kết quả kiểm chứng giám sát thực nghiệm và cơ chế huấn luyện lại

Để kiểm chứng độ nhạy của hệ thống giám sát trước khi triển khai, nhóm đã chạy đo đạc thực nghiệm PSI trên cặp tập huấn luyện và tập thẩm định cùng kịch bản đối chứng lệch miền. Kết quả tổng hợp theo các lát cắt chính được trình bày trong Bảng 6.

| Cặp so sánh tham chiếu và hiện tại | Số mẫu tham chiếu | Số mẫu hiện tại | PSI số từ | PSI độ dài ký tự | PSI đại từ ngôi 1 | PSI cực đại | Trạng thái cổng |
|:---|---:|---:|---:|---:|---:|---:|:---|
| Tập chính toàn bộ (Dataset 1) | 29.218 | 6.376 | 0,0020 | 0,0029 | 0,0004 | 0,0029 | Xanh (rất ổn định) |
| Riêng nguồn khách sạn OpSpam (12 sang 4 khách sạn) | 959 | 319 | 0,0372 | 0,0496 | 0,0220 | 0,0496 | Xanh (ổn định) |
| Riêng nguồn sản phẩm Salminen | 28.259 | 6.057 | 0,0019 | 0,0025 | 0,0005 | 0,0025 | Xanh (ổn định) |
| Tập đa lĩnh vực Deception toàn bộ | 1.701 | 566 | 0,0078 | 0,0094 | 0,0060 | 0,0264 | Xanh (ổn định) |
| Đối chứng chéo miền (Khách sạn sang Nhà hàng và Bác sĩ) | 959 | 191 | 0,3106 | 0,2327 | 0,3275 | 0,3275 | Vàng (lệch lĩnh vực) |

*Bảng 6. Kết quả kiểm chứng chỉ số ổn định phân phối (PSI) trên tập thẩm định và đối chứng chéo miền*

Số liệu ở Bảng 6 khẳng định phân phối giữa tập huấn luyện và tập thẩm định trong cùng nguồn cực kỳ ổn định (PSI cực đại đều dưới 0,05), trong khi kịch bản chuyển sang nhà hàng và bác sĩ lập tức đẩy PSI vượt ngưỡng 0,25. Diễn biến PSI chi tiết qua 10 lô giả lập, bốn khách sạn chưa gặp và ba lĩnh vực được minh họa trực quan trong Hình 1.

![Hình 1. Diễn biến chỉ số PSI qua 10 lô giả lập, bốn khách sạn chưa gặp và ba lĩnh vực](hinh/psi_theo_lo_va_khach_san.png)

Bên cạnh giám sát đầu vào, hệ thống kiểm chứng khả năng bắt lỗi ở phân phối xác suất đầu ra tầng hai. Trên toàn bộ tập thẩm định OpSpam (PSI bằng 0,0929) và Deception (PSI bằng 0,0141), phân phối xác suất hoàn toàn nằm trong vùng xanh. Tuy nhiên, khi chạy kịch bản mô phỏng trôi thực tế bằng các đánh giá ngắn viết toàn chữ in hoa, chỉ số PSI của xác suất tầng hai lập tức tăng vọt lên 1,0368 trên OpSpam và 0,7181 trên Deception (giá trị p của kiểm định KS nhỏ hơn 10^-8), kích hoạt chính xác báo động đỏ. Hình 2 thể hiện sự chồng lớp phân phối xác suất và mức cảnh báo PSI tương ứng theo từng thực thể, lĩnh vực và kịch bản mô phỏng trôi.

![Hình 2. So khớp phân phối xác suất tầng hai và chỉ số PSI theo thực thể, lĩnh vực và kịch bản mô phỏng trôi](hinh/phan_phoi_xac_suat_va_canh_bao.png)

Dựa trên các ngưỡng cảnh báo đã kiểm chứng ở Hình 1 và Hình 2, cơ chế huấn luyện lại mô hình được tổ chức theo ba tầng vận hành khép kín. Ở tầng định kỳ, mô hình được cập nhật theo chu kỳ 30 ngày trên cửa sổ dữ liệu hậu kiểm mới kèm chạy lại bước hiệu chuẩn xác suất ngoài mẫu để duy trì trần FPR tối đa 10 phần trăm. Ở tầng kích hoạt theo sự kiện, quy trình huấn luyện lại được khởi động ngay khi PSI xác suất đầu ra đạt từ 0,25 trở lên, hoặc có từ hai đặc trưng văn bản vượt ngưỡng đỏ trong ba lô liên tiếp, hoặc Macro-F1 hậu kiểm giảm quá 5 điểm phần trăm, hoặc FPR thực tế vượt 10 phần trăm. Cuối cùng, ở tầng kiểm định thay thế (Champion và Challenger), mọi phiên bản ứng viên đều phải chạy song song tối thiểu 14 ngày với mô hình đương nhiệm và chỉ được phép thay thế khi kiểm định bootstrap phân tầng cho thấy mức cải thiện Macro-F1 có ý nghĩa thống kê dương đồng thời thỏa mãn trọn vẹn các ràng buộc FPR không quá 10 phần trăm, Recall lớp Người-Giả từ 80 phần trăm trở lên và ECE không quá 0,05.
