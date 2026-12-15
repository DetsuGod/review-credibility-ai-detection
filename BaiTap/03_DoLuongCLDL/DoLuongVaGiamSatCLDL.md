# BÀI TẬP: ĐO LƯỜNG VÀ GIÁM SÁT ĐỘ ĐO CHẤT LƯỢNG DỮ LIỆU

| Thông tin | Nội dung |
|:---|:---|
| Học phần | DS317 - Khai phá dữ liệu trong doanh nghiệp |
| Tên đề tài | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Nhóm thực hiện | Nhóm 4 (Huỳnh Châu Kiệt, Huỳnh Văn Lên, Trần Duy Khánh, Vũ Đình Hải, Ngô Bảo Lâm) |
| Nội dung thực hiện | Cài đặt đo lường 6 khía cạnh chất lượng dữ liệu ở mức hạt, tổng hợp theo phiên bản và giám sát theo lô |
| Mã nguồn cài đặt | `ma_nguon/DoLuongVaGiamSatCLDL.ipynb` (gộp `dq.py`, `03_cldl.py` và `test_quality.py`) |
| Dữ liệu và kết quả | Bảng tổng hợp điểm chất lượng theo phiên bản, theo lô và biểu đồ của Dataset 1, Dataset 2 |
| Phạm vi dữ liệu | Đo sáu khía cạnh trên toàn bộ dữ liệu gốc trước khi chia tập. Phép đo cần huấn luyện mô hình chỉ dùng tập huấn luyện có kiểm tra mã băm SHA-256. Không mở tập kiểm tra |

## 1. Phạm vi dữ liệu và quy ước ký hiệu

Báo cáo dùng hai tập dữ liệu. Dataset 1 là tập dữ liệu hợp nhất chính, kết hợp nguồn đánh giá khách sạn OpSpam v1.4 của Ott và cộng sự (2011, 2013) với tập đánh giá thương mại điện tử của Salminen và cộng sự (2022). Dataset 2 là tập dữ liệu kiểm chứng đa lĩnh vực Deception của Li và cộng sự (2014) bao gồm ba lĩnh vực khách sạn, nhà hàng và bác sĩ. Tập này được đo lường độc lập và không gộp chung với Dataset 1.

Về trạng thái dữ liệu trong quá trình đánh giá chất lượng, Bản thô (Trước xử lý) là dữ liệu đọc trực tiếp từ nguồn gốc và ánh xạ về lược đồ chung nhưng chưa chuẩn hóa văn bản và chưa khử trùng lặp, gồm 42.032 dòng ở Dataset 1 và 2.836 dòng ở Dataset 2. Bản đã làm sạch (Sau xử lý) là dữ liệu đã đi qua ba bước can thiệp đầu tiên gồm chuẩn hóa văn bản cùng danh mục, khử trùng lặp chính xác và khử gần trùng lặp. Ngoài ra, trên Dataset 1 còn có bước can thiệp thứ tư là điền khuyết thuộc tính cực tính cảm xúc để đánh giá tác động lên tính đầy đủ. Sáu khía cạnh được đo trên toàn bộ dữ liệu gốc trước khi chia tập, vì đây là chất lượng của chính nguồn dữ liệu. Riêng các phép đo cần huấn luyện mô hình, gồm quy tắc Q-25 và phép so sánh cách điền khuyết ở Bảng 6, chỉ dùng tập huấn luyện đã xác thực mã băm SHA-256. Chương trình không mở tập kiểm tra ở bất kỳ bước nào.

Hai tập dữ liệu được ánh xạ về một lược đồ chung để dùng chung bộ quy tắc đo lường. Từ điển dữ liệu ở Bảng 1 mô tả các cột chính của lược đồ này, gồm kiểu dữ liệu, ý nghĩa, miền giá trị, nguồn có cột, vai trò của cột đối với mô hình và các quy tắc ở Bảng 2 áp lên cột đó. Cột vai trò cho biết cột nào là đầu vào của mô hình, cột nào là nhãn và cột nào bị cấm đưa vào mô hình vì có thể làm lộ nguồn hoặc lộ nhãn. Để tiện đối chiếu với bài tập Xác định bài toán, Dataset 1 tương ứng OpSpam (S1a) ghép với Fake Reviews của Salminen (S2), còn Dataset 2 tương ứng Deception (S1b).

| Cột | Kiểu | Ý nghĩa | Miền giá trị | Nguồn có cột | Vai trò đối với mô hình | Quy tắc áp dụng |
|:---|:---|:---|:---|:---|:---|:---|
| review_id | Chuỗi | Mã định danh từng bài đánh giá | Khóa duy nhất, không rỗng | Mọi nguồn | Kỹ thuật | Q-07 |
| source | Chuỗi | Nguồn gốc của bài đánh giá | OpSpam, Deception hoặc Salminen | Mọi nguồn | Cấm (lộ nguồn) | Q-11, Q-20 |
| domain | Chuỗi | Lĩnh vực của bài đánh giá | Khách sạn, sản phẩm, nhà hàng, bác sĩ | Mọi nguồn | Cấm (lộ nguồn) | Q-03 |
| text | Chuỗi | Nội dung văn bản của bài đánh giá | UTF-8 sạch, tối thiểu 3 từ, OpSpam tối thiểu 150 ký tự | Mọi nguồn | Đầu vào duy nhất | Q-01, Q-05, Q-06, Q-12 đến Q-15, Q-21, Q-22 |
| rating | Số nguyên | Số sao đánh giá | Số nguyên từ 1 đến 5 | Salminen | Cấm (lộ nguồn) | Q-04, Q-10, Q-17 |
| category_raw | Chuỗi | Danh mục sản phẩm trên Amazon | 10 danh mục chung | Salminen | Cấm (lộ nguồn) | Q-04, Q-18 |
| entity | Chuỗi | Tên khách sạn hoặc danh mục sản phẩm | 20 khách sạn (OpSpam) hoặc danh mục (Salminen) | OpSpam, Salminen, một phần Deception | Cấm (lộ nguồn) | Q-03, Q-23 |
| polarity | Chuỗi | Cực tính cảm xúc | pos hoặc neg | OpSpam, Deception (Salminen điền ở Bước 4) | Chỉ dùng phân tích | Q-03, Q-04, Q-19, Q-23 |
| writer_type | Chuỗi | Kiểu người viết suy ra từ nhãn gốc | turker, employee, customer hoặc gpt2 | Mọi nguồn | Cấm (lộ nhãn, Q-19) | Q-03, Q-04, Q-19, Q-24 |
| ott_fold | Số nguyên | Thư mục fold1 đến fold5 có sẵn trong bản phát hành OpSpam, mỗi fold 4 khách sạn, dùng để chia tập theo khách sạn | Số nguyên từ 1 đến 5 | OpSpam, một phần Deception | Kỹ thuật | Q-03 |
| label_raw | Chuỗi | Nhãn gốc của nguồn | truthful, deceptive (OpSpam, Deception) hoặc OR, CG (Salminen) | Mọi nguồn | Nhãn | Q-02, Q-11, Q-24 |
| y_t1 | Chuỗi | Nhãn tầng một | AI hoặc Người | Dataset 1 | Nhãn | Q-08, Q-16, Q-25 |
| y_t2 | Chuỗi | Nhãn tầng hai | Thật hoặc Giả | OpSpam, Deception | Nhãn | Q-08, Q-16, Q-25 |

*Bảng 1. Từ điển dữ liệu của lược đồ chung dùng cho hai tập dữ liệu*

## 2. Thiết kế bộ quy tắc đo lường chất lượng dữ liệu

Đơn vị đo lường cơ sở ở mức hạt dữ liệu là một bài đánh giá, tương ứng với một dòng trong bảng dữ liệu hợp nhất. Với mỗi quy tắc trong sáu khía cạnh chất lượng dữ liệu, hệ thống gán một điểm số trong đoạn từ 0 đến 1 cho từng dòng. Những dòng mà quy tắc không có ý nghĩa áp dụng sẽ nhận giá trị khuyết, chẳng hạn các quy tắc về điểm xếp hạng sao chỉ áp dụng cho nguồn thương mại điện tử của Dataset 1 và không áp dụng cho nguồn OpSpam hay Dataset 2. Điểm chất lượng ở mức bảng, mức nguồn, mức phiên bản hoặc mức lô được tổng hợp bằng trung bình cộng trên tất cả các dòng có áp dụng.

Hệ thống thiết kế tổng cộng 25 quy tắc từ Q-01 đến Q-25 dùng chung cho cả hai tập dữ liệu. Mỗi quy tắc được gắn ngưỡng đạt chuẩn, mức độ nghiêm trọng (chặn, cảnh báo, thông tin) và hành động xử lý tương ứng khi xảy ra vi phạm. Riêng Q-07 và Q-08 dùng ngưỡng là số dòng vi phạm phải bằng 0. Toàn bộ 25 quy tắc được tổng hợp trong Bảng 2.

| Khía cạnh | Mã | Tiêu chí kiểm tra | Ngưỡng | Mức độ | Hành động |
|:---|:---|:---|:---:|:---:|:---|
| Tính đầy đủ | Q-01 | Nội dung văn bản không rỗng sau khi cắt khoảng trắng đầu cuối | = 1,0 | Chặn | Loại bỏ dòng |
| | Q-02 | Nhãn gốc của bài đánh giá không bị khuyết | = 1,0 | Chặn | Dừng cả tập |
| | Q-03 | Đủ các cột bắt buộc của nguồn OpSpam hoặc Deception | ≥ 0,99 | Cảnh báo | Ghi báo cáo |
| | Q-04 | Đủ các cột bắt buộc của nguồn Salminen, gồm cả cực tính cảm xúc | ≥ 0,99 | Cảnh báo | Ghi báo cáo |
| Tính duy nhất | Q-05 | Không trùng lặp chính xác sau chuẩn hóa văn bản | ≥ 0,99 | Thông tin | Gắn cờ trùng |
| | Q-06 | Không gần trùng lặp (MinHash 5 từ, độ tương đồng Jaccard ≥ 0,9) | ≥ 0,99 | Thông tin | Gắn cờ trùng |
| | Q-07 | Không trùng lặp giữa tập huấn luyện, thẩm định và kiểm tra | = 0 | Chặn | Điều tra |
| | Q-08 | Không tồn tại hai dòng trùng nội dung nhưng mâu thuẫn nhãn | = 0 | Chặn | Bỏ cả nhóm |
| Tính kịp thời | Q-09 | Độ kịp thời của bài đánh giá người viết theo năm thu thập | ≥ 0,5 | Cảnh báo | Ghi hạn chế |
| | Q-20 | Độ kịp thời của nguồn sinh lớp AI (GPT-2 công bố tháng 02/2019) | ≥ 0,5 | Cảnh báo | Ghi hạn chế |
| Tính hợp lệ | Q-10 | Điểm xếp hạng sao thuộc tập số từ 1 đến 5 (nguồn Salminen) | = 1,0 | Chặn | Loại bỏ dòng |
| | Q-11 | Nhãn gốc hợp lệ theo tập nhãn quy định của từng nguồn | = 1,0 | Chặn | Loại bỏ dòng |
| | Q-12 | Mã hóa UTF-8 sạch, không chứa ký tự lỗi hoặc ký tự điều khiển | = 1,0 | Chặn | Loại bỏ dòng |
| | Q-13 | Không còn thực thể HTML chưa giải mã | ≥ 0,999 | Cảnh báo | Chuẩn hóa |
| | Q-14 | Độ dài văn bản đạt tối thiểu 3 từ | ≥ 0,99 | Cảnh báo | Ghi báo cáo |
| | Q-15 | Không chứa khoảng trắng đôi, xuống dòng thừa hoặc dấu nháy cong | ≥ 0,99 | Cảnh báo | Chuẩn hóa |
| | Q-21 | Bài đánh giá nguồn OpSpam dài tối thiểu 150 ký tự theo tiêu chí gốc | = 1,0 | Cảnh báo | Ghi báo cáo |
| | Q-22 | Không chứa ký tự lạ nằm ngoài bảng ASCII in được | ≥ 0,999 | Thông tin | Chuẩn hóa |
| Tính chính xác | Q-16 | Nhãn phân loại khớp hoàn toàn với đặc tả ánh xạ từ nhãn gốc | = 1,0 | Chặn | Dừng cả tập |
| | Q-19 | Kiểm soát rò rỉ nhãn từ siêu dữ liệu (chỉ số chống rò rỉ ≥ 0,40) | ≥ 0,40 | Chặn | Cắt cột khỏi mô hình |
| | Q-25 | Tỷ lệ nhãn đáng tin cậy ước lượng bằng Confident Learning | ≥ 0,95 | Cảnh báo | Ghi báo cáo |
| Tính nhất quán | Q-17 | Điểm xếp hạng sao có kiểu số nguyên thang 1 đến 5 (nguồn Salminen) | = 1,0 | Chặn | Dừng cả tập |
| | Q-18 | Danh mục sản phẩm thuộc từ vựng chuẩn hóa gồm 10 danh mục chung | = 1,0 | Cảnh báo | Hài hòa danh mục |
| | Q-23 | Mỗi tổ hợp khách sạn, cực tính và nhãn của OpSpam đủ 20 bài | = 1,0 | Cảnh báo | Ghi báo cáo |
| | Q-24 | Kiểu người viết khớp logic với nhãn gốc | = 1,0 | Chặn | Điều tra |

*Bảng 2. Hệ thống 25 quy tắc đo lường sáu khía cạnh chất lượng dữ liệu ở mức hạt*

Ba điểm thiết kế trong Bảng 2 cần giải thích thêm. Đối với khía cạnh Tính kịp thời, hệ thống áp dụng công thức `max(0; 1 - tuổi / độ biến động)`, trong đó tuổi dữ liệu tính từ năm thu thập gốc (OpSpam năm 2011, Deception năm 2013, Salminen năm 2018 và 2019) đến mốc tham chiếu là ngày đo 07/12/2026 (quy ra 2026,93 năm) còn độ biến động được định chuẩn bằng chu kỳ thế hệ của các mô hình ngôn ngữ lớn là 2,0 năm (tương ứng các mốc GPT-2 năm 2019, GPT-3 năm 2020 và GPT-4 năm 2023). Đối với khía cạnh Tính chính xác, thay vì bỏ trống do không có kiểm định thủ công toàn bộ, quy tắc Q-25 sử dụng phương pháp Confident Learning trên xác suất dự đoán ngoài mẫu của mô hình cơ sở TF-IDF kết hợp Hồi quy Logistic để ước lượng tỷ lệ mẫu nghi sai nhãn. Phương pháp này chỉ dùng để đo lường, không sửa nhãn gốc. Cuối cùng, quy tắc Q-19 được bổ sung để phát hiện rò rỉ nhãn từ các cột siêu dữ liệu bằng chỉ số chống rò rỉ `1 - AUC` của bộ phân loại dò không dùng văn bản, bởi một cột có thể đạt điểm tuyệt đối về tính đầy đủ và tính hợp lệ nhưng vẫn làm hỏng quá trình học nếu giá trị của nó trùng khớp trực tiếp với nhãn mục tiêu.

## 3. Kết quả đo lường trên Bản thô (Trước xử lý)

Khi chạy bộ 25 quy tắc trên Bản thô của hai tập dữ liệu, Dataset 1 ghi nhận 17 quy tắc đạt chuẩn, 7 cảnh báo và 1 lỗi chặn. Dataset 2 ghi nhận 15 quy tắc đạt chuẩn, 4 cảnh báo, 1 lỗi chặn và 5 quy tắc không áp dụng do không có dữ liệu từ nguồn Salminen (gồm Q-04, Q-10, Q-17, Q-18 và Q-20). Điểm số tổng hợp của từng khía cạnh trên hai tập dữ liệu trước khi xử lý được trình bày trong Bảng 3.

| Khía cạnh | Dataset 1 (Trước xử lý) | Dataset 2 (Trước xử lý) | Ghi chú các quy tắc vi phạm chính |
|:---|:---:|:---:|:---|
| Tính đầy đủ | 0,8397 | 1,0000 | Q-04 cảnh báo: toàn bộ dòng nguồn Salminen thiếu cột cực tính cảm xúc (điểm hạt 5/6 = 0,8333) |
| Tính duy nhất | 0,9985 | 0,9986 | Dataset 1 có 31 dòng trùng chính xác và 33 dòng gần trùng. Dataset 2 có 4 dòng trùng (vẫn đạt ngưỡng ≥ 0,99) |
| Tính kịp thời | 0,0000 | 0,0000 | Q-09 và Q-20 cảnh báo: mọi nguồn đều cũ hơn chu kỳ 2,0 năm của mô hình ngôn ngữ lớn |
| Tính hợp lệ | 0,9274 | 0,9900 | Q-15 cảnh báo: 21.180 dòng ở Dataset 1 và 170 dòng ở Dataset 2 có lỗi khoảng trắng, xuống dòng hoặc nháy cong. Q-13 cảnh báo ở Dataset 1 với 167 dòng còn thực thể HTML |
| Tính chính xác | 0,9914 | 0,9697 | Q-19 báo lỗi chặn ở cả hai tập (chỉ số chống rò rỉ bằng 0). Q-25 cảnh báo ở Dataset 2 (0,9494 < 0,95) |
| Tính nhất quán | 0,7595 | 1,0000 | Q-18 cảnh báo: toàn bộ 40.432 dòng nguồn Salminen chứa hậu tố `_5` ở tên danh mục |

*Bảng 3. Điểm số sáu khía cạnh chất lượng dữ liệu trên Bản thô (Trước xử lý)*

Kết quả ở Bảng 3 cho thấy lỗi chặn duy nhất trước xử lý trên cả hai tập dữ liệu là quy tắc Q-19. Nguyên nhân xuất phát từ cột kiểu người viết (mang các giá trị như người viết thuê, nhân viên hoặc khách hàng) vốn được suy trực tiếp từ nhãn thật hoặc giả của bài đánh giá. Khi huấn luyện bộ phân loại dò chỉ dựa trên các cột siêu dữ liệu không phải văn bản, diện tích dưới đường cong ROC đạt tuyệt đối 1,0, kéo chỉ số chống rò rỉ về 0. Đáng chú ý là nếu chỉ dựa vào các khía cạnh truyền thống như tính đầy đủ hay tính hợp lệ, cột này hoàn toàn không có biểu hiện bất thường. Chỉ có quy tắc Q-19 mới phát hiện được rủi ro rò rỉ nhãn này.

Để phân tích sâu hơn khía cạnh Tính chính xác ở quy tắc Q-25, hệ thống thống kê tỷ lệ mẫu nghi sai nhãn theo từng tầng và từng lớp dữ liệu trên tập huấn luyện. Kết quả chi tiết được tổng hợp trong Bảng 4.

| Tập dữ liệu | Tầng / Nhóm | Lớp nhãn | Số mẫu | Số mẫu nghi sai | Điểm chính xác |
|:---|:---|:---|---:|---:|---:|
| Dataset 1 | Tầng 1 (Salminen) | Người | 14.150 | 99 | 0,9930 |
| Dataset 1 | Tầng 1 (Salminen) | AI | 14.109 | 240 | 0,9830 |
| Dataset 1 | Tầng 2 (OpSpam) | Thật | 479 | 12 | 0,9749 |
| Dataset 1 | Tầng 2 (OpSpam) | Giả | 480 | 11 | 0,9771 |
| Dataset 2 | Đa lĩnh vực | Thật | 719 | 49 | 0,9318 |
| Dataset 2 | Đa lĩnh vực | Giả | 982 | 37 | 0,9623 |

*Bảng 4. Tỷ lệ mẫu nghi sai nhãn ước lượng bằng Confident Learning trên tập huấn luyện*

Từ Bảng 4 có thể rút ra hai nhận xét quan trọng. Ở Dataset 1, lớp đánh giá do trí tuệ nhân tạo sinh ra bị nghi sai nhãn cao gấp 2,4 lần so với lớp do con người viết, phản ánh việc một bộ phận văn bản sinh tự động có phong cách rất gần với người viết thật. Ở Dataset 2, lớp bài đánh giá thật chỉ đạt điểm chính xác 0,9318, trong đó tỷ lệ nghi sai tập trung ở hai lĩnh vực nhà hàng và bác sĩ (10,8%) do mỗi lĩnh vực này chỉ có 120 mẫu thật trong tập huấn luyện khiến mô hình cơ sở có xu hướng lệch về lớp giả.

## 4. Quy trình can thiệp cải thiện và kết quả sau xử lý

Dựa trên các cảnh báo và lỗi chặn phát hiện trên Bản thô, hệ thống triển khai bốn bước can thiệp chạy cộng dồn theo đúng thứ tự. Sau mỗi bước, toàn bộ tập dữ liệu được chấm điểm lại bằng cùng một hàm đo chất lượng và cùng bộ 25 quy tắc để bảo đảm phép so sánh công bằng. Quy trình không sửa nhãn gốc và nhãn phân tầng. Mọi can thiệp chỉ tác động lên chuẩn hóa chuỗi văn bản, hài hòa tên danh mục, loại bỏ bản ghi trùng lặp và xử lý giá trị khuyết siêu dữ liệu. Chi tiết từng bước can thiệp cùng biến động số lượng dòng được thống kê trong Bảng 5.

| Bước can thiệp | Thao tác kỹ thuật | Khía cạnh nhắm tới | Số dòng Dataset 1 (vào / ra) | Số dòng Dataset 2 (vào / ra) |
|:---|:---|:---|:---:|:---:|
| Bước 1: Chuẩn hóa | Giải mã thực thể HTML, chuẩn hóa Unicode NFC, gộp khoảng trắng, đổi dấu nháy cong và bỏ hậu tố `_5` ở danh mục | Tính hợp lệ, Tính nhất quán | 42.032 / 42.032 | 2.836 / 2.836 |
| Bước 2: Khử trùng chính xác | Loại bỏ các bản ghi trùng hệt sau chuẩn hóa và loại bỏ nhóm mâu thuẫn nhãn (thực tế có 0 nhóm) | Tính duy nhất | 42.032 / 42.001 | 2.836 / 2.832 |
| Bước 3: Khử gần trùng | Áp dụng MinHash 5 từ với ngưỡng Jaccard ≥ 0,9 (hạt giống 317) để loại bản ghi gần trùng | Tính duy nhất | 42.001 / 41.968 | 2.832 / 2.832 |
| Bước 4: Điền khuyết cực tính | Suy cực tính từ điểm sao trên nguồn Salminen: 4 đến 5 sao là tích cực, 1 đến 2 sao là tiêu cực, 3 sao rút ngẫu nhiên | Tính đầy đủ | 41.968 / 41.968 | Không áp dụng |

*Bảng 5. Bốn bước can thiệp cải thiện chất lượng dữ liệu và số lượng dòng vào ra*

Riêng đối với Bước 4 trên Dataset 1, nhằm tránh việc điền khuyết giá trị làm phát sinh tín hiệu rò rỉ nguồn dữ liệu mới, nhóm đã thử nghiệm đối chiếu năm phương án điền khuyết cột cực tính cảm xúc trên tập huấn luyện đã làm sạch. Thước đo kiểm chứng là diện tích dưới đường cong ROC (AUC) của bộ phân loại dò chỉ dùng cột cực tính để đoán nguồn gốc dữ liệu hoặc đoán nhãn AI và Người, trong đó giá trị gần 0,5 thể hiện mức độ rò rỉ thấp nhất. Kết quả so sánh năm phương án được trình bày ở Bảng 6.

| Phương án điền khuyết | Tính đầy đủ | AUC đoán nguồn | AUC đoán AI / Người |
|:---|:---:|:---:|:---:|
| Không điền (giữ nguyên khuyết) | 0,8388 | 1,000 | 0,531 |
| Điền bằng giá trị phổ biến nhất (Mode) | 1,0000 | 0,741 | 0,515 |
| Điền bằng hằng số "(không có)" | 1,0000 | 1,000 | 0,531 |
| Rút mẫu ngẫu nhiên theo phân phối OpSpam | 1,0000 | 0,481 | 0,493 |
| Suy diễn từ điểm xếp hạng sao (phương án chọn) | 1,0000 | 0,667 | 0,507 |

*Bảng 6. So sánh năm phương án điền khuyết thuộc tính cực tính cảm xúc trên Dataset 1*

Số liệu ở Bảng 6 chỉ ra rằng việc điền hằng số tuy đưa Tính đầy đủ lên 1,0 nhưng vẫn giữ nguyên mức rò rỉ nguồn tuyệt đối (AUC = 1,000) vì giá trị hằng số trở thành dấu hiệu nhận diện riêng của nguồn Salminen. Ngược lại, phương án rút mẫu ngẫu nhiên theo phân phối OpSpam tuy triệt tiêu rò rỉ (AUC = 0,481) nhưng lại gán sai ý nghĩa cảm xúc thật của bài đánh giá. Phương án suy diễn từ điểm xếp hạng sao được lựa chọn vì vừa bảo toàn ý nghĩa nghiệp vụ để phục vụ thống kê tách lớp theo cực tính, vừa hạ AUC đoán nguồn từ 1,000 xuống 0,667 và giữ AUC đoán AI / Người ở mức 0,507, gần mức ngẫu nhiên. Mức rò rỉ nguồn còn lại không ảnh hưởng đến mô hình vì cổng lọc đầu vào chỉ cho cột văn bản đi qua.

Sau khi hoàn tất ba bước đầu tiên (Bản đã làm sạch) và bước thứ tư, trạng thái kiểm tra 25 quy tắc thay đổi rõ rệt: Dataset 1 đạt 20 quy tắc đạt chuẩn, 5 cảnh báo và 0 lỗi chặn ở Bản đã làm sạch (tăng lên 21 đạt chuẩn, 4 cảnh báo sau Bước 4). Dataset 2 đạt 16 quy tắc đạt chuẩn, 4 cảnh báo, 0 lỗi chặn và 5 quy tắc không áp dụng. Lỗi chặn Q-19 được tính là đã xử lý vì cổng lọc đầu vào chặn cột rò rỉ khỏi mô hình, còn dữ liệu của cột này không thay đổi. Điểm số chi tiết của từng khía cạnh qua các bước cải thiện trên Dataset 1 và Dataset 2 được tổng hợp lần lượt tại Bảng 7 và Bảng 8.

| Khía cạnh | Trước xử lý | Sau bước 1 | Sau bước 2 | Sau làm sạch (Bước 3) | Sau bước 4 | Chênh lệch (Đầu đến cuối) | Trạng thái sau xử lý |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| Tính đầy đủ | 0,8397 | 0,8397 | 0,8397 | 0,8397 | 1,0000 | +0,1603 | Đạt chuẩn sau bước 4 |
| Tính duy nhất | 0,9985 | 0,9985 | 0,9992 | 1,0000 | 1,0000 | +0,0015 | Đạt chuẩn |
| Tính kịp thời | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0 | Cảnh báo (giới hạn nguồn) |
| Tính hợp lệ | 0,9274 | 0,9999 | 0,9999 | 0,9999 | 0,9999 | +0,0725 | Đạt chuẩn, còn Q-21 cảnh báo (1 dòng) |
| Tính chính xác | 0,9914 | 0,9914 | 0,9914 | 0,9914 | 0,9914 | 0 | Đạt chuẩn. Q-19 xử lý bằng cổng lọc đầu vào |
| Tính nhất quán | 0,7595 | 1,0000 | 0,9996 | 0,9996 | 0,9996 | +0,2401 | Đạt chuẩn, còn Q-23 cảnh báo (56 dòng) |

*Bảng 7. Tiến triển sáu khía cạnh chất lượng dữ liệu qua các bước cải thiện trên Dataset 1*

| Khía cạnh | Trước xử lý | Sau làm sạch | Chênh lệch | Trạng thái sau xử lý |
|:---|:---:|:---:|:---:|:---|
| Tính đầy đủ | 1,0000 | 1,0000 | 0 | Đạt chuẩn |
| Tính duy nhất | 0,9986 | 1,0000 | +0,0014 | Đạt chuẩn |
| Tính kịp thời | 0,0000 | 0,0000 | 0 | Cảnh báo (giới hạn nguồn) |
| Tính hợp lệ | 0,9900 | 0,9999 | +0,0099 | Đạt chuẩn, còn Q-21 cảnh báo (1 dòng) |
| Tính chính xác | 0,9697 | 0,9696 | -0,0001 | Q-19 xử lý bằng cổng lọc đầu vào, Q-25 còn cảnh báo |
| Tính nhất quán | 1,0000 | 0,9934 | -0,0066 | Q-23 cảnh báo (56 dòng) |

*Bảng 8. So sánh sáu khía cạnh chất lượng dữ liệu trước và sau làm sạch trên Dataset 2*

Hình 1 và Hình 2 biểu diễn điểm số của hai tập dữ liệu sau từng bước can thiệp. Trên biểu đồ, cột V0 là Bản thô, các cột từ (1) đến (4) là trạng thái sau lần lượt Bước 1 đến Bước 4 ở Bảng 5. Dataset 2 chỉ có ba cột sau V0 vì không áp dụng Bước 4.

![Hình 1. Diễn biến sáu khía cạnh chất lượng dữ liệu qua các bước cải thiện trên Dataset 1](../../06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png)

![Hình 2. So sánh sáu khía cạnh chất lượng dữ liệu trước và sau cải thiện trên Dataset 2](../../06_Results/b4_cldl/v1_deception/truoc_sau_cai_thien.png)

Quan sát Bảng 7, Bảng 8 cùng hai biểu đồ trên cho thấy ba khía cạnh đạt mức cải thiện rõ rệt nhất. Trước hết, Tính hợp lệ tăng vọt ngay sau Bước 1 (từ 0,9274 lên 0,9999 trên Dataset 1 và từ 0,9900 lên 0,9999 trên Dataset 2), đưa số dòng vi phạm quy tắc Q-15 về định dạng khoảng trắng và dấu nháy từ 21.180 dòng xuống còn 0. Do trước khi chuẩn hóa lớp AI vi phạm định dạng nhiều hơn lớp Người, bước làm sạch này vừa nâng điểm chất lượng vừa xóa bỏ dấu vết giả tạo ở đầu vào mô hình. Tiếp theo, Tính nhất quán của Dataset 1 tăng từ 0,7595 lên 1,0000 sau Bước 1 nhờ hài hòa tên danh mục, còn Tính đầy đủ tăng từ 0,8397 lên 1,0000 sau Bước 4. Riêng lỗi chặn Q-19 không được khắc phục bằng cách sửa dữ liệu. Cột kiểu người viết vẫn nằm trong bảng, nhưng cổng lọc đầu vào chỉ cho cột văn bản đi vào mô hình, nên chỉ số chống rò rỉ ở đầu vào mô hình được tính là 0,5 theo thiết kế chứ không phải giá trị đo trên dữ liệu.

Bên cạnh những cải thiện chính, quy trình cũng ghi nhận hai biến động phụ hợp lý. Thứ nhất, Tính nhất quán giảm rất nhẹ ở Bước 2 (còn 0,9996 trên Dataset 1 và 0,9934 trên Dataset 2) do thao tác khử trùng loại bỏ 4 bài đánh giá trùng nhau thuộc nguồn OpSpam, khiến 3 tổ hợp khách sạn, cực tính và nhãn chỉ còn 18 hoặc 19 bài thay vì đúng 20 bài (56 dòng bị ghi nhận cảnh báo ở Q-23 trên cả hai tập). Đây là sự đánh đổi cần thiết để bảo toàn Tính duy nhất và quy tắc Q-23 chỉ mang mức độ báo cáo. Thứ hai, trên Dataset 1, số dòng vi phạm Q-22 (ký tự ngoài ASCII) tăng nhẹ từ 4 lên 14 dòng sau Bước 1 vì thao tác giải mã HTML chuyển đổi đúng các ký tự có dấu. Quy tắc này thuộc mức thông tin và vẫn đạt ngưỡng yêu cầu. Hai khía cạnh Tính kịp thời và Tính chính xác không thay đổi điểm số vì các phép chuẩn hóa văn bản không tác động đến năm thu thập gốc hay nhãn phân loại.

## 5. Giám sát chất lượng dữ liệu theo mức độ cảnh báo và theo lô

### 5.1 Cơ chế cảnh báo và xử lý theo mức độ nghiêm trọng

Khi vận hành trên từng lô dữ liệu mới nạp vào hệ thống, toàn bộ 25 quy tắc sẽ được chạy tự động để quyết định hành động xử lý phù hợp. Bảng 9 ánh xạ ba mức độ nghiêm trọng sang nhóm hành động tương ứng.

| Mức độ | Hành động xử lý khi quy tắc không đạt | Danh sách quy tắc áp dụng |
|:---|:---|:---|
| Chặn | Loại bỏ dòng lỗi, dừng cả tập dữ liệu, loại nhóm mâu thuẫn nhãn, chuyển điều tra hoặc cắt cột khỏi đầu vào mô hình | Q-01, Q-02, Q-07, Q-08, Q-10, Q-11, Q-12, Q-16, Q-17, Q-19, Q-24 |
| Cảnh báo | Tự động chuẩn hóa văn bản, hài hòa danh mục hoặc ghi nhận vào nhật ký giám sát và báo cáo hạn chế | Q-03, Q-04, Q-09, Q-13, Q-14, Q-15, Q-18, Q-20, Q-21, Q-23, Q-25 |
| Thông tin | Gắn cờ theo dõi trùng lặp hoặc chuẩn hóa nhẹ và không làm gián đoạn luồng xử lý | Q-05, Q-06, Q-22 |

*Bảng 9. Ánh xạ mức độ nghiêm trọng của quy tắc sang hành động giám sát*

Cơ chế trong Bảng 9 được thiết kế theo phạm vi tác động riêng biệt của từng quy tắc thay vì chặn cứng toàn bộ lô một cách máy móc. Với dữ liệu của nhóm, lỗi chặn duy nhất là Q-19 có hành động cắt cột, nên dữ liệu không bị hủy bỏ. Các cảnh báo còn tồn tại đều có nguyên nhân đã được kiểm soát rõ ràng: Tính kịp thời phản ánh giới hạn lịch sử của nguồn dữ liệu công khai, Q-21 và Q-23 gắn với đặc thù chọn mẫu của OpSpam, còn Q-25 phản ánh hạn chế của mô hình cơ sở trên tập đa lĩnh vực.

### 5.2 Theo dõi diễn biến sáu khía cạnh theo lô giả lập

Do các nguồn dữ liệu đánh giá không có dấu thời gian thu thập đến từng bài viết, hệ thống mô phỏng luồng nạp dữ liệu bằng cách chia Dataset 1 thành 10 lô liên tiếp theo thứ tự mã định danh bài đánh giá và tính toán điểm sáu khía cạnh cho từng lô ở cả hai trạng thái Trước xử lý và Sau làm sạch. Biểu đồ so sánh diễn biến chất lượng qua 10 lô giả lập được thể hiện ở Hình 3.

![Hình 3. Biến thiên sáu khía cạnh chất lượng dữ liệu theo 10 lô giả lập trên Dataset 1](../../06_Results/b4_cldl/v1_opspam/cldl_theo_lo_gia_lap.png)

Phân tích diễn biến trên Hình 3 cho thấy Bản đã làm sạch ổn định hơn Bản thô. Trước khi xử lý, Tính hợp lệ dao động trong khoảng từ 0,9149 đến 0,9625 giữa các lô, trong khi Tính nhất quán từ lô 1 đến lô 9 chỉ ở mức 0,75 do toàn bộ các lô này chứa danh mục có hậu tố `_5`. Sau khi áp dụng quy trình làm sạch, đường biểu diễn trên cả 10 lô gần như phẳng: Tính hợp lệ luôn đạt từ 0,9999 trở lên, Tính nhất quán đạt tối thiểu 0,9956 và Tính duy nhất giữ vững mức tuyệt đối 1,0000.

Trên biểu đồ, Tính đầy đủ ở lô 0 đạt 0,8968, cao hơn hẳn mức 0,8333 của chín lô còn lại. Khác biệt này đến từ cơ cấu nguồn chứ không phải do dữ liệu xuống cấp: lô 0 chứa toàn bộ nguồn OpSpam (vốn có sẵn cột cực tính cảm xúc) kết hợp với phần đầu của nguồn Salminen, trong khi các lô từ 1 đến 9 chỉ chứa nguồn Salminen. Vì vậy, khi giám sát dữ liệu thực tế, mỗi khi một lô dữ liệu có điểm chất lượng lệch khỏi dải ổn định của các lô trước đó, cần kiểm tra sự thay đổi trong tỷ trọng nguồn nạp trước khi kết luận dữ liệu bị xuống cấp.

## 6. Hạn chế và kết luận

### 6.1 Hạn chế và hướng khắc phục

Quy trình đo lường và giám sát hiện tại vẫn tồn tại ba hạn chế chính cần được lưu ý. Thứ nhất, khía cạnh Tính kịp thời hiện chỉ đo được ở mức nguồn và nhận giá trị 0 trên mọi nguồn vì dữ liệu gốc không có ngày đăng của từng bài đánh giá và đều được thu thập trước kỷ nguyên các mô hình ngôn ngữ lớn thế hệ mới. Khi thu thập bổ sung dữ liệu mới, cần lưu kèm trường thời gian chuẩn ISO-8601 và thông tin mô hình sinh văn bản để đo lường đến mức hạt. Thứ hai, khía cạnh Tính chính xác theo quy tắc Q-25 còn phụ thuộc vào mô hình cơ sở TF-IDF kết hợp Hồi quy Logistic trên tập huấn luyện có quy mô vừa phải (959 dòng ở tầng 2 của Dataset 1 và 1.701 dòng ở Dataset 2), nên các dòng bị đánh dấu mới chỉ là nghi vấn chứ chưa phải nhãn sai đã xác nhận. Hướng khắc phục là tổ chức kiểm định chéo thủ công bởi hai người chấm độc lập trên tối thiểu 100 mẫu nghi sai và đánh giá độ đồng thuận bằng hệ số Cohen's kappa. Thứ ba, việc chia 10 lô theo mã định danh mang tính chất lô giả lập nhằm minh họa cơ chế giám sát luồng, chưa phản ánh biến động trôi dạt dữ liệu theo trục thời gian thực.

### 6.2 Kết luận

Báo cáo đã cài đặt hoàn chỉnh hệ thống đo lường sáu khía cạnh chất lượng dữ liệu ở mức hạt thông qua 25 quy tắc kiểm tra thống nhất cho cả hai tập dữ liệu, tổng hợp đầy đủ theo từng mốc xử lý và thiết lập cơ chế giám sát theo mức độ cảnh báo cùng biểu đồ theo dõi trên 10 lô giả lập. Cả sáu khía cạnh, kể cả Tính kịp thời và Tính chính xác, đều có công thức tính cụ thể và có kiểm thử đơn vị đi kèm.

Qua bốn bước can thiệp cộng dồn mà không làm thay đổi nhãn gốc, chất lượng dữ liệu được cải thiện đồng bộ. Trên Dataset 1, Tính hợp lệ tăng từ 0,9274 lên 0,9999, Tính nhất quán tăng từ 0,7595 lên 0,9996, Tính duy nhất tăng từ 0,9985 lên 1,0000 và Tính đầy đủ tăng từ 0,8397 lên 1,0000. Trên Dataset 2, Tính hợp lệ tăng từ 0,9900 lên 0,9999 và Tính duy nhất tăng từ 0,9986 lên 1,0000. Lỗi chặn duy nhất trên cả hai tập (rò rỉ nhãn ở quy tắc Q-19) không nằm ở giá trị dữ liệu mà ở cách dùng cột, nên được xử lý bằng cổng lọc chỉ cho cột văn bản đi vào mô hình. Cột kiểu người viết vẫn được giữ trong bảng để phục vụ phân tích. Bản dữ liệu sau làm sạch không còn lỗi chặn nên đủ điều kiện chuyển sang bước phân tích và xây dựng mô hình. Các cảnh báo còn lại đã được giải thích ở Mục 5.1 và Mục 6.1.
