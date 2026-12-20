# CHƯƠNG 3. DỮ LIỆU

## 3.1. Nguồn gốc, giấy phép và quy mô dữ liệu

Bài toán phân cấp hai tầng đòi hỏi nhãn phân biệt AI với Người cho Tầng 1 và nhãn phân biệt Thật với Giả do người viết cho Tầng 2. Do chưa có bộ dữ liệu công khai đơn lẻ nào sở hữu đồng thời cả hai loại nhãn này, nhóm tích hợp ba nguồn dữ liệu học thuật uy tín (Bảng 3.1): OpSpam v1.4 của Ott và cộng sự [2], [36] gồm 1.600 đánh giá cân bằng tuyệt đối trên 20 khách sạn tại Chicago (400 bài cho mỗi tổ hợp cực tính và nhãn); Deception đa lĩnh vực của Li và cộng sự [22] mở rộng sang nhà hàng, bác sĩ và đánh giá giả do nhân viên viết (2.836 dòng, trùng 1.600 dòng OpSpam); và Fake Reviews Dataset của Salminen và cộng sự [1] gồm 40.432 đánh giá sản phẩm Amazon chia đều giữa người viết và văn bản GPT-2 [39]. Chi tiết quy trình tải và chuẩn hóa lĩnh vực cho Deception được trình bày tại Phụ lục F.

*Bảng 3.1. Tổng hợp ba nguồn dữ liệu thô sử dụng trong đề tài*

| Mã | Bộ dữ liệu | Lĩnh vực | Nhãn gốc | Dòng thô | Sau khử trùng | Giấy phép | Vai trò chính |
|---|---|---|---|---:|---:|---|---|
| S1a | OpSpam v1.4 (Ott 2011, 2013) | Khách sạn Chicago | Thật, Giả | 1.600 | 1.596 | CC BY-NC-SA 3.0 | Huấn luyện, đánh giá Tầng 2; lớp Người-Thật và Người-Giả |
| S1b | Deception (Li 2014) | Khách sạn, nhà hàng, bác sĩ | Thật, Giả | 2.836 | 2.832 | Công khai học thuật | Đánh giá độc lập chuyển lĩnh vực Tầng 2 |
| S2 | Fake Reviews (Salminen 2022) | Sản phẩm Amazon (10 danh mục) | Người, AI | 40.432 | 40.372 | CC BY 4.0 | Huấn luyện, đánh giá Tầng 1; lớp AI hệ ba lớp |

Bộ dữ liệu hợp nhất chính kết hợp OpSpam và S2 gồm 41.968 dòng sau khử trùng (khóa toàn vẹn bằng SHA-256), trong đó 21.753 dòng có nhãn ba lớp đầy đủ (20.157 AI, 800 Người-Giả, 796 Người-Thật); 20.215 dòng Người thuộc S2 không gán nhãn ba lớp vì không rõ thật hay giả. Nhãn của cả ba nguồn được xác định trực tiếp từ quy trình thu thập (khả năng nhận diện bằng mắt thường của con người chỉ xấp xỉ ngẫu nhiên [2]) và không chứa thông tin định danh cá nhân. Ba giới hạn khách quan cần kiểm soát gồm tỷ lệ nhãn cân bằng 50/50 mang tính dàn dựng ở OpSpam, văn bản AI sinh bởi GPT-2 (2019) và khác biệt lĩnh vực giữa OpSpam với S2 (được kiểm soát chặt tại mục 3.4).

## 3.2. Từ điển dữ liệu và vai trò của từng thuộc tính

OpSpam gốc ở dạng bán cấu trúc (mỗi bài là một tệp riêng, nhãn nằm trong tên thư mục), còn Deception và S2 ở dạng bảng có cấu trúc; nội dung văn bản đánh giá là dữ liệu phi cấu trúc đóng vai trò đối tượng khai phá chính. Nhóm chuẩn hóa ba nguồn về một lược đồ 19 thuộc tính (Bảng 3.2) và khóa cứng vai trò từng thuộc tính ở lớp nạp đầu vào, bảo đảm duy nhất cột nội dung văn bản được đưa vào mô hình ở cả hai tầng.

*Bảng 3.2. Từ điển dữ liệu đầy đủ của bộ hợp nhất (19 thuộc tính) và vai trò đối với mô hình*

| Thuộc tính | Kiểu dữ liệu | Ý nghĩa nghiệp vụ | Miền giá trị | Thiếu (S1 / S2) | Vai trò |
|---|---|---|---|---|---|
| Nội dung đánh giá (text) | Văn bản phi cấu trúc | Nội dung bài đánh giá trực tuyến | Chuỗi tự do (từ 150 ký tự với OpSpam) | 0% / 0% | Đầu vào duy nhất |
| Nhãn gốc (label_raw) | Phân loại | Nhãn ban đầu từ nguồn công bố | Thật, Giả (S1); Người, AI (S2) | 0% / 0% | Nhãn nguồn |
| Nhãn Tầng 1 (y_t1) | Nhị phân | Phân biệt văn bản AI và người viết | AI, Người | 0% / 0% | Nhãn Tầng 1 |
| Nhãn Tầng 2 (y_t2) | Nhị phân | Phân biệt đánh giá thật và giả | Thật, Giả (trống với S2) | 0% / 100% | Nhãn Tầng 2 |
| Nhãn ba lớp (y_3lop) | Ba lớp | Nhãn mục tiêu toàn hệ thống | AI, Người-Giả, Người-Thật | 0% / 50% | Nhãn hệ thống |
| Nguồn dữ liệu (source) | Phân loại | Định danh nguồn thu thập gốc | S1a, S1b, S2 | 0% / 0% | Cấm (lộ nguồn) |
| Bộ kiểm chuẩn (benchmark) | Phân loại | Tên bộ kiểm chuẩn tương ứng | OpSpam, Deception, FakeReviews | 0% / 0% | Cấm (lộ nguồn) |
| Lĩnh vực (domain) | Phân loại | Nhóm ngành dịch vụ hoặc sản phẩm | Khách sạn, Nhà hàng, Bác sĩ, Sản phẩm | 0% / 0% | Cấm (lộ nguồn) |
| Tên thực thể (entity) | Chuỗi | Tên khách sạn hoặc danh mục SP | 20 khách sạn; 10 danh mục sản phẩm | 0% / 0% | Cấm (học thuộc) |
| Số sao (rating) | Số thực | Điểm đánh giá sao người dùng | 1,0 đến 5,0 sao (trống với S1) | 100% / 0% | Cấm (lộ nguồn) |
| Danh mục thô (category_raw) | Chuỗi | Mã danh mục gốc trong bộ Amazon | 10 mã danh mục (trống với S1) | 100% / 0% | Cấm (lộ nguồn) |
| Loại người viết (writer_type) | Phân loại | Phân loại tác giả bài viết | Người thuê, Khách, Nhân viên, GPT-2 | 0% / 0% | Cấm (trùng nhãn) |
| Cực tính (polarity) | Nhị phân | Sắc thái tích cực hoặc tiêu cực | Tích cực, Tiêu cực (S2 suy từ sao) | 0% / 100% | Phân tích, phân rã |
| Phân đoạn Ott (ott_fold) | Số nguyên | Năm phân đoạn gốc theo khách sạn | 1 đến 5 (mỗi đoạn 4 khách sạn) | 0% / 100% | Kỹ thuật chia tập |
| Mã đánh giá (review_id) | Định danh | Khóa duy nhất cho từng bài viết | Mã duy nhất toàn bộ dữ liệu | 0% / 0% | Truy vết |
| Mã nhóm chia (group_id) | Định danh | Nhóm thực thể khóa chống tách tập | Tên khách sạn (S1); cụm tiền tố (S2) | 0% / 0% | Chia tập |
| Phân đoạn (fold) | Số nguyên | Mã phân đoạn kiểm định chéo 5 lần | 0 đến 4 | 0% / 0% | Kiểm định chéo |
| Mã gần trùng (cluster_dup_id) | Định danh | Nhóm đánh giá tương đồng cao | Mã cụm gần trùng (trống với S1) | 100% / 0% | Chống trùng |
| Phiên bản (data_version) | Hằng số | Nhãn phiên bản dữ liệu đã khóa | Chuỗi phiên bản hợp nhất chính thức | 0% / 0% | Truy vết |

Dữ liệu khuyết thiếu mang tính cấu trúc tuyệt đối: mỗi cột siêu dữ liệu hoặc đầy đủ ở nguồn này, hoặc trống hoàn toàn ở nguồn kia, trong khi chênh lệch thiếu giữa hai lớp trong nội bộ cùng nguồn đúng bằng 0,00%. Do đó mọi biến chỉ báo khuyết thiếu đều là biến chỉ báo nguồn, củng cố quyết định thiết kế thuần văn bản 100%.

## 3.3. Đánh giá chất lượng dữ liệu theo sáu khía cạnh

Chất lượng dữ liệu được đo ở mức hạt từng bài đánh giá bằng 25 quy tắc kiểm định chuyên biệt (gồm độ dài tối thiểu 150 ký tự theo chuẩn Ott [2] và độ cân bằng 20 bài mỗi ô khách sạn). Tính kịp thời được tính theo tỷ lệ tuổi dữ liệu so với chu kỳ một thế hệ mô hình ngôn ngữ lớn (khoảng 2 năm). Bảng 3.3 và Hình 3.1 trình bày điểm sáu khía cạnh từ dữ liệu thô (V0) qua bốn bước cải thiện cộng dồn.

*Bảng 3.3. Điểm chất lượng dữ liệu sáu khía cạnh trước và sau bốn bước cải thiện trên bộ hợp nhất*

| Bước xử lý | Số dòng | Đầy đủ | Duy nhất | Kịp thời | Hợp lệ | Chính xác | Nhất quán |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dữ liệu thô ban đầu (V0) | 42.032 | 0,8397 | 0,9985 | 0,0000 | 0,9274 | 0,9914 | 0,7595 |
| Bước 1: Chuẩn hóa văn bản và danh mục | 42.032 | 0,8397 | 0,9985 | 0,0000 | 0,9999 | 0,9914 | 1,0000 |
| Bước 2: Khử trùng chính xác | 42.001 | 0,8397 | 0,9992 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |
| Bước 3: Khử gần trùng | 41.968 | 0,8397 | 1,0000 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |
| Bước 4: Điền khuyết cực tính cho S2 | 41.968 | 1,0000 | 1,0000 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |

![Hình 3.1. Điểm chất lượng dữ liệu trước và sau bốn bước cải thiện trên bộ hợp nhất](../../06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png)

Sau bốn bước xử lý, năm trên sáu khía cạnh đạt mức gần tuyệt đối: tính hợp lệ tăng từ 0,9274 lên 0,9999 sau khi chuẩn hóa 21.180 dòng chứa khoảng trắng đôi, xuống dòng hoặc ngoặc nháy cong tập trung ở S2; tính nhất quán tăng từ 0,7595 lên 0,9996 sau khi chuẩn hóa hậu tố tên danh mục và khử 4 bài trùng trong OpSpam; tính duy nhất đạt 1,0000 sau khi loại 31 bản trùng chính xác và 33 bản gần trùng (Jaccard từ 0,90 trở lên, không có mâu thuẫn nhãn). Về tính chính xác, kiểm định học tự tin [4] ghi nhận 240 trên 14.109 dòng AI bị nghi nhiễu nhãn (gấp 2,4 lần lớp Người) và 2,5% Thật so với 2,3% Giả ở Tầng 2; nhóm chỉ đánh dấu theo dõi mà không sửa nhãn gốc. Tính đầy đủ đạt 1,0000 sau khi suy diễn cực tính cho S2 từ số sao chỉ phục vụ báo cáo phân rã (cấm ở đầu vào mô hình), còn tính kịp thời bằng 0,0000 do giới hạn năm thu thập 2011 đến 2019 của nguồn học thuật.

Áp dụng khung chẩn đoán AccTEMPO trên Tầng 2 với hội đồng ba mô hình (Hồi quy logistic, NBSVM, LightGBM) qua bốn mốc độ dài đọc (mặt phẳng chẩn đoán tại Hình F.5, Phụ lục F) trên ba phiên bản dữ liệu gồm V0 (dữ liệu thô ban đầu), V1 (đã làm sạch định dạng nhưng còn giữ siêu dữ liệu ngoài văn bản) và V2 (đã khóa đầu vào thuần văn bản) cho thấy: khi còn giữ cột ngoài văn bản ở V0 và V1, Macro-F1 đạt ảo 1,0000 nhưng chỉ số tổng hợp M1 rơi về 0 do cột loại người viết trùng 100% nhãn; khi khóa đầu vào thuần văn bản ở V2, Macro-F1 trở về mức thực chất 0,7734 và chỉ số M1 tăng lên 0,7105, xác nhận khả năng phát hiện rò rỉ mà chỉ số hiệu năng thông thường bỏ sót.

## 3.4. Tiền xử lý, kỹ thuật đặc trưng và chia tập

Kiểm toán rò rỉ bằng Hồi quy logistic thăm dò riêng lẻ trên từng đặc điểm bề mặt (AUC 0,50 là không rò rỉ) chỉ ra cột lĩnh vực, tên thực thể và cực tính đoán đúng nguồn với AUC 1,00; độ dài đoán nguồn AUC 0,83; khoảng trắng đôi đoán nguồn AUC 0,70; dấu câu kết thúc bài đoán Tầng 1 với AUC 0,77 do văn bản GPT-2 hay ngắt giữa câu; trong khi ở Tầng 2 không đặc điểm bề mặt đơn lẻ nào vượt AUC 0,62. Từ các phát hiện này, Bảng 3.4 tổng hợp kế hoạch tiền xử lý dữ liệu.

*Bảng 3.4. Kế hoạch tiền xử lý dữ liệu theo phát hiện, hành động và lý do*

| Phát hiện từ dữ liệu | Hành động xử lý | Lý do kỹ thuật và nghiệp vụ |
|---|---|---|
| Lĩnh vực, thực thể, cực tính đoán nguồn AUC 1,00; siêu dữ liệu thiếu theo nguồn | Chỉ dùng duy nhất nội dung văn bản; khóa cứng vai trò các cột còn lại | Ngăn Tầng 1 học phân biệt nguồn thay vì phân biệt AI với Người |
| Khoảng trắng đôi, xuống dòng chỉ có ở S2 (đoán nguồn AUC 0,70) | Chuẩn hóa khoảng trắng, ngoặc nháy, HTML trong hàm dùng chung | Xóa dấu vết định dạng thu thập gây rò rỉ |
| Dấu câu cuối đoán nhãn Tầng 1 AUC 0,77 | Giữ văn bản chuẩn nhưng đối chứng thêm kịch bản bỏ dấu câu cuối | Tránh phụ thuộc đặc trưng ngắt câu của GPT-2 |
| Độ dài lệch mạnh giữa khách sạn và sản phẩm (AUC 0,83) | Huấn luyện Tầng 1 thuần trên S2; đính cảnh báo lệch miền ở ba lớp | Tránh điểm ba lớp đẹp giả tạo nhờ lối tắt lĩnh vực |
| 31 trùng chính xác và 33 gần trùng, không mâu thuẫn nhãn | Khử trùng trước chia tập; gom cụm tiền tố vào cùng một nhóm | Ngăn rò rỉ văn bản giữa huấn luyện và kiểm thử |
| Bài giả nhắc tên khách sạn nhiều hơn bài thật (69,2% so với 44,3%) | Giữ nguyên văn bản nhưng khóa chia tập tách trọn theo từng khách sạn | Ngăn mô hình học thuộc tên khách sạn đã gặp |
| Năm tín hiệu tâm lý Ott lặp lại có ý nghĩa thống kê | Đưa vào nhóm đặc trưng ứng viên Tầng 2, chuẩn hóa nội bộ từng đoạn | Cơ sở khoa học rõ ràng, không rò rỉ thống kê |
| 10% bài OpSpam dài trên 256 từ; các ô nhãn cân bằng 50/50 | Không cắt tay ở tiền xử lý; Bootstrap phân tầng theo khách sạn | Bảo toàn văn bản gốc cho mô hình ngữ cảnh dài |

Nhóm không loại bỏ đánh giá theo độ dài vì đó là đặc tính tự nhiên từng lĩnh vực. Văn bản chuẩn hóa được mã hóa bằng TF-IDF 1 đến 2 từ (tần suất logarit) cho học máy cổ điển và bộ tách từ con tương ứng cho Transformer/LLM, kết hợp bộ 22 đặc trưng tâm lý ngôn ngữ và văn phong thuần văn bản (đại từ theo ngôi, phủ định, tính từ cực đại, chữ số, dấu câu, độ dài câu, đa dạng từ vựng).

Phép chia tập khóa theo nhóm thực thể được thực hiện đúng một lần với hạt giống 317 và mã băm SHA-256: OpSpam giữ nguyên năm phân đoạn gốc của Ott theo tỷ lệ 12 khách sạn huấn luyện (959 bài), 4 thẩm định (319 bài) và 4 kiểm thử (318 bài); nguồn S2 chia theo cụm tiền tố tỷ lệ 70/15/15, tạo tổng ba tập hợp nhất gồm 29.218, 6.376 và 6.374 dòng với giao nhau bằng 0 tuyệt đối trên mã dòng, văn bản, tiền tố và tên khách sạn. Bộ Deception giữ nguyên vị trí 1.596 dòng OpSpam và chia phân tầng 1.236 dòng mở rộng thành 742, 247 và 247 dòng, nâng ba tập Deception lên 1.701, 566 và 565 dòng (trong mỗi lát 247 dòng mở rộng ở tập thẩm định và kiểm thử, có 191 mẫu thuộc hai lĩnh vực ngoài khách sạn là nhà hàng và bác sĩ dùng để đo khả năng chuyển miền, cùng 56 mẫu giả do nhân viên khách sạn viết). Mọi bước khớp tham số, phân tích khám phá và kiểm định chỉ dùng tập huấn luyện và thẩm định; tập kiểm thử được khóa kín hoàn toàn.

## 3.5. Phân tích khám phá dữ liệu

Phân tích khám phá thực hiện trên tập huấn luyện bộ hợp nhất (riêng Hình 3.2 thống kê số đếm cả ba tập để xác minh tính cân bằng phép chia).

![Hình 3.2. Phân bố nhãn theo tập dữ liệu và theo nguồn của bộ hợp nhất](../../06_Results/b3_eda/v1_opspam/eda_01_label_distribution.png)

Hình 3.2 cho thấy cả S2 (14.109 AI và 14.150 Người) lẫn OpSpam (480 Giả và 479 Thật) đều cân bằng trong tập huấn luyện, nhưng OpSpam chỉ chiếm 3,3% tổng quy mô và tập thẩm định hay kiểm thử Tầng 2 chỉ khoảng 320 bài, nên mọi so sánh mô hình Tầng 2 bắt buộc đi kèm kiểm định Bootstrap ghép cặp phân tầng theo khách sạn.

![Hình 3.3. Phân bố độ dài đánh giá theo nguồn dữ liệu và nhãn](../../06_Results/b3_eda/v1_opspam/eda_03_length_sources.png)

Hình 3.3 chỉ ra chênh lệch độ dài lớn giữa hai nguồn (trung vị 130 và 128 từ ở OpSpam so với 35 và 43 từ ở S2), trong khi nội bộ OpSpam có AUC độ dài chỉ 0,51 vì tác giả gốc chủ động khớp phân bố độ dài [2], củng cố quyết định chỉ huấn luyện Tầng 1 trên S2.

![Hình 3.4. Tần suất năm tín hiệu tâm lý ngôn ngữ của Ott trên 100 từ giữa lớp Giả và lớp Thật](../../06_Results/b3_eda/v1_opspam/eda_05_ott_signals.png)

Hình 3.4 xác nhận cả năm tín hiệu tâm lý ngôn ngữ của Ott [2] đều có ý nghĩa thống kê (Mann-Whitney) và cùng chiều bài báo gốc: bài giả dùng đại từ ngôi thứ nhất số ít nhiều hơn (4,70 so với 2,70 trên 100 từ), còn bài thật chứa nhiều từ chỉ không gian hơn (3,56 so với 2,22) và nhiều chữ số cụ thể hơn (2,39 so với 0,75).

![Hình 3.5. Các từ phân biệt lớp Giả và lớp Thật theo tỷ số log-odds có tiên nghiệm Dirichlet](../../06_Results/b3_eda/v1_opspam/eda_04_log_odds.png)

Ở mức từ vựng, phương pháp log-odds có tiên nghiệm Dirichlet [38] trên 1.971 từ (Hình 3.5) tách ra 158 từ nghiêng về lớp Giả (sở hữu cá nhân, tên thành phố, tính từ sang trọng) và 179 từ nghiêng về lớp Thật (vị trí, tầng phòng, đường phố), khẳng định yêu cầu bắt buộc chia tập tách biệt theo khách sạn để tránh học thuộc địa danh.

![Hình 3.6. Phân bố điểm cảm xúc VADER theo cực tính và nhãn đánh giá](../../06_Results/b3_eda/v1_opspam/eda_07_sentiment.png)

Hình 3.6 đối chiếu điểm cảm xúc VADER [37]: ở nhóm tích cực, hai lớp tương đồng (trung vị 0,976 so với 0,973), nhưng ở nhóm tiêu cực, bài giả chê bai cực đoan hơn rõ rệt (trung vị âm 0,140 so với dương 0,213 ở bài thật), gợi ý ưu tiên giám sát đánh giá tiêu cực một chiều và luôn phân rã kết quả Tầng 2 theo cực tính.

Cuối cùng, kiểm tra láng giềng gần nhất trên không gian TF-IDF ghi nhận độ tương đồng cosine tối đa chỉ 0,837 (xác nhận khử trùng triệt để), nhưng tỷ lệ láng giềng cùng nhãn chỉ đạt 70,0% ở OpSpam, còn trên Deception tỷ lệ cùng lĩnh vực lên tới 97,3% kèm đảo chiều tín hiệu không gian ở lĩnh vực bác sĩ, khẳng định cần các mô hình ngữ nghĩa sâu và đánh giá riêng khả năng chuyển miền ở các chương sau.
