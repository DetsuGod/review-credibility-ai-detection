# BÀI TẬP: PHÂN TÍCH DỮ LIỆU (GOM NHÓM VÀ XÁC ĐỊNH NGOẠI LAI)

| Mục thông tin | Chi tiết |
|:---|:---|
| Học phần | DS317 - Khai phá dữ liệu trong doanh nghiệp |
| Tên đề tài | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn) |
| Các thành viên | Huỳnh Văn Lên (24520948, 24520948@gm.uit.edu.vn)<br>Trần Duy Khánh (24520798, 24520798@gm.uit.edu.vn)<br>Vũ Đình Hải (24520444, 24520444@gm.uit.edu.vn)<br>Ngô Bảo Lâm (24520931, 24520931@gm.uit.edu.vn) |
| Mã nguồn minh chứng | `05_phan_tich.ipynb`, `cluster.py`, `04_phan_tich.py` |
| Ngày thực hiện | 13/12/2026 |

## 1. Mục tiêu và thiết lập khai thác dữ liệu không nhãn

Phân tích dữ liệu không nhãn trong đề tài hướng tới nguyên tắc hiểu cấu trúc phân bố bình thường của tập bài đánh giá nhằm phát hiện các mẫu bất thường, qua đó làm rõ dữ liệu văn bản tự nhóm theo quy luật nào trước khi đưa vào mô hình có giám sát. Nhóm triển khai độc lập trên ba phạm vi phù hợp với kiến trúc hai tầng: Phạm vi 1 là tập sản phẩm Amazon ở tầng một (28.259 mẫu huấn luyện, 6.057 mẫu thẩm định); Phạm vi 2 là tập khách sạn OpSpam ở tầng hai (959 mẫu huấn luyện, 319 mẫu thẩm định); Phạm vi 3 là tập đa lĩnh vực Deception ở tầng hai (1.701 mẫu huấn luyện, 566 mẫu thẩm định). Toàn bộ quá trình chỉ đọc tập huấn luyện và tập thẩm định với hạt giống cố định 317, tuyệt đối không mở tập kiểm thử.

Để bảo đảm tính thuần túy của học không giám sát, toàn bộ nhãn phân loại, tên khách sạn, cực tính cảm xúc và lĩnh vực đều bị loại khỏi bước gom cụm và chấm điểm ngoại lai, chỉ giữ lại phục vụ khâu đối chiếu đánh giá bên ngoài. Văn bản sau chuẩn hóa được biểu diễn bằng TF-IDF (1 đến 2 từ) kết hợp giảm chiều TruncatedSVD xuống 128 chiều và chuẩn hóa độ dài L2 khớp duy nhất trên tập huấn luyện (giải thích 14 phần trăm phương sai ở tầng một, 25 phần trăm ở OpSpam và 18 phần trăm ở Deception), kèm đối chiếu thêm biểu diễn nhúng câu all-MiniLM-L6-v2.

## 2. Lựa chọn thuật toán theo khung năm tiêu chí

Nhóm tiến hành so sánh bảy thuật toán tiêu biểu cho hai nhóm nhiệm vụ gom cụm (K-Means, GMM, Agglomerative Ward, HDBSCAN) và xác định ngoại lai (Isolation Forest, LOF chế độ novelty, quy tắc IQR của Tukey trên logarit độ dài văn bản). Việc lựa chọn thuật toán được đánh giá hệ thống dựa trên năm tiêu chí gồm thời gian ra đời, loại mô hình, ý tưởng cốt lõi, ưu điểm và nhược điểm kèm thời gian khớp thực tế đo trên OpSpam, như tổng hợp trong Bảng 1.

| Thuật toán | Thời gian ra đời | Loại mô hình | Ý tưởng cốt lõi | Ưu điểm | Nhược điểm |
|:---|:---|:---|:---|:---|:---|
| K-Means | 1957 / 1967 (Lloyd, MacQueen) | Gom cụm phân hoạch dựa trên tâm | Lặp gán điểm về tâm gần nhất và cập nhật tâm để cực tiểu tổng bình phương sai số; trên véctơ chuẩn hóa L2 tương đương gom theo độ tương đồng cosine | Tốc độ rất nhanh (0,076 giây), dễ giải thích, tạo trực tiếp khoảng cách tâm và gán được mẫu mới | Phải chọn trước số cụm k, giả định cụm dạng cầu kích thước gần đều, nhạy với khởi tạo |
| GMM | 1977 (Dempster, Laird, Rubin) | Gom cụm dựa trên mô hình xác suất | Xem dữ liệu là hỗn hợp k phân phối Gauss, ước lượng tham số bằng thuật toán EM để tính xác suất mềm thuộc từng cụm | Cung cấp xác suất mềm cho từng thành phần, mô tả được cụm hình elip, hỗ trợ chọn k theo chỉ số BIC | Chậm hơn K-Means, dễ suy biến ở số chiều cao, chỉ số BIC có thể giảm liên tục khi cỡ mẫu lớn |
| Agglomerative (Ward) | 1963 (Ward) | Gom cụm phân cấp gộp dần | Khởi đầu mỗi mẫu là một cụm rồi gộp dần cặp cụm làm tăng tổng bình phương sai số ít nhất, cắt cây phân cấp tại k | Không phụ thuộc khởi tạo ngẫu nhiên, kết quả tất định, thể hiện cấu trúc phân cấp lồng nhau | Tốn bộ nhớ bậc hai theo cỡ mẫu nên phải lấy mẫu trên tập lớn và không gán trực tiếp dữ liệu mới |
| HDBSCAN | 2013 (Campello và cộng sự) | Gom cụm phân cấp dựa trên mật độ | Dựng cây khoảng cách tiếp cận lõi, giữ các cụm bền vững nhất và tách vùng mật độ thấp thành nhiễu | Không cần chọn trước số cụm k, nhận diện cụm hình dạng bất kỳ và tự động đánh dấu nhiễu | Tốn bộ nhớ, trên không gian văn bản chiều cao thưa dễ dồn phần lớn điểm vào nhiễu và thiếu hàm dự đoán mới |
| Isolation Forest | 2008 (Liu, Ting, Zhou) | Ngoại lai bằng cây ngẫu nhiên | Điểm bất thường bị cô lập sau ít lần chia ngẫu nhiên hơn điểm bình thường; điểm số dựa trên độ sâu cô lập trung bình | Chạy nhanh (0,329 giây), thích nghi tốt với dữ liệu chiều cao và chấm điểm mẫu mới thuận lợi | Chủ yếu phát hiện bất thường toàn cục, cần chọn tỷ lệ ngoại lai và khó giải thích theo từng chiều |
| LOF (novelty) | 2000 (Breunig và cộng sự) | Ngoại lai dựa trên mật độ cục bộ | So sánh mật độ cục bộ của một điểm với mật độ của k láng giềng gần nhất; giá trị lớn hơn 1 thể hiện điểm thưa bất thường | Bắt tốt ngoại lai cục bộ giữa các vùng mật độ khác nhau; chế độ novelty chấm mẫu mới không gây rò rỉ | Độ phức tạp bậc hai theo khoảng cách, nhạy với số láng giềng và chậm khi chấm lô lớn |
| IQR (Tukey) | 1977 (Tukey) | Ngoại lai thống kê đơn biến | Đánh dấu điểm nằm ngoài khoảng [Q1 - 1,5·IQR; Q3 + 1,5·IQR] áp dụng trên logarit độ dài văn bản | Cực kỳ đơn giản, trực quan, không chịu hiệu ứng che lấp như chuẩn hóa Z-score | Chỉ xét một biến đơn lẻ nên bất thường độ dài không đồng nghĩa với bài viết giả mạo |

*Bảng 1. So sánh bảy thuật toán gom nhóm và phát hiện ngoại lai theo khung năm tiêu chí*

Từ Bảng 1, K-Means và GMM được chọn làm hai thuật toán gom cụm chính vì hỗ trợ gán nhãn và tính khoảng cách hoặc xác suất mềm trực tiếp trên dữ liệu thẩm định mới, trong khi Isolation Forest, LOF và IQR đảm nhận vai trò phát hiện ngoại lai đa góc nhìn (toàn cục, cục bộ và đơn biến độ dài).

## 3. Đánh giá kết quả gom cụm theo bốn góc nhìn

### 3.1. Lựa chọn số cụm và đánh giá nội bộ

Nhóm khảo sát số cụm k từ 4 đến 10 theo nhu cầu phân khúc kiểm duyệt, kết hợp kiểm tra độ ổn định bằng chỉ số ARI nhỏ nhất qua năm hạt giống ngẫu nhiên trên 80 phần trăm mẫu huấn luyện và chỉ số Silhouette cosine. Kết quả chọn được k bằng 9 cho tầng một (ARI ổn định 0,693), k bằng 4 cho tầng hai OpSpam (ARI ổn định 0,339) và k bằng 4 cho tầng hai Deception (ARI ổn định 0,853). Hình 1 minh họa bốn đường cong chọn số cụm trên OpSpam gồm khuỷu tay SSE, Silhouette cosine, độ ổn định ARI qua 5 hạt giống và BIC của GMM.

![Hình 1. Các tiêu chí lựa chọn số cụm k trên tập khách sạn OpSpam](hinh/chon_k_opspam.png)

Đối chiếu chất lượng nội bộ giữa năm cấu hình gom cụm (bốn thuật toán trên TF-IDF kết hợp SVD và K-Means trên biểu diễn MiniLM) qua Silhouette cosine và chỉ số Davies-Bouldin được trình bày trong Bảng 2.

| Thuật toán gom cụm | Tầng 1 S2 (Silhouette; DB) | Tầng 2 OpSpam (Silhouette; DB) | Tầng 2 Deception (Silhouette; DB) |
|:---|:---:|:---:|:---:|
| K-Means (TF-IDF + SVD) | 0,045; 4,29 | 0,021; 6,55 | 0,064; 5,08 |
| GMM (TF-IDF + SVD) | 0,005; 5,43 | 0,003; 7,74 | 0,054; 6,12 |
| Agglomerative (Ward) | 0,039; 3,97 | 0,024; 6,13 | 0,069; 4,04 |
| HDBSCAN | 0,150 (3 cụm, nhiễu 68%) | 0 cụm (nhiễu 100%) | 0,080 (2 cụm, nhiễu 35%) |
| K-Means (MiniLM) | 0,086; 4,26 | 0,115; 3,86 | 0,194; 2,73 |

*Bảng 2. Kết quả đánh giá nội bộ năm cấu hình gom cụm trên ba phạm vi dữ liệu*

Số liệu ở Bảng 2 cho thấy chỉ số Silhouette của dữ liệu văn bản chiều cao ở mức thấp (dưới 0,20), phù hợp với đặc tính thưa của không gian ngôn ngữ. Biểu diễn nhúng ngữ nghĩa MiniLM tạo ra các cụm gọn hơn so với TF-IDF kết hợp SVD trên cả ba phạm vi. Trong khi đó, HDBSCAN dồn tới 100 phần trăm mẫu OpSpam vào nhiễu, khẳng định thuật toán thuần mật độ không phù hợp với véctơ văn bản chiều cao.

### 3.2. Đánh giá bên ngoài và trực quan hóa không gian cụm

Để kiểm chứng xem các cụm không giám sát thực sự tách theo nhãn gian lận hay theo chủ đề văn bản, nhóm tính chỉ số ARI và NMI giữa nhãn cụm với nhãn phân loại cùng các biến cấu trúc bên ngoài (danh mục sản phẩm, tên khách sạn, cực tính cảm xúc, lĩnh vực). Kết quả được tổng hợp trong Bảng 3.

| Phạm vi và thuật toán | So với nhãn phân loại (ARI; NMI) | So với danh mục / khách sạn / lĩnh vực (ARI; NMI) | So với cực tính cảm xúc (ARI; NMI) |
|:---|:---:|:---:|:---:|
| Tầng 1 S2 (K-Means TF-IDF) | 0,054; 0,089 | Danh mục: 0,137; 0,271 | Không áp dụng |
| Tầng 1 S2 (K-Means MiniLM) | 0,003; 0,004 | Danh mục: 0,423; 0,530 | Không áp dụng |
| Tầng 2 OpSpam (K-Means) | 0,008; 0,010 | Khách sạn: 0,000; 0,010 | 0,293; 0,301 |
| Tầng 2 OpSpam (Ward) | 0,028; 0,030 | Khách sạn: 0,010; 0,061 | 0,458; 0,423 |
| Tầng 2 Deception (K-Means) | 0,001; 0,002 | Lĩnh vực: 0,548; 0,743 | 0,261; 0,365 |
| Tầng 2 Deception (Ward) | 0,001; 0,009 | Lĩnh vực: 0,947; 0,892 | -0,024; 0,205 |

*Bảng 3. Đánh giá bên ngoài mức độ trùng khớp của cụm với nhãn và thuộc tính chủ đề*

Kết quả Bảng 3 rút ra phát hiện rất rõ ràng: ở cả ba phạm vi, cụm văn bản hầu như không trùng khớp với nhãn gian lận (ARI theo nhãn đều không quá 0,054). Thay vào đó, học không giám sát tách dữ liệu theo chủ đề và sắc thái văn bản: tầng một tách theo danh mục sản phẩm (MiniLM đạt NMI 0,530), OpSpam tách theo cực tính khen chê (Ward đạt ARI 0,458) mà không làm lộ tên khách sạn (ARI tối đa 0,010), còn Deception tách gần như tuyệt đối theo ba lĩnh vực dịch vụ (Ward đạt ARI 0,947). Hình 2 minh họa trực quan trên không gian chiếu PCA hai chiều của OpSpam, cho thấy bốn cụm K-Means chia vùng liên tục trong khi hai nhãn Thật và Giả đan xen chặt chẽ vào nhau.

![Hình 2. Trực quan hóa PCA hai chiều cụm K-Means, HDBSCAN và nhãn thật trên OpSpam](hinh/pca_2d_opspam.png)

### 3.3. Đánh giá theo góc nhìn nghiệp vụ

Dù không tách thẳng được hai lớp Thật và Giả, phân tích hồ sơ từng cụm lại mang đến hiểu biết nghiệp vụ hữu ích cho bộ phận kiểm duyệt. Bảng 4 trình bày hồ sơ bốn cụm K-Means trên tập khách sạn OpSpam (nền tỷ lệ bài giả là 50 phần trăm).

| Mã cụm | Số lượng bài | Tỷ lệ bài Giả | Cực tính chủ đạo | Các từ khóa đặc trưng |
|:---:|---:|---:|:---|:---|
| Cụm 0 | 244 | 42 phần trăm | Tiêu cực (58 phần trăm) | the, is, you, hotel, are |
| Cụm 1 | 213 | 62 phần trăm | Tiêu cực (84 phần trăm) | was, my, me, room |
| Cụm 2 | 173 | 53 phần trăm | Tiêu cực (87 phần trăm) | we, our, were, us |
| Cụm 3 | 329 | 47 phần trăm | Tích cực (97 phần trăm) | great, very, hotel |

*Bảng 4. Hồ sơ nghiệp vụ bốn cụm K-Means trên tập đánh giá khách sạn OpSpam*

Bảng 4 cho thấy Cụm 1 tập trung mạnh các đại từ ngôi thứ nhất số ít ("my", "me") đạt tỷ lệ bài giả cao nhất là 62 phần trăm, khớp với đặc trưng tâm lý ngôn ngữ của người viết giả. Tương tự ở tầng một, cụm chứa khuôn mẫu câu lặp lại "the only problem is" có tỷ lệ bài AI lên tới 95 phần trăm (nền 50 phần trăm), phản ánh dấu vết sinh văn bản lặp cấu trúc của mô hình GPT-2.

## 4. Đánh giá xác định ngoại lai và kết luận

Ba phương pháp phát hiện ngoại lai gồm Isolation Forest, LOF (chế độ novelty) và khoảng cách đến tâm K-Means được chấm điểm ngoài mẫu trên tập huấn luyện và đối chiếu với hai đích kiểm tra: khả năng phát hiện bài gian lận và khả năng bắt các mẫu nghi sai nhãn từ phân tích chất lượng dữ liệu. Kết quả được tổng hợp trong Bảng 5.

| Phạm vi dữ liệu | Phương pháp phát hiện ngoại lai | AUC theo nhãn gian lận | AUC theo mẫu nghi sai nhãn |
|:---|:---|---:|---:|
| Tầng 1 S2 | Isolation Forest | 0,502 | 0,651 |
| Tầng 1 S2 | LOF (novelty) | 0,416 | 0,537 |
| Tầng 1 S2 | Khoảng cách tâm K-Means | 0,587 | 0,679 |
| Tầng 2 OpSpam | Isolation Forest | 0,518 | 0,563 |
| Tầng 2 OpSpam | LOF (novelty) | 0,524 | 0,542 |
| Tầng 2 OpSpam | Khoảng cách tâm K-Means | 0,510 | 0,572 |
| Tầng 2 Deception | Isolation Forest | 0,550 | 0,579 |
| Tầng 2 Deception | LOF (novelty) | 0,591 | 0,587 |
| Tầng 2 Deception | Khoảng cách tâm K-Means | 0,552 | 0,565 |

*Bảng 5. Hiệu quả phát hiện bài gian lận và mẫu nghi sai nhãn của ba phương pháp ngoại lai*

Số liệu ở Bảng 5 khẳng định hai kết luận quan trọng. Thứ nhất, các điểm ngoại lai trong không gian văn bản hầu như không đồng nghĩa với đánh giá giả hay văn bản AI (AUC theo nhãn chỉ dao động từ 0,416 đến 0,591), vì cả người viết giả lẫn mô hình AI đều cố tình bắt chước văn phong phổ thông để hòa lẫn vào tập bình thường. Thứ hai, khoảng cách tâm K-Means và Isolation Forest lại bắt nhóm mẫu nghi sai nhãn tốt hơn đáng kể so với ngẫu nhiên (đạt AUC 0,679 ở tầng một, với nhóm 1 phần trăm xa tâm nhất có mật độ nghi sai cao gấp 4,4 lần mức nền). Về mặt ứng dụng, điểm ngoại lai không nên dùng để tự động chặn bài mà phù hợp làm tín hiệu ưu tiên đưa các mẫu bất thường vào hàng đợi hậu kiểm nhãn và làm đặc trưng liên tục chuyển sang bài toán đánh giá làm giàu dữ liệu.
