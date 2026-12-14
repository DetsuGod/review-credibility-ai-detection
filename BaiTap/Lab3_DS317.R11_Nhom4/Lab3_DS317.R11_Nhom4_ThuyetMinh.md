# THUYẾT MINH ĐỀ TÀI ĐỒ ÁN MÔN HỌC DS317

## Phần A. Thông tin hành chính

| Mục | Nội dung |
|:---|:---|
| Tên đề tài (tiếng Việt) | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Tên đề tài (tiếng Anh) | Credibility Analysis and AI-Generated Content Detection in Online Reviews |
| Nhóm thực hiện | Nhóm 4, Lớp DS317.R11<br>Huỳnh Châu Kiệt, 24520899, 24520899@gm.uit.edu.vn (Nhóm trưởng, Tổng hợp & Làm giàu)<br>Huỳnh Văn Lên, 24520948, 24520948@gm.uit.edu.vn (Dữ liệu, EDA, CLDL & Gom cụm)<br>Trần Duy Khánh, 24520798, 24520798@gm.uit.edu.vn (Kiến trúc BI, ML/DL Tầng 2 & Giám sát)<br>Vũ Đình Hải, 24520444, 24520444@gm.uit.edu.vn (Khảo sát, Transformer & LLM)<br>Ngô Bảo Lâm, 24520931, 24520931@gm.uit.edu.vn (Pipeline, Đánh giá, Test & Demo) |
| Nhóm trưởng | Huỳnh Châu Kiệt, 24520899, 24520899@gm.uit.edu.vn, SĐT: 0934727105 |
| Giảng viên hướng dẫn | ThS. Nguyễn Thị Anh Thư |
| Thời gian thực hiện | Từ 01/12/2026 đến 25/01/2027 (08 tuần) |

## Phần B. Nội dung chuyên môn

### Mục 1. Bối cảnh và lý do chọn đề tài

Trên các nền tảng thương mại điện tử và dịch vụ trực tuyến (khách sạn, nhà hàng, phòng khám), bài đánh giá của khách hàng đóng vai trò then chốt trong quyết định mua sắm và lựa chọn dịch vụ. Tuy nhiên, sự bùng nổ của hai nguồn đánh giá sai lệch gồm bài đánh giá giả do người viết thuê tạo ra và bài đánh giá sinh tự động bằng các mô hình ngôn ngữ lớn (AI) đang làm suy giảm nghiêm trọng độ tin cậy của hệ thống. Hiện nay, quy trình kiểm duyệt thủ công kết hợp các luật lọc từ khóa cố định không theo kịp khối lượng đánh giá tiếp nhận theo lô hằng ngày; khi mô phỏng bằng quy tắc dựa trên mật độ đại từ ngôi thứ nhất trên tập khách sạn OpSpam, tỷ lệ bỏ sót bài giả lên tới 37,50% trong khi tỷ lệ chặn nhầm bài thật lên tới 45,28%.

Hậu quả của hai loại sai sót trong kiểm duyệt mang tính bất đối xứng rõ rệt: bỏ sót bài gian lận làm người tiêu dùng bị dẫn dắt sai lệch và xói mòn niềm tin dài hạn, nhưng chặn nhầm bài đánh giá thật của khách hàng lại gây khiếu nại tức thì và mất người dùng ngay lập tức. Khai phá dữ liệu văn bản kết hợp học máy có giám sát và kiểm soát ngưỡng quyết định là hướng tiếp cận phù hợp nhất vì cho phép tự động sàng lọc lô đánh giá lớn chỉ từ nội dung văn bản (không phụ thuộc siêu dữ liệu tài khoản độc quyền), tách riêng hai dạng gian lận và khống chế chặt trần tỷ lệ tố oan khách hàng thật.

### Mục 2. Mục tiêu đề tài

Mục tiêu tổng quát của đề tài là xây dựng hệ thống phân loại phân cấp hai tầng thuần văn bản có khả năng phát hiện chính xác bài đánh giá do AI tạo sinh và bài đánh giá giả do con người viết, kèm cơ chế vùng xám kiểm duyệt và giám sát độ trôi phân phối trong vận hành thực tế.

Mục tiêu tổng quát được cụ thể hóa thành bốn mục tiêu đo lường được gắn với các sản phẩm bàn giao rõ ràng: (1) Hoàn thiện bộ dữ liệu sạch đã chuẩn hóa, khử trùng lặp, chia tập chống rò rỉ theo thực thể khách sạn và đánh giá đầy đủ 6 khía cạnh chất lượng dữ liệu (bàn giao mã nguồn tiền xử lý và báo cáo CLDL); (2) Xây dựng và đánh giá hệ thống phân loại hai tầng thuần văn bản vượt mốc cơ sở hồi quy logistic (0,7401), đạt Macro-F1 ba lớp tối thiểu 0,85, độ phủ lớp Người-Giả từ 80% trở lên và giữ tỷ lệ tố oan (FPR) tối đa 10% trên tập kiểm chuẩn OpSpam (bàn giao mô hình và nhật ký thực nghiệm); (3) Kiểm chứng định lượng nhánh phân tích không giám sát và làm giàu dữ liệu thuần văn bản qua bốn cổng kiểm định chống rò rỉ, đồng thời đánh giá khả năng chuyển lĩnh vực sang nhà hàng và bác sĩ (bàn giao báo cáo thực nghiệm 5 hạt giống); (4) Đóng gói ứng dụng demo tương tác trên nền web tích hợp kiểm duyệt đơn lẻ, xử lý lô, bảng điều khiển chỉ số nghiệp vụ và giám sát độ trôi PSI (bàn giao ứng dụng demo và báo cáo đồ án).

### Mục 3. Phát biểu bài toán khai phá dữ liệu

Đề tài thuộc nhóm bài toán phân loại có giám sát phân cấp ba lớp (kết hợp bài toán bổ trợ gom cụm, phát hiện ngoại lai và hồi quy cực tính ở nhánh phân tích và làm giàu dữ liệu). Bài toán được phát biểu theo cấu trúc chuẩn như sau:

- Cho trước: Tập văn bản đánh giá tiếng Anh công khai gồm 40.432 bài đánh giá sản phẩm (AI và Người), 1.600 bài đánh giá khách sạn OpSpam (Người-Thật và Người-Giả, chia tách theo 12/4/4 khách sạn) và 2.836 bài đa lĩnh vực Deception dùng kiểm định ngoài miền độc lập.
- Cần tìm: Hàm phân loại phân cấp hai tầng xác định mỗi bài đánh giá thuộc một trong ba lớp gồm AI (do trí tuệ nhân tạo tạo sinh), Người-Giả (do con người viết giả) hoặc Người-Thật (do khách hàng thật viết).
- Đầu vào của mô hình: Nội dung văn bản thuần sau chuẩn hóa (UTF-8, giải mã HTML, gộp khoảng trắng) cho cả hai tầng; riêng tầng hai kết hợp thêm 12 đặc trưng tâm lý ngôn ngữ trích trực tiếp từ văn bản. Mọi cột siêu dữ liệu có nguy cơ lộ nguồn hay lộ nhãn bị cấm đưa vào mô hình.
- Đầu ra của mô hình: Xác suất tầng một thuộc lớp AI và xác suất tầng hai thuộc lớp Người-Giả nằm trong đoạn [0, 1], nhãn phân loại ba lớp cuối cùng cùng khuyến nghị hành động Đăng, Hàng đợi kiểm duyệt (vùng xám ±0,05 quanh ngưỡng) hoặc Chặn kèm giải thích cục bộ.
- Ràng buộc: Tỷ lệ tố oan (FPR) trên Người-Thật không quá 10% trên OpSpam; FPR tầng một trên văn bản người viết ngoài miền không quá 1%; huấn luyện trên GPU Kaggle T4 miễn phí, suy luận lô hằng ngày trên CPU dưới 3 phút; tái lập với hạt giống 317 (và 5 hạt giống 2026 đến 2030 khi so sánh); khóa tập kiểm thử chỉ mở duy nhất một lần.
- Ngoài phạm vi: Đánh giá không phải tiếng Anh, văn bản sinh bởi các mô hình thế hệ mới từ GPT-4 trở đi, phân tích đồ thị mạng lưới tài khoản và yêu cầu phản hồi thời gian thực mức mili giây.

### Mục 4. Tổng quan các công trình liên quan

Nhóm đã khảo sát 46 công trình học thuật và chọn lọc bảy nghiên cứu tiêu biểu nhất liên quan trực tiếp đến hai tầng phân loại để đối chiếu phương pháp, dữ liệu, kết quả và hạn chế như tổng hợp trong Bảng 1.

| Công trình | Dữ liệu và phạm vi | Phương pháp chính | Kết quả chính | Hạn chế còn tồn tại |
|:---|:---|:---|:---|:---|
| Ott và cộng sự [1] | OpSpam 1.600 bài khách sạn | Đặc trưng n-gram, tâm lý ngôn ngữ và SVM | Độ chính xác 89,8% khi tách khách sạn | Chưa xét lớp AI và chuyển lĩnh vực |
| Li và cộng sự [2] | Deception 2.836 bài đa miền | Mô hình chủ đề SAGE và đặc trưng tổng quát | Suy giảm mạnh ở lĩnh vực bác sĩ | Chưa khai thác biểu diễn sâu từ LLM |
| Salminen và cộng sự [3] | Fake Reviews 40.432 bài sản phẩm | Tinh chỉnh RoBERTa phân loại AI và Người | Độ chính xác khoảng 96% | Không phân tách lớp Người-Giả |
| Mohawesh và cộng sự [4] | OpSpam và Deception | RoBERTa kết hợp mạng LSTM tăng cường | F1 đạt 94 đến 95% trên OpSpam | Chia ngẫu nhiên 80/20 gây lộ tên khách sạn |
| Geetha và cộng sự [5] | Đánh giá sàn thương mại | Tinh chỉnh DeBERTa-v3 | Vượt chuẩn BERT và BiLSTM | Chưa đặt trần FPR và hàng đợi vùng xám |
| Miah và cộng sự [6] | Văn bản lừa dối đa nguồn | Tinh chỉnh LLM bằng kỹ thuật LoRA | Nâng cao năng lực tổng quát hóa | Chưa ghép tín hiệu tâm lý ngôn ngữ |
| Chen và cộng sự [7] | Văn bản ngắn do AI tạo sinh | DeBERTa-v3 với hàm mất mát CoCoDet | Tăng độ chính xác trên câu ngắn | Chỉ giải quyết tầng một |

*Bảng 1. Tổng quan bảy công trình nghiên cứu liên quan trực tiếp đến đề tài*

Từ Bảng 1, đề tài tập trung giải quyết ba khoảng trống chính: (1) Hợp nhất bài toán phát hiện văn bản AI và đánh giá giả do người viết vào một kiến trúc hai tầng thống nhất, thay vì xử lý tách rời; (2) Siết chặt chia tách theo thực thể khách sạn và thuần văn bản để loại bỏ rò rỉ thông tin tên thực thể; (3) Kết hợp hiệu chuẩn xác suất với trần FPR tối đa 10%, vùng xám kiểm duyệt và giám sát độ trôi PSI khép kín.

### Mục 5. Mô tả dữ liệu

Tổng hợp đầy đủ sáu thành phần mô tả tài sản dữ liệu theo yêu cầu (kèm bảng kiểm kê 7 tiêu chí và từ điển dữ liệu chi tiết từng cột trong tệp `Lab3_DS317.R11_Nhom4_DataInventory.xlsx`) được trình bày tại Bảng 2.

| Thành phần | Nội dung mô tả tổng hợp |
|:---|:---|
| Nguồn dữ liệu | Ba nguồn công khai: OpSpam v1.4 (https://myleott.com/op_spam_v1.4.zip, CC BY-NC-SA 3.0, 05/12/2026), Deception (https://deception-archive.net/datasets/li-2014, công khai học thuật, 06/12/2026) và Fake Reviews (https://osf.io/tyue9/, CC-BY 4.0, 03/12/2026). |
| Quy mô | OpSpam gồm 1.600 tệp TXT (1,17 MB nén); Deception gồm 2.836 dòng x 14 cột (2,45 MB, trong đó 1.600 mẫu trùng OpSpam); Fake Reviews gồm 40.432 dòng x 4 cột (15,32 MB). Không có ngày đăng từng bài (thu thập giai đoạn 2011 đến 2019). |
| Từ điển dữ liệu | Lược đồ hợp nhất gồm 13 trường chính (mã bài viết, văn bản `text`, nhãn gốc, nhãn tầng 1, nhãn tầng 2, nhãn 3 lớp, nguồn, thực thể khách sạn/danh mục, cực tính, kiểu người viết, điểm sao, lĩnh vực, mã phân đoạn); chi tiết đầy đủ tại tệp DataInventory.xlsx. |
| Biến mục tiêu | Tầng 1: AI (20.157) so với Người (20.215) trên S2. Tầng 2: Người-Giả (800) so với Người-Thật (796) trên OpSpam; Deception gồm 1.636 Giả và 1.196 Thật sau lọc trùng. Đánh giá 3 lớp loại nhóm người viết S2 vì không có nhãn thật/giả. |
| Chất lượng dữ liệu | Đo bằng 25 quy tắc trên 6 khía cạnh: trước xử lý Dataset 1 đạt Độ đầy đủ 0,8397, Tính hợp lệ 0,9274, Tính nhất quán 0,7595 và 1 lỗi chặn rò rỉ cột kiểu người viết (Q-19); sau 4 bước làm sạch và cổng chặn siêu dữ liệu, Tính hợp lệ đạt 0,9999, Tính duy nhất 1,0000, Tính nhất quán 0,9996 và 0 lỗi chặn. |
| Khảo sát ban đầu | Hai phát hiện chính từ EDA: (a) văn bản S2 ngắn hơn hẳn OpSpam (trung vị 35 đến 43 từ so với 128 đến 130 từ) tạo nguy cơ lệch lĩnh vực nếu trộn phẳng; (b) đánh giá giả dùng đại từ ngôi thứ nhất số ít nhiều hơn đánh giá thật. |

*Bảng 2. Mô tả sáu thành phần cốt lõi của tài sản dữ liệu nghiên cứu*

Hình 1 minh họa sự chênh lệch rõ rệt về phân bố độ dài văn bản giữa nguồn sản phẩm S2 và nguồn dịch vụ OpSpam (nguyên nhân buộc nhóm tách kiến trúc hai tầng), trong khi Hình 2 cho thấy sự cải thiện đồng bộ của sáu khía cạnh chất lượng dữ liệu sau các bước làm sạch.

![Hình 1. Phân bố độ dài văn bản giữa nguồn sản phẩm S2 và nguồn khách sạn OpSpam trên tập huấn luyện](../../06_Results/b3_eda/v1_opspam/eda_03_length_sources.png)

![Hình 2. Diễn biến sáu khía cạnh chất lượng dữ liệu trước và sau cải thiện trên Dataset 1](../../06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png)

### Mục 6. Phương pháp tiền xử lý dữ liệu

Quy trình tiền xử lý được thiết kế nhất quán giữa huấn luyện và suy luận theo nguyên tắc tuyệt đối không chỉnh sửa nhãn gốc. Thứ nhất, về xử lý lỗi định dạng và trùng lặp: toàn bộ văn bản đi qua bước giải mã thực thể HTML, chuẩn hóa Unicode NFC, gộp khoảng trắng đôi và chuẩn hóa dấu nháy cong (xử lý dứt điểm 21.180 dòng vi phạm ở S2), đồng thời hài hòa hậu tố `_5` của tên danh mục; tiếp đó loại bỏ bản ghi trùng chính xác và gần trùng bằng MinHash 5 từ (ngưỡng Jaccard 0,9, hạt giống 317), loại 4 bài ở OpSpam, 4 bài ở Deception và 60 bài ở S2. Thứ hai, về xử lý giá trị khuyết và ngoại lai: cột cực tính khuyết trên S2 chỉ dùng cho thống kê mô tả (suy từ điểm sao để giảm rò rỉ nguồn) và bị chặn hoàn toàn khỏi mô hình; ngoại lai độ dài văn bản được phát hiện bằng quy tắc IQR và không xóa mẫu để bảo toàn phân bố thực tế. Thứ ba, về mất cân bằng lớp và lựa chọn đặc trưng: ở tầng hai Deception áp dụng cân bằng trọng số lớp hoặc hàm mất mát Focal bất đối xứng để phạt nặng lỗi tố oan; mọi bước biến đổi (TF-IDF, giảm chiều SVD 128, gom cụm K-Means/GMM, chuẩn hóa đặc trưng) chỉ khớp trên tập huấn luyện và chỉ trích đặc trưng từ văn bản thuần.

### Mục 7. Phương pháp khai phá dữ liệu dự kiến

Nhóm thử nghiệm có hệ thống bốn họ phương pháp đại diện từ mô hình cơ sở cổ điển đến mô hình ngôn ngữ lớn, như đối chiếu trong Bảng 3.

| Phương pháp | Ý tưởng cốt lõi | Ưu điểm | Nhược điểm | Độ phức tạp & Lý do phù hợp |
|:---|:---|:---|:---|:---|
| TF-IDF + Hồi quy Logistic (Baseline) | Biểu diễn n-gram (1 đến 2 từ) và học siêu phẳng tuyến tính cực tiểu hàm mất mát logarit | Huấn luyện rất nhanh trên CPU (< 2 giây), dễ giải thích trọng số từ, dễ tái lập | Không nắm bắt tốt ngữ nghĩa sâu và suy giảm khi chuyển lĩnh vực | O(N·d) tuyến tính; làm mốc cơ sở bắt buộc và vận hành demo CPU nhẹ |
| Calibrated LinearSVC / HistGBDT | Học biên cực đại tuyến tính kèm hiệu chuẩn xác suất sigmoid hoặc cây tăng cường gradient trên SVD | Cải thiện biên phân loại và độ hiệu chuẩn xác suất so với baseline tuyến tính | Phụ thuộc đặc trưng thủ công, mất thông tin khi nén chiều SVD | Nhanh trên CPU; làm nhóm đối chứng học máy cổ điển mạnh |
| DeBERTa-v3-base (Transformer) | Cơ chế chú ý tách biệt nội dung và vị trí tiền huấn luyện trên kho văn bản lớn | Hiểu ngữ cảnh sâu, nhận diện rất mạnh văn bản AI ở tầng một (Macro-F1 trên 0,98) | Cần GPU để tinh chỉnh, độ trễ suy luận cao hơn học máy cổ điển | O(L^2) theo độ dài chuỗi; phù hợp làm bộ phân loại chính tầng một |
| Qwen2.5-3B rsLoRA + Hợp nhất có cổng 12 đặc trưng Ott | Tinh chỉnh tham số thấp 4-bit mô hình ngôn ngữ 3 tỷ tham số, kết hợp cổng học tự động với 12 đặc trưng tâm lý ngôn ngữ và hàm mất mát bất đối xứng | Khai thác đồng thời ngữ nghĩa sâu và tín hiệu tâm lý bất biến miền, cắt giảm mạnh FPR khi chuyển lĩnh vực | Yêu cầu GPU T4 và quy trình hiệu chuẩn nhiệt độ ngoài mẫu | Tiết kiệm VRAM nhờ QLoRA 4-bit; phù hợp nhất làm bộ phân loại chính tầng hai |

*Bảng 3. So sánh bốn họ phương pháp khai phá dữ liệu dự kiến thử nghiệm trong đồ án*

Về chiến lược tinh chỉnh siêu tham số và công cụ: nhóm sử dụng thư viện `scikit-learn`, `lightgbm`, `optuna`, `PyTorch`, `transformers` và `peft`; tối ưu siêu tham số trên kiểm chứng chéo 5 phân đoạn (hoặc 4 phân đoạn tách khách sạn trên OpSpam), sau đó hiệu chuẩn nhiệt độ xác suất và quét lưới cặp ngưỡng tầng một, tầng hai trên dự đoán ngoài mẫu để thỏa mãn trần FPR tối đa 10%.

### Mục 8. Kịch bản thực nghiệm và tiêu chí đánh giá

Quy trình chia dữ liệu khóa chặt bằng mã băm SHA-256 theo ba quy tắc: (a) OpSpam chia theo thực thể khách sạn (12 khách sạn huấn luyện: 959 bài; 4 khách sạn thẩm định: 319 bài; 4 khách sạn kiểm thử: 318 bài); (b) S2 chia theo nhóm văn bản (28.259 / 6.057 / 6.056 bài); (c) Deception đo riêng (1.701 / 566 / 565 bài) cùng phép thử chéo miền trên 247 bài ngoài OpSpam. Tập kiểm thử được niêm phong chỉ mở duy nhất một lần cho hệ thống cuối cùng. Mọi so sánh mô hình chạy trên 5 hạt giống (2026 đến 2030) và kiểm định bằng bootstrap ghép cặp phân tầng 2.000 lần (hạt giống 317).

Do tập thẩm định ba lớp có tới 90,46% bài AI (3.024/3.343 mẫu), nhóm không dùng Accuracy đơn lẻ mà chốt hệ độ đo kỹ thuật và quy đổi sang giá trị nghiệp vụ kèm ngưỡng chấp nhận trong Bảng 4.

| Mã | Độ đo kỹ thuật | Lý do lựa chọn | Quy đổi độ đo nghiệp vụ | Ngưỡng chấp nhận |
|:---|:---|:---|:---|:---|
| KPI-01 | Macro-F1 ba lớp toàn đường ống | Cân bằng trọng số ba lớp, tránh ảo giác điểm cao do lớp AI chiếm 90,46% | Chất lượng phân loại tổng thể cân bằng cả ba nhánh xử lý | Tối thiểu 0,85 (vượt mốc cơ sở 0,7401 ít nhất 11 điểm %) |
| KPI-02 | Độ phủ (Recall) lớp Người-Giả | Đo trực tiếp năng lực bắt bài giả do người viết | Tỷ lệ bài gian lận bị bỏ sót lọt lên sàn dưới 20% | Sàn bắt buộc từ 80% (mục tiêu từ 85%) |
| KPI-03 | Tỷ lệ tố oan (FPR) trên Người-Thật | Kiểm soát trực tiếp rủi ro chặn nhầm khách hàng thật | Giảm khiếu nại và tổn thất mất khách hàng tức thời | Tối đa 10,0% (giảm mạnh từ mốc cơ sở 15,72%) |
| KPI-04 | F1 lớp AI và FPR tầng một ngoài miền | Ngăn bài AI lọt xuống tầng hai và không tố oan bài dịch vụ | Bảo đảm độ sạch của bộ lọc tự động tầng đầu | F1 lớp AI từ 0,95; FPR ngoài miền tối đa 1,0% |
| Bổ trợ | ECE và kích thước hàng đợi vùng xám | Đo độ tin cậy xác suất và tải công việc nhân sự | Khối lượng bài cần kiểm duyệt viên rà soát mỗi ngày | ECE không quá 0,05; Hàng đợi không quá 20% lô |

*Bảng 4. Bảng độ đo kỹ thuật, quy đổi giá trị nghiệp vụ và ngưỡng chấp nhận đề tài*

### Mục 9. Sản phẩm dự kiến và phương án ứng dụng

Sản phẩm bàn giao của đồ án gồm năm nhóm: (1) Kho mã nguồn tái lập hoàn chỉnh kèm bộ kiểm thử tự động; (2) Các mô hình đã huấn luyện và tệp khóa mã băm checkpoint; (3) Báo cáo đồ án đầy đủ và nhật ký thực nghiệm; (4) Ứng dụng web demo Streamlit gồm 6 trang chức năng (dự đoán đơn lẻ có giải thích cục bộ, xử lý lô CSV kèm hàng đợi vùng xám, kiểm chứng độ đo kiểm thử, bảng điều khiển BI và CLDL, phân tích làm giàu dữ liệu và giám sát độ trôi); (5) Bộ slide và video trình diễn.

Trong vận hành hằng ngày, lô đánh giá mới đi qua cổng kiểm định chất lượng dữ liệu 6 khía cạnh và kiểm tra độ trôi PSI; các bài đạt chuẩn đi vào đường ống hai tầng để tự động Đăng bài Người-Thật chắc chắn, Chặn bài AI hoặc Người-Giả chắc chắn và đẩy các ca nằm trong vùng xám (±0,05 quanh ngưỡng) vào Hàng đợi kiểm duyệt ưu tiên kèm giải thích lý do. Hệ thống tích hợp kế hoạch giám sát 6 chế độ lỗi (rò rỉ thời gian, thiếu/bất nhất nguồn, trôi phân phối LLM mới, lệch tỷ lệ nền, lệch lĩnh vực và ngụy trang nhân viên) với ngưỡng cảnh báo PSI (vàng 0,10, đỏ 0,25) và quy trình huấn luyện lại song song Champion và Challenger trong 14 ngày.

### Mục 10. Kế hoạch thực hiện

Kế hoạch thực hiện đồ án kéo dài 8 tuần được phân rã chi tiết theo từng tuần, người phụ trách chính, sản phẩm đầu ra và mốc nghiệm thu trong Bảng 5.

| Tuần | Nội dung công việc chính | Người phụ trách | Sản phẩm đầu ra | Mốc nghiệm thu |
|:---:|:---|:---|:---|:---|
| Tuần 1 | Rà soát tài sản dữ liệu, khảo sát tổng quan, chốt kiến trúc hệ thống và đăng ký trước KPI | Kiệt, Hải, Khánh, Lâm | Kế hoạch, bảng kiểm kê, `PRE_REGISTRATION` | Chốt dữ liệu và 4 KPI |
| Tuần 2 | Tiền xử lý, chia tập khóa hash 12/4/4, EDA, đo lường 6 khía cạnh CLDL và hoàn thiện Đề xuất đề tài | Lên, Kiệt | Tập dữ liệu sạch, báo cáo EDA, CLDL, Thuyết minh | 0 lỗi chặn CLDL, duyệt Thuyết minh |
| Tuần 3 | Huấn luyện baseline TF-IDF+LR, học máy cổ điển tầng 1 và tầng 2, dựng khung Pipeline hai tầng | Lâm, Khánh | Baseline CPU, `TwoTierPipeline`, báo cáo cơ sở | Tái lập seed 317, kiểm thử PASS |
| Tuần 4 | Phân tích gom cụm, ngoại lai, xây dựng đặc trưng làm giàu và đánh giá Raw so với Raw + Làm giàu | Lên, Kiệt | Báo cáo phân tích, 4 cổng G1 đến G4, bảng 5 seed | Chốt kết luận làm giàu khoa học |
| Tuần 5 | Huấn luyện Transformer DeBERTa-v3 tầng 1 và mô hình ngôn ngữ Qwen2.5-3B tầng 2 trên GPU Kaggle | Hải, Lâm | Checkpoint T1/T2, bảng so sánh 5 seed | T1 đạt F1 ≥ 0,95, T2 vượt baseline |
| Tuần 6 | Triển khai nhánh nâng cao hợp nhất có cổng 12 đặc trưng Ott, hiệu chuẩn nhiệt độ và phân tích lỗi | Kiệt, Hải, Lâm | Hệ thống `SYS-05`, báo cáo phân tích lỗi và cơ chế | Đạt trọn KPI-01 đến KPI-04 trên val |
| Tuần 7 | Xây dựng kế hoạch giám sát 6 chế độ lỗi, mở tập kiểm thử duy nhất 1 lần và hoàn thiện Web Demo | Khánh, Lâm, Lên | Trang BI, Giám sát, Làm giàu, báo cáo kiểm thử | 100% kiểm thử tự động PASS, demo < 3 phút |
| Tuần 8 | Tái lập máy sạch, ghép báo cáo đồ án cuối kỳ, quay video demo và hoàn thiện slide bảo vệ | Kiệt và cả nhóm | Báo cáo PDF/DOCX, slide, video, biên bản tái lập | Đóng gói nộp đồ án hoàn chỉnh |

*Bảng 5. Kế hoạch thực hiện đồ án theo từng tuần trong 8 tuần*

### Mục 11. Phân công nhiệm vụ

Khối lượng công việc được phân bổ đồng đều 20% cho cả năm thành viên theo thế mạnh chuyên môn và có cơ chế kiểm tra chéo lẫn nhau như thể hiện ở Bảng 6.

| Thành viên | Nhiệm vụ chính | Sản phẩm phụ trách | Tỷ lệ đóng góp dự kiến |
|:---|:---|:---|:---:|
| Huỳnh Châu Kiệt (24520899) | Điều phối nhóm, duyệt mốc, viết Thuyết minh, đánh giá làm giàu dữ liệu (Raw vs Enriched), phân tích cơ chế nhánh nâng cao, kiểm thử tái lập máy sạch | Thuyết minh, Báo cáo làm giàu & phân tích cơ chế, Biên bản tái lập, Chương 1 và Chương 2 báo cáo | 20% |
| Huỳnh Văn Lên (24520948) | Chuẩn hóa dữ liệu, chia tập khóa mã băm, khảo sát EDA, đo lường 25 quy tắc CLDL, gom cụm và phát hiện ngoại lai, trang Làm giàu trên demo | Dữ liệu sạch, Notebook EDA/CLDL/Gom cụm, Chương 3 và phần Chương 4 báo cáo | 20% |
| Trần Duy Khánh (24520798) | Thiết kế kiến trúc BI 7 thành phần, huấn luyện ML/DL tầng 2, xây dựng kế hoạch giám sát PSI và 6 chế độ lỗi, giao diện Web Demo và trang BI/Giám sát | Kiến trúc BI, Mô hình ML/DL T2, Module giám sát, Giao diện Demo Streamlit, Chương 6 | 20% |
| Vũ Đình Hải (24520444) | Tổng hợp khảo sát tài liệu tham khảo, huấn luyện mô hình Transformer DeBERTa-v3 tầng 1 và mô hình ngôn ngữ lớn Qwen2.5-3B tầng 2 trên GPU Kaggle, quay video demo | Bảng khảo sát tài liệu, Checkpoint Transformer/LLM, Video demo, phần Chương 2, 4, 5 | 20% |
| Ngô Bảo Lâm (24520931) | Xây dựng bộ đánh giá chuẩn, đường ống hai tầng, tối ưu cặp ngưỡng, phân tích giá trị nghiệp vụ, mở tập kiểm thử duy nhất 1 lần và tích hợp trang Kiểm thử trên Demo | Harness đánh giá, `TwoTierPipeline`, Báo cáo Test cuối & Giá trị nghiệp vụ, Chương 5 & Phụ lục | 20% |

*Bảng 6. Bảng phân công nhiệm vụ và tỷ lệ đóng góp dự kiến của năm thành viên*

### Mục 12. Rủi ro và phương án dự phòng

Bốn rủi ro kỹ thuật và vận hành trọng yếu cùng biện pháp phòng ngừa tương ứng được lập kế hoạch trước trong Bảng 7.

| Rủi ro | Mức ảnh hưởng | Khả năng xảy ra | Biện pháp xử lý và phương án dự phòng |
|:---|:---:|:---:|:---|
| Đặc trưng làm giàu không cải thiện mô hình ngôn ngữ lớn | Trung bình | Cao | Kiểm định nghiêm ngặt qua bốn cổng G1 đến G4 và 5 hạt giống; chuẩn bị sẵn nhánh nâng cao hợp nhất có cổng 12 đặc trưng tâm lý ngôn ngữ trên Qwen2.5-3B |
| Tăng tỷ lệ tố oan khi chuyển sang lĩnh vực ngoài khách sạn (nhà hàng, bác sĩ) | Cao | Cao | Tách giám sát PSI theo từng lĩnh vực, dùng hàm mất mát bất đối xứng và mở rộng biên vùng xám lên 0,10 đến 0,15 cho miền mới |
| Hết hạn mức GPU miễn phí trên Kaggle trong giai đoạn tinh chỉnh LLM | Cao | Trung bình | Phân bổ 5 tài khoản Kaggle trong nhóm, dùng QLoRA 4-bit và lưu checkpoint kèm mã băm sau mỗi hạt giống |
| Sai lệch môi trường khi chạy lại trên máy sạch hoặc trễ tiến độ thành viên | Trung bình | Thấp | Ghim chặt phiên bản thư viện trong `requirements.txt`, duy trì kiểm thử tự động và kiểm tra tiến độ cố định hai lần mỗi tuần |

*Bảng 7. Danh mục bốn rủi ro trọng yếu và phương án dự phòng*

### Mục 13. Tài liệu tham khảo

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding Deceptive Opinion Spam by Any Stretch of the Imagination," in Proc. 49th Annual Meeting of the Association for Computational Linguistics (ACL), 2011, pp. 309-319.

[2] J. Li, M. Ott, C. Cardie, and E. Hovy, "Towards a General Rule for Identifying Deceptive Opinion Spam," in Proc. 52nd Annual Meeting of the Association for Computational Linguistics (ACL), 2014, pp. 1566-1576.

[3] J. Salminen, C. Kandpal, A. M. Kamel, S.-g. Jung, and B. J. Jansen, "Creating and Detecting Fake Reviews of Online Products," Journal of Retailing and Consumer Services, vol. 64, 102771, 2022.

[4] R. Mohawesh, S. Xu, M. Springer, M. Al-Hawawreh, and S. Maqsood, "Fake Reviews Detection Based on a Hybrid Model of RoBERTa and Enhanced LSTM," Expert Systems with Applications, 2024.

[5] M. Geetha, V. S. Anoop, and S. Asharaf, "Transformer-Based Online Review Credibility Assessment Using DeBERTa-v3," IEEE Access, 2025.

[6] M. S. U. Miah et al., "Parameter-Efficient Fine-Tuning of Large Language Models for Cross-Domain Deception Detection," Information Processing & Management, 2025.

[7] Y. Chen et al., "CoCoDet: Coherence-Guided Detection of Short AI-Generated Texts," in Proc. AAAI Conference on Artificial Intelligence, 2026.

[8] M. Ott, C. Cardie, and J. T. Hancock, "Negative Deceptive Opinion Spam," in Proc. NAACL-HLT, 2013, pp. 497-501.

\pagebreak

## PHỤ LỤC HÌNH MINH HỌA KIẾN TRÚC VÀ MÔ HÌNH HÓA

![Hình PL.1. Mô hình hóa hàm phân loại phân cấp hai tầng f(x) và miền quyết định](../../08_QuanLyNhom/ThuyetMinh/hinh_ham_f_x_2_tang.png)

![Hình PL.2. Kiến trúc hệ thống bảy thành phần tích hợp kiểm định chất lượng dữ liệu và giám sát](../../06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png)

![Hình PL.3. So sánh hiệu năng các họ mô hình SOTA hai tầng trên tập thẩm định](../../08_QuanLyNhom/ThuyetMinh/hinh_so_sanh_sota_2_tang.png)
