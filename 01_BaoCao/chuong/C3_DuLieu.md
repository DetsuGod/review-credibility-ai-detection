# CHƯƠNG 3. DỮ LIỆU

## 3.1. Nguồn gốc, giấy phép và quy mô dữ liệu

Bài toán hai tầng cần nhãn AI hay Người cho Tầng 1 và nhãn Thật hay Giả cho Tầng 2, nhưng không có bộ dữ liệu công khai nào có đủ cả hai. Vì vậy nhóm ghép ba nguồn, mỗi nguồn giữ một vai trò, tổng hợp ở Bảng 3.1.

Nguồn S1a là OpSpam v1.4 của Ott và cộng sự [1], [2], gồm 1.600 đánh giá về 20 khách sạn tại Chicago. Lớp Giả do người làm trên Amazon Mechanical Turk viết theo đơn đặt hàng; lớp Thật lấy từ TripAdvisor và năm trang đánh giá, đặt phòng khác. Bộ dữ liệu cân bằng tuyệt đối: mỗi ô cực tính nhân nhãn có 400 đánh giá, mỗi khách sạn có đúng 20 đánh giá trong mỗi ô. Nguồn S1b là bộ Deception của Li và cộng sự [3], mở rộng OpSpam sang nhà hàng và bác sĩ và bổ sung đánh giá giả do nhân viên viết; 1.600 trong 2.836 dòng trùng với OpSpam. Nguồn S2 là Fake Reviews Dataset của Salminen và cộng sự [4], gồm 40.432 đánh giá sản phẩm Amazon thuộc 10 danh mục, một nửa do người viết (lớp OR) và một nửa do GPT-2 [8] sinh ra (lớp CG). Chi tiết cách tải và cách gán lại lĩnh vực cho Deception được ghi ở Phụ lục F.

*Bảng 3.1. Tổng hợp ba nguồn dữ liệu thô*

| Mã | Bộ dữ liệu | Lĩnh vực | Nhãn gốc | Số dòng thô | Sau khử trùng | Giấy phép | Vai trò |
|---|---|---|---|---:|---:|---|---|
| S1a | OpSpam v1.4 (Ott 2011, 2013) | Khách sạn Chicago | truthful / deceptive | 1.600 | 1.596 | CC BY-NC-SA 3.0 | Huấn luyện và đánh giá Tầng 2; lớp Người-Thật và Người-Giả của hệ ba lớp |
| S1b | Deception (Li 2014) | Khách sạn, nhà hàng, bác sĩ | truthful / deceptive | 2.836 | 2.832 | Công khai cho học thuật, phần OpSpam theo CC BY-NC-SA 3.0 | Đo riêng khả năng chuyển lĩnh vực của Tầng 2 |
| S2 | Fake Reviews Dataset (Salminen 2022) | Sản phẩm Amazon, 10 danh mục | OR / CG | 40.432 | 40.372 | CC BY 4.0 | Huấn luyện và đánh giá Tầng 1; lớp AI của hệ ba lớp |

Cả ba nguồn đều cho phép sử dụng cho mục đích học thuật với điều kiện trích dẫn; riêng OpSpam giới hạn ở mục đích phi thương mại. Tệp thô lưu trên Drive của nhóm kèm mã băm SHA-256 ghi trong `04_Data/raw/NGUON.md`. Bộ dữ liệu hợp nhất cho hệ thống chính, ký hiệu v1-opspam, gồm OpSpam và S2 với 41.968 dòng sau khử trùng. Nhãn ba lớp có trên 21.753 dòng: 20.157 dòng AI, 800 dòng Người-Giả và 796 dòng Người-Thật; 20.215 dòng S2-OR không có nhãn ba lớp vì không biết là đánh giá thật hay giả.

Nhãn của cả ba nguồn được gán theo cách thu thập chứ không qua người chú thích, nên nhóm không phải tự lập nhãn chuẩn và không cần đo độ đồng thuận κ; Ott và cộng sự cũng cho thấy người đọc chỉ đoán đúng đánh giá giả ở mức gần ngẫu nhiên [1]. Dữ liệu không chứa định danh cá nhân của người viết. Dữ liệu có ba giới hạn: đánh giá giả là đánh giá dàn dựng theo đơn đặt hàng và tỷ lệ 50/50 của OpSpam khác xa thực tế; văn bản AI do GPT-2 sinh năm 2019, cũ hơn nhiều so với mô hình ngôn ngữ lớn hiện nay; OpSpam và S2 khác lĩnh vực nên mô hình có nguy cơ phân biệt lớp theo lĩnh vực thay vì theo cách viết, nguy cơ này được kiểm soát ở mục 3.4.

## 3.2. Từ điển dữ liệu và vai trò của từng cột

Xét theo dạng lưu trữ, OpSpam là dữ liệu bán cấu trúc vì mỗi đánh giá là một tệp văn bản, còn cực tính và nhãn nằm trong tên thư mục; Deception và S2 là bảng CSV có cấu trúc. Xét theo nội dung, cột văn bản là dữ liệu phi cấu trúc và là đối tượng khai phá chính, các cột còn lại có cấu trúc. Nhóm chuẩn hóa ba nguồn về một lược đồ chung gồm 19 cột (Bảng 3.2) và gán mỗi cột một vai trò. Vai trò được khóa trong hàm `model_input()` của `src/data/columns.py` và có kiểm thử tự động, bảo đảm chỉ cột văn bản đi vào mô hình ở cả hai tầng.

*Bảng 3.2. Từ điển dữ liệu của bộ v1-opspam và vai trò đối với mô hình*

| Cột | Ý nghĩa | Loại | Nguồn có | Thiếu S1 / S2 | Vai trò | Lý do |
|---|---|---|---|---|---|---|
| `text` | Nội dung đánh giá | Phi cấu trúc | S1, S2 | 0% / 0% | Đầu vào | Đầu vào duy nhất của cả hai tầng |
| `label_raw` | Nhãn gốc: truthful / deceptive (S1), OR / CG (S2) | Có cấu trúc | S1, S2 | 0% / 0% | Nhãn | Nguồn để dẫn xuất ba cột nhãn bên dưới |
| `y_t1` | Nhãn Tầng 1: AI / Người | Có cấu trúc | Dẫn xuất | 0% / 0% | Nhãn | Từ CG/OR của S2; dòng S1 mang nhãn Người |
| `y_t2` | Nhãn Tầng 2: Thật / Giả | Có cấu trúc | Dẫn xuất | 0% / 100% | Nhãn | Chỉ OpSpam có nhãn này |
| `y_3lop` | Nhãn ba lớp | Có cấu trúc | Dẫn xuất | 0% / 50% | Nhãn | Gồm OpSpam và S2-CG; S2-OR để trống |
| `source`, `benchmark`, `domain` | Nguồn, tên bộ, lĩnh vực | Có cấu trúc | Dẫn xuất | 0% / 0% | Cấm | Đoán được nguồn với AUC 1,00 |
| `entity` | Tên khách sạn (S1) hoặc danh mục (S2) | Có cấu trúc | S1, S2 | 0% / 0% | Cấm | Lộ nguồn; mô hình có thể học thuộc tên khách sạn |
| `rating`, `category_raw` | Số sao, danh mục Amazon | Có cấu trúc | S2 | 100% / 0% | Cấm | Thiếu hoàn toàn theo nguồn nên là chỉ báo nguồn |
| `writer_type` | Người viết (turker, customer, gpt2) | Có cấu trúc | Dẫn xuất từ nhãn | 0% / 0% | Cấm | Trùng 100% với nhãn |
| `polarity` | Cực tính tích cực / tiêu cực | Có cấu trúc | S1 | 0% / 100% | Phân tích | Chỉ dùng để tách kết quả và lấy mẫu bootstrap phân tầng |
| `ott_fold` | Fold gốc của Ott, mỗi fold 4 khách sạn | Có cấu trúc | S1 | 0% / 100% | Kỹ thuật | Dùng để chia tập theo khách sạn |
| `review_id`, `group_id`, `fold` | Khóa dòng, nhóm chia tập, fold kiểm định chéo | Có cấu trúc | Dẫn xuất | 0% / 0% | Kỹ thuật | Chia tập và theo dõi dòng |
| `cluster_dup_id` | Mã cụm gần trùng của S2 | Có cấu trúc | Dẫn xuất | 100% / 0% | Kỹ thuật | Gom các đánh giá gần trùng vào cùng một nhóm khi chia tập |
| `data_version` | Phiên bản dữ liệu (hằng số v1-opspam) | Có cấu trúc | Dẫn xuất | 0% / 0% | Kỹ thuật | Truy vết phiên bản |

Dữ liệu thiếu trong bộ hợp nhất mang tính cấu trúc: mỗi cột hoặc đầy đủ ở nguồn này, hoặc trống hoàn toàn ở nguồn kia, và tỷ lệ thiếu giữa hai lớp trong cùng nguồn chênh 0,00%. Mọi cờ "thiếu cột X" vì thế thực chất là cờ nguồn; nếu đưa vào Tầng 1, mô hình sẽ học phân biệt khách sạn với sản phẩm thay vì AI với Người. Đây là lý do chính khiến nhóm chọn kiến trúc thuần văn bản.

## 3.3. Đánh giá chất lượng dữ liệu theo sáu khía cạnh

Chất lượng được đo ở mức hạt là từng đánh giá: mỗi dòng nhận điểm từ 0 đến 1 cho mỗi khía cạnh, điểm của bảng là trung bình trên các dòng mà quy tắc áp dụng được. Bộ quy tắc gồm 25 quy tắc Q-01 đến Q-25 (`06_Results/b4_cldl/v1_opspam/QUALITY_RULES.csv`), trong đó có các quy tắc riêng cho đề tài như độ dài tối thiểu 150 ký tự theo tiêu chí của Ott [1] và đủ 20 đánh giá mỗi ô khách sạn nhân cực tính nhân nhãn. Riêng Timeliness được tính theo công thức (3.1).

[EQ:(3.1)] Timeliness = max(0; 1 - tuổi dữ liệu / độ biến động)

Trong công thức (3.1), tuổi dữ liệu là số năm từ lúc thu thập đến thời điểm đánh giá; độ biến động là khoảng thời gian sau đó dữ liệu không còn đại diện cho hiện tượng cần phát hiện, ở đây lấy bằng chu kỳ một thế hệ mô hình ngôn ngữ lớn, khoảng 2 năm.

Nhóm đo trên dữ liệu thô V0, rồi đo lại bằng cùng hàm `score_quality` sau từng bước cải thiện cộng dồn: chuẩn hóa văn bản và danh mục, khử trùng chính xác, khử gần trùng và điền khuyết cột `polarity` cho S2 (Bảng 3.3, Hình 3.1).

*Bảng 3.3. Điểm chất lượng dữ liệu sáu khía cạnh trước và sau từng bước cải thiện (v1-opspam)*

| Bước | Số dòng | Completeness | Uniqueness | Timeliness | Validity | Accuracy | Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 (thô) | 42.032 | 0,8397 | 0,9985 | 0,0000 | 0,9274 | 0,9914 | 0,7595 |
| (1) Chuẩn hóa văn bản và danh mục | 42.032 | 0,8397 | 0,9985 | 0,0000 | 0,9999 | 0,9914 | 1,0000 |
| (2) Khử trùng chính xác | 42.001 | 0,8397 | 0,9992 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |
| (3) Khử gần trùng | 41.968 | 0,8397 | 1,0000 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |
| (4) Điền khuyết `polarity` cho S2 | 41.968 | 1,0000 | 1,0000 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |

![Hình 3.1. Điểm chất lượng dữ liệu trước và sau bốn bước cải thiện trên bộ v1-opspam](../../06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png)

Validity tăng từ 0,93 lên gần 1,00 nhờ chuẩn hóa văn bản: ở V0 có 21.180 dòng chứa khoảng trắng đôi, xuống dòng hoặc nháy cong, toàn bộ ở S2. Đây là dấu vết định dạng của quá trình thu thập, nếu giữ lại sẽ thành lối tắt cho mô hình. Consistency tăng từ 0,76 lên 1,00 vì toàn bộ danh mục S2 ghi kèm hậu tố `_5`, rồi giảm nhẹ còn 0,9996 do bỏ 4 đánh giá OpSpam trùng làm ba ô khách sạn chỉ còn 18 hoặc 19 đánh giá; nhóm chấp nhận điều này vì giữ bản trùng sẽ khiến một văn bản bị đếm hai lần. Uniqueness đạt 1,00 sau khi bỏ 31 dòng trùng chính xác và 33 dòng gần trùng (Jaccard từ 0,9), không nhóm trùng nào mâu thuẫn nhãn.

Accuracy gồm hai điều kiện: nhãn tầng khớp ánh xạ từ nhãn gốc (đạt 100%) và kiểm tra bằng confident learning [5] trên xác suất ngoài fold của mô hình cơ sở. Lớp AI có 240 trên 14.109 dòng bị nghi sai nhãn, gấp khoảng 2,4 lần lớp Người; ở Tầng 2, tỷ lệ nghi sai của lớp Thật và Giả lần lượt là 2,5% và 2,3%. Nhóm chỉ đo mà không sửa nhãn, vì dòng bị nghi sai chưa chắc là nhãn sai thật. Completeness bằng 0,84 vì S2 không có cột `polarity`; nhóm điền theo số sao chỉ để báo cáo và tách kết quả theo cực tính, còn cột này bị chặn ở đầu vào mô hình. Lý do chọn cách điền này qua so sánh các phương án nằm ở Phụ lục F.

Timeliness bằng 0 ở mọi nguồn: OpSpam công bố năm 2011 và 2013, S2-OR thu năm 2018, S2-CG sinh năm 2019, đều cũ hơn một chu kỳ thế hệ mô hình ngôn ngữ. Đây là giới hạn của dữ liệu chứ không phải lỗi xử lý. Do dữ liệu không có trục thời gian nạp, nhóm chỉ minh họa giám sát theo lô bằng 10 lô giả lập (Phụ lục F). Bộ Deception được đo bằng cùng bộ quy tắc, kết quả cũng nằm ở Phụ lục F.

Để kiểm tra điểm hiệu năng cao có đi kèm mô hình lành mạnh hay không, nhóm áp dụng khung AccTEMPO trên Tầng 2 với hội đồng ba mô hình (hồi quy logistic, NB-SVM, LightGBM trên TF-IDF) và bốn pha đọc 25%, 50%, 75%, 100% văn bản (Hình 3.2). Ở V0 và V1, khi mô hình còn nhận các cột ngoài văn bản, Macro-F1 đạt 1,00 nhưng chỉ số tổng hợp M1 bằng 0 và cả 24 điểm nằm ở góc "hiệu năng cao, sức khỏe thấp", vì cột `writer_type` trùng 100% với nhãn. Ở V2, khi chỉ văn bản đi qua `model_input()`, Macro-F1 trung bình còn 0,7734 nhưng M1 tăng lên 0,7105. Bộ độ đo vì thế bắt được lối tắt mà Macro-F1 không thấy, và là căn cứ để cấm cột `writer_type`.

![Hình 3.2. Mặt phẳng chẩn đoán AccTEMPO của Tầng 2 qua ba phiên bản dữ liệu](../../06_Results/b4_cldl/v1_opspam/acctempo_mat_phang_chan_doan.png)

## 3.4. Tiền xử lý, kỹ thuật đặc trưng và chia tập

### 3.4.1. Kiểm toán rò rỉ lối tắt

Trước khi chọn bước tiền xử lý, nhóm huấn luyện một mô hình hồi quy logistic chỉ trên từng đặc điểm bề mặt để đoán ba đích: nguồn, nhãn Tầng 1 và nhãn Tầng 2, lấy dự đoán ngoài fold bằng kiểm định chéo. Mức rò rỉ được báo theo công thức (3.2).

[EQ:(3.2)] AUC_leak = max(AUC; 1 - AUC)

Trong công thức (3.2), AUC là diện tích dưới đường cong ROC của mô hình thăm dò. AUC_leak bằng 0,5 nghĩa là đặc điểm không lộ đích, càng gần 1 thì lối tắt càng mạnh. Kết quả: các cột lĩnh vực, tên thực thể và cực tính đoán nguồn với AUC 1,00; độ dài đoán nguồn với AUC 0,83; khoảng trắng đôi đoán nguồn với AUC 0,70; dấu câu cuối đoán AI hay Người với AUC 0,77 vì GPT-2 hay bị cắt giữa câu. Ở Tầng 2 không đặc điểm nào vượt AUC 0,62. Kiểm toán này cũng đóng vai trò đánh giá tầm quan trọng của từng thuộc tính đơn lẻ trước khi mô hình hóa; tầm quan trọng đặc trưng trong mô hình cuối được phân tích ở Chương 5.

### 3.4.2. Kế hoạch tiền xử lý

Bảng 3.4 tổng hợp các quyết định tiền xử lý theo cấu trúc phát hiện, hành động và lý do, dựa trên kiểm toán ở mục 3.4.1 và phân tích khám phá ở mục 3.5.

*Bảng 3.4. Kế hoạch tiền xử lý theo phát hiện, hành động và lý do*

| Phát hiện | Hành động | Lý do |
|---|---|---|
| Cột lĩnh vực, tên thực thể, cực tính đoán nguồn với AUC 1,00; các cột metadata thiếu hoàn toàn theo nguồn | Chỉ đưa `text` vào mô hình qua `model_input()`; các cột khác mang vai trò nhãn, cấm, phân tích hoặc kỹ thuật | Tránh để Tầng 1 học nguồn thay vì học AI hay Người |
| Khoảng trắng đôi và ký tự xuống dòng chỉ có ở S2, đoán nguồn với AUC 0,70 | Chuẩn hóa khoảng trắng, dấu nháy và thực thể HTML bắt buộc trong hàm tiền xử lý | Đây là dấu vết thu thập, lộ nguồn |
| Dấu câu cuối đoán nhãn Tầng 1 với AUC 0,77 | Giữ văn bản, Tầng 1 báo thêm kết quả trên bản bỏ dấu câu cuối như một thí nghiệm loại bỏ | GPT-2 bị cắt giữa câu, đặc điểm này không tổng quát cho mô hình ngôn ngữ hiện đại |
| Độ dài khác nhau giữa khách sạn và sản phẩm, đoán nguồn với AUC 0,83 | Tầng 1 chỉ huấn luyện trên S2; Macro-F1 ba lớp được báo kèm cảnh báo lệch lĩnh vực | Lối tắt lĩnh vực làm điểm ba lớp đẹp giả tạo |
| 31 dòng trùng chính xác và 33 dòng gần trùng, không có nhóm nào mâu thuẫn nhãn | Bỏ bản trùng trước khi chia tập; gom các đánh giá S2 có chung tiền tố vào cùng một nhóm | Tránh cùng một văn bản xuất hiện ở cả tập huấn luyện và tập kiểm thử |
| Đánh giá giả nhắc tên khách sạn nhiều hơn (69,2% so với 44,3%) | Giữ nguyên trong văn bản; chia tập theo khách sạn | Đây là tín hiệu thật của đánh giá dàn dựng, nhưng mô hình không được nhớ tên khách sạn đã gặp |
| Tín hiệu của Ott 2011 lặp lại có ý nghĩa thống kê (ngôi thứ nhất, từ chỉ không gian, chữ số) | Đưa vào danh sách ứng viên đặc trưng làm giàu ở Bước 5, chỉ khớp trong fold | Có cơ sở lý thuyết và đã kiểm trên tập huấn luyện |
| Khoảng 10% đánh giá OpSpam dài hơn 256 từ | Không cắt tay; độ dài tối đa của mô hình Transformer chọn theo tỷ lệ này | Quyết định cắt thuộc về thiết kế mô hình |
| Mỗi ô khách sạn nhân cực tính nhân nhãn cân bằng | Không dùng trọng số lớp ở Tầng 2; bootstrap phân tầng theo khách sạn, nhãn và cực tính | OpSpam được dựng cân bằng 50/50 |

### 3.4.3. Ngoại lai, mã hóa văn bản và đặc trưng mới

Nhóm không loại đánh giá nào chỉ vì quá dài hay quá ngắn, vì độ dài là đặc điểm thật của từng lĩnh vực; dòng bất thường về nhãn được confident learning đánh dấu để theo dõi, còn phát hiện ngoại lai bằng gom cụm được trình bày ở Chương 4. Văn bản sau chuẩn hóa được mã hóa bằng TF-IDF trên n-gram một đến hai từ (bỏ n-gram xuất hiện dưới hai lần, tần suất dạng logarit) cho các mô hình học máy truyền thống, và bằng bộ tách từ con đi kèm mô hình tiền huấn luyện cho các mô hình Transformer. Về đặc trưng mới, nhóm xây dựng 22 đặc trưng tâm lý ngôn ngữ và cấu trúc tính trực tiếp từ văn bản, như tỷ lệ đại từ theo ngôi, từ phủ định, từ tột bậc, chữ số, dấu câu, độ dài từ và câu, độ đa dạng từ vựng. Lập luận nghiệp vụ đến từ mục 3.5: người viết thuê chưa từng trải nghiệm dịch vụ nên dùng nhiều ngôi thứ nhất và từ cảm thán, ít chi tiết không gian và con số. Cách dùng các đặc trưng này được trình bày ở Chương 4.

### 3.4.4. Chia tập dữ liệu

Dữ liệu không có trục thời gian dùng được, nên nhóm chia theo nhóm thay vì theo thời gian, đúng một lần với seed 317, và khóa bằng mã băm SHA-256 cho cả tệp lẫn từng dòng. OpSpam giữ nguyên năm fold gốc của Ott, mỗi fold gồm trọn bốn khách sạn: một fold làm tập kiểm thử, một fold làm tập thẩm định, ba fold làm tập huấn luyện, tức 12/4/4 khách sạn với 959, 319 và 318 đánh giá. S2 được gom theo cụm gần trùng và cụm tiền tố rồi phân bổ 70/15/15. Ba tập có lần lượt 29.218, 6.376 và 6.374 dòng; kiểm tra sau khi chia xác nhận không có `review_id`, văn bản, nhóm hay khách sạn nào nằm ở hai tập. Với Deception, 1.596 dòng trùng OpSpam giữ đúng tập của v1-opspam, 1.236 dòng còn lại chia phân tầng theo lĩnh vực và nhãn, cho 1.701, 566 và 565 dòng.

Để chống rò rỉ, mọi bước có khớp tham số như TF-IDF, chuẩn hóa đặc trưng hay gom cụm chỉ khớp trên phần huấn luyện của từng fold. Các phép đo chất lượng trên dữ liệu thô trước khi chia tập chỉ dùng quy tắc định dạng và trùng lặp, không huấn luyện mô hình; mọi phân tích có học như phân tích khám phá, confident learning và AccTEMPO chỉ dùng tập huấn luyện và thẩm định. Tập kiểm thử được khóa và không được mở trong suốt các bước ở chương này. Toàn bộ số liệu trong chương được sinh tự động từ mã nguồn trong `03_SourceCode/`.

## 3.5. Phân tích khám phá dữ liệu

Phân tích khám phá thực hiện trên tập huấn luyện của v1-opspam; riêng Hình 3.3 dùng số đếm cả ba tập để kiểm tra phép chia.

![Hình 3.3. Phân bố nhãn theo tập và theo nguồn của bộ v1-opspam](../../06_Results/b3_eda/v1_opspam/eda_01_label_distribution.png)

Hình 3.3 cho thấy hai lớp của S2 (14.109 AI, 14.150 Người) và hai lớp của OpSpam (480 Giả, 479 Thật) đều cân bằng trong tập huấn luyện. Tuy nhiên OpSpam chỉ chiếm 3,3% tập huấn luyện và tập thẩm định hay kiểm thử của Tầng 2 chỉ khoảng 320 dòng, nên khoảng tin cậy của Macro-F1 rộng và chênh lệch vài điểm giữa hai mô hình có thể không có ý nghĩa. Vì vậy mọi so sánh ở Tầng 2 được báo kèm khoảng tin cậy bootstrap phân tầng theo khách sạn.

![Hình 3.4. Phân bố độ dài đánh giá theo nguồn và nhãn](../../06_Results/b3_eda/v1_opspam/eda_03_length_sources.png)

Hình 3.4 cho thấy trung vị số từ của lớp Thật và Giả trong OpSpam là 130 và 128, trong khi lớp AI và Người của S2 chỉ là 35 và 43. Trong nội bộ OpSpam, độ dài gần như không phân biệt được Thật với Giả (AUC 0,51) vì Ott và cộng sự [1] đã chọn đánh giá thật có phân bố độ dài khớp với đánh giá giả. Ý nghĩa nghiệp vụ là ở bài toán ba lớp, mô hình có thể tách đánh giá khách sạn với đánh giá AI chỉ nhờ độ dài và chủ đề; đây là căn cứ để Tầng 1 chỉ huấn luyện trên S2 và Macro-F1 ba lớp luôn kèm cảnh báo lệch lĩnh vực.

![Hình 3.5. Tần suất các tín hiệu ngôn ngữ của Ott 2011 trên 100 từ, so sánh lớp Giả và lớp Thật](../../06_Results/b3_eda/v1_opspam/eda_05_ott_signals.png)

Hình 3.5 kiểm tra năm tín hiệu ngôn ngữ của Ott và cộng sự [1]; cả năm khác biệt có ý nghĩa theo kiểm định Mann-Whitney và cùng chiều với công trình gốc. Đánh giá giả dùng ngôi thứ nhất số ít nhiều hơn (1,68 so với 0,92 trên 100 từ), còn đánh giá thật dùng nhiều từ chỉ không gian (3,75 so với 2,36) và chữ số (2,39 so với 0,75) hơn. Điều này phù hợp với giả thuyết người viết thuê thiếu trải nghiệm thật nên thiếu chi tiết cụ thể và bù bằng kể về bản thân; các tín hiệu này là cơ sở cho bộ đặc trưng tâm lý ngôn ngữ ở mục 3.4.3.

![Hình 3.6. Các từ phân biệt lớp Giả và lớp Thật theo log-odds có tiên nghiệm Dirichlet](../../06_Results/b3_eda/v1_opspam/eda_04_log_odds.png)

Hình 3.6 xác nhận các tín hiệu trên ở mức từ vựng. Trong 1.971 từ xuất hiện ít nhất 5 lần, log-odds có tiên nghiệm Dirichlet [7] cho 158 từ nghiêng về lớp Giả và 179 từ nghiêng về lớp Thật với |z| từ 1,96 trở lên. Lớp Giả nghiêng về `my`, `chicago`, `luxury`, `hotel`, còn lớp Thật nghiêng về `location`, `floor`, `small`, `street`. Ý nghĩa nghiệp vụ là mô hình có thể học thuộc tên riêng như `chicago` hay tên khách sạn, nên nhóm chia tập theo khách sạn để tập kiểm thử đo được khả năng nhận diện trên khách sạn chưa từng gặp.

![Hình 3.7. Phân bố điểm cảm xúc VADER theo cực tính và nhãn](../../06_Results/b3_eda/v1_opspam/eda_07_sentiment.png)

Hình 3.7 cho thấy ở đánh giá tích cực hai lớp gần như giống nhau về cảm xúc (trung vị điểm compound của VADER [6] là 0,976 ở lớp Giả và 0,973 ở lớp Thật), nhưng ở đánh giá tiêu cực lớp Giả tiêu cực hơn rõ rệt (âm 0,140 so với 0,213). Khách thật chê nhưng vẫn kể điểm tốt, còn người viết thuê chê một chiều. Ý nghĩa nghiệp vụ là đánh giá tiêu cực một chiều có thể là dấu hiệu đáng ưu tiên kiểm duyệt, và kết quả Tầng 2 cần được tách theo cực tính.

Ngoài các hình trên, độ tương đồng cosine TF-IDF lớn nhất giữa hai đánh giá OpSpam trong tập huấn luyện là 0,837, không có cặp nào từ 0,9, xác nhận bước khử trùng đã đủ. Láng giềng gần nhất cùng lớp chỉ đạt 70,0%, thấp hơn nhiều so với khoảng 90% của SVM n-gram trong công trình của Ott [1], cho thấy từ vựng bề mặt chỉ tách lớp một phần. Trên Deception, láng giềng gần nhất cùng lĩnh vực đạt 97,3% và hai tín hiệu từ chỉ không gian và từ cảm thán đảo chiều ở lĩnh vực bác sĩ, nên nhóm đo riêng khả năng chuyển lĩnh vực của Tầng 2 thay vì gộp ba lĩnh vực khi huấn luyện.

Tóm lại, dữ liệu sau tiền xử lý đạt chất lượng cao ở năm trên sáu khía cạnh, giới hạn duy nhất là tính kịp thời. Rủi ro lớn nhất đến từ việc ghép nguồn khác lĩnh vực và dấu vết định dạng, đã được kiểm soát bằng ba quyết định: chỉ đưa văn bản vào mô hình, chuẩn hóa văn bản bắt buộc, và chia tập theo khách sạn và theo cụm.

## Tài liệu tham khảo của Chương 3 (Kiệt ghép vào `REF_TaiLieuThamKhao.md`, đánh lại số [1] đến [8] trong chương rồi xóa mục này)

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[2] M. Ott, C. Cardie, and J. T. Hancock, "Negative deceptive opinion spam," in Proc. 2013 Conf. North Amer. Chapter Assoc. Comput. Linguistics: Human Lang. Technol. (NAACL-HLT), Atlanta, GA, USA, 2013, pp. 497-501.

[3] J. Li, M. Ott, C. Cardie, and E. Hovy, "Towards a general rule for identifying deceptive opinion spam," in Proc. 52nd Annu. Meeting Assoc. Comput. Linguistics (ACL), Baltimore, MD, USA, 2014, pp. 1566-1576, doi: 10.3115/v1/P14-1147.

[4] J. Salminen, C. Kandpal, A. M. Kamel, S.-G. Jung, and B. J. Jansen, "Creating and detecting fake reviews of online products," J. Retailing Consum. Serv., vol. 64, Art. no. 102771, 2022, doi: 10.1016/j.jretconser.2021.102771.

[5] C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident learning: Estimating uncertainty in dataset labels," J. Artif. Intell. Res., vol. 70, pp. 1373-1411, 2021, doi: 10.1613/jair.1.12125.

[6] C. J. Hutto and E. Gilbert, "VADER: A parsimonious rule-based model for sentiment analysis of social media text," in Proc. 8th Int. AAAI Conf. Weblogs Social Media (ICWSM), Ann Arbor, MI, USA, 2014, pp. 216-225.

[7] B. L. Monroe, M. P. Colaresi, and K. M. Quinn, "Fightin' words: Lexical feature selection and evaluation for identifying the content of political conflict," Political Anal., vol. 16, no. 4, pp. 372-403, 2008, doi: 10.1093/pan/mpn018.

[8] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, "Language models are unsupervised multitask learners," OpenAI, San Francisco, CA, USA, Tech. Rep., 2019.
