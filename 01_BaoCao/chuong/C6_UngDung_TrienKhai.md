# CHƯƠNG 6. ỨNG DỤNG VÀ TRIỂN KHAI

## 6.2. Kiến trúc dữ liệu lớn bảy thành phần và hệ thống BI

### 6.2.1. Kiến trúc bảy thành phần và lập luận lựa chọn Delta Lakehouse

Để đưa mô hình kiểm duyệt hai tầng vào vận hành thực tế tại doanh nghiệp thương mại điện tử và dịch vụ, dữ liệu đánh giá cần được thu thập, làm sạch, kiểm soát chất lượng, làm giàu đặc trưng, suy luận hai tầng và phục vụ phân tích quản trị trên một luồng thống nhất. Nhóm thiết kế kiến trúc dữ liệu lớn bảy thành phần ánh xạ trực tiếp với năm thành phần của hệ thống BI [1] như minh họa ở Hình 6.2 và tổng hợp công nghệ triển khai tại Bảng 6.1.

![Hình 6.2. Kiến trúc bảy thành phần kết nối quy trình kiểm duyệt hai tầng với kho dữ liệu và giám sát BI](../../06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png)

*Bảng 6.1. Ánh xạ bảy thành phần kiến trúc dữ liệu lớn và công nghệ triển khai*

| Thành phần kiến trúc | Thành phần BI tương ứng | Vai trò trong luồng kiểm duyệt | Công nghệ Production đề xuất |
|---|---|---|---|
| 1. Nguồn dữ liệu| Nguồn đầu vào | Tiếp nhận luồng đánh giá mới và dữ liệu lịch sử S1, S2 | Sự kiện sàn TMĐT; Kho dữ liệu lịch sử |
| 2. Thu thập | Thu thập | Nạp tăng dần theo lô bằng watermark tránh đọc lặp | Kafka / Azure Event Hubs; Azure Data Factory |
| 3. Lưu trữ  | Lưu trữ | Tổ chức ba lớp Medallion: Bronze, Silver, Gold | Delta Lake trên Cloud Data Lake |
| 4. Xử lý | Xử lý | Chuẩn hóa văn bản, khử trùng MinHash/LSH, kiểm tra cổng chất lượng | Apache Spark / Databricks |
| 5. Làm giàu và AI | Phân tích | Tính đặc trưng tâm lý và chấm điểm hai tầng (`SYS-05`) | Spark ML / PyTorch + MLflow |
| 6. Phục vụ | Trực quan và Cung cấp | API suy luận kiểm định SHA-256, truy vấn OLAP và Dashboard | FastAPI + Power BI / Superset |
| 7. Người dùng nghiệp vụ | Người ra quyết định | Duyệt ca vùng xám, theo dõi KPI và kích hoạt huấn luyện lại | Kiểm duyệt viên, Quản trị Trust & Safety |

Nhóm lựa chọn mô hình Delta Lakehouse theo kiến trúc Medallion thay cho kiến trúc Lambda hoặc Kappa dựa trên ba lập luận kỹ thuật cốt lõi:

1. **Thống nhất xử lý lô và luồng trên một pipeline duy nhất:** Khác với kiến trúc Lambda buộc duy trì hai pipeline riêng biệt cho lớp tốc độ và lớp lô dễ gây lệch logic tiền xử lý giữa huấn luyện và phục vụ, Delta Lakehouse dùng chung một hàm cho cả nạp dữ liệu huấn luyện định kỳ lẫn chấm điểm từng đánh giá trực tuyến, triệt tiêu sai lệch huấn luyện và suy luận.
2. **Giao dịch ACID và time travel cho quản trị:** Trong quá trình cải thiện chất lượng dữ liệu và làm giàu đặc trưng, bảng dữ liệu đi qua các phiên bản từ thô đến chất lượng và làm giàu. Cơ chế Transaction Log và Time Travel của Delta Lake bảo đảm dashboard BI không bao giờ đọc phải dữ liệu ghi dở và cho phép truy vấn đối chiếu chính xác trạng thái trước sau cải thiện [1].
3. **Thực thi lược đồ và cổng chất lượng Bronze sang Silver:** Do hai nguồn S1 và S2 có cấu trúc thiếu cột đối xứng nhau, cổng chất lượng giữa Bronze và Silver kiểm tra 25 quy tắc CLDL và áp dụng ba mức hành động gồm cảnh báo khi thiếu siêu dữ liệu tùy chọn, loại bỏ bản trùng và cách ly toàn lô khi điểm chất lượng dưới ngưỡng quy định, khắc phục nhược điểm phải chạy lại toàn bộ topic lưu trữ của kiến trúc Kappa khi có lỗi dữ liệu.

### 6.2.2. Lược đồ hình sao Gold và quy tắc tổng hợp OLAP không cộng được

Ở tầng Gold, kho phân tích được tổ chức theo lược đồ hình sao gồm hai bảng sự kiện (`fact_review_moderation` giữ mức nhỏ nhất là một đánh giá trong một lần chấm bởi một phiên bản mô hình, lưu đầy đủ xác suất hai tầng, hành động phân luồng và bốn biến cờ đếm gốc; và `fact_dq_check` lưu kết quả kiểm tra theo từng quy tắc chất lượng `Q-01` đến `Q-25` trên mỗi lô nạp). Từ thiết kế nền năm bảng chiều minh họa ở Hình 6.3 (`dim_review`, `dim_product`, `dim_model`, `dim_time`, `dim_data_version`), khi chuẩn hóa sang lược đồ dữ liệu `v1` thuần văn bản và đa lĩnh vực, hệ thống thay `dim_product` bằng `dim_entity` và bổ sung `dim_domain`, `dim_polarity`, nâng cấu trúc kho phân tích hoàn chỉnh lên bảy bảng chiều độc lập.

![Hình 6.3. Lược đồ hình sao tầng Gold phục vụ phân tích đa chiều OLAP và bảng kiểm chất lượng dữ liệu](../../06_Results/b2_kien_truc_bi/star_schema.png)

Các chỉ số hiệu quả kiểm duyệt như Macro-F1, Recall lớp Giả, FPR tố oan hay tỷ lệ hàng đợi đều là độ đo tỷ lệ không cộng được. Quy tắc truy vấn OLAP nghiêm cấm việc lấy trung bình cộng tỷ lệ giữa các lĩnh vực hay các lô; thay vào đó, khi cuộn dữ liệu theo năm chiều phân tích trên Dashboard BI (`domain`, `entity`, `polarity`, `source`, `label_raw`) hoặc theo lô và phiên bản mô hình, hệ thống luôn cộng dồn biến đếm gốc rồi mới thực hiện phép chia tỷ lệ tổng theo công thức (6.1) và (6.2). Bảng dữ liệu vật lý được phân vùng theo lô nạp và sắp xếp theo mã mô hình nhằm tối ưu cắt tỉa phân vùng khi lọc nhanh trên Dashboard.

[EQ:(6.1)] Recall_Gia = sum(is_tp_fake) / (sum(is_tp_fake) + sum(is_fn_fake))

[EQ:(6.2)] FPR_to_oan = sum(is_fp_authentic) / (sum(is_fp_authentic) + sum(is_tn_authentic))

### 6.2.3. Hệ thống năm KPI và Dashboard BI chất lượng dữ liệu

Hệ thống BI theo dõi đồng bộ năm chỉ số KPI đã chuẩn hóa: `KPI-01` (Macro-F1, sàn tối thiểu 0,82 và mục tiêu từ 0,85), `KPI-02` (Recall lớp Giả từ 80% trở lên, mục tiêu từ 85%), `KPI-03` (Tỷ lệ tố oan FPR không vượt quá 10,0% ở mức alpha 0,10), `KPI-04` (Tỷ lệ hàng đợi vùng xám dưới 20,0%, Tầng 1 đạt `F1_AI` từ 0,95 trở lên trên S2 và FPR trên S1 tối đa 1,0%), và `KPI-05` (Điểm CLDL lô đầu vào đạt từ 0,95 và chỉ số PSI dưới 0,25).

Dashboard BI được thiết kế theo cấu trúc chữ Z tối đa 9 thành phần mỗi màn hình, giữ nền sáng tương phản cao và hỗ trợ chuyển đổi độc lập giữa bộ opspam với bộ đa lĩnh vực deception. Ngoài việc hiển thị tiến triển 6 khía cạnh CLDL, chỉ số AccTEMPO và cắt OLAP theo 5 chiều, Trang 04 tích hợp sẵn mô-đun chấm lô trực tiếp: cho phép tải lên bất kỳ tệp CSV mới, chạy nối tiếp đủ 4 bước làm sạch của dữ liệu chuẩn (chuẩn hóa văn bản/danh mục, khử trùng chính xác, khử gần trùng Jaccard, điền khuyết cô lập cực tính), tính PSI so với tập huấn luyện và xuất quyết định cổng chất lượng (`PASS`, `WARN` hoặc `QUARANTINE`).

## 6.3. Kế hoạch giám sát mô hình, sáu chế độ lỗi và cơ chế huấn luyện lại

### 6.3.1. Kế hoạch giám sát đa trục không lệ thuộc nhãn thời gian và sáu chế độ lỗi

Do nguồn đánh giá khách sạn S1 (`OpSpam` và `Deception`) không có dấu thời gian từng bài viết, hệ thống loại bỏ giả định trục thời gian liên tục và thiết kế giám sát độ trôi theo ba trục thực nghiệm hợp lệ: 10 lô giả lập tuần tự theo mã đánh giá (`lo_0` đến `lo_9`), từng thực thể khách sạn chưa từng gặp trong tập thẩm định (`hilton`, `james`, `monaco`, `sofitel`), và từng lĩnh vực chuyên biệt (`hotel`, `restaurant`, `doctor`). Sáu hạng mục giám sát (`M-01` đến `M-06`) theo dõi đồng thời độ trôi PSI, JSD, KS trên 7 đặc trưng văn phong văn bản (`word_count`, `char_len`, `avg_word_len`, `digit_ratio`, `upper_word_ratio`, `pron_1sg_ratio`, `excl_ratio`), độ trôi phân phối xác suất đầu ra `p_AI` và `p_Gia`, điểm CLDL cổng nạp, kích thước hàng đợi vùng xám, Macro-F1 và FPR hậu kiểm.

Bảng 6.2 tổng hợp sáu chế độ lỗi vận hành đã được kiểm chứng bằng dữ liệu thực nghiệm trên `v1` cùng hành động khắc phục tương ứng. Đặc biệt, nghiên cứu áp dụng nguyên tắc kiểm soát cảnh báo giả (`C10 Lỗi 7`): không kích hoạt huấn luyện lại chỉ vì biến đầu vào đơn lẻ ở một lát cắt nhỏ có PSI cao, mà phân cấp cảnh báo vàng để kiểm định thêm độ trôi xác suất và hiệu năng hậu kiểm.

*Bảng 6.2. Sáu chế độ lỗi vận hành và biện pháp khắc phục (Bước 8, Task 46)*

| Mã lỗi | Tên chế độ lỗi | Dấu hiệu thực nghiệm quan sát trên `v1` | Hành động khắc phục |
|---|---|---|---|
| FM-01 | Rò rỉ thời gian | Nguồn S1 không có timestamp; dễ trộn đánh giá tương lai nếu triển khai thiếu khóa thời gian nạp | Cấm tạo đặc trưng thời gian từ S1; ghi `dim_time` lúc hệ thống nạp và dùng out-of-time split khi có log thực tế |
| FM-02 | Thiếu dữ liệu và bất nhất nguồn | S1 thiếu `rating` và danh mục; S2 thiếu 100% `polarity`; 41% S2 có khoảng trắng đôi; bài viết hoa toàn bộ (`upper_word_ratio = 1,0`) gây tố oan | Bắt buộc đi qua `src.serve.preprocess`, cổng CLDL `A7`, và kẹp trần đặc trưng viết hoa ở thế hệ sau |
| FM-03 | Trôi phân phối và LLM thế hệ mới | `Timeliness = 0,0` (GPT-2 2019 cũ hơn chu kỳ LLM 2 năm); văn bản AI quá ngắn dưới 200 ký tự dễ lọt Tầng 1 | Giám sát PSI/JSD/KS 7 biến văn bản và xác suất đầu ra theo lô; áp rào `C10 Lỗi 7` trước khi Retrain |
| FM-04 | Nhãn nhiễu, lệch tỷ lệ nền thực tế | Tỷ lệ giả 50/50 ở OpSpam khác xa thực tế 5% đến 15%; xuất hiện nhiễu nhãn cực tính ở một số mẫu | Sử dụng mô hình Tầng 2 hiệu chuẩn nhiệt độ `H2-M2_cal` (`ECE = 0,0319` trên `val` và `0,0375` trên `test` OpSpam; khi ghép toàn hệ thống `SYS-05` đạt `ECE = 0,0046`), chỉnh `tau2` theo tỷ lệ nền mới |
| FM-05 | Lệch lĩnh vực và thực thể chưa gặp | Ngoài khách sạn (`doctor`), `word_count PSI = 0,3688`, `pron_1sg PSI = 0,6153`, tỷ lệ tố oan FPR đạt 27,5%; trên OpSpam riêng `sofitel` đạt `digit_ratio PSI = 0,7836` | Tách giám sát PSI theo từng thực thể và lĩnh vực; bật hàng đợi vùng xám A6 (`margin = 0,10` đến `0,15`) |
| FM-06 | Ngụy trang phong cách nhân viên | Đánh giá giả do nhân viên viết (Li 2014) cài mốc thời gian thực làm tỷ lệ bỏ sót lên tới 19,64% (gấp 4,5 lần turker) | Theo dõi riêng nhóm sai âm ở lát cắt ngắn tiêu cực; bổ sung tín hiệu xác thực giao dịch khi mở rộng ngoài văn bản |

### 6.3.2. Thực nghiệm đo độ trôi PSI, cơ chế huấn luyện lại và trang Giám sát

Đo kiểm định thực tế trên tập huấn luyện và tập thẩm định (Hình 6.4) khẳng định luồng dữ liệu toàn cục opspam cực kỳ ổn định (`Max PSI = 0,0029`, trạng thái Xanh), riêng từng nguồn `S1` đạt `0,0496` và `S2` đạt `0,0025`, bộ đa lĩnh vực deception đạt `0,0264`. Khi đo tách theo từng lát cắt, lô đầu tiên `lo_0` (`PSI = 0,2369`) và khách sạn `sofitel` (`digit_ratio PSI = 0,7836`) cho cảnh báo Vàng cục bộ đúng với bản chất khác biệt phân phối của 319 dòng S1 đầu bảng và khách sạn đặc thù, trong khi chuyển từ khách sạn sang bác sĩ (`doctor`) làm `PSI(pron_1sg)` vọt lên `0,6153`.

Về phân phối xác suất đầu ra trên bộ thử nghiệm giám sát (`T1_LR_v1` cho Tầng 1 và `PP #2a Hybrid CalibSVC` 5-seed cho Tầng 2, Hình 6.5), Tầng 1 cực kỳ ổn định trên `S2 val` so với OOF (`PSI = 0,0136`, JSD `0,0017`); ngược lại, khi đưa dòng đánh giá hoàn toàn do người viết (`S1 OpSpam` hoặc `Deception`) đi đối chiếu trực tiếp với tập tham chiếu `S2 OOF` vốn pha trộn cả văn bản AI và người, PSI nhảy vọt lên `3,94` đến `4,27`, chứng minh bắt buộc phải tách riêng luồng `S1`/`S2` khi giám sát Tầng 1. Ở Tầng 2 (`PP #2a`), opspam đạt `PSI(p_Gia) = 0,0929` (Xanh) và deception đạt `0,0141` (Xanh). Khi bơm kịch bản mô phỏng đánh giá cực ngắn viết hoa toàn bài (`short_caps_shift`), `PSI(p_Gia)` lập tức nhảy lên `1,0368` trên opspam và `0,7181` trên deception, kích hoạt chính xác Báo động Đỏ trên giao diện.

![Hình 6.4. Kết quả đo PSI đặc trưng văn bản qua 10 lô giả lập, 4 khách sạn và 3 lĩnh vực](../../06_Results/b8_giam_sat/t46_psi_batches_and_hotels.png)

![Hình 6.5. Phân phối xác suất dự đoán p_Gia và kịch bản kích hoạt cảnh báo Đỏ khi trôi phân phối](../../06_Results/b8_giam_sat/t46_score_distribution_and_alerts.png)

Cơ chế huấn luyện lại vận hành kết hợp ba quy trình: (1) huấn luyện định kỳ 30 ngày một lần trên cửa sổ dữ liệu hậu kiểm mới kèm tái hiệu chuẩn nhiệt độ 5-fold OOF giữ FPR không vượt quá 10%; (2) kích hoạt theo sự kiện sau khi đã loại trừ giả dương theo nguyên tắc `C10 Lỗi 7` khi `PSI(p_AI)` hoặc `PSI(p_Gia)` đạt từ `0,25`, hoặc có từ hai đặc trưng văn bản trở lên vượt ngưỡng đỏ liên tiếp từ ba lô trên toàn luồng chứ không chỉ do lát cắt nhỏ, hoặc Macro-F1 tụt hơn 5,0 điểm phần trăm, hoặc FPR vượt ngưỡng 10%; và (3) triển khai Champion-Challenger chạy song song tối thiểu 14 ngày giữa mô hình đương nhiệm `SYS-05` và ứng viên mới, chỉ chấp nhận thay thế khi kiểm định bootstrap ghép cặp phân tầng (`B = 2.000, seed = 317`) cho khoảng tin cậy 95% của hiệu số Macro-F1 nằm hoàn toàn trên 0, FPR không vượt quá 10%, Recall lớp Giả đạt từ 80% trở lên và ECE không quá 0,05.

## Tài liệu tham khảo phần Chương 6 của Khánh (gộp vào `REF_TaiLieuThamKhao.md` khi ghép)

[1] M. Armbrust, T. Das, L. Sun, B. Yavuz, S. Zhu, M. Murthy, J. Torres, H. van Hovell, A. Ionescu, A. Luszczak, M. Switakowski, M. Ueshin, X. Li, M. Szafranski, P. Sen, M. Moldovan, A. Ghodsi, R. Xin, and M. Zaharia, "Delta Lake: High-performance ACID table storage over cloud object stores," Proc. VLDB Endow., vol. 13, no. 12, pp. 3411-3424, 2020.