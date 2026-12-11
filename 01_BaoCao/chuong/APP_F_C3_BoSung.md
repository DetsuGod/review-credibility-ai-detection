<!-- Phần bổ sung của Chương 3 chuyển xuống Phụ lục F. Người ghép APP_PhuLuc.md dán các mục dưới đây vào Phụ lục F rồi xóa tệp này. Số trích dẫn [1] đến [3] theo danh mục cuối C3_DuLieu.md. -->

### F.1. Cách tải và chuẩn hóa bộ OpSpam và Deception

Trang gốc của tác giả OpSpam không còn truy cập được, nên nhóm tải tệp `op_spam_v1.4.zip` từ bản lưu trữ của trang đó trên Internet Archive và đối chiếu khớp 1.600 trên 1.600 dòng với một bản sao độc lập trên Kaggle sau khi chuẩn hóa chữ và số. Lớp Thật tích cực lấy từ đánh giá năm sao trên TripAdvisor [1]; lớp Thật tiêu cực lấy từ đánh giá một đến hai sao trên Expedia, Hotels.com, Orbitz, Priceline, TripAdvisor và Yelp [2].

Bộ Deception được tải dạng CSV chuẩn hóa từ Deception Archive. Tệp này không có cột lĩnh vực và cột người viết, nhưng giữ đúng thứ tự `participant_id` theo các khối liền nhau, nên nhóm gán lại lĩnh vực, cực tính và người viết theo từng khối, đối chiếu với mô tả trong bài báo gốc [3] (Bảng F.1). Bốn khối khách sạn do turker và khách viết khớp hoàn toàn với OpSpam; các khối nhà hàng và bác sĩ được xác nhận thêm bằng tỷ lệ từ khóa của lĩnh vực.

*Bảng F.1. Gán lại lĩnh vực, cực tính và người viết cho bộ Deception theo khối participant_id*

| participant_id | Số dòng | Lĩnh vực | Cực tính | Nhãn | Người viết | Xác nhận |
|---|---:|---|---|---|---|---|
| 1 đến 140 | 140 | Khách sạn | Tích cực | Giả | Nhân viên | Mô tả trong bài báo gốc |
| 141 đến 540 | 400 | Khách sạn | Tích cực | Giả | Turker | Khớp OpSpam 400/400 |
| 541 đến 940 | 400 | Khách sạn | Tích cực | Thật | Khách | Khớp OpSpam 400/400 |
| 941 đến 1080 | 140 | Khách sạn | Tiêu cực | Giả | Nhân viên | Mô tả trong bài báo gốc |
| 1081 đến 1480 | 400 | Khách sạn | Tiêu cực | Giả | Turker | Khớp OpSpam 400/400 |
| 1481 đến 1880 | 400 | Khách sạn | Tiêu cực | Thật | Khách | Khớp OpSpam 400/400 |
| 1881 đến 2080 | 200 | Bác sĩ | Tích cực | Thật | Khách | 96% có từ khóa y khoa |
| 2081 đến 2436 | 356 | Bác sĩ | Tích cực | Giả | Turker hoặc nhân viên | 98% có từ khóa y khoa |
| 2437 đến 2636 | 200 | Nhà hàng | Tích cực | Thật | Khách | 91% có từ khóa nhà hàng |
| 2637 đến 2836 | 200 | Nhà hàng | Tích cực | Giả | Turker hoặc nhân viên | 94% có từ khóa nhà hàng |

### F.2. So sánh các cách điền khuyết cột polarity của S2

Mức rò rỉ được đo bằng AUC của mô hình hồi quy logistic chỉ học từ cột `polarity` (mã one-hot, kiểm định chéo 5 fold) trên tập huấn luyện V2; AUC 0,5 nghĩa là không có lối tắt.

*Bảng F.2. So sánh các cách điền khuyết cột polarity của S2*

| Cách | Completeness | AUC đoán nguồn | AUC đoán AI/Người | Tỷ lệ tích cực ở S2 |
|---|---:|---:|---:|---:|
| Không điền | 0,8388 | 1,000 | 0,531 | Không áp dụng |
| Giá trị phổ biến nhất | 1,0000 | 0,741 | 0,515 | 1,00 |
| Hằng số "(không có)" | 1,0000 | 1,000 | 0,531 | 0,00 |
| Rút ngẫu nhiên từ phân phối S1 | 1,0000 | 0,481 | 0,493 | 0,50 |
| Suy từ số sao (4 đến 5 sao tích cực, 1 đến 2 sao tiêu cực, 3 sao rút ngẫu nhiên) | 1,0000 | 0,667 | 0,507 | 0,85 |
| Chặn ở đầu vào mô hình | Không áp dụng | 0,500 | 0,500 | Không áp dụng |

Điền hằng số nâng Completeness lên 1,00 nhưng không giảm rò rỉ, vì giá trị điền vào trở thành chỉ báo nguồn mới. Rút ngẫu nhiên từ phân phối S1 xóa được rò rỉ nhưng gán cực tính sai nghĩa cho S2. Suy từ số sao giữ được nghĩa nhưng còn AUC 0,667, vì 85% đánh giá S2 có bốn đến năm sao trong khi OpSpam cân bằng 50/50. Nhóm chọn suy từ số sao để báo cáo và tách kết quả theo cực tính, đồng thời chặn cột ở đầu vào mô hình nên mức rò rỉ tại đầu vào bằng 0,5 bất kể cách điền.

### F.3. Chất lượng dữ liệu theo lô giả lập

Dữ liệu không có trục thời gian nạp, nên nhóm chia bộ v1-opspam thành 10 lô theo thứ tự `review_id` để minh họa cách giám sát chất lượng theo lô cho trang BI (Hình F.1). Do `review_id` của S1 đứng trước S2, lô đầu gồm OpSpam và phần đầu S2, các lô sau chỉ có S2. Chênh lệch Completeness và Consistency giữa lô đầu và các lô sau vì thế phản ánh khác biệt nguồn chứ không phải chất lượng trôi theo thời gian.

![Hình F.1. Điểm chất lượng dữ liệu theo 10 lô giả lập của bộ v1-opspam](../../06_Results/b4_cldl/v1_opspam/cldl_theo_lo_gia_lap.png)

### F.4. Chất lượng dữ liệu của bộ Deception

Bộ Deception được đo bằng cùng bộ quy tắc và cùng hàm với bộ v1-opspam (Bảng F.3).

*Bảng F.3. Điểm chất lượng dữ liệu sáu khía cạnh của bộ Deception theo phiên bản*

| Phiên bản | Số dòng | Completeness | Uniqueness | Timeliness | Validity | Accuracy | Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 (thô) | 2.836 | 1,0000 | 0,9986 | 0,0000 | 0,9900 | 0,9697 | 1,0000 |
| V1 (chuẩn hóa văn bản) | 2.836 | 1,0000 | 0,9986 | 0,0000 | 0,9999 | 0,9697 | 1,0000 |
| V2 (khử trùng) | 2.832 | 1,0000 | 1,0000 | 0,0000 | 0,9999 | 0,9696 | 0,9934 |

Tỷ lệ dòng bị confident learning nghi sai nhãn là 5,1% (86 trên 1.701 dòng huấn luyện), gấp đôi phần OpSpam của Tầng 2 (2,4%), tập trung ở lớp Thật của nhà hàng và bác sĩ (10,8%), hai lĩnh vực chỉ có 120 dòng Thật trong tập huấn luyện. Ngoài ra 26% dòng khách sạn lớp Giả thiếu tên khách sạn (đều là đánh giá do nhân viên viết) trong khi lớp Thật không thiếu dòng nào, nên việc thiếu cột `entity` cũng là chỉ báo nhãn và cột này bị cấm.
