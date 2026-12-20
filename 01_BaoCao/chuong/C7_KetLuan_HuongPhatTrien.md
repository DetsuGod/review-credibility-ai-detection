# CHƯƠNG 7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 7.1. Tổng kết kết quả đạt được

Đồ án đã hoàn thiện trọn vẹn quy trình khám phá tri thức tám bước cho bài toán phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến. Đối chiếu kết quả kiểm thử chính thức một lần duy nhất của hệ thống đại diện SYS-05 (DeBERTa-v3-base dùng entropy chéo ở Tầng 1 kết hợp Qwen2.5-3B hợp nhất có cổng 12 đặc trưng tâm lý ngôn ngữ, hàm mất mát bất đối xứng và hiệu chuẩn nhiệt độ ngoài phân đoạn ở Tầng 2) với năm chỉ số KPI đã cam kết cho thấy toàn bộ mục tiêu đều đạt và vượt ngưỡng (Bảng 7.1).

*Bảng 7.1. Đối chiếu kết quả hệ thống chính thức SYS-05 với các mục tiêu và KPI đã cam kết*

| Mục tiêu / KPI | Ngưỡng cam kết ban đầu | Kết quả kiểm thử chính thức | Đánh giá |
|---|---|---|---|
| KPI-01 (Macro-F1 3 lớp) | Sàn 0,82; mục tiêu 0,85 (nâng cao 0,88) | 0,92651 (CI 95%: 0,9077-0,9452; 5 hạt giống 0,91864 ± 0,00188) | Vượt mục tiêu |
| KPI-02 (Recall lớp Giả) | Sàn 80,0%; mục tiêu 85,0% | 93,75% toàn đường ống (94,38% OpSpam; 95,11% Deception) | Vượt mục tiêu |
| KPI-03 (FPR tố oan) | Tối đa 10,0% | 5,06% (8/158 khách thật nhầm Giả, 0 ca nhầm AI) | Đạt chặt (nửa trần) |
| KPI-04 (T1 và vùng xám) | F1 AI ≥ 0,95; FPR ngoài miền ≤ 1,0%; hàng đợi < 20% | F1 AI 0,9937 (S2: 0,9747); FPR OpSpam 0,31%; hàng đợi 0,18% | Đạt trọn bộ |
| KPI-05 (CLDL và giám sát) | Điểm chất lượng ≥ 0,95; PSI < 0,25 | 5/6 khía cạnh đạt 0,991 đến 1,000; PSI luồng ổn định 0,0029 | Đạt yêu cầu |
| Hiệu quả kinh tế và Demo | Vượt hòa vốn; Demo chạy dưới 3 phút | 9.529,5 CU (< 10.000 CU ở tỷ lệ 2:1); Demo CPU/GPU, 168/168 test | Đạt trọn bộ |

Về mặt khoa học, đồ án khẳng định ba đóng góp cốt lõi: (1) kiến trúc phân cấp hai tầng thuần văn bản triệt tiêu rủi ro rò rỉ lĩnh vực mà mô hình phẳng ba lớp thất bại khi chuyển miền; (2) đóng nhánh làm giàu bảng có bằng chứng qua bốn cổng và chuyển sang hợp nhất sâu có cổng ở tầng ẩn giúp giảm độ lệch chuẩn giữa các hạt giống 6,6 lần và cắt giảm mạnh tố oan chéo lĩnh vực; (3) kết hợp hiệu chuẩn nhiệt độ với hàng đợi vùng xám giúp hệ thống vượt điểm hòa vốn kinh tế ngay tại tỷ lệ phạt tố oan gấp đôi.

## 7.2. Hạn chế còn tồn tại

Hệ thống hiện còn năm hạn chế khách quan: (1) nguồn văn bản AI của S2 sinh bởi GPT-2 từ năm 2019 (tính kịp thời bằng 0), chưa bao phủ các mô hình ngôn ngữ lớn thế hệ mới; (2) tiếp cận thuần văn bản còn điểm mù với đánh giá giả do nhân viên nội bộ viết (bỏ sót 19,64%, gấp 4,5 lần người viết thuê) vì họ am hiểu chi tiết vận hành thực tế; (3) tỷ lệ tố oan trên ngành bác sĩ chưa từng thấy lúc huấn luyện còn 25,00% trên kiểm thử và 15,00% trên toàn bộ 191 mẫu chéo miền nên cần mở rộng vùng xám, đồng thời nhóm tiêu cực ngắn vẫn là điểm nhạy cảm chung; (4) giới hạn 512 token có thể cắt phần cuối bài dài và đặc trưng tỷ lệ chữ in hoa đôi khi thiên lệch với bài viết hoa toàn bộ; (5) phạm vi mới dừng ở tiếng Anh và chế độ GPU trực tiếp SYS-05 trên Web Demo đòi hỏi card đồ họa CUDA (khoảng 3,16 GB VRAM cho một hạt giống).

## 7.3. Hướng phát triển tiếp theo

Năm hướng phát triển ưu tiên cho giai đoạn tới gồm: (1) mở rộng dữ liệu huấn luyện Tầng 1 với văn bản tạo sinh từ nhiều họ mô hình ngôn ngữ lớn hiện đại để khắc phục tính kịp thời; (2) mở rộng sang tiếng Việt và đa ngôn ngữ bằng bộ từ điển tâm lý tương thích kết hợp mô hình đa ngữ; (3) áp dụng cắt ghép đầu kết hợp cuối cho văn bản vượt 512 token và kẹp trần phân vị cho tỷ lệ chữ in hoa; (4) chưng cất tri thức từ tổ hợp năm hạt giống Qwen2.5-3B sang mô hình gọn nhẹ hơn nhằm giảm độ trễ và chi phí GPU; và (5) tích hợp điểm xác suất thuần văn bản SYS-05 cùng tín hiệu xác thực giao dịch đã mua hàng khi triển khai thực tế tại doanh nghiệp để thu hẹp điểm mù đánh giá giả nội bộ.
