# NHẬN XÉT GÓI NỘP LAB 3

- **Người rà:** Lên. **Người kiểm tra và sửa:** Kiệt.
- **Bản được rà:** `BaiTap/Lab3_DS317.R11_Nhom4/` trên `main`, commit `2fa5cf5` (13/12/2026). Bản này có trước các bản sửa bài 02, 03, 05, 06 và Báo cáo đồ án, nên chưa được cập nhật theo.
- **Đối chiếu với:** Hướng dẫn thực hành Lab 3, Bản Đề xuất đề tài, bài 01, 02, 03, 05, 06 và Báo cáo đồ án.
- **Kết luận chung:** Phần lớn số liệu khớp. Cần sửa tài liệu tham khảo, hình, bảng thông tin ban đầu, thuật ngữ và bổ sung vài phần còn thiếu. PR này chỉ có nhận xét, chưa sửa tệp nào của Lab 3.

## 1. Nội dung sai (cần sửa trước)

| Mã | Vị trí | Vấn đề | Đề xuất sửa |
|:---|:---|:---|:---|
| N1 | Mục 13, tài liệu [4] đến [7] | Sai tên bài và nơi đăng. [4], [5], [6] sai cả tên tác giả | Lấy lại từ bài 01, xem bảng bên dưới |
| N2 | Mục 4, Bảng 1 | Mô tả lệch theo tài liệu sai. Ví dụ [7] nghiên cứu phản biện khoa học do AI viết, không phải "văn bản ngắn". [6] đánh giá LLM trên dữ liệu đa phương thức | Viết lại các dòng [4] đến [7] theo đúng bài gốc |
| N3 | Mục 13, tài liệu [8] | Có trong danh mục nhưng không được trích trong bài | Trích cạnh [1] khi nói về OpSpam |
| N4 | Mục 3, "Cho trước" | Gọi Deception là kiểm định ngoài miền "độc lập". Đề xuất và bài 02 ghi Deception chứa trọn OpSpam nên không phải nguồn độc lập | Ghi "đo riêng, kiểm định chéo lĩnh vực chỉ dùng phần ngoài OpSpam" |
| N5 | Slide 3 | Ghi 1.236 mẫu ngoài OpSpam là "nhà hàng, bác sĩ". Phần này còn có bài khách sạn do nhân viên viết (224 bài, chỉ tính tập huấn luyện và thẩm định) | Thêm "khách sạn (nhân viên viết)". Bài 02 cũng sai chỗ này, ở Bảng 1 và mục 1.3 |
| N6 | Slide 7 | Ghi Macro-F1 0,8983 "trên OpSpam" | Sửa thành "trên tập thẩm định ba lớp 3.343 bài" |
| N7 | Mục 3, "Ràng buộc" | Ghi suy luận lô hằng ngày trên CPU dưới 3 phút. Đề xuất ghi xử lý xong lô mới ngay trong ngày, còn 3 phút là mốc chạy Demo | Tách hai ràng buộc |
| N8 | Bảng 5, Tuần 1 | Việc rà soát dữ liệu không có tên Lên, trong khi Bảng 6 giao phần dữ liệu cho Lên | Thêm Lên vào Tuần 1 |

Thông tin đúng của [4] đến [7], đã tra theo DOI:

| Số | Tác giả | Tên bài | Nơi đăng | DOI |
|:---:|:---|:---|:---|:---|
| [4] | R. Mohawesh, H. B. Salameh, Y. Jararweh, M. Alkhalaileh, S. Maqsood | Fake review detection using transformer-based enhanced LSTM and RoBERTa | International Journal of Cognitive Computing in Engineering, vol. 5, pp. 250-258, 2024 | 10.1016/j.ijcce.2024.06.001 |
| [5] | S. Geetha, E. Elakiya, R. S. Kanmani, M. K. Das | High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm | Scientific Reports, vol. 15, 7445, 2025 | 10.1038/s41598-025-89453-8 |
| [6] | M. M. M. Miah, A. Anika, X. Shi, R. Huang | Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings | ACL 2025, pp. 31013-31034 | 10.18653/v1/2025.acl-long.1497 |
| [7] | Y. Chen, J. Chen, G. Mo, X. Chen, B. He, X. Han, L. Sun | CoCoNUTS: Concentrating on Content while Neglecting Uninformative Textual Styles for AI-Generated Peer Review Detection | ACL 2026, pp. 26921-26950 | 10.18653/v1/2026.acl-long.1240 |

## 2. Hình

| Mã | Vị trí | Vấn đề | Đề xuất sửa |
|:---|:---|:---|:---|
| H1 | Hình PL.2, Slide 10 | Có dòng "Nguồn: KE_HOACH_DO_AN_DS317.md, Notebook GV, Seed mặc định: 317" và các mã nội bộ "C5 §2.1-2.6", "C4 §7.7", "C10 / C7" | Bỏ hết khỏi hình |
| H2 | Hình PL.2, Slide 10 | Nội dung cũ: S1 ghi "He et al., MIT" thay vì OpSpam, cổng chất lượng ghi 18 quy tắc thay vì 25. Chữ quá nhỏ khi in | Cập nhật S1 và số quy tắc, phóng to chữ. Hình 6.4 của Báo cáo đồ án dùng chung hình này nên cũng phải dựng lại |
| H3 | Hình 2, Slide 4 | Bản cũ, nhãn tiếng Anh, chú giải che cột | Dựng lại là đủ, `06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png` đã có bản tiếng Việt |
| H4 | Hình PL.3, Slide 8 | Đưa kết quả mô hình cuối (0,9279) vào thuyết minh "dự kiến". Nhãn nội bộ "H2-M2", "SOTA #1 T1" | Bỏ hình, hoặc chỉ giữ kết quả mô hình cơ sở |
| H5 | Hình PL.1, Slide 5 | Ghi sẵn τ₂ = 0,55 khi ngưỡng chưa được chọn. Nhãn lớp `Human_Fake`, `Human_Authentic`, `AI_Generated` | Chỉ ghi τ₁, τ₂ và dùng nhãn Người-Giả, Người-Thật, AI |
| H6 | Hình 1, PL.1, PL.3 | Số thập phân dùng dấu chấm | Đổi sang dấu phẩy |

## 3. Bảng thông tin ban đầu

| Nơi | Tiêu đề cột | Cách ghi hiện tại |
|:---|:---|:---|
| Bài 02 | Mục thông tin, Chi tiết | Môn học, Đề tài thực hiện, Tên tiếng Anh |
| Bài 03 | Thông tin, Nội dung | Học phần, Nhóm thực hiện (không có MSSV và email) |
| Bài 05, 06 | Mục thông tin, Chi tiết | Học phần, Tên đề tài, Nhóm trưởng, Các thành viên |
| Lab 3, Thuyết minh | Mục, Nội dung | Theo mẫu của cô. Kiệt được ghi ở cả hai dòng |
| Lab 3, Phân công | Mục, Nội dung | Học phần và lớp, Đề tài, Nhóm thực hiện |

Mã lớp cũng chưa thống nhất: Đề xuất ghi DS317, Lab 3 ghi DS317.R11.

Đề xuất mẫu chung cho các bài tập gồm hai cột "Mục" và "Nội dung" với các dòng: Học phần, Lớp, Tên đề tài (tiếng Việt), Tên đề tài (tiếng Anh), Nhóm trưởng, Các thành viên, Mã nguồn (nếu có). Thuyết minh Lab 3 giữ đúng các mục trong mẫu của cô, chỉ thống nhất cách ghi "Họ tên (MSSV, email)".

## 4. Thuật ngữ và văn phong

| Đang dùng lẫn | Nên thống nhất |
|:---|:---|
| Độ đầy đủ, Tính đầy đủ | Tính đầy đủ (theo bài 03) |
| 6 chiều, 6 khía cạnh | Sáu khía cạnh |
| seed, hạt giống | Hạt giống |
| Recall, độ phủ | Độ phủ (Recall) ở lần đầu, sau đó dùng độ phủ |
| baseline, mốc cơ sở, mô hình cơ sở | Mô hình cơ sở |
| Harness, PASS, SYS-05, Raw vs Enriched | Bộ đánh giá, đạt, hệ thống đề xuất, trước và sau làm giàu |

- "Dataset 1" và "S2" được dùng mà chưa định nghĩa. Cần ghi ở Mục 5: Dataset 1 gồm OpSpam (S1a) và Fake Reviews (S2), Dataset 2 là Deception (S1b).
- Thuyết minh còn 37 dấu ";" và nhiều dấu "&". Slide còn "->", ">=", "<=".

## 5. Phần còn thiếu so với hướng dẫn Lab 3

| Mã | Yêu cầu của hướng dẫn | Hiện trạng | Đề xuất sửa |
|:---|:---|:---|:---|
| T1 | Mục 5: 3 đến 5 biểu đồ hoặc bảng thống kê kèm nhận xét | Mới có 2 hình | Thêm 1 đến 2 hình có sẵn trong `06_Results/b3_eda/v1_opspam/` |
| T2 | Mục 5: đánh giá đủ sáu chiều chất lượng | Thiếu điểm Tính chính xác và Tính kịp thời | Lấy từ Bảng 7 của bài 03: 0,9914 và 0,0000, kèm giải thích giới hạn nguồn |
| T3 | Mục 5: từ điển dữ liệu có miền giá trị | Bảng DataInventory không có cột miền giá trị. Sheet Dataset 2 thiếu cả ý nghĩa cột | Bổ sung theo Bảng 1 của bài 03, đặt tiêu đề cột tiếng Việt có dấu |
| T4 | Mục 8: sơ đồ chia dữ liệu và quy trình huấn luyện, kiểm thử | Chỉ có lời văn | Thêm sơ đồ |
| T5 | Sản phẩm 3: mã nguồn khảo sát dữ liệu và mô hình cơ sở | Notebook không có phần khảo sát, tiêu đề vẫn là "Bản Đề xuất đề tài" | Thêm phần khảo sát, đổi tiêu đề |
| T6 | README: hướng dẫn chạy lại | Notebook cần mã `src/` và dữ liệu đã xử lý, nên tải ZIP về không chạy được theo README | Ghi rõ phải chạy trong repo và các bước dựng dữ liệu |

## 6. Trình bày

- Trang 7 của Thuyết minh chỉ có một dòng [8].
- Bảng 4 bị cắt qua trang 4 và 5. Cuối trang 2 và trang 5 còn trống nhiều.
- Sau khi sửa cần dựng lại DOCX, PDF, slide và ZIP bằng script 16, giữ Thuyết minh trong 8 trang không tính phụ lục.

## 7. Liên quan ngoài Lab 3

- **Báo cáo đồ án, danh mục tài liệu:** [17], [25], [27], [29] sai, là bốn tài liệu [7], [4], [5], [6] ở bảng trên. Các mục [15], [28], [30], [32], [34], [35] có tên bài khác bài 01, chưa tra DOI nên cần kiểm tra lại.
- **`BaiTap/04_ThuyetMinhVer1/DS317_Nhom4_DeXuat.md`** và `08_QuanLyNhom/ThuyetMinh/v1/THUYET_MINH_V1_NHOM4_DS317.md` bị lặp ba lần mỗi đoạn chữ. Bản PDF của Đề xuất không bị.
