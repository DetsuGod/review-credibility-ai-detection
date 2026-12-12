# LAB 3 - DS317.R11 - NHÓM 4

## 1. Thông tin đề tài
- **Tên đề tài (tiếng Việt):** Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến
- **Tên đề tài (tiếng Anh):** Credibility Analysis and AI-Generated Content Detection in Online Reviews
- **Lớp:** DS317.R11 | **Nhóm:** Nhóm 4 | **GVHD:** ThS. Nguyễn Thị Anh Thư
- **Nhóm trưởng:** Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn, SĐT: 0934727105)

## 2. Danh sách sản phẩm trong gói nộp Lab 3
1. `Lab3_DS317.R11_Nhom4_ThuyetMinh.pdf` và `Lab3_DS317.R11_Nhom4_ThuyetMinh.docx` - Thuyết minh đề tài hoàn chỉnh (Phần A và 13 mục Phần B, kèm Phụ lục hình minh họa).
2. `Lab3_DS317.R11_Nhom4_DataInventory.xlsx` - Bảng danh sách 3 nguồn dữ liệu, bảng kiểm kê 7 tiêu chí và từ điển dữ liệu đầy đủ cho Dataset 1 và Dataset 2.
3. `Lab3_DS317.R11_Nhom4_Code.ipynb` - Notebook khảo sát dữ liệu và chạy mô hình cơ sở (CPU, seed 317, chỉ đọc tập huấn luyện và thẩm định).
4. `Lab3_DS317.R11_Nhom4_Slides.pdf` và `Lab3_DS317.R11_Nhom4_Slides.pptx` - Bộ slide báo cáo buổi 6.
5. `Lab3_DS317.R11_Nhom4_PhanCong.pdf` - Bảng phân công nhiệm vụ và tự đánh giá của 5 thành viên (20% mỗi thành viên).

## 3. Liên kết tải dữ liệu gốc (không đính kèm dữ liệu dung lượng lớn trong tệp ZIP)
1. **OpSpam v1.4 (S1a - 1.600 đánh giá khách sạn, 1,17 MB nén, CC BY-NC-SA 3.0):**
   https://myleott.com/op_spam_v1.4.zip
2. **Deception (S1b - 2.836 đánh giá đa lĩnh vực, 2,45 MB, Công khai học thuật):**
   https://deception-archive.net/datasets/li-2014
3. **Fake Reviews Dataset (S2 - 40.432 đánh giá sản phẩm, 15,32 MB, CC-BY 4.0):**
   https://osf.io/tyue9/

## 4. Hướng dẫn chạy lại notebook kiểm chứng
- Cài đặt môi trường Python 3.12 với các thư viện cơ bản (`pandas`, `numpy`, `scikit-learn`, `pyarrow`).
- Đặt ba bộ dữ liệu sau khi tải vào thư mục dữ liệu chuẩn của đồ án và chạy lần lượt các ô trong `Lab3_DS317.R11_Nhom4_Code.ipynb` (thời gian chạy trên CPU khoảng 14 giây).
