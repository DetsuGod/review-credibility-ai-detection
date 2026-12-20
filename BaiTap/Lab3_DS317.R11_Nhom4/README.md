# Gói sản phẩm nộp Thực hành Lab 3 — Lớp DS317.R11 — Nhóm 4

Đề tài: **Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến**  
*(Credibility Analysis and AI-Generated Content Detection in Online Reviews)*  
Giảng viên hướng dẫn: **ThS. Nguyễn Thị Anh Thư**  
Nhóm trưởng: **Huỳnh Châu Kiệt** (`24520899`, `24520899@gm.uit.edu.vn`, SĐT: `0934727105`)

## 1. Danh sách năm sản phẩm bắt buộc (trong `Lab3_DS317.R11_Nhom4.zip`)

| STT | Tệp | Nội dung chính |
|:---:|:---|:---|
| 1 | `Lab3_DS317.R11_Nhom4_ThuyetMinh.pdf` và `.docx` | Văn bản Thuyết minh đề tài hoàn chỉnh (Phần A và 13 mục Phần B, 7 trang chính A4, kèm 3 trang phụ lục gồm sơ đồ, thẩm định khả thi, kiểm kê và từ điển dữ liệu) |
| 2 | `Lab3_DS317.R11_Nhom4_DataInventory.xlsx` | Bảng rà soát tài sản dữ liệu 7 tiêu chí và từ điển dữ liệu kèm miền giá trị (Tập 1 có 19 thuộc tính, Tập 2 có 16 thuộc tính) |
| 3 | `Lab3_DS317.R11_Nhom4_Code.ipynb` | Notebook khảo sát dữ liệu (EDA) và kiểm chứng nhanh mô hình cơ sở (hạt giống 317, chạy trên CPU, không mở tập kiểm thử) |
| 4 | `Lab3_DS317.R11_Nhom4_Slides.pdf` và `.pptx` | Bộ slide 12 trang báo cáo thuyết minh tại buổi thực hành |
| 5 | `Lab3_DS317.R11_Nhom4_PhanCong.pdf` | Bảng phân công nhiệm vụ và tự đánh giá đóng góp (đều 20% mỗi thành viên) |

## 2. Nguồn dữ liệu và hướng dẫn chạy lại mã nguồn

Do bộ dữ liệu thô và dữ liệu đã xử lý có dung lượng lớn nên không đính kèm trực tiếp trong tệp ZIP. Notebook `Lab3_DS317.R11_Nhom4_Code.ipynb` sử dụng mã nguồn trong `03_SourceCode/src/` và các tập chia đã khóa mã băm trong `04_Data/processed/`, vì vậy để chạy lại toàn bộ cần thực hiện trong kho lưu trữ dự án theo đúng thứ tự sau:

1. Sao chép kho lưu trữ dự án `ds317-nhom4` và cài đặt môi trường ảo Python 3.11+ theo `03_SourceCode/requirements.txt`.
2. Tải dữ liệu thô từ ba nguồn công khai hoặc bộ dữ liệu đã khóa mã băm SHA-256 trên Google Drive nhóm theo hướng dẫn trong `04_Data/raw/NGUON.md` và `04_Data/processed/README.md`:
   - OpSpam v1.4 (S1a): https://myleott.com/op_spam_v1.4.zip (CC BY-NC-SA 3.0)
   - Deception (S1b): https://deception-archive.net/datasets/li-2014 (Công khai học thuật)
   - Fake Reviews (S2): https://osf.io/tyue9/ (CC-BY 4.0)
3. Nếu dựng lại từ dữ liệu thô, chạy lần lượt `03_SourceCode/notebooks/01_build_dataset.ipynb` và `02_split_dataset.ipynb` (khóa hạt giống `317`).
4. Mở và chạy toàn bộ `BaiTap/Lab3_DS317.R11_Nhom4/Lab3_DS317.R11_Nhom4_Code.ipynb` từ thư mục gốc kho lưu trữ (thời gian chạy trên CPU khoảng 15 giây, không đọc `test.parquet`).
