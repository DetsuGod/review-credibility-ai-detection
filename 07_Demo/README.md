# 07_Demo — Video demo dự phòng (≤ 3 phút) và kịch bản demo (Task 59)

Thư mục lưu kịch bản trình chiếu, lô CSV mẫu kiểm thử (chỉ lấy từ `v1_opspam/val`, tuyệt đối không mở `test`) và metadata video demo dự phòng đạt chuẩn **A1–A9** (`KeHoach/KE_HOACH_DO_AN_DS317.md` §11.3).

## 1. Thành phần trong thư mục

| Tệp | Vai trò | Ghi chú |
|---|---|---|
| [`KICH_BAN_DEMO_NHOM4_V1.md`](KICH_BAN_DEMO_NHOM4_V1.md) | Kịch bản demo có mốc thời gian (`2:50` ≤ 3:00), lời thoại + phụ đề tiếng Việt, ánh xạ `A1–A9`, 3 mẫu `val` và số liệu test khớp 100% `06_Results/so_lieu_chot.json` | Commit vào Git |
| [`demo_sample_batch_val.csv`](demo_sample_batch_val.csv) | Lô CSV mẫu 28 dòng lấy từ `v1_opspam/val` (có nhiễu định dạng, 1 trùng chính xác, 1 gần trùng) để trình diễn trực tiếp Trang 02 (A6) và Trang 04 Tab 2 (A7) | Commit vào Git |
| `demo_du_phong_Hai_20261211_task59_v1.mp4` | Video demo dự phòng quay trực tiếp ứng dụng Streamlit (`app.py` + 6 trang con) | Lưu cục bộ trong `07_Demo/` & chia sẻ Google Drive nhóm |

## 2. Metadata video demo dự phòng (đã xác thực SHA-256)

| Trường | Giá trị |
|---|---|
| Tên tệp | `demo_du_phong_Hai_20261211_task59_v1.mp4` |
| Thời lượng | `2:09` (`128.67` giây ≤ 180 giây — đạt A9) |
| Độ phân giải / codec | `1920x1080` · H.264 (`libx264`, `yuv420p`, `24 fps`, `+faststart`, phụ đề tiếng Việt) |
| Dung lượng | `4,38 MB` (`4.593.401` bytes) |
| SHA-256 | `32e3686aff373f5e1905be82aebcc21557d745300cb6e4d59643969b8eebd13c` |

## 3. Cách chạy lại demo & kiểm thử nhanh

1. Tải 4 tệp `.joblib` theo hướng dẫn ở [`05_Model/README.md`](../05_Model/README.md) (~144 MB).
2. Cài môi trường Python ≥ 3.11 theo `03_SourceCode/requirements.txt` (`scikit-learn==1.9.1`).
3. Khởi chạy ứng dụng:
   ```bash
   streamlit run 03_SourceCode/demo/app.py
   ```
4. Xác thực tự động bằng `pytest`:
   ```bash
   pytest -q 03_SourceCode/tests/test_task59_demo_video_and_script.py 03_SourceCode/tests/test_task52_demo_a5_a9.py 03_SourceCode/tests/test_bi_dashboard_and_5seed.py
   ```
