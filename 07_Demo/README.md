# 07_Demo — Video demo dự phòng (≤ 3 phút) và kịch bản demo (Task 59)

Thư mục lưu kịch bản trình chiếu, lô CSV mẫu kiểm thử (chỉ lấy từ `v1_opspam/val`, tuyệt đối không mở `test`) và metadata video demo dự phòng đạt chuẩn **A1–A9** (`KeHoach/KE_HOACH_DO_AN_DS317.md` §11.3).

## 1. Thành phần trong thư mục

| Tệp | Vai trò | Ghi chú |
|---|---|---|
| [`KICH_BAN_DEMO_NHOM4_V1.md`](KICH_BAN_DEMO_NHOM4_V1.md) | Kịch bản demo có mốc thời gian (`2:50` ≤ 3:00), lời thoại tiếng Việt, ánh xạ `A1–A9`, 3 mẫu `val` và số liệu test khớp 100% `06_Results/so_lieu_chot.json` | Commit vào Git |
| [`demo_sample_batch_val.csv`](demo_sample_batch_val.csv) | Lô CSV mẫu 28 dòng lấy từ `v1_opspam/val` (có nhiễu định dạng, 1 trùng chính xác, 1 gần trùng) để trình diễn trực tiếp Trang 02 (A6) và Trang 04 Tab 2 (A7) | Commit vào Git |
| `demo_du_phong_Hai_20261211_task59_v1.mp4` | Video demo dự phòng quay trực tiếp ứng dụng Streamlit (`app.py` + 6 trang con) chạy **Pipeline chính thức `SYS-05` (`M2 · 1-seed`)** | Lưu cục bộ trong `07_Demo/` & chia sẻ Google Drive nhóm |

## 2. Metadata video demo dự phòng (đã xác thực SHA-256)

| Trường | Giá trị |
|---|---|
| Tên tệp | `demo_du_phong_Hai_20261211_task59_v1.mp4` |
| Pipeline trình diễn | **`SYS-05` (`M2 · 1-seed`)**: `DeBERTa-v3-base + CE (Seed 2026)` + `Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (Seed 2026, T* = 0.7696)` |
| Thời lượng | `09:40` (`580.80` giây — bản thuyết minh chi tiết trực tiếp trọn 6 trang trên `SYS-05`) |
| Độ phân giải / codec | `1862x876` · H.264 `30 fps` · Audio `AAC 48 kHz stereo 192 kb/s` (thuyết minh tiếng Việt, không phụ đề) |
| Dung lượng | `261,15 MB` (`273.839.499` bytes) — lưu trên Google Drive `DoAnFinal/07_Demo/` (không commit lên Git do `> 100 MB`) |
| SHA-256 | `8eba25f08c1b4ef7fadf837369d5c5ab829d3645cc206a9f60c6f35a08fa34e1` |

## 3. Cách chạy lại demo & kiểm thử nhanh

1. Tải 4 tệp `.joblib` (~144 MB) + 2 checkpoint **`SYS-05 (1-seed)`** (`best_deberta_v3_ce_seed_2026.pt` & `best_t2_h2_m2_qwen3b_v1opspam_seed2026.pt`) theo hướng dẫn ở [`05_Model/README.md`](../05_Model/README.md).
2. Cài môi trường Python ≥ 3.11 theo `03_SourceCode/requirements.txt` (`scikit-learn==1.9.1`, PyTorch CUDA + `bitsandbytes` + `peft` nếu chạy live `SYS-05` trên GPU; máy không có GPU có thể dùng nhánh CPU nhanh `LightGBM + TF-IDF LR`).
3. Khởi chạy ứng dụng:
   ```bash
   streamlit run 03_SourceCode/demo/app.py
   ```
4. Xác thực tự động bằng `pytest`:
   ```bash
   pytest -q 03_SourceCode/tests/test_task59_demo_video_and_script.py 03_SourceCode/tests/test_task52_demo_a5_a9.py 03_SourceCode/tests/test_bi_dashboard_and_5seed.py
   ```
