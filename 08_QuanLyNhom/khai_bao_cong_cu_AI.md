# Khai báo sử dụng công cụ AI

| Ngày | Người | Công cụ | Phần dùng | Kiểm chứng |
|---|---|---|---|---|
| 03/12/2026 | Lên | Claude Code (Claude Opus 5.5) | Task 2: tìm link nguồn S1/S2, tải file, viết `src/data/raw.py`, notebook `00_kiem_tra_du_lieu_tho.ipynb`, bản nháp `04_Data/raw/NGUON.md` | SHA-256 S2 khớp hash OSF công bố; số dòng/cột/nhãn đọc lại từ output notebook; giấy phép đối chiếu bảng nguồn của nhóm |
| 03/12/2026 | Lên | Claude Code (Claude Opus 5.5) | Task 2: tìm giấy phép S1 cũ ngoài Kaggle, tìm bộ thay thế, tải bộ Hollenbeck, viết luật nhãn trực tiếp `s1_direct_label`, chạy lại notebook, viết `nhat_ky_thay_doi.md` | Giấy phép MIT đọc trực tiếp từ repo GitHub qua API; số nhãn đọc lại từ output notebook; luật nhãn đối chiếu README của tác giả |
| 03/12/2026 | Lên | Claude Code (Claude Opus 5.5) | Task 4: chọn 2 bài CLDL (Northcutt 2021, Wang & Strong 1996), điền 4 bài vào `Plan.xlsx`, sinh `BibTeX_Len_task04.md` | Nội dung bài S1/S2 lấy từ bảng khảo sát cũ của nhóm (đã đọc PDF); tên, năm, nơi công bố, DOI đối chiếu bằng tìm kiếm web (arXiv, NeurIPS, DBLP, RePEc) |
| 03/12/2026 | Lên | Claude Code (Claude Opus 5.5) | Task 10: viết `src/data/build.py`, `src/data/leak.py`, `scripts/00_build_dataset.py`, `configs/data.yaml`, test, notebook `01_build_dataset.ipynb`; chạy dựng dữ liệu, audit `s_leak`, so sánh biến thể lớp Thật chặt | Chạy script 2 lần cùng SHA-256 đầu ra; 10 test pytest trên bảng tự tạo; đọc lại log mâu thuẫn/trùng và bảng `s_leak` trong output notebook |
