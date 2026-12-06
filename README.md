# DS317 — Nhóm 4

Đồ án phát hiện review Human Authentic, Human Fake và AI Generated bằng kiến trúc phân loại hai tầng.

---

## THÔNG BÁO CẬP NHẬT DATASET TẦNG 2 (06/12/2026 — ĐÃ CHỐT)

> **Tất cả thành viên đọc kỹ ngay sau khi `git pull origin main`:**
> Do bộ `S1` cũ (Hollenbeck/He et al.) gặp lỗi cấu trúc nhãn theo sản phẩm, nhóm đã **chính thức đổi dữ liệu Tầng 2** sang **2 benchmark chuẩn đo riêng** (đã khóa split trên `main`):
> - **`v1_opspam` (S1a — benchmark chính):** OpSpam v1.4 (Ott et al. 2011, 2013 — 1.596 review khách sạn sau khử trùng, chia `12/4/4` khách sạn).
> - **`v1_deception` (S1b — benchmark đa lĩnh vực):** Deception (Li et al. 2014 — khách sạn, nhà hàng, bác sĩ; đo riêng, không gộp học với OpSpam).
> - **`S2` (Salminen 2022):** giữ nguyên `split` và `fold` theo `review_id`.
> - **Bản cũ `v0-s1-hollenbeck`** đã được khóa dấu vết tại Git tag `v0-s1-hollenbeck` (và lưu trữ EDA cũ trong `06_Results/b3_eda/_v0_s1_hollenbeck/`).

### Các tài liệu bắt buộc đọc trước khi làm lại
1. Bảng phân loại toàn bộ task làm lại / sửa / giữ: [`08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`](08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md)
2. Chi tiết bước làm mới dưới từng task (khối `[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]`): [`KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`](KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md)
3. Quy tắc đổi dữ liệu & dọn file cũ: [`CONTRIBUTION.md`](CONTRIBUTION.md) (mục *Quy tắc đổi bộ dữ liệu*)
4. Cách nạp split mới (`v1_opspam` / `v1_deception`): [`04_Data/processed/README.md`](04_Data/processed/README.md)

### Danh sách task cần làm lại / cập nhật theo thành viên *(Task 02, 04, 10, 11, 12 đã xong trên `main`)*

| Thành viên | Làm lại hoàn toàn (`LL`) | Sửa / chạy lại trên split mới (`S`) | Bắt đầu ngay (Đợt 1) |
|---|---|---|---|
| **Lên** | `21, 29, 31, 38` | `53` | `21, 29` |
| **Khánh** | `14` | `22, 27, 32, 39, 43, 46` | `14, 22, 27` |
| **Lâm** | `18` | `13, 24, 26, 35, 41, 42, 47, 51, 52` | `13, 18, 24` |
| **Hải** | — *(Task `23` giữ nguyên)* | `25, 33, 34, 40` | `25` |
| **Kiệt** | `30, 36, 37` | `9, 19, 20, 28, 44, 49, 54` | `19, 28, 30` |
| **Cả nhóm** | — | `45, 50, 55` | *(sau khi có kết quả mô hình)* |

### Quy tắc bắt buộc khi làm lại task (tránh conflict & sai quy trình)
1. **Tạo branch mới từ `main` mới nhất:** Tuyệt đối không code tiếp trên branch cũ thời `v0-s1-hollenbeck`.
2. **Xóa sạch file cũ & file sai quy trình của chính task đang làm lại:** Toàn bộ bản `v0` đã được lưu vĩnh viễn ở tag `v0-s1-hollenbeck`. Khi làm lại một task cho `v1-opspam` / `v1-deception`, **bắt buộc xóa các file output, notebook, script thừa hoặc file sai quy trình thuộc bản `v0` của task đó** (hoặc chuyển vào `_v0_s1_hollenbeck/` nếu cần giữ đối chiếu trực tiếp) để thư mục làm việc sạch, không bị conflict khi merge và không bị code `v1` nạp nhầm số liệu cũ.
3. **Tải đúng bộ `.parquet` mới từ Drive/Kaggle:** `git pull` chỉ cập nhật code và `HASHES.json`; tải `v1_opspam/` & `v1_deception/` từ Drive nhóm về `04_Data/processed/`.
4. **Không trộn số `v0` và `v1`, không mở `test.parquet`:** Ghi rõ `phien_ban_du_lieu` = `v1-opspam` hoặc `v1-deception` vào `06_Results/nhat_ky_thuc_nghiem.csv` và cập nhật `08_QuanLyNhom/khai_bao_cong_cu_AI.md`.

---

## Repository contract

This repository follows the folder tree defined in `KeHoach/KE_HOACH_DO_AN_DS317.md`, section 15. Kiệt manages the private GitHub repository. Large raw data and model checkpoints are stored outside GitHub; this repository stores their links, manifests, and SHA-256 hashes.

## Reproducibility

- Default seed: 317.
- Stability seeds: 2026–2030.
- Data access: `src.data.load_split(name)` after the locked split is produced.
- No absolute machine-specific paths.
- Every reported number must have a completed notebook, artifact, and experiment-log entry.

See `03_SourceCode/README.md` for setup and `KeHoach/` for the project plan.
