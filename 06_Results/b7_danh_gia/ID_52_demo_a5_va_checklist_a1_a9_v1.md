# Báo cáo Task [52] — Hoàn thiện Demo A5 (Khớp 100% `so_lieu_chot.json`), Đạt đủ `A1–A9` & Giao diện Giai đoạn B

> **Ngày hoàn thiện:** 10/12/2026 | **Người phụ trách:** Lâm | **Đầu vào:** Task `42` (Demo GĐ A `A1–A6`), Task `43 + 48` (Khánh — BI CLDL `A7`), Task `51` (`06_Results/so_lieu_chot.json` & `06_Results/test_predictions/`).
> **Bàn giao trực tiếp cho:** **Task 56** (Kiệt tái lập máy sạch) và **Task 59** (Hải quay video demo dự phòng `≤ 3 phút` & kịch bản demo).

---

## 1. Xác thực Tiêu chí `A5` — Tái tính Trực tiếp Khớp 100% `06_Results/so_lieu_chot.json`

Trang `03_SourceCode/demo/pages/03_Do_do_test.py` (gọi `serve_service.verify_a5_final_test_metrics()`) đọc trực tiếp 11 tệp dự đoán trong `06_Results/test_predictions/`, kiểm tra SHA-256 với `manifest_sha256.json`, kiểm tra SHA-256 đóng băng của `PRE_REGISTRATION.md` (`adf24788...`) và nhật ký mở test duy nhất `TEST_ACCESS_LOG.csv` (`1` lần mở), sau đó tái tính toàn bộ độ đo bằng `src.eval.evaluate`:

- **Tổng kết kiểm định tự động (`A5`):** **`54/54` độ đo tái tính khớp 100%** (`abs_diff <= 1e-5` trên toàn bộ `7` cấu hình Pipeline 3 lớp `SYS-01..SYS-05` và `3` benchmark Tầng 2 `OpSpam / Deception / Cross-domain`), **`13/13` mã băm SHA-256 hợp lệ** (`PRE_REGISTRATION.md`, `TEST_ACCESS_LOG.csv`, `11/11` file `.parquet`).
- **Hệ thống Chính thức (`SYS-05: C5-M2_cal`, `v1_opspam/test`, `N = 3.342`):**
  - `Macro-F1 = 0.92651` (`CI95 [0.9077, 0.9452]`, vượt mục tiêu `KPI-01 >= 0.88`)
  - `Recall_Giả = 93.75%` (vượt mục tiêu `KPI-02 >= 85%`)
  - `FPR tố oan = 5.06%` (dưới xa trần `KPI-03 <= 10%`)
  - `F1_AI = 0.9937`, `T1 FPR_S1 = 0.31% <= 1%` (`KPI-04` đạt), `ECE = 0.0046`, hàng đợi `±0.05` chỉ `0.18%` (`6` ca).
- **Chế độ tương tác `A8`:** Bổ sung tab mô phỏng đánh đổi ngưỡng `(τ₁, τ₂, margin)` trực tiếp trên xác suất `SYS-05` (kèm đường cong `Precision / Recall / FPR / Hàng đợi` và nút tải CSV báo cáo chốt), tuyệt đối không thay đổi ngưỡng khóa chính thức trong `so_lieu_chot.json`.

---

## 2. Bảng kiểm Đạt Chuẩn `A1–A9` (Plan §11.3) & Giai đoạn B

| Mã | Yêu cầu (`Plan §11.3`) | Vị trí triển khai | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|---|---|
| **A1** | Nạp dữ liệu đơn lẻ (`text` + `polarity` v1) & tải CSV theo lô | `pages/01_Du_doan.py`, `pages/02_Lo_kiem_duyet.py` | **Đạt** | Có 4 mẫu `v1` từ `val` + form nhập tay + file uploader CSV |
| **A2** | Tiền xử lý train = serve 100% (`src.serve.preprocess`, 500 dòng) | `src/serve/preprocess.py`, `tests/test_preprocess.py` | **Đạt** | `pytest` so khớp 500 dòng `v1_opspam` trùng 100% |
| **A3** | Nạp đúng checkpoint đã huấn luyện, kiểm SHA-256 `05_Model/` | `serve_service.py`, `app.py`, `pages/01`, `pages/02` | **Đạt** | `verify_model_locks()` xác thực toàn bộ checkpoint local |
| **A4** | Hiển thị nhãn, `p_AI`, `p_Gia`, hành động, top đặc trưng & biểu đồ | `pages/01_Du_doan.py` | **Đạt** | Có banner quyết định, biểu đồ Altair n-gram, bảng PsyLing & Stylometry |
| **A5** | Độ đo `test` tái tính khớp 100% `so_lieu_chot.json` + nút kiểm hash | `pages/03_Do_do_test.py`, `serve_service.py` | **Đạt** | `54/54` độ đo khớp `100%`, `13/13` SHA-256 hợp lệ (`~0.21s`) |
| **A6** | Hàng đợi vùng xám ưu tiên kèm lý do, kích thước hàng đợi, tố oan dự kiến | `pages/02_Lo_kiem_duyet.py` | **Đạt** | Xếp hạng theo mức độ bất định + tải CSV kết quả chấm lô |
| **A7** | BI CLDL 6 khía cạnh + PSI cho lô tải lên, trước/sau 4 cải thiện của Lên | `pages/04_BI_KPI_va_CLDL.py` (Khánh Task 43+48) | **Đạt** | Giữ nguyên trọn vẹn 100%, không xung đột |
| **A8** | Thanh trượt `τ₁, τ₂`, xuất CSV báo cáo (Trang 01/02/03), khung H1/Giám sát | `pages/01`, `02`, `03`, `05` (T53), `06` (T46) | **Đạt** | Đầy đủ slider trade-off + nút xuất CSV báo cáo |
| **A9** | Thời gian trọn lượt `≤ 3 phút` (`st.cache_resource`/`st.cache_data`) | Toàn app (`app.py` + 6 trang) | **Đạt** | Tổng compute A1–A8 `< 5s`; kịch bản trình chiếu trọn lượt `≤ 145s` |

---

## 3. Hoàn thiện Giai đoạn B (Giao diện & Trải nghiệm trình chiếu — bàn giao cho Task 59)

- **Hệ thống giao diện thống nhất (Light-only, tương phản cao trên máy chiếu):** Giữ đúng bảng màu chuẩn `config.toml` (`#F8FAFC` nền, `#FFFFFF` thẻ, `#1E40AF` chính, `#0F172A` chữ) và `ui_theme.py` (`color-scheme: light`), bố cục chia tab gọn (`≤ 9` thành phần / màn hình theo C5 §9).
- **Lộ trình trình chiếu `≤ 3 phút` (`145 giây`) cho Hải (Task 59):**
  1. **0:00–0:20 (`Trang chủ app.py`):** Giới thiệu kiến trúc 2 tầng, trạng thái SHA-256 & 5 KPI tổng quan + badge `Test A5: SYS-05 = 0.92651, FPR = 5.06%`.
  2. **0:20–0:55 (`Trang 01 · Dự đoán 1 Review`):** Nạp mẫu Giả/AI → xem nhãn, `p_AI`, `p_Gia`, biểu đồ n-gram giải thích & tải CSV báo cáo.
  3. **0:55–1:25 (`Trang 02 · Lô & Hàng đợi A6`):** Chấm lô 300 review `v1_opspam/val`, kéo vùng xám để thấy hàng đợi ưu tiên & tỷ lệ tố oan.
  4. **1:25–2:00 (`Trang 03 · Độ đo Test A5 & A8`):** Bấm nút **Kiểm tra Hash & Tái tính 100%** (hiện `54/54` khớp & `13/13` SHA-256), xem bảng `SYS-01..SYS-05`, ma trận nhầm lẫn & tab mô phỏng `τ₁/τ₂`.
  5. **2:00–2:25 (`Trang 04 · BI CLDL A7` + `05/06`):** Tải CSV mẫu nhiễu xem 4 bước cải thiện CLDL + PSI (và lướt trang Làm giàu T53 / Giám sát T46 sau khi merge).

### Lệnh chạy Demo trên máy trình chiếu
```bash
streamlit run 03_SourceCode/demo/app.py
```
