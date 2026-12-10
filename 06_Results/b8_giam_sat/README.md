# Thư mục Bước 8 — Giám sát Mô hình, 6 Chế độ Lỗi & PSI (`06_Results/b8_giam_sat/` — Task [46])

> **Cập nhật:** 09/12/2026 | **Người phụ trách:** Khánh | **Nguyên tắc:** Mọi số liệu đo trên `train` (OOF tham chiếu) và `val` (`v1_opspam`, `v1_deception`); tuyệt đối không mở `test.parquet`.

## Danh mục tài liệu & minh chứng
- **Báo cáo đầy đủ Bước 8:** [ID_46_b8_giam_sat_va_che_do_loi_v1.md](ID_46_b8_giam_sat_va_che_do_loi_v1.md)
- **Bộ 3 bảng quản trị chuẩn hóa (`§11.1–11.2` + Đổi dữ liệu T2):**
  - `t46_monitoring_plan.csv` — Kế hoạch giám sát 6 chỉ số (`M-01..M-06`)
  - `t46_failure_modes.csv` — 6 chế độ lỗi (`FM-01..FM-06`, gồm **Lệch lĩnh vực** & **Employee Mimicry**)
  - `t46_retraining_policy.csv` — 3 cơ chế huấn luyện lại (Định kỳ, Kích hoạt có rào `C10 §9 Lỗi 7`, Champion–Challenger 14 ngày)
- **Kết quả đo thực nghiệm PSI / JSD / KS (`16_task46_b8_giam_sat_v1.py`):**
  - `t46_train_vs_val_drift.csv` — So khớp `train` vs `val` và chéo miền (`OpSpam S1` → `doctor + restaurant`)
  - `t46_batch_and_hotel_psi.csv` — PSI theo 10 lô giả lập `0..9`, 4 khách sạn OpSpam (`hilton/james/monaco/sofitel`) & 3 lĩnh vực Deception (`hotel/restaurant/doctor`)
  - `t46_prediction_score_drift.csv` — PSI/JSD/KS phân phối xác suất `p_AI` & `p_Gia` (gồm probe mô phỏng trôi)
  - `t46_monitoring_summary.json` — Tóm tắt JSON chuẩn RFC 8259
  - `t46_psi_batches_and_hotels.png`, `t46_score_distribution_and_alerts.png`
- **Mã nguồn & Trang Demo:**
  - `03_SourceCode/src/quality/monitoring.py`
  - `03_SourceCode/demo/pages/06_Giam_sat.py`
  - `03_SourceCode/tests/test_task46_monitoring_v1.py`
