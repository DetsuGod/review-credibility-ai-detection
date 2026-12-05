# [Task 43] Dashboard BI v1 — Hệ thống Thẻ KPI & Trang BI Giám sát CLDL

- **Mã công việc:** `[43]` (Tuần T4: 28/12–03/01/2027 — Mục plan `12.4`, `7`, `11.3 A7`)
- **Người phụ trách:** Khánh
- **Phụ thuộc:**
  - Task 21 (`03_SourceCode/src/quality/`: `score_quality`, `summarize`, `psi`, `simulated_batches`, `normalize_text`, `harmonize_category`; `06_Results/b4_cldl/*`)
  - Task 27 (`06_Results/b2_kien_truc_bi/KIEN_TRUC_VA_BI.md`, `KPI.csv`, `STAR_SCHEMA_DDL.sql`)
- **Sản phẩm triển khai:**
  - Backend phân tích BI & OLAP: `03_SourceCode/src/quality/bi_metrics.py`
  - Ứng dụng Streamlit đa trang: `03_SourceCode/demo/app.py` và **`03_SourceCode/demo/pages/04_BI_KPI_va_CLDL.py`** (kèm khung 5 trang còn lại `01_Du_doan.py`, `02_Lo_kiem_duyet.py`, `03_Do_do_test.py`, `05_Lam_giau_H1.py`, `06_Giam_sat.py` sẵn sàng cho Task 42, 46, 50, 52)
  - Kiểm thử tự động + Streamlit `AppTest`: `03_SourceCode/tests/test_bi_dashboard_and_5seed.py`
- **Phục vụ trực tiếp cho:** Task 48 (hoàn thiện Giai đoạn A/B Demo, tiêu chí A7 & B8).

---

## 1. Hướng dẫn chạy nhanh Dashboard BI v1

Chạy từ thư mục gốc repository (`ds317-nhom4`):
```powershell
$env:PYTHONPATH = "03_SourceCode"
streamlit run 03_SourceCode/demo/app.py
```
Sau khi mở trình duyệt, chọn trang **`04 BI KPI va CLDL`** ở thanh điều hướng bên trái.

---

## 2. Tuân thủ Thiết kế BI & Ràng buộc Trực quan hóa (`C5 §7.6, §9 lỗi 7`)

| Nguyên tắc thiết kế (Plan §12.4 & C5 §9) | Cách hiện thực trong `04_BI_KPI_va_CLDL.py` |
|---|---|
| **Số thành phần `<= 9` & Bố cục chữ Z** | Màn hình chính gồm **5 thẻ KPI hàng trên** (tổng hợp hiện tại + mục tiêu + độ lệch) và tối đa **3–4 biểu đồ/bảng** trong tab đang mở (`<= 9` thành phần hiển thị đồng thời). |
| **Con số luôn có ngữ cảnh & mục tiêu** | Mỗi thẻ `KPI-01..KPI-05` hiển thị đồng thời giá trị hiện tại, ngưỡng mục tiêu trong `KPI.csv` / `PRE_REGISTRATION.md`, độ lệch (*delta*), nhãn `[ĐẠT / CẢNH BÁO / CHƯA ĐẠT]` và chú thích nguồn đo. |
| **Không biểu đồ tròn nhiều lát, không 3D, không 2 trục $Y$** | Toàn bộ biểu đồ dùng `Altair` chuẩn 2D một trục $Y$ (`mark_bar` cho so sánh `V0 -> V1 -> V2`, `AccTEMPO M1/s_leak`, Trước/Sau cải thiện; `mark_line(point=True)` cho chuỗi `10` lô giả lập). |
| **Độ đo không cộng được (Non-additive OLAP, C5 §4.3)** | Hàm `bi_metrics.olap_rollup_non_additive()` tính `SUM(TP) / (SUM(TP) + SUM(FN))` và `SUM(FP) / (SUM(FP) + SUM(TN))` từ các cờ đếm gốc trong `fact_review_moderation`, tuyệt đối không lấy `AVG(tỷ lệ)`. |
| **Ghi chú minh bạch lô giả lập & không mở `test`** | Khẳng định rõ trục 10 lô `0..9` được chia theo thứ tự `review_id` (lô `0–4` là S1, lô `5–9` là S2); hàm `load_safe_split_df` chỉ cho phép đọc `train/val` đã kiểm SHA-256 `HASHES.json` và chặn cứng `"test"`. |

---

## 3. Ảnh chụp số liệu 5 Thẻ KPI hiện tại (Nạp trực tiếp từ kho kết quả thật)

| Mã KPI | Tên độ đo | Giá trị hiện tại (Pipeline v0 / Bước 4) | Mục tiêu (§12.4 & `PRE_REGISTRATION.md`) | Trạng thái | Ngữ cảnh & Hành động tiếp theo |
|---|---|---|---|---|---|
| **KPI-01** | Macro-F1 (3 lớp) | **`0,6950`** *(Pipeline v0 Meta; Text fallback `0,6690`)* | `>= 0,85` *(sàn `>= 0,80`)* | **Chưa đạt** (`-0,1550`) | Cần ghép Transformer Tầng 1/Tầng 2 (Task 33/40) & top-2 ML/DL S1 (Task 32/39) + tối ưu `τ`. |
| **KPI-02** | Recall lớp Giả | **`91,8%`** *(`4.947 / 5.387`)* | `>= 80,0%` | **ĐẠT** (`+11,8` điểm %) | Giữ mức Recall >= 80% khi siết ngưỡng `τ₂` ở Task 35. |
| **KPI-03** | Tỷ lệ tố oan (FPR Authentic) | **`72,4%`** *(`1.418 / 1.958` ở `τ₂=0,5`; PP `#6` S1 val: `43,7%`)* | `<= 15,0%` (`alpha=0,15`) | **Chưa đạt** (`+57,4` điểm %) | Bắt buộc hiệu chỉnh xác suất & đẩy ca biên vào vùng xám / quét `τ₂` tại Task 35. |
| **KPI-04** | Tỷ lệ đưa vào hàng đợi | **`0,0%`** *(`margin = 0` ở Pipeline v0)* | `<= 20,0%` (năng lực T&S) | **ĐẠT** *(chưa bật vùng xám)* | Sẽ đo kích thước hàng đợi thực tế khi Task 35 mở `margin > 0`. |
| **KPI-05** | Điểm CLDL (V2) & PSI | **DQ `0,9854`** *(5 khía cạnh vận hành)* \| `PSI = 0,000` | `DQ >= 0,95` \| `PSI < 0,25` | **ĐẠT** *(giới hạn `Timeliness = 0`)* | `AccTEMPO M1` tăng `0,398 -> 0,822`; nếu tính gộp `Timeliness=0` (GPT-2 2019) thì TB đủ 6 khía cạnh là `0,8211`. |

---

## 4. Trang BI CLDL — Tích hợp hàm `src.quality` của Lên

1. **Tab Báo cáo chuẩn Bước 4 (`06_Results/b4_cldl/`):**
   - Biểu đồ 6 khía cạnh qua các phiên bản `V0 -> V1 -> V2` (`Completeness 0,981 -> 0,981 -> 0,981`, `Uniqueness 0,990 -> 1,000`, `Validity 0,892 -> 0,998 -> 0,999`, `Accuracy 0,947 -> 0,947`, `Consistency 0,886 -> 0,998 -> 1,000`, `Timeliness 0,000`).
   - Biểu đồ đối chiếu `AccTEMPO M1` (`0,398 -> 0,380 -> 0,822`) và `s_leak` (`0,146 -> 0,500`).
   - Biểu đồ đường qua 10 lô giả lập `0..9` (chọn `V2` vs `V0`) + 2 bảng theo nguồn (`S1`/`S2`) và theo nhãn (`S1-Gia`, `S1-That`, `S2-CG`, `S2-OR`).
2. **Tab Chấm trực tiếp lô mới (A7):**
   - Gọi hàm `bi_metrics.evaluate_live_batch()` bọc trực tiếp `src.quality.score_quality`, `summarize`, `psi`, `normalize_text` và `harmonize_category`.
   - Hỗ trợ chọn lô mẫu thật từ `val` (`N=200..1500`, lọc theo lô giả lập `0..9`) hoặc tải lên CSV lô mới → chấm **Trước / Sau làm sạch**, tính **PSI** so với `train` (`word_count`, `rating`, và `p_AI`/`p_Gia` nếu có) và đánh cờ **Quality Gate (`PASS` / `WARN` / `QUARANTINE`)**.
3. **Tab Star Schema & OLAP:** Hiển thị kho độ đo `KPI.csv`, bảng 21 quy tắc `QUALITY_RULES.csv`, và ví dụ chạy trực tiếp hàm `olap_rollup_non_additive` theo `STAR_SCHEMA_DDL.sql`.

---

## 5. Kiểm thử tự động

- Chạy `python -m pytest 03_SourceCode/tests/test_bi_dashboard_and_5seed.py -v`: **`6 passed`** (kiểm tra `KPI-01..05`, OLAP non-additive `SUM/SUM`, `evaluate_live_batch` cải thiện `Validity` & `Consistency` khi gọi `score_quality`, chặn `load_safe_split_df("test")`, **chạy render thật cả `app.py` và `04_BI_KPI_va_CLDL.py` qua `streamlit.testing.v1.AppTest` không phát sinh ngoại lệ**, và rà đường dẫn cá nhân sạch 100%).
