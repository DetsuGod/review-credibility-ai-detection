# [Task 43 — Bản `v1`] Dashboard BI v1: Hệ thống KPI `PRE_REGISTRATION` & Trang BI CLDL 5 Chiều Mới

> **Cập nhật bản `v1` (`KE_HOACH_DOI_DU_LIEU_T2.md`, `CHI_TIET_CONG_VIEC_THEO_ID.md` [43], `ui-ux-pro-max`):** Tận dụng và nâng cấp toàn bộ ứng dụng web Streamlit cũ (`03_SourceCode/demo/`) lên dữ liệu chuẩn `v1_opspam` và `v1_deception`, đồng bộ ngưỡng `KPI-03 (<= 10%, alpha = 0.10)` theo `PRE_REGISTRATION.md`, và bổ sung phân tích BI đầy đủ theo **5 chiều mới (`domain`, `entity`, `polarity`, `source`, `label_raw`)**.

- **Mã công việc:** `[43]` (Tuần T4 — Mục plan `12.4`, `7`, `11.3 A7`)
- **Người phụ trách:** Khánh
- **Phụ thuộc:**
  - Task 21 `v1` (`03_SourceCode/src/quality/dq.py`, `acctempo.py`, `06_Results/b4_cldl/v1_opspam/`, `06_Results/b4_cldl/v1_deception/`)
  - Task 27 (`06_Results/b2_kien_truc_bi/KIEN_TRUC_VA_BI.md`, `KPI.csv`, `STAR_SCHEMA_DDL.sql`)
  - Task 35 `v1`, Task 33 `v1`, Task 32/39 `v1` (`06_Results/b6_mo_hinh/id35_outputs/`, `id33_outputs/`, `id39_outputs/`)
- **Sản phẩm triển khai:**
  - Backend BI, OLAP `SUM/SUM` & phân tích đa chiều `v1`: `03_SourceCode/src/quality/bi_metrics.py`
  - Kho KPI cập nhật `v1`: `06_Results/b2_kien_truc_bi/KPI.csv`
  - Giao diện Web & Design System (`ui-ux-pro-max` Data-Dense Light-only): `03_SourceCode/demo/ui_theme.py`, `03_SourceCode/demo/app.py`, **`03_SourceCode/demo/pages/04_BI_KPI_va_CLDL.py`**
  - Kiểm thử tự động + Streamlit `AppTest`: `03_SourceCode/tests/test_bi_dashboard_and_5seed.py`
- **Phục vụ trực tiếp cho:** Task 48 (hoàn thiện Giai đoạn A/B Demo, tiêu chí A7 & B8).

---

## 1. Hướng dẫn chạy Dashboard BI `v1`

Chạy từ thư mục gốc repository (`ds317-nhom4`):
```powershell
$env:PYTHONPATH = "03_SourceCode"
streamlit run 03_SourceCode/demo/app.py
```
Sau khi mở trình duyệt, chọn trang **`04 BI KPI va CLDL`** ở thanh điều hướng bên trái, sau đó chuyển đổi giữa **`v1_opspam`** và **`v1_deception`** (hai benchmark đo tách biệt hoàn toàn, không gộp `train`).

---

## 2. Tuân thủ Thiết kế BI (`C5 §7.6, §9 lỗi 7`) & `ui-ux-pro-max`

| Nguyên tắc thiết kế (`Plan §12.4`, `C5 §9`, `ui-ux-pro-max`) | Cách hiện thực trong `04_BI_KPI_va_CLDL.py` & `ui_theme.py` |
|---|---|
| **Data-Dense Dashboard (`Variance=4, Motion=2, Density=8`)** | Nền sáng tương phản cao >= 4.5:1 (`#F8FAFC` / `#FFFFFF` / `#0F172A` / `#1E40AF`), khóa Light-only tại `.streamlit/config.toml`, font `Fira Sans` + `Fira Code` tabular-nums. |
| **Số thành phần `<= 9` & Bố cục chữ Z** | Phần trên gồm bộ chọn benchmark + **5 thẻ KPI (`KPI-01..KPI-05`)**, phần dưới tách thành 3 tab gọn (`<= 9` thành phần hiển thị cùng lúc). |
| **A11y & Biểu đồ không chỉ dựa vào màu** | Bỏ toàn bộ emoji cấu trúc (dùng SVG inline `aria-hidden="true"`), focus ring `2px solid` (`:focus-visible`), hỗ trợ `prefers-reduced-motion`, biểu đồ đường 10 lô dùng đồng thời **màu sắc + kiểu nét đứt (`strokeDash`) + điểm đánh dấu** kèm bảng dữ liệu mở rộng (A11y Fallback Table). |
| **Độ đo không cộng được (Non-additive OLAP, C5 §4.3)** | Hàm `bi_metrics.olap_rollup_non_additive()` cộng dồn từ cờ đếm gốc (`SUM(TP) / (SUM(TP) + SUM(FN))` ở hạt `1 review`), hỗ trợ GROUP BY theo `domain`, `entity`, `polarity`, `source`, `label_raw`, `batch_date`. |
| **An toàn dữ liệu `test`** | `load_safe_split_df()` chỉ đọc `train` / `val` đã kiểm SHA-256 `HASHES.json`, ném `PermissionError` khi gọi `"test"`. |

---

## 3. Ảnh chụp số liệu 5 Thẻ KPI `v1` (Nạp trực tiếp từ kho kết quả thật)

### 3.1 Benchmark chính `v1_opspam` (`N_val_3lop = 3,343`, Task 35 + Task 33 + Task 21)

| Mã KPI | Tên độ đo | Giá trị hiện tại (`v1_opspam`) | Mục tiêu (`PRE_REGISTRATION v1` / §12.4) | Trạng thái | Ngữ cảnh & Đối chứng SOTA `v1` |
|---|---|---:|---|---|---|
| **KPI-01** | Macro-F1 (3 lớp) | **`0.8837`** | `>= 0.85` *(sàn `>= 0.82`)* | **Đạt** (`+0.0337`) | 2 tầng Task 35 (`DeBERTa+CoCoDet + #2a`); T2 độc lập `Qwen2.5-3B` đạt `0.9248`, `#2a` 5-seed `0.8679`. |
| **KPI-02** | Recall lớp Giả | **`86.9%`** | `>= 80.0%` *(mục tiêu `>= 85%`)* | **Đạt** (`+6.9` điểm %) | 2 tầng Task 35 (`τ2=0.61`); `Qwen2.5-3B` đạt Recall `91.9%`. |
| **KPI-03** | Tỷ lệ tố oan (FPR) | **`17.0%`** | **`<= 10.0%` (`alpha=0.10`)** | **Chưa đạt** (`+7.0` điểm %) | Hard `@τ2=0.61: 17.0%` (`Auto` vùng xám `±0.05: 14.8%`); T2 **`Qwen2.5-3B` đạt `6.9%` (`Đạt <= 10%`)**. |
| **KPI-04** | Hàng đợi & T1 S1-FPR | **`0.75%`** | `<= 20.0%` & `T1 FPR_S1 <= 1%` | **Đạt** | Vùng xám `±0.05` chỉ chiếm `0.75%` lô; T1 `DeBERTa+CoCoDet` đạt `F1_AI = 0.9965` (`FPR_S1 = 0.63%`). |
| **KPI-05** | Điểm CLDL (`V2`) & PSI | **DQ `0.9661`** \| `PSI = 0.000` | `DQ >= 0.95` \| `PSI < 0.25` | **Đạt** | `AccTEMPO M1: 0.000 -> 0.711` (`s_leak = 0.500`); TB đủ 6 khía cạnh = `0.8051` vì `Timeliness = 0`. |

### 3.2 Benchmark đa lĩnh vực `v1_deception` (`N_val = 566`, theo dõi tách biệt)

| Mã KPI | Tên độ đo | Giá trị hiện tại (`v1_deception`) | Trạng thái | Ngữ cảnh `v1_deception` |
|---|---|---:|---|---|
| **KPI-01** | Macro-F1 (T2 Đa miền) | **`0.8328`** (`PP #2a` 5-seed) / **`0.9121`** (`Qwen2.5-3B`) | Cảnh báo (`-0.0172` vs 0.85) | `hotel 0.8149 / doctor 0.8469 / restaurant 0.8873` (`PP #2a`). |
| **KPI-02** | Recall lớp Giả | **`89.6%`** (`293/327`, `PP #2a`) / **`95.4%`** (`Qwen2.5-3B`) | **Đạt** (`>= 80%`) | Vượt sàn bắt buộc trên cả 3 lĩnh vực. |
| **KPI-03** | Tỷ lệ tố oan (FPR) | **`23.8%`** (`57/239`, `PP #2a`) / **`13.8%`** (`Qwen2.5-3B`) | Chưa đạt (`<= 10%`) | Chênh lệch rõ theo cực tính (`neg 29.1%` vs `pos 21.3%`). |
| **KPI-04** | T1 Lệch miền (`Nguoi -> AI`) | **`0.00%`** queue \| `T1 FPR = 0.35%` | **Đạt** (`<= 1%`) | Toàn bộ `v1_deception` là review Người; baseline T1 chặn tốt lối tắt miền. |
| **KPI-05** | Điểm CLDL (`V2`) & PSI | **DQ `0.9926`** \| `PSI = 0.000` | **Đạt** | `AccTEMPO M1: 0.000 -> 0.685` (`s_leak = 0.500`); TB đủ 6 = `0.8272`. |

---

## 4. Trang BI theo 5 Chiều Mới & Chấm Lô Trực tiếp (`A7`)

1. **Tab 1 — Báo cáo `V0 -> V2`, `AccTEMPO M1` & 5 Chiều Mới (`[43]`):**
   - Kết nối trực tiếp `06_Results/b4_cldl/v1_opspam/` và `06_Results/b4_cldl/v1_deception/` (`diem_6_khia_canh_theo_phien_ban.csv`, `acctempo_M2_M1.csv`, `diem_theo_lo_gia_lap.csv`).
   - Bộ lọc tương tác cắt đồng thời **CLDL (`score_quality`)** và **Hiệu năng mô hình `v1` (Task 33 / 35 / 39)** theo **5 chiều mới**: `domain` (lĩnh vực), `entity` (khách sạn / danh mục), `polarity` (cực tính), `source` (nguồn `S1`/`S2`), `label_raw` (nhãn gốc).
2. **Tab 2 — Chấm trực tiếp `score_quality` & `PSI` Lô Mới (`A7`):**
   - Hỗ trợ mẫu khóa `val` của `v1_opspam` hoặc `v1_deception`, hoặc tải lên CSV chuẩn `v1` (**không bắt buộc `rating`** với review `S1`).
   - Tự động chạy Trước/Sau làm sạch (`normalize_text`, `harmonize_category`), tính PSI vs `train` (`word_count`, `char_len`, `rating` S2 nếu có), đánh cờ **Quality Gate (`PASS` / `WARN` / `QUARANTINE`)**, và xuất bảng CLDL trực tiếp theo từng chiều mới.
3. **Tab 3 — Kho KPI `v1`, Star Schema Mới & OLAP `SUM/SUM`:**
   - Hiển thị `KPI.csv`, bảng ánh xạ Star Schema `v1` (`dim_entity` thay `dim_product`, bổ sung `dim_domain`, `dim_polarity`), 25 quy tắc `QUALITY_RULES.csv` (`Q-01..Q-25`), và minh họa OLAP `SUM/SUM` trên từng chiều mới.

---

## 5. Kiểm thử tự động

- Kiểm thử tại `03_SourceCode/tests/test_bi_dashboard_and_5seed.py`: **`10 passed`** (kiểm tra `KPI-01..05` với `KPI-03 <= 10%`, `compute_current_kpis` trên cả `v1_opspam` & `v1_deception`, `olap_rollup_non_additive` qua 5 chiều, `evaluate_live_batch` không cần `rating` cho `v1_deception`, chặn `load_safe_split_df("test")`, **render thực toàn bộ `app.py`, 6 trang con và chuyển đổi `v1_opspam`/`v1_deception` trên `04_BI_KPI_va_CLDL.py` qua `streamlit.testing.v1.AppTest`**, kiểm config Light-only và rà đường dẫn cá nhân sạch 100%).
