# [Task 48 — Demo A7] BI Chất lượng Dữ liệu (CLDL) & PSI cho Lô Tải lên

> **Cập nhật (`CHI_TIET_CONG_VIEC_THEO_ID.md` [48], Plan §11.3 A7, C4 §7.4–7.7):** Hoàn thiện Tab 2 của `03_SourceCode/demo/pages/04_BI_KPI_va_CLDL.py` và backend `03_SourceCode/src/quality/bi_metrics.py` cho phép người dùng tải lên bất kỳ tệp CSV lô mới chuẩn `v1`, chấm tự động **6 khía cạnh CLDL** (`Completeness, Uniqueness, Timeliness, Validity, Accuracy, Consistency`), **PSI so với tập `train`** (`word_count`, `char_len`, `rating` S2, xác suất `p_ai`/`p_gia` nếu có), và trình bày **Trước / Sau cộng dồn qua đủ 4 bước cải thiện của Lên**.

- **Mã công việc:** `[48]` (Phụ thuộc Task 42, Task 43)
- **Người phụ trách:** Khánh
- **Sản phẩm triển khai:**
  - Hàm đánh giá 4 bước cộng dồn & fallback gần trùng không cần `datasketch`: `03_SourceCode/src/quality/bi_metrics.py` (`apply_stepwise_four_improvements`, `safe_duplicate_flags`, `build_sample_upload_csv`, `evaluate_live_batch`)
  - Giao diện Web Tab A7 (`<= 9` thành phần, Light-only `ui-ux-pro-max`): `03_SourceCode/demo/pages/04_BI_KPI_va_CLDL.py`, cập nhật thẻ điều hướng `03_SourceCode/demo/app.py`
  - Kiểm thử đơn vị & `AppTest`: `03_SourceCode/tests/test_bi_dashboard_and_5seed.py`

---

## 1. Chuỗi 4 bước cải thiện của Lên được chạy trực tiếp trên lô tải lên

Khi người dùng tải lên CSV (tối thiểu 4 cột `review_id, source, text, label_raw`; tùy chọn `rating, category_raw, domain, entity, polarity`), hàm `apply_stepwise_four_improvements()` chạy và chấm điểm `score_quality()` sau từng bước:

| Bước | Phép biến đổi (`src.quality.dq` / `src.data.build`) | Khía cạnh cải thiện chính |
|---|---|---|
| **`V0 (Lô thô)`** | Đọc nguyên lô tải lên, chuẩn hoá khoảng trắng tên cột và chấm `score_quality` | Mốc gốc trước khi làm sạch |
| **`+ (1) Chuẩn hoá văn bản & danh mục`** | `normalize_text` (HTML unescape, NFC, nháy chuẩn, gộp `\s+`) + `harmonize_category` (bỏ hậu tố `_5`) | `Validity`, `Consistency` |
| **`+ (2) Khử trùng chính xác`** | `dedup_exact` loại bản trùng nguyên văn bản chuẩn hoá & nhóm mâu thuẫn nhãn | `Uniqueness` |
| **`+ (3) Khử gần trùng (Jaccard >= 0.90, k=5)`** | Gọi `dedup_near` (MinHashLSH) hoặc tự chuyển sang chỉ mục ngược Jaccard 5-shingle chính xác nếu thiếu `datasketch` | `Uniqueness` |
| **`+ (4) Điền khuyết polarity S2`** | Dùng `impute_column(..., method="tu_rating")` (nếu có `rating` 1–5) hoặc `phan_phoi_nguon_co`, đồng thời giữ cô lập `polarity` khỏi `model_input` (`s_leak = 0.500`) | `Completeness` (không gây rò rỉ) |

Ngoài ra, người dùng có thể bấm **"Tải CSV mẫu có nhiễu (A7)"** (sinh hoàn toàn từ `val`, không mở `test`) để thử tải lên ngay trên trình duyệt, xem bảng **Trước / Sau + diễn biến 4 bước + PSI vs `train` + Quality Gate (`PASS`/`WARN`/`QUARANTINE`) + cắt CLDL 5 chiều mới**, rồi tải xuống **CSV lô đã làm sạch** để đưa sang Trang 02 kiểm duyệt.

## 2. Chạy và kiểm thử

```powershell
$env:PYTHONPATH = "03_SourceCode"
python -m streamlit run 03_SourceCode/demo/app.py
```

Kiểm thử qua `pytest`: `03_SourceCode/tests/test_bi_dashboard_and_5seed.py` kiểm tra `test_task48_stepwise_four_improvements_and_sample_csv_upload` và render thực `AppTest` cả `app.py` + 6 trang con.
