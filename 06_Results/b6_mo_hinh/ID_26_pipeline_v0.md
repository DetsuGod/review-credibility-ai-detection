# Task [26] — Pipeline 2 tầng v0 (`src/serve/preprocess.py` & `src/pipeline/`)

> **Trạng thái:** Hoàn tất chạy thử end-to-end trên `val` (`N = 13.402` tổng, `N = 10.369` có nhãn 3 lớp `y_3lop`, không chạm `test`).
> **Script tái lập:** `03_SourceCode/scripts/04_pipeline_v0.py` (`seed = 317`).
> **Tệp kết quả máy:** `06_Results/b6_mo_hinh/id26_outputs/pipeline_v0_summary.json` và dòng `T26_pipeline_v0_val` trong `06_Results/nhat_ky_thuc_nghiem.csv`.

---

## 1. Kiến trúc mã nguồn dùng chung

1. **Tiền xử lý thống nhất train / đánh giá / phục vụ (`03_SourceCode/src/serve/preprocess.py`):**
   - Tái sử dụng `src.quality.dq.normalize_text` (giải mã HTML entity, Unicode NFC, đổi nháy cong sang thẳng, bỏ ký tự điều khiển, gộp khoảng trắng) cho `text` và `review_title`.
   - Sinh đủ các đặc trưng hợp lệ của Tầng 1 (`text_clean`) và Tầng 2 (`title_clean`, `word_count`, `text_wc_log`, `title_wc_log`, `title_missing`, `helpful_log`, `photos_log`, `helpful_missing`, `has_t2_meta`).
   - Chặn theo thiết kế toàn bộ 6 cột rò rỉ `FORBIDDEN_LEAK_COLS = ("vp", "rating", "category_raw", "product_id", "product_title", "review_date")`.
   - Kiểm chứng khớp 100% giữa chạy lô (`batch`) và chạy từng dòng (`single-row serve`) trên `500` dòng thật của `train.parquet` trong `03_SourceCode/tests/test_preprocess.py`.

2. **Pipeline 2 tầng (`03_SourceCode/src/pipeline/two_tier.py`):**
   - Thực thi đúng hàm $f(x)$ (Plan §2.3 & §4):
     - Tầng 1: `g₁` chấm `p_ai` trên `text_clean`; nếu $p_{\text{AI}} \ge \tau_1$ → `AI_Generated`.
     - Tầng 2: nếu $p_{\text{AI}} < \tau_1$, dùng `g₂_meta` khi `has_t2_meta = True`, hoặc tự động chuyển sang mô hình dự phòng chỉ văn bản `g₂_text` khi thiếu toàn bộ metadata S1; nếu $p_{\text{Giả}} \ge \tau_2$ → `Human_Fake`, ngược lại → `Human_Authentic`.
   - Xuất đồng thời nhãn hành động kiểm duyệt `action` (`Dang / Hang doi / Chan`) và `action_code` (`allow / queue / block_ai / block_fake`) tương thích Star Schema (Task 27), hỗ trợ vùng xám quanh $\tau_1, \tau_2$ (`margin_t1`, `margin_t2`).

---

## 2. Kết quả chạy thử trên `val` (`τ₁ = 0,5`, `τ₂ = 0,5`)

| Cấu hình Pipeline v0 | `Macro-F1` (3 lớp) | `F1_Authentic` | `F1_Fake` | `F1_AI` | `Recall_Fake` | `FPR tố oan` | `ROC-AUC` | `PR-AUC` |
|---|---|---|---|---|---|---|---|---|
| **Chính: `T1(LR) + T2(LR Meta)` (fallback=`T2_Text`)** | **0,695030** | 0,356789 | 0,817754 | 0,910549 | 0,918322 | **0,724208** | 0,884282 | 0,759953 |
| **Dự phòng chỉ văn bản: `T1(LR) + T2(LR Text)`** | **0,669019** | 0,278362 | 0,818145 | 0,910549 | 0,939113 | **0,803882** | 0,878757 | 0,745414 |

- **Kiểm định bootstrap ghép cặp theo `group_id` (`B = 2.000`, `seed = 317`, `3.395` cụm):**
  - Chênh lệch `Macro-F1(Meta) - Macro-F1(Text-fallback)` = **`+0,026012`**, `CI95 = [+0,016186, +0,033823]` (`significant = True`).
- **Ma trận nhầm lẫn bản chính (`N = 10.369`):**
  - `true_Human_Authentic (1.958)`: đoán `Human_Authentic = 540`, `Human_Fake = 1.400`, `AI_Generated = 18`.
  - `true_Human_Fake (5.387)`: đoán `Human_Authentic = 425`, `Human_Fake = 4.947`, `AI_Generated = 15`.
  - `true_AI_Generated (3.024)`: đoán `Human_Authentic = 104`, `Human_Fake = 365`, `AI_Generated = 2.555`.
- **Kiểm chứng phân nhánh trên toàn `val` (`13.402` dòng, gồm `3.033` dòng `S2-OR`):**
  - `skipped_ai`: `2.655` dòng bị chặn ngay ở Tầng 1.
  - `meta`: `7.312` dòng `S1` đi qua nhánh `g₂_meta`.
  - `fallback_text`: `3.435` dòng thiếu metadata (`S2-OR` lọt qua Tầng 1 + `S2-CG` sót ở Tầng 1) tự động dùng `g₂_text`.
  - Thử nghiệm bóc bỏ cột metadata trên `val` xác nhận `100%` dòng non-AI chuyển sang `fallback_text` và khớp hoàn toàn dự đoán của cấu hình chỉ văn bản.
- **Đối chiếu Task 18 (`PRE_REGISTRATION.md`):**
  - Số thực đo `Macro-F1 = 0,6950` (và `0,6690` cho fallback văn bản) khớp sát ước lượng giải tích trong Task 18 (`~0,6945` và `~0,6687`), đồng thời xác nhận `FPR tố oan = 72,42%` ở baseline tuyến tính vượt xa trần `alpha = 0,15` nên bước kế tiếp (Task 24–25 + Task 35) cần mô hình mạnh hơn và quét lưới $(\tau_1, \tau_2)$ trên OOF.
