# Kịch bản Demo Nhóm 4 — Review Guard BI v1 (DS317) — Video dự phòng ≤ 3 phút

> **Tác giả:** Hải (Task 59) · **Phiên bản:** v1.1 (cập nhật xác nhận chạy trực tiếp **Pipeline `SYS-05`**) · **Tổng thời lượng kịch bản: 2:50 (170 giây) ≤ 3:00** (tiêu chí **A9**).
> **Pipeline Demo chính thức (Reconfirmed):** **`SYS-05` (`C5-M2_cal`, bản 1-seed `2026` phục vụ suy luận trực tiếp trên GPU)**: Tầng 1 = `DeBERTa-v3-base + CE (SYS-05 · Seed 2026)` (`05_Model/tier1/best_deberta_v3_ce_seed_2026.pt`), Tầng 2 = `Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (SYS-05 · Seed 2026)` (`05_Model/tier2/best_t2_h2_m2_qwen3b_v1opspam_seed2026.pt`, `T* = 0.7696`), ngưỡng chuẩn `τ₁ = 0.50`, `τ₂ = 0.55`, biên vùng xám `margin_t1 = margin_t2 = 0.05` (chọn một chạm qua nút **“Chọn nhanh Pipeline SYS-05 (M2 · 1-seed)”** trên thanh bên Trang 01 & Trang 02). *(Chế độ dự phòng trên máy không có GPU NVIDIA: nhánh CPU nhanh `LightGBM SVD128 + Stylometry` + `TF-IDF + LogisticRegression`, `τ₂ = 0.64`, chỉ dùng khi không có CUDA.)*
> **Nguồn số liệu:** mọi con số kết quả test lấy nguyên văn từ `06_Results/so_lieu_chot.json` (Task 51, mở `test` đúng 1 lần). Mọi mẫu nhập tay/CSV lấy **chỉ từ `val`** (`v1_opspam/val`), không mở `test`.
> **Ứng dụng:** `streamlit run 03_SourceCode/demo/app.py` (1 app chung: Trang chủ + 6 trang). Môi trường chạy: Python ≥ 3.11 với `03_SourceCode/requirements.txt` (`scikit-learn==1.9.1`, PyTorch CUDA + `bitsandbytes` + `peft`), 4 checkpoint `.joblib` + 2 checkpoint `SYS-05` `.pt` đã tải và khóa SHA-256 trong `05_Model/` (xem `05_Model/README.md`).

---

## 1. Tóm tắt luồng 2:50

| # | Mốc thời gian | Trang                             | Tiêu chí         |          Thời lượng |
| - | --------------- | --------------------------------- | ------------------ | ---------------------: |
| 0 | 0:00 – 0:12    | Trang chủ `app.py`             | A3, A9             |                   12 s |
| 1 | 0:12 – 0:42    | `01_Du_doan.py` (3 review mẫu) | A1, A2, A3, A4, A8 |                   30 s |
| 2 | 0:42 – 1:07    | `02_Lo_kiem_duyet.py`           | A1, A6, A8         |                   25 s |
| 3 | 1:07 – 1:32    | `03_Do_do_test.py`              | A5, A8             |                   25 s |
| 4 | 1:32 – 2:02    | `04_BI_KPI_va_CLDL.py` (Tab 2)  | A7                 |                   30 s |
| 5 | 2:02 – 2:27    | `05_Lam_giau_H1.py`             | A8 (H1)            |                   25 s |
| 6 | 2:27 – 2:50    | `06_Giam_sat.py` + kết         | A8, A9             |                   23 s |
|   |                 | **Tổng**                   | A1–A9             | **170 s = 2:50** |

---

## 2. Dữ liệu mẫu đã kiểm chứng (chỉ từ `v1_opspam/val`)

Cấu hình **Pipeline `SYS-05` (`M2 · 1-seed`)** khi quay (chọn qua nút **“Chọn nhanh Pipeline SYS-05 (M2 · 1-seed)”** trên thanh bên): `τ₁ = 0.50`, `τ₂ = 0.55`, `margin_t1 = margin_t2 = 0.05`; Tầng 1 = **DeBERTa-v3-base + CE (SYS-05 · Seed 2026)**; Tầng 2 = **Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (SYS-05 · Seed 2026, `T* = 0.7696`, thuần văn bản `text_only`)**. Kết quả **live** đo bằng `serve_service.explain_single_review` trên GPU CUDA (`0,28–0,33s/review` sau khi nạp cache):

| Mẫu                                          | `review_id` (val)    | Nhãn tham chiếu   | Hành động live (`SYS-05`)                               |   `p_AI` |         `p_Gia` | Nhánh T2         |
| --------------------------------------------- | ---------------------- | ------------------- | ------------------------------------------------------- | ---------: | ----------------: | ----------------- |
| **(a)** AI bị chặn ở Tầng 1         | `S2_09818`           | `AI_Generated`    | **`block_ai`** (CẢNH BÁO / CHẶN NỘI DUNG AI)  | `0.9998` | N/A (dừng ở T1) | `skipped_ai`    |
| **(b)** Review giả bị bắt ở Tầng 2 | `S1_pos_d_monaco_6`  | `Human_Fake`      | **`block_fake`** (CẢNH BÁO / CHẶN ĐÁNH GIÁ GIẢ) | `0.0003` |        `0.9934` | `fallback_text` |
| **(c)** Review thật được đăng     | `S1_pos_t_monaco_20` | `Human_Authentic` | **`allow`** (CHO PHÉP ĐĂNG)                  | `0.0005` |        `0.0041` | `fallback_text` |
| (d) *(dự phòng — vùng xám A6)*         | `S1_pos_t_monaco_5`  | `Human_Authentic` | `queue` (CHUYỂN HÀNG ĐỢI DUYỆT LẠI)                    | `0.0007` |        `0.5653` | `fallback_text` |

Văn bản đầy đủ của các mẫu (a)–(d) và kết quả live chi tiết lưu ở bản nháp `Y_DRAFT_TASK/draft_task_59/demo_3_reviews.json` và `sys05_live_probe.json` (trên UI: dán văn bản vào ô **Nội dung đánh giá (tiếng Anh)** rồi bấm **Phân Tích & Chấm Điểm 2 Tầng**). Sắc thái: (a) chọn `Không rõ / Bỏ trống` (mẫu S2), (b) và (c) chọn `Tích cực (Khen)`.

**Lô CSV mẫu:** `07_Demo/demo_sample_batch_val.csv` — 28 dòng từ `v1_opspam/val` (11 `AI_Generated` + 3 review S2 nhãn gốc `OR` + 6 `Human_Authentic` + 8 `Human_Fake`, đã gồm 2 dòng sao chép có chủ đích), cố ý có **nhiễu có kiểm soát**: 4 dòng sai định dạng (dấu cách kép/tab, `&amp;`, nháy cong `’`), 1 dòng trùng chính xác (`DEMO_DUP_EXACT_1`), 1 dòng gần trùng (`DEMO_DUP_NEAR_1`), các dòng S2 thiếu `polarity` (13 dòng được điền sau khi khử trùng), 14 dòng `category_raw` có hậu tố `_5`.

**Kết quả live kỳ vọng trên lô 28 dòng (chạy `SYS-05` trong `3,24s` trên GPU):**

| Trang          | Cấu hình (`SYS-05`)                               | Kết quả live                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| -------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Trang 02       | `SYS-05` chuẩn `τ₁=0.50`, `τ₂=0.55` | Tổng 28 · **Hàng đợi 2** (7,1 %) · Chặn AI **11** · Chặn Giả **8** · Cho phép **7** · Tố oan thực tế **0/6 (0,0 %)**                                                                                                                                                                                                                                                                                            |
| Trang 02       | kéo giảm `τ₂=0.45` (`τ₁=0.50`)        | Hàng đợi **0** (0,0 %) · Chặn AI **11** · Chặn Giả **10** · Cho phép **7** · Tố oan **2/6 (33,3 %)**                                                                                                                                                                                                                                                                                                                                             |
| Trang 04 Tab 2 | bật khử gần trùng                    | **28 → 26 dòng**; chuẩn hóa 9 văn bản + 14 danh mục; loại 1 trùng chính xác + 1 gần trùng; điền 13 `polarity`; điểm DQ vận hành **0,7912 → 0,8274 → 0,8358 → 0,8417 → 0,8583** (V0 → +1 → +2 → +3 → +4); Completeness 0,667 → 0,750, Uniqueness 0,929 → 1,000, Validity 0,944 → 1,000, Consistency 0,417 → 0,542; cổng **QUARANTINE**; Max PSI 2,33 (lô nhỏ 28 dòng ⇒ cảnh báo đỏ để minh họa) |

---

## 3. Số liệu test chính thức (khớp 100 % `06_Results/so_lieu_chot.json`)

Phân hệ **3 lớp trên `v1_opspam/test`, N = 3.342** (đọc trực tiếp trên Trang 03 — không gõ tay):

| Hệ thống                                 | τ₁ / τ₂           |          Macro-F1 |       Recall giả |                    FPR tố oan | Hàng đợi |
| ------------------------------------------ | --------------------- | ----------------: | ----------------: | -----------------------------: | ----------: |
| SYS-01                                     | 0.50 / 0.50           |           0.72741 |           0.85000 |          11,39 % (`0.11392`) |         290 |
| SYS-02                                     | 0.50 / 0.61           |           0.86913 |           0.85625 |          15,19 % (`0.15190`) |          31 |
| SYS-03_toof                                | 0.50 / 0.53           |           0.91861 |           0.92500 |           6,33 % (`0.06329`) |          14 |
| SYS-04                                     | 0.50 / 0.50           |           0.92064 |           0.93750 |           6,96 % (`0.06962`) |           5 |
| **SYS-05 (PRIMARY, `C5(M2_cal)`)** | **0.50 / 0.55** | **0.92651** | **0.93750** | **5,06 % (`0.05063`)** | **6** |

- `Macro-F1` SYS-05 = **0.92651** (viết `0,92651`), CI95 bootstrap **[0.90774; 0.94519]**.
- Paired bootstrap: SYS-05 − SYS-01 = **+0.19911** (CI95 [0.17252; 0.22471]); SYS-05 − SYS-02 = **+0.05738** (CI95 [0.03509; 0.08137]).
- Nút **“Kiểm tra Hash & Tái tính 100% Độ đo Test (A5)”** phải hiện **Khớp 100 %** (tái tính ≥ 50 độ đo và ≥ 13 mã SHA-256 từ 11 tệp dự đoán test).

---

## 4. Kịch bản chi tiết có mốc thời gian (lời thoại + thao tác UI)

> Quy ước: **[UI]** = thao tác trên giao diện; **🎙** = lời thoại tiếng Việt (đọc tự nhiên ~3,0 từ/giây).
> Mô hình đã nạp sẵn & cache trước khi bấm quay (`st.cache_resource`) ⇒ không có thời gian chờ nạp trong video (A9).

### Đoạn 0 · 0:00 – 0:12 · Trang chủ `app.py` — A3, A9

- **[UI]** Mở `http://localhost:8501`. Giữ màn hình 2 s ở dải **5 thẻ KPI**, cuộn nhẹ xuống **bảng xác thực SHA-256** (4 checkpoint “Hợp lệ”), rồi dừng ở lưới 6 thẻ trang.
- **🎙** “Đây là video dự phòng Nhóm 4 cho hệ thống Review Guard BI hai tầng chạy trực tiếp Pipeline chính thức SYS-05. Mô hình nạp từ `05_Model` và kiểm SHA-256 ngay trên trang chủ; trọn bộ sáu trang chạy dưới ba phút.”

### Đoạn 1 · 0:12 – 0:42 · `01_Du_doan.py` — A1, A2, A3, A4, A8

- **[UI]** Bấm **“01 · Dự Đoán Một Đánh Giá”**. Trên thanh bên bấm nút **“Chọn nhanh Pipeline SYS-05 (M2 · 1-seed)”** để kích hoạt `DeBERTa-v3-base + CE (Seed 2026)` ở Tầng 1, `Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (Seed 2026)` ở Tầng 2 và khóa ngưỡng `τ₁ = 0.50`, `τ₂ = 0.55`, biên `±0.05`.
- **Mẫu (a) 0:12 – 0:22:** dán văn bản `S2_09818` vào ô *Nội dung đánh giá (tiếng Anh)* → **Phân Tích & Chấm Điểm 2 Tầng**. Chỉ vào khung kết quả: **CẢNH BÁO / CHẶN NỘI DUNG DO AI VIẾT**, `p_AI = 0.9998`, T2 `skipped_ai`; lướt qua biểu đồ top n-gram đẩy về AI.
  - **🎙** “Mẫu một là review AI: tiền xử lý giống hệt lúc train, Tầng một DeBERTa-v3-base cho p_AI = 0,9998 nên chặn ngay, Tầng hai bỏ qua; biểu đồ chỉ rõ n-gram đẩy về AI.”
- **Mẫu (b) 0:22 – 0:32:** dán văn bản `S1_pos_d_monaco_6`, chọn `Tích cực (Khen)` → bấm chấm điểm. Chỉ vào **CẢNH BÁO / CHẶN ĐÁNH GIÁ GIẢ MẠO**, `p_AI = 0.0003`, `p_Gia = 0.9934`.
  - **🎙** “Mẫu hai là review người viết giả: qua Tầng một với p_AI = 0,0003 nhưng Tầng hai Qwen2.5-3B Hướng 2 M2 cho p_Gia = 0,9934 vượt ngưỡng 0,55 nên bị chặn, kèm đặc trưng tâm lý ngôn ngữ.”
- **Mẫu (c) 0:32 – 0:42:** dán văn bản `S1_pos_t_monaco_20`, chọn `Tích cực (Khen)` → chấm. Chỉ vào **CHO PHÉP ĐĂNG**, `p_AI = 0.0005`, `p_Gia = 0.0041`; chỉ nút **Tải báo cáo CSV**.
  - **🎙** “Mẫu ba là review thật, cả hai xác suất đều rất thấp dưới ngưỡng nên cho phép đăng. Có thể chỉnh ngưỡng τ₁, τ₂ và tải báo cáo CSV.”

### Đoạn 2 · 0:42 – 1:07 · `02_Lo_kiem_duyet.py` — A1 (lô), A6, A8

- **[UI]** Bấm trang 02. Chọn **“Tải lên tệp CSV của bạn”**, bấm nút **“Chọn nhanh Pipeline SYS-05 (M2 · 1-seed)”** (`τ₁ = 0.50`, `τ₂ = 0.55`), rồi tải `07_Demo/demo_sample_batch_val.csv` (28 dòng). Chỉ 5 thẻ số: **Hàng đợi 2 (7,1 %) · Chặn AI/Giả 11/8 · Cho phép 7 · Tố oan 0/6 (0,0 %)**. Cuộn tới bảng **Danh sách hàng đợi ưu tiên kiểm duyệt thủ công** (cột `priority_score`, `moderation_reason`). Kéo `τ₂` từ `0.55 → 0.45`: hàng đợi giảm về **0**, Chặn Giả tăng **10**, tố oan tăng lên **2/6 (33,3 %)**; chỉ nút **Tải xuống kết quả chấm lô (CSV)**.
- **🎙** “Chuyển sang chấm theo lô bằng SYS-05: tải tệp CSV 28 review lấy từ tập val. Hệ thống cho 11 ca chặn AI, 8 ca chặn giả, 7 ca cho phép và 2 ca vào hàng đợi vùng xám với 0 trên 6 ca tố oan. Khi hạ ngưỡng τ₂ xuống 0,45, hàng đợi giảm về 0 nhưng số ca tố oan tăng lên hai trên sáu, giúp kiểm duyệt viên cân đối trực tiếp và xuất báo cáo CSV.”

### Đoạn 3 · 1:07 – 1:32 · `03_Do_do_test.py` — A5, A8

- **[UI]** Bấm trang 03. Chỉ dải số chốt **SYS-05**: Macro-F1 **0.92651**, Recall giả **0.9375**, FPR tố oan **5,06 %**, hàng đợi **6**. Mở bảng 5 hệ thống **SYS-01 … SYS-05** (0.72741 → 0.92651). Bấm nút **“Kiểm tra Hash & Tái tính 100% Độ đo Test (A5)”** → hiện **Khớp 100 %**; mở tab **2 · Xác thực** để thấy SHA-256 của 11 tệp dự đoán test.
- **🎙** “Trang ba là kết quả test chính thức, mở đúng một lần. Hệ thống chính SYS-05 đạt Macro-F1 không phẩy chín hai sáu năm một, Recall giả không phẩy chín ba bảy lăm, tỷ lệ tố oan năm phẩy không sáu phần trăm, so với SYS-01 chỉ bảy hai bảy bốn. Bấm nút kiểm tra: số liệu được tái tính trực tiếp từ các tệp dự đoán và khớp một trăm phần trăm với so lieu chot, cùng mã SHA-256.”

### Đoạn 4 · 1:32 – 2:02 · `04_BI_KPI_va_CLDL.py` — A7

- **[UI]** Bấm trang 04. Giữ 3 s ở **5 thẻ KPI**, rồi chuyển **Tab 2 “Chấm CLDL & PSI Lô Trực tiếp (A7)”**. Chọn **“Tải lên CSV lô mới”**, tải `07_Demo/demo_sample_batch_val.csv`. Cuộn qua: dòng **Quality Gate** + số dòng **28 → 26**; biểu đồ **Trước (V0) / Sau đủ 4 cải thiện** theo **6 khía cạnh**; bảng **PSI**; mục **chi tiết cộng dồn V0 → +(1) → +(2) → +(3) → +(4)** (DQ 0,7912 → 0,8583).
- **🎙** “Trang bốn là bảng điều khiển BI chất lượng dữ liệu. Tôi tải lên cùng lô 28 review có nhiễu: hệ thống chấm sáu khía cạnh chất lượng và PSI so với tập train. Sau bốn bước cải thiện của Lên — chuẩn hóa văn bản và danh mục, khử trùng chính xác, khử gần trùng, điền khuyết polarity — còn 26 dòng và điểm chất lượng vận hành tăng từ 0,7912 lên 0,8583. Cổng chất lượng và PSI cho biết lô nào cần cách ly hay huấn luyện lại.”

### Đoạn 5 · 2:02 – 2:27 · `05_Lam_giau_H1.py` — A8 (trang Làm giàu H1)

- **[UI]** Bấm trang 05. **Tab “1 · Bước 5 (D0–D3)”**: chỉ biểu đồ Δ Macro-F1 so với D0 và bảng 6 cụm C0–C5. Chuyển **Tab “2 · Hướng 1 và 4 cổng”**: chỉ bảng trạng thái **4 cổng G1–G4** và biểu đồ *Raw so với có làm giàu*; cuộn tới khối **“Chuyển tiếp Hướng 1 → Hướng 2”**.
- **🎙** “Trang năm trình bày bước làm giàu dữ liệu. Với bốn ngữ cảnh D0 đến D3, đối chiếu sáu họ mô hình và năm seed, nền Raw D0 được chốt cho phần cơ bản. Ở Hướng một, mỗi ứng viên làm giàu phải qua bốn cổng G1 đến G4; Hướng một đã đóng và nhóm chuyển sang Hướng hai, chính là hệ thống SYS-05.”

### Đoạn 6 · 2:27 – 2:50 · `06_Giam_sat.py` + kết — A8, A9

- **[UI]** Bấm trang 06. Chọn **“Theo Lô giả lập 0..9 (val)”** (mặc định Lô 0): chỉ 4 thẻ tổng quan (mức cảnh báo, Max PSI), biểu đồ PSI từng đặc trưng với ngưỡng 0.10 / 0.25. Chuyển **Tab “Kế hoạch Bước 8 (§11.1), 6 Chế độ lỗi (§11.2)”**: chỉ danh mục chế độ lỗi và cơ chế **huấn luyện lại** (định kỳ · kích hoạt · champion–challenger). Quay lại Trang chủ 2 s làm cảnh kết.
- **🎙** “Cuối cùng là giám sát: PSI, JSD và KS theo lô, khách sạn và lĩnh vực, cảnh báo vàng từ không phẩy một và đỏ từ không phẩy hai lăm, kèm danh mục chế độ lỗi và quy tắc kích hoạt huấn luyện lại. Toàn bộ lượt demo, từ nhập một review đến giám sát, chạy chưa đến ba phút với mô hình nạp sẵn. Xin cảm ơn.”

---

## 5. Ánh xạ tiêu chí A1–A9 (KeHoach §11.3)

| Mã          | Chức năng (tiêu chí đạt)                                           | Thể hiện trong video                                                              | Mốc                               |
| ------------ | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- | ---------------------------------- |
| **A1** | Nạp 1 review + CSV theo lô                                             | Dán 3 review (Trang 01) + tải `demo_sample_batch_val.csv` (Trang 02, Trang 04)  | 0:12–0:42, 0:42–1:07             |
| **A2** | Tiền xử lý train = serve (`src.serve.preprocess`, pytest 500 dòng) | Nêu trong lời thoại mẫu (a); dòng chữ “Chống rò rỉ A2” cuối Trang 01    | 0:12–0:22                         |
| **A3** | Chạy đúng checkpoint, SHA-256 khớp `05_Model/`                     | Bảng SHA-256 Trang chủ; thẻ “Khóa SHA-256 T1/T2: Hợp lệ” Trang 01           | 0:00–0:12, 0:32–0:42             |
| **A4** | Nhãn, `p_AI`, `p_Gia`, hành động, lý do + biểu đồ            | Ba mẫu (a)(b)(c): `block_ai` / `block_fake` / `allow` + top n-gram + PsyLing | 0:12–0:42                         |
| **A5** | Độ đo test tái tính khớp 100 % `so_lieu_chot.json` + nút hash   | Trang 03: SYS-05 `0.92651`, nút kiểm tra → Khớp 100 %                         | 1:07–1:32                         |
| **A6** | Hàng đợi ưu tiên + lý do + số tố oan dự kiến                   | Trang 02 (`SYS-05`): 2 ca hàng đợi, `moderation_reason`, tố oan 0/6 → 2/6     | 0:42–1:07                         |
| **A7** | BI CLDL: 6 khía cạnh + PSI + trước/sau cải thiện                   | Trang 04 Tab 2: DQ 0,7912 → 0,8583, 28 → 26 dòng                                 | 1:32–2:02                         |
| **A8** | Slider τ₁/τ₂, xuất CSV, trang Làm giàu H1 (+ Giám sát)          | Slider Trang 01 & 02, nút CSV, Trang 05 (4 cổng), Trang 06                        | 0:32–0:42, 0:42–1:07, 2:02–2:50 |
| **A9** | ≤ 3 phút, nạp sẵn mô hình + cache, có video dự phòng            | Tổng 2:50; chính video này là bản dự phòng                                   | toàn bộ                          |

---

## 6. Danh mục kiểm tra trước khi quay lại / khi trình chiếu trực tiếp

1. `python -m pytest -q 03_SourceCode/tests/test_bi_dashboard_and_5seed.py 03_SourceCode/tests/test_task52_demo_a5_a9.py` → toàn bộ PASS.
2. Mở Trang 01, 02, 04 một lần trước khi quay để nạp cache mô hình (không để người xem thấy vòng quay “Đang nạp…”).
3. Độ phân giải 1920×1080, hiển thị con trỏ chuột trực quan, không hiển thị đường dẫn cá nhân hay thanh địa chỉ có tên người dùng.
4. Nếu mạng/CPU chậm trong buổi trình bày trực tiếp: phát lại video dự phòng (mục 7).

---

## 7. Metadata video dự phòng (Task 59 — đã khóa SHA-256)

| Trường                 | Giá trị                                                                                                                                          |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tên tệp                | `demo_du_phong_Hai_20261211_task59_v1.mp4`                                                                                                       |
| Thời lượng            | `09:40` (`580.80` giây — bản quay trực tiếp có thuyết minh chi tiết trọn 6 trang trên `SYS-05`; thao tác thuần không thuyết minh `< 3` phút đạt A9)                                                                                    |
| Độ phân giải / codec | `1862x876` · H.264 (`avc1`, `yuv420p`, `30 fps`) · Audio `AAC 48 kHz stereo 192 kb/s` (thuyết minh tiếng Việt trực tiếp, không phụ đề)                                   |
| Pipeline trình diễn  | **Primary `SYS-05` (`M2 · 1-seed`)**: `DeBERTa-v3-base + CE (Seed 2026)` + `Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (Seed 2026, T* = 0.7696)`, `τ₁ = 0.50`, `τ₂ = 0.55` |
| Dung lượng             | `261,15 MB` (`273.839.499` bytes)                                                                                                                  |
| SHA-256                  | `8eba25f08c1b4ef7fadf837369d5c5ab829d3645cc206a9f60c6f35a08fa34e1`                                                                               |
| Vị trí lưu trữ       | tệp MP4 lưu cục bộ trong `07_Demo/` và chia sẻ nhóm trên Google Drive `DoAnFinal/07_Demo/` (không commit lên Git do vượt giới hạn `100 MB` của GitHub) |
