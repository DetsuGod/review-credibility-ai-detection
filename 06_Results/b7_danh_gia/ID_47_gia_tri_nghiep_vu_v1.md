# Báo cáo Task [47] — Quy đổi Giá trị Nghiệp vụ trên `val` (`v1_opspam`, quy mô 10.000 review)

> **Ngày lập:** 08/12/2026 | **Người phụ trách:** Lâm | **Nguồn số liệu:** Chỉ dùng kết quả `val` (Task `13`, `14`, `40`, `41`, `45`; **tuyệt đối không mở `test.parquet`** — sẽ cập nhật bằng số `test` ở Tuần T6 sau Task `51`).

---

## 1. Các giả định nghiệp vụ & chi phí (ghi rõ minh bạch theo `06/12/2026` & `C4 §8.2`)

Do bộ OpSpam có tỷ lệ nhãn Giả/Thật cân bằng `50%/50%` (khác thực tế vận hành sàn thương mại điện tử / du lịch), bài toán quy đổi áp dụng định lý xác suất có điều kiện từ tỷ lệ thực đo trên `val` sang **3 kịch bản tỷ lệ review xấu thực tế** trên mỗi **`N = 10.000` review mới**:

- **Tỷ lệ review xấu giả định (`Human_Fake + AI_Generated`):** **`5%`** (`500` ca), **`10%`** (`1.000` ca — mốc phân tích chính), và **`15%`** (`1.500` ca — đợt tấn công). Trong nhóm review xấu giả định tỷ trọng **`70%` Người viết giả + `30%` AI tạo sinh**.
- **Bỏ mốc `VP = N`** theo quyết định Đổi dữ liệu T2 (`06/12/2026`); dùng **quy tắc 1 đặc trưng Task 14 (`rule_val`)**, **kiểm duyệt thủ công ngẫu nhiên (`15%` lô)** và **Baseline 2 tầng `T13 + T14` (`LR text`)** làm mốc đối chứng.
- **Thời gian kiểm duyệt thủ công (giả định):** **`1,5` phút / review** (`40` review/giờ); độ chính xác của kiểm duyệt viên xử lý ca biên vùng xám giả định **`90%`**.
- **Ma trận chi phí chuẩn hoá theo quy tắc `1-10-100` (`C4 §8.2`, đơn vị `CU` — Cost Unit; ví dụ `1 CU ≈ $0,50` chi phí kiểm duyệt 1 ca biên):**
  - `C_review = 1 CU` / review đưa vào hàng đợi kiểm duyệt thủ công.
  - `C_FN = 10 CU` / review giả hoặc AI bị bỏ sót được đăng công khai (làm sai lệch xếp hạng, mất niềm tin khách hàng).
  - `C_FP = 20 CU` / khách hàng thật bị chặn oan (`C_FP : C_FN = 2 : 1` — phản ánh đúng lý do siết trần `KPI-03: FPR <= 10%`).

---

## 2. Bảng quy đổi trên mỗi `10.000` review tại kịch bản chuẩn (`10%` review xấu = `700` Giả + `300` AI; `9.000` Thật)

| Hệ thống kiểm duyệt | Giả/AI bắt được (`/1.000`) | Tỷ lệ bắt xấu | Khách thật bị tố oan (`/9.000`) | `FPR` hiệu dụng | Hàng đợi (`review`) | Giờ kiểm duyệt | Tổng chi phí (`CU`, `2:1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0. Không kiểm duyệt (Đăng 100%) | **0.0** | `0.0%` | **0.0** | `0.00%` | 0 (`0.0%`) | `0.0h` | **`10,000.0`** |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | **135.0** | `13.5%` | **135.0** | `1.50%` | 1500 (`15.0%`) | `37.5h` | **`12,850.0`** |
| 2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N) | **625.0** | `62.5%` | **4075.5** | `45.28%` | 0 (`0.0%`) | `0.0h` | **`85,259.4`** |
| 3. Baseline 2 tầng v1 (T13 LR + T14 LR text) | **876.2** | `87.6%` | **1382.4** | `15.36%` | 0 (`0.0%`) | `0.0h` | **`28,887.1`** |
| 4. Pipeline v1 khoá Task 41 (Auto, không vùng xám) | **910.2** | `91.0%` | **1471.7** | `16.35%` | 0 (`0.0%`) | `0.0h` | **`30,331.8`** |
| 5. Pipeline v1 khoá Task 41 + Hàng đợi vùng xám (±0.05) | **922.4** | `92.2%` | **1245.3** | `13.84%` | 624 (`6.2%`) | `15.6h` | **`26,304.9`** |
| 6. Pipeline SOTA giải tích (T1 DeBERTa-CE + T2 Qwen2.5-3B Ens) | **953.1** | `95.3%` | **874.6** | `9.72%` | 0 (`0.0%`) | `0.0h` | **`17,961.0`** |

---

## 3. So sánh tổng chi phí (`CU`) qua 3 kịch bản tỷ lệ Giả/AI (`5%`, `10%`, `15%`)

| Hệ thống kiểm duyệt | Kịch bản `5%` xấu (`500` ca) | Kịch bản `10%` xấu (`1.000` ca) | Kịch bản `15%` xấu (`1.500` ca) | Giảm chi phí vs Quy tắc T14 (mốc `10%`) |
|---|---:|---:|---:|---:|
| 0. Không kiểm duyệt (Đăng 100%) | `5,000.0` | **`10,000.0`** | `15,000.0` | `+88.3%` |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | `8,675.0` | **`12,850.0`** | `17,025.0` | `+84.9%` |
| 2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N) | `87,912.7` | **`85,259.4`** | `82,606.1` | `+0.0%` |
| 3. Baseline 2 tầng v1 (T13 LR + T14 LR text) | `29,804.1` | **`28,887.1`** | `27,970.2` | `+66.1%` |
| 4. Pipeline v1 khoá Task 41 (Auto, không vùng xám) | `31,518.1` | **`30,331.8`** | `29,145.5` | `+64.4%` |
| 5. Pipeline v1 khoá Task 41 + Hàng đợi vùng xám (±0.05) | `27,303.4` | **`26,304.9`** | `25,306.4` | `+69.1%` |
| 6. Pipeline SOTA giải tích (T1 DeBERTa-CE + T2 Qwen2.5-3B Ens) | `18,698.4` | **`17,961.0`** | `17,223.7` | `+78.9%` |

---

## 3b. Phân tích độ nhạy theo tỷ số chi phí `C_FP : C_FN` (mốc `10%` review xấu, `C_FN = 10 CU`)

| Hệ thống kiểm duyệt | `1 : 1` (`C_FP=10`) | `2 : 1` (`C_FP=20`, chuẩn) | `3 : 1` (`C_FP=30`) | `5 : 1` (`C_FP=50`) |
|---|---:|---:|---:|---:|
| 0. Không kiểm duyệt (Đăng 100%) | `10,000.0` | **`10,000.0`** | `10,000.0` | `10,000.0` |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | `11,500.0` | **`12,850.0`** | `14,200.0` | `16,900.0` |
| 2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N) | `44,504.7` | **`85,259.4`** | `126,014.2` | `207,523.6` |
| 3. Baseline 2 tầng v1 (T13 LR + T14 LR text) | `15,062.7` | **`28,887.1`** | `42,711.6` | `70,360.5` |
| 4. Pipeline v1 khoá Task 41 (Auto, không vùng xám) | `15,614.8` | **`30,331.8`** | `45,048.8` | `74,482.7` |
| 5. Pipeline v1 khoá Task 41 + Hàng đợi vùng xám (±0.05) | `13,852.1` | **`26,304.9`** | `38,757.7` | `63,663.4` |
| 6. Pipeline SOTA giải tích (T1 DeBERTa-CE + T2 Qwen2.5-3B Ens) | `9,214.9` | **`17,961.0`** | `26,707.1` | `44,199.3` |

---

## 4. Nhận định nghiệp vụ & Hàm ý ra quyết định (`C7 §8`)

1. **Vượt trội hoàn toàn so với hiện trạng quy tắc đơn giản (`Task 14 rule_val`):** Tại mốc `10%` review xấu (`C_FP:C_FN = 2:1`), quy tắc đơn giản tố oan tới **`4076` khách thật** (`FPR = 45.28%`, chi phí `85,259.4 CU`), trong khi kiểm duyệt thủ công ngẫu nhiên `15%` tốn **`37.5` giờ công / 10k review** (`1.500` ca) nhưng bỏ sót tới `86.5%` review xấu.
2. **Tác động trực tiếp của hàng đợi vùng xám (`A6`) trên `T41_pipeline_v1_final`:** Kích hoạt vùng xám `±0,05` chỉ cần **`15.6` giờ kiểm duyệt** (`624` ca = `6.2%` lô, nằm xa dưới trần `KPI-04 <= 20%`), nhưng cắt giảm số khách bị tố oan từ **`1472` xuống `1245` ca** (`FPR` hiệu dụng giảm từ `16.35%` còn `13.84%`), tiết kiệm **`4,026.9 CU`** so với chặn tự động thuần (`26,304.9` vs `30,331.8 CU`) và thấp hơn cả Baseline `T13+T14` (`28,887.1 CU`).
3. **Giá trị kinh tế của việc nâng cấp Tầng 2 lên `Qwen2.5-3B + rsLoRA` (`Task 40`):** Ghép giải tích `T1 DeBERTa-CE + T2 Qwen2.5-3B Ensemble @ 0,530` đạt đồng thời tỷ lệ bắt xấu **`95.3%`** (`953/1.000` ca) và giảm tố oan xuống **`875` ca** (`FPR = 9.72% <= 10%`), đạt **chi phí thấp nhất trong nhóm các hệ thống kiểm duyệt tự động** (`17,961.0 CU` ở `2:1`, giảm **`78.9%`** so với quy tắc `T14` và giảm **`40.8%`** so với `T41 Auto`). Tại mức chi phí đối xứng `1:1`, `SOTA CE + Qwen2.5-3B` đạt **`9,214.9 CU`** — **rẻ hơn cả Không kiểm duyệt (`10,000.0 CU`) lẫn Ngẫu nhiên 15% (`11,500.0 CU`)**.
4. **Điểm hoà vốn kinh tế & khuyến nghị vận hành thực tế (`5%` xấu hoặc `C_FP / C_FN >= 2:1`):** Do lớp Khách thật chiếm đa số áp đảo (`9.000` vs `1.000` ca ở mốc `10%`), khi phạt tố oan gấp đôi bỏ sót (`C_FP:C_FN = 2:1`), ngưỡng hoà vốn toán học để *chặn tự động cứng* rẻ hơn *Không kiểm duyệt* đòi hỏi `FPR < (p_xấu / p_thật) × (Recall × C_FN / C_FP) ≈ 5,3%`. Vì vậy, ở chế độ vận hành thực tế (`C_FP:C_FN >= 2:1` hoặc tỷ lệ xấu thấp `5%`), **không nên chặn cứng tự động toàn bộ ca dự đoán Giả ở `FPR ~ 10–16%`**, mà cần triển khai **hành động mềm + hàng đợi vùng xám (`C_review = 1 CU << C_FP = 20 CU`)**: chỉ chặn cứng các ca xác suất cực cao (`FPR <= 3–5%`) và chuyển ca trung bình-cao cho kiểm duyệt viên / gắn cờ hạ thứ hạng.
5. **Kế hoạch cập nhật ở Tuần T6 (sau Task `51`):** Toàn bộ bảng trên hiện dựa trên tập `val` (`v1_opspam`). Khi mở `test` đúng 1 lần ở Task `51` (`06_Results/so_lieu_chot.json`), sẽ thay thế số `val` bằng số `test` chính thức trên cùng kịch bản giả định.

![Phân tích chi phí và độ nhạy nghiệp vụ Task 47](id47_outputs/t47_business_value_cost_analysis.png)
