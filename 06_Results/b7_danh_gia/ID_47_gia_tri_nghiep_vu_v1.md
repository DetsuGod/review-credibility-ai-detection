# Báo cáo Task [47] — Quy đổi Giá trị Nghiệp vụ trên `TEST` Chính thức (`v1_opspam`, quy mô 10.000 review)

> **Cập nhật Bước 3 (Tuần T6):** 10/12/2026 | **Người phụ trách:** Lâm | **Nguồn số liệu:** Số `TEST` chính thức 1 lần từ **`06_Results/so_lieu_chot.json`** & `06_Results/test_predictions/` (Task `51`; giữ mốc quy tắc lịch sử Task `14` thay `VP = N`).

---

## 1. Các giả định nghiệp vụ & chi phí (theo chốt `06/12/2026` & `C4 §8.2`)

Do bộ OpSpam có tỷ lệ nhãn Giả/Thật cân bằng `50%/50%` khác thực tế vận hành sàn thương mại điện tử / du lịch, bài toán áp dụng xác suất có điều kiện từ kết quả `TEST` chính thức sang **3 kịch bản tỷ lệ review xấu thực tế** trên mỗi **`N = 10.000` review mới**:

- **Tỷ lệ review xấu giả định (`Human_Fake + AI_Generated`):** **`5%`** (`500` ca), **`10%`** (`1.000` ca — mốc phân tích chính), và **`15%`** (`1.500` ca — đợt tấn công), với tỷ trọng **`70%` Người viết giả + `30%` AI tạo sinh**.
- **Bỏ quy tắc `VP = N`** theo quyết định Đổi dữ liệu T2 (`06/12/2026`); dùng **quy tắc 1 đặc trưng Task 14 (`rule_val`)**, **kiểm duyệt ngẫu nhiên (`15%` lô)** và **5 hệ thống `TEST` chính thức `SYS-01..SYS-05`** làm đối chứng.
- **Thời gian kiểm duyệt thủ công (giả định):** **`1,5` phút / review** (`40` review/giờ); độ chính xác của kiểm duyệt viên vùng xám giả định **`90%`**.
- **Ma trận chi phí chuẩn hoá theo `C4 §8.2` (`1-10-100`, đơn vị `CU` — Cost Unit; ví dụ `1 CU ≈ $0,50`):** `C_review = 1 CU`, `C_FN = 10 CU` (lọt Giả/AI), `C_FP = 20 CU` (tố oan khách thật — tỷ số chuẩn `C_FP : C_FN = 2 : 1`).

---

## 2. Bảng quy đổi trên mỗi `10.000` review tại kịch bản chuẩn (`10%` xấu = `700` Giả + `300` AI; `9.000` Thật)

| Hệ thống kiểm duyệt | Giả/AI bắt được (`/1.000`) | Tỷ lệ bắt xấu | Khách thật bị tố oan (`/9.000`) | `FPR` hiệu dụng | Hàng đợi (`review`) | Giờ kiểm duyệt | Tổng chi phí (`CU`, `2:1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0. Không kiểm duyệt (Đăng 100%) | **0.0** | `0.0%` | **0.0** | `0.00%` | 0 (`0.0%`) | `0.0h` | **`10,000.0`** |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | **135.0** | `13.5%` | **135.0** | `1.50%` | 1500 (`15.0%`) | `37.5h` | **`12,850.0`** |
| 2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N) | **625.0** | `62.5%` | **4075.5** | `45.28%` | 0 (`0.0%`) | `0.0h` | **`85,259.4`** |
| 3. SYS-01 Baseline 2 tầng (LR + LR, TEST) | **873.0** | `87.3%` | **1025.3** | `11.39%` | 0 (`0.0%`) | `0.0h` | **`21,776.6`** |
| 4. SYS-02 Pipeline nhẹ T41 (CE + HybridSVC, Auto, TEST) | **901.1** | `90.1%` | **1367.1** | `15.19%` | 0 (`0.0%`) | `0.0h` | **`28,331.1`** |
| 5. SYS-02 Pipeline nhẹ T41 + Vùng xám (±0.05, TEST) | **922.6** | `92.3%` | **877.2** | `9.75%` | 846 (`8.5%`) | `21.1h` | **`19,164.0`** |
| 6. SYS-03 C5(M0 @0.530 — SOTA Cơ bản, TEST) | **950.4** | `95.0%` | **569.6** | `6.33%` | 0 (`0.0%`) | `0.0h` | **`11,888.5`** |
| 7. SYS-04 C5(M1 @0.50 — Hướng 2 Gated+CE, TEST) | **959.1** | `95.9%` | **626.6** | `6.96%` | 0 (`0.0%`) | `0.0h` | **`12,940.3`** |
| 8. SYS-05 [PRIMARY] C5(M2_cal @0.550, Auto, TEST) | **958.4** | `95.8%` | **455.7** | `5.06%` | 0 (`0.0%`) | `0.0h` | **`9,529.5`** |
| 9. SYS-05 [PRIMARY] C5(M2_cal) + Vùng xám (±0.05, TEST) | **962.5** | `96.2%` | **455.7** | `5.06%` | 5 (`0.1%`) | `0.1h` | **`9,493.5`** |

---

## 3. So sánh tổng chi phí (`CU`) qua 3 kịch bản tỷ lệ Giả/AI (`5%`, `10%`, `15%`)

| Hệ thống kiểm duyệt | Kịch bản `5%` xấu (`500` ca) | Kịch bản `10%` xấu (`1.000` ca) | Kịch bản `15%` xấu (`1.500` ca) | Giảm chi phí vs Quy tắc T14 (mốc `10%`) |
|---|---:|---:|---:|---:|
| 0. Không kiểm duyệt (Đăng 100%) | `5,000.0` | **`10,000.0`** | `15,000.0` | `+88.3%` |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | `8,675.0` | **`12,850.0`** | `17,025.0` | `+84.9%` |
| 2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N) | `87,912.7` | **`85,259.4`** | `82,606.1` | `+0.0%` |
| 3. SYS-01 Baseline 2 tầng (LR + LR, TEST) | `22,280.7` | **`21,776.6`** | `21,272.4` | `+74.5%` |
| 4. SYS-02 Pipeline nhẹ T41 (CE + HybridSVC, Auto, TEST) | `29,355.4` | **`28,331.1`** | `27,306.7` | `+66.8%` |
| 5. SYS-02 Pipeline nhẹ T41 + Vùng xám (±0.05, TEST) | `19,771.9` | **`19,164.0`** | `18,556.1` | `+77.5%` |
| 6. SYS-03 C5(M0 @0.530 — SOTA Cơ bản, TEST) | `12,273.4` | **`11,888.5`** | `11,503.7` | `+86.1%` |
| 7. SYS-04 C5(M1 @0.50 — Hướng 2 Gated+CE, TEST) | `13,432.2` | **`12,940.3`** | `12,448.4` | `+84.8%` |
| 8. SYS-05 [PRIMARY] C5(M2_cal @0.550, Auto, TEST) | `9,828.0` | **`9,529.5`** | `9,231.0` | `+88.8%` |
| 9. SYS-05 [PRIMARY] C5(M2_cal) + Vùng xám (±0.05, TEST) | `9,810.0` | **`9,493.5`** | `9,177.0` | `+88.9%` |

---

## 3b. Phân tích độ nhạy theo tỷ số chi phí `C_FP : C_FN` (mốc `10%` review xấu, `C_FN = 10 CU`)

| Hệ thống kiểm duyệt | `1 : 1` (`C_FP=10`) | `2 : 1` (`C_FP=20`, chuẩn) | `3 : 1` (`C_FP=30`) | `5 : 1` (`C_FP=50`) |
|---|---:|---:|---:|---:|
| 0. Không kiểm duyệt (Đăng 100%) | `10,000.0` | **`10,000.0`** | `10,000.0` | `10,000.0` |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | `11,500.0` | **`12,850.0`** | `14,200.0` | `16,900.0` |
| 2. Baseline quy tắc 1 đặc trưng (Task 14, thay VP=N) | `44,504.7` | **`85,259.4`** | `126,014.2` | `207,523.6` |
| 3. SYS-01 Baseline 2 tầng (LR + LR, TEST) | `11,523.4` | **`21,776.6`** | `32,029.7` | `52,536.1` |
| 4. SYS-02 Pipeline nhẹ T41 (CE + HybridSVC, Auto, TEST) | `14,660.2` | **`28,331.1`** | `42,001.9` | `69,343.7` |
| 5. SYS-02 Pipeline nhẹ T41 + Vùng xám (±0.05, TEST) | `10,391.9` | **`19,164.0`** | `27,936.2` | `45,480.5` |
| 6. SYS-03 C5(M0 @0.530 — SOTA Cơ bản, TEST) | `6,192.3` | **`11,888.5`** | `17,584.7` | `28,977.1` |
| 7. SYS-04 C5(M1 @0.50 — Hướng 2 Gated+CE, TEST) | `6,674.5` | **`12,940.3`** | `19,206.1` | `31,737.7` |
| 8. SYS-05 [PRIMARY] C5(M2_cal @0.550, Auto, TEST) | `4,972.5` | **`9,529.5`** | `14,086.5` | `23,200.4` |
| 9. SYS-05 [PRIMARY] C5(M2_cal) + Vùng xám (±0.05, TEST) | `4,936.5` | **`9,493.5`** | `14,050.5` | `23,164.4` |

---

## 4. Nhận định nghiệp vụ & Hàm ý ra quyết định từ số `TEST` chính thức (`C7 §8`)

1. **Đột phá kinh tế của Hệ thống Chính thức `SYS-05 [PRIMARY]: C5(M2_cal)` trên `TEST`:** Với `FPR` chỉ **`5.06%`** (`456/9.000` khách thật) và tỷ lệ bắt xấu **`95.8%`** (`958/1.000` ca), **`SYS-05` đạt tổng chi phí `9,529.5 CU` — RẺ HƠN CẢ KHÔNG KIỂM DUYỆT (`10,000.0 CU`) NGAY TẠI TỶ SỐ PHẠT TỐ OAN GẤP ĐÔI (`C_FP:C_FN = 2:1`)!** Đây là **hệ thống duy nhất trong cả 5 hệ thống `SYS-01..SYS-05`** vượt qua điểm hoà vốn `FPR < 5,3%` ở tỷ số `2:1` (giảm **`88.8%`** so với quy tắc `T14`, giảm **`66.4%`** so với `SYS-02 T41`, và tiết kiệm **`2,359.0 CU`** so với SOTA Cơ bản `SYS-03 M0`).
2. **Tại mức chi phí đối xứng `1:1` (`C_FP = C_FN = 10 CU`):** `SYS-05` chỉ tốn **`4,972.5 CU`** — giảm gần một nửa (`50.3%`) so với Không kiểm duyệt (`10,000.0 CU`), trong khi kiểm duyệt ngẫu nhiên `15%` tốn **`37.5h`** mà bỏ sót tới **`86.5%`** review xấu.
3. **Hiệu quả hàng đợi vùng xám (`A6`, `±0,05`):** Trên `SYS-02 (T41)`, bật vùng xám giảm khách bị tố oan từ **`1367` → `877` ca** (tiết kiệm **`9,167.1 CU`** với `21.1h` duyệt). Trên `SYS-05`, nhờ xác suất đã hiệu chuẩn rất sắc nét (`ECE = 0,0046`), vùng xám `±0,05` cực gọn (`5` ca = `0.1%`, chỉ `0.1h` kiểm duyệt) vẫn giữ tổng chi phí **`9,493.5 CU < 10.000 CU`**.
4. **Khuyến nghị vận hành theo ngữ cảnh (`5%` xấu hoặc `C_FP/C_FN >= 3:1`):** Tại đợt tấn công `15%` review xấu, `SYS-05` tiết kiệm tới **`5,769.0 CU`** so với Không kiểm duyệt (`9,231.0` vs `15,000.0 CU`). Ngược lại, khi tỷ lệ xấu thấp (`5%`) hoặc sàn phạt tố oan rất nặng (`>= 3:1`), nên mở rộng vùng xám (`±0,10` theo khuyến nghị Task 45) và dùng hành động mềm (gắn cờ / hạ thứ hạng chờ kiểm duyệt) thay vì chặn cứng tự động.

![Phân tích chi phí và độ nhạy nghiệp vụ Task 47 (TEST chính thức)](id47_outputs/t47_business_value_cost_analysis.png)
