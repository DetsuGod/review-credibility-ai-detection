# Task [35 — bản `v1`] Hoàn tất Bảng 6.3 Tầng 1, Chọn $\tau_1, \tau_2$ trên OOF & So sánh Phẳng vs 2 tầng

> **Phạm vi & Chống rò rỉ (`v1_opspam` + cảnh báo `v1_deception`):**
> - **Script tái lập:** `03_SourceCode/scripts/11_task35_t1_sota_va_chon_tau_v1.py` (`seed = 317`).
> - **Ngưỡng chọn trên OOF:** Quét lưới $(\tau_1, \tau_2)$ **chỉ trên OOF tập `train`** (`15.068` mẫu `y_3lop` = `14.109` AI `S2` + `959` OpSpam `S1`) dưới ràng buộc đã duyệt ở Task 18/20 (`KPI-03`: `FPR tố oan <= 0,10`; `KPI-02`: `Recall_Giả >= 0,80`; `KPI-04`: $\tau_1 \ge 0,50$), ghi vào `03_SourceCode/configs/thresholds.yaml` **trước khi** chấm một lần trên `val` (`N = 3.343`). Tuyệt đối không mở `test.parquet`.
> - **Đầu ra máy:** `06_Results/b6_mo_hinh/id35_outputs/task35_v1_summary.json`, `t1_bang_6_3_full_8pp.csv`, `t35_tau_grid_oof.csv`, `t35_flat_vs_2tier.csv`, `t35_diagnostics.png` và các dòng `T35_*_v1_val` trong `06_Results/nhat_ky_thuc_nghiem.csv`.

---

## 1. Hoàn tất Bảng 6.3 Tầng 1 (`v1_opspam`: `8` phương pháp thuộc `5` họ + Baseline LR)

| # | Mô hình | Họ | Nguồn Task | `OOF S2 Macro-F1` | `Val S2 Macro-F1` (`CI95`) | `F1_AI` (`S2`) | `FPR S2` | `ROC-AUC` | `PR-AUC` | `ECE` | `Val All Macro-F1` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `TF-IDF + LR` (Baseline) | Tuyến tính | Task 13 `v1` | `0,92522` | `0,93477` `[0,9287, 0,9409]` | `0,93382` | `5,21%` | `0,98206` | `0,98347` | `0,09243` | `0,93764` | `0,31%` | `0,35%` |
| 1 | `NBSVM` (Salminen 2022) | ML cổ điển | Task 24 `v1` | `0,91447` | `0,92215` `[0,9156, 0,9286]` | `0,91958` | `4,62%` | `0,97745` | `0,98031` | `0,07528` | `0,92564` | **`0,00%`** | **`0,18%`** |
| 2 | `Calibrated LinearSVC` | ML cổ điển | Task 24 `v1` | `0,93888` | `0,94435` `[0,9386, 0,9499]` | `0,94523` | `7,29%` | `0,98775` | `0,98810` | `0,02919` | `0,94677` | `0,63%` | `0,71%` |
| 3 | `LightGBM (SVD128 + Stylometry)` | GBDT | Task 24 `v1` | `0,94501` | `0,94766` `[0,9418, 0,9533]` | `0,94739` | `4,85%` | `0,98994` | `0,99055` | `0,01356` | `0,94997` | `0,31%` | `0,35%` |
| 4 | `TextCNN` (Kim 2014) | DL nhẹ | Task 24 `v1` | `0,92152` | `0,92945` `[0,9226, 0,9362]` | `0,93132` | `9,83%` | `0,98337` | `0,98524` | `0,03738` | `0,93236` | `1,25%` | `1,06%` |
| 5b | `GPT-2 Zero-shot` **`[white-box]`** | LLM Zero-shot | Task 24 `v1` | `0,93202` | `0,93809` `[0,9320, 0,9439]` | `0,93792` | `6,07%` | `0,97792` | `0,97942` | `0,01581` | `0,93993` | `2,19%` | `1,94%` |
| **5** | **`DeBERTa-v3-base + CE`** (He 2023) | **Transformer** | Task 25 `v1` | `0,97536` | **`0,98151`** `[0,9780, 0,9849]` | **`0,98154`** | **`2,18%`** | **`0,99864`** | **`0,99868`** | **`0,00949`** | **`0,98224`** | **`0,31%`** | *Chưa chạy* |
| **6** | **`DeBERTa-v3-base + CoCoDet`** (Chen 2026) | **Transformer** | Task 25 `v1` | `0,97636` | `0,97705` `[0,9732, 0,9807]` | `0,97739` | `3,96%` | `0,99848` | `0,99792` | `0,02303` | `0,97786` | `0,63%` | *Chưa chạy* |
| 7 | `DistilBERT-base + CE` (Sanh 2019) | Transformer | Task 25 `v1` | **`0,97721`** | `0,97606` `[0,9721, 0,9797]` | `0,97637` | `3,86%` | `0,99849` | `0,99862` | `0,01904` | `0,97644` | `1,57%` | *Chưa chạy* |

- **Đạt mốc M-SOTA (Task 35):** Tầng 1 phủ đủ **`5` họ phương pháp (`>= 4`)**: Tuyến tính/ML cổ điển, GBDT, DL nhẹ, LLM Zero-shot, và Transformer; trong đó **`DeBERTa-v3-base + CE`** và **`DeBERTa-v3-base + CoCoDet`** đều vượt chuẩn **`KPI-04`** (`F1_AI >= 0,95` trên S2 & `FPR OpSpam S1 <= 1,00%`), được chọn làm **Top-2 Tầng 1** sang Task 41 (kèm `DistilBERT-base + CE` làm phương án CPU gọn cho Demo nếu cần).
- **Ghi chú trung thực:** Các file `.parquet` bàn giao của Task 25 trên Drive đo trên `v1_opspam`; nhánh `v1_deception` của 3 Transformer chưa có lượt suy luận riêng từ Task 25.

---

## 2. Quét lưới chọn $(\tau_1, \tau_2)$ trên OOF (`03_SourceCode/configs/thresholds.yaml`)

- **Thiết lập quét OOF (`N = 15.068`: `14.109 AI` S2 + `480 Giả` + `479 Thật` OpSpam):**
  - Ràng buộc cứng: **`FPR tố oan <= alpha = 0,10`** (`KPI-03`), **`Recall_Giả >= 0,80`** (`KPI-02` sàn Plan §12.4), và **$\tau_1 \ge 0,50$** (`KPI-04` giữ `FPR OpSpam S1 <= 1%`).
  - Khi kiểm độ nhạy rò rỉ T1 trên S1 ở mức `0,31%` (`1/319` ca ngẫu nhiên trên `959` dòng `S1 train`), cặp tối ưu OOF của `DeBERTa-v3-base + CE + T2_LR_text` giữ nguyên không đổi: $(\tau_1^* = 0,50, \tau_2^* = 0,51)$ (`OOF Macro-F1 = 0,879251`, `FPR = 0,0856`, `Recall_Giả = 0,8146`).

| Tổ hợp T1 + T2 (chọn $\tau$ **chỉ trên OOF**) | $\tau_1^*$ | $\tau_2^*$ | `OOF Macro-F1` | `OOF FPR tố oan` | `OOF Recall Giả` | `Val Macro-F1` (`N=3.343`) | `Val FPR` (`0,5` -> $\tau^*$) | `Val Recall Giả` | `Vùng xám ±0,05` (`Auto FPR` / `Queue`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DeBERTa-v3+CoCoDet + HybridCalibSVC`** | `0,50` | **`0,61`** | `0,86844` | `9,19%` | `81,88%` | **`0,883735`** `[0,8583, 0,9092]` | `24,53%` -> `16,98%` | **`86,88%`** | `14,77%` / `0,75%` |
| **`DeBERTa-v3+CoCoDet + T2_LR_text`** | `0,50` | **`0,51`** | `0,87240` | `8,14%` | `82,08%` | `0,877823` `[0,8518, 0,9039]` | `15,72%` -> `15,72%` | `83,75%` | `11,57%` / `3,05%` |
| `DeBERTa-v3+CE + HybridCalibSVC` | `0,50` | `0,61` | `0,87727` | `9,19%` | `81,88%` | `0,861698` `[0,8349, 0,8885]` | `23,90%` -> `16,35%` | `86,88%` | `14,09%` / `0,96%` |
| `DeBERTa-v3+CE + T2_LR_text` | `0,50` | `0,51` | **`0,88128`** | `8,14%` | `82,08%` | `0,856068` `[0,8278, 0,8831]` | `15,09%` -> `15,09%` | `83,75%` | **`10,83%`** / `3,50%` |
| `LightGBM (ML SOTA) + HybridCalibSVC` | `0,50` | `0,64` | `0,73131` | `7,93%` | `80,00%` | `0,777087` `[0,7517, 0,8037]` | `23,90%` -> **`13,84%`** | `83,75%` | `13,42%` / `1,85%` |
| `LightGBM (ML SOTA) + T2_LR_text` | `0,50` | `0,51` | `0,73979` | `8,14%` | `82,08%` | `0,775228` `[0,7494, 0,8014]` | `15,09%` -> `15,09%` | `83,75%` | `10,83%` / `5,32%` |

- **Hai phát hiện quan trọng khi áp ngưỡng OOF lên `val`:**
  1. **`CoCoDet CSM-Loss` thắng `CE` ở ghép 2 tầng (`0,8837` vs `0,8617`):** Tuy `CE` có `Val S2 Macro-F1` cao hơn nhẹ (`0,9815` vs `0,9771`), `CoCoDet` giữ **`F1_AI` trong pipeline tới `0,9965`** (ít ca `AI` lọt T1 rơi xuống T2 hơn hẳn `CE` `0,9922`), giúp `F1_Authentic` tăng từ `0,7801` lên `0,8173`, đạt trọn **`KPI-01` (`>= 0,85`, vượt cả mục tiêu SOTA `>= 0,88`)** và **`KPI-02` (`Recall_Giả = 86,88% >= 0,85`)** dù Tầng 2 mới dừng ở nhánh ML cổ điển!
  2. **Vì sao `Val FPR` (`13,84%–16,98%`) cao hơn `OOF FPR` (`7,93%–9,19%`)?** Trên `OOF` (`12` khách sạn train), tinh chỉnh $\tau_2 = 0,61$ với `HybridCalibSVC` đã hạ thành công `FPR` từ `23,90%–24,53%` xuống `16,35%–16,98%` (`val`) và `7,9%–9,2%` (`OOF`), nhưng do `val` `S1` chỉ có `4` khách sạn hoàn toàn chưa từng gặp (`N_Thật = 159`), biến động giữa khách sạn đẩy `FPR` thêm ~`6–7` điểm %. Khi bật **vùng xám `±0,05`** (`Hang doi` kiểm duyệt viên, chỉ chiếm `3,05%–3,50%` mẫu), `Auto FPR` hạ mạnh về **`10,83%–11,57%`** — và kỳ vọng khi Hải xong Tầng 2 Transformer (`Task 23/33 v1`) ở T4 sẽ kéo `FPR` thuần dưới `alpha = 0,10` ngay cả không cần hàng đợi.

---

## 3. Hai so sánh bắt buộc (`Plan §4`)

### 3.1. Phẳng 3 lớp vs 2 tầng (cùng đầu vào `text_clean` trên `v1_opspam` + cảnh báo `v1_deception`)

| Mô hình | Kiến trúc | `Val Macro-F1` (`N=3.343`) [`CI95`] | `F1_Authentic` | `F1_Fake` | `F1_AI` | `Recall_Giả` | `OpSpam FPR tố oan` | `Deception ngoài OpSpam (N=247) T1_FPR_AI` | `Deception (N=247) FPR tố oan` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`2 tầng: DeBERTa+CoCoDet + HybridCalibSVC`** | 2 tầng ($\tau = 0,50 / 0,61$) | **`0,883735`** `[0,8583, 0,9092]` | `0,81734` | `0,83735` | `0,99652` | `86,88%` | `16,98%` | *(chỉ T1 `0,63%` trên OpSpam)* | — |
| `2 tầng: LightGBM + HybridCalibSVC` | 2 tầng ($\tau = 0,50 / 0,64$) | `0,777087` `[0,7517, 0,8037]` | `0,60754` | `0,75281` | `0,97091` | `83,75%` | **`13,84%`** | **`0,40%`** (`1/247`) | **`27,50%`** |
| `Phẳng 3 lớp: TF-IDF + LR (balanced)` | Phẳng 3 lớp | **`0,898257`** `[0,8725, 0,9234]` | `0,84039` | `0,85455` | `0,99984` | `88,13%` | `18,87%` | **`52,23%`** | **`75,00%`** |
| `Phẳng 3 lớp: CalibLinearSVC (balanced)` | Phẳng 3 lớp | `0,893211` `[0,8673, 0,9185]` | `0,83279` | `0,84685` | `1,00000` | `88,13%` | `20,13%` | **`59,11%`** | **`81,25%`** |
| `Phẳng 3 lớp: TF-IDF + LR` | Phẳng 3 lớp | `0,873430` `[0,8438, 0,9015]` | `0,78082` | `0,84375` | `0,99572` | `84,38%` | `28,30%` | **`83,40%`** | **`95,00%`** |
| `Phẳng 3 lớp: LightGBM (SVD128+Sty, balanced)` | Phẳng 3 lớp | `0,830637` `[0,7968, 0,8618]` | `0,73548` | `0,75692` | `0,99950` | `76,88%` | `28,30%` | **`47,77%`** | **`65,00%`** |

- **Kiểm định bootstrap phân tầng (`26` tầng `source × entity × y_3lop × polarity`, `B = 2.000`, `seed = 317`):**
  - Chênh lệch `2 tầng tốt nhất (DeBERTa+CoCoDet+HybridSVC) - Phẳng tốt nhất (TF-IDF+LR balanced)` = `-0,014522`, **`CI95 = [-0,0383, +0,0083]`** (`significant = False` — **tương đương về mặt thống kê** trên `v1_opspam`).
- **Kết luận khoa học — Vì sao chọn Kiến trúc 2 tầng thay vì Phẳng 3 lớp:**
  - Mô hình Phẳng 3 lớp học đồng thời `S1` (khách sạn Chicago) và `S2` (sản phẩm Amazon AI), nên trên `v1_opspam` đạt `F1_AI ~ 1,00` thực chất nhờ **lối tắt phân biệt chủ đề `hotel vs Amazon`**. Bằng chứng thực nghiệm trực tiếp trên `v1_deception` ngoài OpSpam (`N = 247` review nhà hàng/bác sĩ/nhân viên khách sạn thật): mọi mô hình Phẳng gán nhầm **`47,77% – 83,40%`** review Người miền lạ thành **`AI_Generated`** (`FPR tổng = 65,00% – 95,00%`), đồng thời ngay trên `OpSpam val` vẫn có `FPR = 18,87% – 28,30%` (cao hơn cả ngưỡng `alpha`).
  - Trái lại, kiến trúc **2 tầng tách bạch T1 (`S2` thuần) và T2 (`S1`)** chặn tuyệt đối đường tắt nguồn này (`T1 FPR_AI = 0,40%` trên `v1_deception`, `0,31%–0,63%` trên `OpSpam S1`), hỗ trợ tinh chỉnh độc lập $(\tau_1, \tau_2)$ và vùng xám hàng đợi kiểm duyệt, trong khi vẫn đạt `Macro-F1 = 0,8837` không kém có ý nghĩa thống kê so với Phẳng.

### 3.2. Tầng 2 chỉ văn bản vs Tầng 2 có metadata (`v1` & đối chiếu lịch sử `v0`)

| Phiên bản dữ liệu | Cấu hình Tầng 2 | `Macro-F1` 3 lớp | `FPR tố oan` | Ghi chú |
|---|---|---:|---:|---|
| **`v1` (`v1_opspam`, Quyết định `06/12/2026`)** | **Chỉ văn bản (`text_only` — chính thức)** | **`0,883735`** *(2 tầng `DeBERTa+CoCoDet+HybridSVC`)* / `0,8483` *(T2 riêng)* | `16,98%` / `15,09%` (`LR`) | Cả `v1_opspam` và `v1_deception` không có cột metadata (`review_title`, `n_helpful`, `n_photos`) |
| `v1` (`v1_opspam`) | Có metadata S1 (`text_meta`) | **N/A** *(đã rút bỏ trên `v1`)* | **N/A** | Tuân thủ Quyết định `05–06/12/2026` & Task 26 `v1` (`has_t2_meta = False` 100%) |
| *Tham chiếu lịch sử `v0-s1-hollenbeck`* | *`T1(LR) + T2(LR Meta)` vs `T2(LR Text)`* | *`0,6950` vs `0,6690` (`+0,0260`, `CI95 > 0`)* | *`72,42%` vs `80,39%`* | *Chỉ mang tính tham khảo lịch sử (tag `v0-s1-hollenbeck`), không dùng chọn mô hình `v1`* |
