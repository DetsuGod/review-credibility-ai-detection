# Bảng 6.3 & Chốt SOTA Tầng 1 (Task 24 — bản `v1`)

> **Phạm vi dữ liệu `v1` (Quyết định đổi dữ liệu T2 ngày 06/12/2026 & Task 13 `v1`):**
> - Huấn luyện và OOF Tầng 1 **chỉ dùng nguồn `S2`** (`AI_Generated` vs `S2_OR`) của **`04_Data/processed/v1_opspam`**: `28.259` dòng `train` S2 và `6.057` dòng `val` S2 (tuyệt đối không đưa `S1` vào train Tầng 1 và không mở `test.parquet`).
> - Chuẩn hoá văn bản thống nhất qua `src.serve.preprocess.preprocess_text_series` (`normalize_text`).
> - Đánh giá **FPR lệch lĩnh vực (`Nguoi -> AI`)** với bootstrap phân tầng (row stratified) trên:
>   - `v1_opspam` S1 `val` (`N = 319`, 100% review Người khách sạn — phân tầng `entity × y_t2 × polarity`) và `val_all` (`S2 + S1`, `N = 6.376`).
>   - `v1_deception` `val` (`N = 566`, 100% review Người — phân tầng `domain × y_t2 × polarity`: `hotel = 375`, `doctor = 111`, `restaurant = 80`).
> - Các phiếu `v0` cũ đã được thay thế hoàn toàn sang bản `v1` theo quy tắc #12 của `CONTRIBUTION.md`.

## 1. Bảng 6.3 — Đối chiếu 5 phương pháp Tầng 1 + Baseline trên `v1` (`seed = 317`)

| # | Phương pháp | Họ | Nền tảng chạy | `OOF S2 Macro-F1` | `Val S2 Macro-F1` (`CI95`) | `F1_AI (S2)` | `FPR S2` | `ROC-AUC` | `PR-AUC` | `ECE` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) | `delta` vs LR (`CI95`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `TF-IDF + LR` (Baseline Task 13 `v1`) | Tuyến tính | Local CPU | `0,92522` | `0,93477` (`[0,9287, 0,9409]`) | `0,93382` | `5,21%` | `0,98206` | `0,98347` | `0,09243` | `0,31%` (`1/319`) | `0,35%` (`2/566`) | `0,00000` (—) |
| 1 | `NBSVM` (Salminen et al., 2022) | ML cổ điển | Local CPU | `0,91447` | `0,92215` (`[0,9156, 0,9286]`) | `0,91958` | `4,62%` | `0,97745` | `0,98031` | `0,07528` | **`0,00%`** (`0/319`) | **`0,18%`** (`1/566`) | `-0,01262` (`[-0,0173, -0,0081]`) |
| 2 | `Calibrated LinearSVC` | ML cổ điển | Local CPU | `0,93888` | `0,94435` (`[0,9386, 0,9499]`) | `0,94523` | `7,29%` | `0,98775` | `0,98810` | `0,02919` | `0,63%` (`2/319`) | `0,71%` (`4/566`) | `+0,00958` (`[+0,0049, +0,0142]`) |
| 3 | **`LightGBM (SVD128 + Stylometry)`** | GBDT | Local CPU | **`0,94501`** | **`0,94766`** (`[0,9418, 0,9533]`) | **`0,94739`** | `4,85%` | **`0,98994`** | **`0,99055`** | **`0,01356`** | `0,31%` (`1/319`) | `0,35%` (`2/566`) | **`+0,01289`** (`[+0,0059, +0,0192]`) |
| 4 | `TextCNN` (Kim, 2014) | DL | Kaggle GPU (`cuda`, 1,8 phút) | `0,92152` | `0,92945` (`[0,9226, 0,9362]`) | `0,93132` | `9,83%` | `0,98337` | `0,98524` | `0,03738` | `1,25%` (`4/319`) | `1,06%` (`6/566`) | `-0,00532` (`[-0,0123, +0,0018]`) |
| 5 | `GPT-2 Zero-shot` **`[white-box]`** | LLM | Kaggle GPU (`cuda`) | `0,93202` | `0,93809` (`[0,9320, 0,9439]`) | `0,93792` | `6,07%` | `0,97792` | `0,97942` | `0,01581` | `2,19%` (`7/319`) | `1,94%` (`11/566`) | `+0,00332` (`[-0,0049, +0,0111]`) |

- **Chỉ số hợp nhất `Val All Macro-F1` (`v1_opspam` S2+S1, `N = 6.376`):** `LightGBM` **`0,94997`**, `Calibrated LinearSVC` `0,94677`, `GPT-2 Zero-shot [white-box]` `0,93993`, `TF-IDF + LR` `0,93764`, `TextCNN` `0,93236`, `NBSVM` `0,92564`.
- **Biểu đồ đối chiếu:** `06_Results/b6_mo_hinh/id24_outputs/t1_all_comparison_val.png` (toàn bộ 6 phương pháp) và `t1_ml_comparison_val.png` (chi tiết ROC / PR / Calibration nhánh ML).

## 2. Phân tích & Biện luận trên `v1`

1. **`LightGBM (SVD128 + 12 Stylometry)` đứng #1 toàn bảng về cả độ chính xác, hiệu chuẩn lẫn ổn định khi lệch lĩnh vực:**
   - Đạt `Val S2 Macro-F1 = 0,94766` (vượt baseline LR `+0,01289`, `CI95 = [+0,0059, +0,0192]`), `ROC-AUC = 0,98994`, `PR-AUC = 0,99055`, và **`ECE = 0,01356`** — xác suất hiệu chuẩn tốt nhất để dùng cho định tuyến 2 tầng ở Task 26 & tối ưu ngưỡng $(\tau_1, \tau_2)$ ở Task 35.
   - Trên cả hai tập lệch lĩnh vực 100% Người, LightGBM chỉ tố oan `1/319` (`0,31%`) ở `OpSpam S1` và `2/566` (`0,35%`: `doctor = 1/111`, `hotel = 1/375`, `restaurant = 0/80`) ở `v1_deception`.
2. **`Calibrated LinearSVC` (#2 toàn bảng) cũng vượt baseline có ý nghĩa thống kê:**
   - Đạt `Val S2 Macro-F1 = 0,94435` (`delta = +0,00958`, `CI95 = [+0,0049, +0,0142]`), nhưng `FPR S2` ở ngưỡng `0,5` cao hơn (`7,29%`) và `FPR Deception = 0,71%` (`4/566`).
3. **`TextCNN` giảm hiệu năng khi tách `S1` khỏi tập train T1 (`v1`):**
   - Khác với `v0` (nơi train hợp nhất `S1 + S2`), ở `v1` `TextCNN` chỉ học từ `28.259` dòng `S2` từ đầu (không pretrained embedding), đạt `Val S2 Macro-F1 = 0,92945` (`delta = -0,00532`, không vượt LR) với `FPR S2 = 9,83%`, đồng thời FPR lệch lĩnh vực vượt mốc `1,00%` (`1,25%` OpSpam S1; `1,06%` Deception — toàn bộ 6 ca dương giả rơi vào `hotel = 6/375`).
4. **`GPT-2 Zero-shot [white-box]` bộc lộ rõ thiên lệch miền ngoài dù ăn khớp phân phối S2-CG:**
   - Đạt `Val S2 Macro-F1 = 0,93809` (`delta = +0,00332`, `CI95` chứa `0` nên không vượt LR), nhưng trên review Người ở miền khách sạn/nhà hàng thật lại có **FPR lệch miền cao nhất bảng (`2,19%` OpSpam S1; `1,94%` Deception: `hotel=8/375`, `restaurant=2/80`, `doctor=1/111`)**, củng cố lý do Plan §6.3 đánh dấu `[white-box]` và không chọn triển khai chính.
5. **`NBSVM` bảo thủ nhất khi sang miền mới (`0,00%` OpSpam S1, `0,18%` Deception):**
   - Phù hợp làm đối chứng chặn dưới về dương giả, tuy `Val S2 Macro-F1 = 0,92215` thấp hơn `TF-IDF + LR`.

## 3. Chốt SOTA Tầng 1 (`v1`)

- **Mô hình SOTA Tầng 1 được chốt:** **`LightGBM (SVD128 + Stylometry)`** (`Val S2 Macro-F1 = 0,94766`, `Val All = 0,94997`, `ROC-AUC = 0,98994`, `PR-AUC = 0,99055`, `ECE = 0,01356`, `FPR OpSpam S1 = 0,31%`, `FPR Deception = 0,35%`).
- **Ghi chú tích hợp hạ nguồn:** Dùng xác suất `p_t1` hiệu chuẩn tốt (`ECE = 0,01356`) và checkpoint `t1_lightgbm_v1.joblib` cho Pipeline 2 tầng (`v1`, sau khi Task 14 `v1` merge) và Task 35 tinh chỉnh ngưỡng $\tau_1$ theo `KPI-04`.

## 4. Artifact & Khả năng tái lập (`v1`)

| Thành phần | Đường dẫn | Checkpoint SHA-256 (`v1`) |
|---|---|---|
| Mã nguồn ML Tầng 1 | `03_SourceCode/src/models/tier1/classical.py` | — |
| Notebook ML cục bộ | `03_SourceCode/notebooks/ID_24_t1_classical_ml.ipynb` | `NBSVM`: `efa7cb56...` / `LinSVC`: `3613f6c1...` / `LGBM`: `f37d70a5...` |
| Notebook Kaggle DL | `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` (đã chạy sạch `cuda`) | `best_textcnn_v1.pt`: `b517865f4d789beabf8353974132315441d4bedfcfef6f2fdd05b2c7dd46bbc2` |
| Notebook Kaggle LLM | `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` (đã chạy sạch `cuda`) | `gpt2_zeroshot_calibrator_v1.joblib`: `f3ad3a50bf5e9c4a9f72acbad2f7a85e92b3c962bc862ca8cc96daf27984e17c` |
| Tổng hợp & hình đối chiếu | `06_Results/b6_mo_hinh/id24_outputs/t1_all_summary.json`, `t1_all_comparison_val.png`, `t1_ml_summary.json`, `t1_ml_comparison_val.png` | — |
| Nhật ký thực nghiệm | `06_Results/nhat_ky_thuc_nghiem.csv` (`T24_*_v1_opspam_s2`) | Đã ghi đủ `10` dòng (`oof` + `val` cho 5 phương pháp) |
| Phiếu tái lập | `06_Results/b6_mo_hinh/phieu_tai_lap/t1_*.md` | Đã điền đầy đủ số liệu `v1` |
