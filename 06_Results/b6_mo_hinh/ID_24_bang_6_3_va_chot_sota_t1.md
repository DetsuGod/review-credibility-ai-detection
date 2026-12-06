# Bảng 6.3 & Chốt SOTA Tầng 1 (Task 24 — bản `v1`)

> **Phạm vi dữ liệu `v1` (Quyết định đổi dữ liệu T2 ngày 06/12/2026 & Task 13 `v1`):**
> - Huấn luyện và OOF Tầng 1 **chỉ dùng nguồn `S2`** (`AI_Generated` vs `S2_OR`) của **`04_Data/processed/v1_opspam`**: `28.259` dòng `train` S2 và `6.057` dòng `val` S2 (tuyệt đối không đưa `S1` vào train Tầng 1 và không mở `test.parquet`).
> - Chuẩn hoá văn bản thống nhất qua `src.serve.preprocess.preprocess_text_series` (`normalize_text`).
> - Đánh giá **FPR lệch lĩnh vực (`Nguoi -> AI`)** với bootstrap phân tầng (row stratified) trên:
>   - `v1_opspam` S1 `val` (`N = 319`, 100% review Người khách sạn — phân tầng `entity × y_t2 × polarity`) và `val_all` (`S2 + S1`, `N = 6.376`).
>   - `v1_deception` `val` (`N = 566`, 100% review Người — phân tầng `domain × y_t2 × polarity`: `hotel = 375`, `doctor = 111`, `restaurant = 80`).
> - Các phiếu `v0` cũ đã được thay thế hoàn toàn sang bản `v1` theo quy tắc #12 của `CONTRIBUTION.md`.

## 1. Bảng 6.3 — Đối chiếu 5 phương pháp Tầng 1 trên `v1` (`seed = 317`)

| # | Phương pháp | Họ | Nền tảng chạy | `OOF S2 Macro-F1` | `Val S2 Macro-F1` (`CI95`) | `F1_AI (S2)` | `FPR S2` | `ROC-AUC` | `PR-AUC` | `ECE` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) | `delta` vs LR (`CI95`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `TF-IDF + LR` (Baseline Task 13 `v1`) | Tuyến tính | Local CPU | `0,92522` | `0,93477` (`[0,9287, 0,9409]`) | `0,93382` | `5,21%` | `0,98206` | `0,98347` | `0,09243` | `0,31%` (`[0,0000, 0,0094]`) | `0,35%` (`[0,0000, 0,0088]`) | `0,00000` (—) |
| 1 | `NBSVM` (Salminen et al., 2022) | ML cổ điển | Local CPU | `0,91447` | `0,92215` (`[0,9156, 0,9286]`) | `0,91958` | `4,62%` | `0,97745` | `0,98031` | `0,07528` | **`0,00%`** (`[0,0000, 0,0000]`) | **`0,18%`** (`[0,0000, 0,0053]`) | `-0,01262` (`[-0,0173, -0,0081]`) |
| 2 | `Calibrated LinearSVC` | ML cổ điển | Local CPU | `0,93888` | `0,94435` (`[0,9386, 0,9499]`) | `0,94523` | `7,29%` | `0,98775` | `0,98810` | `0,02919` | `0,63%` (`[0,0000, 0,0157]`) | `0,71%` (`[0,0000, 0,0141]`) | `+0,00958` (`[+0,0049, +0,0142]`) |
| 3 | **`LightGBM (SVD128 + Stylometry)`** | GBDT | Local CPU | **`0,94501`** | **`0,94766`** (`[0,9418, 0,9533]`) | **`0,94739`** | `4,85%` | **`0,98994`** | **`0,99055`** | **`0,01356`** | `0,31%` (`[0,0000, 0,0094]`) | `0,35%` (`[0,0000, 0,0088]`) | **`+0,01289`** (`[+0,0059, +0,0192]`) |
| 4 | `TextCNN` (Kim, 2014) | DL | Kaggle GPU (`ID_24_t1_textcnn.ipynb`) | *Chờ chạy Kaggle `v1`* | *Chờ chạy Kaggle `v1`* | — | — | — | — | — | — | — | — |
| 5 | `GPT-2 Zero-shot` [white-box] | LLM | Kaggle GPU (`ID_24_t1_zeroshot_gpt2.ipynb`) | *Chờ chạy Kaggle `v1`* | *Chờ chạy Kaggle `v1`* | — | — | — | — | — | — | — | — |

- Chỉ số hợp nhất `Val All Macro-F1` (`v1_opspam` S2+S1, `N = 6.376`): `LightGBM` **`0,94997`**, `Calibrated LinearSVC` `0,94677`, `TF-IDF + LR` `0,93764`, `NBSVM` `0,92564`.
- Hình đối chiếu ROC / PR / Calibration / Lệch lĩnh vực: `06_Results/b6_mo_hinh/id24_outputs/t1_ml_comparison_val.png`.

## 2. Phân tích & Nhận xét nhánh ML cục bộ trên `v1`

1. **`LightGBM (SVD128 + 12 Stylometry)` đứng #1 nhánh ML cục bộ:**
   - Đạt `Val S2 Macro-F1 = 0,94766` (vượt baseline LR `+0,01289`, `CI95 = [+0,0059, +0,0192]`), `ROC-AUC = 0,98994`, `PR-AUC = 0,99055`, và **hiệu chuẩn xác suất tốt nhất (`ECE = 0,01356`)** — rất thuận lợi khi ghép ngưỡng $\tau_1$ cho pipeline 2 tầng.
   - Trên 2 tập lệch lĩnh vực 100% Người (`v1_opspam` S1 `319` và `v1_deception` `566`), LightGBM chỉ tố oan `1/319` (`0,31%`) ở OpSpam và `2/566` (`0,35%` gồm `doctor = 1/111`, `hotel = 1/375`, `restaurant = 0/80`).
2. **`Calibrated LinearSVC` vượt baseline có ý nghĩa thống kê:**
   - Đạt `Val S2 Macro-F1 = 0,94435` (`delta = +0,00958`, `CI95 = [+0,0049, +0,0142]`), nhưng `FPR S2` ở ngưỡng mặc định `0,5` cao hơn (`7,29%`) và `FPR Deception = 0,71%` (`4/566`).
3. **`NBSVM` bảo thủ nhất khi sang miền mới (`0,00%` OpSpam S1, `0,18%` Deception):**
   - Nhờ log-ratio Naive Bayes kìm tỷ lệ dương giả miền ngoài xuống `0/319` (OpSpam S1) và `1/566` (`doctor=1/111`, `0/375` hotel, `0/80` restaurant), nhưng `Val S2 Macro-F1 = 0,92215` thấp hơn `TF-IDF + LR`.
4. **Hạng mục đang chờ Kaggle GPU (`v1`):**
   - Cả `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` và `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` đã được cập nhật cho `v1_opspam` + `v1_deception` (train S2 thuần, đo OOF/Val/OpSpam S1/Deception) và kiểm tra cú pháp AST 100% — sẵn sàng chạy song song trên Kaggle GPU.

## 3. Chốt SOTA tạm thời Tầng 1 (nhánh Local ML) & Tiếp theo

- **Ứng viên SOTA tạm thời Tầng 1:** **`LightGBM (SVD128 + Stylometry)`** (`Val S2 Macro-F1 = 0,94766`, `Val All = 0,94997`, `ECE = 0,01356`, `FPR OpSpam S1 = 0,31%`, `FPR Deception = 0,35%`).
- **Bước kế tiếp:** Sau khi chạy xong 2 notebook Kaggle `v1` (`TextCNN` và `GPT-2 Zero-shot`), nạp output/log từ Kaggle về `06_Results/nhat_ky_thuc_nghiem.csv` & cập nhật hoàn chỉnh Bảng 6.3 + 2 phiếu tái lập DL/LLM trước khi chốt cuối cho Task 35 (tối ưu ngưỡng ghép 2 tầng).

## 4. Artifact & Khả năng tái lập (`v1`)

| Thành phần | Đường dẫn | Trạng thái |
|---|---|---|
| Mã nguồn ML Tầng 1 | `03_SourceCode/src/models/tier1/classical.py` | Đã kiểm test `tests/test_t1_classical.py` |
| Notebook ML cục bộ | `03_SourceCode/notebooks/ID_24_t1_classical_ml.ipynb` | Đã chạy sạch `10/10` cell trên `v1` |
| Notebook Kaggle DL | `03_SourceCode/kaggle/ID_24_t1_textcnn.ipynb` | Sẵn sàng chạy Kaggle `v1` |
| Notebook Kaggle LLM | `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` | Sẵn sàng chạy Kaggle `v1` |
| Tổng hợp & hình đối chiếu | `06_Results/b6_mo_hinh/id24_outputs/t1_ml_summary.json`, `t1_ml_comparison_val.png` | Đã sinh trên `v1` |
| Nhật ký thực nghiệm | `06_Results/nhat_ky_thuc_nghiem.csv` (`T24_*_v1_opspam_s2`) | Đã ghi 6 dòng (`oof` + `val` cho 3 model ML) |
| Phiếu tái lập | `06_Results/b6_mo_hinh/phieu_tai_lap/t1_*.md` | Đã cập nhật bản `v1` |
