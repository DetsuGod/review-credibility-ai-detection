# Phiếu tái lập Tầng 1 — Phương pháp #2 & #3 (ML / GBDT): Calibrated LinearSVC & LightGBM — bản `v1`

- **Mã phương pháp (Bảng 6.3):** `#2` (`Calibrated LinearSVC`) & `#3` (`LightGBM: SVD-128 + Stylometry`)
- **Người phụ trách:** Lâm (Task 24)
- **Kế thừa / Cơ sở:** `Hoàn chỉnh/03_SourceCode/b6_b7_modeling/classical/run_classical_b6.py`, `lightgbm/run_lightgbm_b6.py`; Ke et al. (NeurIPS 2017 — LightGBM).

## 1. Nguồn code & Cải tiến
- **Mã nguồn chuẩn hoá mới:** `make_t1_linear_svc` và `make_t1_lightgbm` trong `03_SourceCode/src/models/tier1/classical.py`; chạy 5-fold OOF + `val` trên nguồn `S2` của `v1_opspam` (`28.259` train / `6.057` val S2) và đo FPR lệch lĩnh vực (`OpSpam S1` `319`, `v1_deception` `566`) trong `03_SourceCode/notebooks/ID_24_t1_classical_ml.ipynb`.
- **Điểm khác đồ án cũ:**
  1. Bài toán nhị phân `AI` vs `Nguoi` (`objective="binary"`), train **chỉ trên nguồn `S2`**.
  2. Chuẩn hoá văn bản thống nhất qua `src.serve.preprocess` (`text_clean`) và loại bỏ hoàn toàn metadata (`rating`, `vp`, `category_raw`, `product_id`, `review_date`).
  3. Bổ sung 12 đặc trưng stylometry thuần văn bản (`word_count`, `avg_word_len`, `upper_ratio`, `digit_ratio`, dấu câu, `type_token_ratio`, `has_terminal_punct`) cho nhánh LightGBM.
  4. Bọc `CalibratedClassifierCV(method="sigmoid", cv=3)` quanh `LinearSVC` để xuất xác suất cho ghép tầng 2 lớp.

## 2. Kết quả thực nghiệm trên split khoá `v1` (`seed = 317`)
| Mô hình | Split | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR S2` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) | `ECE` | `delta` vs LR (`CI95`) |
|---|---|---|---|---|---|---|---|---|---|---|
| **#2 `Calibrated LinearSVC`** | `oof S2` | `0,93888` | `0,93953` | — | `0,9855` | `7,31%` | — | — | `0,0221` | — |
| **#2 `Calibrated LinearSVC`** | `val S2` | `0,94435` | `0,94523` | `0,98775` | `0,98810` | `7,29%` | `0,63%` (`2/319`) | `0,71%` (`4/566`) | `0,02919` | `+0,00958` (`[+0,0049, +0,0142]`) |
| **#3 `LightGBM (SVD128+Stylometry)`** | `oof S2` | `0,94501` | `0,94458` | — | `0,9896` | `4,86%` | — | — | `0,0163` | — |
| **#3 `LightGBM (SVD128+Stylometry)`** | `val S2` | **`0,94766`** | **`0,94739`** | **`0,98994`** | **`0,99055`** | `4,85%` | `0,31%` (`1/319`) | `0,35%` (`2/566`) | **`0,01356`** | **`+0,01289`** (`[+0,0059, +0,0192]`) |

- `Val All Macro-F1` (`v1_opspam` S2+S1, `N = 6.376`): `LightGBM` **`0,94997`**, `Calibrated LinearSVC` `0,94677`.
- Chi tiết `v1_deception` theo từng miền:
  - `LightGBM`: `doctor = 1/111 (0,90%)`, `hotel = 1/375 (0,27%)`, `restaurant = 0/80 (0,00%)`.
  - `Calibrated LinearSVC`: `doctor = 1/111 (0,90%)`, `hotel = 3/375 (0,80%)`, `restaurant = 0/80 (0,00%)`.
- Cả hai mô hình đều **vượt Baseline `TF-IDF+LR` (`0,93477`) có ý nghĩa thống kê** (`CI95` ghép cặp theo `group_id` hoàn toàn `> 0`); **`LightGBM` đạt chất lượng hiệu chuẩn xác suất tốt nhất (`ECE = 0,01356`)** và đứng đầu nhóm ML cục bộ.
