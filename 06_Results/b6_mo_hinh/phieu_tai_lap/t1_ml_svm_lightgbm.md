# Phiếu tái lập Tầng 1 — Phương pháp #2 & #3 (ML / GBDT): Calibrated LinearSVC & LightGBM

- **Mã phương pháp (Bảng 6.3):** `#2` (`Calibrated LinearSVC`) & `#3` (`LightGBM: SVD-128 + Stylometry`)
- **Người phụ trách:** Lâm (Task 24)
- **Kế thừa / Cơ sở:** `Hoàn chỉnh/03_SourceCode/b6_b7_modeling/classical/run_classical_b6.py`, `lightgbm/run_lightgbm_b6.py`; Ke et al. (NeurIPS 2017 — LightGBM).

## 1. Nguồn code & Cải tiến
- **Mã nguồn chuẩn hoá mới:** `make_t1_linear_svc` và `make_t1_lightgbm` trong `03_SourceCode/src/models/tier1/classical.py`; chạy 5-fold OOF + `val` trong `03_SourceCode/notebooks/ID_24_t1_classical_ml.ipynb`.
- **Điểm khác đồ án cũ:**
  1. Chuyển từ bài toán 3 lớp phẳng sang nhị phân `AI` vs `Nguoi` (`objective="binary"`).
  2. Chuẩn hoá văn bản thống nhất qua `src.serve.preprocess` (`text_clean`) và loại bỏ hoàn toàn `rating`, `vp`, `category_raw`, `product_id`, `review_date`.
  3. Bổ sung 12 đặc trưng stylometry thuần văn bản (`word_count`, `avg_word_len`, `upper_ratio`, `digit_ratio`, dấu câu, `type_token_ratio`, `has_terminal_punct`) cho nhánh LightGBM.
  4. Bọc `CalibratedClassifierCV(method="sigmoid", cv=3)` quanh `LinearSVC` để xuất xác suất cho ghép tầng 2 lớp.

## 2. Kết quả thực nghiệm trên split khoá (`seed = 317`)
| Mô hình | Split | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` | `delta` vs Baseline LR (`CI95`) |
|---|---|---|---|---|---|---|---|---|
| **#2 `Calibrated LinearSVC`** | `oof` | `0,94770` | `0,91904` | — | `0,9710` | `2,41%` | `0,0365` | — |
| **#2 `Calibrated LinearSVC`** | `val` | **`0,95033`** | **`0,92320`** | `0,99154` | `0,97634` | `2,41%` | `0,0403` | **`+0,01390`** (`[+0,0095, +0,0186]`) |
| **#3 `LightGBM (SVD128+Stylometry)`** | `oof` | `0,94823` | `0,91920` | — | `0,9781` | `1,51%` | `0,0077` | — |
| **#3 `LightGBM (SVD128+Stylometry)`** | `val` | **`0,95113`** | **`0,92373`** | **`0,99282`** | **`0,97953`** | `1,39%` | **`0,0061`** | **`+0,01470`** (`[+0,0092, +0,0202]`) |

- Cả hai mô hình đều **vượt Baseline `TF-IDF+LR` (`0,93644`) có ý nghĩa thống kê** (`CI95` ghép cặp theo `group_id` hoàn toàn `> 0`); lưu ý `FPR tố oan` ở ngưỡng mặc định `0,5` đang là `1,39%` (LightGBM) và `2,41%` (LinearSVC) — sẽ được tinh chỉnh $\tau_1$ ở Task 35 để siết về `<= 1,00%` theo `KPI-04`.
