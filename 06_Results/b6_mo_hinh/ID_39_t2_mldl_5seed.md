# [ID 39] Kiểm tra ổn định 5 seed Top-2 T2 ML/DL (`v1_opspam` & `v1_deception`)

> **Trạng thái:** Hoàn thành tái lập & kiểm định ổn định **5 seed (`2026–2030`)** cho Top-2 ứng viên từ Task 32 trên **2 tập dữ liệu độc lập `v1_opspam` & `v1_deception`**, **thuần văn bản 100% (`text_only`)**, dùng cấu hình đã khóa từ `checkpoint_lock.json` và không đọc `test.parquet`.
> Bản báo cáo & dữ liệu `v0` cũ (`S1`) đã được lưu trữ tách biệt tại `06_Results/b6_mo_hinh/id39_outputs/_v0_s1_hollenbeck/` theo Quy tắc #12 (`CONTRIBUTION.md`).

---

## 1. Bối cảnh, mục tiêu & phạm vi chuẩn hóa

- **Task ID:** `39` (`feature/task-39-t2-mldl-5seed-v1`)
- **Phụ thuộc:** Task 32 (`ID_32_t2_tai_lap_va_optuna.md` — Top-2 ứng viên T2 ML/DL trên `v1`), Task 14 (`v1` baseline `TF-IDF+LR`: `v1_opspam = 0.8527`, `v1_deception = 0.7508`), `src/serve/preprocess.py`.
- **Thiết lập dữ liệu (`load_split`, hoàn toàn tách biệt từng benchmark):**
  - `v1_opspam`: `train = 959`, `val = 319` (`N_test` giữ niêm phong, tuyệt đối không mở).
  - `v1_deception`: `train = 1,701`, `val = 566` (`N_test` giữ niêm phong, tuyệt đối không mở).
- **Quy tắc chống rò rỉ & tính hợp lệ `v1`:**
  1. Thuần văn bản 100% (`feature_mode="text_only"`, tiền xử lý chuẩn `src.serve.preprocess.preprocess`); loại bỏ toàn bộ metadata (`vp`, `rating`, `product_id`, `review_date`, `review_title`) và **không** đưa `polarity` làm đặc trưng đầu vào (`polarity` & `domain` chỉ dùng để phân tích slice sau dự đoán).
  2. Mỗi cặp `(dataset, candidate, seed)` (`2 × 2 × 5 = 20` checkpoint) được fit độc lập trên `train` với đúng bộ siêu tham số tối ưu + ngưỡng `t*_oof` từ Task 32, khóa hash SHA-256 trong `05_Model/tier2/stability_5seed_lock.json` (tổng cộng 20 khóa), và không đụng tới `test.parquet`.
  3. Toàn bộ `.joblib` (`05_Model/tier2/stability_5seed/`) và `.parquet` trung gian (`06_Results/b6_mo_hinh/id39_outputs/local_parquets/`) chỉ lưu cục bộ (`.gitignore` / ngoài staging Git) để tránh phình repository.

---

## 2. Top-2 ứng viên kế thừa từ Task 32

Trên cả 2 tập benchmark `v1_opspam` và `v1_deception`, hai ứng viên dẫn đầu (Top-2) giữ nguyên thứ hạng:

1. **Top-1 — `PP #2a Hybrid CalibLinearSVC`** (`pp2a_hybrid_svc`): mô hình tuyến tính chuẩn hóa hiệu chỉnh xác suất (Calibrated LinearSVC) kết hợp biểu diễn đặc trưng lai thuần văn bản.
2. **Top-2 — `PP #6 Inductive Attr-Attn`** (`pp6_inductive_attr`): mạng neural PyTorch học sâu dựa trên cơ chế attention quy nạp theo thuộc tính văn bản (`text_only`), trước đó được tinh chỉnh Optuna tại `seed=317`.

Năm seed kiểm định độc lập: **`[2026, 2027, 2028, 2029, 2030]`**.

---

## 3. Tổng hợp ổn định 5 seed (`mean ± std [min, max]`)

### 3.1. Bộ dữ liệu `v1_opspam` (`N_train = 959`, `N_val = 319`, Baseline `T14 = 0.8527`)

| Ứng viên | Macro-F1 (5 seed) | F1-Thật (`0`) | F1-Giả (`1`) | BalAcc | PR-AUC | ROC-AUC | FPR (%) | ECE | Seed đại diện (SHA-256) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Top-1: PP #2a Hybrid CalibLinearSVC** | **0.8679 ± 0.0000** `[0.8679, 0.8679]` | **0.8600 ± 0.0000** | **0.8757 ± 0.0000** | **0.8682** | **0.9222** | **0.9232** | 18.87% | **0.0685** | `2028` (`ec9d64ac...1733`) |
| **Top-2: PP #6 Inductive Attr-Attn** | 0.8131 ± 0.0170 `[0.7867, 0.8338]` | 0.8163 ± 0.0159 `[0.7914, 0.8349]` | 0.8099 ± 0.0182 `[0.7821, 0.8328]` | 0.8132 ± 0.0170 | 0.8987 ± 0.0086 | 0.9058 ± 0.0092 | **16.73% ± 1.51%** `[15.09%, 18.87%]` | 0.0995 ± 0.0108 | `2028` (`15c5c862...f6dc`) |

- **Biến động từng seed `Macro-F1` (`2026 / 2027 / 2028 / 2029 / 2030`):**
  - `PP #2a Hybrid CalibLinearSVC`: `0.8679 / 0.8679 / 0.8679 / 0.8679 / 0.8679` (độ lệch chuẩn `0.0000`).
  - `PP #6 Inductive Attr-Attn`: `0.8338 / 0.8119 / 0.8149 / 0.7867 / 0.8181` (dao động `4.71` điểm % giữa min `0.7867` và max `0.8338`).

### 3.2. Bộ dữ liệu `v1_deception` (`N_train = 1,701`, `N_val = 566`, Baseline `T14 = 0.7508`)

| Ứng viên | Macro-F1 (5 seed) | F1-Thật (`0`) | F1-Giả (`1`) | BalAcc | PR-AUC | ROC-AUC | FPR (%) | ECE | Seed đại diện (SHA-256) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Top-1: PP #2a Hybrid CalibLinearSVC** | **0.8328 ± 0.0000** `[0.8328, 0.8328]` | **0.8000 ± 0.0000** | **0.8656 ± 0.0000** | **0.8288** | **0.9336** | **0.9070** | 23.85% | **0.0581** | `2028` (`11899a16...8ead`) |
| **Top-2: PP #6 Inductive Attr-Attn** | 0.7861 ± 0.0102 `[0.7726, 0.7970]` | 0.7585 ± 0.0138 `[0.7397, 0.7708]` | 0.8138 ± 0.0084 `[0.8056, 0.8232]` | 0.7888 ± 0.0112 | 0.8847 ± 0.0098 | 0.8702 ± 0.0086 | **21.76% ± 2.91%** `[17.99%, 25.10%]` | 0.0781 ± 0.0074 | `2027` (`3a2dadbd...5bf3`) |

- **Biến động từng seed `Macro-F1` (`2026 / 2027 / 2028 / 2029 / 2030`):**
  - `PP #2a Hybrid CalibLinearSVC`: `0.8328 / 0.8328 / 0.8328 / 0.8328 / 0.8328` (độ lệch chuẩn `0.0000`).
  - `PP #6 Inductive Attr-Attn`: `0.7970 / 0.7860 / 0.7726 / 0.7951 / 0.7798` (dao động `2.44` điểm % giữa min `0.7726` và max `0.7970`).

---

## 4. Đánh giá 5-Seed Ensemble, Bootstrap CI95 so với T14 & Phân rã Slice

Cơ chế tổng hợp xác suất trung bình qua 5 seed (`5-seed ensemble`) được đối chiếu với baseline Task 14 `v1` bằng bootstrap CI95 phân tầng:

| Tập dữ liệu | Mô hình (5-Seed Ensemble) | Macro-F1 (CI95) | Δ vs T14 (`CI95_diff`) | Ý nghĩa (`Sig`) | PR-AUC / ROC-AUC | FPR / ECE | Phân rã Slice (`domain` / `polarity`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `v1_opspam` | `PP #2a` Ensemble | **0.8679** `[0.8301, 0.9025]` | `+0.0152` `[-0.0163, +0.0463]` | `False` | `0.9222` / `0.9232` | `18.87%` / **0.0685** | `hotel=0.8679`, `neg=0.8477`, `pos=0.8874` |
| `v1_opspam` | `PP #6` Ensemble | 0.8213 `[0.7774, 0.8589]` | `-0.0313` `[-0.0628, -0.0001]` | `True` | `0.9072` / `0.9152` | **16.98%** / 0.0856 | `hotel=0.8213`, `neg=0.8236`, `pos=0.8182` |
| `v1_deception` | `PP #2a` Ensemble | **0.8328** `[0.8005, 0.8617]` | **`+0.0820`** `[+0.0481, +0.1149]` | **`True`** | **0.9336** / **0.9070** | `23.85%` (`ΔFPR=-23.85%`) / `0.0581` | `doctor=0.8469`, `hotel=0.8149`, `restaurant=0.8873`; `neg=0.7994`, `pos=0.8492` |
| `v1_deception` | `PP #6` Ensemble | 0.7883 `[0.7543, 0.8207]` | `+0.0375` `[-0.0019, +0.0778]` | `False` | `0.8951` / `0.8836` | **20.92%** (`ΔFPR=-26.78%`) / **0.0542** | `doctor=0.7850`, `hotel=0.7622`, `restaurant=0.8997`; `neg=0.7439`, `pos=0.8099` |

---

## 5. Phân tích khoa học: Tuyến tính tất định (`#2a`) vs Học sâu ngẫu nhiên (`#6`)

1. **Tính bất biến hoàn toàn của `PP #2a Hybrid CalibLinearSVC` (`std = 0.0000`):**
   - Vì bài toán tối ưu bậc hai của `LinearSVC` là **bài toán lồi (convex)** kết hợp phân tách fold hiệu chỉnh cố định, toàn bộ 5 seed `2026–2030` hội tụ về cùng một biên quyết định (`Macro-F1 = 0.8679` trên `v1_opspam` và `0.8328` trên `v1_deception`, độ lệch chuẩn bằng `0`, PR-AUC chỉ dao động rất nhẹ ở chữ số thập phân thứ 5).
   - Trên tập đa miền khó hơn là `v1_deception`, `PP #2a` vượt chuẩn Task 14 **`+0.0820`** có ý nghĩa thống kê chặt (`CI95_diff = [+0.0481, +0.1149]`, `Sig = True`), đồng thời giảm mạnh `FPR` (`ΔFPR = -23.85%`) và đạt `ECE = 0.0581`.

2. **Độ nhạy seed & vai trò của Ensemble ở `PP #6 Inductive Attr-Attn`:**
   - Khi chuyển từ `seed=317` (dùng trong Optuna Task 32: `0.8432` trên `v1_opspam`, `0.8192` trên `v1_deception`) sang 5 seed kiểm định độc lập `2026–2030`, mạng PyTorch `PP #6` sụt trung bình **~2–3 điểm Macro-F1** (`0.8131 ± 0.0170` và `0.7861 ± 0.0102`), cho thấy siêu tham số tìm được ở `seed=317` có phần nhạy với khởi tạo trọng số ngẫu nhiên & thứ tự mini-batch SGD/AdamW trên tập cỡ vừa (`N_train = 959 / 1,701`).
   - Cộng trung bình xác suất 5 seed (`5-seed ensemble`) kéo hiệu năng trở lại sát ngưỡng trên (`0.8213` trên `v1_opspam`, `0.7883` trên `v1_deception`), nâng `PR-AUC`/`ROC-AUC` vượt mọi seed đơn lẻ, đồng thời hạ `FPR` thấp nhất (`16.98%` / `20.92%`) và đạt độ hiệu chỉnh xác suất tốt nhất trên `v1_deception` (`ECE = 0.0542`).
   - Tuy nhiên, trên `v1_opspam`, ngay cả ensemble 5 seed của `PP #6` vẫn thấp hơn `TF-IDF+LR` (`Δ = -0.0313`, `Sig = True`), khẳng định **`PP #2a Hybrid CalibLinearSVC` là ứng viên T2 ML/DL ổn định và mạnh nhất trên cả hai benchmark `v1`**.
   - Lưu ý về `KPI-03`: trên cả hai ứng viên, `FPR` ở ngưỡng mặc định `0.50` (`16.73%–23.85%`) vẫn vượt trần `KPI-03 (<= 10%, alpha = 0.10)` trong `PRE_REGISTRATION.md`, nên cần phối hợp chọn ngưỡng $\tau_2$ ở Task 35 khi lắp ghép pipeline 2 tầng.

---

## 6. Artifact, nhật ký & khóa kiểm định

- **Mã nguồn & kiểm thử:**
  - `03_SourceCode/scripts/05_t2_mldl_5seed.py`
  - `03_SourceCode/scripts/build_task39_notebook.py`
  - `03_SourceCode/notebooks/ID_39_t2_mldl_5seed.ipynb` (đã thực thi đầy đủ `7` cell từ đầu đến cuối)
  - `03_SourceCode/tests/test_task39_5seed_v1.py`
- **Khóa checkpoint (20 model `v1`):** `05_Model/tier2/stability_5seed_lock.json` (các file `.joblib` lưu cục bộ tại `05_Model/tier2/stability_5seed/`, bị `.gitignore` bỏ qua).
- **Bảng số liệu & biểu đồ (`06_Results/b6_mo_hinh/id39_outputs/`):**
  - `t39_v1_per_seed_metrics.csv`, `t39_per_seed_metrics.csv`
  - `t39_v1_stability_summary.csv`, `t39_stability_summary.csv`
  - `t39_v1_summary.json`
  - `t39_v1_5seed_stability.png`
  - Thư mục lưu trữ `v0` cũ: `06_Results/b6_mo_hinh/id39_outputs/_v0_s1_hollenbeck/`
- **Nhật ký thực nghiệm (`06_Results/nhat_ky_thuc_nghiem.csv`):** đã nối thêm **4 dòng** `T39_v1_*` (không chỉnh sửa bất kỳ dòng cũ nào).
