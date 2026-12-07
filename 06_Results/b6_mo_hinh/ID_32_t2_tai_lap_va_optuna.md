# [Task 32 — Bản v1] Tái lập hoàn chỉnh Tầng 2 (ML/DL) & Tinh chỉnh Optuna trên `v1_opspam` và `v1_deception`

> **Cập nhật chính thức 07/12/2026 (`KE_HOACH_DOI_DU_LIEU_T2.md`, `CHI_TIET_CONG_VIEC_THEO_ID.md` [32], Plan §6.1 / §10.4 / §15):** thay thế hoàn toàn số liệu `v0-s1-hollenbeck` (file `v0` đã được đưa vào `_v0_s1_hollenbeck/` và gỡ `.parquet` khỏi Git theo Quy tắc #12). Toàn bộ 6 phương pháp ML/DL Tầng 2 đều chạy độc lập trên **`v1_opspam`** và **`v1_deception`**, **100% thuần văn bản (`feature_mode="text_only"`, qua `src.serve.preprocess.preprocess`)**, **không** dùng `polarity` hay metadata S1 làm đặc trưng (`polarity` chỉ dùng cho phân tầng bootstrap CI95 & tách lỗi).

- **Mã công việc:** `[32]` (`TPESampler(seed=317)`) — **Người phụ trách:** Khánh
- **Phụ thuộc:** Task 14 `v1` (`TF-IDF+LR text_only`), Task 15 `v1`, Task 22 `v1` (`06_Results/b6_mo_hinh/ID_22_bang_6_2_va_chot_sota_t2.md`)
- **Mã nguồn chuẩn hóa:** [tune_v1.py](../../03_SourceCode/src/models/tier2/tune_v1.py), [ml_hybrid.py](../../03_SourceCode/src/models/tier2/ml_hybrid.py), [multiview_stacking.py](../../03_SourceCode/src/models/tier2/multiview_stacking.py), [attr_temporal_inductive.py](../../03_SourceCode/src/models/tier2/attr_temporal_inductive.py), [posatt_bilstm.py](../../03_SourceCode/src/models/tier2/posatt_bilstm.py), [aspect_cnn_lstm.py](../../03_SourceCode/src/models/tier2/aspect_cnn_lstm.py)
- **Notebook kiểm chứng (đã chạy toàn bộ cell):** [ID_32_t2_ml_dl_optuna.ipynb](../../03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb)
- **Kiểm thử tự động:** [test_task32_tune_v1.py](../../03_SourceCode/tests/test_task32_tune_v1.py), [test_tier2_models.py](../../03_SourceCode/tests/test_tier2_models.py)
- **Phục vụ trực tiếp cho:** **Task 39** (ổn định 5 seed `[2026–2030]` cho Top-2), Task 35 (Lâm chọn $\tau_2$ trên OOF), Task 45 (phân tích lỗi & giải thích mô hình).

---

## 1. Tuân thủ chia dữ liệu `v1` & Chống rò rỉ

- **Đọc dữ liệu qua `load_v1_tier2_split(benchmark, split_name, allow_test=False)`** — kiểm tra SHA-256 khớp `HASHES.json` của từng thư mục và chặn cứng `PermissionError` khi gọi `"test"`:
  - **`v1_opspam`** (S1, khách sạn): `train = 959` (`Gia=480, That=479`, SHA-256 `6211af39f0e0df82`), `val = 319` (`Gia=160, That=159`, SHA-256 `bf061ad1f0c898f0`).
  - **`v1_deception`** (đa lĩnh vực): `train = 1,701` (`Gia=982, That=719`, SHA-256 `41afa5eb5e9a2c98`), `val = 566` (`Gia=327, That=239`; `hotel=375`, `doctor=111`, `restaurant=80`, SHA-256 `31021d0cef2836a0`).
  - **Không trộn `v1_opspam` và `v1_deception` khi train/tinh chỉnh; tuyệt đối không mở `test.parquet`.**
- **Kiểm chứng chống rò rỉ (`test_tier2_models.py` & `test_task32_tune_v1.py`):** hoán đổi các cột cấm (`vp`, `rating`, `product_id`, `review_date`, `review_title`) và `polarity` cho chênh lệch xác suất đầu ra `= 0.0`.

---

## 2. Kết quả Bảng 6.2 sau tinh chỉnh Optuna (`text_only`, `seed = 317`) — Hai cột benchmark độc lập

Nguồn số liệu: [tier2_task32_v1_summary.json](./id32_outputs/tier2_task32_v1_summary.json), [t32_v1_val_summary.csv](./id32_outputs/t32_v1_val_summary.csv), [t32_v1_bootstrap_vs_t14.csv](./id32_outputs/t32_v1_bootstrap_vs_t14.csv), và [t32_v1_model_comparison.png](./id32_outputs/t32_v1_model_comparison.png).

### 2.1 Bảng tổng hợp hiệu năng (`v1_opspam` vs `v1_deception`)

| Mã PP | Mô hình (`text_only`, `seed=317`) | `v1_opspam`: OOF F1 | `v1_opspam`: **Val F1** (`CI95`) | `v1_opspam`: PR-AUC / ROC-AUC / FPR / ECE | `v1_opspam`: $t^*_{\text{OOF}}$ → F1@$t^*$ (FPR) | `v1_deception`: OOF F1 | `v1_deception`: **Val F1** (`CI95`) | `v1_deception`: PR-AUC / ROC-AUC / FPR / ECE | `v1_deception`: $t^*_{\text{OOF}}$ → F1@$t^*$ (FPR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T14` | **Baseline TF-IDF+LR (`text_only`)** | — | 0.8527 | 0.9142 / 0.9149 / **15.09%** / 0.2499 | 0.50 → 0.8527 (15.09%) | — | 0.7508 | 0.9122 / 0.8873 / 47.70% / 0.1876 | 0.50 → 0.7508 (47.70%) |
| **`#2a`** | **`Hybrid CalibLinearSVC` (50 trials)** | **0.8697** | **0.8679** `[0.8301, 0.9025]` | **0.9222** / **0.9232** / 18.87% / 0.0685 | 0.48 → **0.8647** (19.50%) | **0.8480** | **0.8328** `[0.8005, 0.8617]` | **0.9336** / **0.9070** / 23.85% / 0.0581 | 0.51 → **0.8333** (23.01%) |
| **`#6`** | **`Inductive Attr-Attn DL` (50 trials)** | 0.8236 | **0.8432** `[0.8056, 0.8808]` | 0.8867 / 0.9039 / 17.61% / 0.0858 | 0.39 → 0.8140 (25.79%) | 0.8032 | **0.8192** `[0.7856, 0.8499]` | 0.8801 / 0.8816 / **16.32%** / 0.0665 | 0.27 → 0.8013 (30.13%) |
| `#4` | `Multi-View + Stacking` (50 trials) | 0.8534 | 0.8244 `[0.7866, 0.8652]` | 0.9058 / 0.9015 / **15.72%** / **0.0589** | 0.46 → 0.8244 (18.24%) | 0.8228 | 0.8066 `[0.7714, 0.8388]` | 0.8949 / 0.8692 / 21.76% / **0.0261** | 0.54 → 0.7989 (20.08%) |
| `#2b` | `Hybrid LightGBM` (50 trials) | 0.8508 | 0.8148 `[0.7738, 0.8526]` | 0.8958 / 0.8967 / 22.01% / 0.0721 | 0.45 → 0.8177 (23.27%) | 0.8112 | 0.8028 `[0.7696, 0.8344]` | 0.9120 / 0.8889 / 25.52% / 0.0881 | 0.43 → 0.8034 (27.20%) |
| `#2b*` | `Hybrid LGBM Calibrated (spw=1.0)` | — | — | — | — | 0.8148 | 0.8025 | 0.9096 / 0.8849 / 25.94% / 0.0947 | 0.36 → 0.7847 (31.80%) |
| `#3` | `PosAtt-BiLSTM` (12 trials, scratch CPU) | 0.7589 | 0.7677 `[0.7232, 0.8118]` | 0.8317 / 0.8373 / 26.42% / 0.1109 | 0.26 → 0.7327 (38.36%) | 0.7965 | 0.7844 `[0.7496, 0.8174]` | 0.8971 / 0.8674 / 25.10% / 0.1469 | 0.47 → 0.7825 (25.52%) |
| `#5` | `Aspect-CNN-LSTM` (20 trials, scratch CPU) | 0.6271 | 0.6995 `[0.6489, 0.7471]` | 0.7207 / 0.7421 / 38.99% / 0.2291 | 0.72 → 0.6858 (35.85%) | 0.6549 | 0.7430 `[0.7060, 0.7777]` | 0.8060 / 0.7943 / 31.80% / 0.2023 | 0.71 → 0.7373 (28.03%) |

### 2.2 Bootstrap phân tầng vs Task 14 `v1` (`B = 2,000, seed = 317`) & Tách lỗi `domain / polarity`

- **`v1_opspam` (16 tầng `entity × y_t2 × polarity`):**
  - **`PP #2a`** vượt Task 14 `+0.0152` (`CI95 = [-0.0163, +0.0463]`, `sig=False`), đồng thời giảm mạnh sai lệch xác suất (`ECE = 0.0685` vs `0.2499`). `neg=0.8477`, `pos=0.8874`.
  - **`PP #6`** đạt `0.8432` (`Δ = -0.0095`, `CI95 = [-0.0439, +0.0281]`, `sig=False`), trọng số nhánh trên `val`: `Lexical = 0.7151`, `PsyLing = 0.2849`. `neg=0.8289`, `pos=0.8560`.
  - **`PP #4`** đạt `0.8244` (`Δ = -0.0283`, `CI95 = [-0.0600, +0.0031]`, `sig=False`), `FPR = 15.72%` thấp nhất và `ECE = 0.0589` tốt nhất trên `v1_opspam`. *(Ablation `Early-MLP` trên `v1_opspam`: `0.8300` — nhỉnh hơn nhẹ `0.8244` vì 959 mẫu nhỏ dễ overfit meta-tree `lgbm`, trong khi ở `v1_deception` 1,701 mẫu thì Late Fusion `0.8066` vượt `Early-MLP 0.7977`)*.
- **`v1_deception` (8 tầng `domain × y_t2 × polarity`):**
  - **4/6 mô hình vượt Task 14 `0.7508` CÓ Ý NGHĨA THỐNG KÊ (`CI95 > 0`):**
    1. **`PP #2a Hybrid CalibSVC`:** **`Δ = +0.0820`** (`CI95 = [+0.0481, +0.1149]`, `sig=True`; `hotel 0.8149 / rest 0.8873 / doctor 0.8469`; `neg 0.7994 / pos 0.8492`).
    2. **`PP #6 Inductive Attr-Attn`:** **`Δ = +0.0684`** (`CI95 = [+0.0304, +0.1083]`, `sig=True`; **`FPR = 16.32%`** thấp nhất toàn bảng, `hotel 0.8031 / rest 0.9250 / doctor 0.7912`; `neg 0.7945 / pos 0.8313`; trọng số nhánh `Lexical = 0.7922`, `PsyLing = 0.2078`).
    3. **`PP #4 Multi-View + Stacking`:** **`Δ = +0.0558`** (`CI95 = [+0.0176, +0.0951]`, `sig=True`; **`ECE = 0.0261` tốt nhất**; `hotel 0.7884 / rest 0.8999 / doctor 0.7912`; `Early-MLP = 0.7977`).
    4. **`PP #2b Hybrid LightGBM`:** **`Δ = +0.0520`** (`CI95 = [+0.0170, +0.0868]`, `sig=True`; `hotel 0.7940 / rest 0.8873 / doctor 0.7599`).

---

## 3. Tinh chỉnh Optuna (`TPESampler(seed=317)`) & Lý do chọn cấu hình cuối

Toàn bộ bảng trial được lưu tại `06_Results/b6_mo_hinh/id32_outputs/optuna_trials_v1_*.csv` và trực quan hóa trong [t32_v1_optuna_diagnostics.png](./id32_outputs/t32_v1_optuna_diagnostics.png):

| PP | Số trial | Top-3 Trial (`v1_opspam`) | Siêu tham số chọn (`v1_opspam`) | Top-3 Trial (`v1_deception`) | Siêu tham số chọn (`v1_deception`) | Lý do chọn cấu hình cuối |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **`#2a` SVC** | **50** / bộ | `#12 (0.8679)`, `#49 (0.8679)`, `#41 (0.8679)` | `C=4.2863, dense_weight=0.01744, ngram=(1,2), word_min_df=2, char_min_df=15, cal_cv=3, method='isotonic', cw=None` | `#34 (0.8328)`, `#42 (0.8328)`, `#33 (0.8325)` | `C=1.5494, dense_weight=0.05330, ngram=(1,3), word_min_df=2, char_min_df=15, cal_cv=5, method='sigmoid', cw='balanced'` | Vùng `word_min_df=2` giữ lại từ vựng hiếm phân biệt rõ review thật/giả; trên `v1_opspam` chọn `isotonic` giảm ECE (`0.0685`), trên `v1_deception` (`57.7% Gia`) chọn `class_weight='balanced' + cal_cv=5` đẩy OOF lên `0.8480`. |
| **`#6` Attr** | **50** / bộ | `#45 (0.8432)`, `#44 (0.8338)`, `#46 (0.8337)` | `lex_svd=96, hidden=96, dropout=0.3443, lr=7.78e-4, wd=6.57e-5, ep=14, gamma=0.0, pw=0.7565, bs=128` | `#39 (0.8192)`, `#25 (0.8108)`, `#19 (0.8102)` | `lex_svd=96, hidden=48, dropout=0.3342, lr=3.00e-3, wd=2.64e-3, ep=22, gamma=2.0, pw=0.5027, bs=64` | Optuna nâng `lex_svd_dim` lên `96` ở cả 2 bộ để giữ ngữ nghĩa từ vựng tốt hơn (`71.5%–79.2%` trọng số attention), đồng thời giảm `pos_weight=0.503` + `focal_gamma=2.0` trên `v1_deception` giúp hạ `FPR` xuống chỉ còn **`16.32%`**. |
| **`#4` MV** | **50** / bộ | `#46 (0.8370)`, `#22 (0.8370)`, `#13 (0.8367)` *(lgbm 36, lr 7, rf 7)* | `meta='lgbm', n_est=120, lr=0.0534, leaves=18, mcs=50, spw=0.4762, reg_l=8.664` | `#41 (0.8098)`, `#42 (0.8084)`, `#15 (0.8081)` *(lgbm 35, rf 8, lr 7)* | `meta='lgbm', n_est=160, lr=0.0200, leaves=18, mcs=89, spw=0.9168, reg_l=7.037` | `TPESampler` hội tụ vào `lgbm` (35–36/50 trials) với điều chuẩn `reg_lambda ~ 7.0–8.7` và `num_leaves=18` để tránh khớp quá mức trên 6 cột OOF cơ sở; cho `ECE` thấp nhất cả 2 bộ (`0.0589 / 0.0261`). |
| **`#2b` LGBM** | **50** / bộ | `#39 (0.8304)`, `#49 (0.8270)`, `#15 (0.8242)` | `n_est=350, lr=0.0810, leaves=62, depth=6, mcs=140, sub=0.706, col=0.813, spw=0.9784` | `#25 (0.8185)`, `#39 (0.8157)`, `#14 (0.8151)` | `n_est=400, lr=0.1313, leaves=41, depth=4, mcs=75, sub=0.658, col=0.570, spw=0.9692` | `min_child_samples` cao (`75–140`) và `colsample` vừa phải giảm overfit trên không gian dày 118 chiều (`SVD-96 + PsyLing-22`). |
| `#3` PosAtt | **12** / bộ | `#8 (0.7677)`, `#2 (0.7612)`, `#7 (0.7554)` | `max_len=128, emb=64, h=64, proj=48, m=30, drop=0.211, lr=8.17e-4, ep=18, pw=1.107, bs=64` | `#5 (0.7844)`, `#9 (0.7793)`, `#0 (0.7780)` | `max_len=128, emb=48, h=64, proj=64, m=30, drop=0.350, lr=3.48e-3, ep=16, pw=1.357, bs=64` | Tăng `lstm_hidden=64` và trích được token chú ý `HAM` hợp lệ (ví dụ `'hilton'`, `'experience'`, `'i'`); vẫn bị hạn chế do học embedding từ đầu trên CPU không pretrained `Word2Vec/RoBERTa`. |
| `#5` CNN-LSTM | **20** / bộ | `#15 (0.6995)`, `#3 (0.6984)`, `#14 (0.6832)` | `max_len=128, emb=64, drop=0.420, lr=1.24e-3, ep=16, pw=1.076, bs=64` | `#2 (0.7430)`, `#9 (0.7370)`, `#11 (0.7281)` | `max_len=128, emb=96, drop=0.359, lr=2.84e-3, ep=16, pw=1.048, bs=128` | Được cải thiện `+0.070` (`v1_opspam`) và `+0.100` (`v1_deception`) so với Task 22, nhưng vẫn xếp thứ 6 do không có `GloVe + SentiWordNet`. |

---

## 4. Khung 5 tiêu chí đánh giá mô hình Tầng 2 (`Mục 6.1`)

| Tiêu chí | PP `#2a` Hybrid CalibSVC | PP `#6` Inductive Attr-Attn DL | PP `#4` Multi-View + Stacking | PP `#2b` Hybrid LightGBM | PP `#3` PosAtt-BiLSTM | PP `#5` Aspect CNN-LSTM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Thời gian (CPU)** | Search 50t: `57.9s / 86.9s`; Refit OOF+Val: `24.1s / 44.2s`. | Search 50t: `94.8s / 193.1s`; Refit: `24.6s / 49.8s`. | Search+Base: `74.5s / 109.0s`; Refit: `31.8s / 53.6s`. | Search 50t: `26.8s / 52.3s`; Refit: `30.6s / 47.0s`. | Search 12t: `896s / 1464s`; Refit: `402s / 545s` (`~10x–20x` nặng hơn `#2a`). | Search 20t: `258s / 539s`; Refit: `77.9s / 131.9s`. |
| **2. Loại mô hình** | Tuyến tính SVM + chuẩn hóa sparse/dense + Calibration (`Isotonic/Sigmoid`). | DL hai nhánh Inductive (`Lexical SVD` + `PsyLing`) + Soft Attention + Focal BCE. | Đa góc nhìn (4 view SVD/PsyLing) + DL (`MLP + CNN1D`) + Meta `LGBM`. | GBDT trên `SVD-96 (word+char) + PsyLing-22`. | DL tuần tự (`NN-SPE + BiLSTM + HAM Global/Local`) + MLP. | DL lai `3x Conv1D (k=3,3,2) + LSTM(50)` + aspect flags. |
| **3. Ý tưởng cốt lõi** | Giữ trọn không gian TF-IDF word+char chiều cao (`min_df=2`) kèm vector tâm lý-ngôn ngữ có tỷ trọng `dense_weight` nhỏ (`0.017–0.053`). | Mã hóa tách biệt ngữ nghĩa SVD (`71.5%–79.2%` chú ý) và phong cách Ott (`20.8%–28.5%`), không dùng đồ thị xuyên split. | Tách 4 view ngữ nghĩa/tâm lý, sinh OOF 5-fold sạch cho MLP/CNN/LR rồi Stacking phi tuyến. | Dùng cây quyết định học tương tác giữa SVD ngữ nghĩa và 22 chỉ số tâm lý-ngôn ngữ. | Cổng động kết hợp chú ý toàn cục và cục bộ cửa sổ `m=30`, sinh giải thích token `HAM`. | Rút cụm từ cục bộ quanh tính từ/danh từ cảm xúc rồi tổng hợp tuần tự qua LSTM. |
| **4. Ưu điểm** | **#1 đồng thời trên cả `v1_opspam` (`0.8679`) lẫn `v1_deception` (`0.8328`, `+0.0820` vs T14)**; `PR-AUC` cao nhất (`0.9222 / 0.9336`); suy luận CPU cực nhanh. | **#2 đồng thời trên cả 2 benchmark (`0.8432 / 0.8192`)**, `FPR` thấp nhất trên `v1_deception` (**`16.32%`**) và dẫn đầu miền `restaurant` (`0.9250`). | `ECE` thấp nhất cả 2 bộ (`0.0589 / 0.0261`); `FPR` thấp nhất trên `v1_opspam` (`15.72%`); cross-domain `restaurant` tốt nhất (`0.8500`). | Chạy nhanh, dễ chạy `TreeSHAP` giải thích ở Task 45; vượt T14 có ý nghĩa thống kê trên `v1_deception` (`0.8028`). | Kiến trúc chú ý giải thích được từ khóa `HAM`; hội tụ khá tốt trên miền bác sĩ `v1_deception` (`0.8221`). | Kiến trúc đơn giản, nhanh hơn BiLSTM khi huấn luyện trên GPU. |
| **5. Nhược điểm** | `FPR` tại ngưỡng mặc định `0.50` là `18.9%–23.9%`, vẫn vượt trần `KPI-03 (<= 10%, alpha = 0.10)` chốt trong `PRE_REGISTRATION.md` (cần bước chọn ngưỡng $\tau_2$ ở Task 35). | Phụ thuộc giảm chiều SVD (`lex_svd=96`), tụt điểm khi chuyển miền hoàn toàn mới (`Rest+Doc 0.6784`). | Chi phí huấn luyện nhiều base learner cao hơn `#2a`; ở cỡ mẫu rất nhỏ (`959`) dễ bị `Early-MLP` cạnh tranh. | Không bắt được từng n-gram thưa tốt bằng `#2a CalibLinearSVC` trên dữ liệu văn bản thuần. | Cần GPU + pretrained `Word2Vec 300d/RoBERTa` để khắc phục hạn chế dữ liệu ít từ đầu (có sẵn notebook Kaggle GPU). | Thiếu pretrained `GloVe + SentiWordNet` nên xếp cuối bảng trên tập cỡ nhỏ (`0.6995 / 0.7430`). |

---

## 5. Đối chiếu bài báo (`ott_fold` trong `train+val` sạch) & Chéo lĩnh vực (`restaurant + doctor`)

Nguồn: [t32_v1_ott4fold_and_cross_domain.csv](./id32_outputs/t32_v1_ott4fold_and_cross_domain.csv).

1. **Đối chiếu bài báo trên phần sạch `v1_opspam` (`train + val`, `N = 1,278`, bỏ `ott_fold = 3` đang khóa làm `test`):**
   - Khác với thiết lập gốc của bài báo (chia 5-fold toàn phần 1,600 dòng hoặc split 80/20 ngẫu nhiên), việc giữ nguyên `ott_fold = 3` (`conrad, fairmont, hyatt, omni`) làm `test` khiến phần sạch `train+val` còn đúng **4 fold Ott (`[1, 2, 4, 5]`)** (~959 mẫu train mỗi vòng).
2. **Thí nghiệm chéo lĩnh vực theo Li et al. (2014) (`CHI_TIET` [32]):**
   - Mô hình train **chỉ trên `v1_opspam` train (`N = 959`)**, chấm **riêng phần `restaurant` (`N = 80`) + `doctor` (`N = 111`) = `N = 191` của `v1_deception` val** (tuyệt đối không chấm chéo trên phần `hotel` của Deception).
3. **Ghi nhận phương pháp luận (khi diễn giải kết quả Task 32):**
   - **Điểm OTT 4-fold có thể hơi lạc quan nhẹ:** Optuna tìm siêu tham số tối ưu trên `val` (tức `ott_fold = 1`, theo đúng quy trình tinh chỉnh của Task 32); khi chạy đối chiếu chéo 4 fold trên `train + val`, `fold = 1` nằm lại trong tập kiểm chứng nên giá trị trung bình 4-fold cần được hiểu là mốc tham chiếu nội bộ trên phần sạch, không phải đánh giá hoàn toàn độc lập với vòng chọn siêu tham số.
   - **Ngân sách trial trên CPU cho DL huấn luyện từ đầu:** `#3 PosAtt-BiLSTM` (`12 trials`) và `#5 Aspect-CNN-LSTM` (`20 trials`) chạy ít hơn ngưỡng `50 trials` của `#2a/#2b/#4/#6` do giới hạn thời gian chạy thuần CPU (`~15–25 phút/bộ`, trong khi mỗi full-search/refit giữ đầy đủ 5-fold OOF sạch).

| Mã PP | Mô hình | OTT 4-fold `train+val` (`N=1,278`) Mean ± Std (`[Min, Max]`) | Kết quả bài báo gốc (5-fold / 80:20) | Cross-Domain `Rest+Doc` (`N=191`) Macro-F1 / AUC / FPR | `Restaurant` (`N=80`) F1 | `Doctor` (`N=111`) F1 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`#2a`** | `Hybrid CalibLinearSVC` | **`0.8739 ± 0.0204`** `[0.8557, 0.9031]` | Ott 2011: Acc `89.6%` (SVM), `89.8%` (LIWC+SVM) | **`0.7666`** / `0.8341` / `30.00%` | 0.7968 | **`0.7426`** |
| `#2b` | `Hybrid LightGBM` | `0.8500 ± 0.0389` `[0.8148, 0.8937]` | Tham khảo dòng GBDT/SpLite | `0.6827` / `0.7921` / `30.00%` | 0.7341 | 0.6458 |
| **`#6`** | `Inductive Attr-Attn` | `0.8466 ± 0.0068` `[0.8406, 0.8562]` | Jain & Jain 2026 (YelpChi w/ Graph): `0.832` | `0.6784` / `0.7605` / `41.25%` | 0.7187 | 0.6473 |
| `#4` | `Multi-View + Stacking` | `0.8339 ± 0.0296` `[0.8160, 0.8780]` | Melleng 2023 (RF Stacking): F1 `0.891` | `0.7462` / **`0.8419`** / `22.50%` | **`0.8500`** | 0.6659 |
| `#3` | `PosAtt-BiLSTM` | `0.7831 ± 0.0368` `[0.7587, 0.8380]` | Chen 2025 (Word2Vec 300d): Acc `88.75%`, F1 `89.22%` | `0.6491` / `0.7255` / **`20.00%`** | 0.7980 | 0.5399 |
| `#5` | `Aspect-CNN-LSTM` | `0.6209 ± 0.0588` `[0.5682, 0.6995]` | Bathla 2022 (GloVe+SentiWN): Acc `95.5%`, F1 `87.0%` | `0.5899` / `0.6689` / `48.75%` | 0.7114 | 0.4901 |

---

## 6. Khóa checkpoint & Chốt Top-2 chuyển giao sang Task 39

Toàn bộ trọng số `.joblib` được lưu cục bộ (gitignored) tại `05_Model/tier2/v1_*.joblib` và khóa mã băm SHA-256 trong [checkpoint_lock.json](../../05_Model/tier2/checkpoint_lock.json) (các file dự đoán OOF/Val `.parquet` giữ tại `id32_outputs/local_parquets/`, không commit lên Git). Nhật ký thực nghiệm được bổ sung **26 dòng `T32_v1_*`** vào [nhat_ky_thuc_nghiem.csv](../nhat_ky_thuc_nghiem.csv) (`minus=0`).

Theo quy tắc chọn trên `val` trong `PRE_REGISTRATION.md`, **cùng một cặp ứng viên Top-2 dẫn đầu đồng thời cả `v1_opspam` lẫn `v1_deception`** và được đưa nguyên cấu hình tinh chỉnh sang **Task 39 (`5 seed 2026–2030`)**:

1. **Top-1 (`v1_opspam` & `v1_deception`):** **`PP #2a: Hybrid CalibLinearSVC`**
   - `v1_opspam`: `Val Macro-F1 = 0.8679` (`OOF = 0.8697`, SHA-256 `c2beff229b40...`)
   - `v1_deception`: `Val Macro-F1 = 0.8328` (`OOF = 0.8480`, SHA-256 `63333aa7ae28...`)
2. **Top-2 (`v1_opspam` & `v1_deception`):** **`PP #6: Inductive Attr-Attn DL`**
   - `v1_opspam`: `Val Macro-F1 = 0.8432` (`FPR = 17.61%`, SHA-256 `3f0e473da90e...`)
   - `v1_deception`: `Val Macro-F1 = 0.8192` (`FPR = 16.32%`, SHA-256 `59d324108962...`)
