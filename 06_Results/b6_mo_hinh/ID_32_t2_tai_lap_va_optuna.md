# [Task 32] Tái lập hoàn chỉnh Tầng 2 (ML/DL) trên tập `S1`, Tinh chỉnh Optuna (50 lượt) & Đối chiếu Baseline T14

- **Mã công việc:** `[32]` (Tuần T3: 21–27/12/2026 — Mục plan `6.1`, `6.2`, `10.4`, `16`)
- **Người phụ trách:** Khánh
- **Phụ thuộc:**
  - Task 11 (`split_t11` khóa chia theo `group_id = asin` & SHA-256 `04_Data/processed/HASHES.json`)
  - Task 13 (`03_SourceCode/src/eval/` — `evaluate`, `bootstrap_ci`, `LOG_COLUMNS`, `expected_calibration_error`)
  - Task 14 (`06_Results/b6_mo_hinh/ID_14_baseline_t2.md` — `TF-IDF + LR` & rule baseline)
  - Task 22 (`06_Results/b6_mo_hinh/ID_22_bang_6_2_va_chot_sota_t2.md` & `06_Results/b6_mo_hinh/phieu_tai_lap/*.md`)
- **Notebook chính (đã chạy toàn bộ trên `S1`, giữ đủ output):** `03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb`
- **Các notebook Kaggle GPU T4 (sẵn sàng `Save & Run All` cho DL tuần tự/pretrained):**
  - `03_SourceCode/kaggle/ID_32_t2_dl_posatt_bilstm_kaggle.ipynb`
  - `03_SourceCode/kaggle/ID_32_t2_dl_multiview_roberta_kaggle.ipynb`
  - `03_SourceCode/kaggle/ID_32_t2_dl_bathla_cnn_lstm_kaggle.ipynb`
- **Phục vụ trực tiếp cho:** Task 35 (Lâm — quét ngưỡng `τ₂` & stacking/hiệu chỉnh OOF), Task 39 (chọn Top-2 ML/DL kiểm tra ổn định `5 seed`), Task 45 (giải thích mô hình SHAP / chú ý từ khóa `HAM` & trọng số nhánh cho Demo A4).

---

## 1. Tuân thủ chia dữ liệu `S1` & Quy tắc chống rò rỉ (`SPLIT_LOCK`)

- **Phạm vi dữ liệu:** Chỉ sử dụng đúng hai tập khóa từ Task 11 (`03_SourceCode/src/models/tier2/data_utils.py::load_locked_s1_split` kiểm tra SHA-256 khớp `04_Data/processed/HASHES.json` và chặn cứng mọi yêu cầu nạp `"test"`):
  - `train`: **`34.275`** mẫu (`1.898` `group_id = asin`), **`5` fold** phân tầng theo cụm sản phẩm, tỷ lệ **`73,3% Giả` / `26,7% Thật`**, SHA-256: `7c77d1e0f744d984a4228710c341304214ce3afbd5f8cac2647d88af1bdc4cf7`.
  - `val`: **`7.345`** mẫu (`401` `group_id = asin`), SHA-256: `46701431ce31d07c9be9220542fdee47d559c88f7ceb750e60c6e047e4cfb780`.
  - `test`: **Tuyệt đối không động chạm** trong toàn bộ Task 32.
- **Hai biến thể đặc trưng bắt buộc:**
  1. **`text_only`:** Văn bản `review_body` chuẩn hóa qua hàm dùng chung `03_SourceCode/src/serve/preprocess.py::preprocess()` kết hợp bộ 22 đặc trưng tâm lý–ngôn ngữ mở (`PsyLing`, `03_SourceCode/src/models/tier2/features.py`) và biểu diễn TF-IDF / SVD đa góc nhìn.
  2. **`text_meta`:** Bổ sung duy nhất các trường metadata `S1` hợp lệ từ `preprocess()` (`review_title`, `n_helpful`, `n_photos`, độ dài thân/tiêu đề, tỷ lệ `helpful_per_word`, `has_photos`, cờ khuyết thiếu `title_missing`, `helpful_missing`). **Tuyệt đối cấm** `vp`, `rating`, `category_raw`, `product_id`, `product_title`, `review_date` và bất kỳ biến hậu nghiệm / đặc trưng gom nhóm cấp sản phẩm nào.
- **Kiểm chứng chống rò rỉ & tích hợp:** Bộ kiểm thử đơn vị `03_SourceCode/tests/test_tier2_models.py` (`7 passed`) xác nhận cơ chế chặn `test`, tính chất `NN-SPE ∈ [0, 1]`, **bất biến đối kháng không rò rỉ (adversarial zero-leakage)** khi hoán đổi/nhiễu các cột cấm trên toàn bộ 6 lớp mô hình Tầng 2 (`text_only` & `text_meta`), tính tất định `seed=317`, và nạp lại qua `TwoTierPipeline` (`max_diff = 0.00e+00`).

---

## 2. Phạm vi thực thi CPU cục bộ vs Kaggle T4 GPU (Trung thực phần cứng)

- Máy chạy cục bộ có 12 luồng CPU, **không có GPU (`CUDA = False`)**. Kết quả đo thực tế trên `N = 34.275` mẫu `train (S1)` cho thấy 1 epoch `PosAtt-BiLSTM` mất **`74,06 giây/epoch`** (~`2,06 giờ` chỉ riêng 5 fold × 20 epoch chưa tính Optuna/RoBERTa) và `Bathla CNN-LSTM` mất **`23,58 giây/epoch`** trên CPU, phù hợp với phân bổ quỹ giờ GPU nhóm tại `06_Results/b6_mo_hinh/ID_23_lich_gpu_kaggle_nhom4.md`.
- Do đó, Task 32 phân tách minh bạch giữa phần đã **chạy thật 100% trên CPU toàn bộ `S1`** và phần **kiểm chứng code + smoke check + đóng gói notebook chạy Kaggle T4 GPU**:

| Nhóm phương pháp | Trạng thái thực thi thực tế | Chi tiết kiểm chứng |
|---|---|---|
| **PP `#2a` `Hybrid CalibLinearSVC`** (`text_only` & `text_meta`) | **Chạy đủ 100% `S1`** (5-fold OOF + full-train + `val`) | Xuất checkpoint SHA-256, OOF & Val `.parquet`, bootstrap CI95. |
| **PP `#2b` `Hybrid LightGBM` + Optuna 50 lượt** (`text_only`, `text_meta`, + biến thể hiệu chỉnh `spw=1.0`) | **Chạy đủ 100% `S1`** (OOF + Optuna 50 trials × 2 + full-train + `val`) | Xuất 3 checkpoint, bảng 50 trials đầy đủ, OOF & Val `.parquet`. |
| **PP `#4` `Multi-View SVD + DL (MLP/CNN1D) + Late Fusion Stacking` + Optuna 50 lượt** (+ ablation `Early-MLP`) | **Chạy đủ 100% `S1`** (5-fold base OOF + Optuna 50 trials × 2 + `val`) | `4-view SVD + PsyLing` làm surrogate CPU; bản `8-view RoBERTa-large` đóng gói sẵn sang Kaggle T4. |
| **PP `#6` `Inductive Attr-Attn DL + Focal BCE`** (`text_only` & `text_meta`) | **Chạy đủ 100% `S1`** (5-fold OOF + full-train + `val` trong PyTorch CPU) | Giải thích được bằng trọng số attention từng nhánh (`Lexical`, `PsyLing`, `MetaS1`). |
| **PP `#3` `PosAtt-BiLSTM`** *(Chen et al., 2025)* & **PP `#5` `Aspect CNN-LSTM`** *(Bathla et al., 2022)* | **Kiểm chứng module PyTorch + CPU smoke `N=2.048, 2 ep` + Notebook Kaggle T4** | CPU smoke: PP `#3` (`8,70s`, `va_mean_p=0,534`, trích hợp lệ token `HAM`), PP `#5` (`1,61s`, `va_mean_p=0,533`). Full 5-fold + pretrained `Word2Vec/RoBERTa/GloVe` chạy trên Kaggle T4 qua 3 notebook `03_SourceCode/kaggle/ID_32_t2_dl_*.ipynb`. |

---

## 3. Khung 5 tiêu chí đánh giá mô hình Tầng 2 (theo Mục `6.1`)

| Tiêu chí | PP `#2a` Hybrid CalibLinearSVC | PP `#2b` Hybrid LightGBM (+ Optuna 50) | PP `#3` `PosAtt-BiLSTM` (Chen 2025) | PP `#4` Multi-View DL + Stacking (Melleng 2023) | PP `#5` `Aspect CNN-LSTM` (Bathla 2022) | PP `#6` Inductive Attr-Attn DL (Jain 2026) |
|---|---|---|---|---|---|---|
| **1. Thời gian / Độ phức tạp** | Fit ~`2–5s` / lượt; $O(N \cdot \text{nnz})$. Nhẹ nhất cho CPU & suy luận Demo. | Trích dense ~`61,5s`; Optuna 50 trials `319,2s` (`text`) / `280,8s` (`meta`); OOF+val ~`252s`/`314s`. | Benchmark CPU `74,06s/epoch` (`N=34.275`); Smoke `N=2.048, 2ep = 8,70s`; Kaggle T4 tối ưu batch. $O(L^2 \cdot d)$. | Base 5-fold CPU: `379,1s` (`text`) / `1.296,7s` (`meta`); Meta Optuna <`25s`. $O(N \cdot d \cdot h)$. | Benchmark CPU `23,58s/epoch`; Smoke `N=2.048, 2ep = 1,61s`; nhẹ hơn PP `#3` ~3×. $O(L \cdot k \cdot C)$. | 5-fold OOF CPU: `184,9s` (`text`) / `238,0s` (`meta`), val `53,0s` / `26,8s`. $O(B \cdot H^2)$. |
| **2. Loại mô hình** | ML tuyến tính + chuẩn hóa nhánh sparse/dense + Platt calibration (giám sát). | Cây tăng cường GBDT trên đặc trưng lai sparse-SVD + `PsyLing` + `SpLite` (giám sát). | DL tuần tự (`NN-SPE + BiLSTM + Global/Local HAM`) + MLP (giám sát). | Học đa góc nhìn (`SVD/RoBERTa + MLP/CNN1D`) + Stacking Meta-Learner (giám sát). | DL lai trích khía cạnh–cực tính `Conv1D (32/64/64) + LSTM(50)` (giám sát). | DL đa nhánh **Inductive** + Attention Fusion + `Focal BCE` (giám sát, không đồ thị xuyên tập). |
| **3. Ý tưởng cốt lõi** | Tách tỷ trọng `dense_weight=0.25` giữa TF-IDF L2-norm và vector `PsyLing/MetaS1`, tăng `max_iter=5000`, hiệu chỉnh xác suất sigmoid. | Kết hợp `SVD-96` ngữ nghĩa + `PsyLing-22` + `MetaS1`, tinh chỉnh `scale_pos_weight` & cây lá sâu vừa bằng TPE Optuna chống lệch lớp `73,3/26,7`. | Mã hóa vị trí không âm `NN-SPE ∈ [0, 1]` + cổng động $g_i$ trộn chú ý toàn cục và cục bộ cửa sổ `m=30` giúp xuất từ khóa giải thích `HAM`. | Tạo 4–8 góc nhìn văn bản độc lập (`uni`, `bi_tri`, `char`, `PsyLing`, `Meta`), huấn luyện MLP + CNN1D xuất OOF sạch cho tầng meta `LightGBM/RF/LR`. | Trích khía cạnh & cực tính (`Aspect-SentiWordNet` hoặc token seq) qua 3 tầng Conv1D rút đặc trưng cục bộ rồi đưa vào LSTM. | Loại bỏ hoàn toàn cạnh đồ thị `R-S-R / R-T-R` gây rò `asin` trên S1; chỉ giữ bộ mã hóa `Lexical`, `PsyLing`, `MetaS1` hợp nhất qua cổng chú ý mềm & Focal Loss. |
| **4. Ưu điểm** | Xác suất hiệu chỉnh rất tốt (`ECE = 0,0168–0,0324`), tốc độ thực thi tính bằng giây, dễ tích hợp `TwoTierPipeline`. | Hiệu năng rất mạnh (**`Val Macro-F1 = 0,64786`**), **PR-AUC `0,86178–0,86242`**, giảm mạnh `FPR tố oan` xuống `46,53%`, dễ chạy `TreeSHAP` (Task 45). | Kiến trúc hiện đại (Journal of Big Data 2025), cung cấp trực tiếp `tok_imp` từ `HAM` phục vụ giao diện kiểm duyệt viên Demo A4. | Đạt **`OOF Macro-F1 = 0,68492`** cao nhất, **duy nhất đạt `Sig=True` đồng thời trên cả `text_only` và `text_meta`**, chứng minh rõ Late Fusion (`0,63550`) vượt Early-MLP (`0,60372`). | Huấn luyện nhẹ trên GPU, không cần Transformer nặng, kiểm chứng được giả thuyết cực tính trên tập 100% 5 sao. | Đạt **hiệu năng cao nhất trên `S1 val`** (**`Macro-F1 = 0,65506`, `PR-AUC = 0,86931`, `ROC-AUC = 0,73157`, `FPR thấp nhất 43,72%`**), xuất trọng số nhánh giải thích (`0,531 / 0,194 / 0,274`). |
| **5. Nhược điểm** | Với ngưỡng mặc định `0,50` bị chi phối bởi lớp đa số (`FPR = 74,9%–80,6%`, `Macro-F1` thấp hơn T14 ở bản `text_meta` khi chưa chỉnh ngưỡng). | Bản `spw ~ 0,37` đẩy `Macro-F1` lên cao tại `0,50` nhưng làm `ECE` tăng lên `0,149–0,161`; bản `spw=1.0` giữ `ECE=0,0275` nhưng phải kết hợp quét ngưỡng `t*`. | Rất nặng trên CPU (`74s/epoch`), bắt buộc cần GPU Kaggle + pretrained `Word2Vec/RoBERTa` để không underfit. | Chi phí dựng 5-fold base DL + SVD/RoBERTa khá lâu (`1.297s` CPU cho `text_meta`); bản `spw` ở meta cũng cần calibration nếu dùng xác suất thô. | Thiếu `GloVe/SentiWordNet` dễ underfit (`Acc 70,62%` trên Ott); trên S1 toàn 5 sao, tín hiệu đảo cực tính yếu hơn tập đa sao. | `ECE` thô cao (`0,160–0,162`) do `Focal BCE (pos_weight=0,45)` dịch phân bố xác suất; cần calibration đẳng trương/Platt ở Task 35 nếu lấy làm xác suất hậu nghiệm. |

---

## 4. Kết quả tái lập đầy đủ trên `S1` (`5-fold OOF` & `val`, `seed = 317`)

Nguồn số liệu: `06_Results/b6_mo_hinh/id32_outputs/t32_val_summary.csv` & `06_Results/b6_mo_hinh/nhat_ky_thuc_nghiem_t32.csv` (18 dòng log 17 cột).

### 4.1 Bảng hiệu năng tổng hợp tại ngưỡng chuẩn `0,50` và ngưỡng tối ưu từ `OOF` (`t*`)

| Mô hình (Task 32) | Bản | OOF Macro-F1 | Val Macro-F1 | Val BalAcc | Val PR-AUC | Val ROC-AUC | Val FPR tố oan | Val ECE | Val $S_{\text{perf}}$ | $t^*_{\text{OOF}}$ | Val F1@$t^*$ | Val FPR@$t^*$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Tham chiếu T14: Rule `word_count >= 40`* | `text` | — | *0,55104* | — | — | — | *41,16%* | — | — | — | — | — |
| *Tham chiếu T14: `TF-IDF + LR`* | `text_only` | — | *0,56923* | *0,57112* | *0,84696* | — | *79,93%* | — | — | — | — | — |
| *Tham chiếu T14: `TF-IDF + LR`* | `text_meta` | — | *0,60900* | *0,60054* | *0,86095* | — | *71,91%* | — | — | — | — | — |
| **PP `#2a` Hybrid CalibLinearSVC** | `text_only` | 0,64754 | 0,58959 | 0,58492 | 0,84311 | 0,69089 | 74,92% | 0,03239 | 0,59729 | 0,63 | 0,63135 | 55,72% |
| **PP `#2a` Hybrid CalibLinearSVC** | `text_meta` | 0,62992 | 0,56404 | 0,56736 | 0,85201 | 0,70043 | 80,64% | **0,01684** | 0,57927 | 0,64 | 0,62929 | 57,41% |
| **PP `#2b` Hybrid LGBM Optuna#50** | `text_only` | 0,66914 | 0,64174 | 0,65056 | 0,85048 | 0,70492 | 46,63% | 0,14869 | 0,64463 | 0,40 | 0,63543 | 61,08% |
| **PP `#2b` Hybrid LGBM Optuna#50** | `text_meta` | 0,67749 | **0,64786** | **0,65561** | 0,86178 | 0,71568 | **46,53%** | 0,16083 | **0,65031** | 0,42 | 0,63824 | 59,75% |
| **PP `#2b` Hybrid LGBM Calibrated (`spw=1.0`)** | `text_meta` | 0,65321 | 0,60568 | 0,59807 | 0,86242 | 0,71616 | 73,85% | **0,02754** | 0,61425 | 0,65 | **0,64169** | 58,84% |
| *Ablation PP `#4`: Early-MLP* | `text_only` | — | *0,60372* | — | *0,84529* | — | — | — | — | — | — | — |
| **PP `#4` MultiView Stacking Optuna#50** | `text_only` | 0,67648 | 0,63550 | 0,63987 | 0,85090 | 0,70312 | 50,31% | 0,15384 | 0,63680 | 0,42 | 0,62638 | 61,90% |
| **PP `#4` MultiView Stacking Optuna#50** | `text_meta` | **0,68492** | 0,64681 | 0,64462 | 0,85452 | 0,70802 | 53,42% | 0,12403 | 0,64632 | 0,44 | 0,63784 | 61,13% |
| **PP `#6` Inductive Attr-Attn DL** | `text_only` | 0,67230 | 0,63871 | 0,64261 | 0,85730 | 0,71247 | 50,20% | 0,16046 | 0,63985 | 0,48 | 0,63653 | 55,67% |
| **PP `#6` Inductive Attr-Attn DL** | `text_meta` | 0,68120 | **0,65506** | **0,66604** | **0,86931** | **0,73157** | **43,72%** | 0,16213 | **0,65868** | 0,45 | **0,65615** | **54,60%** |

> **Phân tích định lượng chính:**
> 1. **Sức mạnh của bản `text_meta` hợp lệ:** Ở cả `LightGBM`, `Multi-View Stacking` và `Inductive Attr-Attn DL`, việc bổ sung các đặc trưng metadata sạch cấp review (`review_title`, `n_helpful`, `n_photos`, chiều dài & cờ thiếu) đều cải thiện đồng thời `Macro-F1` (`+0,0061` đến `+0,0164`), `PR-AUC` (`+0,0036` đến `+0,0120`) và `ROC-AUC` (`+0,0049` đến `+0,0191`). Trên **PP `#6`**, trọng số attention trung bình đo trên `val` cho thấy mô hình thực sự dựa vào tín hiệu đa nguồn: **`Lexical = 0,531`**, **`MetaS1 = 0,274`**, **`PsyLing = 0,194`**.
> 2. **Đánh đổi giữa Hiệu chỉnh xác suất (`ECE`) và Cân bằng lớp trực tiếp (`spw`):** Hai mô hình có xác suất hiệu chỉnh tốt nhất (`PP #2a CalibSVC`: `ECE = 0,0168` trên `val`; `PP #2b LGBM spw=1.0`: `OOF ECE = 0,0038`, `Val ECE = 0,0275`) có điểm phân hạng `PR-AUC` rất cao (`0,86242`), nhưng khi cắt cứng tại ngưỡng `0,50` trên tập lệch `73,3/26,7` lại bị kéo về lớp đa số (`FPR = 73,9%–80,6%`). Ngược lại, khi quét ngưỡng `t*` thuần trên `OOF` (`t* ≈ 0,63–0,65`), `CalibSVC` nhảy từ `0,56404 -> 0,62929`, còn `LGBM spw=1.0` nhảy từ `0,60568 -> 0,64169` — **chỉ kém 0,006 so với LGBM `spw=0,367` trong khi giữ nguyên `ECE = 0,0275`**. Đây là cơ sở định lượng trực tiếp để Lâm thiết kế bộ hiệu chỉnh + quét ngưỡng `τ₂` ở Task 35.
> 3. **Khẳng định giá trị Late Fusion vs Early Fusion (PP `#4`):** Trên cùng bộ đặc trưng `text_only`, `Early-MLP` chỉ đạt `Val Macro-F1 = 0,60372` (`PR-AUC = 0,84529`), thấp hơn `Late Fusion Stacking Optuna#50` (`0,63550`, `+0,03178` Macro-F1) — tái khẳng định đúng kết luận trong bài báo Melleng et al. (RANLP 2023).

---

## 5. Tinh chỉnh Optuna 50 lượt (`TPESampler(seed=317)`) & Lý do chọn mô hình cuối

Toàn bộ lịch sử 50 thử nghiệm mỗi phiên được lưu nguyên vẹn tại `06_Results/b6_mo_hinh/id32_outputs/optuna_trials_*.csv` và trực quan hóa ở `06_Results/b6_mo_hinh/id32_outputs/t32_optuna_50trials_diagnostics.png`.

### 5.1 Hybrid LightGBM (`text_only` & `text_meta` — 50 trials/bản)

| Biến thể | Top 3 Trial | Val Macro-F1 (khi search) | Val BalAcc | Val PR-AUC | Val FPR | Val ECE | Tham số nổi bật |
|---|---|---:|---:|---:|---:|---:|---|
| **`text_only`** | **#30 (Chọn)** | **0,64535** | 0,65394 | 0,85261 | 46,32% | 0,14887 | `n_est=250, lr=0,04628, leaves=43, depth=8, mcs=125, subsample=0,915, colsample=0,824, reg_alpha=0,139, reg_lambda=0,196, spw=0,36606` |
| **`text_only`** | #40 | 0,64511 | 0,64858 | 0,85385 | 49,64% | 0,14149 | `n_est=350, lr=0,02755, leaves=51, depth=7, mcs=137, spw=0,39429` |
| **`text_only`** | #22 | 0,64497 | 0,64384 | 0,85404 | 52,91% | 0,10990 | `n_est=300, lr=0,05870, leaves=49, depth=7, mcs=98, spw=0,42066` |
| **`text_meta`** | **#5 (Chọn)** | **0,65233** | 0,66067 | 0,86261 | 45,61% | 0,16127 | `n_est=200, lr=0,03570, leaves=57, depth=6, mcs=103, subsample=0,684, colsample=0,842, reg_alpha=0,179, reg_lambda=0,019, spw=0,36707` |
| **`text_meta`** | #39 | 0,65196 | 0,65326 | 0,86199 | 50,15% | 0,13331 | `n_est=250, lr=0,03508, leaves=49, depth=6, mcs=47, spw=0,41359` |
| **`text_meta`** | #0 | 0,65181 | 0,64764 | 0,86281 | 54,14% | 0,08753 | `n_est=250, lr=0,09627, leaves=62, depth=6, mcs=46, spw=0,46566` |

- **Lý do kỹ thuật:**
  1. Trong quá trình search 50 lượt, thiết lập `max_bin=127` giúp rút thời gian toàn bộ 50 lượt xuống `319,2s` (`text_only`) và `280,8s` (`text_meta`). Khi refit đầy đủ 5-fold OOF + full model mặc định (`max_bin=255`), Trial `#30` đạt `Val Macro-F1 = 0,64174` (`OOF = 0,66914`) và Trial `#5` đạt `0,64786` (`OOF = 0,67749`).
  2. Điểm hội tụ quan trọng của TPE: toàn bộ Top-3 đều tìm ra vùng `scale_pos_weight ∈ [0,366, 0,466]` — gần trùng khít nghịch đảo tỷ lệ lệch lớp trên S1 ($26,7 / 73,3 \approx 0,364$), kèm `min_child_samples` cao (`46–137`) và `colsample_bytree ∈ [0,80, 0,93]` để ngăn overfit trên `118d–153d` đặc trưng dày.
  3. Ngoài Trial `#5` tối đa hóa `Macro-F1`, nhóm lưu riêng thêm checkpoint đối chứng `spw=1.0` (giữ nguyên cấu trúc cây của Trial `#5`) vì `PR-AUC` nhỉnh hơn nhẹ (`0,86242` vs `0,86178`) trong khi `Val ECE` giảm gần 6 lần (`0,02754` vs `0,16083`).

### 5.2 Multi-View Late Fusion Stacking (`text_only` & `text_meta` — 50 trials/bản, dò đồng thời 3 họ Meta-Learner `lgbm / rf / lr`)

| Biến thể | Thống kê 3 họ qua 50 trials | Top 3 Trial | Val Macro-F1 | Val BalAcc | Val PR-AUC | Val FPR | Tham số Meta-Learner chọn |
|---|---|---|---|---:|---:|---:|---|
| **`text_only`** | `lgbm`: 36 trials (`max 0,63550`, TB `0,62843`)<br>`rf`: 7 trials (`max 0,63181`, TB `0,61450`)<br>`lr`: 7 trials (`max 0,63007`, TB `0,61628`) | **#41 (Chọn)**<br>#4<br>#25 | **0,63550**<br>0,63520<br>0,63499 | 0,63987<br>0,63911<br>0,64013 | 0,85090<br>0,84905<br>0,84920 | 50,31%<br>50,66%<br>49,85% | `meta_family='lgbm', n_est=360, lr=0,02313, leaves=15, mcs=59, spw=0,41769, reg_lambda=0,1814` |
| **`text_meta`** | `lgbm`: 36 trials (`max 0,64681`, TB `0,64039`)<br>`rf`: 7 trials (`max 0,64365`, TB `0,62403`)<br>`lr`: 7 trials (`max 0,64160`, TB `0,62335`) | **#13 (Chọn)**<br>#16<br>#36 | **0,64681**<br>0,64661<br>0,64660 | 0,64462<br>0,63897<br>0,64660 | 0,85452<br>0,85602<br>0,85577 | 53,42%<br>57,97%<br>51,84% | `meta_family='lgbm', n_est=200, lr=0,05304, leaves=31, mcs=86, spw=0,46851, reg_lambda=0,3916` |

- **Lý do chọn `lgbm` thay vì `rf / lr` làm Meta-Learner:** Trên không gian đầu vào OOF của 4–5 view + DL base (`MultiViewMLP`, `MultiViewCNN1D`), TPE tự động phân bổ `36/50` lượt cho `lgbm` nhờ khả năng học tương tác phi tuyến nhẹ (`num_leaves = 15–31`, `lr = 0,023–0,053`) giữa xác suất base model và độ dài/metadata S1, vượt cả `RF` và `LR` về điểm cao nhất lẫn trung bình nhóm trials.

---

## 6. Kiểm định Bootstrap ghép cặp theo `group_id` (`B = 2000, seed = 317`) so với Baseline T14

Nguồn số liệu: `06_Results/b6_mo_hinh/id32_outputs/t32_bootstrap_vs_t14.csv`.

| Mô hình Task 32 | Đối chứng Baseline T14 cùng nhánh | Δ Macro-F1 | CI95% (Macro-F1) | Sig? (`CI > 0`) | Δ PR-AUC (CI95%) | Δ FPR tố oan (CI95%) |
|---|---|---|---|---|---|---|
| **PP `#2a` Hybrid CalibSVC (`text_only`)** | `val_tier2_tfidf_text.parquet` | **+0,02035** | `[+0,0028, +0,0337]` | **True** | `-0,00384` `[-0,0138, +0,0068]` | **`-0,05005`** `[-0,0638, -0,0325]` |
| **PP `#2a` Hybrid CalibSVC (`text_meta`)** | `val_tier2_tfidf_meta.parquet` | `-0,04496` | `[-0,0584, -0,0286]` | True *(thấp hơn)* | `-0,00894` `[-0,0202, +0,0012]` | `+0,08733` `[+0,0702, +0,1114]` |
| **PP `#2b` Hybrid LGBM Optuna#50 (`text_only`)** | `val_tier2_tfidf_text.parquet` | **+0,07251** | **`[+0,0155, +0,1210]`** | **True** | `+0,00352` `[-0,0069, +0,0132]` | **`-0,33299`** `[-0,3723, -0,3029]` |
| **PP `#2b` Hybrid LGBM Optuna#50 (`text_meta`)** | `val_tier2_tfidf_meta.parquet` | +0,03885 | `[-0,0044, +0,0766]` | False | `+0,00083` `[-0,0116, +0,0111]` | **`-0,25383`** `[-0,2960, -0,2285]` |
| **PP `#2b` Hybrid LGBM `spw=1.0` (`text_meta`)** | `val_tier2_tfidf_meta.parquet` | -0,00332 | `[-0,0381, +0,0362]` | False | `+0,00147` `[-0,0115, +0,0120]` | `+0,01941` `[-0,0394, +0,0618]` |
| **PP `#4` MultiView Stacking Optuna#50 (`text_only`)** | `val_tier2_tfidf_text.parquet` | **+0,06627** | **`[+0,0245, +0,1012]`** | **True** | `+0,00394` `[-0,0081, +0,0157]` | **`-0,29622`** `[-0,3663, -0,2504]` |
| **PP `#4` MultiView Stacking Optuna#50 (`text_meta`)** | `val_tier2_tfidf_meta.parquet` | **+0,03781** | **`[+0,0146, +0,0619]`** | **True** | `-0,00642` `[-0,0271, +0,0100]` | **`-0,18488`** `[-0,2587, -0,1348]` |
| **PP `#6` Inductive Attr-Attn DL (`text_only`)** | `val_tier2_tfidf_text.parquet` | **+0,06947** | **`[+0,0205, +0,1112]`** | **True** | `+0,01034` `[-0,0023, +0,0241]` | **`-0,29724`** `[-0,3438, -0,2661]` |
| **PP `#6` Inductive Attr-Attn DL (`text_meta`)** | `val_tier2_tfidf_meta.parquet` | +0,04606 | `[-0,0106, +0,0984]` | False | `+0,00836` `[-0,0026, +0,0203]` | **`-0,28192`** `[-0,3102, -0,2427]` |

> **Nhận xét thống kê quan trọng:**
> - Toàn bộ các mô hình mục tiêu (`#2b`, `#4`, `#6`) đều **giảm `FPR tố oan` có ý nghĩa thống kê rất chặt** (`CI95` hoàn toàn âm từ `-13,48%` đến `-37,23%`) so với Baseline `TF-IDF + LR` (vốn tố oan tới `71,91%–79,93%` ở ngưỡng `0,50`).
> - Trên bản **`text_only`**, cả 4 phương pháp (`#2a`, `#2b`, `#4`, `#6`) đều **vượt `TF-IDF + LR` có ý nghĩa thống kê (`Sig = True`)** với mức tăng `+0,02035` đến `+0,07251` Macro-F1.
> - Trên bản **`text_meta`**, **PP `#4 Multi-View Stacking`** là mô hình **duy nhất giữ được `Sig = True`** (`Δ = +0,03781`, `CI95 = [+0,0146, +0,0619]`), trong khi **PP `#6`** (`+0,04606`) và **PP `#2b`** (`+0,03885`) dù có điểm trung bình cao hơn nhưng chạm nhẹ `0` ở cận dưới CI95 do phương sai giữa `401` cụm `asin` của Baseline `meta` lớn hơn. Đây là điểm cần kiểm tra lại bằng chạy **5 seed ở Task 39**.

---

## 7. Khuyến nghị Top-2 nhánh ML/DL cho Task 39 & Bàn giao sang Task 35 (Lâm)

1. **Ứng viên Top-1 (hiệu năng cao nhất trên `S1 val`, giải thích được ở cấp nhánh):**
   - **PP `#6 Inductive Attr-Attn DL (`text_meta` & `text_only`)`:** Đứng #1 toàn diện ở `Val Macro-F1` (`0,65506`), `BalAcc` (`0,66604`), `PR-AUC` (`0,86931`), `ROC-AUC` (`0,73157`), `FPR` thấp nhất (`43,72%`), `Val@t* = 0,65615`. Trọng số nhánh minh bạch (`Lexical=0,531`, `MetaS1=0,274`, `PsyLing=0,194`), sẵn sàng cho kiểm tra `5 seed` (Task 39) và Demo A4 (Task 45).
2. **Ứng viên Top-2 (tốc độ CPU nhanh, tích hợp hoàn chỉnh SHAP & bản hiệu chỉnh):**
   - **PP `#2b Hybrid LightGBM Optuna#50 (`text_meta` & `text_only`)`:** Đạt `Val Macro-F1 = 0,64786` (`OOF = 0,67749`), `PR-AUC = 0,86178`, `FPR = 46,53%`; hỗ trợ sẵn **bản hiệu chỉnh `spw=1.0`** (`Val ECE = 0,0275`, `PR-AUC = 0,86242`, `Val@t* = 0,64169`) cực kỳ hữu ích khi Lâm cần xác suất hiệu chỉnh để chọn ngưỡng `τ₂` ở Task 35.
3. **Ứng viên dự phòng/Kaggle trọng tâm:** **PP `#4 Multi-View Stacking`** đạt `OOF Macro-F1 = 0,68492` (cao nhất trên train OOF) và là mô hình **duy nhất `Sig = True` đồng thời cả `text_only` lẫn `text_meta`**; nếu chạy bổ sung `03_SourceCode/kaggle/ID_32_t2_dl_multiview_roberta_kaggle.ipynb` (`8-view roberta-large`) và `ID_32_t2_dl_posatt_bilstm_kaggle.ipynb` trên T4 GPU, nhóm sẽ có thêm đối chứng Transformer-embedding đầy đủ trước khi chốt Top-2 cuối cho Task 39.

---

## 8. Danh mục sản phẩm & Checkpoint bàn giao (theo Mục `16`)

- **Mã nguồn chuẩn module (`03_SourceCode/src/models/tier2/`):** `__init__.py`, `data_utils.py`, `features.py`, `ml_hybrid.py`, `posatt_bilstm.py`, `multiview_stacking.py`, `aspect_cnn_lstm.py`, `attr_temporal_inductive.py`.
- **Kiểm thử tự động:** `03_SourceCode/tests/test_tier2_models.py`.
- **9 checkpoint `.joblib` + khóa SHA-256 (`05_Model/tier2/checkpoint_lock.json`):** Khớp 100% mã băm, nạp lại qua `TwoTierPipeline` với sai số xác suất tối đa `0.00e+00`:
  - `t2_hybrid_svc_text.joblib`, `t2_hybrid_svc_meta.joblib`
  - `t2_hybrid_lgbm_optuna_text.joblib`, `t2_hybrid_lgbm_optuna_meta.joblib`, `t2_hybrid_lgbm_cal_meta.joblib`
  - `t2_multiview_stacking_text.joblib`, `t2_multiview_stacking_meta.joblib`
  - `t2_inductive_attr_attn_text.joblib`, `t2_inductive_attr_attn_meta.joblib`
- **Tệp xác suất OOF & Val bàn giao Task 35 (`06_Results/b6_mo_hinh/id32_outputs/`):** 9 tệp `oof_t2_*.parquet` (`34.275` dòng) và 10 tệp `val_t2_*.parquet` (`7.345` dòng, gồm cả ablation `val_t2_multiview_early_mlp_text.parquet`), cùng `t32_val_summary.csv`, `t32_bootstrap_vs_t14.csv`, 4 tệp `optuna_trials_*.csv`, `t32_optuna_50trials_diagnostics.png`, `t32_s1_model_comparison.png`.
- **Nhật ký 17 cột (`LOG_COLUMNS`):** `06_Results/b6_mo_hinh/nhat_ky_thuc_nghiem_t32.csv` (18 dòng đầy đủ `oof` + `val`).
- **5 phiếu tái lập đã cập nhật số liệu S1 thực tế:** `06_Results/b6_mo_hinh/phieu_tai_lap/t2_*.md`.
