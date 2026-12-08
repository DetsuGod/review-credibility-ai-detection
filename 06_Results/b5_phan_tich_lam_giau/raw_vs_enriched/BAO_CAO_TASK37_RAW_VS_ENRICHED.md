# [Task 37 — Bản `v1`] Đánh giá 4 ngữ cảnh Bước 5 (`D0–D3`) trên 6 họ mô hình × 5 seed & Chốt `(Model*, Ngữ cảnh*)` phần Cơ bản

- **Mã công việc:** `[37]` (Tuần T4 — Plan §8.2, `PRE_REGISTRATION.md` §4 chốt `08/12/2026`, Notebook GV `C7 §2.7, §4.7, §7.9`)
- **Người phụ trách:** Kiệt (nhóm trưởng) · **Phục vụ trực tiếp cho:** Task `50` (chốt hệ thống cuối), Task `53` (trang Làm giàu trên Demo), Task `54` (bảng so sánh Ch.5).
- **Script thực thi (300 lượt chạy, 238,9 giây CPU):** `03_SourceCode/scripts/07_task37_danh_gia_b5_v1.py`
- **Artifacts đầu ra (`06_Results/b5_phan_tich_lam_giau/raw_vs_enriched/`):**
  - `t37_v1_summary.csv`, `t37_v1_per_seed.csv`, `t37_v1_best_decision.csv`, `t37_v1_summary.json`, `t37_v1_comparison_chart.png`

---

## 1. Thiết lập thực nghiệm & Chống rò rỉ (`SPLIT_LOCK`)

- **Dữ liệu (`load_split(..., verify=True)`, tuyệt đối không mở `test.parquet`):**
  - `T1_S2_v1_opspam` (`source == "S2"`): `train = 28.259`, `val = 6.057` (`SHA-256` khớp `v1_opspam/HASHES.json`).
  - `T2_v1_opspam` (`source == "S1"`, benchmark chính): `train = 959`, `val = 319`.
  - `T2_v1_deception` (benchmark đa lĩnh vực đo riêng, không gộp train): `train = 1.701`, `val = 566`.
- **Đặc trưng làm giàu Bước 5 (từ Task 30, khóa ở Task 36):**
  - **`E_Nhóm` bản sạch (6 cột liên tục `CLUSTER_CONTINUOUS_COLS`):** `km_dist`, `gmm_maxprob`, `if_score`, `lof_score`, `len_log`, `iqr_len_flag` *(đã loại `cluster_fake_rate_*` do `PSI = 3,95–6,37`)*.
  - **`E_HQ` (3 cột hồi quy cực tính OOF thuần văn bản, chỉ Tầng 2):** `pol_prob_oof`, `pol_conf_oof`, `pol_entropy_oof`.
- **6 họ mô hình cùng split × 5 seed (`[2026, 2027, 2028, 2029, 2030]`):**
  - `M0`: Baseline `TF-IDF + Logistic Regression` (ghép trực tiếp `[TF-IDF + StandardScaler(E)]`).
  - `M1`: ML tuyến tính `Calibrated LinearSVC` (`[TF-IDF + 0,05·StandardScaler(E)]`).
  - `M2`: ML cây GBDT `HistGradientBoostingClassifier` trên `[TF-IDF-SVD(128) + E]`.
  - `M3`: DL nhẹ `MLPClassifier(128, 64)` trên `StandardScaler([TF-IDF-SVD(128) + E])`.
  - `M4`: Transformer OOF Stacking — `LogisticRegression(C=0.5)` trên `[logit(p_DeBERTa_OOF) + StandardScaler(E)]` (Task 25 cho T1; Task 33 cho T2).
  - `M5`: SOTA #1 OOF Stacking — `LogisticRegression(C=0.5)` trên `[logit(p_CoCoDet_OOF) + StandardScaler(E)]` (T1 Task 25) và `[logit(p_Qwen2.5-3B_OOF) + StandardScaler(E)]` (T2 Task 33).
- **Kiểm định thống kê & luật chọn:** Bootstrap ghép cặp phân tầng theo dòng (`B = 2.000, seed = 317`: `category_raw × y_t1` ở T1; `entity × y_t2 × polarity` 16 tầng ở T2 OpSpam; `domain × y_t2 × polarity` 8 tầng ở T2 Deception). **Chỉ chọn ngữ cảnh làm giàu thay `D0_Raw` khi cận dưới `CI95 > 0`.**

---

## 2. Kết quả chi tiết theo từng phạm vi (5-seed `Macro-F1` trung bình, `Δ vs D0` & `Sig = CI95 > 0`)

### 2.1 Tầng 1 — `T1_S2_v1_opspam` (`N_val = 6.057`, chỉ chạy `D0, D1`)

| Mô hình | `D0 Raw` (`Macro-F1`) | `D1 +E_Nhóm (6 cột)` | `Δ (D1 − D0)` | `CI95 > 0` (`Sig`) | Kết luận |
|---|---:|---:|---:|:---:|---|
| `M0` Baseline `TF-IDF + LR` | `0,9417` | `0,9396` | `-0,0021` | `False` | Giữ `D0` |
| `M1` ML `CalibLinearSVC` | `0,9452` | `0,9457` | `+0,0005` | `False` | Giữ `D0` |
| `M2` ML `HistGBDT (SVD128)` | `0,9085` | **`0,9143`** | **`+0,0058`** | **`True`** | `D1` vượt `D0` trên SVD |
| `M3` DL `MLP (SVD128)` | `0,9031` | `0,9095` | `+0,0064` | `False` | Giữ `D0` |
| **`M4` Transformer `DeBERTa-v3 CE OOF`** | **`0,9802`** (`FPR 0,69%`) | `0,9782` | `-0,0020` | `False` | **Chốt `(M4, D0_Raw)`** |
| `M5` Transformer `DeBERTa-CoCoDet OOF` | `0,9775` | `0,9779` | `+0,0003` | `False` | Giữ `D0` |

### 2.2 Tầng 2 — Benchmark chính `T2_v1_opspam` (`N_val = 319`, đủ `D0–D3`)

| Mô hình | `D0 Raw` | `D1 +E_Nhóm` (`Δ`) | `D2 +E_HQ` (`Δ`) | `D3 +E_Nhóm+E_HQ` (`Δ`) | Số ngữ cảnh `CI95 > 0` |
|---|---:|---:|---:|---:|:---:|
| `M0` Baseline `TF-IDF + LR` | `0,8558` | `0,8107` (`-0,0450`) | `0,8335` (`-0,0223`) | `0,8016` (`-0,0542`) | `0/3` |
| `M1` ML `CalibLinearSVC` | `0,8589` | `0,8367` (`-0,0222`) | `0,8585` (`-0,0004`) | `0,8489` (`-0,0100`) | `0/3` |
| `M2` ML `HistGBDT (SVD128)` | `0,7865` | `0,7959` (`+0,0095`) | `0,7928` (`+0,0063`) | `0,7958` (`+0,0094`) | `0/3` |
| `M3` DL `MLP (SVD128)` | `0,8129` | `0,8222` (`+0,0092`) | `0,8325` (`+0,0196`) | `0,8106` (`-0,0024`) | `0/3` |
| `M4` Transformer `DeBERTa-v3 OOF` | `0,8801` | `0,8832` (`+0,0031`) | `0,8864` (`+0,0063`) | `0,8864` (`+0,0063`) | `0/3` |
| **`M5` LLM `Qwen2.5-3B rsLoRA OOF`** | **`0,9248`** (`FPR 7,55%`) | `0,9279` (`+0,0031`) | `0,9279` (`+0,0031`) | `0,9310` (`+0,0063`) | **`0/3` → Chốt `(M5, D0_Raw)`** |

### 2.3 Tầng 2 — Benchmark đa lĩnh vực `T2_v1_deception` (`N_val = 566`, đo riêng)

| Mô hình | `D0 Raw` | `D1 +E_Nhóm` (`Δ`) | `D2 +E_HQ` (`Δ`) | `D3 +E_Nhóm+E_HQ` (`Δ`) | Số ngữ cảnh `CI95 > 0` |
|---|---:|---:|---:|---:|:---:|
| `M0` Baseline `TF-IDF + LR` | `0,7751` | `0,7799` (`+0,0048`) | `0,7803` (`+0,0053`) | `0,7823` (`+0,0072`) | `0/3` |
| `M1` ML `CalibLinearSVC` | `0,7938` | `0,8050` (`+0,0112`) | `0,8014` (`+0,0077`) | `0,8077` (`+0,0139`) | `0/3` |
| `M2` ML `HistGBDT (SVD128)` | `0,7716` | `0,7749` (`+0,0033`) | `0,7810` (`+0,0094`) | `0,7831` (`+0,0115`) | `0/3` |
| `M3` DL `MLP (SVD128)` | `0,7867` | `0,7957` (`+0,0091`) | `0,7879` (`+0,0012`) | `0,8004` (`+0,0137`) | `0/3` |
| `M4` Transformer `DeBERTa-v3 OOF` | `0,8567` | `0,8587` (`+0,0020`) | `0,8547` (`-0,0020`) | `0,8547` (`-0,0020`) | `0/3` |
| **`M5` LLM `Qwen2.5-3B rsLoRA OOF`** | **`0,9082`** (`FPR 15,06%`) | `0,9083` (`+0,0001`) | `0,9063` (`-0,0019`) | `0,9045` (`-0,0037`) | **`0/3` → Chốt `(M5, D0_Raw)`** |

*(Cảnh báo đa miền theo Task 31: `E_Nhóm` trên `v1_deception` có `probe domain = 0,9875`, nên phần tăng nhẹ ở các họ cổ điển `M0–M3` chủ yếu phản ánh cấu trúc miền `hotel/restaurant/doctor`, không phải tín hiệu giả mạo tổng quát.)*

---

## 3. Kết luận chốt `(Model*, Ngữ cảnh*)` phần Cơ bản (Bước 5)

1. **Bằng chứng định lượng xuyên 42 phép kiểm định (`6` ở T1 + `18` ở T2 OpSpam + `18` ở T2 Deception):**
   - Chỉ duy nhất **`1/42`** phép thử đạt `CI95 > 0` (`M2 HistGBDT SVD` Tầng 1, `Δ = +0,0058` — do `E_Nhóm` khôi phục thông tin độ dài `len_log` bị mất khi nén `TF-IDF → SVD`).
   - Trên toàn bộ các mô hình SOTA Transformer/LLM (`M4, M5`), **`0/14`** phép thử làm giàu đạt ý nghĩa thống kê (`CI95` đều chứa `0`).
2. **Chốt chính thức `(Model*, Ngữ cảnh*)` cho phần Cơ bản:**
   - **Tầng 1 (`S2`):** **`(DeBERTa-v3-base + CE, D0_Raw)`** (`Macro-F1 = 0,9802`, `FPR = 0,69%`).
   - **Tầng 2 (`v1_opspam` chính):** **`(Qwen2.5-3B-Instruct + rsLoRA 4-bit, D0_Raw)`** (`Macro-F1 = 0,9248`, `FPR = 7,55% <= 10%` đạt `KPI-03`).
   - **Tầng 2 (`v1_deception` đo riêng):** **`(Qwen2.5-3B-Instruct + rsLoRA 4-bit, D0_Raw)`** (`Macro-F1 = 0,9082`, `FPR = 15,06%`).
3. **Ý nghĩa đối với lộ trình đồ án:** Kết quả thực nghiệm trung thực trên đủ 6 họ mô hình xác nhận rằng trên bài toán **thuần văn bản 100%** (không còn metadata hành vi), đặc trưng bảng tổng quát Bước 5 (`E_Nhóm`, `E_HQ`) không mang lại cải thiện vượt nhiễu cho Transformer/LLM — qua đó **củng cố tuyệt đối quyết định chuyển trụ cột Nâng cao sang Hướng 2 (`M0 → M1 → M2`: Gated Semantic–Psycholinguistic Fusion + Asymmetric Focal Loss trên backbone `Qwen2.5-3B`)** đã đăng ký tại Task 36.

---

## 4. Đánh giá end-to-end 6 Cụm Pipeline 2 tầng kết hợp (`T1 + T2`, 3 lớp `v1_opspam val`, `N = 3.343`)

- **Script:** `03_SourceCode/scripts/08_task37_2tier_clusters_v1.py` (`120` lượt chạy, `341,9s` CPU, `5 seed 2026–2030`, bootstrap phân tầng `source × y_3lop × polarity`, `B = 2.000`).
- **Artifacts:** `t37_v1_2tier_clusters_summary.csv`, `t37_v1_2tier_clusters_per_seed.csv`, `t37_v1_2tier_clusters_chart.png`, `t37_v1_clusters_head_to_head.png`.

![So sánh 6 Cụm Pipeline 2 tầng × 4 Ngữ cảnh D0–D3](./t37_v1_2tier_clusters_chart.png)

![So sánh trực diện 6 Cụm Pipeline 2 tầng: Macro-F1, Vùng KPI FPR–Recall & F1 từng lớp](./t37_v1_clusters_head_to_head.png)

| Cụm Pipeline 2 tầng (`T1 + T2`, `N = 3.343`) | `D0 Raw` (`FPR`) | `D1 +E_Nhóm` (`Δ`, `FPR`) | `D2 +E_HQ` (`Δ`, `FPR`) | `D3 +E_Nhóm+E_HQ` (`Δ`, `FPR`) | Đạt `KPI-01..03`? | `CI95 > 0` |
|---|---:|---:|---:|---:|:---:|:---:|
| `C0` Baseline (`LR + LR`) | `0,7619` (`15,1%`) | `0,7508` (`-0,0111`, `26,4%`) | `0,7538` (`-0,0081`, `20,8%`) | `0,7479` (`-0,0140`, `26,4%`) | Không | `0/3` |
| `C1` ML tuyến tính (`CalibSVC + CalibSVC`) | `0,8173` (`16,4%`) | `0,8152` (`-0,0021`, `20,1%`) | `0,8165` (`-0,0008`, `20,1%`) | `0,8235` (`+0,0062`, `21,4%`) | Không | `0/3` |
| `C2` ML GBDT (`HistGBDT + HistGBDT`) | `0,6666` (`25,2%`) | `0,6783` (`+0,0117`, `24,5%`) | `0,6699` (`+0,0033`, `24,5%`) | `0,6781` (`+0,0115`, `25,2%`) | Không | `0/3` |
| `C3` DL (`MLP + MLP`) | `0,6916` (`21,3%`) | **`0,7191`** (`+0,0275`, `22,3%`) | `0,7037` (`+0,0121`, `17,6%`) | `0,7070` (`+0,0154`, `24,7%`) | Không | `1/3` (`D1`) |
| `C4` Transformer (`DeBERTa-CE + DeBERTa`) | `0,8358` (`19,5%`) | `0,8266` (`-0,0092`, `19,5%`) | `0,8394` (`+0,0036`, `18,9%`) | `0,8285` (`-0,0073`, `18,9%`) | Không | `0/3` |
| **`C5` SOTA #1 (`DeBERTa-CE + Qwen2.5-3B`)** | **`0,8632`** (**`FPR 7,55%`**, `Rec 92,50%`) | `0,8554` (`-0,0078`, `7,5%`) | `0,8651` (`+0,0019`, `6,9%`) | `0,8571` (`-0,0061`, `7,5%`) | **ĐẠT TRỌN `KPI-01..03`** | **`0/3`** |

- **Chốt tổ hợp 2 tầng mạnh nhất phần Cơ bản:** **`C5: DeBERTa-v3-base + CE (T1) + Qwen2.5-3B-Instruct rsLoRA (T2)` trên ngữ cảnh `D0_Raw`** (`Macro-F1 = 0,8632`, `Recall_Giả = 92,50%`, `FPR = 7,55% <= 10%` — duy nhất đạt trọn bộ `KPI-01..04`; chỉ `1/18` phép thử làm giàu đạt `CI95 > 0` ở cụm yếu `C3 MLP`, còn `0/6` ở `C4/C5`).
