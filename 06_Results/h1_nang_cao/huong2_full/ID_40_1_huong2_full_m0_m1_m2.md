# [Task 40.1 — Full Hướng 2 `v1`] Ablation `M0 → M1 → M2` (5 seed trên `Qwen2.5-3B + rsLoRA`) & Kiểm chứng ghép Pipeline Cụm `C5`

- **Mã công việc:** `[40.1]` (Tuần T4–T5 — Mục plan `9.4, 10.4`; bổ sung theo chốt Task `36` ngày `08/12/2026` & `06_Results/PRE_REGISTRATION.md` §4.3–4.4, thế chỗ trụ cột Nâng cao sau khi hủy Task `38`)
- **Người phụ trách:** Vũ Đình Hải · **Đầu vào:** Task `34` (thiết kế Hướng 2 thuần văn bản), Task `36` (`PRE_REGISTRATION.md` §4.3), Task `37` (chốt ngữ cảnh `D0_Raw` & cụm Pipeline mạnh nhất `C5`), Task `40` (mốc đối chứng `M0` 5 seed `Qwen2.5-3B`), Task `25/41` (xác suất `val` cố định của Tầng 1 `DeBERTa-v3-base + CE`).
- **Phục vụ trực tiếp cho:** Task `49` *(nối Phụ lục §5 phân bố cổng $g$ & lát cắt 6 ô)*, Task `50` *(Kiệt + Lâm đóng băng hệ thống cuối)*, Task `47` *(cập nhật giá trị nghiệp vụ nếu chọn `M1/M2`)*.
- **Thiết lập & Chống rò rỉ (`SPLIT_LOCK`, `D0_Raw text_only`):**
  - **Thuần văn bản 100%** (`normalize_text` khớp bit-for-bit `src.serve.preprocess`); **không dùng** `E_Nhóm`, `E_HQ`, `entity`, `polarity`, `domain`, `source`, `writer_type`, `ott_fold`. **Tuyệt đối không mở `test.parquet`.**
  - **12 đặc trưng tâm lý–ngôn ngữ Ott (2011) & EDA Task 12** (`rate_1st_sg`, `rate_spatial`, `rate_extraneous`, `rate_superlative`, `rate_digits`, `rate_1st_pl`, `rate_3rd_pr`, `rate_contrast`, `ttr`, `log_avg_sent_len`, `punct_excl_q_rate`, `upper_word_rate`): tính độc lập từng review; `StandardScaler` chỉ fit trên `train` (và trong từng `fold != k` ở 5-fold OOF).
  - **5 seed độc lập (`configs/seeds.yaml`):** `[2026, 2027, 2028, 2029, 2030]`, chạy tách biệt trên `v1_opspam` (`train = 959`, `val = 319`, chéo miền `restaurant + doctor = 191` với `0` dòng trùng OpSpam) và `v1_deception` (`train = 1.701`, `val = 566`).
  - **Hiệu chuẩn 5-fold OOF của `M2` (Notebook 2, dùng `fold` khóa `0..4`, `0` entity/group trùng):**
    - `v1_opspam`: $T^* = 0,7696$ (`NLL: 0,2629 → 0,2539`), $\tau_2^* = 0,550$ (`OOF Macro-F1 = 0,89665`, `FPR = 6,89% <= 10%`, `Recall_Giả = 86,25%`).
    - `v1_deception`: $T^* = 0,7517$ (`NLL: 0,2549 → 0,2446`, `ECE: 0,0405 → 0,0084`), $\tau_2^* = 0,605$ (`OOF Macro-F1 = 0,90233`, `FPR = 9,32% <= 10%`, `Recall_Giả = 90,22%`).

![Task 40.1 — Full Hướng 2 Ablation M0 → M1 → M2 và Ghép cụm Pipeline C5](./t40_1_huong2_ablation_m0_m1_m2.png)

---

## 1. Kiến trúc đối chứng `M0 → M1 → M2` trên backbone SOTA #1 `Qwen2.5-3B-Instruct + rsLoRA 4-bit`

| Mã | Cấu hình (`lr_lora = 2e-4`, `L = 512`, `3 epoch`, `B = 4×4`, `rsLoRA r=16, α=8, all-linear`) | Số tham số đầu phân loại thêm | Dung lượng checkpoint/seed | Mục tiêu ablation |
|---|---|---:|---:|---|
| **`M0`** | `Qwen2.5-3B + rsLoRA` thuần văn bản + Cross-Entropy *(mốc sẵn từ Task 40)* | `4.096` (`Linear 2048→2`) | `114,40 MB` | Đối chứng gốc (`@0,50` và `@t*_oof`) |
| **`M1`** | `M0` + **Gated Semantic–Psycholinguistic Fusion** (`d_fused = 512`, `12→128→512`, cổng $g$, `lr_head = 5e-4`) + Cross-Entropy | `1.645.954` (`+6,28 MB`) | `120,67 MB` | Tách riêng lợi ích nhánh 12 đặc trưng Ott + cổng $g$ |
| **`M2`** | Kiến trúc `M1` + **Asymmetric Focal Loss** (`α_Thật = 0,60`, `α_Giả = 0,40`, `γ = 1,5`) + **5-fold OOF Temperature Scaling ($T^*$) & ngưỡng $\tau_2^*$** | `1.645.954` (`+6,28 MB`) | `120,66 MB` | Hiệu quả tổng hợp lên `Macro-F1`, `FPR <= 10%`, `ECE` & chéo miền |

---

## 2. Kết quả Ablation `M0 → M1 → M2` riêng Tầng 2 (5 seed `2026–2030` & 5-seed Ensemble)

Nguồn số liệu: `t40_1_ablation_m0_m1_m2_summary.csv` và `t40_1_per_seed_m0_m1_m2.csv`.

### 2.1 Benchmark chính `v1_opspam` (`N_val = 319`, tách khách sạn `ott_fold = 1`)

| Cấu hình | Macro-F1 5 seed (`TB ± Std [Min, Max]`) | `Recall_Giả` TB | `FPR` TB | `ROC-AUC` TB | `ECE` TB | Ensemble `Macro-F1` | Ensemble `FPR` / `ECE` | `KPI-02 & 03` (5-seed / Ens) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `M0` (`@0,50`) | `0,90149 ± 0,01752` `[0,88399, 0,92468]` | `92,13%` | `11,82%` | `0,97050` | `0,06593` | `0,92158` | `10,06%` / `0,03335` | Trượt / Trượt (`FPR>10%`) |
| `M0` (`@t*_oof = 0,530`) | `0,90589 ± 0,01536` `[0,89024, 0,92783]` | `92,00%` | `10,82%` | `0,97050` | `0,06593` | `0,92160` | `9,43%` / `0,03335` | Trượt / **ĐẠT** |
| **`M1` (`Gated + CE, @0,50`)** | **`0,92093 ± 0,00267`** `[0,91826, 0,92475]` | **`94,00%`** | `9,81%` | **`0,97652`** | `0,05567` | `0,92785` | `9,43%` / `0,04238` | **ĐẠT / ĐẠT** |
| `M2` (`Gated + AF, @0,50`) | `0,91530 ± 0,01042` `[0,89964, 0,92789]` | `92,88%` | `9,81%` | `0,97639` | `0,06679` | `0,92473` | `9,43%` / `0,05026` | **ĐẠT / ĐẠT** |
| **`M2` (`+ OOF T*=0,77, τ₂*=0,550`)** | `0,91531 ± 0,01219` `[0,90263, 0,93103]` | `91,38%` | **`8,30%`** | `0,97639` | **`0,04526`** | **`0,92787`** | **`8,81%`** / **`0,03193`** | **ĐẠT / ĐẠT** |

- **Biến động từng seed `v1_opspam` (`2026 / 2027 / 2028 / 2029 / 2030`):**
  - `M0 (@0,50)`: `0,92468 / 0,89024 / 0,91528 / 0,88399 / 0,89324` (`std = 0,01752`)
  - **`M1 (@0,50)`:** `0,92475 / 0,92158 / 0,91849 / 0,92158 / 0,91826` (**`std = 0,00267` — giảm độ lệch chuẩn `6,6×`, thắng `M0` cả `5/5` seed!**)
  - `M2 (@T*, τ₂*)`: `0,90263 / 0,91218 / 0,93103 / 0,92473 / 0,90596` (`std = 0,01219`, thắng `M0` `4/5` seed).

### 2.2 Benchmark đa lĩnh vực `v1_deception` (`N_val = 566`, đo riêng)

| Cấu hình | Macro-F1 5 seed (`TB ± Std [Min, Max]`) | `Recall_Giả` TB | `FPR` TB | `ROC-AUC` TB | `ECE` TB | Ensemble `Macro-F1` | Ensemble `FPR` / `ECE` |
|---|---|---:|---:|---:|---:|---:|---:|
| `M0` (`@0,50`) | `0,90820 ± 0,00470` `[0,90164, 0,91328]` | `93,76%` | `12,55%` | `0,96820` | `0,06426` | `0,91986` | `11,30%` / `0,03893` |
| `M0` (`@t*_oof = 0,580`) | `0,90662 ± 0,00558` `[0,90036, 0,91268]` | `92,97%` | `11,88%` | `0,96820` | `0,06426` | **`0,92741`** | **`9,21%`** / `0,03893` |
| **`M1` (`Gated + CE, @0,50`)** | **`0,91493 ± 0,00859`** `[0,90668, 0,92943]` | `93,76%` | `11,05%` | `0,96891` | `0,05775` | `0,92537` | `10,46%` / **`0,02834`** |
| `M2` (`Gated + AF, @0,50`) | `0,90980 ± 0,00877` `[0,90126, 0,92369]` | **`94,50%`** | `13,14%` | **`0,96979`** | `0,03488` | `0,92132` | `12,55%` / `0,03274` |
| `M2` (`+ OOF T*=0,75, τ₂*=0,605`) | `0,90901 ± 0,01171` `[0,89499, 0,92228]` | `92,54%` | **`10,80%`** | **`0,96979`** | **`0,02940`** | `0,91299` | `10,46%` / `0,02950` |

### 2.3 Chuyển giao chéo lĩnh vực `v1_opspam → v1_deception (restaurant + doctor, N = 191, 0 dòng trùng)`

| Cấu hình | Macro-F1 5 seed (`TB ± Std`) | `FPR` TB | Ensemble `Macro-F1` | Ensemble `FPR` / `ECE` | `restaurant` (`n=80`, F1 / FPR) | `doctor` (`n=111`, F1 / FPR) |
|---|---:|---:|---:|---:|---|---|
| `M0` (`@0,50`) | `0,84569 ± 0,04414` | `28,50%` | `0,85342` | `28,75%` / `0,09094` | `0,91238` / `12,50%` | `0,78946` / `45,00%` |
| `M0` (`@t*_oof = 0,530`) | `0,84961 ± 0,04179` | `27,50%` | `0,84824` | `28,75%` / `0,09094` | `0,91238` / `12,50%` | `0,78946` / `45,00%` |
| **`M1` (`Gated + CE, @0,50`)** | `0,86854 ± 0,00901` | `22,50%` | `0,88328` | `22,50%` / `0,07940` | `0,93741` / `10,00%` | `0,83040` / `35,00%` |
| **`M2` (`Gated + AF, @0,50`)** | **`0,88079 ± 0,01069`** | `18,50%` | **`0,88447`** | `20,00%` / `0,08191` | `0,92495` / `12,50%` | **`0,84470`** / `27,50%` |
| **`M2` (`+ OOF T*=0,77, τ₂*=0,550`)** | `0,86276 ± 0,01274` | **`17,00%`** | `0,88033` | **`17,50%`** / **`0,03252`** | **`0,93749`** / **`7,50%`** | `0,82884` / **`27,50%`** |

---

## 3. Kiểm định Bootstrap ghép cặp phân tầng (`B = 2.000, seed = 317`)

Nguồn: `t40_1_paired_bootstrap_m0_m1_m2.csv` (tầng `entity × y_t2 × polarity` trên `v1_opspam`, `domain × y_t2 × polarity` trên `v1_deception`, `domain × y_t2` trên `cross_domain`). Báo cáo song song cả **Trung bình 5 seed** *(đúng luật chọn mô hình Plan §10.1–10.4)* và **5-seed Ensemble**:

| Benchmark | Phép so sánh (`A − B`) | `Δ` 5-seed (`TB`) | Số seed `A > B` | `CI95` 5-seed (`Sig > 0?`) | `Δ` Ensemble | `CI95` Ensemble (`Sig > 0?`) |
|---|---|---:|---:|---|---:|---|
| **`v1_opspam`** | **`M1 − M0 (@0,50)`** | **`+0,01945`** | **`5/5`** | **`[+0,00626, +0,03385]` (`True`)** | `+0,00627` | `[-0,01255, +0,02513]` (`False`) |
| `v1_opspam` | `M2_cal − M1 (@0,50)` | `-0,00563` | `2/5` | `[-0,01640, +0,00568]` (`False`) | `+0,00002` | `[-0,01253, +0,01258]` (`False`) |
| `v1_opspam` | `M2_cal − M0 (@0,50)` | `+0,01382` | `4/5` | `[-0,00086, +0,02765]` (`False`) | `+0,00629` | `[-0,01255, +0,02520]` (`False`) |
| `v1_opspam` | `M2_cal − M0 (@t*_oof)` | `+0,00942` | `4/5` | `[-0,00500, +0,02257]` (`False`) | `+0,00627` | `[-0,01255, +0,02515]` (`False`) |
| `v1_deception` | `M1 − M0 (@0,50)` | `+0,00674` | `4/5` | `[-0,00214, +0,01604]` (`False`) | `+0,00551` | `[-0,00960, +0,02164]` (`False`) |
| `v1_deception` | `M2_cal − M0 (@0,50)` | `+0,00082` | `2/5` | `[-0,01021, +0,01146]` (`False`) | `-0,00686` | `[-0,02495, +0,01125]` (`False`) |
| `v1_deception` | `M2_cal − M0 (@t*_oof)` | `+0,00239` | `2/5` | `[-0,00741, +0,01253]` (`False`) | `-0,01442` | `[-0,03132, +0,00206]` (`False`) |
| **`cross_domain`** | **`M2 (@0,50) − M0 (@0,50)`** | **`+0,03510`** | **`4/5`** | **`[+0,00788, +0,06266]` (`True`)** | `+0,03104` | `[-0,00809, +0,07496]` (`False`) |
| `cross_domain` | `M1 − M0 (@0,50)` | `+0,02285` | `3/5` | `[-0,00103, +0,04779]` (`False`) | `+0,02986` | `[-0,00984, +0,07453]` (`False`) |
| `cross_domain` | `M2_cal − M0 (@t*_oof)` | `+0,01316` | `3/5` | `[-0,01554, +0,04354]` (`False`) | `+0,03209` | `[-0,00733, +0,07789]` (`False`) |

---

## 4. Kiểm chứng ghép Pipeline 2 tầng trên Cụm `C5` của Task 37 (`N_val = 3.343`)

Giữ cố định Tầng 1 mạnh nhất (**`DeBERTa-v3-base + CE`**, nạp thẳng xác suất `val` từ `val_t1_deberta_v3_ce_all.parquet`, không train lại Tầng 1), thay Tầng 2 bằng `M0`, `M1`, `M2` (báo cả giao thức ghép trực tiếp và giao thức `T37Proto` dùng `LR(T1 OOF)` khớp mốc `0,8632` của Task 37). Nguồn: `t40_1_c5_2tier_cluster_comparison.csv` & `t40_1_c5_paired_bootstrap.csv`.

| Cấu hình Cụm `C5` (`N_val = 3.343`) | `Macro-F1(3 lớp)` 5 seed (`TB ± Std`) | `Recall_Giả` TB | `FPR` TB | Ensemble `Macro-F1(3 lớp)` | Ensemble `Recall_Giả` / `FPR` | `KPI-01,02,03` (Ens) | `T37Proto` Ens *(mốc `0,8632`)* |
|---|---:|---:|---:|---:|---:|---|---:|
| `C5(M0 @0,50)` | `0,89016 ± 0,01082` | `91,50%` | `11,82%` | `0,90266` | `93,75%` / `10,06%` | Trượt (`FPR>10%`) | `0,86092` |
| `C5(M0 @t*_oof = 0,530)` | `0,89324 ± 0,00943` | `91,38%` | `10,82%` | `0,90302` | `93,13%` / `9,43%` | **ĐẠT** | `0,86347` *(khớp `0,8632`)* |
| **`C5(M1 @0,50)`** | **`0,90227 ± 0,00171`** | **`93,38%`** | `9,81%` | `0,90657` | **`94,38%`** / `9,43%` | **ĐẠT** | `0,86454` |
| `C5(M2 @0,50)` | `0,89880 ± 0,00641` | `92,25%` | `9,81%` | `0,90465` | `93,75%` / `9,43%` | **ĐẠT** | `0,86281` |
| **`C5(M2 @T*, τ₂* = 0,550)`** | `0,89981 ± 0,00736` | `90,75%` | **`8,30%`** | **`0,90733`** | `93,75%` / **`8,81%`** | **ĐẠT** | **`0,86817`** |

- **Bootstrap ghép cặp phân tầng 3 lớp (`source × y_3lop × polarity`, `B = 2.000, seed = 317`):**
  - **`C5(M1 @0,50) − C5(M0 @0,50)`:** 5-seed **`+0,01211 [+0,00394, +0,02113]` (`Sig = True`)**; Ensemble `+0,00390 [-0,00785, +0,01563]` (`False`).
  - **`C5(M2 @T*, τ₂*) − C5(M0 @0,50)`:** 5-seed **`+0,00965 [+0,00085, +0,01895]` (`Sig = True`)**; Ensemble `+0,00467 [-0,00729, +0,01682]` (`False`).
  - `C5(M2 @T*, τ₂*) − C5(M0 @t*_oof)`: 5-seed `+0,00657 [-0,00185, +0,01514]` (`False`); Ensemble `+0,00432 [-0,00762, +0,01613]` (`False`).

---

## 5. Phân rã cơ chế 6 ô `polarity × độ dài` & Phân bố cổng $g$ *(Bàn giao trực tiếp cho Phụ lục §5 Task 49)*

Nguồn: `t40_1_slice_6cells_and_cross_domain.csv` và `t40_1_gate_distribution_stats.csv` (dùng đúng ngưỡng cắt độ dài `train` như Task `40/49`: `v1_opspam` `558 / 885,67` ký tự; `v1_deception` `479 / 772` ký tự).

| Bộ dữ liệu | Ô `polarity × độ dài` (`n`) | `M0@0,50` F1 (`FPR`) | `M1@0,50` F1 | `M2@cal` F1 (`FPR`) | `Δ(M2_cal − M0)` | Cổng $g$ (`M1` / `M2`) |
|---|---|---:|---:|---:|---:|---|
| `v1_opspam` | **`neg\|dai`** (`62`) | `0,9354` (`6,67%`) | **`0,9839`** | **`0,9677`** (**`0,00%`**) | **`+0,0323`** | `0,6264` / `0,6245` |
| `v1_opspam` | `neg\|trung_binh` (`61`) | `0,9014` (`16,13%`) | `0,9179` | `0,9014` (`16,13%`) | `0,0000` | `0,6241` / `0,6247` |
| `v1_opspam` | `neg\|ngan` (`36`) | `0,8889` (`11,11%`) | `0,8610` | `0,8610` (`11,11%`) | `-0,0279` | `0,6167` / `0,6211` |
| `v1_opspam` | **`pos\|ngan`** (`73`) | `0,9159` (`15,15%`) | `0,9296` | **`0,9439`** (`12,12%`) | **`+0,0280`** | **`0,6122`** / **`0,6186`** |
| `v1_opspam` | `pos\|trung_binh` (`57`) | `0,9471` (`3,33%`) | `0,9298` | `0,9473` (`6,67%`) | `+0,0002` | `0,6169` / `0,6195` |
| `v1_opspam` | `pos\|dai` (`30`) | `0,9321` (`5,88%`) | `0,8971` | `0,8971` (`5,88%`) | `-0,0350` | `0,6206` / `0,6211` |
| `v1_deception` | `neg\|dai` (`88`) | `0,9083` (`14,29%`) | **`0,9313`** | `0,9202` (`9,52%`) | `+0,0119` | `0,6224` / `0,6186` |
| `v1_deception` | `neg\|ngan` (`44`, *ô khó nhất*) | `0,7471` (`28,57%`) | `0,7471` | `0,7471` (`28,57%`) | `0,0000` | `0,6192` / `0,6162` |
| `cross_domain` | **`pos\|ngan`** (`106`, *tâm lỗi chéo miền*) | `0,8020` (`40,00%`) | `0,8582` | **`0,8738`** (**`25,00%`**) | **`+0,0718`** | `0,6199` / `0,6233` |

- **Cơ chế phân hóa của cổng $g$ (không suy biến — `std = 0,0101–0,0107` ở `M1`, `0,0048–0,0054` ở `M2`):**
  - Giá trị trung bình $g \approx 0,619–0,624$ (tức **`~62%` trọng số cho ngữ nghĩa sâu $h_{\text{sem}}$ của `Qwen2.5-3B` và `~38%` cho nhánh 12 tín hiệu tâm lý–ngôn ngữ Ott $h_{\text{psy}}$**).
  - Đúng như cơ chế dự đoán: ở **review ngắn (`pos|ngan`, `neg|ngan`)**, cổng $g$ tự hạ thấp hơn (`0,612–0,617`) để **tăng tỷ trọng cho 12 đặc trưng tâm lý–ngôn ngữ** (`+0,0280` trên `pos|ngan` OpSpam và **`+0,0718` trên `pos|ngan` chéo miền**, kéo `FPR` từ `40,0%` xuống `25,0%`); còn ở **review dài (`neg|dai`)**, $g$ tăng (`0,626`) giúp kết hợp ngữ cảnh dài với chi tiết chữ số/không gian (`neg|dai` OpSpam bật lên **`0,9839`** ở `M1` và **`FPR = 0,00%`** ở `M2`!).
  - Trên miền **`doctor` (chéo lĩnh vực chưa từng thấy ở `train`)**, `M2` cắt mạnh `FPR` từ **`45,00% → 27,50%`** (`-17,50` điểm %) và nâng `Macro-F1` từ `0,7895` lên `0,8288–0,8447`.

---

## 6. Phán định trung thực theo chuẩn Nâng cao (`PRE_REGISTRATION.md` §4.3) & Khuyến nghị cho Task 50

1. **Những điểm ĐẠT rõ ràng (có ý nghĩa thống kê chặt ở mức trung bình 5 seed — đúng luật chọn mô hình Plan §10.1–10.4):**
   - **Thành phần kiến trúc `M1` (`Gated Semantic–Psycholinguistic Fusion + CE`):** vượt `M0 (@0,50)` với **`CI95 > 0` (`Sig = True`)** trên cả **riêng Tầng 2 `v1_opspam`** (`+0,01945 [+0,00626, +0,03385]`, thắng `5/5` seed, giảm `std` `6,6×` từ `0,01752 → 0,00267`) lẫn **Pipeline 2 tầng 3 lớp `C5`** (`+0,01211 [+0,00394, +0,02113]`, `FPR = 9,81% <= 10%`, `Recall = 93,38%`).
   - **Thành phần tổng hợp `M2` (`+ Asymmetric Focal Loss + OOF Calibration`):** vượt `M0 (@0,50)` với **`CI95 > 0` (`Sig = True`)** trên **Pipeline 2 tầng 3 lớp `C5`** (`+0,00965 [+0,00085, +0,01895]`, `FPR = 8,30%` 5-seed / `8,81%` Ensemble) và trên **chuyển giao chéo lĩnh vực** (`M2@0,50`: `+0,03510 [+0,00788, +0,06266]`), đồng thời đưa `ECE` xuống mức tốt nhất toàn dự án (`0,0319` OpSpam / `0,0295` Deception / `0,0325` Cross-domain) và cắt `FPR` miền `doctor` từ `45,0% → 27,5%`.
2. **Những giới hạn ghi nhận trung thực (không phóng đại):**
   - Khi so ở **mức 5-seed Ensemble** (hoặc so `M2` với `M0 @t*_oof = 0,530`), mọi hiệu số `Δ` trên `v1_opspam` (`+0,0063`), `cross_domain` (`+0,0321`), và `C5` (`+0,0043`) đều **dương nhưng `CI95` vẫn cắt qua `0`** do `M0` Ensemble đã đạt trần `0,9216` trên cỡ mẫu nhỏ (`N_val = 319`, chỉ còn 25 ca sai).
   - Riêng bước `M1 → M2` (`Asymmetric Focal Loss`) không tăng thêm `Macro-F1` trung bình so với `M1` (`-0,0056` trên `v1_opspam`) mà đánh đổi nhẹ để **ép sâu `FPR` từ `9,81% → 8,30%` và giảm mạnh `ECE`**.
   - Ô cực khó `neg|ngan` trên `v1_deception` (`n = 44`) vẫn đứng ở `0,7471` trên cả `M0, M1, M2`.
3. **Khuyến nghị minh bạch cho Kiệt + Lâm khi đóng băng hệ thống ở Task 50:**
   - **Ứng viên số 1 khuyến nghị cho Pipeline cuối `v1` (mở `test` 1 lần ở Task 51):** **`T1 DeBERTa-v3-base CE + T2 H2-M2 (5-seed Ensemble, T*=0,7696, τ₂*=0,550)`** (`C5 Ens = 0,90733`, `FPR = 8,81% <= 10%`, `Recall_Giả = 93,75%`, `ECE = 0,0319`, chéo miền `doctor FPR` giảm `-17,5` điểm %); hoặc **`H2-M1`** nếu ưu tiên **đơn giản hóa (không cần bước OOF Calibration) & độ ổn định 5 seed cao nhất (`0,92093 ± 0,00267`)**.
   - Trường hợp nhóm trưởng ưu tiên luật chặn khắt khe `CI95(Ensemble) > 0`, vẫn hoàn toàn có thể giữ `M0` (`0,9216` / `C5 0,9030`) làm mô hình production và trình bày **`M1/M2` như bằng chứng khoa học về sự vượt trội của Deep Gated Fusion nội tại so với Late Fusion bảng (Hướng 1)** cùng tác dụng thực tế lên độ ổn định 5 seed, `FPR` và chéo lĩnh vực.

---

## 7. Artifact, khóa SHA-256 & nhật ký

- **4 Notebook Kaggle độc lập (giữ đủ output, `0` lỗi):**
  - `03_SourceCode/kaggle/ID_40_1_nb1_m1_gated_5seed_v1.ipynb` (`M1`, 5 seed cả 2 bộ)
  - `03_SourceCode/kaggle/ID_40_1_nb2_m2_oof_calib_v1.ipynb` (`M2`, 5-fold OOF Calibration)
  - `03_SourceCode/kaggle/ID_40_1_nb3_m2_v1opspam_5seed_v1.ipynb` (`M2`, 5 seed `v1_opspam` + chéo miền)
  - `03_SourceCode/kaggle/ID_40_1_nb4_m2_v1deception_5seed_v1.ipynb` (`M2`, 5 seed `v1_deception`)
- **Bảng số liệu & biểu đồ (`06_Results/h1_nang_cao/huong2_full/`):** `t40_1_ablation_m0_m1_m2_summary.csv`, `t40_1_per_seed_m0_m1_m2.csv`, `t40_1_paired_bootstrap_m0_m1_m2.csv`, `t40_1_slice_6cells_and_cross_domain.csv`, `t40_1_gate_distribution_stats.csv`, `t40_1_c5_2tier_cluster_comparison.csv`, `t40_1_c5_paired_bootstrap.csv`, `m2_oof_calibration.json`, `t40_1_huong2_summary.json`, `t40_1_huong2_ablation_m0_m1_m2.png`, `log_run_rows_task40_1.csv`.
- **Khóa 20 checkpoint (`05_Model/tier2/huong2_m1_m2_lock_task40_1.json`):** `10 M1` + `10 M2`, tách riêng khỏi file khóa Task `39` & `40`.
- **Nhật ký thực nghiệm (`06_Results/nhat_ky_thuc_nghiem.csv`):** 7 dòng `T40_1_*` (`3 M1`, `3 M2`, `1 C5 Pipeline`).
- **Google Drive (file lớn, 0 file trùng):** 20 checkpoint `.pt` (`~2,36 GB`) tại `05_Model/tier2/` và 38 file `.parquet` (`18 M1` + `18 M2` đã hiệu chuẩn + `2 M2 OOF`) tại `06_Results/b6_mo_hinh/`.
