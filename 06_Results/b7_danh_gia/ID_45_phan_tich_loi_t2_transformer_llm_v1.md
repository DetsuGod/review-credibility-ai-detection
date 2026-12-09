# Báo cáo Task [45 — Phần Hải] Phân tích lỗi trên `val` & Giải thích mô hình (Tầng 2 Transformer/LLM & Full Hướng 2 `v1`)

> **Ngày cập nhật:** 09/12/2026 | **Người phụ trách:** Hải (Tầng 2 nhánh Transformer/LLM & Full Hướng 2 `M0 → M1 → M2`; hoàn thiện mảnh ghép cuối trong khung chung `06_Results/b7_danh_gia/` cùng Lâm & Khánh) | **Dữ liệu:** Chỉ đọc tập `val` đã khóa SHA-256 (`v1_opspam` S1 `N=319`, `v1_deception` `N=566`, chéo miền `restaurant+doctor` `N=191`; **tuyệt đối không mở `test.parquet`**) · **Kịch bản:** `text_only` (`DeBERTa-v3-base` 5-seed, `Qwen2.5-3B + rsLoRA` `M0` Task 40, `H2-M1` Gated CE & `H2-M2` Gated Asymmetric Focal + OOF Calibration Task 40.1)

---

## 1. Ma trận nhầm lẫn & Giao thoa mô hình trên `val`

### 1.1 Tổng hợp hiệu năng & Ma trận nhầm lẫn (`Gia` vs `That`, chấm qua `src.eval.evaluate(pos_label="Gia")`)

| Benchmark (`val`) | Mô hình Tầng 2 (`text_only`) | Ngưỡng | `TP` (`Gia→Gia`) | `FP` (tố oan) | `FN` (bỏ sót) | `TN` (`That→That`) | `Macro-F1` | `Recall Giả` | `FPR tố oan` | `ROC-AUC` | `ECE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_opspam` (`N=319`) | `DeBERTa-v3-base` (5-seed Ens) | `0.500` | **152** | 41 | **8** | 118 | `0.8446` | **`95.00%`** | `25.79%` | `0.9479` | `0.0889` |
| `v1_opspam` (`N=319`) | `Qwen2.5-3B M0` (5-seed Ens) | `0.500` | 151 | 16 | 9 | 143 | `0.9216` | `94.38%` | `10.06%` | `0.9761` | `0.0333` |
| `v1_opspam` (`N=319`) | `Qwen2.5-3B M0` (`t*_oof`) | `0.530` | 150 | 15 | 10 | 144 | `0.9216` | `93.75%` | `9.43%` | `0.9761` | `0.0333` |
| `v1_opspam` (`N=319`) | `H2-M1` Gated CE (5-seed Ens) | `0.500` | **152** | 15 | **8** | 144 | `0.9279` | **`95.00%`** | `9.43%` | `0.9808` | `0.0424` |
| **`v1_opspam` (`N=319`)** | **`H2-M2` Gated Asym (`Cal + τ₂*`)** | **`0.550`** | 151 | **14** | 9 | **145** | **`0.9279`** | `94.38%` | **`8.81%`** | **`0.9809`** | **`0.0319`** |
| `v1_deception` (`N=566`) | `DeBERTa-v3-base` (5-seed Ens) | `0.500` | **314** | 70 | **13** | 169 | `0.8431` | **`96.02%`** | `29.29%` | `0.9409` | `0.0763` |
| `v1_deception` (`N=566`) | `Qwen2.5-3B M0` (5-seed Ens) | `0.500` | 310 | 27 | 17 | 212 | `0.9199` | `94.80%` | `11.30%` | `0.9738` | `0.0389` |
| **`v1_deception` (`N=566`)** | **`Qwen2.5-3B M0` (`t*_oof`)** | **`0.580`** | 309 | **22** | 18 | **217** | **`0.9274`** | `94.50%` | **`9.21%`** | `0.9738` | `0.0389` |
| `v1_deception` (`N=566`) | `H2-M1` Gated CE (5-seed Ens) | `0.500` | 311 | 25 | 16 | 214 | `0.9254` | `95.11%` | `10.46%` | `0.9732` | **`0.0283`** |
| `v1_deception` (`N=566`) | `H2-M2` Gated Asym (`Cal + τ₂*`) | `0.605` | 304 | 25 | 23 | 214 | `0.9130` | `92.97%` | `10.46%` | **`0.9748`** | `0.0295` |
| `cross_domain` (`N=191`) | `DeBERTa-v3-base` (5-seed Ens) | `0.500` | **110** | 45 | **1** | 35 | `0.7153` | **`99.10%`** | `56.25%` | `0.9128` | `0.1524` |
| `cross_domain` (`N=191`) | `Qwen2.5-3B M0` (5-seed Ens) | `0.500` | 108 | 23 | 3 | 57 | `0.8534` | `97.30%` | `28.75%` | **`0.9651`** | `0.0909` |
| `cross_domain` (`N=191`) | `Qwen2.5-3B M0` (`t*_oof`) | `0.530` | 107 | 23 | 4 | 57 | `0.8482` | `96.40%` | `28.75%` | **`0.9651`** | `0.0909` |
| `cross_domain` (`N=191`) | `H2-M1` Gated CE (5-seed Ens) | `0.500` | 108 | 18 | 3 | 62 | `0.8833` | `97.30%` | `22.50%` | `0.9523` | `0.0794` |
| **`cross_domain` (`N=191`)** | **`H2-M2` Gated Asym (`Cal + τ₂*`)** | **`0.550`** | 103 | **14** | 8 | **66** | **`0.8803`** | `92.79%` | **`17.50%`** | `0.9517` | **`0.0325`** |

### 1.2 Giao thoa sửa/hỏng giữa các thế hệ mô hình (`id45_t2_llm_outputs/t45_llm_model_agreement.csv`)

- **Bước nhảy từ Encoder (`DeBERTa-v3`) sang LLM (`Qwen2.5-3B M0@0.50`):**
  - `v1_opspam`: `M0` **sửa đúng `30` ca** (`DeBERTa` sai), chỉ hỏng lại `6` ca → lời ròng **`+24` ca** (`FPR` giảm mạnh từ `25.79% → 10.06%`); trần hợp nhất `94.04%`.
  - `v1_deception`: sửa đúng **`46` ca**, hỏng `7` ca → lời ròng **`+39` ca** (`FPR 29.29% → 11.30%`).
  - `cross_domain` (`restaurant+doctor`): sửa đúng **`23` ca**, hỏng `3` ca → lời ròng **`+20` ca** (`FPR 56.25% → 28.75%`).
- **Bước nhảy từ `M0` sang Full Hướng 2 (`H2-M1` & `H2-M2 Cal+τ₂*`):**
  - Trên **`v1_opspam`**: cả `H2-M1` và `H2-M2` cùng **sửa đúng `6` ca** mà `M0@0.50` sai và chỉ đổi sai `4` ca → lời ròng **`+2` ca**; riêng `H2-M2` kéo `FPR` xuống **`8.81%`** (`14 FP`, thấp nhất toàn bộ đồ án) và `ECE = 0.0319`.
  - Trên **`cross_domain` (`N=191`, train chỉ trên hotel OpSpam)**: `H2-M1` sửa đúng `9` / hỏng `4` (`+5` ròng); `H2-M2` sửa đúng **`10` ca** / hỏng `6` (`+4` ròng vs `M0@0.50`, **`+5` ròng** vs `M0@t*_oof`), cắt `FPR` chéo miền từ `28.75% → 17.50%` và giảm sai lệch hiệu chuẩn `ECE` gần **`2.8×`** (`0.0909 → 0.0325`).
  - Trên **`v1_deception` (`N=566`)**: `H2-M1` vẫn lời ròng `+3` ca (`11` sửa / `8` hỏng) so với `M0@0.50`, nhưng `H2-M2 (τ₂*=0.605)` lại **lỗ ròng `-4` ca** (`11` sửa / `15` hỏng, tăng `FN` từ `17 → 23`). Phần §2.2 và §3 bên dưới giải thích rõ nguyên nhân cốt lõi nằm ở nhóm **`writer_type = employee`** (nhân viên khách sạn viết giả) và ngưỡng `τ₂* = 0.605` đẩy một số ca giả sát biên xuống dưới ngưỡng.

---

## 2. Hồ sơ 4 góc (`TP/FN/FP/TN`), Lát cắt đa chiều & Vùng xám `A6`

### 2.1 Hồ sơ 4 góc kết quả dự đoán (`C7 §7.10b` — `t45_llm_outcome_profiles.csv`)

| Benchmark (`val`) | Mô hình | Góc (`n`) | Trung vị `p` | Trung vị `char_len` | Trung vị cổng `g` | `rate_1st_sg` | `rate_spatial` | `rate_digits` | `rate_superlative` | `rate_contrast` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_opspam` | `H2-M2` | `TP` (`151`) | `0.9666` | `653.0` | `0.62061` | **`4.854`** | `3.077` | **`0.000`** | **`1.429`** | `0.820` |
| `v1_opspam` | `H2-M2` | **`FP` (`14`)** | `0.6837` | `759.0` | `0.62104` | `3.653` | `4.314` | **`0.000`** | `0.781` | **`0.307`** |
| `v1_opspam` | `H2-M2` | **`FN` (`9`)** | `0.2893` | `651.0` | **`0.62432`** | `5.155` | `3.704` | **`1.031`** | **`0.000`** | `0.897` |
| `v1_opspam` | `H2-M2` | `TN` (`145`) | `0.0259` | `707.0` | `0.62314` | `2.817` | **`4.403`** | **`0.901`** | `0.862` | `0.787` |
| `v1_deception` | `H2-M2` | `TP` (`304`) | `0.9819` | `545.5` | `0.61353` | **`5.345`** | `2.137` | **`0.000`** | **`1.498`** | `0.658` |
| `v1_deception` | `H2-M2` | **`FP` (`25`)** | `0.8084` | **`436.0`** | `0.61611` | **`4.403`** | `4.082` | **`0.000`** | **`1.429`** | **`0.000`** |
| `v1_deception` | `H2-M2` | **`FN` (`23`)** | `0.4632` | **`467.0`** | `0.61836` | `4.651` | `2.691` | `0.000` | **`0.000`** | **`0.917`** |
| `v1_deception` | `H2-M2` | `TN` (`214`) | `0.0191` | `678.5` | `0.62051` | `2.837` | `3.194` | **`0.840`** | `1.064` | `0.781` |

- **Hai quy luật cực kỳ nhất quán từ bảng 4 góc:**
  1. **Tại sao xảy ra `FP` (tố oan khách thật)?** Trên cả 2 bộ, nhóm `FP` có **`median_rate_digits = 0.000`** (giống hệt `TP`, trong khi `TN` là `0.901` và `0.840`), ít từ tương phản cân bằng (`rate_contrast = 0.307` OpSpam / **`0.000`** Deception), và trên `v1_deception` các ca `FP` **ngắn hơn hẳn `TN`** (`436` vs `678.5` ký tự) với `rate_1st_sg = 4.403` và `rate_superlative = 1.429`.
  2. **Tại sao xảy ra `FN` (bỏ sót review giả)?** Nhóm `FN` trên cả 2 bộ đều có **`median_rate_superlative = 0.000`** (viết cực kỳ tiết chế, không dùng từ khen/chê tột bậc), `rate_contrast` cao (`0.897 / 0.917` — biết cài câu khen-chê cân bằng), và trên `v1_opspam` cài mật độ chữ số cụ thể còn **cao hơn cả khách thật** (`1.031` vs `0.901`) khiến cổng `g` tăng lên `0.62432` (vùng của lớp `That`).

### 2.2 Phân rã lỗi theo lát cắt đa chiều (`C7 §7.10c` — `t45_llm_slice_breakdowns.csv`)

- **Theo khách sạn (`entity` trên `v1_opspam`):**
  - `hilton` (`N=80`): `H2-M2` đạt `Macro-F1 = 0.9750`, **`FPR = 2.50%`** (giảm từ `17.50%` của `DeBERTa` và `5.00%` của `M0`).
  - `james` (`N=80`): `H2-M2` giảm lỗi từ `11.25%` (`M0`) xuống **`7.50%`** (`Macro-F1 = 0.9248`, `FPR 15.00% → 12.50%`).
  - `sofitel` (`N=80`, nút thắt `FPR = 27.5%` của `PP #2a` Khánh): `Qwen M0/M1/M2` đã hạ mạnh `FPR` xuống **`10.00%–12.50%`** (`Macro-F1 = 0.9124–0.9250`).
  - `monaco` (`N=79`): `FPR` đạt chuẩn **`7.69%`**, nhưng `Recall Giả` giảm nhẹ ở `M1/M2` (`87.50%` vs `90.00%` ở `M0`) do `3` review giả kể chuyện đời thường (`S1_neg_d_monaco_14`, `S1_neg_d_monaco_2`, `S1_pos_d_monaco_9`).
- **Theo 6 ô `polarity × len_bin` (`v1_opspam` & `v1_deception`):**
  - Trên `v1_opspam`, `H2-M2` kéo lỗi ở **`pos|ngan`** (`N=73`) giảm từ `17.81%` (`DeBERTa`) → `8.22%` (`M0`) → **`5.48%`** (`FPR 12.12%`, `Recall 100%`, `F1 = 0.9439`), và **`neg|dai`** (`N=62`) đạt **`FPR = 0.00%`** (`F1 = 0.9677`). Điểm nghẽn còn lại vẫn là **`neg|ngan`** (`N=36`: `13.89%` lỗi ở `M1/M2` vs `11.11%` ở `M0`) và `neg|trung_binh` (`FPR 16.13%`).
  - Trên `v1_deception`, **`neg|ngan`** (`N=44`) tiếp tục là ô khó nhất toàn bộ dự án trên cả 4 mô hình (`DeBERTa` lỗi `29.55%`, `FPR 50.0%`; cả `M0/M1/M2` cùng dừng ở **`22.73%` lỗi**, `FPR = 28.57%`, `F1 = 0.7471`), trong khi `pos|trung_binh` đạt `F1 = 0.9735–0.9823` (`FPR 2.00%`).
- **Phát hiện mới quan trọng nhất theo `writer_type` trên `v1_deception` (`N=566`):**

| Nguồn người viết (`writer_type`, `v1_deception`) | Nhãn thật | `N` | `DeBERTa-v3` (% sai) | `Qwen M0@0.5` (% sai) | `H2-M1` (% sai) | `H2-M2 Cal+τ₂*` (% sai) | Nhận định cơ chế |
|---|---|---:|---:|---:|---:|---:|---|
| **`employee`** *(nhân viên/chuyên gia khách sạn — Li 2014)* | `Gia` | 56 | `14.29%` | `14.29%` | `17.86%` | **`19.64%`** (`11 FN`) | **Điểm mù nghiêm trọng nhất** — tỷ lệ sót cao gấp **`4.5×`** `turker`! |
| `turker` *(MTurk viết giả khách sạn)* | `Gia` | 160 | `1.88%` | `3.75%` | `2.50%` | **`4.38%`** (`7 FN`) | Bắt rất chắc vì văn phong giả điển hình kiểu Ott |
| `turker_or_employee` *(giả `doctor` + `restaurant`)* | `Gia` | 111 | `1.80%` | `2.70%` | `1.80%` | `4.50%` (`5 FN`) | Tốt trên cả hai miền phi-khách-sạn |
| `customer` *(khách hàng thật cả 3 miền)* | `That` | 239 | `29.29%` | `11.30%` | **`10.46%`** | **`10.46%`** (`25 FP`) | LLM & Hướng 2 giảm tố oan gần `3×` so với DeBERTa |

- **Trên tập chéo lĩnh vực (`cross_domain`, train chỉ trên khách sạn OpSpam, chấm `N=191` `doctor + restaurant`):**
  - `doctor` (`N=111`): `DeBERTa` nổ `FPR = 75.0%` (`F1 = 0.6128`), `M0@0.50` còn `45.0%` (`0.7895`), `H2-M1` giảm xuống `35.0%` (`0.8304`), và **`H2-M2 Cal+τ₂*` cắt mạnh `FPR` xuống `27.5%`** (`F1 = 0.8288`).
  - `restaurant` (`N=80`): `DeBERTa` `FPR = 37.5%` (`0.7937`), `M0@0.50` `12.5%` (`0.9124`), `H2-M1` `10.0%` (`0.9374`), và **`H2-M2 Cal+τ₂*` đạt `FPR = 7.5% <= 10%`** (`Macro-F1 = 0.9375`).

![Ma trận nhầm lẫn và Phân rã lỗi Tầng 2 Transformer/LLM](id45_t2_llm_outputs/t45_llm_confusion_and_slices.png)

### 2.3 Tác động của hàng đợi vùng xám `A6` (`|p - thr| <= margin` — `t45_llm_greyzone_impact.csv`)

| Benchmark (`val`) | Mô hình | `margin` | Hàng đợi `A6` (`n` / `%`) | Lỗi bị chặn trong `A6` | `Auto Macro-F1` | `Auto FPR` |
|---|---|---:|---:|---:|---:|---:|
| `v1_opspam` | `Qwen M0@0.50` | `0.00 / 0.10 / 0.15` | `0%` / `4.08%` / `6.27%` | `0%` / `16.00%` / `32.00%` | `0.9216 → 0.9313 → 0.9431` | `10.06% → 8.55% → 7.48%` |
| **`v1_opspam`** | **`H2-M2 Cal+τ₂*`** | **`0.00 / 0.10 / 0.15`** | **`0%` / `6.27%` (`20`) / `7.21%` (`23`)** | **`0%` / `39.13%` (`9/23`) / `39.13%`** | **`0.9279 → 0.9532 → 0.9527`** | **`8.81% → 4.70% → 4.70%`** |
| `v1_deception` | `Qwen M0@0.50` | `0.00 / 0.10 / 0.15` | `0%` / `3.53%` / `5.83%` | `0%` / `18.18%` / `34.09%` | `0.9199 → 0.9317 → 0.9435` | `11.30% → 9.33% → 9.05%` |
| **`v1_deception`** | **`H2-M2 Cal+τ₂*`** | **`0.00 / 0.10 / 0.15`** | **`0%` / `4.77%` (`27`) / `7.07%` (`40`)** | **`0%` / `31.25%` / `43.75%` (`21/48`)** | **`0.9130 → 0.9371 → 0.9474`** | **`10.46% → 8.33% → 7.14%`** |
| `cross_domain` | `Qwen M0@0.50` | `0.00 / 0.10 / 0.15` | `0%` / `7.85%` / `10.47%` | `0%` / `34.62%` / `42.31%` | `0.8534 → 0.8938 → 0.9026` | `28.75% → 23.19% → 21.54%` |
| **`cross_domain`** | **`H2-M2 Cal+τ₂*`** | **`0.00 / 0.10 / 0.15`** | **`0%` / `9.42%` (`18`) / `13.09%` (`25`)** | **`0%` / `45.45%` / `50.00%` (`11/22`)** | **`0.8803 → 0.9277 → 0.9310`** | **`17.50% → 12.50% → 11.59%`** |

- **Lợi ích hiệp đồng giữa hiệu chuẩn nhiệt độ (`M2`) và vùng xám `A6`:** Nhờ `ECE` tốt (`0.0295–0.0325`), xác suất của `H2-M2` không bị cực đoan hóa (`0.999 / 0.001`) như `M0`, nên tại `margin = 0.10` trên `v1_opspam` chỉ tốn **`6.27%` hàng đợi** (xa dưới trần `KPI-04 <= 20%`) đã gom đúng **`39.13%` tổng số lỗi**, đẩy `Auto Macro-F1` vọt lên **`0.9532`** và hạ `Auto FPR` xuống còn **`4.70%`**! Trên `cross_domain`, `margin = 0.15` (`13.09%` hàng đợi) chặn đúng **`50.00%` lỗi** (`Auto Macro-F1 = 0.9310`, `Auto FPR = 11.59%`).

---

## 3. Phân nhóm nguyên nhân trên **50 mẫu đọc thủ công không trùng lặp** (`C7 §7.10d`, `C10 §7.7`)

Toàn bộ 50 mẫu nằm tại `id45_t2_llm_outputs/t45_llm_50_misclassified_samples.csv` (**50 văn bản duy nhất 100%, 0 trùng lặp giữa 2 tập**): `25` mẫu `v1_opspam` (bao phủ **100% — `23/23` lỗi còn lại của `H2-M2`** + `2` ca `M0` lỗi được `M2` sửa đúng) và `25` mẫu `v1_deception` phi-OpSpam (bao phủ **100% — `21/21` lỗi còn lại của `H2-M2`** trên `doctor`/`restaurant`/`employee-hotel` + `4` ca `M0` lỗi được `M2` sửa đúng):

| Nhóm nguyên nhân (`root_cause`) | Số ca (`/50`) | `v1_opspam` / `v1_deception` | Ví dụ `review_id` thực tế & Nhận định từ đọc trực tiếp văn bản |
|---|---:|---:|---|
| **`FN_Expert_Insider_Fake`** *(chuyên gia/nhân viên khách sạn viết giả — Li 2014)* | **11** | 0 / 11 | `S1b_0959`, `S1b_0985`, `S1b_0966`, `S1b_0036`, `S1b_0956` — Biết chính xác tên nhà hàng nội bộ (`Herons`), hạng phòng (`Courtyard/Deluxe`), phí `$50 late departure`, `20% service charge`, đóng vai khách quen (`my 100th stay`) |
| **`Fixed_by_H2_Gated_Fusion`** *(ca `M0` sai được `H2-M1/M2` sửa đúng)* | **6** | 2 / 4 | `S1_pos_d_james_9` (`M0 0.284 → M2 0.553`), `S1_pos_t_james_8` (`M0 0.624 → M2 0.494`), `S1b_2015`, `S1b_2067`, `S1b_2733`, `S1b_2604` — Cho thấy nhánh PsyLing + hiệu chuẩn sửa được cả `FP` chéo miền lẫn `FN` ngắn/dài |
| **`FP_PR_Like_Authentic`** *(khách thật khen bóng bẩy kiểu văn PR)* | **5** | 5 / 0 | `S1_pos_t_sofitel_1`, `S1_pos_t_james_11`, `S1_pos_t_sofitel_19`, `S1_pos_t_james_2`, `S1_pos_t_james_3` — Văn chương hoa mỹ (*"restorative oasis"*, *"my new home"*), `0` chữ số |
| **`FP_Dramatic_Neg_Authentic`** *(khách thật phàn nàn kịch tính/câu hỏi tu từ)* | **5** | 5 / 0 | `S1_neg_t_hilton_10` (*"Are you kidding?"*), `S1_neg_t_sofitel_18` (bị móc ví tại quầy bar), `S1_neg_t_sofitel_15`, `S1_neg_t_monaco_16`, `S1_neg_t_sofitel_1` |
| **`FP_CrossDomain_Prose`** *(khách thật `doctor`/`restaurant` thiếu neo không gian)* | **5** | 0 / 5 | `S1b_1957` (`1sg=14.3`, `spa=0`), `S1b_1927` (`Dr. Forrest`), `S1b_2487` (`Purple Pig`), `S1b_2536` (giọng tạp chí ngôi 2), `S1b_2518` (`Frontera Grill`) |
| **`FN_Threshold_Boundary_H2`** *(ca giả bị tụt sát dưới ngưỡng `τ₂*`)* | **4** | 2 / 2 | `S1_pos_d_monaco_10` (`0.495`), `S1_neg_d_sofitel_9` (`0.289`), `S1b_2300` (`0.529`), `S1b_2171` (`0.502`) — `3/4` ca nằm ngay sát biên và bị `A6` chặn lại |
| **`FP_Short_NoAnchor_Authentic`** *(review thật ngắn thiếu neo định lượng)* | **3** | 3 / 0 | `S1_neg_t_james_18` (`65` từ), `S1_pos_t_monaco_5` (`49` từ, `sup=6.1`), `S1_pos_t_james_6` (`60` từ) |
| **`FN_Concrete_Spatial_Fake`** *(review giả cài chi tiết không gian & giá thực)* | **3** | 3 / 0 | `S1_neg_d_hilton_10` (`1/2 mile`, `king vs double`, `0` ngôi 1), `S1_neg_d_monaco_11` (`$46`, `last August`), `S1_pos_d_sofitel_1` (`LE BAR`, `Cafe des Architectes`) |
| **`FN_Measured_Narrative_Fake`** *(review giả tiết chế cảm xúc, kể đời thường)* | **3** | 3 / 0 | `S1_neg_d_monaco_14`, `S1_neg_d_monaco_2` (`1sg=0`), `S1_pos_d_monaco_9` (*"usually picks bad places-haha... Chicago pizza yummy!"*) |
| **`FN_CrossDomain_Natural_Fake`** *(review giả `doctor`/`restaurant` viết tự nhiên)* | **2** | 0 / 2 | `S1b_2392` (`43` từ hậu phẫu thẩm mỹ), `S1b_2722` (khen món `lobster bisque`, `$12`, tự chê `too sweet`) |
| **`FP_Source_Polarity_Noise`** *(nhiễu nhãn cực tính từ dữ liệu gốc)* | **1** | 1 / 0 | **`S1_neg_t_monaco_6`**: gắn `polarity=neg` trong nguồn Ott 2013 nhưng văn bản khen 100% (*"loved the location... definitely stay here again"*). Ngoài ra khi rà thêm `v1_deception`, phát hiện thêm `S1b_1499` (cùng lỗi nhãn `neg` nhưng nội dung khen) và `S1b_1625` (văn bản bị cắt cụt giữa câu `"...and the a"`). |
| **`FN_PsyLing_AllCaps_Bias`** *(định kiến chữ viết hoa ở nhánh PsyLing)* | **1** | 0 / 1 | **`S1b_2402`**: review giả miền bác sĩ viết **100% CHỮ HOA** (`upper_word_rate=100`); vì chữ hoa thường là tín hiệu người thật, nhánh PsyLing kéo `p` từ `0.958` (`M0`) xuống `0.557 < 0.605`! |
| **`FN_Long_Narrative_Truncation`** *(cắt cụt vượt `max_len=512`)* | **1** | 1 / 0 | **`S1_neg_d_james_1`** (`2.922` ký tự / `564` từ): đoạn chi tiết giá mâu thuẫn (`$240`, `$80`, `$20`) nằm ở cuối bài bị cắt bởi `max_len=512`. |

![Hồ sơ 4 góc, 50 mẫu sai thủ công và Vùng xám A6](id45_t2_llm_outputs/t45_llm_outcome_and_causes.png)

---

## 4. Giải thích mô hình: Permutation Importance + Nhiễu đối chứng (`H2-M2`) & Integrated Gradients (`DeBERTa-v3`)

### 4.1 Permutation Importance kèm 2 cột nhiễu ngẫu nhiên đối chứng (`C7 §7.10a, §4.7, §5.6`)

Chi tiết đầy đủ 90 dòng nằm tại `id45_t2_llm_outputs/t45_llm_perm_importance.csv` (huấn luyện mô hình thay thế `HistGradientBoostingRegressor` đánh giá **5-fold OOF**, xáo trộn **20 lần/fold**, `seed=317`, gắn kèm 2 cột nhiễu độc lập `noise_uniform_ctrl ~ U(0,1)` và `noise_normal_ctrl ~ N(0,1)`):

| Benchmark (`val`) | Biến mục tiêu giải thích | Chất lượng OOF (`R²` / `Spearman ρ`) | Top 4 đặc trưng thật (`perm_r2_drop`, `Spearman ρ`) | Hai cột nhiễu đối chứng (`perm_r2_drop`) |
|---|---|---:|---|---|
| **`v1_opspam`** | **Cổng `g` (`gate_m2`)** | **`0.8011` / `0.8990`** | `rate_extraneous` (`+0.3820`, `ρ=-0.584`), `rate_contrast` (`+0.3012`, `ρ=+0.554`), `punct_excl_q_rate` (`+0.1500`, `ρ=-0.305`), `rate_3rd_pr` (`+0.0989`, `ρ=+0.378`) | `noise_normal_ctrl = -0.0003`, `noise_uniform_ctrl = -0.0004` (**`≈ 0`**) |
| **`v1_deception`** | **Cổng `g` (`gate_m2`)** | **`0.7322` / `0.8628`** | **`rate_1st_sg`** (`+0.6007`, `ρ=-0.581`), **`rate_digits`** (`+0.1775`, `ρ=+0.443`), `log_avg_sent_len` (`+0.1573`, `ρ=+0.397`), `rate_contrast` (`+0.1364`, `ρ=+0.391`) | `noise_uniform_ctrl = +0.0004`, `noise_normal_ctrl = -0.0011` (**`≈ 0`**) |
| `v1_opspam` | Xác suất `p_m2_cal` | `0.2652` / `0.5662` | **`rate_digits`** (`+0.1921`, `ρ=-0.453`), `rate_spatial` (`+0.0754`, `ρ=-0.351`), `rate_1st_sg` (`+0.0577`, `ρ=+0.367`), `rate_superlative` (`+0.0430`, `ρ=+0.181`) | `noise_uniform_ctrl = -0.0002`, `noise_normal_ctrl = -0.0061` (**`≈ 0`**) |
| `v1_deception` | Xác suất `p_m2_cal` | `0.3044` / `0.5699` | **`rate_digits`** (`+0.2567`, `ρ=-0.434`), `rate_1st_sg` (`+0.0917`, `ρ=+0.305`), `rate_1st_pl` (`+0.0560`, `ρ=-0.215`), `rate_spatial` (`+0.0418`, `ρ=-0.165`) | `noise_normal_ctrl = +0.0017`, `noise_uniform_ctrl = -0.0040` (**`≈ 0`**) |

- **Kiểm định chất lượng giải thích (`C7 §7.10a`):** Trên cả 4 bài toán phân tích, 2 cột nhiễu ngẫu nhiên đều đạt độ suy giảm `R² ≈ 0` (`|drop| <= 0.0061`, riêng với cổng `g` chỉ `<= 0.0011` — nhỏ hơn **`350×–550×`** so với đặc trưng thật đứng đầu), khẳng định thứ hạng giải thích là tín hiệu thực chứ không phải nhiễu mô hình.
- **Giải mã cơ chế cổng `g` của Hướng 2:** Cổng `g` không hoạt động ngẫu nhiên — `73.2%–80.1%` phương sai OOF của `g` được giải thích trực tiếp bởi các tín hiệu tâm lý-ngôn ngữ: khi review giàu ngôi 1 số ít (`rate_1st_sg`), ngữ cảnh ngoài lề (`rate_extraneous`) hoặc dấu `!/?` (`punct_excl_q_rate`), cổng `g` **giảm xuống** (tăng trọng số `1 - g` cho nhánh tâm lý); ngược lại khi văn bản có con số cụ thể (`rate_digits`), từ tương phản (`rate_contrast`) và câu dài mạch lạc (`log_avg_sent_len`), cổng `g` **tăng lên** (tin vào ngữ nghĩa LLM).
- **Đồng thuận xuyên kiến trúc với Khánh (`PP #2a/#2b`):** `rate_digits` (kéo về `That`), `rate_1st_sg` (kéo về `Gia`) và `rate_spatial` (kéo về `That`) đều nằm Top-3 chi phối `p_m2_cal` của `Qwen2.5-3B` — khớp hoàn toàn với Native TreeSHAP LightGBM và trọng số tuyến tính LinearSVC của Khánh cũng như lý thuyết gốc Ott et al. (2011).
- *Lưu ý chuẩn `C7 §4.7 & §5.6`:* Permutation Importance đo mức độ phụ thuộc của mô hình vào từng đặc trưng khi xáo trộn, **không chứng minh quan hệ nhân quả** (và chịu ảnh hưởng tương quan cộng tuyến giữa các đặc trưng tần suất văn bản).

### 4.2 Giải thích cục bộ mức từ: Integrated Gradients (20 điểm Gauss-Legendre) & Word Occlusion trên `DeBERTa-v3-base`

Chạy trực tiếp trên 2 checkpoint thật khóa SHA-256 ở Task 40 (`best_t2_deberta_v3_Hai_20261208_task40_v1opspam_seed2028.pt` SHA `81e3268a...` & `best_t2_deberta_v3_Hai_20261208_task40_v1deception_seed2030.pt` SHA `4fda7e54...`) cho **10 mẫu `val` tiêu biểu** (`id45_t2_llm_outputs/t45_llm_local_explanations.json`, `10/10` mẫu khớp dấu `ig_sum` vs `delta_logit`):

| `review_id` (`Benchmark`) | Vai trò / Nhãn | `p_DeB` / `p_M0` / `p_M2` | Từ đẩy mạnh về **`Gia`** (`IG > 0`) | Từ đẩy mạnh về **`That`** (`IG < 0`) | Kiểm chứng Occlusion (`Δp` khi bỏ từ) & Diễn giải |
|---|---|---|---|---|---|
| `S1_neg_d_hilton_10` (`OpSpam`) | `FN` cả 4 (`Gia`) | `0.118 / 0.001 / 0.023` | `exorbitant (+0.353)`, `feature (+0.111)` | **`parking/valet (-0.518)`**, `Hotel (-0.174)`, `double- (-0.160)`, `king-sized (-0.158)` | Chi tiết thực tế về bãi đỗ xe & cỡ giường áp đảo từ chê `exorbitant`, kéo toàn bộ dự đoán về `That` |
| `S1_pos_t_sofitel_1` (`OpSpam`) | `FP` cả 4 (`That`) | `0.893 / 0.973 / 0.910` | **`Chicago... (+0.288)`**, `Tower. (+0.204)`, `clean. (+0.189)` | `best (-0.035)`, `trade (-0.034)` | Văn phong PR lặp tên thương hiệu đầy đủ (*Sofitel Chicago Water Tower*) + kết lửng `Chicago...` gây tố oan |
| `S1_neg_t_monaco_6` (`OpSpam`) | Nhiễu nhãn `neg` (`That`) | `0.843 / 0.992 / 0.861` | `amenities (+0.097)`, `hotel. (+0.085)` | `room! (-0.093)`, `again. (-0.080)` | Bỏ `amenities` làm `p` giảm `0.011`; văn bản khen hoàn chỉnh dù nhãn gốc là `neg` |
| `S1_pos_d_james_9` (`OpSpam`) | `M0/DeB FN` → `M2 TP` (`Gia`) | `0.293 / 0.284 / 0.553` | `hotel (+0.355)`, `hotel! (+0.219)` | **`Museum (-0.402)`**, `done. (-0.354)` | DeBERTa bị từ địa danh cụ thể `Museum` lừa sang `That` (bỏ `hotel` giảm `p` `0.055`); `H2-M1/M2` cứu nhờ `punct_excl_q_rate=6.1` |
| `S1b_2402` (`Deception`) | `Doctor` ALL-CAPS (`Gia`) | `0.929 / 0.958 / 0.557` | **`QUESTIONS. (+0.807)`**, **`DR.JABLONSKI! (+0.650)`**, **`DR.JABLONSKI (+0.622)`** | `HE (-0.270)`, `WOULD (-0.127)` | Bỏ `DR.JABLONSKI` làm `p` tụt ngay **`-0.1416`**! Chứng minh DeBERTa/M0 bắt trúng spam lặp tên bác sĩ, còn `M2` bị thiên lệch `upper_word_rate=100` |
| `S1b_1957` (`Deception`) | `Doctor FP` cả 4 (`That`) | `0.959 / 0.991 / 0.874` | `happy. (+0.360)`, `honesty. (+0.346)`, `friends. (+0.341)` | `doctor (-0.197)`, `but (-0.162)` | Lời cảm ơn chân thành của bệnh nhân phẫu thuật bị đánh đồng với ngôn ngữ PR vì thiếu neo không gian/số |
| `S1b_0959` (`Deception`) | `Employee FN` cả 4 (`Gia`) | `0.029 / 0.000 / 0.046` | `time. (+0.353)`, `week (+0.135)`, `I (+0.121)` | `(every (-0.185)`, `it's (-0.128)`, `like, (-0.127)` | Nhân viên đóng vai khách quen dùng giọng nói tự nhiên & chi tiết nội bộ đánh lừa tuyệt đối cả 4 mô hình |
| `S1b_2487` (`Deception`) | `Restaurant FP` cả 4 (`That`) | `0.943 / 0.995 / 0.949` | **`ever. (+0.633)`**, `After (+0.538)`, `faith. (+0.461)` | `Chicago (-0.311)`, `car (-0.235)` | Câu khen tột bậc (*"best food ever... leap of faith"*) áp đảo chi tiết thật (`Chicago`, `rent a car`) |

![Permutation Importance + Nhiễu đối chứng và DeBERTa-v3 Integrated Gradients](id45_t2_llm_outputs/t45_llm_explainability_ig_perm.png)

- **Giới hạn giải thích cục bộ (`C7 §8` — ghi nhận trung thực):** Integrated Gradients và Leave-One-Word-Out Occlusion chỉ đo độ nhạy cục bộ của riêng checkpoint `DeBERTa-v3-base` quanh từng văn bản và chịu ảnh hưởng lựa chọn baseline `[MASK]` (khi logit chuyển dốc mạnh trên văn bản ngắn/chữ hoa, sai số tích phân rời rạc vẫn xuất hiện). Đối với `Qwen2.5-3B` (3 tỷ tham số lượng tử hóa 4-bit), phương án CPU cục bộ giải thích ở tầng cơ chế thông qua **phân bố cổng `g`**, **Permutation Importance kèm nhiễu đối chứng** và **hồ sơ 4 góc `TP/FN/FP/TN`** thay vì tính gradient ngược trực tiếp.

---

## 5. Khuyến nghị hành động cụ thể (`C7 §7.10d`, `C10 §7.7`)

1. **Vận hành kết hợp `H2-M2 (Cal + τ₂*)` với hàng đợi vùng xám `A6` (`margin = 0.10`):** Không cần chỉnh lại trọng số, chỉ riêng vùng xám `±0.10` quanh `τ₂*` đã giữ `6.27%` lô (`v1_opspam`) / `4.77%` (`v1_deception`) — chặn **`39.13%` / `31.25%`** tổng số lỗi và kéo `Auto FPR` xuống **`4.70%` / `8.33%`** (đều an toàn dưới trần `KPI-03 <= 10%`). Khi sang miền mới (`doctor`/`restaurant`), nâng nhẹ `margin = 0.15` (`13.09%` lô) chặn được đúng **`50.00%` lỗi**.
2. **Xử lý thiên lệch `upper_word_rate` (từ phát hiện `S1b_2402`):** Cần chuẩn hóa hoặc kẹp trần (`winsorize` ở ngưỡng phân vị 99% hoặc phân tách *nhấn mạnh một vài từ hoa* vs *viết hoa 100% toàn bài*) trong bộ 12 đặc trưng tâm lý-ngôn ngữ cho phiên bản Hướng 2 tiếp theo, tránh để review giả viết hoa toàn bộ đánh lừa nhánh PsyLing.
3. **Bổ sung dữ liệu & tín hiệu ngoài văn bản cho điểm mù `writer_type = employee` (`19.64%` FN):** Khi người viết giả là nhân viên nội bộ có tri thức nghiệp vụ thực tế, chỉ dựa vào văn bản đơn lẻ đạt trần nhận diện rõ rệt. Trong thực tế vận hành doanh nghiệp, cần kết hợp thêm tín hiệu hành vi/tài khoản (tần suất đăng theo cụm thời gian, lịch sử đặt phòng đã xác thực — vốn đã được chỉ ra trong kiến trúc BI/CLDL).
4. **Rà soát làm sạch nhiễu nhãn nguồn & cắt cụt văn bản:** Ghi nhận rõ trong hạn chế dữ liệu các mẫu nhiễu cực tính gốc (`S1_neg_t_monaco_6`, `S1b_1499`) và mẫu bị cắt cụt (`S1b_1625`), đồng thời xem xét chiến lược cắt đầu-cuối (`head+tail 256+256 token`) thay vì chỉ giữ `512` token đầu để không bỏ sót chi tiết mâu thuẫn ở cuối các bài rất dài (`S1_neg_d_james_1`).
