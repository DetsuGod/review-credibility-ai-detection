# Báo cáo Task [45 — Phần Khánh] Phân tích lỗi trên `val` & Giải thích mô hình (Tầng 2 ML/DL `v1`)

> **Ngày cập nhật:** 08/12/2026 | **Người phụ trách:** Khánh (Tầng 2 ML/DL; bổ sung vào khung chung `b7_danh_gia/` cùng Lâm & Hải) | **Dữ liệu:** Chỉ đọc tập `val` đã khóa SHA-256 (`v1_opspam` S1 `N=319`, `v1_deception` `N=566`; **tuyệt đối không mở `test.parquet`**) · **Kịch bản:** `text_only` (`PP #2a`, `PP #6` 5-seed Task 39 & `PP #2b` Task 32)

---

## 1. Ma trận nhầm lẫn & Giao thoa mô hình trên `val`

### 1.1 Tổng hợp hiệu năng & Ma trận nhầm lẫn Tầng 2 ML/DL (`Gia` vs `That`)

| Benchmark (`val`) | Mô hình Tầng 2 (`text_only`) | `TP` (`Gia→Gia`) | `FP` (tố oan `That→Gia`) | `FN` (bỏ sót `Gia→That`) | `TN` (`That→That`) | `Macro-F1` | `Recall Giả` | `FPR tố oan` | `ROC-AUC` | `ECE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v1_opspam`** (`N=319`) | **`PP #2a Hybrid CalibSVC` (5-seed Ens)** | **148** | 30 | 12 | **129** | **`0.8679`** | **`92.50%`** | `18.87%` | **`0.9232`** | **`0.0685`** |
| `v1_opspam` (`N=319`) | `PP #6 Inductive Attr-Attn` (5-seed Ens) | 130 | **27** | 30 | **132** | `0.8213` | `81.25%` | **`16.98%`** | `0.9152` | `0.0856` |
| `v1_opspam` (`N=319`) | `PP #2b Hybrid LightGBM` (Task 32 tuned) | 136 | 35 | 24 | 124 | `0.8148` | `85.00%` | `22.01%` | `0.8967` | `0.0721` |
| **`v1_deception`** (`N=566`) | **`PP #2a Hybrid CalibSVC` (5-seed Ens)** | **293** | 57 | 34 | **182** | **`0.8328`** | **`89.60%`** | `23.85%` | **`0.9070`** | `0.0581` |
| `v1_deception` (`N=566`) | `PP #6 Inductive Attr-Attn` (5-seed Ens) | 259 | **50** | 68 | **189** | `0.7883` | `79.20%` | **`20.92%`** | `0.8836` | **`0.0542`** |
| `v1_deception` (`N=566`) | `PP #2b Hybrid LightGBM` (Task 32 tuned) | 280 | 61 | 47 | 178 | `0.8028` | `85.63%` | `25.52%` | `0.8889` | `0.0881` |

### 1.2 Tính bổ trợ giữa `PP #2a` và `PP #6` (`id45_t2_outputs/t45_t2_model_agreement.csv`)

- **`v1_opspam` (`N=319`):** Cả 2 cùng đúng `252` ca (`79.00%`), cùng sai `32` ca (`10.03%`), riêng `#2a` đúng `25` ca, **riêng `#6` cứu đúng thêm `10` ca** (`#2a` sai) → trần hợp nhất đạt **`89.97%`**.
- **`v1_deception` (`N=566`):** Cả 2 cùng đúng `419` ca (`74.03%`), cùng sai `62` ca (`10.95%`), riêng `#2a` đúng `56` ca, **riêng `#6` cứu đúng thêm `29` ca** → trần hợp nhất đạt **`89.05%`**.
- **Nhận xét:** Dù `PP #2a` vượt trội về `Recall Giả` và `Macro-F1`, **`PP #6 Inductive Attr-Attn` có tỷ lệ tố oan (`FPR`) thấp hơn `#2a` trên cả hai bộ** (`16.98% vs 18.87%` trên OpSpam; `20.92% vs 23.85%` trên Deception, đặc biệt `restaurant FPR = 5.00%`).

---

## 2. Phân rã lỗi theo `polarity`, khách sạn (`entity`), `domain`, độ dài & vùng xám `A6`

### 2.1 Theo cực tính (`polarity`) & `polarity × độ dài` (`id45_t2_outputs/t45_t2_slice_breakdowns.csv`)

> Ngưỡng cắt độ dài (`char_len`) tính **chỉ trên tập `train`**: `v1_opspam` (`ngan <= 558.0`, `trung_binh <= 885.7`, `dai > 885.7`); `v1_deception` (`ngan <= 479.0`, `trung_binh <= 772.7`, `dai > 772.7`).

| Benchmark | Mô hình | `polarity = neg` (`Error / FPR / Recall`) | `polarity = pos` (`Error / FPR / Recall`) | Ô nặng nhất (`polarity × len_bin`) |
|---|---|---|---|---|
| `v1_opspam` | `PP #2a (5-seed)` | `15.09%` / `24.05%` / `93.75%` | `11.25%` / `13.75%` / `91.25%` | `neg|ngan` (`16.67%` sai, `FPR 22.22%`); `neg|trung_binh` (`FPR 29.03%`); `pos|ngan` (`FPR 27.27%`) |
| `v1_opspam` | `PP #6 (5-seed)` | `17.61%` / `21.52%` / `86.25%` | `18.12%` / `12.50%` / `76.25%` | `pos|ngan` (`23.29%` sai, Recall `75.00%`); `neg|ngan` (`19.44%` sai) |
| `v1_deception` | `PP #2a (5-seed)` | `19.15%` / **`29.11%`** / `88.07%` | `14.55%` / `21.25%` / `90.37%` | **`neg|ngan` (`36.36%` sai, `FPR 50.00%`, Recall `70.00%`)**; `pos|ngan` (`FPR 34.48%`) |
| `v1_deception` | `PP #6 (5-seed)` | `25.00%` / **`29.11%`** / `77.98%` | `18.78%` / `16.88%` / `79.82%` | `neg|trung_binh` (`32.14%` sai, `FPR 34.78%`); `pos|ngan` (`28.40%` sai) |

- **Khớp chẩn đoán với Hải (`Task 40, M0 Qwen2.5-3B`):** Review **tiêu cực & ngắn (`neg|ngan`)** và **tích cực ngắn (`pos|ngan`)** là hai nút thắt phổ quát của toàn bộ Tầng 2 trên cả ML cổ điển (`PP #2a`), DL nhánh chú ý (`PP #6`) và LLM (`Qwen2.5-3B`), do câu ngắn thiếu ngữ cảnh không gian/chi tiết để phân biệt với văn mẫu PR hoặc phàn nàn ngắn của khách thật.

### 2.2 Theo khách sạn (`entity` trên `v1_opspam S1`) & lĩnh vực (`domain` trên `v1_deception`)

| Lát cắt | `N` | `PP #2a` (`Error / FPR / Recall / F1`) | `PP #6` (`Error / FPR / Recall / F1`) | Ghi chú lát cắt |
|---|---:|---|---|---|
| OpSpam `hilton` | 80 | `10.00%` / `17.50%` / `97.50%` / `0.8994` | `20.00%` / `15.00%` / `75.00%` / `0.7995` | `#2a` Recall rất cao (`97.5%`), `#6` bỏ sót 10 ca giả |
| OpSpam `james` | 80 | `11.25%` / `17.50%` / `95.00%` / `0.8871` | `16.25%` / `25.00%` / `92.50%` / `0.8362` | Khách kể trải nghiệm gia đình dễ gây `FP` cho cả 2 |
| OpSpam `monaco` | 79 | `8.86%` / `12.82%` / `95.00%` / `0.9112` | `10.13%` / **`7.69%`** / `87.50%` / `0.8987` | Dễ nhất cả 2 tầng; `#6` đạt `FPR <= 10%` |
| OpSpam `sofitel` | 80 | **`22.50%` / `27.50%`** / `82.50%` / `0.7744` | **`25.00%` / `20.00%`** / `70.00%` / `0.7494` | **Nút thắt nặng nhất** trên `v1_opspam` (`val ott_fold=1`) |
| Deception `hotel` | 375 | `17.87%` / `25.16%` / `87.50%` / `0.8149` | `23.47%` / `23.27%` / `76.39%` / `0.7622` | Miền có cả `pos` + `neg`; `hotel|neg` là nguồn `FP` lớn |
| Deception `doctor` | 111 | `13.51%` / **`27.50%`** / `94.37%` / `0.8469` | `19.82%` / **`27.50%`** / `84.51%` / `0.7850` | Chỉ có `pos`, lệch miền nặng về `FP` (`11/40` khách thật) |
| Deception `restaurant` | 80 | `11.25%` / `15.00%` / `92.50%` / `0.8873` | **`10.00%` / `5.00%`** / `85.00%` / `0.8997` | `PP #6` vượt `#2a` (`FPR 5.00% <= 10%`), Macro-F1 `0.8997` |

### 2.3 Tác động của hàng đợi vùng xám (`A6`: `|p_Gia - 0.5| <= margin`) (`id45_t2_outputs/t45_t2_greyzone_impact.csv`)

- Trên **`v1_opspam` (`PP #2a`)**:
  - Không vùng xám (`margin=0`): `Auto FPR = 18.87%`, `Macro-F1 = 0.8679` (`42` lỗi).
  - Bật **`margin=0.10`**: đưa `8.15%` lô (`26/319`) vào hàng đợi, giữ lại `19.05%` ca sai → `Auto FPR` giảm còn **`16.67%`**, `Auto Macro-F1 = 0.8835` (`margin=0.15`: queue `11.91%`, giữ `26.19%` lỗi, `FPR = 15.83%`, `Macro-F1 = 0.8893`).
- Trên **`v1_deception` (`PP #2a`)**:
  - Không vùng xám (`margin=0`): `Auto FPR = 23.85%`, `Macro-F1 = 0.8328` (`91` lỗi).
  - Bật **`margin=0.10`**: queue `12.90%` (`73/566`), giữ `28.57%` (`26/91`) lỗi → `Auto FPR = 19.70%`, `Macro-F1 = 0.8612`.
  - Bật **`margin=0.15`** (vẫn dưới trần `KPI-04 <= 20%`): queue `19.61%` (`111/566`), chặn đúng **`46.15%` (`42/91`) toàn bộ lỗi** → `Auto FPR` giảm mạnh từ **`23.85% -> 15.43%`**, `Auto Macro-F1` tăng vọt lên **`0.8856`**.

![Ma trận nhầm lẫn và Phân rã lỗi Tầng 2 ML/DL](id45_t2_outputs/t45_t2_confusion_and_slices.png)

---

## 3. Phân nhóm nguyên nhân trên **50 mẫu dự đoán sai T2 ML/DL** (`25 v1_opspam + 25 v1_deception`)

Chi tiết đầy đủ nằm tại `id45_t2_outputs/t45_t2_50_misclassified_samples.csv` (gồm cả `y_pred_pp2a`, `y_pred_pp6`, `w_lex`, `w_psy`, các chỉ số `PsyLing/SpLite` và LIME 12 mẫu tiêu biểu):

| Nhóm nguyên nhân (`root_cause`) | Số ca (`/50`) | Phân bố OpSpam / Deception | Ví dụ `review_id` thực tế trên `val` |
|---|---:|---:|---|
| `T2_FP_Affective_Prose` *(khách thật kể cảm xúc chung giống văn PR)* | **10** | 5 / 5 | `S1_pos_t_james_2`, `S1_neg_t_sofitel_7`, `S1b_1524` |
| `PP6_Solo_FN_AttrAttn` *(riêng `#6` bỏ sót `Gia→That` trong khi `#2a` đúng)* | **9** | 5 / 4 | `S1_pos_d_sofitel_6`, `S1_pos_d_monaco_18`, `S1b_1204` |
| `T2_FN_Measured_Narrative` *(review giả viết tiết chế/trung tính)* | **6** | 5 / 1 | `S1_pos_d_sofitel_18`, `S1_neg_d_monaco_3`, `S1b_1053` |
| `T2_FN_Mimic_1sg_Temporal` *(review giả cài ngôi 1 + mốc thời gian)* | **6** | 2 / 4 | `S1_pos_d_james_1`, `S1_neg_d_sofitel_9`, `S1b_0959` |
| `T2_FP_Superlative_Excl` *(khách thật khen mạnh / chấm than nhiều)* | **5** | 4 / 1 | `S1_pos_t_james_13`, `S1_pos_t_monaco_5`, `S1b_1499` |
| `T2_FP_Short_NoAnchor` *(review thật ngắn thiếu neo không/thời gian)* | **5** | 3 / 2 | `S1_pos_t_monaco_7`, `S1_neg_t_sofitel_6`, `S1b_1503` |
| `T2_FP_Domain_Grey` *(lệch miền bác sĩ/nhà hàng & vùng xám)* | **3** | 0 / 3 | `S1b_2002`, `S1b_2536`, `S1b_1903` |
| `T2_FN_Domain_Neutral` *(giả ở miền bác sĩ/nhà hàng viết tự nhiên)* | **3** | 0 / 3 | `S1b_2392`, `S1b_2645`, `S1b_2248` |
| `T2_FN_Grey_Boundary` *(ca giả sát biên `0.40–0.50`)* | **1** | 1 / 0 | `S1_pos_d_james_9` |
| `T2_FP_Domain_Shift` *(khách thật miền `doctor` dùng từ khen tổng quát)* | **1** | 0 / 1 | `S1b_2009` |
| `PP6_Solo_FP_AttrAttn` *(riêng `#6` tố oan `That→Gia` trong khi `#2a` đúng)* | **1** | 0 / 1 | `S1b_1671` |

---

## 4. Giải thích mô hình: TreeSHAP (`PP #2b`), Trọng số SVC (`PP #2a`), Attention (`PP #6`) & LIME

### 4.1 Native TreeSHAP & Permutation Importance (`PP #2b Hybrid LightGBM`, 118 đặc trưng/bộ)

- Chi tiết đầy đủ 236 dòng nằm tại `id45_t2_outputs/t45_t2_lgbm_shap_and_perm.csv`.
- **Trục `TFIDF_SVD` dẫn đầu:** Trên `v1_opspam` là `svd_word_3` (`mean|SHAP| = 1.3969`, `perm_drop = +0.1115`), `svd_word_7` (`0.6307`), `svd_char_2` (`0.4920`); trên `v1_deception` là `svd_word_7` (`1.3416`, `perm_drop = +0.0535`) và `svd_word_6` (`0.7234`).
- **Top đặc trưng Tâm lý – Ngôn ngữ (`PsyLing_SpLite`):**

| Đặc trưng `PsyLing_SpLite` | `v1_opspam` `mean(\|SHAP\|)` | Hướng `Gia` (`mean SHAP`) | `v1_deception` `mean(\|SHAP\|)` | `Deception` `perm_drop` | Vai trò giải thích lỗi T2 |
|---|---:|---:|---:|---:|---|
| `psy_pron_1pl_ratio` | **`0.3445`** | `+0.0348` | `0.3764` | `-0.0014` | Phản ánh tường thuật nhóm (`we/our`), kéo phân biệt theo ngữ cảnh |
| `spl_digit_ratio` | **`0.2737`** | `+0.0084` | **`0.5645`** | **`+0.0108`** | Khách thật nêu số cụ thể (`$40`, `5 nights`) ít bị ngờ Giả |
| `psy_pron_1sg_ratio` | `0.1281` | `+0.0120` | **`0.5728`** | **`+0.0145`** | Ngôi 1 số ít (`I/my`) là tín hiệu kéo mạnh về `Gia` (trùng Ott 2011) |
| `spl_all_caps_word_ratio` | `0.1676` | `+0.0138` | `0.2568` | `+0.0092` | Chữ viết hoa nhấn mạnh đặc trưng văn nói của người thật |
| `psy_spatial_ratio` | `0.1521` | `-0.0216` | `0.0394` | `-0.0007` | Mô tả vị trí/không gian (`floor, walk, near`) kéo mạnh về **`That`** |
| `psy_temporal_real_ratio` | `0.1402` | `-0.0033` | `0.1040` | `-0.0021` | Mốc thời gian thực kéo về `That`, nhưng bị review giả bắt chước (`FN`) |

![TreeSHAP và Permutation Importance PP #2b LightGBM](id45_t2_outputs/t45_t2_lgbm_treeshap_summary.png)

### 4.2 Trọng số tuyến tính nguyên thuỷ (`PP #2a CalibLinearSVC` — `t45_t2_svc_linear_weights.csv`)

- **Nhất quán giữa `v1_opspam` và `v1_deception`:**
  - Kéo mạnh về **`That`** (khách thật): `spl_digit_ratio` (`-0.7166` OpSpam / `-1.8732` Deception), `spl_all_caps_word_ratio` (`-0.3302` / `-1.1745`), `psy_temporal_real_ratio` (`-0.2114` / `-0.5471`), `psy_exclusive_ratio` (`-0.1393` / `-0.5195`), cùng các n-gram neo không gian/giá (`word__location`, `word__floor`, `word__rate`, `word__booked`, `char__...`, `char__ - `).
  - Kéo mạnh về **`Gia`** (người viết giả): `psy_pron_1sg_ratio` (`+0.6026` / `+1.6330`), `psy_superlative_ratio` (`+0.2559` / `+0.4266`), `spl_excl_ratio` (`+0.0828` / `+0.2588`), cùng cụm `word__my`, `word__my stay`, `word__luxury`, `word__hotel chicago`, `word__seemed`.
  - Lệch miền `doctor`/`restaurant`: ở `v1_deception`, các n-gram `word__he is` (`-0.4549`), `word__him` (`-0.5601`), `word__tasty` (`-0.4062`) giữ vai trò neo của review thật nhưng khi gặp khách khen chung kiểu `"completely professional, detailed, answered my questions"` (`S1b_2002`, `S1b_2009`), thiếu từ khóa không gian khách sạn khiến `#2a` đẩy nhầm lên `Gia`.

### 4.3 Cơ chế chú ý nhánh của mạng DL quy nạp (`PP #6 Inductive Attr-Attn` — `t45_t2_attr_attention_summary.csv`)

- Trên `v1_opspam`, trọng số Attention trung bình là `w_lex = 79.17%`, `w_psy = 20.83%`; trên `v1_deception`, là `79.68% / 20.32%`.
- **Thích ứng theo độ dài & lĩnh vực:** Khi review thuộc nhóm **ngắn (`ngan`)**, mạng DL tự dồn trọng số nhiều hơn sang nhánh tâm lý `w_psy` (`v1_opspam`: **`22.09%`** ở `ngan` vs `19.26%` ở `trung_binh`; `v1_deception`: **`21.83%`** ở `ngan` vs `18.97%` ở `dai`). Theo lĩnh vực, `restaurant` nhận `w_psy` cao nhất (**`22.79%`**) giúp `FPR` giảm còn `5.00%`.

![Attention Fusion PP #6 và 50 mẫu sai T2](id45_t2_outputs/t45_t2_attr_attention_and_causes.png)

### 4.4 Ví dụ giải thích cục bộ trích trực tiếp từ `val` (`id45_t2_outputs/t45_t2_local_explanations.json`)

1. **`FP` tố oan ở cả `#2a`, `#6` và `#2b` (`S1_pos_t_james_2`, OpSpam `That`, `p_2a = 0.9556`, `p_6 = 0.9912`):** *"My husband and I wanted to spend the weekend in Chicago to celebrate our anniversary..."* — LIME chỉ ra cả `#2a` lẫn `#6` bị các token dẫn chuyện cá nhân đẩy lên `Gia` (`husband +0.0494`, `chicago +0.0476`, `wanted +0.0365`, `my +0.0254` trên `#2a`; `weekend +0.0144`, `anniversary +0.0108` trên `#6`).
2. **`FN` bỏ sót review Giả viết trung tính (`S1_pos_d_sofitel_18`, OpSpam `Gia`, `p_2a = 0.3349`, `p_6 = 0.0764`):** *"Sofitel Chicago Water Tower is a four star hotel that is minutes aways from the Magnificent mile, Navy Peir..."* — Người viết giả liệt kê địa danh thực tế (`michigan -0.0692`, `boutiques -0.0746`, `lake -0.0699` theo LIME `#2a`; `tower -0.0504`, `water -0.0387` theo LIME `#6`) với ngôi 1 bằng `0` (`psy_pron_1sg_ratio = 0.0`), đánh lừa cả hai mô hình.
3. **`FN` giả lập ngôi 1 + hồi ức trên `v1_deception` (`S1b_0959`, Deception `Gia`, `p_2a = 0.2947`, `p_6 = 0.2814`):** *"I stay on a regular basis. At least one week every other month. Every time I check in I get asked..."* — LIME ghi nhận `i` vẫn đẩy lên `Gia` (`+0.1557` / `+0.1890`), nhưng câu hội thoại thực tế kèm chu kỳ thời gian (`us -0.1753`, `week -0.0484`, `regular -0.0361`) kéo điểm tụt sâu dưới ngưỡng `0.50`.
4. **Native TreeSHAP `PP #2b` trên `S1b_0562` (`v1_deception` `That`, `p_pp2b = 0.9960`):** Việc thiếu hoàn toàn chữ số cụ thể (`spl_digit_ratio` chuẩn hóa `-0.5773` → `SHAP +0.4650`) và `psy_pron_1pl_ratio` thấp (`-0.74` → `SHAP +0.5032`) cộng hưởng với `svd_word_6` (`+1.4778`) đẩy mô hình chắc chắn kết luận nhầm là `Gia`.

---

## 5. Kiến nghị cho Hướng 2 (`H2`) & Demo hàng đợi vùng xám (`A6`)

1. **Vận hành Demo (`A6`):** Nên bật vùng xám `±0.10` đến `±0.15` cho Tầng 2 ML khi chưa dùng `Qwen2.5-3B` — chỉ tốn `8%–19.6%` lưu lượng duyệt tay nhưng chặn tới `19%–46%` lỗi, kéo `Auto FPR` trên `v1_deception` từ `23.85%` xuống `15.43%`.
2. **Thiết kế Hướng 2 (`M1/M2`) & Kết hợp đa nhánh:** Trọng tâm cải thiện nằm ở ô **`neg|ngan`** (`FPR 50%` trên `v1_deception`) và **lệch miền `doctor`** (`FPR 27.5%`). Nên thử kết hợp `Qwen2.5-3B` với đặc trưng neo số lượng/không gian (`spl_digit_ratio`, `psy_spatial_ratio`) và dùng cơ chế chú ý tương tác token-attribute thay cho nén SVD tuyến tính ở `PP #6` để tránh bỏ sót `FN` như 9 ca `PP6_Solo_FN_AttrAttn`.
