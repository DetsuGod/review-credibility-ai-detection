# Báo cáo Task [45 — Phần Lâm] Phân tích lỗi trên `val` & Giải thích mô hình (Tầng 1 & Pipeline `v1`)

> **Ngày cập nhật:** 08/12/2026 | **Người phụ trách:** Lâm (phần T1 & Pipeline `v1`; ghép cùng phần T2 của Khánh & Hải) | **Dữ liệu:** Chỉ đọc `val` (`v1_opspam` `N=6.376 / 3.343`, `v1_deception` `N=566`; **tuyệt đối không mở `test.parquet`**)

---

## 1. Ma trận nhầm lẫn trên `val` (`v1_opspam`)

### 1.1 Tầng 1 (`AI vs Nguoi`, `v1_opspam val` toàn bộ `N = 6.376`)

| Mô hình Tầng 1 | `TP` (AI→AI) | `FN` (AI sót) | `FP` (Người→AI) | `TN` (Người→Người) | `S1 FP` (OpSpam `N=319`) | `Deception FP` (`N=566`) |
|---|---:|---:|---:|---:|---:|---:|
| `T1_DeBERTa_CE_seed2026` | 2991 | 33 | 91 | 3261 | 1/319 | 2/566 |
| `T1_DeBERTa_CoCoDet_seed2030` | 3000 | 24 | 88 | 3264 | 6/319 | 8/566 |
| `T1_LightGBM_v1` | 2854 | 170 | 148 | 3204 | 1/319 | 2/566 |

### 1.2 Pipeline 2 tầng `T41_pipeline_v1_final` (`DeBERTa-CE seed_2026 + T2_HybridSVC`, `N = 3.343`)

| Nhãn thật \ Dự đoán | `Human_Authentic` | `Human_Fake` | `AI_Generated` | Tổng | Ghi chú |
|---|---:|---:|---:|---:|---|
| **`Human_Authentic`** | **133** | 26 | 0 | 159 | Tố oan `FPR = 16.35%` (chủ yếu T2) |
| **`Human_Fake`** | 20 | **139** | 1 | 160 | Recall Giả = `86.88%` |
| **`AI_Generated`** | 23 | 10 | **2991** | 3024 | Sót AI sang T2: `33/3024` |

---

## 2. Phân rã lỗi theo `polarity`, khách sạn (`entity`), độ dài & lĩnh vực (`v1_deception`)

### 2.1 Theo `polarity` (`Pipeline v1`, `N = 3.343`)
| Lát cắt `polarity` | `N` | Số lỗi | Tỷ lệ sai | `FPR tố oan` | `Recall_Giả` |
|---|---:|---:|---:|---:|---:|
| `S2_N/A` | 3024 | 33 | `1.09%` | `—` | `—` |
| `neg` | 159 | 26 | `16.35%` | `20.25%` | `87.50%` |
| `pos` | 160 | 21 | `13.12%` | `12.50%` | `86.25%` |

### 2.2 Theo khách sạn (`entity`, `OpSpam S1 val`, `N = 319`)
| Khách sạn (`entity`) | `N` | Số lỗi | `FPR tố oan` (`Auth→Fake/AI`) | `Recall_Giả` |
|---|---:|---:|---:|---:|
| `hilton` | 80 | 8 | `10.00%` (4) | `90.00%` |
| `james` | 80 | 11 | `15.00%` (6) | `87.50%` |
| `monaco` | 79 | 9 | `10.26%` (4) | `87.50%` |
| `sofitel` | 80 | 19 | `30.00%` (12) | `82.50%` |

### 2.3 Theo độ dài (`char_len` cắt trên S1 `train`: `ngan <= 558`, `trung_binh <= 885.67`, `dai > 885.67`)
| Nhóm độ dài | `N` | Số lỗi | Tỷ lệ sai | `FPR tố oan` | `Recall_Giả` |
|---|---:|---:|---:|---:|---:|
| `dai` | 342 | 15 | `4.39%` | `14.89%` | `82.22%` |
| `ngan` | 2615 | 51 | `1.95%` | `19.61%` | `86.21%` |
| `trung_binh` | 386 | 14 | `3.63%` | `14.75%` | `91.23%` |

- **Cảnh báo lệch miền `v1_deception` (T1 FPR theo lĩnh vực `CE seed 2026` vs `LightGBM v1`):** xem chi tiết ở `id45_outputs/t45_deception_t1_fpr_slices.csv` — `DeBERTa-CE` chỉ tố oan `2/566` (`0.35%`) ở `seed=2026` trên cả `hotel / restaurant / doctor`, xác nhận Tầng 1 khái quát chéo lĩnh vực rất vững.

![Ma trận nhầm lẫn & Phân rã lỗi Task 45](id45_outputs/t45_confusion_and_slices.png)

---

## 3. Phân nhóm nguyên nhân trên **50 mẫu dự đoán sai** (`id45_outputs/t45_50_misclassified_samples.csv`)

| Nhóm nguyên nhân | Số ca trong 50 mẫu | Ví dụ tiêu biểu (`review_id`) |
|---|---:|---|
| T1 bỏ sót AI (review AI ngắn, ít dấu hiệu ngôn ngữ mô hình) | **17** | `S2_09032, S2_33274` |
| T2 bỏ sót Giả→Thật (văn phong trung tính/tiết chế khó phân biệt) | **9** | `S1_pos_d_sofitel_18, S1_neg_d_monaco_3` |
| T2 tố oan Thật→Giả (khách kể cảm xúc chung, ít neo thời gian/không gian) | **8** | `S1_pos_t_james_2, S1_neg_t_hilton_10` |
| Ca vùng xám (bất định biên, được hàng đợi A6 giữ lại) | **7** | `S1_pos_t_james_14, S1_neg_t_sofitel_8` |
| T2 tố oan Thật→Giả (khách thật khen mạnh / chấm than nhiều) | **3** | `S1_pos_t_monaco_5, S1_pos_t_james_13` |
| T2 bỏ sót Giả→Thật (giả lập ngôi 1 + mốc thời gian giống thật) | **3** | `S1_neg_d_hilton_1, S1_neg_d_sofitel_9` |
| T2 tố oan Thật→Giả (review ngắn thiếu chi tiết xác thực) | **2** | `S1_pos_t_sofitel_1, S1_neg_t_sofitel_6` |
| T1 bỏ sót AI→T2 (AI viết tự nhiên/kể chuyện giống người) | **1** | `S2_39341` |

---

## 4. Giải thích mô hình (TreeSHAP, Permutation Importance & LIME Perturbation)

- **GBM (`t1_lightgbm_v1.joblib` — Exact TreeSHAP `pred_contrib=True` & Permutation Importance trên `val`):**
  - Các đặc trưng văn phong đóng góp cao nhất nằm ở dấu câu kết thúc (`period_ratio`, `excl_ratio`), độ dài từ/câu (`avg_word_len`, `word_count`, `char_count`), tỷ lệ chữ số/viết hoa (`digit_ratio`, `upper_ratio`) và độ đa dạng từ vựng (`type_token_ratio`) bên cạnh các trục ngữ nghĩa `svd_*`.

| Đặc trưng Stylometry (`t1_lightgbm_v1`) | `mean(|TreeSHAP|)` | Hướng đẩy AI (`mean(-SHAP)`) | Permutation Drop (`Macro-F1`) |
|---|---:|---:|---:|
| `sty_has_terminal_punct` | `2.1167` | `-0.4658` | `+0.0442` |
| `sty_type_token_ratio` | `1.0136` | `+0.3090` | `+0.0590` |
| `sty_char_count` | `0.8645` | `-0.4574` | `+0.0146` |
| `sty_word_count` | `0.4047` | `-0.1810` | `+0.0079` |
| `sty_period_ratio` | `0.3813` | `-0.0385` | `+0.0086` |
| `sty_avg_word_len` | `0.3570` | `-0.0567` | `+0.0034` |
| `sty_comma_ratio` | `0.1590` | `+0.0178` | `+0.0046` |
| `sty_upper_ratio` | `0.1014` | `-0.0129` | `+0.0036` |

- **Giải thích cục bộ (`TreeSHAP` + `LIME` perturbation cục bộ trên ca lỗi):** đã lưu chi tiết từng ca lỗi tại `id45_outputs/t45_local_explanations.json`. *(Lưu ý minh bạch: môi trường CPU local không cài `torch`/`transformers` nên giải thích perturbation LIME được chạy trên mô hình thay thế tuyến tính `t1_linear_svc_v1` cho T1 và `T2_HybridCalibSVC` cho T2, thay vì tính Integrated Gradients trên trọng số `.pt`.)*

### Ví dụ minh hoạ thực tế từ `val`
1. **Tầng 1 `LightGBM` bỏ sót AI (`S2_33785`, `p_AI = 0.0313`):** *"My grandson loves these keys.  He uses them as part of a puzzle for a variety of activities. ..."* — TreeSHAP chỉ ra `sty_has_terminal_punct`=1.0 (SHAP `-1.64`), `sty_char_count`=91.0 (SHAP `+1.35`), `sty_word_count`=18.0 (SHAP `+0.85`) kéo xác suất về `Nguoi` do câu ngắn và kết thúc bằng dấu chấm chuẩn.
2. **Tầng 2 tố oan Thật→Giả (`S1_pos_t_james_2`, `entity=james`, `p_Gia = 0.9683`):** *"My husband and I wanted to spend the weekend in Chicago to celebrate our anniversary, and I had been looking at the James for awhile because it was attached to David Burke's Primehouse. From the moment I called to make m..."* — Nguyên nhân: *T2 tố oan Thật→Giả (khách kể cảm xúc chung, ít neo thời gian/không gian)*; top token LIME (T2): `[{"token": "husband", "lime_weight_ai": 0.0366}, {"token": "my", "lime_weight_ai": 0.036}, {"token": "chicago", "lime_weight_ai": 0.0351}, {"token": "i", "lime_weight_ai": 0.0342}, {"token": "anniversary", "lime_weight_ai": 0.0201}, {"token": "wanted", "lime_weight_ai": 0.0165}]`.
3. **Tầng 1 bỏ sót AI (`S2_09032`, `char_len=105`, `p_AI_CE = 0.4041`):** *"this eyepiece extension works great, it's lightweight and doesn't slip around my eyepiece. Great product...."* — Nguyên nhân: *T1 bỏ sót AI (review AI ngắn, ít dấu hiệu ngôn ngữ mô hình)*; top token LIME (T1): `[{"token": "great", "lime_weight_ai": 0.167}, {"token": "doesn't", "lime_weight_ai": 0.1571}, {"token": "and", "lime_weight_ai": 0.1436}, {"token": "extension", "lime_weight_ai": -0.1322}, {"token": "lightweight", "lime_weight_ai": 0.1301}, {"token": "product", "lime_weight_ai": 0.0944}]`.

![TreeSHAP & Permutation Importance t1_lightgbm_v1](id45_outputs/t45_lgbm_treeshap_summary.png)
