# Ghi chú thiết kế Hướng 2 dự phòng — Task `[34]` *(bản `v1-opspam` & `v1-deception`, thuần văn bản)*

> **Lưu ý phạm vi:** Tài liệu này thay thế bản `v0-s1-hollenbeck` (đã nghỉ hưu do phụ thuộc metadata S1 cũ; dấu vết tại tag `v0-s1-hollenbeck`). Kết quả kèm theo là **pilot / khung dự phòng** (`seed = 317`, `3 epoch`), **chưa phải kết quả Hướng 2 chính thức** và **không đưa vào `so_lieu_chot.json`**.

- **Mã công việc:** `[34]` (Tuần **T3**, Kế hoạch tổng thể: Mục `9.4`; làm lại cho `v1-opspam` theo Quyết định 06/12/2026)
- **Người phụ trách:** Vũ Đình Hải
- **Phụ thuộc:** Task `23` (kiến trúc Transformer Tầng 2 đã chốt), Task `12` (`06_Results/b3_eda/v1_opspam/BAO_CAO_EDA.md`), Task `14` (`06_Results/b6_mo_hinh/ID_14_baseline_t2.md` bản `v1`), Task `33` (`v1-opspam` & `v1-deception`)
- **Notebook chạy thử nhỏ (`pilot v1`, đã chạy đủ output):** `03_SourceCode/kaggle/ID_34_t2_h2_gated_psyling_pilot_v1.ipynb`

---

## 1. Vì sao phải thiết kế lại Hướng 2 từ `v0` sang `v1`?

Sau khi đổi bộ dữ liệu Tầng 2 sang **`v1-opspam`** (`959` train / `319` val S1) và **`v1-deception`** (`1.701` train / `566` val), cả hai phương án cũ đều không còn hợp lệ:

| Phương án | Tình trạng trên `v1-opspam` / `v1-deception` | Quyết định |
|---|---|---|
| Tiên nghiệm theo ô `VP × rating` (Plan §9.4) | `vp` và `rating` trống 100% trên S1 mới | **LOẠI** |
| `Gated Text–Metadata Fusion` (bản `v0`, PR #28) | `review_title`, `n_helpful`, `n_photos` không tồn tại trên OpSpam/Deception | **NGHỈ HƯU** *(lưu tại tag `v0-s1-hollenbeck`)* |
| **Mới (`v1`):** **`Gated Semantic–Psycholinguistic Fusion + Asymmetric Focal Loss` (Thuần văn bản)** | Bám trực tiếp 5 tín hiệu tâm lý–ngôn ngữ của **Ott et al. (2011)** đã được kiểm chứng trên `train` `v1-opspam` ở Task 12 (`eda_05`, `p < 0,001`) + tín hiệu cân bằng diễn ngôn (`eda_07`), hoàn toàn **không phụ thuộc metadata** và **bất biến theo tên khách sạn / lĩnh vực** | **CHỌN LÀM HƯỚNG 2 `v1`** |

---

## 2. Thiết kế kiến trúc & Cơ sở khoa học

### 2.1 Hai nhánh đầu vào thuần văn bản (100% chống rò rỉ)
- **Nhánh 1 — Biểu diễn Ngữ nghĩa sâu ($h_{\text{sem}} \in \mathbb{R}^{512}$):**
  - Đầu vào: `text_clean` qua hàm `normalize_text()` khớp bit-for-bit `src.serve.preprocess`.
  - Bộ mã hoá: `RoBERTa-base` → `2-layer BiLSTM (hidden=256)` → `Masked Attention Pooling` → `LayerNorm` (kế thừa PP 5 của Task 23/33; có thể đổi sang backbone mạnh nhất từ Task 33 khi kích hoạt chính thức).
- **Nhánh 2 — Biểu diễn Tâm lý–Ngôn ngữ & Diễn ngôn ($h_{\text{psy}} \in \mathbb{R}^{512}$):**
  - Trích **12 đặc trưng thuần văn bản** tính độc lập từng review (bám trực tiếp `eda_05_ott_signals` & `eda_07_sentiment` Task 12):
    1. `rate_1st_sg`: Đại từ ngôi 1 số ít / 100 từ *(đo trên `train` S1: Giả `4,83` vs Thật `2,85`)*
    2. `rate_spatial`: Từ mô tả không gian / 100 từ *(Thật `4,75` vs Giả `3,49`)*
    3. `rate_extraneous`: Ngữ cảnh ngoài lề chuyến đi / 100 từ
    4. `rate_superlative`: Từ tột bậc/cảm thán / 100 từ
    5. `rate_digits`: Chi tiết chữ số cụ thể / 100 từ *(Thật `1,15` vs Giả `0,39`)*
    6. `rate_1st_pl`, 7. `rate_3rd_pr`: Đại từ ngôi 1 số nhiều & ngôi 3
    8. `rate_contrast`: Từ nối tương phản (`but, however, although...`) / 100 từ *(phản ánh review thật chê cân bằng hơn review giả một chiều — `eda_07`)*
    9. `ttr` (Type-Token Ratio), 10. `log_avg_sent_len`, 11. `punct_excl_q_rate` (`!`, `?`), 12. `upper_word_rate`.
  - Chuẩn hoá bằng `StandardScaler` **fit duy nhất trên tập `train`**, chiếu qua `Linear(12 → 128) → LayerNorm → GELU → Dropout(0.2) → Linear(128 → 512) → LayerNorm`.
  - **Cấm tuyệt đối:** `entity`, `polarity`, `domain`, `source`, `writer_type`, `ott_fold`, `opspam_review_id`.

### 2.2 Cơ chế Cổng hợp nhất (`Feature-wise Gated Fusion`) & `Asymmetric Focal Loss`
$$g = \sigma\!\Big(W_g [h_{\text{sem}};\, h_{\text{psy}}] + b_g\Big) \in (0, 1)^{512}, \qquad h_{\text{fused}} = \text{LayerNorm}\Big(g \odot h_{\text{sem}} + (1 - g) \odot h_{\text{psy}}\Big)$$
$$\mathcal{L}_{\text{AF}}(p, y) = -\,\alpha_y\,(1 - p_t)^{\gamma}\,\log(p_t), \qquad \alpha_{\text{That}} = 0{,}60 > \alpha_{\text{Gia}} = 0{,}40,\quad \gamma = 1{,}5$$

- **Giả thuyết cơ chế (để Kiệt đăng ký lại vào `PRE_REGISTRATION.md` §4):** Trên tập đánh giá tách khách sạn (`val` OpSpam `ott_fold=1`) và chéo lĩnh vực (`restaurant / doctor` của Deception), biểu diễn từ vựng thuần túy dễ quá khớp theo tên riêng/ngữ cảnh của 12 khách sạn `train`. Cổng $g$ giúp mô hình cân bằng giữa ngữ nghĩa ngữ cảnh ($h_{\text{sem}}$) và tín hiệu tâm lý–ngôn ngữ bất biến theo miền ($h_{\text{psy}}$); `Asymmetric Focal Loss` ưu tiên kiểm soát `FPR tố oan`.

---

## 3. Giao thức Ablation `M0 / M1 / M2` (chỉ kích hoạt nếu cuối T5 chuyển sang Hướng 2)

| Mã | Cấu hình (cùng backbone, cùng `text_clean`, 5 seed `2026–2030`) | Mục đích kiểm chứng |
|---|---|---|
| **M0** | Backbone `text_only` + Cross-Entropy *(mốc Task 33)* | Đối chứng trực tiếp |
| **M1** | Backbone + **Gated Semantic–PsyLing Fusion** + Cross-Entropy | Tách riêng lợi ích của nhánh 12 đặc trưng + cổng $g$ |
| **M2** | Backbone + **Gated Semantic–PsyLing Fusion** + **Asymmetric Focal Loss** (+ Temperature Scaling & $\tau_2$ trên OOF) | Hiệu quả tổng hợp lên `Macro-F1`, `FPR tố oan` & chéo lĩnh vực |

---

## 4. Kết quả lượt chạy thử nhỏ (`Pilot v1` — ĐÃ CHẠY XONG TRÊN KAGGLE)

- **Notebook chứng minh:** `03_SourceCode/kaggle/ID_34_t2_h2_gated_psyling_pilot_v1.ipynb` *(5/5 cell code chạy hoàn tất, không lỗi, không NaN; chạy trên Kaggle CPU `4.650,6s`, `seed = 317`, `3 epoch`, `max_len = 256`, `batch_size = 16`, best epoch `2/3`)*.
- **Checkpoint khóa hash (`best_h2_gated_psyling_pilot_v1.pt`, `491,89 MB`):** `721e144dc4dea0bb5567bbca9054052db879d46b6f403645d618bce340a74ed9` *(đóng gói đẩy lên Drive `DoAnFinal/05_Model/tier2/`)*.

### 4.1 Đối chiếu trên `val` `v1-opspam` (`N = 319`, chấm lại qua `src.eval.evaluate(pos_label="Gia")`)

| Mô hình (đều `text_only`, `seed = 317`) | `Macro-F1` | `F1_Gia` | `F1_That` | `Accuracy` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule 1 đặc trưng (`first_person >= 0,0333`, Task 14 `v1`) | `0,5855` | `0,6024` | `0,5686` | `0,5862` | `0,6647` | `0,6730` | `45,28%` | `0,0934` |
| Baseline `TF-IDF (1–2) + LR` (Task 14 `v1`) | **`0,8527`** | `0,8536` | `0,8517` | `0,8527` | `0,9149` | `0,9142` | `15,09%` | `0,2499` |
| **Hướng 2 Pilot (`Gated Sem–PsyLing + AF`, 3 ep, `t=0,50`)** | `0,8350` | `0,8531` | `0,8169` | `0,8370` | **`0,9377`** | **`0,9364`** | `27,04%` | **`0,0911`** |

- **Tiến triển 3 epoch pilot:** Ep 1 `Macro-F1 = 0,7462` (`FPR = 43,40%`) → **Ep 2 (Best)** **`0,8350`** (`FPR = 27,04%`, `ECE = 0,0911`) → Ep 3 `0,8300` (`FPR = 31,45%`).
- **Ma trận nhầm lẫn tại `t = 0,50` (`N = 319`):** `TN = 116`, `FP = 43` (`FPR = 27,04%`), `FN = 9` (`Recall_Gia = 94,38%`), `TP = 151` (`Brier = 0,1166`, `S_perf = 0,8383`).
- **Bootstrap CI95 phân tầng `entity × y_t2 × polarity` (`16` tầng, `B = 2.000, seed = 317`):** `Macro-F1 = 0,8350`, `CI95 = [0,7953, 0,8736]` (`SE = 0,0199`).

### 4.2 Kiểm chứng chéo lĩnh vực (`train` OpSpam → `val` Deception `restaurant + doctor`, `N = 191`, `0` dòng trùng)

| Phạm vi chéo lĩnh vực | Baseline `TF-IDF+LR` (Task 14 `v1`) | **Hướng 2 Pilot `v1` (`t = 0,50`)** | Ghi chú |
|---|---:|---:|---|
| **Tổng `restaurant + doctor` (`N = 191`)** | — | `Macro-F1 = 0,7551` · **`ROC-AUC = 0,8857`** · `PR-AUC = 0,8951` | `Acc = 78,01%`, `FPR = 45,00%` |
| **`restaurant` (`N = 80`)** | `Macro-F1 = 0,8111` · `ROC-AUC = 0,9056` | **`Macro-F1 = 0,8344`** · **`ROC-AUC = 0,9300`** | **Vượt Baseline cả F1 (`+2,33%`) & ROC-AUC (`+2,44%`)** |
| **`doctor` (`N = 111`)** | `Macro-F1 = 0,6836` · `ROC-AUC = 0,7754` | `Macro-F1 = 0,6722` · **`ROC-AUC = 0,8384`** · **`PR-AUC = 0,8964`** | **Vượt Baseline `+6,30%` ROC-AUC**; lệch ngưỡng ở `t=0,5` (`FPR=60%`) |

### 4.3 Chẩn đoán trung thực & 3 cải tiến bắt buộc nếu kích hoạt chính thức cuối T5
1. **Xếp hạng xác suất vượt trội nhưng lệch ngưỡng tại `t = 0,50`:** Pilot đạt `ROC-AUC = 0,9377` / `PR-AUC = 0,9364` / `ECE = 0,0911` (vượt xa Baseline `0,9149` / `0,9142` / `0,2499`), nhưng tại ngưỡng cứng `0,50` bị thiên lệch `Giả` (`FP = 43` vs `FN = 9`). Chẩn đoán trên đường ROC cho thấy nếu dịch ngưỡng lên `t ≈ 0,79` (chỉ để chẩn đoán, khi kích hoạt phải chọn $\tau_2$ trên OOF!) thì `Macro-F1` đạt `0,8558` và `FPR` giảm xuống `12,58%`.
2. **Độ phân hóa cổng $g$ còn hẹp sau 3 epoch trên cỡ mẫu nhỏ (`959` dòng):** `gate_mean = 0,5115 ± 0,0043` (`min = 0,4977`, `max = 0,5246`; `Gia = 0,5132` vs `That = 0,5099`, `pos = 0,5117` vs `neg = 0,5113`, chéo lĩnh vực `0,5105`) → chưa đạt ngưỡng chẩn đoán `std > 0,005` (`non_degenerate = False`) do tổng số bước cập nhật mới đạt ~120 bước (`batch_size=16`, 2 epoch).
3. **Kế hoạch hoàn thiện nếu cuối T5 chuyển sang Hướng 2:**
   - Bật GPU Tesla T4 (~2 phút/lượt), tăng lên `4–5 epoch` với `max_len ∈ {256, 512}` và thử gắn lên backbone mạnh nhất của Task 33 (`DeBERTa-v3-base` hoặc `RoBERTa+LSTM`).
   - Tăng `lr` cho `gate_layer` + thêm **gate variance/entropy regularization** để cổng $g$ phân hóa rõ hơn giữa các mẫu.
   - Bắt buộc chạy đủ **5-fold OOF** để fit **Temperature Scaling + quét ngưỡng $\tau_2$** (giữ `FPR <= 10%` theo KPI-03 mới) và chạy đủ **5 seed (`2026–2030`)** cho `M0 / M1 / M2`.
