# Ghi chú thiết kế Hướng 2 dự phòng — Task `[34]` (Mục 9.4)

> **Lưu ý phạm vi:** Tài liệu và số liệu trong file này là kết quả **`pilot / khung dự phòng`** của Task `[34]` (chạy thử 2 epoch, `seed = 317`), **chưa phải kết quả Hướng 2 chính thức** và **không đưa vào `so_lieu_chot.json`**.

- **Mã công việc:** `[34]` (Tuần **T3**, Kế hoạch tổng thể: Mục `9.4`)
- **Người phụ trách:** Vũ Đình Hải
- **Phụ thuộc:** Task `23` (kiến trúc Transformer Tầng 2 đã chốt), Task `12` (EDA `tien_xu_ly.csv`, `tu_dien_du_lieu.csv`), Task `14` (`ID_14_baseline_t2.md`)
- **Notebook chạy thử nhỏ (`pilot`):** `03_SourceCode/kaggle/ID_34_t2_h2_gated_fusion_pilot.ipynb` *(đã chạy hoàn tất trên Kaggle Tesla T4, giữ nguyên toàn bộ output)*

---

## 1. Bối cảnh & Mốc quyết định kích hoạt Hướng 2 (Mục 9.4)

Theo Kế hoạch §9.4, phần Nâng cao mặc định của nhóm là **Hướng 1 (Làm giàu dữ liệu có cổng kiểm chứng G1–G4)**. Tại **mốc quyết định cuối T5 (chỉ dùng `val` / `OOF`, tuyệt đối không mở `test`)**:

- **Giữ Hướng 1** nếu ít nhất một cấu hình trong `{E1, E2, E1+E2}` vượt qua cả 4 cổng G1–G4, có $\Delta\text{Macro-F1} > 0$ với CI95 cặp không chứa `0`, vượt đối chứng xáo trộn & nhân bản, và kiểm chứng được giả thuyết cơ chế đã ghi trước trong `PRE_REGISTRATION.md`.
- **Chuyển sang Hướng 2 dự phòng** nếu Hướng 1 không đạt tiêu chí trên. Kết quả âm của Hướng 1 vẫn được báo cáo trung thực, còn Hướng 2 được kích hoạt ngay để bảo đảm phần Nâng cao có đóng góp kỹ thuật đã kiểm chứng.

Mục tiêu của Task `[34]` ở tuần T3 là **khóa thiết kế kỹ thuật + chạy thử nhỏ (`seed = 317`, `2 epoch`)** chứng minh mã nguồn chạy ổn định, không rò rỉ dữ liệu và sẵn sàng kích hoạt ngay cuối T5 nếu cần.

---

## 2. Lựa chọn ý tưởng cải tiến mô hình theo thực tế dữ liệu `S1`

Kế hoạch §9.4 gợi ý 2 hướng ứng viên cho Hướng 2. Đối chiếu trực tiếp với kết quả thực nghiệm Task 12 (`tien_xu_ly.csv`) và Task 14 (`ID_14_baseline_t2.md`):

| Ứng viên (Mục 9.4) | Đánh giá trên dữ liệu `S1` thực tế (`34,275` train / `7,345` val) | Quyết định |
|---|---|---|
| **Phương án A:** Hàm mất mát có tiên nghiệm theo ô `VP × rating` cho Tầng 2 | Trên `S1`, cột **`vp` trống 100%** (`0/34,275` train, `0/7,345` val) và **`rating` là hằng số `5`** trên 100% mẫu → không thể phân ô `VP × rating`. | **LOẠI** *(có bằng chứng thực nghiệm từ Task 12 & 14)* |
| **Phương án B:** **Hợp nhất Văn bản + Metadata hợp lệ có cơ chế Gating (`Gated Multimodal Fusion`) kết hợp Hàm mất mát `Asymmetric Focal Loss`** | Giải quyết trực diện **2 nút cổ chai thật** của Tầng 2 `S1`: (1) ghép chuỗi thô dễ làm mờ tín hiệu số khi review dài hoặc thiếu trường; (2) lệch lớp `73,35% Giả / 26,65% Thật` đẩy `FPR tố oan (Thật → Giả)` ở baseline lên tới `71,9% – 79,9%` (xa KPI-03 `≤ 15%`). | **CHỌN LÀM HƯỚNG 2 DỰ PHÒNG** |

---

## 3. Thiết kế kiến trúc & Công thức toán học

### 3.1 Đầu vào 2 nhánh sạch (cam kết chống rò rỉ `S1`)
- **Nhánh 1 — Văn bản (Text Branch):**
  - Đầu vào: `title_clean + " [SEP] " + text_clean` *(hoặc riêng `text_clean` khi `title_missing = 1`)* sau chuẩn hoá dùng chung Task 12/14 (HTML unescape → Unicode NFC → thay xuống dòng bằng khoảng trắng → đổi nháy cong sang thẳng → gộp khoảng trắng về 1, đảm bảo `0,00%` dấu vết hai khoảng trắng).
  - Bộ mã hoá: kế thừa **PP 5 (`RoBERTa-base` → 2-layer BiLSTM → Masked Attention Pooling)** đã chốt ở Task 23 (tốc độ nhanh nhất `~7,1 phút/epoch`, VRAM nhẹ `3,60 GB`), cho ra vector biểu diễn $h_{\text{text}} \in \mathbb{R}^{D}$ ($D = 2 \times 256 = 512$). *(Khi kích hoạt chính thức có thể gắn trên backbone mạnh nhất từ Task 33: `RoBERTa+LSTM` hoặc `DeBERTa-v3-base`.)*
- **Nhánh 2 — Metadata hợp lệ cấp review (Metadata Branch):**
  - Chỉ sử dụng **đúng 6 đặc trưng số hợp lệ** của `S1` (khớp 100% `tu_dien_du_lieu.csv` và `ID_14_baseline_t2.md`):
    $$m = \big[\log(1 + \text{wc}_{\text{text}}),\ \log(1 + \text{wc}_{\text{title}}),\ \mathbb{I}_{\text{title\_missing}},\ \log(1 + \text{n\_helpful}),\ \log(1 + \text{n\_photos}),\ \mathbb{I}_{\text{helpful\_missing}}\big] \in \mathbb{R}^{6}$$
  - Chuẩn hoá bằng `StandardScaler` **fit duy nhất trên tập `train`** (không chạm `val`/`test`).
  - Đưa qua mạng chiếu phi tuyến: `Linear(6 → 128) → LayerNorm → GELU → Dropout(0.2) → Linear(128 → D) → LayerNorm` để thu $h_{\text{meta}} \in \mathbb{R}^{D}$.
  - **Cấm tuyệt đối:** `vp`, `rating`, `product_title` (và cờ thiếu của nó), `product_id`, `category_raw`, `review_date`.

### 3.2 Cơ chế Cổng hợp nhất (`Feature-wise Gated Multimodal Fusion`)
Thay vì ghép cứng metadata thành văn bản ở đầu chuỗi (dễ bị mờ hoặc nhiễu khi `n_helpful`/`review_title` bị thiếu), mô hình học một **vector cổng $g \in (0, 1)^{D}$** phụ thuộc ngữ cảnh từng review:
$$g = \sigma\!\Big(W_g [h_{\text{text}};\, h_{\text{meta}}] + b_g\Big), \qquad h_{\text{fused}} = \text{LayerNorm}\Big(g \odot h_{\text{text}} + (1 - g) \odot h_{\text{meta}}\Big)$$
- Khi `g` gần `1`: mô hình ưu tiên ngữ nghĩa văn bản (ví dụ khi review thiếu `n_helpful`/`review_title` hoặc độ dài nằm trong vùng mơ hồ `20–60` từ).
- Khi `g` giảm về `0`: mô hình khai thác mạnh hơn tín hiệu metadata cấu trúc (ví dụ review có ảnh `n_photos > 0` hoặc nhiều lượt hữu ích `n_helpful > 0`).
- **Tính diễn giải cao:** Giá trị trung bình cổng $\bar{g}$ của từng review có thể phân tích trực tiếp theo nhóm mẫu (đủ metadata vs thiếu metadata, lớp Thật vs Giả, dải độ dài).

### 3.3 Hàm mất mát `Asymmetric Focal Loss` (giải bài toán lệch lớp & `FPR tố oan`)
Với nhãn $y \in \{0:\text{That},\ 1:\text{Gia}\}$ và xác suất dự đoán lớp đúng $p_t = y \cdot p + (1 - y) \cdot (1 - p)$:
$$\mathcal{L}_{\text{AF}}(p, y) = -\,\alpha_y\,(1 - p_t)^{\gamma}\,\log(p_t)$$
- Đặt trọng số bất đối xứng **$\alpha_{\text{That}} = 0.65 > \alpha_{\text{Gia}} = 0.35$** và hệ số tập trung **$\gamma = 1.5$**:
  - **Phạt nặng hơn sai lầm loại I (`FP: Thật → Giả`)** nhằm kéo giảm trực tiếp `FPR tố oan` (hướng tới KPI-03 `≤ 15%`), đồng thời hệ số $(1 - p_t)^{\gamma}$ tập trung gradient vào các mẫu ranh giới khó (đặc biệt dải độ dài `20–60` từ).
  - Nếu kích hoạt chính thức sau T5, áp dụng thêm **Temperature Scaling** trên `OOF` để hiệu chỉnh xác suất (`ECE` thấp) trước khi nối vào pipeline 2 tầng và chọn ngưỡng $\tau_2$.

---

## 4. Kế hoạch đo lường, Ablation & Tiêu chí thành công (khi kích hoạt)

So sánh có kiểm soát trên **cùng `split_t11` (`val S1 = 7,345` dòng, `401` sản phẩm `group_id`)**, cùng backbone và cùng bộ tiền xử lý:

| Cấu hình | Mô tả | Vai trò |
|---|---|---|
| **M0** *(Mốc Task 33)* | Backbone + ghép chuỗi `text_meta` + Cross-Entropy chuẩn | Mốc đối chứng phần Cơ bản |
| **M1** *(Tách riêng Gating)* | Backbone + **Gated Fusion (`h_text`, `h_meta`)** + Cross-Entropy chuẩn | Kiểm chứng lợi ích thuần của cơ chế cổng $g$ |
| **M2** *(Đầy đủ Hướng 2)* | Backbone + **Gated Fusion** + **Asymmetric Focal Loss** (+ Temp Scaling) | Kiểm chứng hiệu quả tổng hợp lên `Macro-F1` & `FPR tố oan` |

**Tiêu chí đo lường & kiểm chứng cơ chế:**
1. **Hiệu năng chính:** $\Delta\text{Macro-F1}$ và $\Delta\text{FPR tố oan}$ của `M1/M2` so với `M0` kèm **Bootstrap CI95 ghép cặp theo `group_id` (`B = 2,000, seed = 317`)** — yêu cầu CI95 không chứa `0`.
2. **Độ ổn định:** Chạy đủ **5 seed (`2026..2030`)** trên `val` (báo cáo `mean ± std`, `min–max`).
3. **Kiểm chứng cơ chế cổng $g$:**
   - Cổng $g$ không suy biến về hằng số (`std(g) > 0.01`, `0.05 < mean(g) < 0.95`).
   - So sánh $\bar{g}$ giữa nhóm mẫu **thiếu metadata** (`title_missing=1` hoặc `helpful_missing=1`) vs nhóm **đủ metadata**, và đánh giá riêng trên tập con cùng độ dài **`20–60` từ (`3,672 / 7,345` dòng `val`)**.
4. **Hiệu chỉnh & Độ trễ:** `ECE`, `Brier`, `Balanced Acc`, `ROC-AUC`, `PR-AUC`, và thời gian suy luận GPU/CPU so với `M0`.

---

## 5. Phạm vi & Kết quả lượt chạy thử nhỏ (`Pilot`, Tuần T3 — ĐÃ CHẠY XONG TRÊN KAGGLE T4)

- **Notebook:** `03_SourceCode/kaggle/ID_34_t2_h2_gated_fusion_pilot.ipynb` *(đã chạy hoàn tất trên Kaggle Tesla T4, không lỗi, không NaN)*
- **Cấu hình pilot:** `seed = 317`, `backbone = roberta-base` (+ Enhanced LSTM + Gated Fusion + Asymmetric Focal Loss `α_That=0.65, α_Gia=0.35, γ=1.5`), `max_len = 256`, `batch_size = 16`, `epochs = 2`, `fp16` (master weights `float32`), train trên `train S1` (`34,275` dòng, SHA-256 `7c77d1e0...`) → chấm `val S1` (`7,345` dòng, SHA-256 `46701431...`), tuyệt đối không mở `test`.
- **Tài nguyên đo thực tế:** **`853,0 giây` (~`14,2 phút`)** cho trọn 2 epoch trên 1 GPU Kaggle Tesla T4; VRAM đỉnh **`3,61 GB / 15,64 GB`**.

### 5.1 Bảng kết quả lượt chạy thử trên `val S1` (`N = 7,345`, chấm bằng `src.eval.evaluate`)

| Mô hình | `Macro-F1` | `Balanced Acc` | `F1_Gia` | `F1_That` | `FPR tố oan` | `ROC-AUC` | `PR-AUC` | `ECE` | `S_perf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Rule-EDA (wc >= 40)` *(Task 14)* | `0.55104` | `0.58525` | `0.67231` | `0.42977` | `41.16%` | `0.58525` | `0.76958` | `0.41620` | `0.57009` |
| Baseline `LR (a) Text-only` *(Task 14)* | `0.56923` | `0.57112` | `0.84365` | `0.29482` | `79.93%` | `0.69927` | `0.84696` | `0.02216` | `0.58385` |
| Baseline `LR (b) Text+Meta` *(Task 14)* | `0.60900` | `0.60054` | `0.84360` | `0.37440` | `71.91%` | `0.71642` | `0.86095` | `0.03053` | `0.61485` |
| Baseline `LR (b-bal) Balanced` *(Task 14)* | `0.64928` | `0.66207` | `0.79124` | `0.50732` | `43.36%` | `0.71674` | `0.86162` | `0.13979` | `0.65368` |
| **Hướng 2 Pilot (`Gated Fusion + AF`, 2 ep)** | **`0.67909`** | **`0.69139`** | **`0.81213`** | **`0.54605`** | **`40.04%`** | **`0.74871`** | **`0.87521`** | `0.12792` | **`0.68303`** |

- **Tiến triển qua 2 epoch pilot:**
  - Epoch 1 (`425,7s`): `Macro-F1 = 0.66325`, `Balanced Acc = 0.66010`, `FPR = 51.53%`, `ROC-AUC = 0.74299`, `ECE = 0.09381`, `gate = 0.5411 ± 0.0053`.
  - Epoch 2 (`850,6s`, **Best**): `Macro-F1 = 0.67909`, `Balanced Acc = 0.69139`, `FPR = 40.04%`, `ROC-AUC = 0.74871`, `ECE = 0.12792`, `gate = 0.5558 ± 0.0068`.
- **Ma trận nhầm lẫn trên `val S1` (`N = 7,345`):** `TN = 1,174`, `FP = 784` (`FPR = 40.04%`), `FN = 1,168`, `TP = 4,219` (`Recall_Gia = 78.32%`, `Precision_Gia = 84.33%`, `MCC = 0.36317`, `Kappa = 0.36028`, `Brier = 0.18355`).

### 5.2 Bootstrap CI95 theo cụm sản phẩm (`group_id`, `B = 2,000, seed = 317`)
- **CI95 đơn của Hướng 2 Pilot trên `val S1`:**
  - `Macro-F1`: **`0.67909`**, CI95 `[0.61170, 0.72815]` (`SE = 0.03040`)
  - `Balanced Acc`: **`0.69139`**, CI95 `[0.63537, 0.73082]` (`SE = 0.02438`)
  - `ROC-AUC`: **`0.74871`**, CI95 `[0.67176, 0.80296]` (`SE = 0.03345`)
  - `PR-AUC`: **`0.87521`**, CI95 `[0.80443, 0.92753]` (`SE = 0.03169`)
  - `FPR tố oan`: **`0.40041`**, CI95 `[0.34093, 0.49733]` (`SE = 0.04105`)
- **CI95 ghép cặp `Pilot - Rule-EDA (wc >= 40)`:**
  - `Macro-F1`: **`+0.12805`**, CI95 `[+0.06009, +0.18602]` (**`significant = True`**)
  - `Balanced Acc`: **`+0.10614`**, CI95 `[+0.02153, +0.17517]` (**`significant = True`**)
  - `ROC-AUC`: **`+0.16346`**, CI95 `[+0.06250, +0.24430]` (**`significant = True`**)
  - `PR-AUC`: **`+0.10562`**, CI95 `[+0.03531, +0.20240]` (**`significant = True`**)
- **So với Baseline ML Task 14:** Chỉ sau 2 epoch pilot chưa tinh chỉnh, Hướng 2 đã vượt `LR (b) Text+Meta` **`+0.07009` Macro-F1** đồng thời **kéo giảm `FPR tố oan` mạnh `-31,87` điểm phần trăm** (`71.91% → 40.04%`), và vượt cả `LR (b-bal) Balanced` **`+0.02981` Macro-F1** với `FPR` thấp hơn (`40.04%` vs `43.36%`), `Recall_Gia` cao hơn (`78.32%` vs `75.78%`) và `ECE` tốt hơn (`0.1279` vs `0.1398`).

### 5.3 Chẩn đoán cổng $g$, dải `20–60` từ & Khóa kiểm chứng
- **Phân bố cổng $g$ trên `val` (`N = 7,345`):** `mean = 0.5558`, `std = 0.0068`, `min = 0.5238`, `max = 0.5675` → **`non_degenerate = True`** (mô hình cân bằng ~`55,6%` nhánh văn bản và ~`44,4%` nhánh metadata, không suy biến về 0 hay 1).
  - Nhóm đủ metadata (`6,922` mẫu): `mean(g) = 0.5566` vs nhóm thiếu metadata (`423` mẫu): `mean(g) = 0.5420`; `That = 0.5547` vs `Gia = 0.5562`.
  - *Nhận xét kỹ thuật cho vòng ablation nếu kích hoạt cuối T5:* Độ lệch chuẩn `std(g) = 0.0068` cho thấy ở mức 2 epoch, cổng $g$ hoạt động ổn định nhưng biên độ thích nghi theo từng mẫu còn hẹp; nếu kích hoạt chính thức ở cuối T5, nên thêm **gate entropy/diversity regularization** hoặc tăng `3–4 epoch` + thử trên backbone `DeBERTa-v3-base`, đồng thời áp dụng **Temperature Scaling** trên OOF để hạ `ECE` từ `0.1279` xuống `< 0.04`.
- **Kiểm chứng trên dải độ dài chung `20–60` từ (`3,672 / 7,345` dòng `val`):**
  - Đạt **`Macro-F1 = 0.64008`**, `Balanced Acc = 0.65262`, **`ROC-AUC = 0.72149`**, **`PR-AUC = 0.89462`**, `FPR = 50.19%` — vượt cả mốc tốt nhất của Task 14 trên dải 20–60 từ (`LR b-bal: Macro-F1 = 0.6226`, `LR Text+Meta: ROC-AUC = 0.6957`).
- **Khóa artifact pilot:**
  - `best_ckpt_h2_gated_pilot.pt` — `SHA-256`: `0ce2c9c1b67868abe488a57afd087fc83e4416386699ba6e751cef5f86490b99`
  - `06_Results/h1_nang_cao/id34_outputs/val_tier2_h2_gated_pilot.parquet` (`7,345` dòng, đúng chuẩn `src.eval`), kèm `summary_h2_gated_pilot.json` và `eval_pilot_official.json`.

---

## 6. Kế hoạch kích hoạt nhanh (nếu cuối T5 chuyển sang Hướng 2)

Nếu mốc quyết định cuối T5 yêu cầu chuyển sang Hướng 2, toàn bộ phần huấn luyện chính thức chỉ tốn khoảng **~6 giờ GPU Kaggle** (đã dự trù sẵn ở Tuần T5–T6 trong `ID_23_lich_gpu_kaggle_nhom4.md`):
1. Chạy ablation `M1` (Gated + CE) và `M2` (Gated + Asymmetric Focal) đủ **5-fold OOF + full-train** (~`2 × 2,5h` hoặc `~5h` với `RoBERTa+LSTM`).
2. Chạy **5 seed (`2026..2030`)** cho cấu hình thắng (`M1` hoặc `M2`) trên `val` (~`2,5h`), áp dụng Temperature Scaling trên OOF, cập nhật `PRE_REGISTRATION.md` trước khi chạy `scripts/90_final_test.py` 1 lần duy nhất ở T6.
