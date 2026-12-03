# Báo cáo Task [14] — Baseline Tầng 2 (`Thật` vs `Giả` trên nguồn `S1`)

- **Mã công việc:** `[14]` (Kế hoạch tổng thể: Mục `6.1` bước 5, Mục `6.2`)
- **Người thực hiện:** Khánh
- **Notebook thực thi (đã chạy hết 17 cell, giữ nguyên toàn bộ output & biểu đồ):** [ID_14_baseline_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_14_baseline_t2.ipynb)
- **Tài liệu chuẩn & phụ thuộc:** [CHI_TIET_CONG_VIEC_THEO_ID.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md#L323-L340), [KE_HOACH_DO_AN_DS317.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/KeHoach/KE_HOACH_DO_AN_DS317.md#L274-L290), [BAO_CAO_EDA.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b3_eda/BAO_CAO_EDA.md), [tien_xu_ly.csv](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b3_eda/tien_xu_ly.csv), [tu_dien_du_lieu.csv](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b3_eda/tu_dien_du_lieu.csv), Harness Task 13 ([ID_13_harness_baseline_t1.ipynb](file:///d:/VS%20CODE/DS317/ds317-nhom4/03_SourceCode/src/eval/ID_13_harness_baseline_t1.ipynb)), Notebook GV `DS317_C7` (§3.8, §6.5, §7.6).

---

## 1. Tóm tắt công việc Task [14] & Điều chỉnh thực tế theo kết quả Task 10–12

1. **Phạm vi dữ liệu Tầng 2:** Chỉ dùng tập con `source == 'S1'` có nhãn `y_t2 ∈ {'That', 'Gia'}` (tập trung phân biệt review thật vs review giả do người viết; **tuyệt đối không mở `test`**, xác thực `file_sha256` khớp [HASHES.json](file:///d:/VS%20CODE/DS317/ds317-nhom4/04_Data/processed/HASHES.json)):
   - `train (S1)`: `34,275` dòng, `1,898` sản phẩm (`group_id`), `25,140` Giả (`73.35%`) / `9,135` Thật (`26.65%`), chia thành 5 `fold` (`6,855` dòng/fold, `0` giao `group_id` giữa các fold).
   - `val (S1)`: `7,345` dòng, `401` sản phẩm (`group_id`), `5,387` Giả (`73.34%`) / `1,958` Thật (`26.66%`), `0` giao `group_id` với `train`.
2. **Điều chỉnh bắt buộc so với mô tả ban đầu trong kế hoạch** *(khớp ghi chú trong [BAO_CAO_EDA.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b3_eda/BAO_CAO_EDA.md) và [tien_xu_ly.csv](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b3_eda/tien_xu_ly.csv))*:
   - **`vp` trống 100% ở cả `train S1` (`0/34,275`) và `val S1` (`0/7,345`):** Quy tắc nguyên văn *"VP = N thì Giả, còn lại Thật"* cho `0/7,345` cảnh báo Giả (suy biến thành đoán 100% Thật). Do đó:
     - Ghi nhận kết quả đối chứng quy tắc `VP = N` để chứng minh thực nghiệm;
     - Bổ sung đối chứng `DummyClassifier(most_frequent / prior)` theo C7 §3.8 & §7.6;
     - Dùng **quy tắc nghiệp vụ thay thế hợp lệ** từ EDA `train` (`eda_02`): **`word_count >= 40 -> Giả, else Thật`**.
   - **`rating` là hằng số `5` trên 100% `S1`** (vì nhãn S1 của Task 10 chỉ lấy review 5 sao để tránh lối tắt số sao): Không có phương sai nên không thể đưa `rating` và `vp` (one-hot) vào Bản (b). Theo [tu_dien_du_lieu.csv](file:///d:/VS%20CODE/DS317/ds317-nhom4/06_Results/b3_eda/tu_dien_du_lieu.csv), Bản (b) **"văn bản + metadata"** sử dụng các biến hợp lệ của `S1`: `text`, `review_title`, `n_helpful`, `n_photos`, kèm biến độ dài văn bản (`text_wc_log`, `title_wc_log`) và cờ thiếu review-level (`title_missing`, `helpful_missing`). **Cấm tuyệt đối** `product_title` & cờ thiếu của nó, `product_id`, và `review_date` (tránh rò rỉ sản phẩm và lối tắt thời gian chiến dịch AUC `0.70`).
   - **Chuẩn hoá định dạng văn bản** (`tien_xu_ly.csv` dòng 6–7): Giải mã HTML entity, thay xuống dòng bằng khoảng trắng, đổi nháy cong sang nháy thẳng và gộp nhiều khoảng trắng về 1 trước khi đưa vào mọi mô hình để loại dấu vết hai khoảng trắng (`Thật 88%` vs `Giả 56%`).

---

## 2. Danh mục sản phẩm đã tạo (trong `khánh/`)

| Sản phẩm | Đường dẫn | Dung lượng / Ghi chú |
|---|---|---|
| Notebook thực thi đầy đủ | [ID_14_baseline_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_14_baseline_t2.ipynb) | 17 cell (8 code, 9 markdown), đã chạy sạch và lưu nguyên output + hình |
| Báo cáo Task 14 | [ID_14_baseline_t2.md](file:///d:/VS%20CODE/DS317/khánh/ID_14_baseline_t2.md) | File báo cáo hiện tại |
| OOF & Val — Bản (a) Chỉ văn bản | [oof_tier2_tfidf_text.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/oof_tier2_tfidf_text.parquet), [val_tier2_tfidf_text.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/val_tier2_tfidf_text.parquet) | `1,030,994` bytes (`34,275` dòng OOF cho Task 21) / `215,710` bytes (`7,345` dòng) |
| OOF & Val — Bản (b) Văn bản + Metadata | [oof_tier2_tfidf_meta.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/oof_tier2_tfidf_meta.parquet), [val_tier2_tfidf_meta.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/val_tier2_tfidf_meta.parquet) | `1,031,669` bytes (`34,275` dòng OOF cho Task 21) / `215,795` bytes (`7,345` dòng) |
| OOF & Val — Bản đối chứng `balanced` | [oof_tier2_tfidf_meta_balanced.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/oof_tier2_tfidf_meta_balanced.parquet), [val_tier2_tfidf_meta_balanced.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/val_tier2_tfidf_meta_balanced.parquet) | `1,031,041` bytes / `215,673` bytes (`class_weight='balanced'`) |
| Val — Quy tắc & Dummy | [val_tier2_rule.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/val_tier2_rule.parquet), [val_tier2_rule_vp_degen.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/val_tier2_rule_vp_degen.parquet), [val_tier2_dummy_majority.parquet](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/val_tier2_dummy_majority.parquet) | `145,883` / `143,982` / `143,977` bytes |
| Checkpoint `.joblib` | `tier2_tfidf_text.joblib`, `tier2_tfidf_meta.joblib`, `tier2_tfidf_meta_balanced.joblib` | Đều lưu trong [id14_outputs/](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/) kèm SHA-256 |
| Nhật ký thực nghiệm (17 cột §16) | [nhat_ky_thuc_nghiem.csv](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/nhat_ky_thuc_nghiem.csv) | `5,528` bytes (`9` dòng: 3 baseline quy tắc/dummy trên `val` + OOF & `val` của 3 bản LR) |
| Biểu đồ chẩn đoán trên `val` | [tier2_baseline_val_diagnostics.png](file:///d:/VS%20CODE/DS317/khánh/id14_outputs/tier2_baseline_val_diagnostics.png) | `266,606` bytes (ROC, PR, Calibration, So sánh cột) |

---

## 3. Kết quả thực nghiệm trên OOF & Validation (chấm bằng Harness Task 13, lớp dương = `Gia`)

### 3.1 Bảng tổng hợp các mô hình (Mục 10.1)

| Mô hình / Tập chấm | Accuracy | Precision (`Gia`) | Recall (`Gia`) | `F1_Gia` | `F1_That` | **Macro-F1** | Balanced Acc | MCC | ROC-AUC | PR-AUC | **FPR tố oan** (`That→Gia`) | Brier | ECE | S_perf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Rule-VP` (`VP == 'N'`, suy biến) `[Val]` | `0.26658` | `0.00000` | `0.00000` | `0.00000` | `0.42094` | `0.21047` | `0.50000` | `0.00000` | `0.50000` | `0.73342` | `0.00000` | `0.73342` | `0.73342` | `0.40274` |
| `Dummy` (toàn `Gia`) `[Val]` | `0.73342` | `0.73342` | `1.00000` | `0.84621` | `0.00000` | `0.42311` | `0.50000` | `0.00000` | `0.50000` | `0.73342` | **`1.00000`** | `0.26658` | `0.26658` | `0.47956` |
| `Rule-EDA` (`wc >= 40`) `[Val]` | `0.58380` | `0.79554` | `0.58214` | `0.67231` | `0.42977` | **`0.55104`** | `0.58525` | `0.15119` | `0.58525` | `0.76958` | `0.41164` | `0.41620` | `0.41620` | `0.57009` |
| `LR (a) Text-only` `[OOF]` | `0.76820` | `0.78116` | `0.95016` | `0.85741` | `0.38080` | `0.61910` | `0.60880` | `0.31017` | `0.74800` | `0.87272` | `0.73257` | `0.16281` | `0.01670` | `0.62907` |
| `LR (a) Text-only` `[Val]` | `0.74404` | `0.76420` | `0.94153` | `0.84365` | `0.29482` | **`0.56923`** | `0.57112` | `0.21311` | `0.69927` | `0.84696` | `0.79928` | `0.17640` | `0.02216` | `0.58385` |
| `LR (b) Text+Meta` `[OOF]` | `0.77599` | `0.80047` | `0.92522` | `0.85833` | `0.46502` | `0.66168` | `0.64526` | `0.35757` | `0.76327` | `0.88403` | `0.63470` | `0.15861` | **`0.01459`** | `0.66338` |
| `LR (b) Text+Meta` `[Val]` | `0.74976` | `0.77879` | `0.92018` | `0.84360` | `0.37440` | **`0.60900`** | `0.60054` | `0.26147` | `0.71642` | `0.86095` | `0.71910` | `0.17352` | `0.03053` | `0.61485` |
| `LR (b-bal) Balanced` `[Val]` | `0.70674` | `0.82782` | `0.75775` | `0.79124` | `0.50732` | `0.64928` | `0.66207` | `0.30513` | `0.71674` | `0.86162` | **`0.43361`** | `0.19787` | `0.13979` | `0.65368` |

*(Ghi chú: `Dummy (prior)` cho cùng giá trị phân loại với `Dummy (most_frequent)` ở `t=0.5`, khác biệt ở xác suất `p = 0.7335` giúp `Brier = 0.1955`, `ECE = 0.0001`.)*

### 3.2 Ma trận nhầm lẫn trên `val` (`N = 7,345`: `1,958` Thật, `5,387` Giả)

- **Bản (a) Chỉ văn bản (`t = 0.5`):** `TN = 393`, `FP = 1,565` (`FPR = 79.93%`), `FN = 315`, `TP = 5,072`.
- **Bản (b) Văn bản + Metadata (`t = 0.5`):** `TN = 550`, `FP = 1,408` (`FPR = 71.91%`), `FN = 430`, `TP = 4,957`.
- **Bản (b-bal) Balanced (`t = 0.5`):** `TN = 1,109`, `FP = 849` (`FPR = 43.36%`), `FN = 1,305`, `TP = 4,082`.

### 3.3 Bootstrap CI95 theo cụm sản phẩm (`group_id`, `B = 2,000, seed = 317, 401 cụm`)

- **CI95 đơn trên `val`:**
  - `Rule-EDA (wc >= 40)` `[Macro-F1]`: `0.55104` — CI95 `[0.52168, 0.58131]` (`SE = 0.01506`)
  - `LR (a) Text-only` `[Macro-F1]`: `0.56923` — CI95 `[0.51195, 0.62380]` (`SE = 0.02901`) | `[PR-AUC]`: `0.84696` — CI95 `[0.75310, 0.91728]`
  - `LR (b) Text+Meta` `[Macro-F1]`: `0.60900` — CI95 `[0.55828, 0.66009]` (`SE = 0.02614`) | `[PR-AUC]`: `0.86095` — CI95 `[0.77506, 0.92413]` | `[FPR]`: `0.71910` — CI95 `[0.64579, 0.76468]`
  - `LR (b-bal) Balanced` `[Macro-F1]`: `0.64928` — CI95 `[0.60202, 0.68562]` (`SE = 0.02109`)
- **CI95 ghép cặp giữa các mô hình:**
  - `LR(Text) - Rule(EDA)` `[Macro-F1]`: `+0.01819`, CI95 `[-0.03767, +0.07990]` (`significant = False` — ở ngưỡng `t=0.5`, Text-only chưa vượt hẳn quy tắc độ dài một cách có ý nghĩa thống kê do lệch lớp làm `FPR` tới `79.9%`).
  - `LR(Text+Meta) - LR(Text)`:
    - `Macro-F1`: **`+0.03977`**, CI95 `[+0.02496, +0.05247]` (`significant = True`)
    - `Balanced Acc`: **`+0.02942`**, CI95 `[+0.02117, +0.04160]` (`significant = True`)
    - `PR-AUC`: **`+0.01399`**, CI95 `[+0.00549, +0.02427]` (`significant = True`)
    - `FPR tố oan`: **`-0.08018`**, CI95 `[-0.10311, -0.06440]` (`significant = True`)
  - `LR(Meta-Balanced) - LR(Text+Meta)`:
    - `FPR tố oan`: giảm `-0.28550`, CI95 `[-0.31990, -0.23405]` (`significant = True`), còn chênh `Macro-F1 = +0.04028` chưa vượt ngưỡng ý nghĩa (`[-0.02035, +0.09958]`).

---

## 4. Phân tích chuyên sâu (theo khuyến nghị Task 12 EDA)

1. **Nghịch lý Accuracy & Hiệu chỉnh xác suất (`C7 §3.8, §6.5`):**
   - Với `S1` lệch lớp `73.3% Giả / 26.7% Thật`, mô hình ngây thơ đạt `Accuracy = 73.34%` nhưng tố oan `100%` review Thật. Bản `LR` không tái trọng số giữ được hiệu chỉnh tốt (`ECE = 0.01459` trên OOF, `0.03053` trên Val) rất phù hợp làm đầu vào cho **Task 21 (`cleanlab`)**; khi cần giảm `FPR tố oan`, trượt ngưỡng trên OOF sang `t = 0.65` đạt `Macro-F1 = 0.6891` (`Balanced Acc = 0.6923`, `FPR = 43.73%`) mà không làm méo xác suất như `class_weight="balanced"` (`ECE = 0.13979`).
2. **Kiểm chứng tập con cùng độ dài `20–60` từ (`3,672/7,345` dòng `val`, mục `eda_08`):**
   - Khi cố định khoảng độ dài, `Rule-EDA` giảm mạnh từ `Macro-F1 = 0.5510 -> 0.4637` (`ROC-AUC = 0.5387`), chứng tỏ quy tắc dựa độ dài mất hiệu lực trong dải độ dài chung. Ngược lại, `LR (b) Text+Meta` giữ `ROC-AUC = 0.6957` (`PR-AUC = 0.8895`), và khi thêm xử lý lệch lớp (`LR b-bal`) đạt `Macro-F1 = 0.6226` trên dải 20–60 từ.
3. **Độ tổng quát sang sản phẩm mới & hạn chế cốt lõi của TF-IDF (lý do cần SOTA Task 15–16):**
   - `ROC-AUC` của `LR(Text)` giảm từ `0.7480` (OOF) xuống `0.6993` (Val), và `LR(Text+Meta)` giảm từ `0.7633` (OOF) xuống `0.7164` (Val). Kiểm tra top hệ số (Cell 14) cho thấy TF-IDF học mạnh các **danh từ sản phẩm đặc thù của tập train** (`earbuds -5.678`, `mouse -5.052`, `controller -4.514`, `speaker +2.808`, `diffuser +2.727`, `gloves +2.364`) — vốn không xuất hiện lại ở `401` sản phẩm độc lập trên `val`.
   - Đánh giá tổng hợp cấp sản phẩm (`401` sản phẩm trên `val`) cho thấy khi gom trung bình xác suất/biểu quyết theo từng sản phẩm, `LR (b) Text+Meta` đạt `Prod ROC-AUC = 0.8563`, `LR (b-bal)` đạt `Prod Macro-F1 = 0.7570` (`FPR = 38.46%`), gợi ý tín hiệu tích luỹ ở cấp sản phẩm/cụm (liên kết trực tiếp với hướng Graph/Behavioral trong Task 15) mạnh hơn đáng kể so với xét từng review đơn lẻ.
   - Dù đã tối ưu ngưỡng hoặc dùng `balanced`, baseline tuyến tính vẫn còn `FPR tố oan ≥ 43%` (hoặc Recall tụt xuống `44.7%` ở `t = 0.85`), cách xa KPI-02 (`Recall_Gia ≥ 0.80`) và KPI-03 (`tố oan ≤ 15%`), khẳng định sự cần thiết của mô hình Transformer/DL/Graph ở các bước tiếp theo.

---

## 5. Danh mục nghiệm thu Task [14]

- [x] Baseline nghiệp vụ trên `val (S1)`: kiểm chứng quy tắc `VP = N` suy biến do `VP` trống 100%; bổ sung đối chứng `Dummy` (`most_frequent`, `prior`) và quy tắc thay thế hợp lệ `Rule-EDA (wc >= 40)`.
- [x] Baseline mô hình đơn giản Tầng 2 (`TF-IDF + LR`): chạy đủ 2 bản **(a) chỉ văn bản** và **(b) văn bản + metadata hợp lệ của `S1`** (`review_title`, `n_helpful`, `n_photos`, độ dài), kèm bản đối chứng `class_weight="balanced"`; sinh OOF 5-fold theo `fold` và fit toàn `train` chấm `val`.
- [x] Lưu đủ file OOF và `val` (`.parquet`) cho Task 18, 20, 21, 22, 26; ghi đầy đủ các dòng vào `nhat_ky_thuc_nghiem.csv` đúng 17 cột §16; giữ nguyên output và biểu đồ trong notebook [ID_14_baseline_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_14_baseline_t2.ipynb).
