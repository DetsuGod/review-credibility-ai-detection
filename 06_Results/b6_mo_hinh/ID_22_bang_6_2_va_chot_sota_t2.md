# [Task 22 — Bản v1] Bảng 6.2 & Đối chiếu Tái lập Tầng 2 trên `v1_opspam` và `v1_deception`

> **Cập nhật 06/12/2026 (`KE_HOACH_DOI_DU_LIEU_T2.md`, Plan §6 / §6.2 / §15):** thay thế hoàn toàn số liệu `v0` trước đây bằng kết quả chạy thực tế trên hai benchmark tách biệt **`v1_opspam`** và **`v1_deception`** với cùng `seed = 317`, chế độ **thuần văn bản 100% (`feature_mode="text_only"`, qua `src.serve.preprocess.preprocess`)**, **không** dùng `polarity` hay metadata S1 làm đặc trưng (`polarity` chỉ dùng cho phân tầng bootstrap & tách lỗi).

- **Người thực hiện:** Khánh
- **Mã nguồn chuẩn hóa:** [repro_v1.py](../../03_SourceCode/src/models/tier2/repro_v1.py) (`src.models.tier2.repro_v1`), [data_utils.py](../../03_SourceCode/src/models/tier2/data_utils.py) (`load_v1_tier2_split`), [features.py](../../03_SourceCode/src/models/tier2/features.py)
- **Notebook kiểm chứng:** [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](../../03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb)
- **Artifact đầu ra:** [tier2_task22_v1_summary.json](./id22_outputs/tier2_task22_v1_summary.json), [t22_v1_benchmark_summary.csv](./id22_outputs/t22_v1_benchmark_summary.csv), [t22_v1_bootstrap_vs_t14.csv](./id22_outputs/t22_v1_bootstrap_vs_t14.csv), [t22_v1_cross_domain_and_ott4fold.csv](./id22_outputs/t22_v1_cross_domain_and_ott4fold.csv), [t22_v1_diagnostics.png](./id22_outputs/t22_v1_diagnostics.png)
- **Ghi chú dữ liệu & chống rò rỉ:**
  - `v1_opspam` (`S1`): `train = 959` (`Gia=480, That=479`, SHA-256 `6211af39f0e0df82`), `val = 319` (`Gia=160, That=159`, SHA-256 `bf061ad1f0e0df82`), 5-fold theo `fold` gốc (`folds [1,2,4,5]` và fold `3` giữ làm `test` — **tuyệt đối không mở `test.parquet`**).
  - `v1_deception`: `train = 1,701` (`Gia=982, That=719`, SHA-256 `41afa5eb5e9a`), `val = 566` (`Gia=327, That=239`; domain: `hotel=375`, `doctor=111`, `restaurant=80`, SHA-256 `31021d0cef28`).
  - Bootstrap phân tầng `B = 2,000, seed = 317`: `16` tầng (`entity × y_t2 × polarity`) trên `v1_opspam` và `8` tầng (`domain × y_t2 × polarity`) trên `v1_deception`.

---

## 1. Bảng 6.2 tổng hợp trên `v1_opspam` (`S1`: `train = 959`, `val = 319`, ngưỡng mặc định `0.50`)

| Mã PP | Mô hình (Thuần văn bản `text_only`) | OOF Macro-F1 | Val Macro-F1 | Val CI95 | Δ vs T14 (CI95) | Có ý nghĩa vs T14? | Val ROC-AUC | Val PR-AUC | Val FPR (`That→Gia`) | Val ECE | Neg / Pos F1 | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T14` | **Baseline TF-IDF+LR (`text_only`)** | — | **0.8527** | — | `0.0000` (Mốc) | Mốc | **0.9149** | **0.9142** | **15.09%** | 0.2499 | — | 0.00 |
| `#2a` | `Hybrid CalibLinearSVC` | **0.8643** | **0.8483** | `[0.8091, 0.8835]` | `-0.0044` `[-0.0377, +0.0276]` | Không | 0.9101 | 0.9036 | 23.90% | 0.0712 | `0.8341` / `0.8620` | 19.67 |
| `#4` | `Multi-View + Stacking` | 0.8602 | 0.8240 | `[0.7848, 0.8646]` | `-0.0287` `[-0.0584, -0.0001]` | Có (thấp hơn) | 0.9010 | 0.8992 | 22.64% | **0.0604** | `0.8035` / `0.8437` | 93.68 |
| `#2b` | `Hybrid LightGBM` | 0.8550 | 0.8082 | `[0.7668, 0.8491]` | `-0.0445` `[-0.0790, -0.0098]` | Có (thấp hơn) | 0.8910 | 0.8948 | 24.53% | 0.1037 | `0.7847` / `0.8311` | 31.50 |
| `#6` | `Inductive Attr-Attn` (thuần văn bản) | 0.8422 | 0.8025 | `[0.7642, 0.8432]` | `-0.0502` `[-0.0846, -0.0188]` | Có (thấp hơn) | 0.9051 | 0.9107 | **18.87%** | 0.0903 | `0.8176` / `0.7874` | 20.24 |
| `#3` | `PosAtt-BiLSTM` (scratch CPU) | 0.6946 | 0.7523 | `[0.7082, 0.7962]` | `-0.1003` `[-0.1473, -0.0533]` | Có (thấp hơn) | 0.8336 | 0.8200 | 25.79% | 0.1098 | `0.7044` / `0.7999` | 288.78 |
| `#5` | `Aspect-CNN-LSTM` (scratch CPU) | 0.5500 | 0.6297 | `[0.5787, 0.6786]` | `-0.2230` `[-0.2772, -0.1702]` | Có (thấp hơn) | 0.6533 | 0.6376 | 40.25% | 0.2442 | `0.5743` / `0.6809` | 60.32 |

> **Nhận xét `v1_opspam`:** Trên tập miền đơn (`hotel`) cỡ vừa (`959` train), `Task 14 TF-IDF+LR(text_only)` đạt `Val Macro-F1 = 0.8527` và `PP #2a Hybrid CalibLinearSVC` bám sát tương đương về mặt thống kê (`0.8483`, `CI95 = [-0.0377, +0.0276]`) trong khi giảm `ECE` từ `0.2499` xuống `0.0712`. Tuy nhiên không có mô hình ML/DL scratch nào bứt phá rõ trên `v1_opspam`, và `FPR` đều > `15%`.

---

## 2. Bảng 6.2 tổng hợp trên `v1_deception` (`train = 1,701`, `val = 566`, ngưỡng mặc định `0.50`)

| Mã PP | Mô hình (Thuần văn bản `text_only`) | OOF Macro-F1 | Val Macro-F1 | Val CI95 | Δ vs T14 (CI95) | Có ý nghĩa vs T14? | Val ROC-AUC | Val PR-AUC | Val FPR (`That→Gia`) | Val ECE | `hotel` / `rest.` / `doctor` F1 | Neg / Pos F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T14` | **Baseline TF-IDF+LR (`text_only`)** | — | 0.7508 | — | `0.0000` (Mốc) | Mốc | 0.8873 | 0.9122 | 47.70% | 0.1876 | — | — |
| `#2a` | **`Hybrid CalibLinearSVC`** | **0.8313** | **0.8079** | `[0.7752, 0.8395]` | **`+0.0571`** `[+0.0217, +0.0917]` | **Có (vượt trội)** | **0.8936** | **0.9216** | 28.03% | 0.1134 | **0.8017** / 0.8614 / 0.7755 | **0.7690** / **0.8275** |
| `#4` | `Multi-View + Stacking` | 0.8167 | 0.7894 | `[0.7551, 0.8213]` | `+0.0386` `[-0.0029, +0.0788]` | Không | 0.8663 | 0.8895 | **22.18%** | **0.0541** | 0.7619 / 0.8875 / **0.8024** | 0.7152 / 0.8256 |
| `#2b` | `Hybrid LightGBM` | 0.8183 | 0.7882 | `[0.7540, 0.8203]` | **`+0.0374`** `[+0.0014, +0.0751]` | **Có (vượt trội)** | 0.8834 | 0.9109 | 27.20% | 0.0779 | 0.7711 / **0.8999** / 0.7544 | 0.7411 / 0.8103 |
| `#6` | `Inductive Attr-Attn` (thuần văn bản) | 0.8119 | 0.7839 | `[0.7486, 0.8170]` | `+0.0331` `[-0.0035, +0.0717]` | Không | 0.8649 | 0.8915 | 23.01% | 0.0590 | 0.7673 / 0.8375 / 0.7912 | 0.7614 / 0.7951 |
| `#3` | `PosAtt-BiLSTM` (scratch CPU) | 0.7332 | 0.7602 | `[0.7247, 0.7956]` | `+0.0095` `[-0.0306, +0.0497]` | Không | 0.8377 | 0.8703 | 41.00% | 0.1081 | 0.7586 / 0.8614 / 0.6687 | 0.7178 / 0.7806 |
| `#5` | `Aspect-CNN-LSTM` (scratch CPU) | 0.6407 | 0.6427 | `[0.6009, 0.6792]` | `-0.1081` `[-0.1533, -0.0636]` | Có (thấp hơn) | 0.6658 | 0.6858 | 55.65% | 0.1960 | 0.6504 / 0.6313 / 0.6122 | 0.5746 / 0.6750 |

> **Nhận xét `v1_deception`:** Khi chuyển sang đa lĩnh vực (`hotel + restaurant + doctor`) và lệch lớp (`Gia 57.7%`), `TF-IDF+LR(text_only)` bị đẩy `FPR` lên tới `47.70%` (`Macro-F1 = 0.7508`). Ngược lại, **4/6 mô hình Task 22 vượt điểm chuẩn Task 14**: `PP #2a Hybrid CalibLinearSVC` (`0.8079`, `+0.0571` có ý nghĩa thống kê) và `PP #2b Hybrid LightGBM` (`0.7882`, `+0.0374` có ý nghĩa thống kê) cải thiện rõ cả F1 lẫn cân bằng precision/recall (`FPR` giảm xuống `27%–28%`), còn `PP #4 Multi-View+Stacking` đạt `FPR` thấp nhất (`22.18%`), `ECE` tốt nhất (`0.0541`), và dẫn đầu ở miền `doctor` (`0.8024`).

---

## 3. Đối chiếu chuẩn bài báo gốc (Ott 4-fold `train+val` sạch & 1,600 dòng tham chiếu) + Kiểm tra Chéo Lĩnh vực

1. **Về đối chiếu 1,600 dòng công khai (tham chiếu lịch sử trước ngày 05/12/2026):** hai file [ott_ml_cv_results.csv](./id22_outputs/ott_ml_cv_results.csv) (`Ott Baseline TF-IDF+LinearSVC` `5-fold StratifiedCV`: Acc `0.8888`, Macro-F1 `0.8887`; `Hybrid CalibLinearSVC`: Macro-F1 `0.8574`) và [ott_public_benchmark_results.csv](./id22_outputs/ott_public_benchmark_results.csv) (`Melleng 2023 LR Stacking 8:2`: Acc `0.8875`, Macro-F1 `0.8875`; `PosAtt-BiLSTM` CPU `8:2`: `0.7585`; `Bathla CNN-LSTM` CPU `8:2`: `0.6995`) đã đối chiếu kiến trúc trên Ott Corpus `1,600` review. Theo `KE_HOACH_DOI_DU_LIEU_T2.md`, do 5-fold toàn cục chạm `fold 3` (`test`), kết quả 1,600 dòng này **chỉ giữ làm bảng đối chiếu bài báo** và **không** dùng để chọn mô hình.
2. **Đối chiếu 4-fold `train+val` sạch trên `v1_opspam` (`folds [1, 2, 4, 5]`, `N = 1,278`) & Cross-Domain Transfer (`Train v1_opspam -> Chấm phần ngoài OpSpam trong v1_deception val, N = 247`):**

| Mã PP | OTT 4-fold `train+val` sạch (`N=1,278`) | Cross-Domain All (`N=247`) Macro-F1 / AUC / FPR | Cross-Domain `Rest+Doc` (`N=191`) Macro-F1 / AUC | `Restaurant` (`N=80`) F1 | `Doctor` (`N=111`) F1 | `Hotel Emp` (`N=56`, 100% `Gia`) F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `#2a` `Hybrid CalibLinearSVC` | **`0.8713 ± 0.0227`** | **`0.7061`** / `0.7653` / `38.75%` | **`0.7632`** / `0.8437` | **`0.8485`** | 0.6820 | 0.3778 |
| `#4` `Multi-View + Stacking` | `0.8596 ± 0.0326` | `0.6842` / `0.7697` / `36.25%` | `0.7512` / **`0.8536`** | `0.8369` | 0.6711 | 0.3488 |
| `#6` `Inductive Attr-Attn` | `0.8488 ± 0.0350` | `0.6401` / `0.7299` / `22.50%` | `0.6803` / `0.7516` | `0.8122` | 0.5853 | 0.3488 |
| `#2b` `Hybrid LightGBM` | `0.8454 ± 0.0342` | `0.6730` / **`0.7702`** / `33.75%` | `0.7487` / `0.8378` | `0.8232` | **`0.6873`** | 0.3253 |
| `#3` `PosAtt-BiLSTM` | `0.7448 ± 0.0212` | `0.6488` / `0.7600` / **`13.75%`** | `0.6583` / `0.7500` | `0.8344` | 0.5315 | **`0.3846`** |
| `#5` `Aspect-CNN-LSTM` | `0.5289 ± 0.0810` | `0.5172` / `0.5745` / `40.00%` | `0.5182` / `0.5592` | `0.5747` | 0.4774 | 0.3563 |

- **Khoảng cách bài gốc vs S1 sạch & chéo miền:**
  - Khi bỏ `fold 3` (giảm từ 5-fold xuống 4-fold `train+val`, mỗi vòng train còn ~959 mẫu), `Hybrid CalibLinearSVC` (`0.8713 ± 0.0227`) và `Multi-View + Stacking` (`0.8596 ± 0.0326`) tiệm cận sát báo cáo 5-fold toàn phần trên Ott (`Acc 0.8875–0.896` cho LinearSVC / RF Stacking `F1 0.891`), với độ sụt nhẹ ~1.5–2.8 điểm % do ít hơn 1 fold train.
  - Hai mạng học sâu train-from-scratch trên CPU (`PosAtt-BiLSTM 0.7448`, `Aspect-CNN-LSTM 0.5289`) tụt sâu so với số bài báo gốc dùng pretrained embeddings (`Chen 2025 Word2Vec 300d: Acc 88.75% / F1 89.22%`; `Bathla 2022 GloVe + Aspect-SentiWordNet: Acc 95.5% / F1 87.0%`) — xác nhận trực diện rằng **DL thuần văn bản train từ đầu không đủ dữ liệu/năng lực biểu diễn ở cỡ ~959–1,701 mẫu**.
  - Khi đưa mô hình train trên `v1_opspam` (`hotel` MTurk) sang `v1_deception` ngoài OpSpam (`N=247`), `Macro-F1` tụt từ `0.8483` xuống `0.7061` (`PP #2a`), trong đó `restaurant` giữ khá (`0.8485`), `doctor` giảm còn `0.6820`, và lát cắt `hotel employee` (`N=56`, toàn bộ đều là nhãn `Gia`) chỉ đạt `0.3778` do văn phong chuyên viên khách sạn khác biệt hoàn toàn với người viết thuê MTurk.

---

## 4. Chốt hướng tiếp theo sang Task 23 & Task 32

1. **Ứng viên ML/DL tốt nhất ở mốc Task 22 (`v1`):**
   - **#1 Nhánh ML/Hybrid:** **`PP #2a: Hybrid CalibLinearSVC`** (`Val Macro-F1 = 0.8483` trên `v1_opspam`; dẫn đầu **`0.8079`** trên `v1_deception`, vượt T14 `+0.0571` có ý nghĩa thống kê, cross-domain `0.7061`, chỉ mất `19.7s–25.5s` CPU).
   - **#2 Nhánh Ensembling/Calibration:** **`PP #4: Multi-View + Stacking`** (`ECE = 0.0604 / 0.0541` thấp nhất cả 2 benchmark, `FPR = 22.18%` thấp nhất trên `v1_deception`, `doctor F1 = 0.8024`).
   - **#3 Nhánh GBDT & Attention:** **`PP #2b: Hybrid LightGBM`** (`v1_deception = 0.7882`, `restaurant = 0.8999`) và **`PP #6: Inductive Attr-Attn`** (`v1_opspam FPR = 18.87%`).
2. **Khoảng trống còn lại để Task 23 (Pretrained Transformer Kaggle) & Task 32 xử lý:**
   - Ở ngưỡng mặc định `0.50`, chưa mô hình ML/DL thuần văn bản nào đạt đồng thời `Macro-F1` cao và **`KPI-03: FPR_to_oan ≤ 15%`** (thấp nhất hiện là `18.87%` trên `v1_opspam` và `22.18%` trên `v1_deception`).
   - Toàn bộ các artifact `.parquet` dự đoán OOF/Val (`local_parquets/`) và checkpoint `.joblib` (`local_checkpoints/`) được lưu cục bộ (đẩy Drive khi cần, **không** commit vào Git) sẵn sàng để ghép kiểm tra với nhánh Pretrained Transformer (`DeBERTa-v3` / `RoBERTa`) ở **Task 23 & Task 32**.
