# Phiếu tái lập Tầng 2 — Phương pháp #6 (Inductive Thuần Văn Bản): `Inductive Attribute–Attention DL + Focal BCE` (rút gọn từ Jain & Jain, RRRAI 2026)

- **Mã phương pháp (Bảng 6.2):** `#6` (Biến thể rút gọn **Inductive 100% thuần văn bản** từ Jain & Jain 2026)
- **Người phụ trách:** Khánh (Chạy đầy đủ trên `v1_opspam` & `v1_deception` trong Task 22 bản `v1` → mở rộng Optuna ở Task 32)
- **Bài báo gốc:** Jain, R., & Jain, A. K. (2026). *Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection*. Proceedings of RRRAI 2026, AISR vol. 210, tr. 163–174. DOI: `https://doi.org/10.2991/978-94-6239-723-1_15` (`Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài biến thể rút gọn Inductive an toàn theo bài bằng PyTorch** (bài báo dùng DGL trên `FraudYelpDataset` và không công bố link GitHub).
- **Module chuẩn hóa & chạy bản `v1`:** [attr_temporal_inductive.py](../../../03_SourceCode/src/models/tier2/attr_temporal_inductive.py) & [repro_v1.py](../../../03_SourceCode/src/models/tier2/repro_v1.py) (`InductiveAttrAttnNet`, `InductiveAttrClassifier`, `FocalBCELoss`), kiểm chứng trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](../../../03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb).

---

## 2. Cấu hình trong bài báo gốc
- **Attribute Encoder:** 32 đặc trưng hành vi-văn bản từ `SpEagle` (Bảng 3 bài báo) qua MLP 2 tầng (`hidden=128`, ReLU).
- **RelGNN (R-GCN):** 2 tầng GNN (`hidden=128`, `dropout=0.3`, LayerNorm) trên 3 quan hệ đồ thị `R-U-R`, `R-S-R`, `R-T-R`.
- **Temporal / Burst GRU:** GRU (`hidden=128`) trên chuỗi cửa sổ thời gian `{1, 2, 3}` tháng (YelpChi) hoặc `{7, 14, 30}` ngày (YelpNYC).
- **Attention Fusion + Weighted BCE / Focal Loss:** hợp nhất 3 nhánh qua attention → MLP + Sigmoid; `pos_weight = 5.9` (YelpChi lệch `1:5.9`), optimizer `Adam` (`lr=1e-3, wd=1e-4`), `200 epoch`, early stopping `patience=20`, `5 seed`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do (QUAN TRỌNG VỀ CHỐNG RÒ RỈ)

| Điểm khác biệt bắt buộc | Lý do kỹ thuật & Tuân thủ quy tắc chống rò rỉ (`06/12/2026`) |
|---|---|
| **CẤM dùng cạnh đồ thị `R-S-R / R-T-R` & bỏ toàn bộ metadata/`polarity` (`feature_mode="text_only"`)** | Trong `v1_opspam` & `v1_deception`, mọi cột metadata (`vp`, `rating`, `review_date`, `product_id`, `review_title`) và `polarity` đều bị loại khỏi đầu vào theo `KE_HOACH_DOI_DU_LIEU_T2.md`. Cắt bỏ đồ thị & chuỗi timestamp giúp mô hình hoàn toàn inductive theo từng review độc lập. |
| **Cài kiến trúc `InductiveAttrAttnNet` 2 nhánh thuần văn bản + Soft Attention Gate + `FocalBCELoss`** | Giữ nguyên cơ chế **Attribute Encoder + Attention Fusion + Weighted Focal BCE** của Jain & Jain (2026) trên 2 nhánh văn bản từ `src.serve.preprocess.preprocess`: (1) Nhánh `Lexical` (`SVD lex_svd_dim=64`) và (2) Nhánh `PsyLing` (`22` đặc trưng tâm lý-ngôn ngữ + SpLite), `hidden_dim=64, dropout=0.3, lr=1.5e-3, epochs=16, focal_gamma=1.0`. |
| **Tự động chỉnh `pos_weight` theo phân phối lớp từng benchmark** | Giữ `pos_weight=None` trên `v1_opspam` (cân bằng `480/479`) và đặt `pos_weight = n_that/n_gia = 719/982 ≈ 0,732` trên `v1_deception` (lệch lớp `57,7% Giả / 42,3% Thật`), giúp kiểm soát `FPR tố oan` và hiệu chuẩn xác suất (`ECE`). |
| **Kiểm thử bất biến không rò rỉ (`test_tier2_models.py` & `test_task22_repro_v1.py`)** | Hoán đổi/làm bẩn cột ngoài văn bản xác nhận xác suất đầu ra bất biến (`max |Δp| ≤ 1e-6`), đồng thời chặn mở `test.parquet`. |

---

## 4. Bảng đối chiếu kết quả (`v1` Task 22 — Bản mới 06/12/2026)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc / Baseline | Kết quả nhóm (đã chạy thật, `seed=317`) | Ghi chú & Giải thích |
|---|---|---|---|---|
| **YelpChi (`DGL FraudYelpDataset`, `45.954` review)** — Full `Attr + RelGNN + Temporal GRU` | Acc / Prec / Recall / F1 | **Acc `95,2%` \| Prec `0,973` \| Recall `0,798` \| F1 `0,832`** | *(Không dùng phần đồ thị `R-S-R` trên `v1` vì dữ liệu chỉ xét từng review độc lập)* | Kế thừa cơ chế **Attention Fusion** & **Weighted Focal BCE**. |
| **`v1_opspam` OTT 4-fold sạch (`folds [1,2,4,5]`, `N=1.278`)** | Mean Macro-F1 ± std | *Kiểm tra 4-fold không chạm `fold 3`* | **`0,8488 ± 0,0350`** *(Acc TB `0,8489`)* | Ổn định gần sát `PP #4` trên 4-fold sạch. |
| **`v1_opspam` (`N=959 train / 319 val`, `text_only`, CPU `20,24s`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,8527` \| FPR `15,09%` \| ECE `0,2499`* | **OOF `0,8422` \| Val `0,8025` (`CI95 [0,7642, 0,8432]`) \| BalAcc `0,8025` \| AUC `0,9051` \| PR-AUC `0,9107` \| FPR `18,87%` \| ECE `0,0903`** | Đạt **`FPR = 18,87%` thấp nhất cả nhóm trên `v1_opspam`**, giảm `ECE` từ `0,2499 → 0,0903`; nhưng Macro-F1 thấp hơn T14 (`Δ=-0,0502`, `sig=True`). Neg/Pos F1: `0,8176 / 0,7874`. |
| **`v1_deception` (`N=1.701 train / 566 val`, `text_only`, CPU `26,97s`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,7508` \| FPR `47,70%` \| ECE `0,1876`* | **OOF `0,8119` \| Val `0,7839` (`CI95 [0,7486, 0,8170]`) \| BalAcc `0,7855` \| AUC `0,8649` \| PR-AUC `0,8915` \| FPR `23,01%` \| ECE `0,0590`** | Giảm hơn một nửa tỷ lệ tố oan so với T14 (`47,70% → 23,01%`) và giữ `ECE = 0,0590` rất tốt (`Δ=+0,0331`, `CI95=[-0,0035, +0,0717]`). Domain: `hotel 0,7673` / `rest 0,8375` / `doctor 0,7912`. |
| **Cross-Domain (`Train v1_opspam → Non-OpSpam v1_deception val, N=247`)** | Macro-F1 / AUC / FPR | *Kiểm tra tổng quát chéo miền* | **`0,6401` \| `AUC 0,7299` \| `FPR 22,50%`** (`Rest+Doc 0,6803`, `Rest 0,8122`, `Doc 0,5853`, `Hotel Emp 0,3488`) | Giữ được `FPR = 22,50%` khá kiềm chế khi sang miền mới, nhưng giảm recall/F1 ở miền `doctor`. |
| **Task 32 Optuna#50 (`v1_opspam` & `v1_deception`, `text_only`)** | Val Macro-F1 / AUC / FPR / Attention | *T14: `0,8527` (`opspam`), `0,7508` (`deception`)* | **`v1_opspam`: OOF `0,8236` \| Val `0,8432` (`AUC 0,9039`, `FPR 17,61%`, `w=[0,715; 0,285]`)**<br>**`v1_deception`: OOF `0,8032` \| Val `0,8192` (`Δ=+0,0684` vs T14 `sig=True`, **`FPR 16,32%`**, `rest 0,9250`, `w=[0,792; 0,208]`)** | **Xếp #2 toàn Task 32 trên cả 2 bộ**, `OTT 4-fold = 0,8466 ± 0,0068` ổn định nhất theo fold, đạt `FPR` thấp nhất `v1_deception` (`16,32%`), được chọn vào **Top-2 Task 39**. |

- **Artifact Task 22 & 32 (`v1`):** `tier2_task22_v1_summary.json`, `tier2_task32_v1_summary.json`, `optuna_trials_v1_*_pp6_attr.csv`; `.joblib` khóa SHA-256 trong `05_Model/tier2/checkpoint_lock.json` (`3f0e473da90e` / `59d324108962`).
