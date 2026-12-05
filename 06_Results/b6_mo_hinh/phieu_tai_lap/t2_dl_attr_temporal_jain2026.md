# Phiếu tái lập Tầng 2 — Phương pháp #6 (Metadata S1 Inductive): `Inductive Attribute–Attention DL + Focal BCE` (rút gọn từ Jain & Jain, RRRAI 2026)

- **Mã phương pháp (Bảng 6.2):** `#6` (Phương án mở rộng/dự phòng cho Bản (b) Văn bản + Metadata `S1` ở dạng **Inductive thuần túy**)
- **Người phụ trách:** Khánh (Chốt quy chuẩn chống rò ở Task 22 → **cài hoàn chỉnh & chạy đủ 100% trên `S1` ở Task 32**)
- **Bài báo gốc:** Jain, R., & Jain, A. K. (2026). *Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection*. Proceedings of RRRAI 2026, AISR vol. 210, tr. 163–174. DOI: `https://doi.org/10.2991/978-94-6239-723-1_15` (`Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài biến thể rút gọn Inductive an toàn theo bài bằng PyTorch** (bài báo dùng DGL trên `FraudYelpDataset` và không công bố link GitHub).
- **Module hoàn chỉnh (Task 32):** `03_SourceCode/src/models/tier2/attr_temporal_inductive.py` (`InductiveAttrAttnNet`, `InductiveAttrAttnClassifier`, `FocalBCELoss`), chạy đầy đủ `5-fold OOF` + full-train + `val` trong `03_SourceCode/notebooks/ID_32_t2_ml_dl_optuna.ipynb`.

---

## 2. Cấu hình trong bài báo gốc
- **Attribute Encoder:** 32 đặc trưng hành vi-văn bản từ `SpEagle` (Bảng 3 bài báo) qua MLP 2 tầng (`hidden=128`, ReLU).
- **RelGNN (R-GCN):** 2 tầng GNN (`hidden=128`, `dropout=0.3`, LayerNorm) trên 3 quan hệ đồ thị `R-U-R`, `R-S-R`, `R-T-R`.
- **Temporal / Burst GRU:** GRU (`hidden=128`) trên chuỗi cửa sổ thời gian `{1, 2, 3}` tháng (YelpChi) hoặc `{7, 14, 30}` ngày (YelpNYC).
- **Attention Fusion + Weighted BCE / Focal Loss:** hợp nhất 3 nhánh qua attention → MLP + Sigmoid; `pos_weight = 5.9` (YelpChi lệch `1:5.9`), optimizer `Adam` (`lr=1e-3, wd=1e-4`), `200 epoch`, early stopping `patience=20`, `5 seed`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do (QUAN TRỌNG VỀ CHỐNG RÒ RỈ)

| Điểm khác biệt bắt buộc | Lý do kỹ thuật & Tuân thủ quy tắc chống rò rỉ |
|---|---|
| **CẤM dùng cạnh đồ thị `R-S-R` / `R-T-R` nối các review cùng `asin` xuyên tập hoặc theo thời gian chiến dịch S1** | `S1` gán nhãn Giả/Thật **ở mức sản phẩm (`asin`)** (`0/1.898` sản phẩm có cả 2 nhãn) và không có `asin` giao nhau giữa `train / val / test`. Đồng thời `review_date` thô có AUC `0,70` theo luật lấy mẫu chiến dịch (`NGUON.md`). Do đó bắt buộc cắt bỏ nhánh RelGNN và chuỗi timestamp xuyên mẫu để tránh rò rỉ split. |
| **Cài kiến trúc `InductiveAttrAttnNet` 3 nhánh + Soft Attention Gate + `FocalBCELoss`** | Giữ đúng tinh thần **Attribute Encoder + Attention Fusion + Weighted/Focal BCE** của Jain & Jain (2026) trên các đặc trưng review-level **hoàn toàn inductive**: (1) Nhánh `Lexical` (`SVD-96`), (2) Nhánh `PsyLing` (`22` đặc trưng tâm lý-ngôn ngữ + SpLite), và (3) Nhánh `MetaS1` (`review_title`, `n_helpful`, `n_photos`, độ dài, cờ khuyết thiếu cho bản `text_meta` — bỏ nhánh này ở bản `text_only`). |
| **Đảo `pos_weight` cho phù hợp lệch lớp ngược của `S1` (`pos_weight = 0.45`, `focal_gamma = 1.0`, `16 epoch`)** | Trên YelpChi của bài gốc lớp giả là thiểu số (`1:5.9` → `pos_weight=5.9`), còn trên `S1` lớp Giả chiếm đa số `73,3%` (`26,7% Thật`). Vì vậy đặt `pos_weight = 0.45` với `gamma = 1.0` giúp mô hình không bị kéo về đoán toàn Giả (`FPR` giảm mạnh từ `~72–80%` xuống `43,72%`). |
| **Kiểm thử bất biến không rò rỉ (`test_tier2_models.py`)** | Bộ kiểm thử hoán đổi/bẩn hóa các cột cấm `vp`, `rating`, `product_id`, `review_date` xác nhận đầu ra xác suất không thay đổi quá `1e-6`. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Task 32 S1)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (đã chạy thật 100% `S1`) | Ghi chú & Giải thích |
|---|---|---|---|---|
| **YelpChi (`DGL FraudYelpDataset`, `45.954` review)** — Full `Attr + RelGNN + Temporal GRU` | Acc / Prec / Recall / F1 | **Acc `95,2%` \| Prec `0,973` \| Recall `0,798` \| F1 `0,832`** | *(Không chạy lại dạng transductive trên S1 do đồ thị `R-S-R` vi phạm phân tách `asin`)* | Tham khảo trực tiếp cơ chế **Attention Fusion** & **Weighted Focal BCE**. |
| **S1 `val` (Task 32 — PP `#6` Inductive Attr-Attn DL, Bản a `text_only`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_only`: `0,56923 / 0,57112 / 79,93% / 0,84696`* | **OOF `0,67230` \| Val `0,63871` \| BalAcc `0,64261` \| FPR `50,20%` \| PR-AUC `0,85730` \| ROC-AUC `0,71247` \| ECE `0,16046`** | Chạy OOF `184,9s`, Val `53,0s` CPU; **vượt T14 có ý nghĩa thống kê (`Δ=+0,06947`, `CI95=[+0,0205, +0,1112]`, `Sig=True`, `ΔFPR=-29,72%`)**. |
| **S1 `val` (Task 32 — PP `#6` Inductive Attr-Attn DL, Bản b `text_meta`)** | Macro-F1 / BalAcc / FPR / PR-AUC / ECE | *Tham chiếu T14 `text_meta`: `0,60900 / 0,60054 / 71,91% / 0,86095`* | **OOF `0,68120` \| Val `0,65506` \| BalAcc `0,66604` \| FPR `43,72%` \| PR-AUC `0,86931` \| ROC-AUC `0,73157` \| ECE `0,16213`** | Chạy OOF `238,0s`, Val `26,8s` CPU. **Đạt điểm #1 toàn bộ Task 32 trên `S1 val`** (`Val@t*=0,65615`, giảm `FPR -28,19%`); trọng số attention trung bình: `Lexical=0,531`, `MetaS1=0,274`, `PsyLing=0,194`. Chênh so với bài gốc `0,832` phản ánh đúng ranh giới bài toán inductive thuần túy trên 100% review `5 sao` không có đồ thị người dùng/sản phẩm. **Khuyến nghị Top-1 sang Task 39 (`5 seed`)**. |

- **Artifact Task 32:** Checkpoints `t2_inductive_attr_attn_{text,meta}.joblib`; xác suất `oof_t2_inductive_attr_attn_*.parquet` & `val_t2_inductive_attr_attn_*.parquet`.
