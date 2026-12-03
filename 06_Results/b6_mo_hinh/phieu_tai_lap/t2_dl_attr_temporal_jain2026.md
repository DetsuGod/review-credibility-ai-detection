# Phiếu tái lập Tầng 2 — Phương pháp #6 (Dự phòng Metadata S1 Inductive): `Burst-Aware Attribute–Temporal Attention` (Jain & Jain, RRRAI 2026)

- **Mã phương pháp (Bảng 6.2):** `#6` (Phương án dự phòng/mở rộng cho Bản (b) Văn bản + Metadata `S1`, chỉ chạy ở dạng **Inductive** nếu còn quỹ GPU Kaggle ở Task 32)
- **Người phụ trách:** Khánh
- **Bài báo gốc:** Jain, R., & Jain, A. K. (2026). *Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection*. Proceedings of RRRAI 2026, AISR vol. 210, tr. 163–174. DOI: `https://doi.org/10.2991/978-94-6239-723-1_15` (`khánh/Burst-Aware Hybrid Temporal–Graph Model for Yelp Fraud Detection.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài biến thể rút gọn Inductive theo bài bằng PyTorch** (bài báo dùng DGL trên `FraudYelpDataset` và không công bố link GitHub).
- **Mục tiêu module (nếu kích hoạt ở Task 32):** `03_SourceCode/src/models/tier2/attr_temporal_inductive.py`.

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
| **CẤM dùng cạnh đồ thị `R-S-R` / `R-T-R` nối các review cùng `asin` xuyên tập hoặc trong chiến dịch nhãn S1** | Như phân tích ở `BAO_CAO_EDA.md` & `NGUON.md`, `S1` gán nhãn Giả/Thật **theo sản phẩm (`asin`)** và không có sản phẩm nào xuất hiện ở cả `train` và `val/test`. Nối cạnh hoặc lan truyền nhãn qua `R-S-R` gây vi phạm phân tách split và lộ thực thể `asin`. Đồng thời `review_date` thô có AUC `0,70` theo luật lấy mẫu chiến dịch (`eda_09`). |
| **Chuyển sang phiên bản `Inductive Attribute + Multi-Scale Burst Fusion` an toàn trên S1** | Chỉ giữ phần **Attribute Encoder MLP** (học trên đặc trưng review-level hợp lệ của Bản b: TF-IDF/embedding + `review_title` + `n_helpful` + `n_photos` + đặc trưng `PsyLing`) + **Attention Fusion** + **Weighted BCE / Focal Loss** (xử lý mất cân bằng `73,3% / 26,7%`, thay `pos_weight = 5.9` của YelpChi bằng tỷ lệ ngược lớp của S1 `~0.36` vì lớp `That` là thiểu số hoặc tính trọng số chuẩn theo mục tiêu `Macro-F1` / `FPR tố oan`). |
| **Không đối chứng được trực tiếp trên `deceptive-opinion.csv`** | Bộ `deceptive-opinion.csv` (Ott) là review tổng hợp độc lập, **không có timestamp, không có user graph hay product interaction graph**, nên không chạy được nhánh Temporal-Graph trên Ott. Nếu chạy bản rút gọn trong Task 32 thì sẽ đối chiếu trực tiếp trên `S1 (val)` với Baseline T14 Bản (b). |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Nhóm)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (chờ T3 nếu kích hoạt) | Ghi chú |
|---|---|---|---|---|
| **YelpChi (`DGL FraudYelpDataset`, `45.954` review)** — Full `Attr + RelGNN + Temporal GRU` | Acc / Prec / Recall / F1 | **Acc `95,2%` \| Prec `0,973` \| Recall `0,798` \| F1 `0,832`** | *(Không dùng trực tiếp vì thiết kế transductive đồ thị `R-S-R` không hợp lệ trên split `asin` của S1)* | Tham khảo cơ chế **Attention Fusion** & **Focal Loss / Weighted BCE**. |
| **S1 `val` (Task 32 — Dự phòng Bản b):** `Inductive Attr-Embedding + Attention Fusion + Focal/Weighted BCE` | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Mục tiêu: vượt Baseline T14 Bản (b) (`0,60900`)* | *(Chạy ở Task 32 nếu còn quỹ GPU sau khi hoàn tất #2, #3, #4)* | Tuyệt đối không dùng `asin`, `review_date` thô, `vp`, `rating`. |
