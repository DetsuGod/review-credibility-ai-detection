# Phiếu tái lập Tầng 1 — Phương pháp #1 (ML): NBSVM (Salminen et al., 2022)

- **Mã phương pháp (Bảng 6.3):** `#1` (Họ ML cổ điển)
- **Người phụ trách:** Lâm (Task 24)
- **Bài báo gốc:** Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). *Creating and detecting fake reviews of online products*. Journal of Retailing and Consumer Services, 64, 102771.

## 1. Nguồn code
- **Trạng thái nguồn:** Tự cài chuẩn theo công thức NBSVM trong `03_SourceCode/src/models/tier1/classical.py` (`NBSVMClassifier`, `NBLogRatioTransformer`), chạy qua `03_SourceCode/notebooks/ID_24_t1_classical_ml.ipynb`.
- Thay thế cho nhánh `ComplementNB` chưa gắn paper của đồ án cũ.

## 2. Điểm khác bài gốc & Lý do
| Điểm khác biệt | Lý do |
|---|---|
| Chạy trên hợp nhất `S1 + S2` (`62.534` train / `13.402` val) thay vì chỉ `40.432` dòng `S2` | Bài toán Tầng 1 phải chống lối tắt nguồn nên gộp cả review Người từ `S1` lẫn `S2-OR` (`BAO_CAO_EDA.md`). |
| Chia cụm `greedy_group_assign` + `text_clean` (`src.serve.preprocess`) | Chống rò rỉ cụm trùng/sản phẩm (`Task 11`) và dấu vết HTML/khoảng trắng/nháy cong (`Task 12`). |

## 3. Đối chiếu kết quả
| Thiết lập | `Macro-F1` | `F1_AI` | `PR-AUC` | `FPR tố oan` |
|---|---|---|---|---|
| **Bài báo Salminen et al. (2022)** trên S2 thuần | — | `F1 = 0,95` | — | — |
| **Nhóm — 5-fold OOF (`train`, N=62.534)** | `0,92175` | `0,87594` | `0,9630` | `0,95%` |
| **Nhóm — `val` (N=13.402)** | `0,93156` | `0,89196` | `0,96753` | `1,00%` |

- So với Baseline `TF-IDF+LR clean` (`0,93644`): `delta = -0,00487`, `CI95 = [-0,0090, -0,0010]` (nhẹ hơn nhẹ do trọng số NB thu hẹp log-odds trên tập Người đa nguồn `S1 + S2-OR`).
