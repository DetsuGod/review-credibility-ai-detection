# Phiếu tái lập Tầng 1 — Phương pháp #1 (ML): NBSVM (Salminen et al., 2022) — bản `v1`

- **Mã phương pháp (Bảng 6.3):** `#1` (Họ ML cổ điển)
- **Người phụ trách:** Lâm (Task 24)
- **Bài báo gốc:** Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). *Creating and detecting fake reviews of online products*. Journal of Retailing and Consumer Services, 64, 102771.

## 1. Nguồn code
- **Trạng thái nguồn:** Tự cài chuẩn theo công thức NBSVM trong `03_SourceCode/src/models/tier1/classical.py` (`NBSVMClassifier`, `NBLogRatioTransformer`), chạy qua `03_SourceCode/notebooks/ID_24_t1_classical_ml.ipynb`.
- Thay thế cho nhánh `ComplementNB` chưa gắn paper của đồ án cũ.

## 2. Điểm khác bài gốc & Thiết lập `v1`
| Điểm khác biệt | Lý do |
|---|---|
| Huấn luyện **chỉ trên nguồn `S2`** (`28.259` train / `6.057` val S2 của `v1_opspam`), đo thêm domain-shift FPR trên `OpSpam S1` (`319`) & `v1_deception` (`566`) | Tuân thủ quyết định đổi dữ liệu T2 (06/12/2026): Tầng 1 không đưa `S1` vào tập train để giữ đo lường khách quan khi lệch lĩnh vực. |
| Chia cụm theo `group_id` + chuẩn hoá `text_clean` (`src.serve.preprocess`) | Chống rò rỉ cụm trùng/sản phẩm (`Task 11`) và loại lối tắt khoảng trắng/HTML của `S2` (`Task 12`). |

## 3. Đối chiếu kết quả (`v1`, `seed = 317`)
| Thiết lập | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR S2` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) | `ECE` |
|---|---|---|---|---|---|---|---|---|
| **Bài báo Salminen et al. (2022)** trên S2 cũ | — | `F1 = 0,95` | — | — | — | — | — | — |
| **Nhóm — 5-fold OOF S2 (`train`, N=28.259)** | `0,91447` | `0,91093` | — | `0,9767` | `4,54%` | — | — | `0,0787` |
| **Nhóm — `val` S2 (`N=6.057`)** | `0,92215` (`[0,9156, 0,9286]`) | `0,91958` | `0,97745` | `0,98031` | `4,62%` | **`0,00%`** (`0/319`) | **`0,18%`** (`1/566`) | `0,07528` |

- `Val All Macro-F1` (`v1_opspam` S2+S1, `N = 6.376`): `0,92564`.
- So với Baseline `TF-IDF+LR clean` (`0,93477`): `delta = -0,01262`, `CI95 = [-0,0173, -0,0081]`.
- Chi tiết `v1_deception` theo miền: `doctor = 1/111 (0,90%)`, `hotel = 0/375 (0,00%)`, `restaurant = 0/80 (0,00%)`.
- Điểm mạnh nổi bật: **FPR lệch lĩnh vực thấp nhất** trong các mô hình ML (`0,00%` trên `OpSpam S1`).
