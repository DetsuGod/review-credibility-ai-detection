# Phiếu tái lập Tầng 1 — Phương pháp #6 (Transformer): DeBERTa-v3-base + CoCoDet CSM-Loss (`TV2`)

- **Mã phương pháp (Bảng 6.3):** `#6` (`TV2_COCONUTS` — chủ lực họ Transformer cho Tầng 1)
- **Người phụ trách:** Vũ Đình Hải (Task 25 — chạy trên Kaggle GPU Tesla T4)
- **Bài báo gốc:** Chen, Y., et al. (2026). *CoCoNUTS / CoCoDet: Cost-Sensitive Margin Learning for AI-Generated Text Detection*. ACL 2026 (`chen2026coconuts`).
- **Phiên bản dữ liệu:** `v1-opspam` (khoá 05/12/2026; Tầng 1 chỉ huấn luyện trên S2 `28.259` dòng, chấm `val` S2 `6.057` dòng + kiểm tra chéo `FPR_OpSpam_Human` trên `319` dòng OpSpam).

## 1. Nguồn code & Cấu hình
- **Notebook tái lập Kaggle (đã chạy đủ output):** `03_SourceCode/kaggle/ID_25_t1_deberta_cocodet.ipynb` (kiểm SHA-256 `v1_opspam/HASHES.json`, `seed = 317`, `text_clean` đồng nhất `src.serve.preprocess`, master weights `float32` + AMP `fp16`, auto-resume theo fold/epoch).
- **Kiến trúc:** Encoder `microsoft/deberta-v3-base` → Mean Pooling theo `attention_mask` → Projection Head (`Linear -> Tanh -> LayerNorm`) + L2-normalization → Cosine Classifier với **Cost-Sensitive Margin Loss (CSM-Loss, Eqs. 1–4)**.
- **Tham số CSM-Loss:** `s = 30.0`, `m_base = 0.25`, `m_cost = 0.20` → biên phạt bất đối xứng $m_{\text{Nguoi}} = 0{,}45 > m_{\text{AI}} = 0{,}25$ nhằm siết chặt **FPR tố oan `Nguoi -> AI <= 1%`** (KPI-04).
- **Siêu tham số:** `max_len = 256`, `batch_size = 16`, `grad_accum = 1`, `epochs = 3`, `AdamW(lr_encoder=2e-5, lr_head=1e-4, weight_decay=0.01)`, cosine warmup `10%`, dynamic padding, `seed = 317`.

## 2. Điểm khác bài gốc & Lý do
- Giữ đúng hàm mất mát lõi **CSM-Loss (Eqs. 1–4)** nhưng lược bỏ 3 loss phụ (`L_con`, `L_sty`, `L_mode`) do bộ S2 không có nhãn phong cách/đa nguồn LLM; dùng backbone `deberta-v3-base` để đối chứng trực tiếp với `#5 DeBERTa-v3 CE` trên cùng split `v1-opspam`.
- Bổ sung 5-fold OOF trên `train` S2 (bàn giao Lâm chọn $\tau_1$ ở Task 35), đo `FPR_OpSpam_Human` trên `319` review OpSpam và chạy ablation bỏ dấu câu cuối.

## 3. Kết quả thực nghiệm trên split khoá `v1-opspam` (Kaggle T4, `seed = 317`)
- **Checkpoint SHA-256 (`05_Model/tier1/best_deberta_cocodet.pt`, `703,61 MB`):** `d14ed6f18eb5d5c87f7262b34339a03fa3597563069919b0c63f890f5d1ba9d7`
- **Link Drive checkpoint:** `<DIEN_LINK_DRIVE_SAU_KHI_UPLOAD>`
- **Thời gian chạy Kaggle T4:** 5-fold OOF ~`137,4 phút` (~`27,5 phút/fold`) + full-train `34,1 phút` (best epoch `3/3`).

| Thiết lập | `Macro-F1` | `F1_AI` | `F1_Nguoi` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **5-fold OOF (`train` S2, N=28.259)** | `0,97636` | `0,97664` | `0,97607` | `0,99533` | `0,99263` | `3,72%` | `0,02307` |
| **`val` S2 (N=6.057, KPI-04)** | **`0,97705`** (`CI95 [0,9732, 0,9807]`) | **`0,97739`** | `0,97670` | `0,99848` | `0,99792` | `3,96%` | `0,02303` |
| **`val` S2 — Ablation bỏ dấu câu cuối** | `0,94705` | `0,94954` | `0,94456` | `0,99265` | `0,98703` | `10,12%` | `0,05188` |

- **Ma trận nhầm lẫn trên `val` S2 (`N = 6.057`, ngưỡng `0,50`):** `TN = 2.913`, `FP = 120` (`FPR = 3,96%`), `FN = 19` (`Recall_AI = 99,37%`), `TP = 3.005` (`Accuracy = 0,97705`, `Balanced Acc = 0,97708`, `MCC = 0,95464`, `Brier = 0,02264`).
- **FPR chéo lĩnh vực trên `val` S1 OpSpam (319 review Người):** **`0,63%`** (`2/319` review bị tố oan AI; khi bỏ dấu câu cuối: `1,88%`, tức `6/319`).
- **Bootstrap CI95 theo `group_id` (`B = 2.000`, `seed = 317`, `5.940` cụm):** `Macro-F1 = 0,97705`, `CI95 = [0,97319, 0,98074]` (`SE = 0,00193`).
- **Nhận xét đối chứng với `#5 DeBERTa-v3 CE`:** Tại ngưỡng `0,50`, CSM-Loss (`s = 30`) đẩy `Recall_AI` rất cao (`99,37%`, chỉ sót `19/3.024` mẫu AI) và đạt `OOF Macro-F1` nhỉnh hơn `#5` (`0,97636` vs `0,97536`), nhưng hệ số phóng đại `s = 30` làm xác suất sắc hơn (`ECE = 0,02303` vs `0,00949`) và `FPR@0,5` cao hơn (`3,96%` vs `2,18%`); cần hiệu chỉnh ngưỡng $\tau_1$ trên OOF ở Task 35.
