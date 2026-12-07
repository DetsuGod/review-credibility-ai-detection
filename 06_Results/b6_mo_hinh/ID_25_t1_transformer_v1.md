# [Task 25] Kết quả Tầng 1 họ Transformer trên `v1-opspam` (`#5`, `#6`, `#7` Bảng 6.3)

- **Mã công việc:** `[25]` (Tuần T2 — Mục plan `6.3`, `16`; chạy lại trên `v1-opspam` theo Quyết định 05–06/12/2026)
- **Người phụ trách:** Vũ Đình Hải · **Bàn giao cho:** Lâm (Task 35 chọn $\tau_1$ trên OOF & ghép Pipeline 2 tầng `v1`, Task 41 chạy 5 seed Top-2 Tầng 1)
- **Dữ liệu khoá `v1-opspam` (chỉ văn bản `text_clean`, Tầng 1 chỉ train trên S2, tuyệt đối không mở `test`):**
  - `train` S2: `28.259` dòng (`14.109` AI / `14.150` Người, 5 fold OOF; SHA-256 `6211af39...5b620b`)
  - `val` S2: `6.057` dòng (`3.024` AI / `3.033` Người; SHA-256 `bf061ad1...7343033`) — mốc KPI-04
  - `val` S1 OpSpam: `319` dòng (`100%` Người) — đo `FPR_OpSpam_Human` chéo lĩnh vực (Quyết định 1 ngày 05/12/2026)
- **Notebook chứng minh (Kaggle T4, giữ đủ output):**
  - `03_SourceCode/kaggle/ID_25_t1_deberta_v3_ce.ipynb`
  - `03_SourceCode/kaggle/ID_25_t1_deberta_cocodet.ipynb`
  - `03_SourceCode/kaggle/ID_25_t1_distilbert_ce.ipynb`

---

## 1. Bảng tổng hợp hiệu năng 3 mô hình Transformer Tầng 1 (`seed = 317`, ngưỡng mặc định `0,50`)

| Mã & Mô hình (Bảng 6.3) | OOF Macro-F1 (N=28.259) | Val S2 Macro-F1 (CI95 `group_id`) | Val S2 `F1_AI` | Val S2 ROC-AUC | Val S2 PR-AUC | Val S2 FPR@0,5 | Val S2 ECE | Val OpSpam FPR (319 Người) | Ablation bỏ dấu câu cuối (`Val S2 Macro-F1`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`#5` DeBERTa-v3-base + CE** *(He 2023)* | `0,97536` | **`0,98151`** `[0,9780, 0,9849]` | **`0,98154`** | **`0,99864`** | **`0,99868`** | **`2,18%`** | **`0,00949`** | **`0,31%`** (`1/319`) | **`0,95437`** (`ROC-AUC 0,9975`) |
| **`#6` DeBERTa-v3-base + CoCoDet CSM-Loss** *(Chen 2026)* | `0,97636` | `0,97705` `[0,9732, 0,9807]` | `0,97739` | `0,99848` | `0,99792` | `3,96%` | `0,02303` | **`0,63%`** (`2/319`) | `0,94705` (`ROC-AUC 0,9926`) |
| **`#7` DistilBERT-base-uncased + CE** *(Sanh 2019)* | **`0,97721`** | `0,97606` `[0,9721, 0,9797]` | `0,97637` | `0,99849` | `0,99862` | `3,86%` | `0,01904` | `1,57%` (`5/319`) | `0,95321` (`ROC-AUC 0,9970`) |

---

## 2. Nhận định kỹ thuật & Khuyến nghị cho Task 35 / Task 41

1. **Vượt xa ngưỡng `F1_AI >= 0,95` của KPI-04:** Cả 3 mô hình đều đạt `Val F1_AI = 0,9764 – 0,9815` và `PR-AUC >= 0,9979` ngay từ `seed = 317`.
2. **Đề xuất Top-2 Tầng 1 họ Transformer:**
   - **Hạng 1:** **`#5 DeBERTa-v3-base + CE`** — dẫn đầu tuyệt đối trên `val` S2 (`Macro-F1 = 0,98151`, `FPR@0,5 = 2,18%`, hiệu chỉnh xuất sắc `ECE = 0,00949`) và **gần như không tố oan trên miền chéo khách sạn OpSpam (`FPR = 0,31%`, chỉ `1/319` mẫu)**.
   - **Hạng 2:** **`#6 DeBERTa-v3-base + CoCoDet CSM-Loss`** (`Val Macro-F1 = 0,97705`, `FPR_OpSpam = 0,63%`, `Recall_AI = 99,37%`) hoặc **`#7 DistilBERT-base-uncased + CE`** (`OOF Macro-F1 = 0,97721` cao nhất, checkpoint nhẹ `255 MB`, chạy nhanh gấp `4,2×` cho Demo CPU).
3. **Kiểm chứng chống lối tắt dấu câu cuối (Quyết định 05/12/2026):** Khi cắt bỏ hoàn toàn dấu câu cuối câu trên `val` S2, cả 3 mô hình chỉ giảm ~`2,3–3,0` điểm `Macro-F1` (vẫn giữ `0,9471 – 0,9544` và `ROC-AUC = 0,9926 – 0,9975`), xác nhận mô hình học tín hiệu ngôn ngữ thực chất chứ không dựa đơn thuần vào lối tắt dấu câu cuối.
4. **Siết ngưỡng $\tau_1$ ở Task 35:** Tại ngưỡng mặc định `0,50`, `FPR_S2` ở mức `2,18%–3,96%` (chưa đạt trần `<= 1,00%`). Do `ROC-AUC >= 0,9985`, Lâm chỉ cần quét $\tau_1 > 0,50$ trên 3 file `oof_preds_*.parquet` đã bàn giao để đạt đồng thời `FPR_S2 <= 1,00%` và `F1_AI >= 0,97`.

---

## 3. Khóa artifact & bàn giao

- **Trong GitHub:** 3 notebook có output (`03_SourceCode/kaggle/ID_25_t1_*.ipynb`), 3 phiếu tái lập (`phieu_tai_lap/t1_transformer_*.md`), 3 `summary_*.json` (`06_Results/b6_mo_hinh/id25_outputs/`), `05_Model/checkpoint_lock.json`, và 6 dòng mới (`phien_ban_du_lieu = v1-opspam`) trong `06_Results/nhat_ky_thuc_nghiem.csv`.
- **Trên Google Drive (file lớn):**
  - `DoAnFinal/05_Model/tier1/`: 3 checkpoint `.pt` (`best_deberta_v3_ce`, `best_deberta_cocodet`, `best_distilbert_ce`) + 3 gói tokenizer `.zip`.
  - `DoAnFinal/06_Results/b6_mo_hinh/`: 9 file `.parquet` (`oof_preds`, `val_preds_s2`, `val_preds_all` của 3 mô hình).
