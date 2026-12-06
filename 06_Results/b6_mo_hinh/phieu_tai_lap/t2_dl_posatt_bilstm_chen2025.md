# Phiếu tái lập Tầng 2 — Phương pháp #3 (DL #1): `PosAtt-BiLSTM` (Chen et al., Journal of Big Data 2025)

- **Mã phương pháp (Bảng 6.2):** `#3` (Ưu tiên #1 — Họ DL tuần tự + Hybrid Attention)
- **Người phụ trách:** Khánh (Task 22 bản `v1`: chạy đầy đủ `5-fold OOF + Val` trên `v1_opspam` & `v1_deception` CPU → mở rộng `Word2Vec/RoBERTa` Kaggle GPU ở Task 32)
- **Bài báo gốc:** Chen, J., Zhang, T., Yan, Z., Zheng, Z., Zhang, W., & Zhang, J. (2025). *Attention-based BiLSTM with positional embeddings for fake review detection*. Journal of Big Data, 12:83. DOI: `https://doi.org/10.1186/s40537-025-01130-9` (`s40537-025-01130-9.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài bằng PyTorch** (bài báo không đính link repo GitHub công khai, nhưng trình bày đầy đủ kiến trúc 5 tầng, công thức Eq. (1)–(10) và siêu tham số Bảng 2).
- **Module chuẩn hóa & chạy bản `v1`:** [posatt_bilstm.py](../../../03_SourceCode/src/models/tier2/posatt_bilstm.py) & [repro_v1.py](../../../03_SourceCode/src/models/tier2/repro_v1.py), kiểm chứng trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](../../../03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb).
- **Notebook Kaggle GPU T4 mở rộng pretrained embeddings (Task 32):** `03_SourceCode/kaggle/ID_32_t2_dl_posatt_bilstm_kaggle.ipynb`.

---

## 2. Cấu hình trong bài báo gốc
- **Nhúng từ:** `Word2Vec CBOW 300 chiều` (Google News); Bảng 6 thử nghiệm mở rộng ghép/thay bằng `BERT / RoBERTa / ALBERT`.
- **Mã hóa vị trí không âm (`NN-SPE`, Eq. 4):** Biến đổi hàm sin/cos về $[0, 1]$ cộng trực tiếp vào embedding từ $V'_i = V_i + PE(\text{pos})$.
- **Mạng tuần tự & Giảm chiều:** 1 tầng `BiLSTM` → tầng `Linear` nén $2 d_h \to d_{\text{proj}}$.
- **Cơ chế chú ý lai (`HAM`, Eqs. 6–10):**
  - *Global Attention:* $\text{softmax}(Q K^T / \sqrt{d_k}) V$
  - *Local Attention:* che mặt nạ ngoài cửa sổ $[i - m, i + m]$ với `m = 30`
  - *Cổng động học được:* $g_i = \sigma(W h_i)$, hợp nhất $O_i = (1 - g_i)\cdot \text{Att}_{\text{global}} + g_i \cdot \text{Att}_{\text{local}}$.
- **Bộ phân loại & Huấn luyện (Bảng 2, tối ưu bằng Bayesian Optimization):** `Epoch = 20`, `Batch size = 256`, `Learning rate = 0.001`, `Dropout = 0.4`, `m = 30`, optimizer `Adam`.
- **Chia dữ liệu trong bài báo:** Ott Spam (`1.600` mẫu) chia `8:2` (`1.280 / 320`); Yelp Hotel (`5.854`) & Yelp Restaurant (`61.541`) chia `9:1`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Ràng buộc đồ án |
|---|---|
| **Sửa chuẩn lỗi in công thức Eq. (4) tr. 7 của bài báo** | Trong PDF gốc, nhánh chỉ số lẻ $2i+1$ in nhầm thành `sin` và thiếu ngoặc ngoài so với đồ thị Fig. 2 nằm trong $[0, 1]$. Trong `posatt_bilstm.py` cài chuẩn $\tfrac{1}{2}(\sin(\dots)+1)$ cho $2i$ và $\tfrac{1}{2}(\cos(\dots)+1)$ cho $2i+1$, kiểm thử unit test xác nhận `NN-SPE ∈ [0, 1]` chặt chẽ. |
| **Chạy full 5-fold OOF + Val bằng CPU trên `v1_opspam` & `v1_deception` (nhúng học từ đầu); giữ bản pretrained `Word2Vec 300d` / `RoBERTa` cho Kaggle GPU ở Task 32** | Với cỡ `v1_opspam` (`959` train) và `v1_deception` (`1.701` train), nhóm chạy hoàn tất `5-fold OOF + full-train -> val` trực tiếp trên CPU (`max_len=160, embed_dim=64, lstm_hidden=48, proj_dim=48, m=30, epochs=15, lr=2e-3`) mất `288,78s` (`v1_opspam`) và `519,85s` (`v1_deception`). Do học embedding từ đầu trên tập nhỏ nên điểm thấp hơn bản `Word2Vec 300d` trong bài báo; bước nạp `Word2Vec/RoBERTa` trên Kaggle T4 thực hiện tiếp ở Task 32. |
| **Thuần văn bản 100% (`feature_mode="text_only"`) & `pos_weight` theo từng benchmark** | Bỏ hoàn toàn `text_meta` và không dùng `polarity` làm đặc trưng (`KE_HOACH_DOI_DU_LIEU_T2.md`). Đặt `pos_weight=None` trên `v1_opspam` (`480/479`) và `pos_weight = n_that/n_gia` (`719/982`) trên `v1_deception`. |
| **Xuất trọng số chú ý từ khóa `HAM` (`extract_attention_tokens`)** | Hỗ trợ giải thích từ khóa nghi vấn phục vụ Demo A4 (Task 45). |

---

## 4. Bảng đối chiếu kết quả (`v1` Task 22 — Bản mới 06/12/2026)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc / Baseline | Kết quả nhóm (đã chạy thật, `seed=317`) | Ghi chú |
|---|---|---|---|---|
| **Ott Spam (`1.600` review), Split 8:2 (`1.280 / 320`)** — *(đối chiếu lịch sử CPU embedding từ đầu)* | Accuracy / F1 | Chen 2025 (Word2Vec 300d): **Acc `88,75%` \| F1 `89,22%`** | **Acc `75,94%` \| F1 `0,7729` \| Macro-F1 `0,7585` \| ROC-AUC `0,8387` \| PR-AUC `0,8285`** | Chênh ~12 điểm % do học nhúng từ đầu trên 1.120 mẫu (chưa có `Word2Vec 300d` / `RoBERTa`). |
| **`v1_opspam` OTT 4-fold sạch (`folds [1,2,4,5]`, `N=1.278`)** | Mean Macro-F1 ± std | *Kiểm tra 4-fold không chạm `fold 3`* | **`0,7448 ± 0,0212`** *(Acc TB `0,7512`)* | Khớp chặt mức hiệu năng scratch CPU trên dữ liệu nhỏ. |
| **`v1_opspam` (`N=959 train / 319 val`, `text_only`, CPU `288,78s`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,8527` \| FPR `15,09%`* | **OOF `0,6946` \| Val `0,7523` (`CI95 [0,7082, 0,7962]`) \| BalAcc `0,7523` \| AUC `0,8336` \| PR-AUC `0,8200` \| FPR `25,79%` \| ECE `0,1098`** | Thấp hơn T14 có ý nghĩa thống kê (`Δ=-0,1003`, `CI95=[-0,1473, -0,0533]`); minh chứng mạng BiLSTM scratch overfit trên `959` mẫu. Neg/Pos F1: `0,7044 / 0,7999`. |
| **`v1_deception` (`N=1.701 train / 566 val`, `text_only`, CPU `519,85s`)** | Macro-F1 / AUC / PR-AUC / FPR / ECE | *Mốc T14 `text_only`: Val F1 `0,7508` \| FPR `47,70%`* | **OOF `0,7332` \| Val `0,7602` (`CI95 [0,7247, 0,7956]`) \| BalAcc `0,7537` \| AUC `0,8377` \| PR-AUC `0,8703` \| FPR `41,00%` \| ECE `0,1081`** | Nhỉnh nhẹ T14 (`Δ=+0,0095`, chưa có ý nghĩa thống kê `CI95=[-0,0306, +0,0497]`); tốt ở `restaurant` (`0,8614`), yếu ở `doctor` (`0,6687`). |
| **Cross-Domain (`Train v1_opspam → Non-OpSpam v1_deception val, N=247`)** | Macro-F1 / AUC / FPR | *Kiểm tra tổng quát chéo miền* | **`0,6488` \| `AUC 0,7600` \| `FPR 13,75%`** (`Rest+Doc 0,6583`, `Rest 0,8344`, `Doc 0,5315`, `Hotel Emp 0,3846`) | Giữ độ chính xác khá trên `restaurant` (`0,8344`), nhưng giảm mạnh sang miền `doctor` (`0,5315`). |
| **Task 32 Optuna 12 trials (`v1_opspam` & `v1_deception`, scratch CPU `text_only`)** | Val Macro-F1 / PR-AUC / FPR / `HAM` | *Chen 2025 (Word2Vec 300d): `88,75%`; T14: `0,8527` / `0,7508`* | **`v1_opspam`: OOF `0,7589` \| Val `0,7677` (`PR 0,8317`, `FPR 26,42%`)**<br>**`v1_deception`: OOF `0,7965` \| Val `0,7844` (`PR 0,8971`, `FPR 25,10%`, `doctor 0,8221`)** | Tăng rõ trên OOF (`+0,064` so với Task 22), `OTT 4-fold = 0,7831 ± 0,0368`, Cross-domain `Rest+Doc = 0,6491`, trích được token `HAM` hợp lệ. |

- **Artifact Task 22 & 32 (`v1`):** `tier2_task22_v1_summary.json`, `tier2_task32_v1_summary.json`, `optuna_trials_v1_*_pp3_posatt.csv`; `.joblib` khóa SHA-256 trong `05_Model/tier2/checkpoint_lock.json` (`e94d11cee4f2` / `944d535e83a9`). Notebook Kaggle T4 dành cho bản pretrained `Word2Vec/RoBERTa`.
