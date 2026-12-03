# Phiếu tái lập Tầng 2 — Phương pháp #3 (DL #1): `PosAtt-BiLSTM` (Chen et al., Journal of Big Data 2025)

- **Mã phương pháp (Bảng 6.2):** `#3` (Ưu tiên #1 — Họ DL tuần tự + Hybrid Attention)
- **Người phụ trách:** Khánh (Task 22 → hoàn thiện full S1 & Optuna/tuning ở Task 32)
- **Bài báo gốc:** Chen, J., Zhang, T., Yan, Z., Zheng, Z., Zhang, W., & Zhang, J. (2025). *Attention-based BiLSTM with positional embeddings for fake review detection*. Journal of Big Data, 12:83. DOI: `https://doi.org/10.1186/s40537-025-01130-9` (`khánh/s40537-025-01130-9.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài bằng PyTorch** (bài báo không đính link repo GitHub công khai, nhưng trình bày đầy đủ kiến trúc 5 tầng, công thức Eq. (1)–(10) và siêu tham số Bảng 2).
- **Mã cài đặt khởi động đã kiểm chứng:** Cell 8 trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb) gồm các lớp PyTorch:
  - `NonNegativeSinusoidalPE` (`NN-SPE`)
  - `HybridAttentionHAM` (`HAM`: Global + Local window `m = 30` + cổng động `g_i`)
  - `PosAttBiLSTM`
- **Thư mục module mục tiêu (Task 32):** `03_SourceCode/src/models/tier2/posatt_bilstm.py` + `03_SourceCode/kaggle/t2_posatt_bilstm.ipynb`.

---

## 2. Cấu hình trong bài báo gốc
- **Nhúng từ:** `Word2Vec CBOW 300 chiều` (Google News); Bảng 6 thử nghiệm mở rộng ghép/thay bằng `BERT / RoBERTa / ALBERT`.
- **Mã hóa vị trí không âm (`NN-SPE`, Eq. 4):** Biến đổi hàm sin/cos về $[0, 1]$ cộng trực tiếp vào embedding từ $V'_i = V_i + PE(\text{pos})$.
- **Mạng tuần tự & Giảm chiều:** 1 tầng `BiLSTM` → tầng `Linear` nén $2 d_h \to d_{proj}$.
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
| **Sửa chuẩn lỗi in công thức Eq. (4) tr. 7 của bài báo** | Trong PDF gốc, nhánh chỉ số lẻ $2i+1$ in nhầm thành `sin` và thiếu ngoặc ngoài so với đồ thị Fig. 2 nằm trong $[0, 1]$. Khi cài PyTorch ta cài đúng $\tfrac{1}{2}(\sin(\dots)+1)$ cho $2i$ và $\tfrac{1}{2}(\cos(\dots)+1)$ cho $2i+1$ để bảo đảm đúng tính chất không âm $[0,1]$. |
| **Bản khởi động CPU dùng embedding học từ đầu (`embed_dim=128`); Kaggle Task 32 dùng pretrained `Word2Vec 300d` / `RoBERTa`** | Trên máy CPU offline không tải sẵn file `GoogleNews-vectors-negative300.bin` (~1,6 GB) hay trọng số `RoBERTa`, nên bản đối chiếu khởi động học embedding trực tiếp trên `1.120` mẫu train. Trên Kaggle GPU (Task 32), nạp pretrained vector theo đúng bài báo để tránh underfit ở tầng nhúng từ. |
| **Điều chỉnh `batch_size = 64` ở Ott & thêm `pos_weight` cho BCE / quét ngưỡng ở S1** | Ott chỉ có `1.120` mẫu train nên `batch_size=64` ổn định gradient hơn `256`. Sang S1 có `34.275` review và lệch lớp `73,3% Giả / 26,7% Thật`, giữ chuẩn 5-fold OOF (`fold` Task 11) + kiểm soát `max_len = 256` (phủ ~98% review theo `eda_02`), giữ đầu ra xác suất hiệu chỉnh tốt và tinh chỉnh ngưỡng/hàm mất mát theo `Macro-F1` & `FPR tố oan`. |
| **Thêm nhánh ghép metadata S1 ở tầng MLP cuối (cho Bản b)** | Bài gốc chỉ thuần văn bản; để đáp ứng đủ 2 bản theo Mục 3.1/4 của đồ án, Bản (b) nối thêm vector chuẩn hóa của `review_title`, `n_helpful`, `n_photos`, độ dài vào đầu ra `pooled` trước MLP phân loại (không chạm `asin`, `vp`, `rating`, `review_date`). |
| **Xuất trọng số chú ý từ khóa `tok_imp` từ HAM** | Khai thác trực tiếp ý tưởng Fig. 5 để cung cấp từ khóa quan trọng làm lời giải thích cho kiểm duyệt viên trên Demo A4 (Task 45). |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Nhóm)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (đã chạy / chờ T3) | Ghi chú |
|---|---|---|---|---|
| **Ott Spam (`1.600` review), Split 8:2 (`1.280 / 320`)** — Bản khởi động CPU *(embedding từ đầu, không pretrained)* | Accuracy / F1 | Chen 2025 (Word2Vec 300d): **Acc `88,75%` \| F1 `89,22%`** | **Acc `75,94%` \| F1 `0,7729` \| Macro-F1 `0,7585` \| ROC-AUC `0,8387` \| PR-AUC `0,8285`** | Chênh lệch ~12 điểm % do chưa nạp `Word2Vec 300d` / `RoBERTa` trên máy offline; xác thực hàm mất mát giảm ổn định (best epoch `20/20`, `84,14s` CPU) và trích được token HAM. |
| **Ott Spam (`1.600` review), Split 8:2** — Bản có pretrained `Word2Vec 300d` / `RoBERTa` *(chạy bổ sung trên Kaggle T3)* | Accuracy / F1 | **Acc `88,75%` \| F1 `89,22%`** | *(Chờ chạy Kaggle T3 để đối chiếu đủ pretrained)* | Tải pretrained vector trên Kaggle ở đầu Task 32. |
| **S1 `val` (Task 32 — Chờ chạy T3):** Bản (a) Chỉ văn bản (`5-fold OOF -> val`, `5 seed` nếu top-2) | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Mục tiêu: vượt Baseline T14 (`0,56923`)* | *(Điền sau khi chạy Task 32)* | So CI95 ghép cặp qua `bootstrap_ci(..., B=2000)`. |
| **S1 `val` (Task 32 — Chờ chạy T3):** Bản (b) Văn bản + Metadata S1 | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Mục tiêu: vượt Baseline T14 (`0,60900`)* | *(Điền sau khi chạy Task 32)* | Lưu OOF & checkpoint SHA-256 theo §16. |
