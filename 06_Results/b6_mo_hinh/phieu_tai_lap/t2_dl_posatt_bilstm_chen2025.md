# Phiếu tái lập Tầng 2 — Phương pháp #3 (DL #1): `PosAtt-BiLSTM` (Chen et al., Journal of Big Data 2025)

- **Mã phương pháp (Bảng 6.2):** `#3` (Ưu tiên #1 — Họ DL tuần tự + Hybrid Attention)
- **Người phụ trách:** Khánh (Task 22 → module PyTorch + smoke check `S1` + notebook Kaggle GPU ở Task 32)
- **Bài báo gốc:** Chen, J., Zhang, T., Yan, Z., Zheng, Z., Zhang, W., & Zhang, J. (2025). *Attention-based BiLSTM with positional embeddings for fake review detection*. Journal of Big Data, 12:83. DOI: `https://doi.org/10.1186/s40537-025-01130-9` (`s40537-025-01130-9.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài bằng PyTorch** (bài báo không đính link repo GitHub công khai, nhưng trình bày đầy đủ kiến trúc 5 tầng, công thức Eq. (1)–(10) và siêu tham số Bảng 2).
- **Mã cài đặt khởi động (Task 22):** Cell 8 trong `03_SourceCode/notebooks/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb` (`NonNegativeSinusoidalPE`, `HybridAttentionHAM`, `PosAttBiLSTM`).
- **Module hoàn chỉnh (Task 32):** `03_SourceCode/src/models/tier2/posatt_bilstm.py` (tương thích `TwoTierPipeline`, hỗ trợ `text_only` & `text_meta`, hỗ trợ trích từ khóa chú ý `HAM` cho Task 45).
- **Notebook Kaggle GPU T4 sẵn chạy full `S1`:** `03_SourceCode/kaggle/ID_32_t2_dl_posatt_bilstm_kaggle.ipynb`.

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
| **Chuyển phần chạy full 5-fold + pretrained `Word2Vec 300d` / `RoBERTa` sang Kaggle T4 GPU** | Đo tốc độ thực tế trên máy cục bộ CPU (`N = 34.275` train S1) cho thấy `PosAtt-BiLSTM` mất **`74,06 giây/epoch`** (~`2,06 giờ` chỉ để chạy 5 fold × 20 epoch, chưa tính Optuna và pretrained embeddings). Điều này khớp quy hoạch tại `06_Results/b6_mo_hinh/ID_23_lich_gpu_kaggle_nhom4.md`. Vì vậy tại máy CPU cục bộ nhóm chạy smoke check `N=2.048, 2 epoch` và đóng gói hoàn chỉnh `03_SourceCode/kaggle/ID_32_t2_dl_posatt_bilstm_kaggle.ipynb` để chạy full GPU trên Kaggle. |
| **Thêm `pos_weight` cho BCE / quét ngưỡng `t*` trên `S1` & giữ nguyên `5-fold` khóa `fold`** | S1 có `34.275` mẫu train lệch lớp `73,3% Giả / 26,7% Thật`; giữ `max_len = 256` và chia đúng `fold` Task 11 theo `asin`. |
| **Thêm nhánh ghép metadata `S1` ở tầng phân loại cuối (Bản `text_meta`)** | Bài gốc chỉ thuần văn bản; module `PosAttBiLSTMClassifier` hỗ trợ nối thêm vector chuẩn hóa `MetaS1` hợp lệ (`review_title`, `n_helpful`, `n_photos`, chiều dài, cờ khuyết thiếu) vào đầu ra pooled trước MLP (tuyệt đối chặn cột cấm `vp`, `rating`, `review_date`, `product_id`). |
| **Xuất trọng số chú ý từ khóa `HAM` (`extract_attention_tokens`)** | Hỗ trợ giải thích từ khóa nghi vấn phục vụ Demo A4 (Task 45); smoke check Cell 13 trên `S1` xác nhận trích được trọng số token hợp lệ. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Task 22 Ott vs Task 32 S1)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (trung thực trạng thái chạy) | Ghi chú |
|---|---|---|---|---|
| **Ott Spam (`1.600` review), Split 8:2 (`1.280 / 320`)** — Bản khởi động CPU *(embedding từ đầu, không pretrained)* | Accuracy / F1 | Chen 2025 (Word2Vec 300d): **Acc `88,75%` \| F1 `89,22%`** | **Acc `75,94%` \| F1 `0,7729` \| Macro-F1 `0,7585` \| ROC-AUC `0,8387` \| PR-AUC `0,8285`** | Chênh lệch ~12 điểm % do học nhúng từ đầu trên `1.120` mẫu offline (chưa nạp `Word2Vec 300d` / `RoBERTa`); chứng minh `loss` giảm ổn định (`84,14s` CPU) và `HAM` hoạt động đúng. |
| **S1 `train` Smoke check CPU (`N = 2.048`, 2 epoch, `seed=317`)** — `posatt_bilstm.py` trong Cell 13 `ID_32_t2_ml_dl_optuna.ipynb` | Thời gian / Độ ổn định / `HAM` | Benchmark S1 `N=34.275` trên CPU: **`74,06s/epoch`** | **`8,70s` (`N=2.048, 2ep`), `va_mean_p = 0,534`, trích hợp lệ top token `HAM`**; toàn bộ module đã qua kiểm thử zero-leakage `pytest` | Xác thực chạy trơn tru với `load_locked_s1_split`, không rò rỉ cột cấm và xuất xác suất `∈ [0, 1]`. |
| **S1 `5-fold OOF -> val` Bản (a) `text_only` & Bản (b) `text_meta`** *(kèm pretrained Word2Vec/RoBERTa + `pos_weight`)* | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Yelp Hotel bài gốc: F1 `76,39%` (RoBERTa `82,67%`); Yelp Rest: `77,30%`. Mục tiêu S1 vượt T14 (`0,56923 / 0,60900`)* | **Đã chuẩn bị hoàn chỉnh notebook Kaggle T4 (`03_SourceCode/kaggle/ID_32_t2_dl_posatt_bilstm_kaggle.ipynb`) — Chờ chạy GPU Kaggle** | Máy cục bộ không có GPU (`CUDA=False`), không tự điền số giả định khi chưa chạy `Save & Run All` trên Kaggle T4. |
