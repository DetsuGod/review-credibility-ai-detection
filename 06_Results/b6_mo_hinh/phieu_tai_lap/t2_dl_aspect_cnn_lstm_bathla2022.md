# Phiếu tái lập Tầng 2 — Phương pháp #5 (DL phụ trợ thuần văn bản): `Aspect–Sentiment CNN–LSTM` (Bathla et al., NCAA 2022)

- **Mã phương pháp (Bảng 6.2):** `#5` (DL lai thuần văn bản nhẹ — ứng viên phụ trợ không dùng pretrained Transformer lớn)
- **Người phụ trách:** Khánh (Task 22 → kiểm chứng trên `S1` ở Task 32 nếu đủ quỹ thời gian)
- **Bài báo gốc:** Bathla, G., Singh, P., Singh, R. K., Cambria, E., & Tiwari, R. (2022). *Intelligent fake reviews detection based on aspect extraction and analysis using deep learning*. Neural Computing and Applications, 34, 20213–20229. DOI: `https://doi.org/10.1007/s00521-022-07531-8` (`khánh/bathla2022.pdf`).

---

## 1. Nguồn code
- **Trạng thái nguồn:** **Tự cài theo bài bằng PyTorch** (bài dùng Keras 2.3.0, không công bố repo GitHub riêng).
- **Mã cài đặt khởi động:** `BathlaCNNLSTM` ở Cell 10 (Mục 5.2) trong [ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_22_tai_lap_doi_chieu_bai_goc_t2.ipynb).

---

## 2. Cấu hình trong bài báo gốc
- **Trích xuất khía cạnh & cực tính:** Tiền xử lý NLTK (`POS tagging` tách danh từ/cụm danh từ làm *aspect*; tính từ/trạng từ/động từ tra `SentiWordNet` lấy *aspect polarity*), mã hóa bằng `GloVe`.
- **Kiến trúc mạng lai CNN–LSTM:**
  - `Conv1D(filters=32, kernel=3, ReLU)` → `MaxPool1D(2)` → `Dropout(0.25)`
  - `Conv1D(filters=64, kernel=3, ReLU)` → `Dropout(0.25)` → `MaxPool1D(2)`
  - `Conv1D(filters=64, kernel=2, ReLU)` → `LSTM(50 memory units, Dropout=0.25)` → `Dense + Softmax`
  - Optimizer `Adam`, `binary_crossentropy`, `40 epoch`.
- **Dữ liệu gốc:** Ott (`1.600` review) và Yelp Filter Restaurant (`58.517` review, `14,3%` giả), chia `80:20` ở các ngưỡng kích thước `20/40/60/80%`.

---

## 3. Điểm khác bài gốc khi áp dụng vào đồ án & Lý do

| Điểm khác biệt | Lý do kỹ thuật & Ràng buộc dữ liệu S1 |
|---|---|
| **Chuẩn hóa lỗi font kích thước kernel `393`, `292` trong PDF sang `Conv1D` kernel `3` và `2`** | File PDF xuất lỗi dấu `×` thành `393` (`3×3`) và `292` (`2×2`); với chuỗi 1D văn bản, cài chuẩn `Conv1d(kernel_size=3)` và `Conv1d(kernel_size=2)` theo đúng tên tầng trong kiến trúc. |
| **Thống nhất lớp dương = `Giả` (`1`)** | Bảng 4 bài gốc quy ước `Fake = Negative`; để đồng bộ hoàn toàn với `src/eval/` (`pos_label="Gia"`, `FPR tố oan`), chuẩn hóa đầu ra logit/softmax về `p = P(Giả)`. |
| **Bản khởi động CPU chưa nạp `GloVe` & `NLTK/SentiWordNet`; Kaggle Task 32 bổ sung `GloVe 100d/300d + SentiWordNet`** | Trên máy CPU offline chưa tải `glove.6B` và bộ từ điển `wordnet/sentiwordnet` của NLTK. Kết quả thử nghiệm khởi động cho thấy không có pretrained vector trên `1.120` mẫu khiến CNN 3 tầng bị underfit (`Acc 70,62%`), chứng tỏ bắt buộc phải nạp `GloVe` + bước trích `Aspect-Polarity` khi chạy bản đầy đủ. |
| **Lưu ý giả thuyết trên S1 mới (100% 5 sao)** | S1 mới chỉ lấy các review `5 sao` cho cả Thật và Giả, do đó tín hiệu "đảo cực tính khen/chê" qua `SentiWordNet` có thể yếu hơn bộ Yelp/Ott vốn có nhiều mức sao; đây là điểm đối chứng thú vị ở Task 32. |

---

## 4. Bảng đối chiếu kết quả (Bài báo vs Nhóm)

| Bộ dữ liệu & Thiết lập | Độ đo | Kết quả bài báo gốc | Kết quả nhóm (đã chạy / chờ T3) | Ghi chú |
|---|---|---|---|---|
| **Ott (`1.600` review), Split 8:2** — Bản khởi động CPU *(embedding từ đầu, chưa có `GloVe` & `SentiWordNet`)* | Accuracy / Prec / F1 | Bathla 2022 (`80%` sample): **Acc `95,5%` \| Prec `89,5%` \| F1 `87,0%`** | **Acc `70,62%` \| Prec `79,46%` \| Recall `55,62%` \| F1 `0,6544` \| ROC-AUC `0,7589`** | Chênh lệch rõ do thiếu `GloVe` & `Aspect-SentiWordNet`; chạy rất nhẹ (`40,75s` CPU). |
| **S1 `val` (Task 32 — Tùy chọn T3):** Bản đủ `GloVe + Aspect-SentiWordNet + CNN-LSTM` | Macro-F1 / Balanced Acc / FPR / PR-AUC | *Yelp 58,5k bài gốc: Acc `89,5%`, F1 `87,2%`* | *(Chờ Task 32 nếu chạy bản phụ trợ)* | Dùng kiểm chứng hiệu lực Aspect-Sentiment trên S1 thuần 5 sao. |
