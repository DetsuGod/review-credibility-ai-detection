# [Task 24] Chốt danh sách phương pháp Tầng 1 (`AI` vs `Nguoi`) — Bảng 6.3

> **Mã công việc:** `[24]` (Tuần T2 · Mục plan `6.1`, `6.3`)
> **Người phụ trách:** Lâm (phần cổ điển/ML, DL & Zero-shot) · **Phối hợp:** Hải (Task 25 chạy họ Transformer trên Kaggle GPU)
> **Cơ sở rà soát:** `06_Results/b6_mo_hinh/khao_sat_sota_tang1.md` (Task 17), `06_Results/b6_mo_hinh/ID_23_lich_gpu_kaggle_nhom4.md` (Task 23).
> **Ràng buộc dữ liệu Tầng 1:** Nhị phân `AI` (`S2-CG`) vs `Nguoi` (`S1 + S2-OR`), **chỉ dùng văn bản đã chuẩn hoá (`src.serve.preprocess` → `text_clean`)**, cấm toàn bộ cột rò nguồn (`vp`, `rating`, `category_raw`, `product_id`, `product_title`, `review_date`, `review_title`, `n_helpful`, `n_photos`).

---

## 1. Bảng 6.3 — Danh sách phương pháp Tầng 1 đã chốt chính thức

| # | Phương pháp (paper) | Họ | Phương thức học | Nguồn (bản cũ / bổ sung mới) | Giữ hay bỏ & Lý do | Người chạy | Trạng thái |
|---|---|---|---|---|---|---|---|
| **0** | **Baseline mô hình đơn giản:** `TF-IDF (1–2 gram) + LogisticRegression` | ML tuyến tính | Giám sát | Có sẵn (Task 13) | **Giữ làm mốc H0** — Val Task 13 đạt `Macro-F1 = 0,93733` (`F1_AI = 0,90122`, `FPR = 0,93%`). | Lâm | **Đã xong (Task 13)** |
| **1** | **`NBSVM`** (`TF-IDF 1–2 gram` + Naive Bayes log-count ratio + `LogisticRegression`) *(Salminen et al., JRCS 2022)* | ML cổ điển | Giám sát | **Bổ sung / nâng cấp** thay `ComplementNB` cũ | **Giữ & nâng cấp** — Cùng paper gốc tạo bộ S2 (bài gốc báo `0,95` trên S2), thay cho `ComplementNB` không gắn paper và `SVD+LR` bị trùng họ baseline. | Lâm | **Đã chạy xong:** Val `Macro-F1 = 0,93156` (`ID_24_t1_classical_ml.ipynb`) |
| **2** | **`TF-IDF (1–2 gram) + Calibrated LinearSVC`** *(kế thừa `run_classical_b6.py`; chuẩn SVM văn bản)* | ML cổ điển | Giám sát | Bản cũ giữ lại (`classical/`) | **Giữ** — Đại diện họ SVM lề lớn trên không gian TF-IDF đầy đủ, bọc `CalibratedClassifierCV` xuất xác suất cho ghép tầng. | Lâm | **Đã chạy xong:** Val `Macro-F1 = 0,95033`, vượt LR `CI95 > 0` (`ID_24_t1_classical_ml.ipynb`) |
| **3** | **`TF-IDF SVD-128 + Stylometry thuần văn bản + LightGBM`** *(Ke et al., NeurIPS 2017; kế thừa `run_lightgbm_b6.py`)* | ML (GBDT / Cây) | Giám sát | Bản cũ giữ lại (`lightgbm/`) | **Giữ** — Đại diện họ cây tăng cường (GBDT); sửa từ đa lớp sang `objective="binary"`, bỏ toàn bộ cột rò nguồn. | Lâm | **Đã chạy xong:** Val `Macro-F1 = 0,95113`, vượt LR `CI95 > 0` (`ID_24_t1_classical_ml.ipynb`) |
| **4** | **`TextCNN`** (`Embedding + Multi-kernel Conv1D [3,4,5] + MaxPool + Linear`) *(Kim, EMNLP 2014)* | **DL phi-Transformer** | Giám sát | **Bổ sung mới** (họ DL bị thiếu code) | **Chốt bổ sung** — Phủ họ DL nhẹ, gọn (~10–15p GPU Kaggle cho 5-fold OOF + full), nhanh và phù hợp CPU demo hơn mạng RNN lớn. | Lâm *(Kaggle T4)* | **Đã chạy xong trên Kaggle:** Val **`Macro-F1 = 0,94876`** (`F1_AI = 0,92078`, `delta = +0,0123`, `CI95 > 0`) |
| **5** | **`TV1: DeBERTa-v3-base + CrossEntropy`** *(He et al., ICLR 2023)* | **Transformer** | Fine-tune toàn phần | Bản cũ giữ lại (`TV1_DEBERTA_CE/`) | **Giữ** — Mô hình Transformer đối chứng chuẩn CE Loss, cập nhật `eval_strategy` / `processing_class` và `load_split()`. | Hải *(Task 25)* | **Giao Hải (Task 25)** |
| **6** | **`TV2: DeBERTa-v3-base + CoCoDet (CSM-Loss)`** *(Chen et al., ACL 2026 — CoCoNUTS)* | **Transformer** | Fine-tune (CSM-Loss) | Bản cũ giữ lại (`TV2_COCONUTS/`) | **Giữ làm chủ lực Transformer** — Đúng bài báo phát hiện AI-review mới nhất (ACL 2026); ưu tiên chạy `DeBERTa-v3`, mở rộng `ModernBERT-base` nếu dư quota. | Hải *(Task 25)* | **Giao Hải (Task 25)** |
| **7** | **`TV3: DistilBERT-base-uncased + CE`** *(Sanh et al., 2019)* | **Transformer (Nhẹ)** | Chưng cất / Fine-tune | Bản cũ giữ lại (`TV3_DISTILBERT/`) | **Giữ** — Mốc đối chứng chi phí suy luận CPU/GPU cho yêu cầu demo `<= 3 phút` (Plan §11.3 A9). | Hải *(Task 25)* | **Giao Hải (Task 25)** |
| **8** | **`GPT-2 Zero-shot Perplexity & Log-Rank Detector`** *(Solaiman et al., 2019; Mitchell et al., ICML 2023 — chế độ hộp trắng)* | **LLM / Zero-shot** | Zero-shot + hiệu chỉnh OOF tuyến tính | **Bổ sung mới** (họ LLM/Zero-shot còn thiếu) | **Chốt bổ sung gọn** — Phủ họ LLM/Zero-shot chỉ trong ~7,3p GPU (không tốn ~15–20h train LoRA phá vỡ lịch GPU Task 23 của Hải). **Cảnh báo bắt buộc (Plan §6.3):** Đánh giá **hộp trắng (white-box)** vì lớp `AI` (`S2-CG`) được sinh từ GPT-2. | Lâm *(Kaggle T4)* | **Đã chạy xong trên Kaggle (white-box):** Val `Macro-F1 = 0,92858` (`ROC-AUC = 0,97354`, `ID_24_t1_zeroshot_gpt2.ipynb`) |
| — | *Các bản cũ bị BỎ:* `Smoke-test head` (`run_deep_b6.py`), `Soft Voting` (`run_classical_b6.py`), `SVD+LR`, `boom.ipynb` (chỉ inference test gốc), và 5 tên chưa có code ở bản cũ | — | — | Đồ án cũ | **BỎ** — Trùng họ, không gắn paper gốc, script test cắt dữ liệu cũ hoặc không tồn tại mã nguồn trong repo lưu trữ (`khao_sat_sota_tang1.md`). | — | **Đã loại** |

---

## 2. Kiểm tra điều kiện "đạt SOTA" Tầng 1 (Plan §6) & Phân công thực thi

- **Độ phủ phương pháp (Plan §6a):** Sau khi chốt Bảng 6.3, Tầng 1 có **1 baseline (`#0`) + 8 phương pháp SOTA (`#1..#8`)**, phủ đủ **4 họ riêng biệt**:
  1. **ML cổ điển / GBDT:** `TF-IDF+LR` (`#0`), `NBSVM` (`#1`), `Calibrated LinearSVC` (`#2`), `LightGBM` (`#3`).
  2. **DL phi-Transformer:** `TextCNN` (`#4`).
  3. **Transformer:** `DeBERTa-v3+CE` (`#5`), `CoCoDet/CSM-Loss` (`#6`), `DistilBERT` (`#7`).
  4. **LLM / Zero-shot:** `GPT-2 Zero-shot Perplexity & Log-Rank` (`#8`, gắn nhãn white-box).
- **Lý do không chạy thêm `Qwen2.5-3B LoRA` cho Tầng 1:** Theo [ID_23_lich_gpu_kaggle_nhom4.md](ID_23_lich_gpu_kaggle_nhom4.md), Hải đã dành ~18–21 giờ GPU ở T2 cho `#5, #6, #7` Tầng 1 và dồn quota T3 cho Tầng 2 (`DeBERTa`, `RoBERTa+LSTM`, `Qwen2.5-3B`, nơi baseline hiện chỉ đạt `~0,609` so với `0,937` ở Tầng 1). Vì vậy dùng `GPT-2 Zero-shot` là phương án tối ưu tài nguyên mà vẫn hoàn thiện họ thứ 4.
- **Yêu cầu bàn giao từ Hải ở Task 25 (`#5, #6, #7`):**
  - Chạy trên split khoá Task 11 (`load_split()`), đầu vào `text` đã chuẩn hoá đồng nhất (`src.serve.preprocess`), `seed = 317`.
  - Bắt buộc xuất đủ **2 file dự đoán `.parquet`** (`review_id, y_true, p, y_pred, group_id`) gồm `oof` (5-fold trên `train`, cột `fold`) và `val`, kèm SHA-256 checkpoint để Lâm ghép tầng và quét ngưỡng `tau_1` ở **Task 35**.

---

## 3. Khung 5 tiêu chí các phương pháp bổ sung / giữ ở Task 24

*(Phần Transformer `#5–#7` Hải cập nhật thêm khi chạy xong Task 25; chi tiết bài gốc và đối chứng từng phương pháp xem trong `06_Results/b6_mo_hinh/phieu_tai_lap/t1_*.md`.)*

| Tiêu chí | `#1 NBSVM` (Salminen 2022) | `#2 Calibrated LinearSVC` | `#3 LightGBM` (SVD-128 + Stylometry) | `#4 TextCNN` (Kim 2014) | `#8 GPT-2 Zero-shot` (White-box) |
|---|---|---|---|---|---|
| **Thời gian / Độ phức tạp** | Fit CPU rất nhanh (~vài giây/fold); $O(\text{nnz})$ | Fit CPU + calibration (`cv=3`) nhanh; $O(\text{nnz})$ | SVD $O(\text{nnz} \cdot 128)$ + cây nông CPU (~30–60s) | GPU T4 ~10–15p cho 5-fold + full; $O(L \cdot k \cdot d)$ | Inference GPT-2 124M ~15–20p GPU T4; $O(L^2 \cdot d)$ |
| **Loại mô hình** | ML tuyến tính (Bayes + LR) | ML tuyến tính (SVM lề lớn) | ML phi tuyến (GBDT) | Học sâu tích chập 1D (CNN) | Zero-shot LLM (chế độ hộp trắng) |
| **Ý tưởng cốt lõi** | Trọng số hoá TF-IDF bằng log-odds từng n-gram giữa AI/Người rồi học siêu phẳng LR | Tối đa hoá biên phân tách SVM trên không gian n-gram và hiệu chỉnh Platt (`sigmoid`) thành xác suất | Kết hợp chủ đề tiềm ẩn SVD với 12 đặc trưng phong cách câu/từ thuần văn bản để bắt mẫu phi tuyến | 3 bộ lọc `Conv1d` kích thước `3, 4, 5` song song trích cụm từ n-gram liên tục rồi `GlobalMaxPool` | Đo perplexity (`NLL`), `log-rank` và entropy từng token dưới GPT-2 rồi hiệu chỉnh 3 chiều về `p_AI` |
| **Ưu điểm** | Rất nhanh, đối chiếu thẳng paper gốc S2, dễ giải thích từng n-gram | Chống nhiễu chiều cao tốt, xác suất mượt sau calibration | Bắt tương tác phi tuyến (độ dài × TTR × thành phần SVD) không cần GPU | Bắt cụm từ cục bộ tốt hơn BoW/TF-IDF, suy luận CPU demo cực nhanh | Không cần fine-tune LLM, kiểm chứng được tín hiệu phân phối sinh của GPT-2 |
| **Nhược điểm** | Không nắm thứ tự từ xa hơn 2-gram | Chậm hơn LR/NBSVM do bước hiệu chỉnh nội bộ 3-fold | Giảm chiều SVD làm mất chi tiết n-gram hiếm | Chưa tận dụng ngữ cảnh ngữ nghĩa sâu như Pretrained Transformer | Phụ thuộc giả định phân phối GPT-2 ("hộp trắng"), kém tổng quát sang LLM đời mới |
