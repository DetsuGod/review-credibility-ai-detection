# Phiếu tái lập Tầng 1 — Phương pháp #8 (LLM / Zero-shot): GPT-2 Perplexity & Log-Rank [White-box]

- **Mã phương pháp (Bảng 6.3):** `#8` (Bổ sung họ LLM / Zero-shot)
- **Người phụ trách:** Lâm (Task 24 đóng gói notebook Kaggle; chạy Kaggle GPU T4 → tổng hợp số ở Task 35)
- **Tài liệu nền:** Solaiman et al. (2019) *Release Strategies and the Social Impacts of Language Models*; Mitchell et al. (ICML 2023) *DetectGPT / Log-Rank*.

## 1. Nguồn code & Cảnh báo phương pháp (Plan §6.3)
- **Notebook tái lập sẵn sàng chạy Kaggle:** `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` (kiểm SHA-256 `HASHES.json`, `seed = 317`, `text_clean` chuẩn hoá, lưu cache shard tự động resume).
- **Cảnh báo bắt buộc ("chấm hộp trắng" / white-box):** Lớp `AI` (`S2-CG`) của bộ dữ liệu được sinh bởi `GPT-2` (Salminen et al., 2022). Dùng chính `gpt2` (`124M`) tính log-xác suất/perplexity để tách `AI` vs `Nguoi` là **đánh giá hộp trắng**, không đại diện khả năng tổng quát sang các LLM đời mới (GPT-4, Claude, Gemini).

## 2. Cách tính & Chống rò rỉ
- Không fine-tune trọng số `gpt2`; chỉ inference zero-shot (`fp16`, `max_len=256`) tính 3 đại lượng thống kê thuần văn bản trên mỗi review: `neg_mean_nll`, `neg_mean_log_rank`, `neg_mean_entropy`.
- Hiệu chỉnh xác suất `p_AI` bằng `StandardScaler + LogisticRegression(C=1.0)` fit **nghiêm ngặt trong từng fold** để sinh `oof_preds_zeroshot_gpt2.parquet`, rồi fit full `train` → dự đoán `val_preds_zeroshot_gpt2.parquet`.

## 3. Kết quả thực nghiệm trên split khoá (Kaggle GPU, `seed = 317`, White-box)
- **Checkpoint SHA-256 (`05_Model/tier1/gpt2_zeroshot_calibrator.joblib`):** `bb9b6471048d537434fa12c17c48bad30e8606df94c3ce2f1feb99a01ffb0961`
- **Hệ số StandardScaler + LR học trên `train`:** `neg_mean_nll = -7,0263`, `neg_mean_log_rank = +1,3033`, `neg_mean_entropy = +3,0962`.

| Thiết lập | `Macro-F1` | `F1_AI` | `F1_Nguoi` | `ROC-AUC` | `PR-AUC` | `FPR tố oan` | `ECE` |
|---|---|---|---|---|---|---|---|
| **5-fold OOF (`train`, N=62.534)** | `0,92218` | `0,87873` | `0,96563` | `0,97014` | `0,91323` | `2,84%` | `0,00868` |
| **`val` (N=13.402)** | `0,92858` (`CI95 [0,9230, 0,9341]`) | `0,88878` | `0,96838` | `0,97354` | `0,91711` | `2,63%` | `0,01134` |

- **Kiểm định bootstrap ghép cặp theo `group_id` (`B = 2.000`, `seed = 317`, `6.341` cụm):** So với Baseline `TF-IDF+LR clean` (`0,93644`), `GPT-2 Zero-shot` thấp hơn `-0,00786` (`CI95 = [-0,01539, -0,00059]`). Kết quả này cho thấy ngay cả khi chấm hộp trắng zero-shot không fine-tune, tín hiệu n-gram và đặc trưng có giám sát (`LightGBM`, `LinearSVC`, `TextCNN`) vẫn vượt trội rõ rệt.
