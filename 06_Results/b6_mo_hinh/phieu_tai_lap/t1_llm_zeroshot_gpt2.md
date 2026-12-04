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

## 3. Trạng thái
- Đã hoàn thiện notebook & cơ chế shard cache auto-resume; sẵn sàng chạy trên Kaggle GPU (~15–20 phút). Số liệu `val`/`OOF` sẽ cập nhật sau phiên chạy Kaggle trước Task 35.
