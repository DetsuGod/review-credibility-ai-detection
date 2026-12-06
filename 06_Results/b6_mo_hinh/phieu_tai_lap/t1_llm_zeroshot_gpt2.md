# Phiếu tái lập Tầng 1 — Phương pháp #5 (LLM Zero-shot): GPT-2 Perplexity / LogRank / Entropy — bản `v1`

- **Mã phương pháp (Bảng 6.3):** `#5` (Họ LLM / Zero-shot) — **Gắn cờ `[white-box]` theo Plan §6.3**
- **Người phụ trách:** Lâm (Task 24)
- **Bài báo gốc:** Mitchell, E., Lee, Y., Khazatsky, A., Manning, C. D., & Finn, C. (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature* (ICML 2023) & thống kê xác suất nền (Solaiman et al., 2019 — GLTR / LogRank / Entropy).

## 1. Nguồn code & Quy ước phòng chống thiên lệch
- **Mã nguồn:** `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` (đã cập nhật cho `v1_opspam` + `v1_deception`).
- **Trích đặc trưng không huấn luyện mô hình ngôn ngữ:** dùng nguyên gốc mô hình ngôn ngữ `gpt2` (`batch_size=16`, `max_len=256`, tính logsumexp tại chỗ để chống OOM GPU T4) trích 3 đặc trưng zero-shot: `-mean_NLL`, `-mean_log_rank`, `-mean_entropy` theo chunk `5.000` dòng (kèm `auto_resume` từ file chunk nếu hết phiên Kaggle), sau đó hiệu chỉnh xác suất bằng `StandardScaler + LogisticRegression(C=1.0)` trên train `S2` (OOF 5-fold theo `group_id`).
- **Cảnh báo bắt buộc (`white-box`):** Nguồn `S2-CG` trong dataset chính do GPT-2 sinh ra, nên đánh giá giữa `GPT-2` detector và `GPT-2` generator là **hộp trắng (white-box)**, không đặt ngang hàng để chọn làm SOTA triển khai tổng quát mà dùng làm **mốc tham chiếu phát hiện phân phối GPT-2** và kiểm tra độ nhạy **FPR lệch lĩnh vực** trên `OpSpam S1` (`319`) & `v1_deception` (`566`).

## 2. Trạng thái thực nghiệm `v1` (`seed = 317`)
- **Trạng thái hiện tại:** **Chờ chạy lại trên Kaggle GPU (`v1_opspam` + `v1_deception`)** — toàn bộ code/cell trong `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` đã được sinh mới cho `v1` và kiểm tra cú pháp AST thành công.
- Sau khi chạy xong trên Kaggle, kết quả `OOF S2`, `Val S2`, `OpSpam S1 FPR`, `Deception FPR` và `checkpoint_sha256` sẽ được điền trực tiếp vào bảng bên dưới và `06_Results/nhat_ky_thuc_nghiem.csv`.

| Split | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR S2` | `FPR OpSpam S1` | `FPR Deception` | `ECE` |
|---|---|---|---|---|---|---|---|---|
| `oof S2` (`N=28.259`) | *Chờ chạy Kaggle `v1`* | — | — | — | — | — | — | — |
| `val S2` (`N=6.057`) | *Chờ chạy Kaggle `v1`* | — | — | — | — | — | — | — |
