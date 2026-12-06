# Phiếu tái lập Tầng 1 — Phương pháp #5 (LLM Zero-shot): GPT-2 Perplexity / LogRank / Entropy — bản `v1`

- **Mã phương pháp (Bảng 6.3):** `#5` (Họ LLM / Zero-shot) — **Gắn cờ `[white-box]` theo Plan §6.3**
- **Người phụ trách:** Lâm (Task 24)
- **Bài báo gốc:** Mitchell, E., Lee, Y., Khazatsky, A., Manning, C. D., & Finn, C. (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature* (ICML 2023) & thống kê xác suất nền (Solaiman et al., 2019 — GLTR / LogRank / Entropy).

## 1. Nguồn code & Quy ước phòng chống thiên lệch
- **Mã nguồn:** `03_SourceCode/kaggle/ID_24_t1_zeroshot_gpt2.ipynb` (đã chạy hoàn chỉnh trên Kaggle GPU `cuda` với chunk `5.000` dòng và `auto_resume=True`).
- **Trích đặc trưng không huấn luyện mô hình ngôn ngữ:** dùng nguyên gốc mô hình ngôn ngữ `gpt2` (`batch_size=16`, `max_len=256`, tính logsumexp tại chỗ chống OOM) trích 3 đặc trưng zero-shot: `-mean_NLL`, `-mean_log_rank`, `-mean_entropy`, sau đó hiệu chỉnh xác suất bằng `StandardScaler + LogisticRegression(C=1.0)` trên train `S2` (OOF 5-fold theo `group_id`).
- **Hệ số calibrator học được trên `S2` (`v1`):** `neg_mean_nll = -7,5240`, `neg_mean_log_rank = +1,9401`, `neg_mean_entropy = +3,4066`.
- **Cảnh báo bắt buộc (`white-box`):** Nguồn `S2-CG` trong dataset chính do GPT-2 sinh ra, nên đánh giá giữa `GPT-2` detector và `GPT-2` generator là **hộp trắng (white-box)**, chỉ dùng làm mốc tham chiếu chứ không chọn làm SOTA triển khai tổng quát.
- **Checkpoint SHA-256 (`gpt2_zeroshot_calibrator_v1.joblib`):** `f3ad3a50bf5e9c4a9f72acbad2f7a85e92b3c962bc862ca8cc96daf27984e17c`.

## 2. Đối chiếu kết quả thực nghiệm `v1` (`seed = 317`)

| Split | `Macro-F1` | `F1_AI` | `ROC-AUC` | `PR-AUC` | `FPR S2` | `FPR OpSpam S1` (`N=319`) | `FPR Deception` (`N=566`) | `ECE` |
|---|---|---|---|---|---|---|---|---|
| **5-fold OOF S2 (`N=28.259`)** | `0,93202` | `0,93160` | `0,97424` | `0,97427` | `6,31%` | — | — | `0,01206` |
| **`val` S2 (`N=6.057`)** | `0,93809` (`[0,9320, 0,9439]`) | `0,93792` | `0,97792` | `0,97942` | `6,07%` | `2,19%` (`7/319`) | `1,94%` (`11/566`) | `0,01581` |

- `Val All Macro-F1` (`v1_opspam` S2+S1, `N = 6.376`): `0,93993`.
- So với Baseline `TF-IDF+LR` (`0,93477`): `delta = +0,00332`, `CI95 = [-0,0049, +0,0111]` (`p_value = 0,205`, không vượt có ý nghĩa thống kê).
- Bootstrap phân tầng FPR lệch lĩnh vực:
  - `OpSpam S1`: `0,0219` (`7/319`, `CI95 = [0,0063, 0,0376]`).
  - `Deception Li 2014`: `0,0194` (`11/566`, `CI95 = [0,0088, 0,0318]`; `doctor = 1/111`, `hotel = 8/375`, `restaurant = 2/80`).
- **Nhận xét:** Dù có lợi thế `[white-box]` đối với văn phong GPT-2 của `S2-CG` (`Val S2 Macro-F1 = 0,93809`), khi kiểm tra trên văn bản Người ở miền mới (`OpSpam` / `Deception`), phương pháp zero-shot dựa trên perplexity có **FPR tố oan cao nhất toàn Bảng 6.3 (`~2%`)** — chứng minh trực quan hạn chế tổng quát của detector white-box đơn lẻ so với `LightGBM` (`0,31%–0,35%`).
