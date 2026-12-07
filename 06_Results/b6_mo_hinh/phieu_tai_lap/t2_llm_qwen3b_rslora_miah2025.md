# Phiếu tái lập — Tầng 2 (PP 6): Open-source LLM (`Qwen2.5-3B-Instruct`) + `rsLoRA` 4-bit

> **Mã phương pháp:** `T2_LLM_RSLORA` · **Người phụ trách:** Vũ Đình Hải · **Task:** 23 (đối chiếu bài gốc, đo GPU & chốt 3B) → **33 (ĐÃ HOÀN THÀNH bản `v1-opspam` & `v1-deception` — HẠNG 1 TUYỆT ĐỐI)** → 40 (5-seed Top-1 trên `v1-opspam`)

---

## 1. Thông tin bài báo gốc & nguồn mã

- **Bài báo chính (Fine-tune LLM trên OpSpam):** Miah, M. M. M., Anika, A., Shi, X., & Huang, R. (2025). *Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings*. **ACL 2025** (Volume 1: Long Papers, CORE A\*), pp. 31013–31034.
  - **DOI / PDF (Open Access):** https://doi.org/10.18653/v1/2025.acl-long.1497
- **Bài báo cấu hình PEFT `rsLoRA`:** Papantoniou, K., Papadakos, P., & Plexousakis, D. (2025). *Evaluating LLMs on Deceptive Text Across Cultures*. **RANLP 2025**, pp. 884–893.
  - **DOI:** https://doi.org/10.26615/978-954-452-098-4-101 · **GitLab:** https://gitlab.isl.ics.forth.gr/papanton/evaluating-llms-on-deceptive-text
- **Cơ sở lý thuyết (tránh zero-shot Truth-Bias):** Markowitz & Hancock (2024), *Generative AI Are More Truth-Biased Than Humans* (JLSP Q1).
- **Nguồn code tái lập:** `transformers` + `peft` + `bitsandbytes` (`Qwen/Qwen2.5-3B-Instruct`, tổng **3.115.880.448 tham số**, huấn luyện **29.937.664 tham số = 0,9608%** bằng `rsLoRA r=16, α=8, dropout=0.05, all-linear`) chạy trên Kaggle Tesla T4.
- **Notebook chứng minh (có đầy đủ output):**
  - Task 23 (đối chiếu bài gốc & benchmark 100 bước): `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb`, `03_SourceCode/kaggle/ID_23_t2_llm_qwen3b_rslora_opspam.ipynb`
  - **Task 33 (bản `v1` chính thức, hỗ trợ auto-resume qua checkpoint dataset):** `03_SourceCode/kaggle/ID_33_t2_llm_qwen3b_rslora_v1.ipynb`

---

## 2. Thiết lập trong bài báo gốc

| Thành phần | Cấu hình bài báo gốc (Miah et al., 2025 & Papantoniou et al., 2025) |
|---|---|
| Kiến trúc | Open-weight LLM (`LLaMA-3.1-8B-Instruct`, `Gemma-2-9B-Instruct`, `Mistral-7B-Instruct`) fine-tune có giám sát bằng **Rank-Stabilized LoRA (`rsLoRA`)** trên toàn bộ tầng linear (`r=16, α=8, dropout=0.05`) |
| Dữ liệu gốc | **OpSpam** (1.600 review khách sạn — Miah et al., 2025) và tập review giả đa ngôn ngữ (Papantoniou et al., 2025) |
| Đầu vào | Văn bản review (`text`) |
| Kết quả bài báo | **OpSpam (text-only — ACL 2025):** `LLaMA 3.1 Finetuning` **Acc = `92,25%`, Macro-F1 = `92,24%`**; `Gemma 2 Finetuning` Acc = `90,25%`, Macro-F1 = `90,18%` (bỏ xa few-shot `62,93%` & GPT-4o `74,50%`) |

---

## 3. Các điểm khác bài gốc & lý do (cập nhật theo Quyết định đổi dữ liệu `05–06/12/2026`)

| Hạng mục | Khác biệt của nhóm | Lý do kỹ thuật / ràng buộc đồ án |
|---|---|---|
| **Backbone `Qwen2.5-3B-Instruct` 4-bit NF4** | Dùng 3B (mã nguồn mở không cần gated token) lượng tử NF4 4-bit + `rsLoRA` thay cho 8B | Vừa vặn quota GPU Tesla T4 (chỉ tốn ~`3,85 GB` VRAM, adapter lưu chỉ **`114,39 MB`**) nhưng vẫn **vượt hiệu năng LLaMA-3.1-8B của ACL 2025**. |
| **Đầu phân loại xác suất (`SequenceClassification`)** | `AutoModelForSequenceClassification(num_labels=2)` xuất trực tiếp $p_{\text{Giả}} \in [0, 1]$ | Tương thích trực tiếp với hàm $g_2(t)$ để quét ngưỡng $\tau_2$ (Task 35) và Stacking (Task 37). |
| **Chế độ `text_only` & tách 2 benchmark** | Thuần văn bản 100% (`normalize_text` khớp `src.serve.preprocess`), không dùng `polarity` đầu vào; tách riêng `v1-opspam` và `v1-deception`, **không mở `test.parquet`** | Tuân thủ Quyết định `05–06/12/2026` (`KE_HOACH_DOI_DU_LIEU_T2.md`). |
| **Lưới siêu tham số nhỏ & Auto-resume** | Lưới 4 cấu hình (`lr ∈ {1e-4, 2e-4}` × `max_len ∈ {256, 512}`, 3 epoch, `B=4×4`, warmup 10%) + cơ chế lưu/nạp checkpoint qua `/kaggle/input` để vượt giới hạn phiên 12h | Bảo toàn 100% tính tất định (`seed = 317`) qua 2 phiên Kaggle liên tiếp mà không phải train lại từ đầu. |

---

## 4. Bảng đối chiếu kết quả (Bài báo gốc vs Task 23 vs Task 33 `v1`)

| Thiết lập | Tập đánh giá | Accuracy | Macro-F1 | Balanced Acc | F1 (`Giả` / `Thật`) | ROC-AUC / PR-AUC | FPR tố oan | ECE | Ghi chú / Giải thích chênh lệch |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Bài báo gốc** (Miah et al., ACL 2025) | OpSpam (1.600) | `0,9225` | `0,9224` | — | — | — | — | — | `LLaMA-3.1-8B Finetuning` (text-only) |
| **Task 23 (đối chiếu 1 fold gốc)** | OpSpam fold 0 (`1.280 / 320`, seed 317) | `0,9375` | `0,9375` | `0,9375` | `0,9383 / 0,9367` | — | `7,50%` | — | Vượt LLaMA-3.1-8B `+1,51%` F1 trên 80/20 chuẩn bài báo. |
| **Task 33 — `v1-opspam` OOF** | 5-fold OOF (`N=959`, `lr=2e-4, L=512, ep=3`) | **`0,90302`** | **`0,90302`** | `0,90303` | `0,9022 / 0,9038` | **`0,9662 / 0,9689`** | **`8,77%`** | **`0,05691`** | **Đứng #1 OOF** toàn bộ Tầng 2 (`FPR < 10%` ngay tại ngưỡng `0,50`). |
| **Task 33 — `v1-opspam` Val** | `val` (`N=319`, `ott_fold=1`, **CI95 `[0,8965, 0,9530]`**) | **`0,92476`** | **`0,92476`** | **`0,92478`** | **`0,9245 / 0,9250`** | **`0,9779 / 0,9792`** | **`6,92%`** | **`0,05258`** | **Đứng #1 tuyệt đối!** Vượt T14 (`0,8527`) `+7,21%`, vượt `DeBERTa-v3` `+4,83%` (`CI95 > 0`), vượt `RoBERTa+LSTM` `+9,75%` (`CI95 > 0`), đạt sẵn **KPI-03 (`FPR = 6,92% <= 10%`)**. |
| **Task 33 — `v1-opspam` 4-fold Ott CV** | `train+val` sạch (`N=1.278`, folds `{1,2,4,5}`, bỏ fold 3 `test`) | **`0,93036`** | **`0,93035 ± 0,00822`** | — | — | — | **`7,53%`** | — | `f1=0,9373, f2=0,9247, f4=0,9219, f5=0,9375`. **Vượt LLaMA-3.1-8B của ACL 2025 (`0,9224`) `+0,80%` ngay cả khi chỉ train trên 3 fold (~959 mẫu)!** |
| **Task 33 — Cross-domain** | Train `v1-opspam` → Val `Deception` `rest+doc` (`N=191`, 0 trùng) | **`0,90052`** | **`0,89834`** | — | — | **`0,9566 / 0,9653`** | **`10,00%`** | — | **`restaurant = 0,9125`, `doctor = 0,8851`!** Tổng quát hóa chéo lĩnh vực vượt trội hoàn toàn (`+15,59%` F1 so với `DeBERTa-v3`, `+13,51%` so với ML Task 22). |
| **Task 33 — `v1-deception` OOF** | 5-fold OOF (`N=1.701`, `lr=2e-4, L=512, ep=3`) | **`0,90476`** | **`0,90264`** | `0,90355` | `0,9170 / 0,8883` | **`0,9619 / 0,9687`** | **`10,43%`** | **`0,04520`** | Xác suất hiệu chỉnh xuất sắc (`ECE = 0,0452`), dẫn đầu OOF toàn bộ các họ mô hình. |
| **Task 33 — `v1-deception` Val** | `val` (`N=566`, **CI95 `[0,8876, 0,9343]`**) | **`0,91519`** | **`0,91211`** | **`0,90803`** | **`0,9286 / 0,8957`** | **`0,9707 / 0,9776`** | **`13,81%`** | **`0,06119`** | **Đứng #1 tuyệt đối trên `v1-deception`!** Theo miền: **`restaurant 0,9500`, `doctor 0,9105`, `hotel 0,9033`**. Vượt `RoBERTa+LSTM` `+3,95%` (`CI95 > 0`), vượt `DeBERTa-v3` `+6,35%` (`CI95 > 0`). Dịch ngưỡng OOF `t=0,580` đạt **`0,92350`** (`FPR 10,88%`). |

- **Tách lỗi theo cực tính (`v1-opspam` val):** cân bằng hoàn hảo — `neg (n=159): Macro-F1 = 0,92453, FPR = 6,33%` · `pos (n=160): Macro-F1 = 0,92500, FPR = 7,50%`.
- **Tách lỗi theo khách sạn (`v1-opspam` val):** `hilton 0,93741`, `sofitel 0,93741`, `james 0,92495`, `monaco 0,89859`.
- **Chi tiết lưới siêu tham số:** lưu tại `06_Results/b6_mo_hinh/id33_outputs/grid_{opspam,deception}_t2_qwen3b_rslora.csv` (`lr=2e-4, max_len=512, ep=3` dẫn đầu tuyệt đối trên cả 2 bộ dữ liệu).

---

## 5. Truy vết tái lập & Khóa checkpoint (Task 33 `v1`)

- **Môi trường:** Kaggle GPU Tesla T4 (`15,64 GB` VRAM), `seed = 317`, 4-bit NF4 + `rsLoRA` + AMP `fp16` (chạy 2 phiên nối tiếp qua checkpoint dataset `Task33_checkpoint_LLM_qwen`, khớp 100% SHA-256 đầu vào).
- **Checkpoint `v1-opspam` (chỉ adapter `rsLoRA` + `score` head):** `best_t2_qwen3b_rslora_Hai_20261207_task33_v1opspam.pt` (`114,39 MB`, Google Drive `05_Model/tier2/`)
  - **SHA-256:** `853950d48ed29f5586e8b756e7a4fb90402369584669488a38f831a4815a0759`
- **Checkpoint `v1-deception`:** `best_t2_qwen3b_rslora_Hai_20261207_task33_v1deception.pt` (`114,39 MB`, Google Drive `05_Model/tier2/`)
  - **SHA-256:** `59c85604b343c1072c1f57dd27a91d99e0ac5e231fd51771ecdc49b7371eea9e`
- **Tokenizer & dự đoán bàn giao (Google Drive):** `tokenizer_t2_qwen3b_rslora_Hai_20261207_task33_v1.zip` (`05_Model/tier2/`) và 5 file `.parquet` (`06_Results/b6_mo_hinh/`).
- **Nhật ký thực nghiệm:** 5 dòng `T33_t2_qwen3b_rslora_*` trong `06_Results/nhat_ky_thuc_nghiem.csv`.
- **Kết luận cho Task 40:** **Ứng viên Hạng 1 toàn dự án Tầng 2**, chốt vào Top-2 chạy 5 seed (`2026–2030`) ở Task 40.
