# Phiếu tái lập — Tầng 2 (PP 6): Open-source LLM (`Qwen2.5-3B-Instruct`) + `rsLoRA` 4-bit

> **Mã phương pháp:** `T2_LLM_RSLORA` · **Người phụ trách:** Vũ Đình Hải · **Task:** 23 (đã đối chiếu bài gốc, đo GPU & chốt 3B) → 33 (chạy S1 T3) → 40 (5-seed T4 nếu vào top-2)

---

## 1. Thông tin bài báo gốc & nguồn mã

- **Bài báo chính (Hiệu quả Fine-tune LLM trên OpSpam):** Miah, M. M. M., Anika, A., Shi, X., & Huang, R. (2025). *Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings*. **ACL 2025** (Volume 1: Long Papers, CORE A\*), pp. 31013–31034.
  - **DOI / PDF (Open Access):** https://doi.org/10.18653/v1/2025.acl-long.1497 · https://aclanthology.org/2025.acl-long.1497.pdf
- **Bài báo cấu hình PEFT `rsLoRA` (có mã nguồn công khai):** Papantoniou, K., Papadakos, P., & Plexousakis, D. (2025). *Evaluating LLMs on Deceptive Text Across Cultures*. **RANLP 2025** (ACL Anthology), pp. 884–893.
  - **DOI / PDF:** https://doi.org/10.26615/978-954-452-098-4-101 · https://aclanthology.org/2025.ranlp-1.101.pdf
  - **Mã nguồn chính thức (GitLab):** https://gitlab.isl.ics.forth.gr/papanton/evaluating-llms-on-deceptive-text
- **Cơ sở lý thuyết (tránh zero-shot Truth-Bias):** Markowitz & Hancock (2024), *Generative AI Are More Truth-Biased Than Humans* (JLSP Q1, Task 6).
- **Nguồn code tái lập:** Tham chiếu cấu hình `rsLoRA` (`r=16, α=8, dropout=0.05`, `all-linear`) từ GitLab của Papantoniou et al. (2025), triển khai bằng `transformers` + `peft` + `bitsandbytes` (`Qwen/Qwen2.5-3B-Instruct`, tổng **3.115.880.448 tham số**, huấn luyện **29.937.664 tham số = 0,9608%**) trên khung `03_SourceCode/kaggle/_mau.ipynb`.
- **Notebook chứng minh (có đầy đủ output):**
  - Benchmark 100 bước: `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb`
  - Đối chiếu bài gốc (OpSpam): `03_SourceCode/kaggle/ID_23_t2_llm_qwen3b_rslora_opspam.ipynb`

---

## 2. Thiết lập trong bài báo gốc

| Thành phần | Cấu hình bài báo gốc (Miah et al., 2025 & Papantoniou et al., 2025) |
|---|---|
| Kiến trúc | Open-weight LLM (`LLaMA-3.1-8B-Instruct`, `Gemma-2-9B-Instruct`, `Mistral-7B-Instruct`) fine-tune có giám sát bằng **Rank-Stabilized LoRA (`rsLoRA`)** trên toàn bộ tầng linear (`r=16`, `α=8`, `dropout=0.05`, `AdamW`) |
| Dữ liệu gốc | **OpSpam** (1.600 review khách sạn — Miah et al., 2025) và tập review giả đa ngôn ngữ/văn hóa (Papantoniou et al., 2025) |
| Đầu vào | Văn bản review (`text`) |
| Kết quả bài báo | **OpSpam (text-only — Miah et al., 2025):** `LLaMA 3.1 Finetuning` **Acc = 92,25%, Macro-F1 = 92,24%**; `Gemma 2 Finetuning` **Acc = 90,25%, Macro-F1 = 90,18%** — bỏ xa `LLaMA 3.1 Few-shot` (62,93%) và `GPT-4o Few-shot` (74,50%) |

---

## 3. Các điểm khác bài gốc & lý do

| Hạng mục | Khác biệt của nhóm | Lý do kỹ thuật / ràng buộc đồ án |
|---|---|---|
| **Chốt backbone `Qwen2.5-3B-Instruct` (loại `LLaMA-3.1-8B`)** | Dùng `Qwen/Qwen2.5-3B-Instruct` (không cần gated token) thay vì `LLaMA-3.1-8B` | Benchmark thực tế 100 bước trên Tesla T4 cho thấy 3B ở cấu hình bảo thủ đã cần `815,82s/100 bước` → bản 8B không khả thi trong quota Kaggle GPU. Ngược lại, `Qwen2.5-3B` đã **vượt LLaMA-3.1-8B trên OpSpam (+1,50% F1)**! |
| **Lượng tử hoá 4-bit (QLoRA + rsLoRA)** | `BitsAndBytesConfig(load_in_4bit=True, nf4, double_quant=True)` + `LoraConfig(r=16, lora_alpha=8, lora_dropout=0.05, use_rslora=True, target_modules="all-linear")`, ép tham số trainable về `float32` | Phù hợp giới hạn VRAM Tesla T4 (chỉ tốn **`3,85 GB`** VRAM!) và tránh lỗi `GradScaler` trên `transformers` mới. |
| **Đầu phân loại xác suất (`SequenceClassification`)** | Dùng `AutoModelForSequenceClassification(num_labels=2)` xuất trực tiếp xác suất $p_{\text{Giả}} \in [0, 1]$ | Khớp trực tiếp hàm $g_2(t, m)$ để Lâm quét ngưỡng $\tau_2$ (Task 35) và Kiệt stacking (Task 37). |
| **Kế hoạch tối ưu tốc độ cho S1 ở Task 33** | Tắt `gradient_checkpointing` (do VRAM còn trống ~11,8 GB), nâng `batch_size=8, grad_accum=2`, dùng dynamic padding và huấn luyện **2 epoch** (hoặc dự phòng `Qwen2.5-1.5B-Instruct`) | Trên OpSpam mô hình đã đạt đỉnh ngay tại **epoch 2** (`val_loss=0,1576`, `Macro-F1=0,9375`; epoch 3 overfit nhẹ xuống `0,9312`). Tối ưu này giảm thời gian ~3× để chạy gọn full-train S1 trong 1 phiên Kaggle < 12 giờ. |
| **Xử lý lệch lớp, chống lối tắt & 2 bản S1** | `CrossEntropyLoss(weight=...)` + `normalize_text_common` + chạy 2 bản `text_only` và `text_meta` (`review_title`, `n_helpful`, `n_photos`) | Tuân thủ lược đồ S1 mới (`thay_doi_so_voi_plan.md` #3–4, #12, #15). |
| **Lưu checkpoint gọn** | Chỉ lưu trọng số trainable (adapter `rsLoRA` + `score` head) kèm optimizer, scheduler, RNG state | Dung lượng checkpoint rất nhẹ, resume tức thì khi phiên Kaggle ngắt. |

---

## 4. Bảng đối chiếu kết quả (Bài báo gốc vs Nhóm thực nghiệm)

| Thiết lập | Tập đánh giá | Accuracy | Macro-F1 | Balanced Acc | F1 (Thật / Giả) | FPR tố oan | Ghi chú / Giải thích chênh lệch |
|---|---|---|---|---|---|---|---|
| **Bài báo gốc** (Miah et al., ACL 2025) | OpSpam (1.600) | 0,9225 | 0,9224 | — | — | — | `LLaMA 3.1 Finetuning` (text-only) |
| **Nhóm — Đối chiếu bài gốc** *(ĐÃ CHẠY, `T23-qwen3b-rslora-opspam-f0`)* | OpSpam (Stratified fold 0: train 1.280 / val 320, seed 317, best epoch 2/3) | **0,9375** | **0,9375** | **0,9375** | **0,9367 / 0,9383** | **0,0750** | **Cao nhất cả 3 phương pháp và vượt bài báo gốc ACL 2025 (+1,50% Acc, +1,51% Macro-F1)** ngay tại **epoch 2** (`val_loss = 0,1576`) nhờ kết hợp `Qwen2.5-3B-Instruct` + `rsLoRA (r=16, α=8, all-linear)` + đầu phân loại xác suất trực tiếp. Xác nhận pipeline LLM hoạt động xuất sắc! |
| **Nhóm — Bản (a) `text_only`** | S1 `val` (seed 317) | *(chờ T3 — Task 33)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | Chỉ văn bản (`train` 34.275 dòng S1, cấu hình đã tối ưu tốc độ) |
| **Nhóm — Bản (b) `text_meta`** | S1 `val` (seed 317) | *(chờ T3 — Task 33)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | *(chờ T3)* | Văn bản + `review_title`, `n_helpful`, `n_photos` |

---

## 5. Truy vết tái lập & Chi phí GPU thực tế (Kaggle Tesla T4 15,64 GB)

- **Benchmark 100 bước trên S1 train (`L=256, B=4×4, nf4+rsLoRA, grad_ckpt=True`, seed 317 — từ `ID_23_t2_benchmark_100steps.ipynb`):**
  - Thời gian 100 bước: **`815,82` giây** | VRAM đỉnh: **`3,85` GB** *(còn dư ~11,8 GB VRAM → đủ điều kiện tắt `grad_ckpt` & tăng `micro_bs=8` ở Task 33!)*
  - Ước lượng cấu hình bảo thủ (3 ep, `padding=max_length`, `grad_ckpt=True`): `233,02` phút/epoch/fold (`12,82h`/fold, `80,10h`/5-fold+full) → **đã lập kế hoạch tối ưu còn ~3,5–5,0h/lượt full-train 2 epoch ở Task 33**.
- **Backbone chốt cuối:** **`Qwen/Qwen2.5-3B-Instruct`** *(loại `LLaMA-3.1-8B-Instruct`; giữ `Qwen/Qwen2.5-1.5B-Instruct` làm phương án dự phòng nếu cần chạy đủ 5-fold OOF + 5-seed ở T3–T4)*.
- **Lượt chạy đối chiếu OpSpam (`ID_23_t2_llm_qwen3b_rslora_opspam.ipynb`):**
  - `run_id`: `T23-qwen3b-rslora-opspam-f0` · Thời gian tổng (3 epoch): `1.933,3` giây (~32,2 phút; best epoch 2 sau `1.292,3s` ≈ 21,5 phút)
  - `checkpoint_sha256` (`best_checkpoint.pt`): `24802c666c00e4a57b66d4002a0db0a824f985ba4c6a5616c30741cc520c19d1`
  - Artifact đầu ra: `T23-qwen3b-rslora-opspam-f0_opspam_val_preds.parquet` (320 dòng), `checkpoint_lock_entry.json`, `nhat_ky_row.csv`.
