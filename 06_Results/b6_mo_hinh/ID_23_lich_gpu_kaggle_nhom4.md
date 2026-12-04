# Lịch Dùng GPU Kaggle Theo Tuần — DS317 Nhóm 4 (Task 23)

> **Người lập:** Vũ Đình Hải (Task 23) · **Phạm vi:** Tuần T2–T4 (14/12/2026 – 03/01/2027)
> **Phần cứng đo thực tế:** Kaggle GPU **Tesla T4** (`15,64 GB` VRAM) · **Quota:** **30 giờ GPU/tuần/tài khoản**, tối đa **12 giờ/phiên** *(Hải có 2 tài khoản Kaggle = 60 giờ/tuần; cả nhóm 5 thành viên ≥ 150 giờ/tuần)*.
> **Dữ liệu đo benchmark:** `train_Len_20261203_task11_v1.parquet` (SHA-256 khớp 100% `HASHES.json`; S1 train = `34.275` dòng, `4/5 = 27.420` dòng/fold OOF; Tầng 1 train = `62.534` dòng).
> **Notebook chứng minh:** `03_SourceCode/kaggle/ID_23_t2_benchmark_100steps.ipynb` *(đã chạy đủ output trên Kaggle)*.

---

## 1. Kết quả đo thực tế 100 bước trên Kaggle Tesla T4 (`seed = 317`)

**Công thức nội suy từ 100 bước (sau 10 bước warmup) trên `train` S1 (`27.420` dòng/fold, `B_eff = 16` → `1.714` bước/epoch):**
- Thời gian 1 epoch/fold (phút) $= \dfrac{t_{100\text{s}}}{60} \times \dfrac{27.420}{100 \times 16}$
- Thời gian 1 fold ($E = 3$ epoch, giờ) $= \text{phút/epoch} \times \dfrac{3}{60} \times 1{,}10$ *(cộng 10% overhead chấm `val` + lưu checkpoint)*
- Tổng 5-fold OOF + 1 full-train (giờ) $\approx 6{,}25 \times \text{giờ/fold}$ *(1 bản đầu vào)*

| Mô hình | Cấu hình đo thực tế (`max_len`, `B_eff`, precision) | $t_{100\text{s}}$ (giây) | VRAM đỉnh (GB) | 1 epoch/fold (phút) | 1 fold (3 ep, giờ) | 5-fold OOF + full (giờ) | Đánh giá quota |
|---|---|---:|---:|---:|---:|---:|---|
| **PP 4:** `DeBERTa-v3-base` | `L=256, B=16×1, fp16` | **37,76** | **6,94** | **10,79** | **0,59** | **3,71** | **Rất nhanh** — thoải mái chạy đủ 2 bản + lưới nhỏ + 5-fold OOF + 5-seed |
| **PP 5:** `RoBERTa-base + Enhanced LSTM` | `L=256, B=16×1, fp16` | **24,85** | **3,60** | **7,10** | **0,39** | **2,44** | **Siêu nhanh** — thoải mái chạy đủ 2 bản + lưới nhỏ + 5-fold OOF + 5-seed |
| **PP 6a:** `Qwen2.5-3B-Instruct` + `rsLoRA` 4-bit *(cấu hình bảo thủ: `padding=max_length`, `grad_ckpt=True`, `3 ep`)* | `L=256, B=4×4, nf4+rsLoRA` | **815,82** | **3,85** | **233,02** | **12,82** | **80,10** | **Quá chậm nếu giữ cấu hình bảo thủ** (vượt 12h/phiên & 80h cho 5-fold) → **bắt buộc tối ưu ở T3** |
| **PP 6b:** `LLaMA-3.1-8B-Instruct` + `rsLoRA` 4-bit | *(Loại không đo thêm)* | *(> 2.000s)* | — | — | *(> 30h)* | *(> 200h)* | **Loại ngay** dựa trên kết quả PP 6a (`3B` đã 80,1h → `8B` không khả thi trên Kaggle T4) |

### Kết luận & Phương án tối ưu cho PP 6 (Họ LLM) ở Task 33 (T3)
1. **Chốt loại `LLaMA-3.1-8B-Instruct`** (không đạt TC5 trên Kaggle T4 vì 3B đã cần 80,1 giờ/bản ở cấu hình bảo thủ).
2. **Chốt giữ họ LLM bằng `Qwen2.5-3B-Instruct` (hoặc bản gọn `Qwen2.5-1.5B-Instruct`) + `rsLoRA` 4-bit** *(trên OpSpam, `Qwen2.5-3B` đạt **Macro-F1 = 0,9375** ngay ở **epoch 2** — cao nhất cả 3 mô hình và vượt `LLaMA-3.1-8B` của ACL 2025 là `0,9224`!)* với **3 tối ưu bắt buộc** khi chạy S1 ở Task 33:
   - **Tối ưu 1 (Giảm số epoch `3 → 2`):** Thực nghiệm OpSpam chứng minh `Qwen2.5-3B` đạt đỉnh tại **epoch 2** (`val_loss` thấp nhất `0,1576`, `Macro-F1 = 0,9375`; sang epoch 3 bắt đầu overfit nhẹ còn `0,9312`) → giảm **33%** thời gian ngay lập tức.
   - **Tối ưu 2 (Tắt `gradient_checkpointing` + tăng `micro_bs = 8, grad_accum = 2` + Dynamic Padding):** VRAM đỉnh đo được mới chỉ `3,85 / 15,64 GB` (còn trống tới ~11,8 GB!). Tắt `gradient_checkpointing` (tránh tính lại forward lần 2 khi backward) và dùng dynamic padding theo độ dài thực tế của review S1 giúp tăng tốc ~**2,0–2,5×** → rút thời gian **1 lượt full-train S1 (2 epoch)** xuống còn **~3,5–5,0 giờ** (vừa gọn trong 1 phiên Kaggle < 12 giờ!).
   - **Tối ưu 3 (Phân vai OOF hợp lý theo Task 33):** Chạy đủ **5-fold OOF** cho 2 mô hình Transformer cực nhanh (**PP 4 `DeBERTa-v3`: 3,71h** và **PP 5 `RoBERTa+LSTM`: 2,44h**) để bàn giao xác suất OOF Transformer Tầng 2 cho Kiệt (Task 37) và Lâm (Task 35); với **PP 6 (LLM)** chạy đủ **2 bản full-train → val (`text_only` & `text_meta`)** (~8–10 giờ tổng) — và nếu PP 6 lọt Top-2 Tầng 2 mới chạy thêm OOF/5-seed (hoặc chuyển sang `Qwen2.5-1.5B-Instruct` nhanh hơn ~2×).

---

## 2. Phân bổ Quota GPU Kaggle theo tuần (cập nhật theo số đo thực tế)

*Hải sử dụng 2 tài khoản Kaggle (Hải-Acc1 + Hải-Acc2 = **60 giờ/tuần**), đủ gánh toàn bộ phần Transformer/LLM Tầng 1 + Tầng 2 mà hầu như không phải mượn quota của Kiệt/Lên.*

| Tuần | Mốc kế hoạch | Hải — Acc 1 (30h/tuần) | Hải — Acc 2 (30h/tuần) | Khánh (30h/tuần) | Lâm / Kiệt / Lên | Tổng ước tính |
|---|---|---|---|---|---|---|
| **T2** *(14–20/12)* | Task 22, 23, 25 | • **Task 23 (ĐÃ XONG):** Benchmark 100 bước (0,3h) + OpSpam `DeBERTa-v3` (0,05h)<br>• **Task 25 (T1 Transformer):** `DeBERTa-v3-base` + `CoCoDet` trên split mới (5-fold OOF + full, ~14–16h) | • **Task 23 (ĐÃ XONG):** OpSpam `RoBERTa+LSTM` (0,03h) + OpSpam `Qwen2.5-3B rsLoRA` (0,55h)<br>• **Task 25 (T1 Transformer):** `DistilBERT` trên split mới (5-fold OOF + full, ~4–5h) | • Task 22: khởi động DL T2 (~4–6h) | • Lâm (Task 24): ~2h nếu cần | ~26–30h *(rất dư)* |
| **T3** *(21–27/12)* | **M-SOTA** (Task 32, 33, 34, 35) | • **Task 33 — PP 4 `DeBERTa-v3`:**<br>  - Lưới nhỏ `lr`/`max_len` trên val (~3h)<br>  - 2 bản `text_only` + `text_meta` (5-fold OOF + full): `2 × 3,71h ≈ 7,5h`<br>• **Task 33 — PP 5 `RoBERTa+LSTM`:**<br>  - Lưới nhỏ trên val (~2h)<br>  - 2 bản `text_only` + `text_meta` (5-fold OOF + full): `2 × 2,44h ≈ 5,0h`<br>• **Task 34 (Hướng 2 dự phòng):** ~1h<br>*(Tổng Acc 1 ≈ 18,5h / 30h)* | • **Task 33 — PP 6 `Qwen2.5-3B rsLoRA` (đã tối ưu 2 ep + dynamic pad + off grad_ckpt):**<br>  - Đo kiểm chứng cấu hình tối ưu 100 bước (~0,2h)<br>  - Bản `text_only` (full → val): ~4–5h<br>  - Bản `text_meta` (full → val): ~4–5h<br>  - Dự phòng 5-fold OOF nếu PP 6 vào Top-2 (~15–18h hoặc dùng `Qwen2.5-1.5B` ~8–10h)<br>*(Tổng Acc 2 ≈ 10–24h / 30h)* | • **Task 32 (T2 DL):** hoàn tất + Optuna (~10–14h) | • Lên (Task 31): sinh dữ liệu dọc / SBERT G2 (~4–6h)<br>• Lâm (Task 35): chủ yếu CPU | ~45–60h *(An toàn, mọi acc ≤ 24h)* |
| **T4** *(28/12–03/01)* | Ổn định **5-seed** (Task 38–41) | • **Task 40 (5 seed `2026..2030` Top-2 T2):**<br>  - `DeBERTa-v3` × 5 seed: `5 × 0,74h ≈ 3,7h`<br>  - `RoBERTa+LSTM` × 5 seed: `5 × 0,49h ≈ 2,5h`<br>  *(hoặc `Qwen2.5` × 5 seed trên Acc 2: ~18–22h)* | • **Hỗ trợ Lâm (Task 41):** 5 seed Top-2 T1 họ Transformer (~8–10h)<br>• Dự phòng 5 seed cho PP 6 nếu lọt Top-2 T2 | • **Task 39 (5 seed Top-2 T2 ML/DL):** ~4–6h | • Lên (Task 38): H0–H3 5-seed (~4–6h) | ~23–40h *(An toàn)* |
| **T5–T6** *(04–17/01)* | Lỗi + Test 1 lần | • Task 45 (SHAP/LIME giải thích trên val: ~2–3h)<br>• Dự phòng Hướng 2 (~6h) | Dự phòng | • Dự phòng ~2h | • Lâm (Task 50 `90_final_test.py` nạp checkpoint khoá hash: ~0,5h) | ~10h *(Rất dư)* |

---

## 3. Quy tắc vận hành Kaggle dùng chung (đã kiểm chứng ở Task 23)

1. **Giữ nguyên tên file gốc Drive + kèm `HASHES.json`:** Upload `train_Len_20261203_task11_v1.parquet`, `val_Len_20261203_task11_v1.parquet` và `HASHES.json` (tuyệt đối không upload `test`) vào Dataset Private `ds317-nhom4-splits`; notebook tự quét `/kaggle/input` và kiểm SHA-256.
2. **Master weights luôn ở `float32` khi bật AMP `fp16`:** Luôn gọi `.float().to(DEVICE)` với Encoder (`DeBERTa-v3`, `RoBERTa+LSTM`) và ép `p.data = p.data.float()` cho tham số `requires_grad` của PEFT để tránh lỗi `Attempting to unscale FP16 gradients` trên bản `transformers` mới của Kaggle.
3. **Checkpoint & Auto-resume bắt buộc:** Ghi nguyên tử `latest_checkpoint.pt` + `best_checkpoint.pt` mỗi epoch; luôn chạy bằng **Save Version → Save & Run All** và lưu `.ipynb` giữ nguyên output.
