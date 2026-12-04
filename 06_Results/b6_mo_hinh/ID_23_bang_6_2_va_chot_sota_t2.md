# Bảng chốt danh sách phương pháp Tầng 2 — Nhánh Transformer / LLM (Task 23 — Mục 6.2)

> **Sản phẩm Task 23** (nhánh Transformer / LLM của Vũ Đình Hải, đã cập nhật đầy đủ số đo thực tế từ 4 notebook chạy trên Kaggle Tesla T4 tại `03_SourceCode/kaggle/`: `ID_23_t2_benchmark_100steps.ipynb`, `ID_23_t2_deberta_v3_opspam.ipynb`, `ID_23_t2_roberta_lstm_opspam.ipynb`, `ID_23_t2_llm_qwen3b_rslora_opspam.ipynb`).
> **Đồng bộ nhánh ML/DL:** Phần ML/DL & baseline của Khánh (Task 22) đã có tại `06_Results/b6_mo_hinh/ID_22_bang_6_2_va_chot_sota_t2.md`.

---

## 1. Bảng 6.2 — Danh sách chốt Tầng 2 (phần của Hải; giữ nguyên mốc baseline của Khánh)

| # | Phương pháp (paper) | Họ | Phương thức học | Người | Kết quả bài báo | Trạng thái tái lập (đã kiểm chứng trên Kaggle T4) |
|---|---|---|---|---|---|---|
| 0 | Baseline nghiệp vụ: quy tắc hiện trạng (theo S1 mới) | Quy tắc | — | Khánh | — | Chạy ở T1 (Task 14) |
| 1 | Baseline mô hình đơn giản (`TF-IDF + LR`) | ML | Giám sát | Khánh | — | Chạy ở T1 (Task 14) |
| 2–3 | Phần ML & DL của Khánh (xem chi tiết tại `ID_22_bang_6_2_va_chot_sota_t2.md`) | ML / DL | Giám sát | Khánh | *(Đã chốt Task 22)* | T2–T3 |
| **4** | **`DeBERTa-v3-base` fine-tune** *(Geetha et al., 2025 — Scientific Reports Q1; kế thừa Kennedy et al., 2019 & Catelli et al., 2022)* | **Transformer** | Giám sát (Fine-tune full) | **Hải** | OpSpam: Acc 91,0%, F1 90,0%; Amazon/Fake Review: Acc tới 98% | **Đã chốt & vượt kiểm chứng OpSpam:** Acc **93,13%**, Macro-F1 **93,12%** (`+2,13%` Acc so với bài gốc); benchmark T4 `37,76s/100 bước` (~`3,71h` cho 5-fold OOF + full). Có phiếu `phieu_tai_lap/t2_transformer_deberta_v3_geetha2025.md`. |
| **5** | **`RoBERTa-base + Enhanced LSTM`** *(Mohawesh et al., 2024 — IJCCE Q1; kết hợp kỹ thuật xử lý lệch lớp từ Shahariar et al., 2024 — Neurocomputing Q1)* | **Transformer Hybrid** | Giám sát (Fine-tune encoder + BiLSTM) | **Hải** | OpSpam: Acc 96,03%, F1 95,36%; Deception dataset: Acc 93,15% | **Đã chốt & kiểm chứng OpSpam:** Acc **92,50%**, Macro-F1 **92,50%**, FPR tố oan thấp nhất (`6,88%`); benchmark T4 `24,85s/100 bước` (~`2,44h` cho 5-fold OOF + full). Có phiếu `phieu_tai_lap/t2_transformer_roberta_lstm_mohawesh2024.md`. |
| **6** | **`Qwen2.5-3B-Instruct` + `rsLoRA` 4-bit** *(tái lập fine-tune LLM theo Miah et al., 2025 — ACL 2025 CORE A\* & công thức `rsLoRA` từ Papantoniou et al., 2025 — RANLP 2025; loại bản 8B sau benchmark GPU)* | **LLM** | Giám sát — PEFT (`QLoRA` + `rsLoRA` 4-bit) | **Hải** | OpSpam (text-only): `LLaMA 3.1 Finetuning` Acc 92,25%, F1 92,24% (vượt few-shot 62,93% & GPT-4o 74,50%) | **Đã chốt 3B (loại 8B) & vượt kiểm chứng OpSpam:** Acc **93,75%**, Macro-F1 **93,75%** ngay ở epoch 2 (cao nhất cả 3 PP, vượt LLaMA-3.1-8B của ACL 2025 `+1,50%`); VRAM chỉ `3,85 GB` → tối ưu tắt `grad_ckpt` + 2 epoch cho S1 ở T3. Có phiếu `phieu_tai_lap/t2_llm_qwen3b_rslora_miah2025.md`. |

> **Kiểm tra điều kiện "đạt SOTA" mục 6 (a) & quy tắc S1 mới:**
> - Ghép cùng phần ML/DL + Baseline của Khánh (Task 22), Tầng 2 có **≥ 5 phương pháp SOTA + 2 baseline**, phủ trọn **4 họ (ML, DL, Transformer, LLM)**.
> - Cả 3 phương pháp của Hải đều đã **kiểm chứng thực nghiệm trên OpSpam (fold 0, seed 317)** đạt Macro-F1 từ **92,50% đến 93,75%**, xác nhận code cài đặt chính xác trước khi chạy S1 ở Task 33.
> - Sang Task 33 (T3), mỗi phương pháp chạy **2 bản** trên S1 (`text_only` và `text_meta` gồm `review_title`, `n_helpful`, `n_photos`; cấm `VP`, `rating`, `category`, `review_date`), chuẩn hoá khoảng trắng liền & nháy cong, báo cáo **Macro-F1**, **Balanced Accuracy**, **FPR tố oan**.

---

## 2. Trình bày theo khung 5 tiêu chí + Độ phức tạp (cập nhật số đo thực tế Kaggle Tesla T4)

| Tiêu chí | PP 4: `DeBERTa-v3-base` | PP 5: `RoBERTa-base + Enhanced LSTM` | PP 6: `Qwen2.5-3B-Instruct` + `rsLoRA` 4-bit |
|---|---|---|---|
| **1. Thời gian / Độ phức tạp** | **184,42M** tham số; $O(L^2 \cdot d)$. Đo thực tế T4 (`L=256, B=16, fp16`): **`37,76s`/100 bước**, VRAM **`6,94 GB`**, **`10,79 phút`/epoch/fold**, **`3,71 giờ`** cho 5-fold OOF + full-train. OpSpam (4 ep): `157,8s`. | **128,33M** tham số (`RoBERTa-base` + 2-layer BiLSTM + Attention); $O(L^2 \cdot d + L \cdot h^2)$. Đo thực tế T4 (`L=256, B=16, fp16`): **`24,85s`/100 bước**, VRAM **`3,60 GB`**, **`7,10 phút`/epoch/fold**, **`2,44 giờ`** cho 5-fold OOF + full-train. OpSpam (4 ep): `89,6s`. | **3,12B** tham số tổng (lượng tử NF4 4-bit), chỉ huấn luyện **29,94M** tham số (`0,96%` bằng `rsLoRA r=16`); $O(L^2 \cdot d_{\text{llm}})$. Đo thực tế T4 cấu hình bảo thủ (`B=4×4, grad_ckpt=True`): **`815,82s`/100 bước**, VRAM **`3,85 GB`**. Tối ưu cho T3 (2 ep, tắt `grad_ckpt`, `B=8×2`, dynamic pad): ~**3,5–5,0 giờ**/lượt full-train S1. OpSpam (3 ep): `1.933,3s`. |
| **2. Loại mô hình** | Transformer Encoder (giám sát, fine-tune toàn bộ trọng số). | Kiến trúc lai Transformer + Mạng hồi quy (Transformer Hybrid, giám sát). | Mô hình ngôn ngữ lớn Decoder-only (LLM, giám sát bằng PEFT `QLoRA` + `rsLoRA` 4-bit). |
| **3. Ý tưởng cốt lõi** | Cơ chế *Disentangled Attention* tách riêng tương tác nội dung và vị trí tương đối giúp bắt mâu thuẫn ngữ nghĩa dài câu giữa review thật và review thuê viết. | Dùng RoBERTa mã hoá ngữ cảnh mức token, đưa qua 2 tầng BiLSTM + Masked Attention Pooling để nắm cấu trúc diễn ngôn tuần tự của review dài; dùng Differential LR (`2e-5` / `1e-4`). | Tận dụng tri thức ngôn ngữ sâu của LLM mã nguồn mở và khắc phục *Truth-Bias* của zero-shot bằng fine-tune có giám sát `rsLoRA` (`r=16, α=8, dropout=0.05`) trên toàn bộ tầng linear, xuất trực tiếp xác suất $p_{\text{Giả}}$. |
| **4. Ưu điểm** | Rất nhanh và ổn định trên Kaggle T4 (`3,71h` cho 5-fold+full), đạt **93,12% Macro-F1** trên OpSpam (vượt bài gốc), lý tưởng để sinh OOF 5-fold cho Kiệt & Lâm và phục vụ demo CPU nhanh. | Nhanh nhất & nhẹ VRAM nhất trong 3 PP (`2,44h` cho 5-fold+full, chỉ `3,60 GB` VRAM), đạt **FPR tố oan thấp nhất trên OpSpam (`6,88%`)**, dễ gắn SHAP/LIME giải thích ở Task 45. | Hiệu năng cao nhất trên OpSpam (**Macro-F1 = 93,75%** ngay sau 2 epoch, vượt cả `LLaMA-3.1-8B` của ACL 2025), checkpoint adapter rất gọn, không cần API trả phí hay gated token. |
| **5. Nhược điểm** | VRAM cao hơn `RoBERTa+LSTM` (`6,94 GB` vs `3,60 GB`); cần giữ master weights ở `float32` khi bật AMP `fp16` trên `transformers` mới. | Độ chính xác trên OpSpam (1 fold, `max_len=256`) thấp hơn nhẹ so với con số công bố của bài gốc (`92,50%` vs `96,03%`); có thêm siêu tham số LR hai nhánh. | Tốc độ huấn luyện chậm hơn Transformer Encoder ~20–30× ở cấu hình bảo thủ (`grad_ckpt=True` + 4-bit trên T4), không phù hợp suy luận thời gian thực trên CPU cho demo nên ưu tiên làm đối chứng mạnh họ LLM. |
