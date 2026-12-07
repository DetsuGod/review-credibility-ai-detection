# [Task 33 — Bản `v1`] Tái lập & Tinh chỉnh Tầng 2 nhánh Transformer / LLM (`v1-opspam` & `v1-deception`)

- **Mã công việc:** `[33]` (Tuần T3 — Mục plan `6.1`, `6.2`, `10.4`, `16`; thực hiện theo Quyết định đổi dữ liệu T2 ngày `05–06/12/2026`)
- **Người phụ trách:** Vũ Đình Hải · **Bàn giao trực tiếp cho:** Kiệt (Task 37 stacking / làm giàu OOF), Lâm (Task 35 quét ngưỡng $\tau_2$ & ghép Pipeline 2 tầng `v1`), và **Task 40** (kiểm tra ổn định 5 seed Top-2 nhánh Transformer/LLM).
- **Nguyên tắc dữ liệu & chống rò rỉ (`SPLIT_LOCK`):**
  - Chế độ **thuần văn bản 100% (`feature_mode = "text_only"`)**, chuẩn hóa thống nhất qua `normalize_text` khớp bit-for-bit `src.serve.preprocess`, **không** dùng `polarity` hay bất kỳ metadata nào làm đặc trưng đầu vào (`polarity` chỉ dùng cho phân tầng bootstrap & tách lỗi).
  - **Không gộp** `v1-opspam` với `v1-deception` khi huấn luyện hoặc chọn siêu tham số; **tuyệt đối không mở `test.parquet`** ở cả hai bộ.
  - Khóa SHA-256 đầu vào xác thực 100% trên cả 3 notebook Kaggle Tesla T4 (`15,64 GB` VRAM):
    - `v1-opspam` (`source == "S1"`): `train = 959` (`Giả=480, Thật=479`, SHA-256 `6211af39...5b620b`), `val = 319` (`Giả=160, Thật=159`, `ott_fold=1`, SHA-256 `bf061ad1...7343033`).
    - `v1-deception`: `train = 1.701` (`Giả=982, Thật=719`, SHA-256 `41afa5eb...94fd2f`), `val = 566` (`Giả=327, Thật=239`; `hotel=375, doctor=111, restaurant=80`, SHA-256 `31021d0c...8085f2e1`).
    - Chéo lĩnh vực (Li et al., 2014): `train v1-opspam` → chấm chỉ phần **`restaurant + doctor`** của `val v1-deception` (**`N = 191`**, `restaurant=80, doctor=111`, **0 dòng trùng OpSpam**; không chấm chéo lên phần `hotel` của Deception).
- **Notebook chứng minh (Kaggle T4, giữ đủ output):**
  - `03_SourceCode/kaggle/ID_33_t2_deberta_v3_v1.ipynb`
  - `03_SourceCode/kaggle/ID_33_t2_roberta_lstm_v1.ipynb`
  - `03_SourceCode/kaggle/ID_33_t2_llm_qwen3b_rslora_v1.ipynb`

---

## 1. Bảng tổng hợp hiệu năng 3 mô hình Transformer / LLM (`seed = 317`, ngưỡng mặc định `0,50`)

### 1.1 Benchmark chính `v1-opspam` (`N_train = 959`, `N_val = 319`, `ott_fold = 1`)

| PP (Bảng 6.2) | Mô hình (`text_only`) | Best HP (`lr / L / ep`) | OOF Macro-F1 (`N=959`) | Val Macro-F1 (`CI95` phân tầng 16 tầng) | Val `F1_Gia` / `F1_That` | Val Acc | Val ROC-AUC | Val PR-AUC | Val FPR@0,5 | Val ECE | Ott 4-fold CV (`N=1.278`, bỏ fold 3) | Cross-domain `rest+doc` (`N=191`) |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| *T14* | *Baseline `TF-IDF + LR (text_only)`* | *—* | *0,87270* | *0,85270* `[0,8149, 0,8902]` | *0,8536 / 0,8517* | *0,85270* | *0,91490* | *0,91420* | *15,09%* | *0,24990* | *0,8723 ± 0,0225* | *—* |
| *T22 #2a* | *ML mạnh nhất: `Hybrid CalibLinearSVC`* | *—* | *0,86430* | *0,84830* `[0,8091, 0,8835]` | *—* | *—* | *0,91010* | *0,90360* | *23,90%* | *0,07120* | *0,8713 ± 0,0227* | *0,7632 (AUC 0,8437)* |
| **PP 4** | **`DeBERTa-v3-base`** *(Geetha 2025)* | `2e-5 / 256 / 2` | `0,86789` | **`0,87650`** `[0,8416, 0,9089]` | `0,8889 / 0,8641` | `0,87774` | `0,95696` | `0,95133` | `22,01%` | `0,10394` | `0,89005 ± 0,00975` | `0,74249` (`AUC 0,9218`) |
| **PP 5** | **`RoBERTa-base + Enhanced LSTM`** *(Mohawesh 2024)* | `3e-5 / 512 / 2` | `0,89448` | `0,82728` `[0,7885, 0,8665]` | `0,8517 / 0,8029` | `0,83072` | `0,95517` | `0,95633` | `30,82%` | `0,16622` | `0,88620 ± 0,04993` | `0,72279` (`AUC 0,8907`) |
| **PP 6** | **`Qwen2.5-3B-Instruct + rsLoRA 4-bit`** *(Miah 2025)* | `2e-4 / 512 / 3` | **`0,90302`** | **`0,92476`** **`[0,8965, 0,9530]`** | **`0,9245 / 0,9250`** | **`0,92476`** | **`0,97791`** | **`0,97919`** | **`6,92%`** | **`0,05258`** | **`0,93035 ± 0,00822`** | **`0,89834`** (**`AUC 0,9566`**) |

### 1.2 Benchmark đa lĩnh vực `v1-deception` (`N_train = 1.701`, `N_val = 566`, đo tách biệt)

| PP (Bảng 6.2) | Mô hình (`text_only`) | Best HP (`lr / L / ep`) | OOF Macro-F1 (`N=1.701`) | Val Macro-F1 (`CI95` phân tầng) | Val `F1_Gia` / `F1_That` | Val Acc | Val ROC-AUC | Val PR-AUC | Val FPR@0,5 | Val ECE | Theo miền (`hotel` / `rest.` / `doctor`) |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| *T14* | *Baseline `TF-IDF + LR (text_only)`* | *—* | *0,77650* | *0,75080* `[0,7125, 0,7855]` | *0,8349 / 0,6667* | *0,77920* | *0,88730* | *0,91220* | *47,70%* | *0,18760* | *0,7662 / 0,7103 / 0,7134* |
| *T14 bal.* | *Baseline `TF-IDF + LR (balanced)`* | *—* | *0,83880* | *0,79430* | *0,8296 / 0,7591* | *0,80040* | *0,88770* | *0,91260* | *25,52%* | *0,18620* | *—* |
| *T22 #2a* | *ML mạnh nhất: `Hybrid CalibLinearSVC`* | *—* | *0,83130* | *0,80790* `[0,7752, 0,8395]` | *—* | *—* | *0,89360* | *0,92160* | *28,03%* | *0,11340* | *0,8017 / 0,8614 / 0,7755* |
| **PP 4** | **`DeBERTa-v3-base`** | `3e-5 / 256 / 2` | `0,87611` | `0,84858` `[0,8189, 0,8776]` | `0,8876 / 0,8095` | `0,85866` | `0,94559` | `0,95093` | `28,87%` | `0,12559` | `0,8369 / 0,8994 / 0,8423` |
| **PP 5** | **`RoBERTa-base + Enhanced LSTM`** | `3e-5 / 256 / 3` | `0,87129` | `0,87266` `[0,8445, 0,9001]` | `0,8943 / 0,8511` | `0,87633` | `0,94655` | `0,95786` | `16,32%` | `0,10297` | `0,8557 / 0,8871 / 0,9189` |
| **PP 6** | **`Qwen2.5-3B-Instruct + rsLoRA 4-bit`** | `2e-4 / 512 / 3` | **`0,90264`** | **`0,91211`** **`[0,8876, 0,9343]`** | **`0,9286 / 0,8957`** | **`0,91519`** | **`0,97068`** | **`0,97755`** | **`13,81%`** | **`0,06119`** | **`0,9033 / 0,9500 / 0,9105`** |

---

## 2. Kiểm định Bootstrap ghép cặp phân tầng (`B = 2.000`, `seed = 317`) & Quét ngưỡng $\tau_2$ thuần trên OOF

### 2.1 So sánh ghép cặp giữa 3 mô hình nhánh Transformer / LLM (tại ngưỡng mặc định `0,50`)

| Benchmark | Cặp so sánh | $\Delta$ Macro-F1 | CI95% phân tầng | Có ý nghĩa thống kê? |
|---|---|---:|---|---|
| `v1-opspam` (16 tầng `entity\|y\|polarity`) | **`Qwen2.5-3B` − `DeBERTa-v3`** | **`+0,04826`** | **`[+0,01305, +0,08368]`** | **Có (`True`)** |
| `v1-opspam` (16 tầng) | **`Qwen2.5-3B` − `RoBERTa+LSTM`** | **`+0,09748`** | **`[+0,05827, +0,13503]`** | **Có (`True`)** |
| `v1-opspam` (16 tầng) | **`DeBERTa-v3` − `RoBERTa+LSTM`** | **`+0,04922`** | **`[+0,01662, +0,07982]`** | **Có (`True`)** |
| `v1-deception` (6 tầng `domain\|y`) | **`Qwen2.5-3B` − `RoBERTa+LSTM`** | **`+0,03945`** | **`[+0,01460, +0,06429]`** | **Có (`True`)** |
| `v1-deception` (6 tầng) | **`Qwen2.5-3B` − `DeBERTa-v3`** | **`+0,06353`** | **`[+0,03654, +0,09168]`** | **Có (`True`)** |
| `v1-deception` (6 tầng) | `RoBERTa+LSTM` − `DeBERTa-v3` | `+0,02408` | `[-0,00283, +0,05133]` | Không (`False`) |

### 2.2 Tiềm năng quét ngưỡng $\tau_2$ thuần trên `OOF` (tham khảo cho Task 35 — không chạm `val` khi chọn ngưỡng)

| Mô hình | Benchmark | Mặc định `@0,50` (`Val F1` / `FPR`) | $t^*_{\text{F1}}$ (OOF) → `Val F1` / `FPR` | $t^*_{\text{FPR}\le 10\%}$ (OOF) → `Val F1` / `FPR` |
|---|---|---|---|---|
| **PP 6 `Qwen2.5-3B`** | `v1-opspam` | `0,92476` / **`6,92%`** | `0,530` → **`0,92476` / `6,29%`** | `0,530` → **`0,92476` / `6,29%`** |
| **PP 4 `DeBERTa-v3`** | `v1-opspam` | `0,87650` / `22,01%` | `0,890` → `0,89304` / `16,35%` | `0,925` → **`0,89952` / `13,84%`** |
| **PP 5 `RoBERTa+LSTM`** | `v1-opspam` | `0,82728` / `30,82%` | `0,925` → `0,84112` / `27,04%` | `0,925` → `0,84112` / `27,04%` |
| **PP 6 `Qwen2.5-3B`** | `v1-deception` | `0,91211` / `13,81%` | `0,435` → `0,91009` / `14,64%` | `0,580` → **`0,92350` / `10,88%`** |
| **PP 5 `RoBERTa+LSTM`** | `v1-deception` | `0,87266` / `16,32%` | `0,600` → `0,87471` / `15,48%` | `0,860` → `0,87927` / `12,13%` |
| **PP 4 `DeBERTa-v3`** | `v1-deception` | `0,84858` / `28,87%` | `0,730` → `0,85924` / `25,94%` | `0,950` → `0,86527` / `21,34%` |

---

## 3. Phân tích lưới siêu tham số, tách lỗi & đối chiếu 4-fold Ott

### 3.1 Kết quả lưới siêu tham số nhỏ (`lr × max_len`)

Toàn bộ bảng lưới đầy đủ được lưu tại `06_Results/b6_mo_hinh/id33_outputs/grid_*.csv`:
- **`DeBERTa-v3-base` (6 cấu hình/bộ):**
  - `v1-opspam`: chọn `lr=2e-5, L=256, best_ep=2` (`grid Val F1 = 0,88633`); điểm đáng chú ý là `lr=2e-5, L=512, best_ep=3` đạt sát nút `0,88379` với `FPR` thấp hơn (`15,72%` vs `19,50%`).
  - `v1-deception`: chọn `lr=3e-5, L=256, best_ep=2` (`grid Val F1 = 0,86813`, `ECE = 0,04301`).
- **`RoBERTa-base + Enhanced LSTM` (6 cấu hình/bộ):**
  - `v1-opspam`: chọn `lr=3e-5, L=512, best_ep=2` (`grid Val F1 = 0,85183`, `FPR = 22,01%`).
  - `v1-deception`: chọn `lr=3e-5, L=256, best_ep=3` (`grid Val F1 = 0,87380`, `FPR = 21,76%`).
- **`Qwen2.5-3B-Instruct + rsLoRA 4-bit` (4 cấu hình/bộ):**
  - Cả `v1-opspam` (`0,91848` vs `0,90281 / 0,89622 / 0,88401`) và `v1-deception` (`0,91755` vs `0,91376 / 0,89718 / 0,89584`) đều hội tụ nhất quán về cùng cấu hình tối ưu **`lr = 2e-4, max_len = 512, best_epoch = 3`**, khẳng định ngữ cảnh dài `512` token giúp LLM đọc trọn cấu trúc kể chuyện của review khách sạn/bác sĩ/nhà hàng.

### 3.2 Tách lỗi theo cực tính, khách sạn & chuyển giao chéo lĩnh vực

1. **Tách lỗi theo cực tính `v1-opspam` (`neg=159` / `pos=160`):**
   - `Qwen2.5-3B`: cân bằng tuyệt đối giữa 2 cực tính (**`neg = 0,92453`**, `FPR = 6,33%`; **`pos = 0,92500`**, `FPR = 7,50%`).
   - `DeBERTa-v3` (`neg = 0,85302`, `FPR = 26,58%` vs `pos = 0,89943`, `FPR = 17,50%`) và `RoBERTa+LSTM` (`neg = 0,77881`, `FPR = 39,24%` vs `pos = 0,87374`, `FPR = 22,50%`) đều dễ tố oan hơn trên review tiêu cực thật (review chê thường mang cảm xúc mạnh và đại từ ngôi 1).
2. **Độ ổn định qua 4-fold `ott_fold` (`{1, 2, 4, 5}`, `N = 1.278`, bỏ `fold 3` của `test`):**
   - `Qwen2.5-3B`: **`0,93035 ± 0,00822`** (`f1=0,9373, f2=0,9247, f4=0,9219, f5=0,9375`; `FPR TB = 7,53%`) — cực kỳ ổn định và **vượt mốc `LLaMA-3.1-8B` của Miah et al. (ACL 2025: `0,9224`)** dù chỉ train trên 3 fold (`~959` mẫu) thay vì 4 fold (`1.280` mẫu).
   - `DeBERTa-v3`: **`0,89005 ± 0,00975`** (`f1=0,8834, f2=0,8932, f4=0,8812, f5=0,9024`; `FPR TB = 15,83%`) — bám sát sát báo cáo Geetha et al. (2025: `0,9000`) với độ lệch chuẩn thấp dưới `1%`.
   - `RoBERTa+LSTM`: **`0,88620 ± 0,04993`** (`f1=0,8172, f2=0,8871, f4=0,9062, f5=0,9343`) — mạnh trên các fold 2/4/5 (đỉnh `0,9343` ở fold 5) nhưng hụt sâu trên đúng cụm 4 khách sạn của `fold 1` (`val` chính của đồ án), giải thích rõ vì sao OOF (`0,8945`) cao hơn Val (`0,8273`).
3. **Chuyển giao chéo lĩnh vực (`train OpSpam` → `val Deception rest+doc`, `N = 191`, 0 dòng trùng):**
   - **`Qwen2.5-3B`** đạt bước nhảy vọt: **`Macro-F1 = 0,89834`** (`ROC-AUC = 0,95664`, `FPR = 10,00%`; `restaurant = 0,91249`, `doctor = 0,88509`) — **vượt `DeBERTa-v3` (`0,74249`, `FPR 52,50%`) tới `+15,59` điểm F1** và vượt `Hybrid CalibLinearSVC` của Task 22 (`0,7632`) tới `+13,51` điểm! Điều này chứng minh LLM fine-tune bằng `rsLoRA` học tín hiệu lừa dối ngôn ngữ mang tính tổng quát xuyên lĩnh vực, thay vì học thuộc từ vựng khách sạn.
4. **Cơ chế quá tự tin (`overconfidence`) ở Encoder & khuyến nghị cho Task 35:**
   - Cả `DeBERTa-v3` (`ROC-AUC = 0,9570`) và `RoBERTa+LSTM` (`ROC-AUC = 0,9552`) đều xếp hạng xác suất rất tốt trên `v1-opspam`, nhưng xác suất bị đẩy sát `0` và `1` (dẫn tới `ECE = 0,104–0,166` và `FPR@0,5 = 22%–31%`). Chỉ cần dịch ngưỡng $t^*_{\text{FPR}\le 10\%} = 0,925$ chọn thuần trên `OOF`, `DeBERTa-v3` lập tức bật lên **`Val Macro-F1 = 0,89952`** và giảm `FPR` xuống **`13,84%`**. Ở Task 35, Lâm nên áp dụng **Temperature Scaling / Platt Calibration** trên OOF cho nhánh Encoder trước khi chọn $\tau_2$ và ghép Stacking với `Qwen2.5-3B`.

---

## 4. Khuyến nghị Top-2 nhánh Transformer/LLM cho Task 40 (5 seed `2026–2030`)

1. **Hạng 1 (Bắt buộc vào Task 40):** **`PP 6 — Qwen2.5-3B-Instruct + rsLoRA 4-bit`**
   - Dẫn đầu tuyệt đối & **có ý nghĩa thống kê (`CI95 > 0`)** trước cả 2 đối thủ trên **cả `v1-opspam` (`0,92476`) lẫn `v1-deception` (`0,91211`)**, đạt sẵn **`KPI-03 (FPR = 6,92% <= 10%)`** ngay tại ngưỡng mặc định `0,50`, hiệu chỉnh tốt nhất (`ECE = 0,0526`), và thống trị chuyển giao chéo lĩnh vực (`0,89834`). Checkpoint adapter chỉ nặng **`114,39 MB`**.
2. **Hạng 2 (Khuyến nghị vào Task 40 & phục vụ Demo CPU):** **`PP 4 — DeBERTa-v3-base`**
   - Vượt **`RoBERTa+LSTM`** có ý nghĩa thống kê trên benchmark chính `v1-opspam` (`0,87650` vs `0,82728`, `Δ = +0,04922`, `CI95 = [+0,0166, +0,0798]`), cực kỳ ổn định trên 4-fold Ott (`0,89005 ± 0,00975` vs `± 0,04993`), nhảy lên **`0,89952`** ngay khi chỉnh ngưỡng OOF, và chạy rất nhanh trên Kaggle T4 (~`15` phút trọn 5 seed cho OpSpam) cũng như suy luận CPU cho Demo.
   - *(Ghi chú bổ sung: **`PP 5 — RoBERTa-base + Enhanced LSTM`** có thế mạnh riêng trên `OOF OpSpam = 0,89448` và `Val Deception = 0,87266`, đặc biệt miền `doctor = 0,91892` — toàn bộ 5 file `.parquet` OOF/Val của PP 5 vẫn được bàn giao đầy đủ cho Kiệt ở Task 37 để kiểm chứng đóng góp đa dạng hóa trong Stacking.)*

---

## 5. Danh mục sản phẩm & khóa artifact bàn giao

- **Trong GitHub:**
  - 3 notebook Kaggle có đủ output: `03_SourceCode/kaggle/ID_33_t2_deberta_v3_v1.ipynb`, `ID_33_t2_roberta_lstm_v1.ipynb`, `ID_33_t2_llm_qwen3b_rslora_v1.ipynb`.
  - Báo cáo tổng hợp: `06_Results/b6_mo_hinh/ID_33_t2_transformer_llm_v1.md`.
  - 3 phiếu tái lập cập nhật đầy đủ `v1-opspam` & `v1-deception`: `06_Results/b6_mo_hinh/phieu_tai_lap/t2_transformer_deberta_v3_geetha2025.md`, `t2_transformer_roberta_lstm_mohawesh2024.md`, `t2_llm_qwen3b_rslora_miah2025.md`.
  - Artifact nhẹ `06_Results/b6_mo_hinh/id33_outputs/`: 3 file `summary_t2_*.json`, 6 file `grid_*.csv`, 3 file `ott4fold_cv_*.csv`.
  - Khóa SHA-256 6 checkpoint (`05_Model/checkpoint_lock.json`) và `15` dòng thực nghiệm mới (`06_Results/nhat_ky_thuc_nghiem.csv`).
- **Trên Google Drive (file lớn — không commit vào Git):**
  - `DoAnFinal/05_Model/tier2/`: 6 checkpoint `.pt` (`best_t2_*_Hai_20261207_task33_{v1opspam,v1deception}.pt`) + 3 gói tokenizer `.zip`.
  - `DoAnFinal/06_Results/b6_mo_hinh/`: 15 file dự đoán `.parquet` (`oof_preds`, `val_preds` cho `v1-opspam` & `v1-deception`, và `val_preds` `cross` cho cả 3 mô hình).
