# [Task 40 — Bản `v1`] Kiểm định ổn định 5 seed (`2026–2030`) Top-2 Tầng 2 nhánh Transformer / LLM (`v1_opspam` & `v1_deception`)

- **Mã công việc:** `[40]` (Tuần T4 — Mục plan `10.4`, `06_Results/PRE_REGISTRATION.md` §2 & §4.3 chốt `08/12/2026`, Notebook GV `C7 §2.7, §7.9`)
- **Người phụ trách:** Vũ Đình Hải · **Phục vụ trực tiếp cho:**
  - **Full Hướng 2 (`M0 → M1 → M2`, 5 seed):** Kết quả 5 seed của **Top-1 `Qwen2.5-3B-Instruct + rsLoRA 4-bit`** chính là **mốc đối chứng `M0` chính thức** (kèm 6 ô `polarity × độ dài` fit trên `train` cho Task 49).
  - **Task 45 / 49 (Phân tích lỗi):** 18 file `.parquet` từng seed + ensemble cho cả 2 mô hình.
  - **Task 50 / 51 (Chốt hệ thống cuối):** Chỉ định `representative_seed` (median) & 5-seed Ensemble làm ứng viên Tầng 2 mạnh nhất.
- **Thiết lập & Chống rò rỉ (`SPLIT_LOCK`, `text_only`):**
  - **Thuần văn bản 100%** (`normalize_text` khớp bit-for-bit `src.serve.preprocess`); **không** dùng `polarity` hay metadata làm đầu vào.
  - **Hai benchmark tách biệt hoàn toàn:** `v1_opspam` (`train = 959`, `val = 319`, SHA-256 `6211af39...` / `bf061ad1...`) và `v1_deception` (`train = 1.701`, `val = 566`, SHA-256 `41afa5eb...` / `31021d0c...`), cộng tập chéo lĩnh vực `restaurant + doctor` (`N = 191`, 0 dòng trùng OpSpam). **Tuyệt đối không mở `test.parquet`.**
  - **5 seed độc lập (`configs/seeds.yaml`):** `[2026, 2027, 2028, 2029, 2030]` với `torch.Generator` riêng cho `DataLoader`, giữ nguyên siêu tham số tối ưu từ Task 33 (không tinh chỉnh lại).

---

## 1. Top-2 ứng viên từ Task 33 & Siêu tham số khóa

1. **Top-1: `PP 6 — Qwen2.5-3B-Instruct + rsLoRA 4-bit`** *(Miah et al., ACL 2025; kiêm mốc `M0` Hướng 2)*:
   - `v1_opspam` & `v1_deception`: `lr = 2e-4, max_len = 512, epochs = 3, batch_eff = 16, rsLoRA(r=16, α=8, dropout=0.05, all-linear)`.
2. **Top-2: `PP 4 — DeBERTa-v3-base`** *(Geetha et al., Scientific Reports 2025)*:
   - `v1_opspam`: `lr = 2e-5, max_len = 256, epochs = 2, batch_eff = 16`.
   - `v1_deception`: `lr = 3e-5, max_len = 256, epochs = 2, batch_eff = 16`.

---

## 2. Bảng tổng hợp ổn định 5 seed (`mean ± std [min, max]`, ngưỡng `0,50`)

Nguồn số liệu: `06_Results/b6_mo_hinh/id40_outputs/stability_summary_*.csv` và biểu đồ `t40_v1_5seed_stability.png`.

### 2.1 Benchmark chính `v1_opspam` (`N_val = 319`, `ott_fold = 1`, mốc `T14 = 0,8527`, `T39 ML #1 CalibSVC = 0,8679`)

| Ứng viên | Macro-F1 (5 seed `TB ± Std [Min, Max]`) | `F1_Giả` TB | `F1_Thật` TB | `Recall_Giả` TB | ROC-AUC TB | FPR@0,5 TB | ECE TB | Seed đại diện (median) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Top-1: `PP 6` `Qwen2.5-3B + rsLoRA`** | **`0,90149 ± 0,01752`** `[0,88399, 0,92468]` | **`0,90353`** | **`0,89944`** | `92,13%` | **`0,97050`** | **`11,82%`** | **`0,06593`** | `2030` (`0,89324`) |
| **Top-2: `PP 4` `DeBERTa-v3-base`** | `0,84428 ± 0,02116` `[0,81039, 0,86191]` | `0,86117` | `0,82739` | **`94,75%`** | `0,93015` | `25,53%` | `0,08991` | `2028` (`0,85476`) |

- **Biến động từng seed `Macro-F1` (`2026 / 2027 / 2028 / 2029 / 2030`):**
  - `Qwen2.5-3B`: `0,92468 / 0,89024 / 0,91528 / 0,88399 / 0,89324` (đồng thuận 5/5 seed `83,70%`).
  - `DeBERTa-v3`: `0,81039 / 0,83702 / 0,85476 / 0,85731 / 0,86191`.

### 2.2 Benchmark đa lĩnh vực `v1_deception` (`N_val = 566`, mốc `T14 = 0,7508`, `T39 ML #1 CalibSVC = 0,8328`)

| Ứng viên | Macro-F1 (5 seed `TB ± Std [Min, Max]`) | `F1_Giả` TB | `F1_Thật` TB | `Recall_Giả` TB | ROC-AUC TB | FPR@0,5 TB | ECE TB | Seed đại diện (median) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Top-1: `PP 6` `Qwen2.5-3B + rsLoRA`** | **`0,90820 ± 0,00470`** `[0,90165, 0,91328]` | **`0,92405`** | **`0,89234`** | `93,76%` | **`0,96820`** | **`12,55%`** | **`0,06426`** | `2027` (`0,90997`) |
| **Top-2: `PP 4` `DeBERTa-v3-base`** | `0,84001 ± 0,00948` `[0,82655, 0,85091]` | `0,88030` | `0,79971` | **`95,35%`** | `0,93503` | `29,12%` | `0,08309` | `2030` (`0,84132`) |

- **Biến động từng seed `Macro-F1` (`2026 / 2027 / 2028 / 2029 / 2030`):**
  - `Qwen2.5-3B`: `0,91328 / 0,90997 / 0,91092 / 0,90517 / 0,90165` (độ lệch chuẩn cực nhỏ chỉ `0,00470`; đồng thuận 5/5 seed `85,87%`).
  - `DeBERTa-v3`: `0,84597 / 0,82655 / 0,83529 / 0,85091 / 0,84132`.

### 2.3 Chuyển giao chéo lĩnh vực `v1_opspam → v1_deception (restaurant + doctor, N = 191)`

| Ứng viên | Macro-F1 (5 seed `TB ± Std [Min, Max]`) | `Recall_Giả` TB | ROC-AUC TB | FPR@0,5 TB | Ensemble `@0,50` | Theo miền (`restaurant` / `doctor`) |
|---|---|---:|---:|---:|---:|---|
| **Top-1: `PP 6` `Qwen2.5-3B + rsLoRA`** | **`0,84569 ± 0,04414`** `[0,79011, 0,89165]` | `96,04%` | **`0,95689`** | **`28,50%`** | **`0,85342`** (`AUC 0,9651`) | **`0,91238` / `0,78946`** |
| **Top-2: `PP 4` `DeBERTa-v3-base`** | `0,71747 ± 0,07562` `[0,59874, 0,80537]` | `98,74%` | `0,86148` | `55,00%` | `0,71526` (`AUC 0,9128`) | `0,79368` / `0,61279` |

---

## 3. Đánh giá 5-Seed Ensemble, Bootstrap ghép cặp (`B = 2.000, seed = 317`) & Kiểm `KPI-02 / KPI-03`

| Benchmark | Mô hình (`5-seed Ensemble`) | Macro-F1 `@0,50` (`CI95`) | `FPR@0,50` / `ECE` | Macro-F1 `@t*_oof` (`KPI-03`) | `FPR@t*_oof` / `Rec_Giả` | `Qwen3B − DeBERTa` (`CI95` ghép cặp) | Phân rã Slice (`polarity` / `domain`) |
|---|---|---|---|---|---|---|---:|
| `v1_opspam` | **`Qwen2.5-3B`** (`t*=0,530`) | **`0,92158`** `[0,8903, 0,9498]` | `10,06%` / **`0,03335`** | **`0,92160`** | **`9,43%`** / **`93,75%`** (**ĐẠT `KPI-02 & 03`**) | **`+0,07695`** `[+0,0418, +0,1129]` (**`Sig=True`**) | `neg=0,9119`, `pos=0,9312` |
| `v1_opspam` | `DeBERTa-v3` (`t*=0,925`) | `0,84463` `[0,8047, 0,8832]` | `25,79%` / `0,08885` | `0,33264` *(xem mục 4)* | `0,00%` / `0,00%` | Mốc so sánh | `neg=0,8346`, `pos=0,8546` |
| `v1_deception` | **`Qwen2.5-3B`** (`t*=0,580`) | **`0,91986`** `[0,8975, 0,9417]` | `11,30%` / **`0,03893`** | **`0,92741`** | **`9,21%`** / **`94,50%`** (**ĐẠT `KPI-02 & 03`**) | **`+0,07680`** `[+0,0515, +0,1031]` (**`Sig=True`**) | `doc=0,9503, hot=0,9067, rest=0,9375`; `neg=0,8852, pos=0,9372` |
| `v1_deception` | `DeBERTa-v3` (`t*=0,950`) | `0,84306` `[0,8118, 0,8727]` | `29,29%` / `0,07628` | `0,78078` | `4,60%` / `65,44%` | Mốc so sánh | `doc=0,8275, hot=0,8352, rest=0,8866`; `neg=0,7811, pos=0,8733` |
| `cross_domain` | **`Qwen2.5-3B`** (`t*=0,530`) | **`0,85342`** | `28,75%` / `0,09093` | `0,84824` | `28,75%` / `96,40%` | **`+0,13817`** `[+0,0802, +0,2005]` (**`Sig=True`**) | `rest=0,9124, doc=0,7895` |

---

## 4. Phân tích khoa học & Tiền đề trực tiếp cho Full Hướng 2 (`M0 → M1 → M2`)

1. **Khẳng định vị thế SOTA #1 tuyệt đối của `Qwen2.5-3B-Instruct + rsLoRA 4-bit`:**
   - Vượt **`DeBERTa-v3-base`** có ý nghĩa thống kê rất chặt (`CI95 > 0`, `Sig = True`) trên **cả 3 lát cắt**: `+7,70` điểm trên `v1_opspam`, `+7,68` điểm trên `v1_deception`, và `+13,82` điểm trên `cross_domain`.
   - Vượt xa ứng viên #1 nhánh ML/DL của Task 39 (`Hybrid CalibLinearSVC`: `0,8679` / `0,8328`) ở **mọi seed đơn lẻ** (`min = 0,8840` / `0,9017`).
   - Khi dùng **5-seed Ensemble + ngưỡng OOF `t*_oof`** (`0,530` OpSpam / `0,580` Deception), `Qwen2.5-3B` cắt giảm `ECE` xuống `0,033–0,039` và **đạt đồng thời `KPI-02 (Recall_Giả > 93,7%)` và `KPI-03 (FPR = 9,43% / 9,21% <= 10%)`** trên cả 2 benchmark!
2. **Vì sao `DeBERTa-v3-base` (`2 epoch`) rớt so với Task 33 (`0,8765 → 0,8443`) và hỏng ngưỡng `0,925`?**
   - Ở Task 40, khi khóa `epochs = 2` kèm lịch cosine ngắn (thay vì chạy `4 epoch` rồi lấy checkpoint epoch 2 như Task 33), `learning rate` tụt về `0` sớm hơn khiến phân bố xác suất ít tự tin thái quá hơn (`ECE` giảm từ `0,104` xuống `0,089`), nên xác suất Ensemble không vượt nổi ngưỡng cứng `0,925` (`Recall_Gia = 0,00%`). Kết hợp `FPR@0,5` cao (`25,5%–29,1%`), `DeBERTa-v3` không phù hợp làm mô hình chính Tầng 2.
3. **Bản đồ lỗi 6 ô `polarity × độ dài` của mốc `M0` (`Qwen2.5-3B` Ensemble) — định hướng cho `M1/M2` & Task 49:**
   - Các ô yếu nhất tập trung đúng vào **review ngắn (`ngan`)** và **review tiêu cực ngắn (`neg|ngan`)**: trên `v1_deception`, **`neg|ngan` (`n=44`) tụt xuống `0,7471` (`FPR = 28,57%`)**; trên `v1_opspam`, hai ô có `FPR` cao nhất là `neg|trung_binh` (`16,13%`) và `pos|ngan` (`15,15%`); trên `cross_domain`, `doctor` còn `FPR = 45,00%`. Đây chính là nút thắt để **Full Hướng 2 (`M1 + Gated Semantic–Psycholinguistic Fusion`, `M2 + Asymmetric Focal Loss & Temperature Scaling`)** cải thiện trực tiếp trên chính backbone `Qwen2.5-3B`!

---

## 5. Artifact, khóa SHA-256 & nhật ký

- **Notebook Kaggle (giữ đủ output):** `03_SourceCode/kaggle/ID_40_t2_llm_qwen3b_rslora_5seed_v1.ipynb`, `03_SourceCode/kaggle/ID_40_t2_deberta_v3_5seed_v1.ipynb`.
- **Bảng số liệu & biểu đồ (`06_Results/b6_mo_hinh/id40_outputs/`):** `summary_t40_*.json`, `stability_summary_*.csv`, `per_seed_*.csv`, `t40_v1_5seed_stability.png`.
- **Khóa 20 checkpoint (`05_Model/tier2/stability_5seed_lock_task40.json`):** tách riêng khỏi `stability_5seed_lock.json` (20 model Task 39) để bảo toàn `test_task39_5seed_v1.py`.
- **Nhật ký thực nghiệm (`06_Results/nhat_ky_thuc_nghiem.csv`):** 10 dòng `T40_*` (5 dòng `Qwen2.5-3B` + 5 dòng `DeBERTa-v3`).
- **Google Drive (file lớn):** checkpoint `.pt` tại `05_Model/tier2/` (10/10 adapter `Qwen2.5-3B` + `DeBERTa-v3`) và 36 file `.parquet` tại `06_Results/b6_mo_hinh/`.
