# [Task 39] Kiểm định ổn định 5 seed (`2026–2030`) cho ứng viên Top-2 Tầng 2 thuộc nhánh ML/DL

- **Mã công việc:** `[39]` (Tuần T4: 28/12–03/01/2027 — Mục `10.4` Kế hoạch & `06_Results/PRE_REGISTRATION.md`)
- **Người phụ trách:** Khánh
- **Phụ thuộc:** Task 32 (`06_Results/b6_mo_hinh/ID_32_t2_tai_lap_va_optuna.md`)
- **Phục vụ trực tiếp cho:** Task 45 (phân tích lỗi & giải thích mô hình trên `val`), Task 50 (chọn mô hình & tổng hợp), Task 35/41 (ghép Pipeline v1 với fallback `text_only`).
- **Mã nguồn & Notebook tái lập:**
  - Script chạy `5 seed`: `03_SourceCode/scripts/05_t2_mldl_5seed.py`
  - Notebook giữ đủ output: `03_SourceCode/notebooks/ID_39_t2_mldl_5seed.ipynb`
  - Bảng số liệu & biểu đồ: `06_Results/b6_mo_hinh/id39_outputs/` (`t39_per_seed_metrics.csv`, `t39_stability_summary.csv`, `t39_5seed_stability.png`)
  - Khoá SHA-256 20 checkpoint (`05_Model/tier2/stability_5seed_lock.json`) & nhật ký `06_Results/nhat_ky_thuc_nghiem.csv` (`4` dòng `T39_*`).

---

## 1. Quy tắc chọn Top-2 & Thiết lập thử nghiệm (`PRE_REGISTRATION.md`)

Theo luật chọn trên `val` từ Task 32 (`split_t11`: `34.275` train -> `7.345` val, tuyệt đối không mở `test`), 2 phương pháp Tầng 2 nhánh ML/DL tốt nhất được đưa vào đánh giá ổn định qua đúng **5 seed `[2026, 2027, 2028, 2029, 2030]`** (`src.config.stability_seeds()`) cho **cả hai biến thể `text_meta` (chính) và `text_only` (dự phòng cho `TwoTierPipeline`)**:

1. **Top-1:** **PP `#6 Inductive Attr-Attn DL`** (`InductiveAttrClassifier` — `lex_svd_dim=64, hidden_dim=96, dropout=0.35, lr=1e-3, batch_size=256, epochs=14, focal_gamma=1.0, pos_weight=0.45`; đơn lượt Task 32 đạt `0,65506` trên `text_meta` & `0,63871` trên `text_only`).
2. **Top-2:** **PP `#2b Hybrid LightGBM Optuna#50`** (`HybridLGBMClassifier` — cấu hình Trial `#5` cho `text_meta` & Trial `#30` cho `text_only`, `svd_word_k=64, svd_char_k=32`; đơn lượt Task 32 đạt `0,64786` & `0,64174`).

*(Ghi chú: PP `#4 Multi-View Stacking` đạt `0,64681` đứng thứ 3 sát nút Top-2 và là ứng viên bổ trợ đáng cân nhắc nếu chạy full `8-view RoBERTa-large` trên Kaggle T4 GPU.)*

---

## 2. Bảng ổn định 5 seed (`2026–2030`) trên `S1 val` (Trung bình ± Độ lệch chuẩn, `[Min, Max]`)

Nguồn số liệu: `06_Results/b6_mo_hinh/id39_outputs/t39_stability_summary.csv` & `t39_5seed_stability.png`.

| Ứng viên & Biến thể | Macro-F1 (TB ± Std `[Min, Max]`) | F1 lớp `Thật` (TB ± Std `[Min, Max]`) | F1 lớp `Giả` (TB ± Std `[Min, Max]`) | BalAcc TB | PR-AUC TB | ROC-AUC TB | FPR tố oan TB | ECE TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Top-1: PP `#6` Inductive Attr-Attn DL (`text_meta`)** | **`0,65102 ± 0,00296`** `[0,64739, 0,65413]` | **`0,50369 ± 0,00612`** `[0,49615, 0,50900]` | **`0,79836 ± 0,00304`** `[0,79421, 0,80138]` | **`0,66001`** | **`0,86401`** | **`0,72242`** | **`45,40% ± 1,44%`** | 0,15896 |
| **Top-2: PP `#2b` Hybrid LGBM Optuna#50 (`text_meta`)** | `0,64773 ± 0,00215` `[0,64506, 0,65104]` | `0,49898 ± 0,00456` `[0,49371, 0,50628]` | `0,79648 ± 0,00064` `[0,79580, 0,79748]` | `0,65651` | `0,86312` | `0,71927` | `45,92% ± 0,91%` | 0,16109 |
| **Top-1: PP `#6` Inductive Attr-Attn DL (`text_only`)** | **`0,64137 ± 0,00343`** `[0,63784, 0,64651]` | **`0,49201 ± 0,00896`** `[0,48196, 0,50102]` | `0,79074 ± 0,00919` `[0,77723, 0,79746]` | **`0,65122`** | `0,85303` | `0,70764` | **`46,13% ± 3,07%`** | 0,16899 |
| **Top-2: PP `#2b` Hybrid LGBM Optuna#50 (`text_only`)** | `0,64090 ± 0,00471` `[0,63678, 0,64899]` | `0,48925 ± 0,00656` `[0,48402, 0,50071]` | **`0,79255 ± 0,00311`** `[0,78953, 0,79728]` | `0,64931` | **`0,85429`** | **`0,70907`** | `46,99% ± 0,75%` | **0,14851** |

### 2.1 Đối chiếu Ensemble trung bình xác suất 5 seed vs Baseline Task 14 (`bootstrap_ci`, `B=2000`, `seed=317`)

| Mô hình (Trung bình xác suất 5 seed) | Ensemble Macro-F1 | Ensemble PR-AUC | Ensemble FPR | Δ Macro-F1 vs T14 (`CI95%`) | Sig (`CI > 0`)? | Δ FPR vs T14 | Seed đại diện (median) |
|---|---:|---:|---:|---|---|---:|---|
| **PP `#6` (`text_meta`)** | **0,65491** | **0,86739** | **45,61%** | **`+0,04590`** `[+0,0003, +0,0848]` | **True** | `-26,30%` | `2028` (`0,65131`) |
| **PP `#2b` (`text_meta`)** | 0,65291 | 0,86556 | 45,91% | `+0,04390` `[-0,0007, +0,0826]` | False | `-26,00%` | `2027` (`0,64767`) |
| **PP `#6` (`text_only`)** | 0,64389 | 0,85658 | **46,48%** | **`+0,07466`** `[+0,0155, +0,1258]` | **True** | **`-33,45%`** | `2030` (`0,63977`) |
| **PP `#2b` (`text_only`)** | **0,64816** | **0,85787** | 47,14% | **`+0,07892`** `[+0,0248, +0,1269]` | **True** | `-32,79%` | `2030` (`0,63995`) |

---

## 3. Chi tiết từng seed (`2026–2030`) & Khoá checkpoint đại diện

Nguồn: `06_Results/b6_mo_hinh/id39_outputs/t39_per_seed_metrics.csv` & `05_Model/tier2/stability_5seed_lock.json`.

| Ứng viên | Seed 2026 | Seed 2027 | Seed 2028 | Seed 2029 | Seed 2030 | SHA-256 Checkpoint đại diện (`median seed`) |
|---|---:|---:|---:|---:|---:|---|
| **`PP #6` (`text_meta`)** | 0,64868 | 0,65360 | **0,65131** *(rep)* | 0,64739 | 0,65413 | `c00e249d4dd4d26999ed623dcd172c69942e1c7b5cc970c534ed982008976c9f` |
| **`PP #2b` (`text_meta`)** | 0,64710 | **0,64767** *(rep)* | 0,64506 | 0,65104 | 0,64779 | `8086abdbb8be9c92b73804ef417a83ed8be7595ad6aa05e76a666856c60b421d` |
| **`PP #6` (`text_only`)** | 0,63971 | 0,64651 | 0,64303 | 0,63784 | **0,63977** *(rep)* | `398d4c75e259e7fb548ceba3f7784e224e2bad23dbb2316a5a44c7ae984abee6` |
| **`PP #2b` (`text_only`)** | 0,64899 | 0,63678 | 0,63997 | 0,63880 | **0,63995** *(rep)* | `3f2cb5903108e6b1d4dcf341a68eeddf9ee463574720615904b968768842eb9d` |

---

## 4. Kết luận ổn định & Kiến nghị

1. **Cả hai ứng viên Top-2 đều cực kỳ ổn định giữa 5 seed (`2026–2030`):** Độ lệch chuẩn `Macro-F1` rất nhỏ chỉ **`0,00215–0,00471`**, không có hiện tượng rớt hiệu năng cục bộ (`min Macro-F1` trên `text_meta` vẫn đạt `0,64506–0,64739`, vượt xa Baseline T14 `0,60900`).
2. **Giải toả nút thắt ý nghĩa thống kê ở Task 32 nhờ chạy 5 seed:** Ở đơn lượt `seed=317`, `PP #6 (text_meta)` có `CI95 = [-0,0106, +0,0984]` chạm nhẹ `0`. Khi hợp nhất trung bình xác suất 5 seed trong Task 39, **`PP #6 (text_meta)` vượt Task 14 có ý nghĩa thống kê (`Macro-F1 = 0,65491`, `Δ = +0,04590`, `CI95 = [+0,0003, +0,0848]`, `Sig = True`, giảm `FPR tố oan -26,30%`)** và đứng đầu cả `Macro-F1` lẫn `PR-AUC` (`0,86739`).
3. **Vai trò bổ sung của Top-2 `PP #2b Hybrid LGBM`:** Có `std` trên `text_meta` thấp nhất (`0,00215`) và bản `5-seed ensemble` trên `text_only` đạt `0,64816` (`+0,07892` vs T14, `Sig = True`), lại hỗ trợ chạy `TreeSHAP` cực nhanh ở Task 45 và phục vụ fallback `text_only` cho `TwoTierPipeline`.
