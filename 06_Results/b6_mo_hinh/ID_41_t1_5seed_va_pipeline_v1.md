# Báo cáo Task [41] — Kiểm tra ổn định 5 seed Tầng 1 & Pipeline cuối `v1`

> **Ngày chốt:** 08/12/2026 | **Người phụ trách:** Lâm | **Dữ liệu:** `v1_opspam` (benchmark chính) & `v1_deception` (cảnh báo lệch miền) | **Tuyệt đối không mở `test.parquet`**

---

## 1. Bước 1 — Bảng ổn định 5 seed (`2026–2030`) cho Top-2 Tầng 1

| Mô hình Tầng 1 | `Val S2 Macro-F1` (`mean ± std`, `min–max`) | `Val All Macro-F1` | `FPR S2` | `FPR OpSpam S1` | `FPR Deception` | 5-seed Ensemble `S2` | Seed đại diện & SHA-256 |
|---|---|---|---|---|---|---|---|
| **DeBERTa-v3-base + CoCoDet CSM-Loss** *(Top-1)* | **`0.98144 ± 0.00196`** (`[0.97820, 0.98299]`) | `0.98171 ± 0.00194` | `2.36%` | `1.25%` | `1.24%` | `0.98365` | `seed=2030` (`4c7be4b51c31...`) |
| **DeBERTa-v3-base + CE** *(Top-2)* | `0.98094 ± 0.00407` (`[0.97622, 0.98597]`) | `0.98137 ± 0.00422` | `2.89%` | `1.00%` | `0.78%` | `0.98398` | `seed=2026` (`043b82d305c4...`) |

- **Kết luận chọn Tầng 1 theo luật `PRE_REGISTRATION.md`:** Cả 2 ứng viên đều vượt xa sàn `F1_AI >= 0.95` trên S2 với độ lệch chuẩn cực nhỏ. **`DeBERTa-v3-base + CoCoDet CSM-Loss`** dẫn đầu về `Macro-F1` trung bình 5 seed trên S2 (`0.98144 ± 0.00196`, độ lệch chuẩn chỉ bằng **1/2** bản CE `0.00407`) và `FPR S2` thấp hơn (`2.36%` vs `2.89%`), nhưng có `FPR_OpSpam_S1 = 1.25%` (`3/5` seed `1.57%–1.88%`, vượt nhẹ trần `1.00%` của `KPI-04`). Ngược lại, **`DeBERTa-v3-base + CE`** đạt đúng trần `KPI-04` (`FPR_OpSpam_S1 = 1.00%`, seed đại diện `2026` chỉ `0.31%`; `FPR_Deception = 0.78%`) — đó cũng là lý do **`DeBERTa-CE` thắng `CoCoDet` khi ghép 2 tầng trên bộ ghép 3 lớp (`0.8756` vs `0.8629`)**.

---

## 2. Bước 2 — Đánh giá Pipeline 2 tầng cuối `v1` trên `val` (`N = 3.343`, ngưỡng OOF Task 35)

| Pipeline 2 tầng (`v1` thuần văn bản) | Chế độ | `τ₁, τ₂` | `Macro-F1` (3 lớp) | `CI95` / `[min, max]` | `Recall_Giả` (`>=0.80`) | `FPR tố oan` (`<=10%`) | `GrayZone` Queue / Auto-FPR | Cảnh báo `Dec247 FPR` |
|---|---|---|---|---|---|---|---|---|
| DeBERTa-CoCoDet + T2_LR_text | Rep (seed_2030) | `0.50, 0.51` | **`0.8684`** | `[0.8403, 0.8954]` | `0.8250` | `16.98%` | `3.02%` / `13.22%` | `22.18%` |
| DeBERTa-CoCoDet + T2_LR_text | 5-seed mean | `0.50, 0.51` | **`0.8574`** | `[0.8355, 0.8707]` | `0.8300` | `16.23%` | `3.32%` / `12.25%` | `21.67%` |
| DeBERTa-CoCoDet + T2_HybridSVC | Rep (seed_2030) | `0.50, 0.61` | **`0.8743`** | `[0.8471, 0.9015]` | `0.8562` | `18.24%` | `0.75%` / `16.11%` | `21.34%` |
| DeBERTa-CoCoDet + T2_HybridSVC | 5-seed mean | `0.50, 0.61` | **`0.8629`** | `[0.8403, 0.8764]` | `0.8612` | `17.48%` | `0.80%` / `15.30%` | `20.84%` |
| DeBERTa-CE + T2_LR_text | Rep (seed_2026) | `0.50, 0.51` | **`0.8670`** | `[0.8392, 0.8927]` | `0.8375` | `15.09%` | `3.32%` / `10.83%` | `20.92%` |
| DeBERTa-CE + T2_LR_text | 5-seed mean | `0.50, 0.51` | **`0.8690`** | `[0.8595, 0.8776]` | `0.8313` | `15.85%` | `3.16%` / `11.77%` | `21.42%` |
| DeBERTa-CE + T2_HybridSVC | Rep (seed_2026) | `0.50, 0.61` | **`0.8727`** | `[0.8457, 0.8992]` | `0.8688` | `16.35%` | `0.93%` / `14.09%` | `20.08%` |
| DeBERTa-CE + T2_HybridSVC | 5-seed mean | `0.50, 0.61` | **`0.8756`** | `[0.8651, 0.8857]` | `0.8625` | `16.86%` | `0.81%` / `14.86%` | `20.42%` |

- **Pipeline `v1` đại diện được khoá (Tầng 1 5-seed + Tầng 2 ML thuần văn bản):** **`DeBERTa-CE + T2_HybridSVC`** (`Macro-F1` trung bình 5 seed = **`0.8756`**, seed đại diện `seed_2026` = **`0.8727`** `CI95 = [0.8457, 0.8992]`, `Recall_Giả = 0.8688` đạt `KPI-02 >= 0.80`, đạt `KPI-01 >= 0.85` & vượt xa baseline `0.7401`; riêng `FPR tố oan = 16.35%` — chưa đạt trần `KPI-03 <= 10%` trên `val` (`16.35%`, giảm còn `14.09%` trên ca tự động nhờ vùng xám; cần ghép thêm nhánh Tầng 2 `Qwen2.5-3B rsLoRA` của Hải có `val_FPR = 6.92%` khi chốt Task 50)).

---

## 3. Bước 3 — Khoá Checkpoint & Minh chứng

- Đã cập nhật **`05_Model/checkpoint_lock.json`** với 3 mục `T41_t1_deberta_cocodet_5seed_rep`, `T41_t1_deberta_ce_5seed_rep`, và `T41_pipeline_v1_final` kèm SHA-256 xác thực khớp 100% file `.pt` và `03_SourceCode/configs/thresholds.yaml`.
- Nhật ký thực nghiệm: **`06_Results/nhat_ky_thuc_nghiem.csv`** (`T41_t1_deberta_v3_ce_5seed_val`, `T41_t1_deberta_cocodet_5seed_val`, `T41_pipeline_v1_final_val`).
- Biểu đồ: `06_Results/b6_mo_hinh/id41_outputs/t41_t1_5seed_stability.png`.
- Notebooks đã chạy đủ 5 seed (có output): `03_SourceCode/kaggle/ID_41_t1_deberta_ce_5seed.ipynb` & `03_SourceCode/kaggle/ID_41_t1_deberta_cocodet_5seed.ipynb`.
