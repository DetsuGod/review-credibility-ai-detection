# Biên bản họp chốt Task 50 — Quyết định Hướng 1 / Hướng 2 & Đóng băng `PRE_REGISTRATION.md`

- **Ngày họp & đóng băng:** `09/12/2026`
- **Mốc kế hoạch:** Tuần T5 — **Task `50`** (`KeHoach/KE_HOACH_DO_AN_DS317.md` §9.4, §10.5; `CHI_TIET_CONG_VIEC_THEO_ID.md` `[50]`)
- **Chủ trì & đồng quyết định:** Kiệt (nhóm trưởng) & Lâm (phụ trách tích hợp & Task `51`)
- **Thành viên liên quan đã bàn giao đủ đầu vào `val/OOF`:** Hải (Task `34, 40, 40.1`), Khánh (Task `39, 45, 48`), Lên (Task `29, 31`), Kiệt (Task `36, 37, 49`), Lâm (Task `35, 41, 42, 45, 47`)

---

## 1. Xác nhận đầu vào trước khi đóng băng (100% chỉ trên `val/OOF`, chưa mở `test`)

1. **Hướng 1 (Nâng cao CLDL / Làm giàu bảng — Task `31, 36, 37, 49`):**
   - `0/5` ứng viên Tầng 2 vượt chuẩn; ở Bước 5 chỉ `1/42` phép thử riêng tầng (`HistGBDT SVD` T1 `+0,0058` do `len_log` bù mất độ dài SVD) và `0/14` trên SOTA Transformer/LLM đạt `CI95 > 0`.
   - Ngữ cảnh đầu vào phần Cơ bản chốt cứng là **`D0_Raw` (thuần văn bản 100%)**.
2. **Hướng 2 (Nâng cao Thuật toán / Kiến trúc — Task `34, 40, 40.1, 49` Đợt 2):**
   - **`M1` (`Gated 12 đặc trưng Ott + CE`):** vượt `M0 (@0,50)` với **`CI95 > 0`** trên T2 `v1_opspam` (`+0,01945 [+0,00626, +0,03385]`, thắng `5/5` seed, giảm `std` `6,6×`) và Cụm `C5` (`+0,01211 [+0,00394, +0,02113]`).
   - **`M2_cal` (`M1 + Asymmetric Focal Loss + 5-fold OOF T*=0,7696, τ₂*=0,550`):** vượt `M0 (@0,50)` với **`CI95 > 0`** trên chéo miền (`+0,03510 [+0,00788, +0,06266]`, cắt `FPR` miền `doctor` `45,0% → 27,5%`) và Cụm `C5` (`+0,00965 [+0,00085, +0,01895]`), đạt **Ensemble `Macro-F1 = 0,90733`** (`T37Proto = 0,86817 > 0,8632`), **`FPR tố oan = 8,81% <= 10%`** (5-seed `8,30%` — biên an toàn rộng hơn `M1` `9,43%–9,81%`), **`Recall_Giả = 93,75%`**, và **`ECE = 0,0319`** (tốt nhất toàn dự án).
   - Cơ chế cổng $g \approx 0,62$ không suy biến, tự phân hóa `Giả` vs `Thật` (`> 2,2 std` trên Deception).

---

## 2. Quyết định chính thức (Chốt trước khi mở `test`)

1. **Quyết định trụ cột Nâng cao:** **Đóng Hướng 1 → Chính thức chọn Hướng 2 (`[x] Chuyển Hướng 2`)**.
2. **Hệ thống chính thức (Primary Full Pipeline 2 tầng 3 lớp):** **`SYS-05: C5(M2_cal)`** = `DeBERTa-v3-base CE (T1, seed_2026)` + `Qwen2.5-3B Gated + Asymmetric Focal Loss + 5-fold OOF Calibration (T2, 5-seed Ensemble)`.
3. **Danh sách 5 hệ thống Full Pipeline 2 tầng 3 lớp chấm `test` CÙNG 1 LẦN ở Task `51` (`scripts/90_final_test.py`):**
   - `SYS-01`: `Baseline 2 tầng` (`LR T1 + LR T2`, `tau1=0,50, tau2=0,50`)
   - `SYS-02`: `Pipeline nhẹ T41` (`DeBERTa-v3 CE + Hybrid CalibLinearSVC #2a`, `tau1=0,50, tau2=0,61`)
   - `SYS-03`: `C5(M0)` (`DeBERTa-v3 CE + Qwen2.5-3B rsLoRA CE`, `tau1=0,50, tau2=0,50 & 0,530`)
   - `SYS-04`: `C5(M1)` (`DeBERTa-v3 CE + Qwen2.5-3B Gated + CE`, `tau1=0,50, tau2=0,50`)
   - **`SYS-05` [PRIMARY]:** `C5(M2_cal)` (`DeBERTa-v3 CE + Qwen2.5-3B Gated + AsymFocal + OOF`, `tau1=0,50, T*=0,7696, tau2*=0,550` trên `v1_opspam`; `T*=0,7517, tau2*=0,605` trên `v1_deception`)
4. **Quy tắc mở `test` (Task `51` — Lâm phụ trách):**
   - Kiểm khớp SHA-256 `PRE_REGISTRATION.md` và toàn bộ file khóa checkpoint (`checkpoint_lock.json`, `stability_5seed_lock_task40.json`, `huong2_m1_m2_lock_task40_1.json`) + `HASHES.json` trước khi chạy.
   - Chấm **Full Pipeline 2 tầng 3 lớp end-to-end** đúng **1 lần duy nhất** (từ cùng lượt inference xuất kèm bảng phân rã T1, T2 `v1_opspam/test`, `v1_deception/test`, chéo miền `restaurant/doctor`), lưu `06_Results/so_lieu_chot.json` và ghi `06_Results/TEST_ACCESS_LOG.csv`.
   - Không thay đổi Primary hay chỉnh lại ngưỡng sau khi nhìn kết quả `test`.

---

## 3. Khóa SHA-256 đóng băng `06_Results/PRE_REGISTRATION.md`

- **SHA-256 chuẩn hóa LF (cross-platform Linux / Kaggle / Git blob):**
  `adf2478810edb48db12429efc3b6ae37993eca6b1db1c421e6b914a484a3e068`
- **SHA-256 nguyên gốc CRLF (Windows working copy):**
  `13409c593b766db4368c09b580fd0f4994dba60877d69a45ef5e3c17d77d166f`
- **File khóa máy đọc được:** `06_Results/PRE_REGISTRATION_SHA256.txt`

*(Kể từ mốc commit/merge Task `50` này, `06_Results/PRE_REGISTRATION.md` chính thức ĐÓNG BĂNG và mở khóa cho Lâm thực hiện Task `51`.)*
