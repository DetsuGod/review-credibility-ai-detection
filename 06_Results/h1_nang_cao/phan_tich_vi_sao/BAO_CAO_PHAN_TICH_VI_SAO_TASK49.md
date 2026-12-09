# [Task 49 — Bản `v1`] Kiểm chứng giả thuyết cơ chế: Lợi ở đâu, Vì sao & Giới hạn (Bước 5 / Hướng 1 → Cầu nối Hướng 2)

- **Mã công việc:** `[49]` (Tuần T5 — Plan §9.1, `PRE_REGISTRATION.md` §4 chốt `08/12/2026`)
- **Người phụ trách:** Kiệt (nhóm trưởng, phối hợp Lên & Hải) · **Đầu vào:** Task `31` (sàng lọc `U1–U5`), Task `36` (giả thuyết đăng ký trước, hủy Task `38`), Task `37` (6 họ mô hình & 6 cụm 2 tầng × `D0–D3`), Task `40` (mốc `M0` 5-seed `Qwen2.5-3B`), **Task `40.1` (Full Hướng 2 `M0 → M1 → M2` 5-seed & ghép Cụm `C5`)**.
- **Script thực thi (chỉ đọc `train/val`, không mở `test.parquet`):** `03_SourceCode/scripts/09_task49_phan_tich_vi_sao_v1.py` (Đợt 1 — 55,2s CPU) & `03_SourceCode/scripts/10_task49_huong2_mechanism_v1.py` (Đợt 2 — Hướng 2).
- **Artifacts (`06_Results/h1_nang_cao/phan_tich_vi_sao/`):** `t49_ablation_e_nhom_t1.csv`, `t49_slice_polarity_length_delta.csv`, `t49_fixed_vs_broken_examples.csv`, `t49_permutation_importance.csv`, `t49_acctempo_diagnostic.csv`, `t49_huong2_mechanism_summary.csv`, `t49_mechanism_analysis.png`, `t49_huong2_gate_and_slices.png`, `t49_summary.json`.

![Task 49 — Ablation thành phần E, phân rã 6 ô polarity × độ dài & Permutation Importance](./t49_mechanism_analysis.png)

---

## 1. Bước 1 — Đối chiếu giả thuyết đã đăng ký trước (Task 36 `PRE_REGISTRATION.md` §4)

| Giả thuyết đăng ký trước (Task 36) | Dự đoán trước khi chạy | Kết quả thực nghiệm kiểm chứng (Task 31, 37, 40, 49) | Phán định |
|---|---|---|---|
| **H-E1a (Cơ chế `E_Nhóm` ở Tầng 1 — S2)** | `E_Nhóm` chỉ giúp bù tín hiệu độ dài (`len_log`, `iqr_len_flag`) bị triệt tiêu khi chuẩn hoá L2/SVD; bỏ 2 cột độ dài thì 4 cột cụm/ngoại lai sẽ cho `Δ ≈ 0`; lên Transformer sẽ không vượt nhiễu. | Trên `M2 HistGBDT (SVD128)`: **`+4 cột cụm` = `-0,00066`**, **`+2 cột độ dài` = `+0,00628`**, `+6 cột đầy đủ` = `+0,00578`. Trên `M4 DeBERTa-CE OOF`: cả 3 biến thể đều âm (`-0,0010` đến `-0,0020`, `CI95` chứa `0`). | **ĐÚNG 100%** |
| **H-T2 (Đối chứng Tầng 2 theo `polarity × độ dài`)** | Trên `v1_opspam` thuần văn bản, đặc trưng bảng tổng quát (`E_Nhóm`, `E_HQ`) không cải thiện vượt nhiễu so với biểu diễn văn bản trực tiếp; lỗi tập trung ở ô review ngắn (`ngan`) và `neg|ngan`. | **0/18** phép thử `D1–D3` trên OpSpam và **0/18** trên Deception đạt `CI95 > 0` (Task 37). Trên mốc `M0 Qwen2.5-3B` (Task 40 & 49), ô yếu nhất đúng là **`neg|ngan`** (`0,8610` trên OpSpam; **`0,7271`** trên Deception) và `D3` không sửa được ca nào ở `neg|ngan` Deception (`0 fixed / 0 broken`). | **ĐÚNG 100%** |
| **H-H2 (Cơ chế Full Hướng 2 `M0 → M1 → M2` trên `Qwen2.5-3B`)** | Ghép có cổng $g$ 12 đặc trưng tâm lý–ngôn ngữ (Ott 2011) + Asymmetric Focal Loss sẽ cải thiện ô review dài & chéo miền (`restaurant`, `doctor`), kéo `FPR <= 10%` và giữ `Recall_Giả >= 0,85`. | **Task `40.1` (PR #85):** `M1` vượt `M0 (@0,50)` **`CI95 > 0`** trên T2 OpSpam (`+0,01945 [+0,00626, +0,03385]`, thắng `5/5` seed, giảm `std` `6,6×`) & Cụm `C5` (`+0,01211 CI95 > 0`); `M2` vượt `M0` **`CI95 > 0`** trên chéo miền (`+0,03510`) & Cụm `C5` (`+0,00965`), cắt `FPR` miền **`doctor` `45,0% → 27,5%`**, `neg|dai` OpSpam `FPR = 0,00%`, `ECE = 0,0319`. *Giới hạn:* `neg|ngan` Deception vẫn `0,7471` và `CI95` mức Ensemble chứa `0`. | **ĐẠT PHẦN LỚN (XÁC NHẬN CƠ CHẾ)** |

---

## 2. Bước 2 — Phân tích *"Lợi ở đâu"*: Phân rã ô độ dài, 6 ô `polarity × độ dài` & Ví dụ ca `fixed / broken`

### 2.1 Tầng 1 (`S2`, `v1_opspam`): Phân rã theo độ dài (`ngan / trung_binh / dai`) & loại lỗi (`FP` tố oan vs `FN` bỏ sót)

*(Số liệu từ `t49_slice_polarity_length_delta.csv`; ngưỡng cắt tam phân vị ký tự fit trên `train`: `<= 130`, `131–321`, `> 321`.)*

| Mô hình Tầng 1 (`D1` vs `D0`) | Nhóm độ dài | `N` | `F1 (D0)` | `F1 (D1)` | `Δ F1` | `FPR (D0 → D1)` | Ca sửa (`fixed`) | Ca hỏng (`broken`) | Lợi ròng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M2 HistGBDT (SVD128)` | **`ngan` (`<= 130` kt)** | `2.085` | `0,8394` | `0,8542` | **`+0,0148`** | `16,01% → 15,24%` (`-0,77%`) | `94` | `63` | **`+31`** |
| `M2 HistGBDT (SVD128)` | `trung_binh` (`131–321`) | `1.939` | `0,9220` | `0,9229` | `+0,0010` | `7,21% → 6,22%` (`-0,99%`) | `23` | `21` | `+2` |
| `M2 HistGBDT (SVD128)` | `dai` (`> 321` kt) | `2.033` | `0,9642` | `0,9652` | `+0,0010` | `1,72% → 1,90%` (`+0,18%`) | `13` | `11` | `+2` |
| `M4 DeBERTa-v3 CE (OOF)` | **`ngan` (`<= 130` kt)** | `2.085` | `0,9507` | `0,9449` | **`-0,0057`** | `1,86% → 1,75%` (`-0,11%`) | `3` | `15` | **`-12`** |
| `M4 DeBERTa-v3 CE (OOF)` | `trung_binh` & `dai` | `3.972` | `0,9923–0,9985` | *không đổi* | `0,0000` | `0,00%–0,49%` | `2` | `2` | `0` |

- **Phân rã theo lớp & loại lỗi (Tầng 1):** Trên `M2 HistGBDT`, **88,6% lợi ròng (`+31/+35` ca)** tập trung ở nhóm review **`ngan`** nhờ `len_log` kéo giảm lỗi **FP (tố oan review Người ngắn thành AI)**. Ngược lại, trên SOTA `M4 DeBERTa-v3 CE`, `D1` lại làm **lỗ ròng `-12` ca ở đúng nhóm `ngan`** (chủ yếu tăng **FN — bỏ sót review AI ngắn** vì bị đặc trưng độ dài kéo về phía Người).

### 2.2 Tầng 2 (`M5 Qwen2.5-3B OOF`: `D3 +E_Nhóm+E_HQ` vs `D0 Raw`) theo 6 ô `polarity × độ dài`

| Bộ dữ liệu | Ô `polarity × độ dài` | `N` | `F1 (D0 Raw)` | `F1 (D3)` | `Δ F1` | Ca sửa được (`fixed`) | Ca làm hỏng (`broken`) | Lợi ròng |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v1_opspam` | **`neg\|ngan`** | `36` | `0,8610` | `0,9166` | `+0,0556` | `2` | `0` | `+2` |
| `v1_opspam` | `pos\|ngan` | `73` | `0,9015` | `0,9015` | `0,0000` | `1` | `1` | `0` |
| `v1_opspam` | `neg\|trung_binh`, `neg\|dai`, `pos\|trung_binh`, `pos\|dai` | `210` | `0,8971–0,9677` | *không đổi* | `0,0000` | `0` | `0` | `0` |
| `v1_deception` | **`neg\|ngan`** *(ô yếu nhất)* | `44` | **`0,7271`** | **`0,7271`** | `0,0000` | `0` | `0` | `0` |
| `v1_deception` | `neg\|dai` | `88` | `0,8854` | `0,8619` | **`-0,0236`** | `0` | `2` | **`-2`** |
| `v1_deception` | `pos\|ngan` | `162` | `0,9009` | `0,8943` | `-0,0066` | `1` | `2` | `-1` |
| `v1_deception` | `pos\|dai` | `101` | `0,9207` | `0,9306` | `+0,0099` | `1` | `0` | `+1` |

- **Nhận xét:** Trên `v1_opspam`, toàn bộ phần tăng thô `+0,0063` chỉ đến từ **đúng 2 mẫu** ở ô `neg|ngan` (không đủ ý nghĩa thống kê, `CI95` chứa `0`). Trên `v1_deception`, `D3` gây **lỗ ròng `-2` ca** (làm hỏng thêm 4 ca biên trong khi chỉ sửa được 2 ca) và bất lực hoàn toàn ở ô yếu nhất `neg|ngan` (`0,7271`).

### 2.3 Ví dụ thực tế ca được sửa (`fixed`) vs ca bị làm hỏng (`broken`) *(trích từ `t49_fixed_vs_broken_examples.csv`)*

- **Tầng 1 (`M2 HistGBDT SVD`, `D1 vs D0`) — giải thích vì sao `len_log` sửa được ca ngắn của người nhưng làm hỏng ca ngắn của AI:**
  - *Được sửa (`fixed`, đều là review Người rất ngắn 47–53 ký tự bị `D0` đoán nhầm AI):*
    - `S2_19623` (`ngan`, `50` ký tự, `Nguoi`, `p: 0,7202 → 0,1520`): *"a bit difficult to put on.. the dog fights it back"*
    - `S2_19595` (`ngan`, `51` ký tự, `Nguoi`, `p: 0,6140 → 0,0554`): *"My dog loved this product. And I would buy it again"*
    - `S2_19583` (`ngan`, `47` ký tự, `Nguoi`, `p: 0,6936 → 0,2188`): *"Smells good for a dog food and my dogs love it!"*
  - *Bị làm hỏng (`broken`, review AI ngắn bị quy tắc độ dài kéo nhầm sang Người):*
    - `S2_12558` (`ngan`, `45` ký tự, `AI`, `p: 0,6820 → 0,2287`): *"LONG TIME DURAN FAN CONCERT (C) Dan Farrow (R"*
    - `S2_37239` (`ngan`, `54` ký tự, `AI`, `p: 0,8118 → 0,4549`): *"A bit too flimsy for my liking, but it is good enough."*
    - `S2_19452` (`M4 DeBERTa-CE`, `59` ký tự, `AI`, `p: 0,5554 → 0,4158`): *"He sort of likes it, but it's not very comfortable for him."*
- **Tầng 2 (`M5 Qwen2.5-3B OOF`, `D3 vs D0`):**
  - *Được sửa (`fixed`):*
    - `S1_neg_d_monaco_11` (`OpSpam`, `neg|ngan`, `Gia`, `p: 0,4166 → 0,5911`): *"I stayed here last August and I'm truly glad that I will never have to stay here again. The website does a great job of creating an illusion..."*
    - `S1_neg_d_james_5` (`OpSpam`, `neg|ngan`, `Gia`, `p: 0,4525 → 0,5509`): *"We stayed at this hotel for our last vacation to the windy city. Although the hotel looks nice, the service is terrible..."*
    - `S1b_1906` (`Deception`, `pos|ngan`, `That`, `p: 0,5543 → 0,4146`): *"Very helpful, and making sure that his patients get information that they are seeking. He is a wonderful doctor..."*
  - *Bị làm hỏng (`broken` — ca biên của `Qwen3B` bị nhiễu bảng đẩy lệch qua ngưỡng `0,50`):*
    - `S1_pos_t_sofitel_19` (`OpSpam`, `pos|ngan`, `That`, `p: 0,4702 → 0,5020`): *"Striking architecture is only the beginning of what can only be described as one of the best hotel experiences of my professional life..."*
    - `S1b_1628` (`Deception`, `neg|dai`, `That`, `p: 0,3657 → 0,5084`): *"While overall a decent property, the incident I had with this hotel has been like none other in my history of travel..."*
    - `S1b_1853` (`Deception`, `neg|dai`, `That`, `p: 0,4564 → 0,5026`): *"In the 100 degree heat of a Chicago summer, it sucks if your air conditioner does not work..."*

---

## 3. Bước 3 — Phân tích *"Vì sao"*: Ablation, Permutation Importance & Mặt phẳng AccTEMPO

### 3.1 Ablation thành phần `E_Nhóm` (Tầng 1 — `t49_ablation_e_nhom_t1.csv`)
- **`M2 HistGBDT (SVD128)`:** `D0 = 0,90852` → **`+4 cột cụm/ngoại lai = 0,90786 (-0,00066)`** → **`+2 cột độ dài = 0,91479 (+0,00628)`** → `+6 cột đầy đủ = 0,91430 (+0,00578)`.
  - **Kết luận cơ chế:** Toàn bộ phần tăng duy nhất (`+0,0058`) của `E_Nhóm` đến từ **độ dài `len_log`** bù cho việc nén `SVD(128)` làm mất độ dài văn bản; 4 đặc trưng cụm/ngoại lai (`km_dist`, `gmm_maxprob`, `if_score`, `lof_score`) **không đóng góp dương**.
- **`M4 DeBERTa-v3 CE OOF`:** `D0 = 0,98018` → cả 3 nhánh `+4 cột cụm` (`-0,00099`), `+2 cột độ dài` (`-0,00116`), `+6 cột` (`-0,00198`) đều âm vì Transformer đã mã hóa sẵn cả ngữ nghĩa lẫn độ dài chuỗi token.

### 3.2 Permutation Feature Importance (`M5 Qwen2.5-3B + D3`, 20 lượt hoán vị — `t49_permutation_importance.csv`)
- **`v1_opspam`:** `logit_qwen3b_oof` chiếm tuyệt đối **`0,4249 ± 0,0333`** — gấp **25 lần** cột làm giàu cao nhất (`lof_score = 0,0170 ± 0,0074`, `len_log = 0,0127 ± 0,0046`, `pol_prob_oof = 0,0096 ± 0,0056`), còn các cột khác sát `0` (`km_dist = 0,0047`, `pol_entropy_oof = 0,0044`, `gmm_maxprob = 0,0035`, `if_score = 0,0006`, `iqr_len_flag = 0,0000`, `pol_conf_oof = -0,0009`).
- **`v1_deception`:** `logit_qwen3b_oof` đạt **`0,4005 ± 0,0173`**, trong khi **7/9 cột làm giàu mang dấu âm** (`-0,0038` đến `-0,00002`), cột dương duy nhất là `len_log = 0,0011 ± 0,0043` (**nhỏ hơn 364 lần** so với logit của LLM).

### 3.3 Vị trí trên mặt phẳng chẩn đoán AccTEMPO (`s_leak`, `s_drift / PSI`, `s_ent`, `S_perf` — `t49_acctempo_diagnostic.csv`)

| Phạm vi | Cấu hình | `s_leak = 1 − AUC_probe` | `Max PSI` (`s_drift`, ngưỡng `<0,10`) | `S_perf` (`Macro-F1`) | Trạng thái trên mặt phẳng AccTEMPO & ghi chú `s_ent` |
|---|---|---:|---:|---:|---|
| `T1 S2` | **`D0_Raw (DeBERTa-CE)`** | `1,000` | `0,000` | **`0,9802`** | **Vùng tối ưu (An toàn & Hiệu năng cao nhất)** |
| `T1 S2` | `D1 +E_Nhóm (6 cột)` | `0,347` | `0,013` | `0,9782` | Qua G1/G4 nhưng dịch lùi `S_perf` trên SOTA |
| `T1 S2` | `U3_LM_Style` *(không cổng)* | **`0,062`** | `0,025` | `0,9640` | **Rơi vùng rò rỉ — bị cổng G1 chặn (`AUC=0,9375`)** |
| `T2 OpSpam` | **`D0_Raw (Qwen2.5-3B)`** | `1,000` | `0,000` | **`0,9248`** | **Vùng tối ưu (`FPR = 7,55% <= 10%`; không rò `entity`)** |
| `T2 OpSpam` | `E_Nhóm cũ (có fake_rate)` | `0,455` | **`5,510`** | `0,8559` | **Rơi vùng trôi nặng — bị cổng G4 loại (`PSI >> 0,10`)** |
| `T2 Deception` | `D1 +E_Nhóm (6 cột)` | **`0,012`** | `0,089` | `0,9083` | **Cảnh báo rò miền (`s_ent / s_domain` sụp: `probe domain = 0,9875`)** |

*(Ghi chú `s_ent`: Theo Quy tắc đổi dữ liệu `06/12/2026`, `entity` không còn nằm trong đầu vào mô hình nên không có rò thực thể trực tiếp; tuy nhiên trên `v1_deception`, cụm không giám sát `E_Nhóm` tự phân tách theo miền `hotel/restaurant/doctor` với `probe domain AUC = 0,9875`, tương đương sụp đổ điểm ổn định thực thể/miền `s_ent ≈ 0,012`.)*

---

## 4. Bước 4 — Giới hạn của làm giàu bảng & Cầu nối sang Full Hướng 2 (`M1/M2`)

Làm giàu bằng đặc trưng bảng tổng quát (`E_Nhóm`, `E_HQ`) **KHÔNG có lợi** khi xảy ra 1 trong 3 điều kiện sau (cả 3 đều hiện diện ở bản `v1`):
1. **Dữ liệu thuần văn bản 100% không có metadata hành vi** (`VP`, `rating`, lịch sử người viết, đồ thị sản phẩm) → mọi đặc trưng bảng sinh từ chính văn bản đều là hàm yếu hơn của văn bản gốc.
2. **Backbone là Transformer/LLM (`DeBERTa-v3`, `Qwen2.5-3B`)** đã mã hóa sâu ngữ nghĩa, độ dài và sắc thái cực tính nên *Late Fusion* với bảng số nhỏ không bổ sung thông tin mới vượt nhiễu (`0/14` phép thử đạt `CI95 > 0`).
3. **Dữ liệu đa lĩnh vực (`v1_deception`)** khiến gom cụm không giám sát học theo **miền (`hotel/restaurant/doctor`, `probe domain = 0,9875`)** thay vì học tín hiệu lừa dối.

---

## 5. Kiểm chứng cơ chế Full Hướng 2 (`M0 → M1 → M2` trên `Qwen2.5-3B`) & Đối chiếu Hướng 1 vs Hướng 2 *(Đợt 2 — nối từ Task 40.1)*

![Task 49 Đợt 2 — Cơ chế Full Hướng 2: Phân hóa cổng g, 6 ô polarity × độ dài & Cắt giảm FPR chéo miền](./t49_huong2_gate_and_slices.png)

### 5.1 Vì sao Deep Gated Fusion (Hướng 2) có tác dụng trong khi Late Fusion bảng (Hướng 1) thất bại?
- **Ở Hướng 1 (Late Fusion bảng — §3.2):** Đặc trưng bảng `E_Nhóm` / `E_HQ` được ghép ở tầng xác suất sau khi LLM đã nén xong văn bản thành 1 con số `logit_qwen3b_oof`. Hệ quả là `logit` của LLM áp đảo tuyệt đối **25× trên OpSpam** và **364× trên Deception**, khiến đặc trưng bảng không tạo được lợi ích vượt nhiễu (`0/14` phép thử trên Transformer/LLM đạt `CI95 > 0`).
- **Ở Hướng 2 (Deep Gated Semantic–Psycholinguistic Fusion — Task 40.1):** Nhánh 12 đặc trưng tâm lý–ngôn ngữ Ott (2011) (`12 → 128 → 512`) được trộn trực tiếp với biểu diễn ẩn của `Qwen2.5-3B` ở tầng ẩn $d = 512$ qua **cổng học được $g = \sigma(W_g[h_{\text{sem}}; h_{\text{psy}}])$** và huấn luyện end-to-end cùng rsLoRA:
  - **Cổng $g$ KHÔNG suy biến** (`mean ≈ 0,616–0,624`, tức giữ ổn định **`~62%` trọng số cho ngữ nghĩa sâu LLM và `~38%` cho 12 tín hiệu tâm lý–ngôn ngữ**).
  - **Cổng $g$ tự phân hóa nhất quán theo nhãn thật (`Giả` vs `Thật`) và độ dài trên cả 3 tập (`t40_1_gate_distribution_stats.csv`):**
    - `v1_opspam` (`M1`): `Giả` `g = 0,6143 ± 0,0092` vs `Thật` `g = 0,6245 ± 0,0083` (`Δg = -0,0102`); review `ngan` `g = 0,6137` vs `dai` `g = 0,6245`.
    - `v1_deception` (`M1`): `Giả` `g = 0,6122 ± 0,0078` vs `Thật` `g = 0,6282 ± 0,0064` (**`Δg = -0,0160`, tách biệt `> 2,2 std`**).
    - `cross_domain` (`M1`): `Giả` `g = 0,6183 ± 0,0081` vs `Thật` `g = 0,6278 ± 0,0069` (`Δg = -0,0094`).
  - **Ý nghĩa cơ chế:** Khi gặp review **ngắn hoặc mang dấu hiệu lừa dối (`Giả`)**, cổng $g$ tự hạ thấp để **tựa mạnh hơn vào 12 tín hiệu tâm lý–ngôn ngữ bất biến theo miền** (đại từ ngôi 1, chi tiết không gian/chữ số, từ cực cấp, TTR); ngược lại với review **dài & thật (`Thật`)**, $g$ tăng để khai thác ngữ cảnh dài của LLM.

### 5.2 Tổng hợp đối chiếu Hướng 1 vs Hướng 2 (`t49_huong2_mechanism_summary.csv`)

| Trụ cột | Phạm vi | Cấu hình | `Δ Macro-F1` (5-seed) | `CI95 > 0` (5-seed) | `FPR tố oan` | Cơ chế giải thích |
|---|---|---|---:|---|---:|---|
| **Hướng 1** *(Late Fusion)* | `T2 OpSpam` | `Qwen3B + D3` | `+0,0063` | `False` | `7,55%` | `logit` LLM đè `25×`; chỉ sửa `+2` ca `neg\|ngan`, `4/6` ô bất động |
| **Hướng 1** *(Late Fusion)* | `T2 Deception` | `Qwen3B + D3` | `-0,0056` | `False` | — | `logit` LLM đè `364×`; lỗ ròng `-2` ca, rò miền `0,9875` |
| **Hướng 2** *(Deep Gated)* | `T2 OpSpam` | **`M1 (Gated + CE)`** | **`+0,01945`** | **`True`** | `9,81%` | Thắng **`5/5` seed**, giảm `std` `6,6×`; `neg\|dai` đạt `0,9839` |
| **Hướng 2** *(Deep Gated)* | `Cross-domain` | **`M2 (@0,50)`** | **`+0,03510`** | **`True`** | `18,50%` | Cắt `FPR` `doctor` `45,0% → 30,0%` (`M2_cal`: **`27,5%`**, `pos\|ngan +0,0718`) |
| **Hướng 2** *(Pipeline C5)* | `3 lớp (N=3.343)` | **`C5(M1 @0,50)`** | **`+0,01211`** | **`True`** | `9,81%` | `Macro-F1 = 0,90227 ± 0,00171` (`Recall_Giả = 93,38%`) |
| **Hướng 2** *(Pipeline C5)* | `3 lớp (N=3.343)` | **`C5(M2_cal)`** | **`+0,00965`** | **`True`** | **`8,30%`** *(Ens `8,81%`)* | `Ens = 0,90733` (`T37Proto = 0,8682 > 0,8632`), `ECE = 0,0319` tốt nhất |

### 5.3 Giới hạn còn lại của Hướng 2 & Đầu vào chốt Task 50
1. **Không phóng đại ở mức Ensemble:** Khi gộp 5 seed thành 1 Ensemble (hoặc so `M2_cal` với `M0 @t*_oof = 0,530`), các mức tăng đều dương (`+0,0043` đến `+0,0321`) nhưng `CI95` chứa `0` do cỡ mẫu `v1_opspam val` nhỏ (`N = 319`, `M0` Ensemble chỉ còn 25 ca sai).
2. **Đánh đổi giữa `M1` và `M2`:** `Asymmetric Focal Loss + OOF Calibration` (`M1 → M2`) không tăng thêm `Macro-F1` trung bình (`-0,0056`) mà chủ đích đánh đổi nhẹ để **ép sâu `FPR` (`9,81% → 8,30%`), giảm `ECE` (`0,0557 → 0,0453` / Ens `0,0319`) và giảm `FPR` miền `doctor` xuống `27,5%`**.
3. **Nút thắt mở còn tồn tại:** Ô **`neg|ngan` trên `v1_deception` (`n = 44`)** vẫn giữ nguyên **`0,7471`** trên cả `M0, M1, M2` — chứng tỏ giới hạn nội tại của review tiêu cực quá ngắn đa miền khi thiếu hoàn toàn metadata hành vi.
4. **Kết luận khép kín cho Task 50:** Hướng 2 (`M1 / M2`) **đạt đủ tư cách đóng góp Nâng cao đích thực** (cả về phương pháp Deep Gated Fusion + Asymmetric Focal Loss lẫn bằng chứng định lượng `CI95 > 0` ở mức 5-seed trên `v1_opspam`, `cross_domain` và Cụm `C5`, đáp ứng trọn vẹn `KPI-01..04`), sẵn sàng để Kiệt + Lâm đóng băng tại **Task `50`** trước khi chấm `test` một lần duy nhất ở **Task `51`**.
