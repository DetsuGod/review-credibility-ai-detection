# [Task 46 — Bước 8 `v1`] Kế hoạch Giám sát Mô hình, 6 Chế độ Lỗi, Cơ chế Huấn luyện lại & Kiểm định PSI

> **Ngày cập nhật:** 09/12/2026 | **Người phụ trách:** Khánh (Bước 8 — Plan §11.1, §11.2, `CHI_TIET` [46] & Quyết định Đổi dữ liệu T2 `06/12/2026`) | **Phạm vi dữ liệu:** Chỉ dùng `train` (OOF tham chiếu) và `val` (`v1_opspam`, `v1_deception`); **tuyệt đối không mở `test.parquet`**.
> **Hệ thống bảo vệ mục tiêu:** Kiến trúc 2 tầng `SYS-05` chốt tại `Task 50` (`DeBERTa-v3-base CE` T1 + `Qwen2.5-3B H2-M2_cal` T2; `tau1=0.50`, `T*=0.7696`, `tau2*=0.550`, `KPI-03 FPR <= 10.0%`).

---

## 1. Kế hoạch Giám sát Mô hình (§11.1 & `[Đổi dữ liệu T2]`)

Do dữ liệu `S1` (`OpSpam` / `Deception`) không có ngày đăng từng review, nhóm **bỏ trục PSI theo thời gian**, thay bằng **3 trục đo hợp lệ**:
1. **10 Lô giả lập (`lo_0..lo_9`)** chia theo thứ tự `review_id`;
2. **Từng khách sạn chưa từng gặp (`entity` trên `v1_opspam S1 val`)**: `hilton`, `james`, `monaco`, `sofitel`;
3. **Từng lĩnh vực (`domain` trên `v1_deception val`)**: `hotel`, `restaurant`, `doctor`.

| Mã | Chỉ số giám sát | Ngưỡng cảnh báo | Tần suất / Trục đo | Hành động khắc phục |
|---|---|---|---|---|
| **M-01** | PSI, JSD, KS của **7 đặc trưng văn bản & văn phong** (`word_count`, `char_len`, `avg_word_len`, `digit_ratio`, `upper_word_ratio`, `pron_1sg_ratio`, `excl_ratio`) + `rating` (chỉ `S2`) | Vàng `0.10–0.25` \| Đỏ **`>= 0.25`** | Mỗi lô giả lập `0..9`, mỗi `entity`, mỗi `domain` | Kiểm quy tắc **`C10 §9 Lỗi 7`**; nếu đỏ `>= 3` lô liên tiếp hoặc `DQ < 0.95` → điều tra nguồn & chuẩn bị Retrain |
| **M-02** | PSI, JSD, KS phân phối xác suất **`p_AI`** (T1) & **`p_Gia`** (T2, đo tách nguồn `S1`/`S2`) | Vàng `0.10–0.25` \| Đỏ **`>= 0.25`** | Mỗi lô suy luận | Kiểm tra hàng đợi vùng xám `A6`; hậu kiểm `>= 200` mẫu có nhãn; kích hoạt Champion–Challenger |
| **M-03** | Điểm **CLDL 6 khía cạnh** (Quality Gate Bronze → Silver, Bước 4) | `DQ_5dim < 0.95` *(Chặn `< 0.85`)* | Trước khi chạy suy luận mỗi lô | Chạy 4 cải thiện của Lên (Trang `04` Tab 2), chặn lô lỗi, giữ `s_leak = 0.500` |
| **M-04** | Tỷ lệ gắn cờ / Kích thước **Hàng đợi vùng xám `A6`** | `Queue > 20.0%` hoặc vượt năng lực duyệt | Mỗi lô / Hằng ngày | Điều chỉnh `margin` quanh `tau1=0.50`, `tau2*=0.550` theo năng lực kiểm duyệt viên |
| **M-05** | **Macro-F1 3 lớp** trên mẫu đã kiểm duyệt có nhãn (`>= 200` mẫu) | Giảm **`> 5.0` điểm %** *(hoặc `< 0.85` KPI-01)* | Hằng tuần | Kích hoạt ngay quy trình **Champion–Challenger 14 ngày** |
| **M-06** | **Tỷ lệ tố oan thực tế `FPR`** (`Thật -> Giả/AI`) từ khiếu nại & mẫu kiểm định | **`> 10.0%`** (`KPI-03 alpha = 0.10`) | Hằng tuần | Nâng `tau2*` hoặc tăng biên vùng xám A6 cho ca ngắn/lệch miền `doctor` |

*(Xuất đầy đủ tại `t46_monitoring_plan.csv`.)*

---

## 2. Danh mục 6 Chế độ Lỗi & Hành động Khắc phục (§11.2 + Đổi dữ liệu T2 + Task 45)

| Mã | Tên chế độ lỗi | Nguồn quy định | Dấu hiệu nhận biết thực nghiệm trên `v1` | Hành động khắc phục |
|---|---|---|---|---|
| **FM-01** | **Rò rỉ thời gian** *(Temporal Leakage)* | Bắt buộc §11.2 | `S1` không có timestamp (OpSpam 2011, Deception 2013); dễ trộn review tương lai nếu triển khai thực tế không khóa trục thời gian. | Tuyệt đối không tạo đặc trưng thời gian từ `S1`; ghi `dim_time` lúc hệ thống nạp & dùng out-of-time split khi có log thật. |
| **FM-02** | **Thiếu dữ liệu & Bất nhất nguồn** *(Schema & Format Drift)* | Bắt buộc §11.2 | `S1` thiếu `rating`/`category`; `S2` thiếu 100% `polarity` (`Completeness=0.84` ở V0); 41% `S2` có khoảng trắng đôi; Task 45 phát hiện định kiến IN HOA toàn bài (`S1b_2402`, `upper_word_ratio = 1.0`). | Bắt buộc qua `src.serve.preprocess` (`text_only`), cổng CLDL `A7` (4 bước Lên); kẹp trần `upper_word_ratio` ở thế hệ mô hình sau. |
| **FM-03** | **Trôi phân phối & LLM thế hệ mới** *(Covariate / Concept Drift)* | Bắt buộc §11.2 | `Timeliness = 0.0` (GPT-2 2019 cũ hơn chu kỳ LLM 2 năm); review AI ngắn `< 200` ký tự lọt T1 (`~1.1–1.5%`); độ dài/văn phong dịch `PSI >= 0.25`. | Giám sát PSI/JSD/KS từng lô cho 7 biến văn bản + `p_AI`/`p_Gia`; áp rào **`C10 §9 Lỗi 7`** trước khi quyết định Retrain. |
| **FM-04** | **Nhãn nhiễu, mất cân bằng & Lệch Prior (`5–15%` vs `50%`)** | Bắt buộc §11.2 + Task 47 | OpSpam cân bằng `50/50` khác tỷ lệ xấu thực tế (`5%–15%`); Task 45 chỉ ra nhiễu nhãn cực tính gốc (`S1_neg_t_monaco_6`, `S1b_1499`). | Dùng `H2-M2_cal` đã hiệu chuẩn (`T*=0.7696`, `AsymFocal`, `ECE=0.0319`); ưu tiên `PR-AUC`, hiệu chỉnh `tau2*` khi prior dịch. |
| **FM-05** | **Lệch lĩnh vực & Thực thể chưa gặp** *(Domain / Entity Shift)* | **Đổi dữ liệu T2 (06/12/2026)** | Ngoài khách sạn (`doctor`), `word_count PSI = 0.3688`, `pron_1sg PSI = 0.6153`, `FPR = 27.5%` (cả `#2a` & `M2_cal`); trên OpSpam `val`, **`sofitel` đạt `digit_ratio PSI = 0.7836`** & `FPR = 27.5%` (`#2a`). | Tách giám sát PSI theo từng `entity` & `domain`; bật vùng xám `A6` (`margin=0.10–0.15`) giúp cắt `50%` lỗi chéo miền. |
| **FM-06** | **Ngụy trang phong cách nhân viên (`Employee Mimicry`)** | Mở rộng từ Task 45 | Nhóm `writer_type = employee` (Li 2014) có tỷ lệ bỏ sót **`19.64%`** (gấp `4.5x` `turker` `4.38%`) do cài mốc thời gian & biệt ngữ vận hành (`S1b_0959`). | Giám sát riêng `FN` ở nhóm `neg|ngan` trên mẫu hậu kiểm; bổ sung tín hiệu xác thực giao dịch khi rời ràng buộc `text_only`. |

> **Nguyên tắc `C10 §9 Lỗi 7` ("PSI cao chưa chắc phải huấn luyện lại"):** Khi một lát cắt nhỏ (`lo_0` trộn S1+S2, hoặc riêng khách sạn `sofitel`, hoặc chuyển sang miền `doctor`) báo `PSI >= 0.25` ở biến đầu vào như `word_count` hay `digit_ratio`, hệ thống phân cấp cảnh báo ở mức **Cảnh báo phân tầng (`YELLOW`)** thay vì kích hoạt huấn luyện lại ngay lập tức — chỉ Retrain khi `PSI` phân phối xác suất `>= 0.25` kéo dài **hoặc** `Macro-F1` hậu kiểm tụt `> 5 điểm` / `FPR > 10%`.

---

## 3. Cơ chế Huấn luyện lại (`t46_retraining_policy.csv`)

1. **Định kỳ (Scheduled):** Chu kỳ hằng tháng (`30 ngày`) cập nhật `SYS-05` (`DeBERTa CE + Qwen2.5-3B H2-M2_cal`) trên cửa sổ dữ liệu hậu kiểm mới, chạy lại `5-fold OOF Calibration` giữ `KPI-03 FPR <= 10%`.
2. **Theo kích hoạt (Event-Driven Trigger):** Kích hoạt ngay khi xảy ra **bất kỳ** điều kiện nào sau khi loại trừ giả dương `C10 §9 Lỗi 7`:
   - `PSI(p_AI)` hoặc `PSI(p_Gia) >= 0.25` (hoặc `>= 2` đặc trưng văn bản `PSI >= 0.25` kéo dài `>= 3` lô liên tiếp);
   - `Macro-F1` trên mẫu hậu kiểm (`>= 200` mẫu) giảm `> 5.0` điểm %;
   - `FPR tố oan > 10.0%` (`KPI-03`).
3. **Champion–Challenger:** Mọi ứng viên mới (`Challenger`) phải chạy song song tối thiểu **14 ngày (2 tuần)** với đương nhiệm (`Champion = SYS-05`), chỉ thay thế khi **paired bootstrap phân tầng (`B=2.000, seed=317`)** cho **`CI95(Δ Macro-F1) > 0`**, **`FPR <= 10%`**, **`Recall_Giả >= 80%`** và **`ECE <= 0.05`**.

---

## 4. Kết quả Đo thực nghiệm PSI / JSD / KS trên `train` vs `val` (`v1`)

### 4.1 Toàn cục `train` vs `val` & Đối chứng lệch lĩnh vực (`t46_train_vs_val_drift.csv`)

| Cặp so sánh (`train -> val`) | `N_ref` | `N_cur` | `PSI word_count` | `PSI char_len` | `PSI pron_1sg` | `PSI digit_ratio` | `Max PSI` | Trạng thái cổng |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v1_opspam` toàn bộ (`S1+S2`) | 29.218 | 6.376 | `0.0020` | `0.0029` | `0.0004` | `0.0004` | **`0.0029`** | `GREEN` *(rất ổn định)* |
| `v1_opspam` thuần `S1` (12 KS → 4 KS) | 959 | 319 | `0.0372` | `0.0496` | `0.0220` | `0.0129` | **`0.0496`** | `GREEN` |
| `v1_opspam` thuần `S2` | 28.259 | 6.057 | `0.0019` | `0.0025` | `0.0005` | `0.0004` | **`0.0025`** | `GREEN` *(rating `0.0007`)* |
| `v1_deception` toàn bộ | 1.701 | 566 | `0.0078` | `0.0094` | `0.0060` | `0.0062` | **`0.0264`** | `GREEN` |
| **Chéo miền** (`OpSpam S1` → `doctor+restaurant`) | 959 | 191 | **`0.3106`** | `0.2327` | **`0.3275`** | `0.1478` | **`0.3275`** | `YELLOW` *(C10 Lỗi 7 / Domain Shift)* |

### 4.2 Theo 10 Lô giả lập `0..9`, 4 Khách sạn `val` & 3 Lĩnh vực (`t46_batch_and_hotel_psi.csv`)

- **10 Lô giả lập `v1_opspam val` (`n ≈ 638/lô`):** `lo_1, lo_2, lo_4, lo_8, lo_9` đều **`GREEN`** (`Max PSI = 0.041–0.095`); **`lo_0`** đạt **`0.2369` (`YELLOW`)** đúng như kỳ vọng vì dải `review_id` đầu chứa `319` dòng `S1` (dài hơn `S2`); `lo_3` (`0.1549`), `lo_5` (`0.1574`), `lo_6` (`0.2063`), `lo_7` (`0.1450`) ở ngưỡng **`YELLOW`** nhẹ.
- **4 Khách sạn chưa gặp (`v1_opspam S1 val`, `N=79–80/KS`):** `hilton` (`0.1894`), `james` (`0.1604`), `monaco` (`0.1587`) cảnh báo **`YELLOW`** ở `char_len`/`word_count`; riêng **`sofitel`** có `digit_ratio PSI = 0.7836` (**`C10 Lỗi 7`** ở mức lát cắt thực thể, khớp kết quả `sofitel FPR = 27.5%` ở Task 45).
- **3 Lĩnh vực (`v1_deception val`):** `hotel` (`N=375`) đạt **`GREEN`** (`Max PSI = 0.0319`), `restaurant` (`N=80`) **`YELLOW`** (`0.1837`), còn **`doctor`** (`N=111`) vượt ngưỡng đỏ ở `pron_1sg_ratio` (`0.6153`), `word_count` (`0.3688`) và `char_len` (`0.3405`) — khẳng định sự cần thiết của **Chế độ lỗi #5 Lệch lĩnh vực**.

![PSI theo 10 Lô giả lập, Khách sạn và Lĩnh vực](t46_psi_batches_and_hotels.png)

### 4.3 Theo dõi Phân phối Xác suất `p_AI` (T1) & `p_Gia` (T2 `PP #2a`) (`t46_prediction_score_drift.csv`)

- **`p_AI` Tầng 1 (`TF-IDF+LR v1`):** `S2 val vs S2 OOF` cực kỳ ổn định (`PSI = 0.0136`, `JSD = 0.0017`, **`GREEN`**). Nhưng khi đổ `S1 OpSpam` hoặc `Deception` vào so trực tiếp với `S2 OOF` (trộn nhãn AI+Người), `PSI` tăng vọt lên `4.2656` / `3.9417` — chứng minh quy tắc **phải tách luồng `S1`/`S2` khi đo drift `p_AI`**.
- **`p_Gia` Tầng 2 (`PP #2a Hybrid CalibSVC 5-seed`):**
  - Toàn bộ `v1_opspam val` (`PSI = 0.0929`, `JSD = 0.0115`, `KS p = 0.0891`) và `v1_deception val` (`PSI = 0.0141`, `JSD = 0.0018`, `KS p = 0.3929`) đều **`GREEN`**.
  - Theo thực thể/miền: `hilton = 0.0383` (`GREEN`), `hotel = 0.0233` (`GREEN`), `doctor = 0.1177` (`YELLOW`), `restaurant = 0.1875` (`YELLOW`), `monaco = 0.1937` (`YELLOW`), `james = 0.2639` (`RED`), `sofitel = 0.2931` (`RED`).
  - **Kịch bản mô phỏng trôi thực thể (`probe_short_caps_shift`, câu ngắn + viết IN HOA):** `PSI(p_Gia)` lập tức nhảy lên **`1.0368`** (`v1_opspam`, `KS p = 6.02e-9`) và **`0.7181`** (`v1_deception`, `KS p = 9.91e-14`), kích hoạt chính xác **Báo động Đỏ**.

![So khớp phân phối p_Gia và Score PSI](t46_score_distribution_and_alerts.png)

---

## 5. Trang Giám sát trên Demo Streamlit (`03_SourceCode/demo/pages/06_Giam_sat.py`)

Trang **`06 Giám sát`** tích hợp trọn vẹn engine `03_SourceCode/src/quality/monitoring.py` với 3 chế độ kiểm tra tương tác (`Tải lên CSV lô mới`, `Theo Lô giả lập 0..9`, `Theo Khách sạn / Lĩnh vực`), nút **"Tải CSV mẫu trôi (Probe)"** để giả lập báo động đỏ tức thì, biểu đồ `PSI` + histogram chồng lớp `train vs cur`, bảng tô màu `GREEN / YELLOW / RED`, cảnh báo phân cấp kèm giải thích `C10 §9 Lỗi 7` và kho 6 chế độ lỗi + cơ chế Retrain.

```powershell
$env:PYTHONPATH = "03_SourceCode"
python -m streamlit run 03_SourceCode/demo/app.py
```
