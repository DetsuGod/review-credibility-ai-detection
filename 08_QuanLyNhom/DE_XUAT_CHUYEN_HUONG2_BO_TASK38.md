# ĐỀ XUẤT THAY ĐỔI KẾ HOẠCH: ĐÓNG HƯỚNG 1 (BỎ TASK 38) VÀ CHUYỂN TRỤ CỘT NÂNG CAO SANG HƯỚNG 2

- **Trạng thái:** **ĐÃ CHỐT (08/12/2026)** — đã cập nhật chính thức vào `06_Results/PRE_REGISTRATION.md` (§4), `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md` (Task 36, 37, 38) và `08_QuanLyNhom/nhat_ky_thay_doi.md`.
- **Người đề xuất & phê duyệt:** Kiệt (nhóm trưởng)
- **Ngày lập / chốt:** 07–08/12/2026
- **Đối tượng lấy ý kiến:** Lên, Khánh, Hải, Lâm
- **Mục tiêu tài liệu:** Trình bày đầy đủ cơ sở số liệu, lập luận khoa học, luồng thực nghiệm mới và phương án cân bằng phân công để cả nhóm **đặt câu hỏi, phản biện và đồng thuận** trước khi chốt sửa tài liệu chính thức.

---

## 1. Tóm tắt đề xuất

1. **Khép lại Hướng 1 (Làm giàu nâng cao) ngay sau Task 31 (`v1`) và hủy Task 38** (không chạy lặp bảng 2×2 `H0–H3` cho `E1`).
2. **Giữ và mở rộng Task 37 (Bước 5 Cơ bản)** thành ma trận **3 bậc mô hình × 4 ngữ cảnh (`D0 Raw`, `D1 +E_Nhóm`, `D2 +E_HQ`, `D3 +E_Nhóm+E_HQ`) × 5 seed (`2026–2030`)**, trong đó Model 2 dùng **OOF của SOTA mạnh nhất** (Tầng 1 Task 25 & Tầng 2 Task 33) để chốt mô hình + ngữ cảnh ổn định nhất cho **phần Cơ bản**.
3. **Chính thức lấy Hướng 2 (Cải tiến thuật toán/kiến trúc học máy: `M0 → M1 → M2`)** — cải tiến trực tiếp trên **backbone SOTA Tầng 2 mạnh nhất từ Task 33** — làm **trụ cột Nâng cao chính của toàn đồ án**.

---

## 2. Cơ sở số liệu thực nghiệm (từ Task 31 bản `v1` đã merge — PR #64)

Nguồn đối chiếu: `06_Results/h1_nang_cao/thu_nhanh/BAO_CAO_THU_NHANH.md` (`seed = 317`, bộ dữ liệu khóa `v1_opspam` và `v1_deception`).

| Ứng viên | Loại | Tầng áp dụng | Kết quả thử nhanh bản `v1` (Task 31) | Trạng thái cổng G1–G4 & đối chứng |
|---|---|---|---|---|
| **`U1` (`E_Nhóm` — 6 cột liên tục)** | Ngang | **Tầng 1 (`S2`)** | `G1 = 0,653`, `G4 PSI = 0,013`, `Δ = +0,0061 [+0,0015; +0,0108]`, xáo trộn `−0,0013`. **Ablation bỏ độ dài (`len_log`, `iqr_len_flag`): `Δ` tụt về `+0,0008 [−0,0031; +0,0050]` (CI95 chứa 0).** | **Ứng viên duy nhất sống sót**, nhưng bản chất trùng `E_Nhóm` Bước 5 và nghi ăn theo độ dài. |
| `U3` (`E_LM_Style` — GLTR + Perplexity GPT-2) | Ngang | Tầng 1 (`S2`) | `Δ = +0,0279 [+0,0223; +0,0337]`, nhưng **`probe y_t1 AUC = 0,9375 ≥ 0,90`** (bỏ dấu câu cuối vẫn `0,9382`; riêng `lm_top10 = 0,908`). | **TRƯỢT G1 (chặn cứng)** — bản chất là detector hộp trắng GPT-2, không phải đặc trưng CLDL sạch. |
| `U1` (`E_Nhóm` gồm `cluster_fake_rate_*`) | Ngang | Tầng 2 (`OpSpam` & `Deception`) | `OpSpam`: `Δ = +0,0032 [−0,0313; +0,0376]` (thua xáo trộn `+0,0091`), `PSI = 3,95–5,51`. `Deception`: `probe domain = 0,9875`, `PSI = 6,37`. | **TRƯỢT G1, G3, G4 & đối chứng.** |
| `U2` (`E_HQ` — hồi quy cực tính OOF) | Ngang | Tầng 2 (`OpSpam` & `Deception`) | `OpSpam`: `Δ = −0,0095 [−0,0408; +0,0217]`. `Deception`: `Δ = +0,0048 [−0,0241; +0,0337]`, `probe domain = 0,854`. | **TRƯỢT G3** (`CI95` chứa 0). |
| `U4` (`E_Sem_Style` — láng giềng chéo khách sạn + Ott) | Ngang | Tầng 2 (`OpSpam` & `Deception`) | `OpSpam`: `Δ = −0,0095 [−0,0385; +0,0219]` (thua xáo trộn `+0,0126`). `Deception`: `Δ = +0,0044 [−0,0214; +0,0305]`. | **TRƯỢT G3 & đối chứng.** |
| `U5-eda` (`EDA`, $\alpha = 0,1$) | Dọc | Tầng 2 (`OpSpam`) | Qua G1 (`0,545`) & G2 (loại `10,0%`, lật nhãn `4,4%`), nhưng `Δ = +0,0095 [−0,0094; +0,0317]` và **thua đối chứng nhân bản (`+0,0188`, `Δ_vs_dup = −0,009`)**. | **TRƯỢT G3 & đối chứng nhân bản.** |
| `U5-bt` (Back-Translation `en→de→en`) | Dọc | Tầng 2 (`OpSpam`) | Lật nhãn `6,0% > 5%`, `11,2%` tăng `p_AI > 0,05`; `Δ = +0,0126 [−0,0063; +0,0345]` (bằng nhân bản). | **TRƯỢT G2, G3 & đối chứng nhân bản.** |

---

## 3. Năm lập luận cốt lõi: Vì sao bỏ Task 38 và chuyển sang Hướng 2?

### Lý do 1 — Kết quả Task 31 đã đủ rõ: không có ứng viên làm giàu mới nào đạt chuẩn
- Ở **Tầng 2** (nút thắt thật sự của hệ thống — nơi `FPR tố oan` đang ở `15,72%` trên baseline và `16,98%` ở bản ghép tạm Task 35, vượt trần `KPI-03 <= 10%`), **0/5 ứng viên (`U1–U5`) vượt qua cổng và đối chứng**.
- Ở **Tầng 1**, ứng viên mới duy nhất có tín hiệu mạnh (`U3` GLTR/Perplexity) bị cổng **G1 chặn cứng** (`AUC_probe = 0,9375`). Chỉ còn duy nhất **`U1`** sống sót.

### Lý do 2 — Bản chất `U1` chính là `E_Nhóm` của Bước 5 Cơ bản, không phải phương pháp CLDL mới
- 6 cột liên tục của `U1` (`km_dist`, `gmm_maxprob`, `if_score`, `lof_score`, `len_log`, `iqr_len_flag`) **trùng hoàn toàn** với tập cột sạch của `E_Nhóm` dùng trong Bước 5 Cơ bản (**Task 37**).
- Hơn nữa, kết quả ablation ngay trong Task 31 cho thấy khi bỏ 2 cột độ dài (`len_log`, `iqr_len_flag`), lợi ích của `U1` tụt từ `+0,0061` xuống **`+0,0008 [−0,0031; +0,0050]`** (`CI95` chứa `0`). Điều này cho thấy tín hiệu chủ yếu đến từ **độ dài câu** (vốn bị TF-IDF chuẩn hóa L2 triệt tiêu), chứ không phải từ cấu trúc gom cụm/ngoại lai.

### Lý do 3 — Tiêu chí Đồ án Nâng cao: gồng Hướng 1 sẽ rất yếu khi bảo vệ trước hội đồng
- Yêu cầu của Đồ án Nâng cao là đề xuất **phương pháp cải thiện CLDL mới** (Hướng 1) hoặc **cải tiến thuật toán/kiến trúc học máy** (Hướng 2).
- Nếu cố giữ Task 38 để bảo vệ một tập con của `E_Nhóm` Bước 5 cơ bản với mức tăng `+0,0061` trên mô hình yếu (`TF-IDF+LR → LightGBM`, trong khi SOTA Tầng 1 `DeBERTa-v3` Task 25 đã đạt **`0,9815`**), hội đồng có thể phản biện ngay: *"Đây không phải phương pháp CLDL mới và không giải quyết bài toán trên SOTA."*
- Ngược lại, **Hướng 2** (`Gated Semantic–Psycholinguistic Fusion + Asymmetric Focal Loss`, đã có thiết kế & pilot khả thi ở Task 34 `ID_34_thiet_ke_huong2_du_phong.md`) là **cải tiến thuật toán rõ ràng**, có ablation chuẩn 3 nấc (`M0 → M1 → M2`) và đánh thẳng vào nút thắt thật sự của đồ án (**Tầng 2 `FPR <= 10%` và tổng quát hóa chéo lĩnh vực `restaurant`/`doctor`**).

### Lý do 4 — Tránh chạy lặp không cần thiết giữa Task 37 và Task 38
- Ở **Task 37**, nhóm sẽ chạy ma trận **4 ngữ cảnh (`D0 Raw`, `D1 +E_Nhóm`, `D2 +E_HQ`, `D3 +E_Nhóm+E_HQ`) × 3 mô hình × 5 seed (`2026–2030`)**:
  1. **Baseline:** `Logistic Regression` (`TF-IDF + cột làm giàu`).
  2. **Model 1:** `LightGBM` (`TF-IDF-SVD + cột làm giàu`).
  3. **Model 2:** `GBM Stacking` (`xác suất OOF của SOTA mạnh nhất Task 25 / Task 33 + cột làm giàu`).
- Như vậy, hiệu quả của **`E_Nhóm` (`= U1`)** trên cả mô hình yếu lẫn **SOTA `DeBERTa-v3 OOF`** vốn đã được đo đầy đủ bằng **5 seed** trong Task 37. Chạy thêm một Task 38 riêng cho cùng 6 cột `U1` sẽ trùng lặp công việc mà không tạo ra đóng góp Nâng cao đủ mạnh.

### Lý do 5 — Quy trình `31 → 36 → 38 → 50` là kế hoạch nội bộ nhóm tự đặt, không phải ràng buộc cứng của GVHD
- GVHD không bắt buộc nhóm phải chạy đủ cả Hướng 1 lẫn Hướng 2; việc đặt dự phòng Hướng 2 từ T0 vốn là để chuyển hướng khi Hướng 1 không đủ mạnh.
- Chốt chuyển sang Hướng 2 sớm ngay khi đã có bằng chứng đầy đủ từ Task 31 giúp nhóm **tập trung thời gian và quota GPU Kaggle** vào 2 mục tiêu quyết định điểm số: **Task 33 (SOTA Tầng 2)** và **Full Hướng 2 (`M0/M1/M2` 5 seed)**.

---

## 4. Luồng thực nghiệm đề xuất sau khi thay đổi

```mermaid
flowchart LR
    T31["Task 31 (Đã xong - Lên)<br/>Sàng lọc U1-U5 qua G1-G4<br/>-> 0/5 T2 đạt; U1 = E_Nhóm"]
    T36["Task 36 (Chốt lại - Kiệt)<br/>Đóng Hướng 1 (bỏ Task 38)<br/>Chính thức chọn Hướng 2"]
    T33["Task 33 (Hải)<br/>Chốt backbone SOTA Tầng 2<br/>(DeBERTa / RoBERTa+LSTM / Qwen)"]
    T37["Task 37 (Kiệt - Bước 5 Cơ bản)<br/>3 mô hình (gồm OOF SOTA T25/T33)<br/>x D0-D3 x 5 seed -> Chốt Cơ bản"]
    H2["Hướng 2 Full (Hải + Nhóm)<br/>M0 (SOTA T33) -> M1 (+Gated Fusion)<br/>-> M2 (+Asym Focal Loss), 5 seed"]
    T50["Task 50 (Kiệt + Lâm)<br/>Đóng băng hệ thống cuối<br/>(T1 SOTA + T2 Hướng 2 + tau1/tau2)"]
    T51["Task 51 (Lâm)<br/>Mở test đúng 1 lần"]

    T31 --> T36
    T36 --> T37
    T36 --> H2
    T33 --> T37
    T33 --> H2
    T37 --> T50
    H2 --> T50
    T50 --> T51
```

### Làm rõ mối liên hệ giữa Task 33, Task 37 và Hướng 2 (tránh hiểu nhầm & tránh *double-dipping*)
- **Cùng dùng chung SOTA Tầng 2 từ Task 33, nhưng tác động theo 2 hướng khác nhau:**
  1. **Trong Task 37 (Bước 5 Cơ bản — Model 2):** Lấy **xác suất OOF** của SOTA Task 33 ghép thêm đặc trưng bảng bên ngoài (`E_Nhóm`, `E_HQ`) bằng `GBM Stacking` → hoàn thành yêu cầu Bước 5 và chốt ngữ cảnh dữ liệu ổn định nhất cho **phần Cơ bản** (dự kiến là `Raw` ở Tầng 2).
  2. **Trong Hướng 2 (Nâng cao — `M0 → M1 → M2`):** Lấy **chính backbone neural của SOTA Task 33** làm mốc **`M0`**, rồi cải tiến *bên trong kiến trúc và hàm mất mát* thành **`M1` (+Gated Semantic–Psycholinguistic Fusion)** và **`M2` (+Asymmetric Focal Loss + Temperature Scaling & $\tau_2$ OOF)** trên 5 seed `2026–2030`, đánh giá độc lập trên `v1_opspam` (benchmark chính) và `v1_deception` (chéo lĩnh vực).
- **Tính chặt chẽ khoa học:** Hướng 2 (`M0/M1/M2`), bộ 12 đặc trưng tâm lý–ngôn ngữ, siêu tham số mất mát ($\alpha_{\text{Thật}}=0,60$, $\alpha_{\text{Giả}}=0,40$, $\gamma=1,5$), ngưỡng `KPI-03 (alpha = 0,10)` và giả thuyết cơ chế theo ô `polarity × độ dài` đã được **tiền đăng ký trước** — không phụ thuộc vào việc chạy Task 37 rồi mới sửa mô hình trên `val`.

---

## 5. Tác động đến phân công 5 thành viên & đề xuất cân bằng

Việc hủy Task 38 ảnh hưởng trực tiếp đến khối lượng công việc của **Lên** và tăng khối lượng GPU/chạy thực nghiệm của **Hải**. Đề xuất điều chuyển để tỷ lệ đóng góp 5 người vẫn cân bằng:

| Thành viên | Điều chỉnh đề xuất |
|---|---|
| **Lên** | - **Giữ nguyên đóng góp:** Task 31 (`BAO_CAO_THU_NHANH.md`) vẫn là phần bằng chứng chính thức trong báo cáo (chương Cơ sở loại trừ Hướng 1).<br>- **Bỏ:** Task 38 (H0–H3 5 seed).<br>- **Nhận bổ sung thay thế (tương xứng):** (1) Phân tích lỗi & kiểm chứng giả thuyết cơ chế Hướng 2 (`M0 vs M1 vs M2`) theo ô `polarity × độ dài` và chéo lĩnh vực (`restaurant`/`doctor`) phối hợp với Kiệt ở Task 49; (2) Hoàn thiện trang **CLDL & Tổng kết sàng lọc làm giàu** trên Dashboard (Task 53). |
| **Hải** | - Tập trung toàn lực GPU Kaggle cho **Task 33 (SOTA Tầng 2)** và sau đó là **Full Hướng 2 (`M0/M1/M2` × 5 seed)** (có thể nhờ thêm tài khoản Kaggle của thành viên khác chia seed chạy song song nếu thiếu giờ GPU tuần). |
| **Kiệt** | - Cập nhật `PRE_REGISTRATION.md` (Task 36) và `nhat_ky_thay_doi.md` sau khi nhóm chốt.<br>- Chạy **Task 37** (3 mô hình × `D0–D3` × 5 seed); viết phần nghiên cứu & tổng hợp luận điểm chuyển từ Hướng 1 sang Hướng 2 (Task 44, 49, 50). |
| **Khánh & Lâm** | - Không bị ảnh hưởng tiêu cực; Lâm cập nhật ngưỡng $(\tau_1, \tau_2)$ và tích hợp bản Tầng 2 Hướng 2 (nếu `M2` vượt `M0`) trước Task 50–51. |

---

## 6. Những điểm cần cả nhóm phản biện & trả lời trước khi chốt

Mời từng thành viên đọc kỹ và phản hồi trực tiếp 5 câu hỏi phản biện dưới đây (có thể phản đối hoặc đề xuất phương án tốt hơn):

1. **Về tính kín kẽ khi bỏ Task 38 (hỏi chung cả nhóm & Lên):**
   - Nếu hội đồng hỏi *"ở Task 31 thấy `U1` Tầng 1 dương `+0,0061`, sao nhóm không chạy 5 seed kiểm chứng cho dứt điểm mà đóng luôn ở 1 seed?"*, câu trả lời của nhóm (*"`U1` trùng `E_Nhóm` Bước 5 đã được chạy 5 seed trên 3 mô hình ở Task 37, và ablation 1 seed đã cho thấy bỏ độ dài thì `Δ = +0,0008` chứa 0"*) đã đủ thuyết phục chưa? Hay vẫn nên chạy thêm **1 nhánh xáo trộn + bỏ độ dài siêu nhẹ (5 seed, ~1 phút CPU)** đính kèm vào báo cáo Task 31/37 để bịt kín hoàn toàn câu hỏi này?
2. **Về năng lực GPU cho Hướng 2 (hỏi Hải):**
   - Chạy full **5 seed (`2026–2030`) cho `M0`, `M1`, `M2`** trên `v1_opspam` (và đo chéo `v1_deception`) mất khoảng bao nhiêu giờ GPU T4? Có đủ quota Kaggle tuần hay cần chia seed cho các thành viên khác chạy phụ không?
3. **Về khả năng `M2` đạt KPI (hỏi Hải & Lâm):**
   - Ở pilot Task 34 (`3 epoch`, CPU), `M2` đạt `Macro-F1 = 0,8350`, `ROC-AUC = 0,9377`, nhưng `FPR` ở ngưỡng mặc định `0,5` vẫn cao (`27,04%`). Khi chuyển lên GPU (`4–5 epoch` + gate regularization + Temperature Scaling + quét $\tau_2$ trên OOF), có đủ tự tin kéo `FPR <= 10%` mà vẫn giữ `Recall_Giả >= 0,80` (`KPI-02`) và `Macro-F1(M2) > Macro-F1(M0)` (`CI95 > 0`) không?
4. **Về phân công thay thế (hỏi Lên):**
   - Lên có đồng ý phương án bỏ Task 38 và chuyển sang phụ trách **phân tích cơ chế/lỗi Hướng 2 theo ô `polarity × độ dài` & chéo lĩnh vực + trang BI Task 53** không, hay muốn đề xuất phân công khác?
5. **Về ảnh hưởng tới kiến trúc/BI & báo cáo (hỏi Khánh & Lâm):**
   - Chuyển sang Hướng 2 có làm thay đổi gì ở phần thiết kế hệ thống/giám sát (Task 43, 46, 48 của Khánh) hoặc pipeline demo CPU <= 3 phút (Task 47, 52 của Lâm — cần tính 12 đặc trưng tâm lý–ngôn ngữ + chạy inference `M2` trên CPU) không?

---

## 7. Ghi nhận ý kiến thành viên *(điền trước khi chốt)*

| Thành viên | Quan điểm (`Đồng ý` / `Đồng ý có điều kiện` / `Phản đối`) | Câu hỏi / Phản biện / Đề xuất bổ sung |
|---|---|---|
| **Lên** | *(chờ điền)* | |
| **Hải** | *(chờ điền)* | |
| **Khánh** | *(chờ điền)* | |
| **Lâm** | *(chờ điền)* | |
| **Kiệt (chốt cuối)** | *(chờ tổng hợp)* | |
