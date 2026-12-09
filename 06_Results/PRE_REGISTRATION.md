# PRE_REGISTRATION — Đăng ký trước giả thuyết, ngưỡng & cổng kiểm định

> **Nguyên tắc (Plan mục 1, 9, 10, 16):** Mọi ngưỡng chấp nhận, ứng viên làm giàu, ngưỡng cổng G1–G4, thiết kế đối chứng và giả thuyết cơ chế phải được **chốt trước khi chạy** thực nghiệm chính thức. Tuyệt đối không chạy ra kết quả rồi mới sửa ngưỡng hoặc viết lại lý do.

---

## 1. Thông tin nền & Mốc tham chiếu (H0 Raw — bản `v1`, cập nhật 06/12/2026)

- **Dữ liệu khoá `v1-opspam` (benchmark chính — `04_Data/processed/v1_opspam/HASHES.json`):**
  - `train`: `29.218` dòng (`file_sha256`: `6211af39f0e0df82083f68430678705a9f1fb92b445a073502f85e78495b620b`; S1 OpSpam `959` dòng / 12 khách sạn + S2 `28.259` dòng)
  - `val`: `6.376` dòng (`file_sha256`: `bf061ad1f0c898f096ec7a085724e716015bc334ffd3dbfe62cae37a87343033`; S1 OpSpam `319` dòng / fold Ott 1 + S2 `6.057` dòng)
  - `test`: `6.374` dòng (`file_sha256`: `eb315cdc2ebf72dd4ba2d4c1dc62a3e0ff2bbc7070b7b5e57d413b0df4313c39`; S1 OpSpam `318` dòng / fold Ott 3 + S2 `6.056` dòng) — **chưa mở**, chỉ đọc 1 lần ở T6 (Task 51).
- **Dữ liệu khoá `v1-deception` (benchmark đa lĩnh vực đo riêng — `04_Data/processed/v1_deception/HASHES.json`):**
  - `train`: `1.701` dòng (`file_sha256`: `41afa5eb5e9a2c985efcc4726b3f1f88d3624230642cbb120be5cb1afe94fd2f`)
  - `val`: `566` dòng (`file_sha256`: `31021d0cef2836a0e105a4feac3fe1441ad0dda43808ab73f7ab619b8085f2e1`)
  - `test`: `565` dòng (`file_sha256`: `95ff1f01dbd176b871c44d6673d0e8b3857b20fd4e0115ca1a6dc8f6236f7294`) — **chưa mở**, chỉ đọc 1 lần ở T6 (Task 51).
- **Seed cố định (`03_SourceCode/configs/seeds.yaml`):**
  - Mặc định: `317`.
  - Chạy ổn định 5 seed: `[2026, 2027, 2028, 2029, 2030]`.
- **Mốc baseline `H0 Raw` trên `val` (`v1-opspam` & `v1-deception`):**
  - **Tầng 1 (`TF-IDF + LR`, chỉ văn bản trên `S2`, Task 13 `v1`):** `OOF S2 Macro-F1 = 0,9252`; `Val S2 Macro-F1 = 0,9348` (`CI95 = [0,9287, 0,9409]`, `F1_AI = 0,9338`, `FPR_S2 = 5,21%`, `ECE = 0,0924`); `Val All Macro-F1 = 0,9376`; **FPR lệch lĩnh vực (`Nguoi -> AI`):** `OpSpam S1 (N=319) = 0,31%` (`1/319`, `CI95 = [0,0000, 0,0094]`), `v1_deception (N=566) = 0,35%` (`2/566`, `CI95 = [0,0000, 0,0088]`).
  - **Tầng 2 (`TF-IDF + LR`, thuần văn bản 100%, Task 14 `v1`):**
    - Trên `v1_opspam` (`N_train=959`, `N_val=319`, benchmark chính): `OOF Macro-F1 = 0,8727`; `Val Macro-F1 = 0,8527` (`CI95 = [0,8149, 0,8902]`, `F1_Giả = 0,8536`, `F1_Thật = 0,8517`, `Recall_Giả = 0,8563`, `FPR tố oan = 15,09%`, `ECE = 0,2499`); đối chiếu 4-fold OTT sạch (`N=1.278`): `0,8723 ± 0,0225`.
    - Trên `v1_deception` (`N_train=1.701`, `N_val=566`, đo riêng): `LR(text_only)` `Val Macro-F1 = 0,7508` (`FPR = 47,70%`); `LR(text_only, balanced)` `Val Macro-F1 = 0,7943` (`FPR = 25,52%`); chéo lĩnh vực `OpSpam -> Deception ngoài OpSpam (N=247)`: `Macro-F1 = 0,6789` (`FPR = 37,50%`).
  - *(Bản cũ `v0-s1-hollenbeck` đã nghỉ hưu và lưu dấu vết tại Git tag `v0-s1-hollenbeck`; không trộn số `v0` với `v1`.)*

---

## 2. Luật chọn mô hình & Ngưỡng chấp nhận *(Task 18 — Bản `v1`, Lâm cập nhật; Kiệt duyệt ở Task 20)*

> **Cập nhật 07/12/2026 theo Quyết định đổi dữ liệu T2 (`05–06/12/2026`):** Thay thế toàn bộ số liệu `v0` bằng mốc baseline chạy lại trên **`v1_opspam`** (benchmark chính đặt ngưỡng `KPI-01..04`) và **`v1_deception`** (benchmark đa lĩnh vực báo cùng độ đo để theo dõi, không gắn pass/fail).

- **Luật chọn mô hình chính (Plan §10.1–10.3 & Quyết định `05/12/2026`):**
  - Chọn trên `val` theo **trung bình 5 seed** (`2026–2030`) của `Macro-F1` 3 lớp trên `v1_opspam` (kèm ràng buộc cứng `FPR tố oan <= alpha`), kiểm tra ý nghĩa thống kê (`CI95 > 0`) bằng **bootstrap phân tầng theo dòng** (`B = 2000`, `seed = 317`: tầng `entity × y_t2 × polarity` trên S1 OpSpam `16` tầng, `domain × y_t2 × polarity` trên Deception `8` tầng, `source × y_3lop × polarity` trên ghép 3 lớp; đối chiếu thêm độ phân tán qua các fold Ott sạch).
- **Ghép thực nghiệm & giải tích baseline 2 tầng trên `v1_opspam val` (`y_3lop`, `N = 3.343`, `τ₁ = 0,5`, `τ₂ = 0,5`):**
  - Thành phần hợp thành theo đúng cấu trúc kiểm chứng `v1`: **`AI_Generated = 3.024`** (`90,46%`, từ S2 `val`), **`Human_Fake = 160`** (`4,79%`, từ S1 OpSpam `val`), **`Human_Authentic = 159`** (`4,76%`, từ S1 OpSpam `val`), loại `3.033` dòng `S2-OR` không có nhãn Thật/Giả (khớp Task 26 `v1` `04_pipeline_v0.py`).

| Tổ hợp baseline 2 tầng `v1` (`τ = 0,5`) | `Macro-F1` (3 lớp) | `F1_Thật` | `F1_Giả` | `F1_AI` | `Recall_Giả` | `FPR tố oan` (`Thật -> Giả/AI`) | `Accuracy` | `ROC-AUC` |
|---|---|---|---|---|---|---|---|---|
| `T1 (LR S2) + T2 (LR OpSpam Text-only)` (`N=3.343`) | **`0,7401`** (`CI95 = [0,7157, 0,7646]`) | `0,5458` | `0,7154` | `0,9591` | `0,8563` (`137/160`) | **`15,72%`** (`25/159`, `CI95 = [10,06%, 22,01%]`) | `0,9147` | `0,9936` |
| *Cảnh báo lệch lĩnh vực: ghép trên `v1_deception` ngoài OpSpam (`N=247`, `0` AI)* | `0,6770` *(2 lớp Người)* / `0,4513` *(3 lớp)* | `0,5814` | `0,7726` | — | — | **`37,50%`** (`doctor = 47,50%`, `restaurant = 27,50%`) | — | — |

- **Lý do phương pháp chọn độ đo (Notebook GV `C7 §2.5–2.7, §6.1`):**
  - Trên `v1_opspam` `val` 3 lớp, **`AI_Generated` chiếm `90,46%`** (`3.024/3.343`), làm `Accuracy` (`91,47%`) và `ROC-AUC` (`0,9936`) ở baseline trông cao giả tạo dù lớp `Thật` mới đạt `F1_Thật = 0,5458`. Nguyên nhân là **`237` ca AI bị Tầng 1 bỏ sót (`3.024 - 2.787`) rơi xuống Tầng 2** (`175` bị đoán nhầm thành `Thật`, `62` bị đoán nhầm thành `Giả`), áp đảo quy mô `319` mẫu S1 người. Do đó không dùng `Accuracy` hay `ROC-AUC` đơn lẻ mà chốt **`Macro-F1` 3 lớp** (cộng thêm báo cáo F1 từng lớp và `FPR tố oan <= alpha`) khi chọn mô hình và quét lưới $(\tau_1, \tau_2)$ ở Task 35.
- **Mức tham chiếu đã công bố để đối chiếu ngữ cảnh (Mohawesh et al., 2024 — chia 80/20 không tách khách sạn):**
  - OpSpam: `Accuracy 94–96%`, `F1 94–95%`; Deception: `Accuracy 92–93%`, `F1 90–91%`. Lưu ý split của nhóm khắt khe hơn (tách trọn khách sạn chưa từng gặp ở S1/test nên OTT 4-fold baseline chỉ đạt `0,8723`), không lấy các con số 80/20 làm điều kiện chặn cứng mà làm mốc tham chiếu khoảng cách tổng quát hoá.

- **Bảng ngưỡng `KPI-01..04` & trần `alpha` (`v1`, đặt trên benchmark chính `v1_opspam`):**

| KPI | Độ đo | Ngưỡng đề xuất (`v1`) | So với baseline `v1` trên `val` | Người chốt | Trạng thái |
|---|---|---|---|---|---|
| `KPI-01` | Macro-F1 (3 lớp) | **`>= 0,85`** (sàn tối thiểu `>= 0,82` khi siết `alpha`; mục tiêu SOTA `>= 0,88` & `CI95(delta) > 0`) | `+0,1099` (`+11,0` điểm %; sàn `+8,0` điểm %) so với baseline `0,7401` | Lâm + Kiệt | **Đã duyệt (Kiệt, 07/12/2026 — Task 20)** |
| `KPI-02` | Recall lớp `Giả` (OpSpam `S1` & 3 lớp) | **Sàn bắt buộc `>= 0,80`** (Plan §12.4) khi siết `alpha = 0,10`; **mục tiêu kỳ vọng `>= 0,85`** | Đảm bảo không đánh đổi `FPR <= 10%` bằng việc bỏ sót > 20% review giả; mục tiêu SOTA giữ ngang baseline `0,8563` dù đã giảm `-5,72` điểm % `FPR` | Lâm + Kiệt | **Đã duyệt (Kiệt, 07/12/2026 — Task 20)** |
| `KPI-03` | `FPR tố oan` (`alpha`, `Thật -> Giả/AI`) | **`<= 0,10` (`alpha = 0,10`)** (Plan §12.4 cho phép tối đa `<= 0,15`; siết về `0,10` cho `v1`) | Giảm **`-5,72` điểm %** so với baseline 2 tầng `15,72%` (`25/159` -> `<= 15/159`) | Lâm + Kiệt | **Đã duyệt (Kiệt, 07/12/2026 — Task 20)** |
| `KPI-04` | Tầng 1 (`AI vs Nguoi`) | `F1_AI >= 0,95` (S2) & **`FPR lệch miền <= 0,01`** (`OpSpam S1` & cảnh báo `Deception`) | `F1_AI`: `+0,0162` so với `0,9338` (kéo giảm >= 25% số AI lọt T2); giữ trần `FPR_S1 <= 1,00%` (baseline `0,31%` / `0,35%`) | Lâm + Kiệt | **Đã duyệt (Kiệt, 07/12/2026 — Task 20)** |

- **Diễn giải phương pháp luận & nghiệp vụ kiểm duyệt cho từng KPI & trần `alpha = 0,10` (`v1`):**
  - **`KPI-01` (`Macro-F1 >= 0,85`, sàn `>= 0,82`):** Khi nâng Tầng 1 lên `LightGBM` / Transformer (`F1_AI >= 0,95+`) để chặn bớt AI lọt xuống Tầng 2, `F1_Thật` bật lên từ `0,5458`, giúp `Macro-F1` 3 lớp vượt rõ rệt baseline `0,7401` (`>= +0,08` đến `+0,11`, `CI95 > 0`).
  - **`KPI-02` (sàn bắt buộc `Recall_Giả >= 0,80` theo Plan §12.4; mục tiêu kỳ vọng `>= 0,85`):** Phân tách sàn/mục tiêu dựa trên hai cơ sở phương pháp luận: (1) **Đánh đổi Neyman–Pearson trên đường ROC** — khi siết cứng `KPI-03` từ `alpha = 0,15` (baseline `15,72%`) xuống `alpha = 0,10`, ngưỡng quyết định $\tau_2$ tăng khiến `Recall_Giả` chịu áp lực giảm trực tiếp; (2) **Độ bất định hữu hạn do cỡ mẫu đánh giá nhỏ trên khách sạn chưa từng gặp (`N_Thật = 159`):** sai lệch đúng 1 review làm `FPR` đổi `0,63%` và độ lệch chuẩn nhị thức quanh `p = 0,10` là `~2,38%` (`CI95` rộng `~±4,7%`). Do đó, giữ sàn bắt buộc `>= 0,80` (đúng Plan gốc) để tránh ràng buộc kép phi thực tế trên split tách khách sạn, đồng thời đặt `>= 0,85` làm mục tiêu kỳ vọng cho nhánh Transformer / tối ưu vùng xám (Task 23, 33, 35). *(Trên `v1_deception` vẫn báo cáo cùng độ đo để minh bạch khả năng chéo lĩnh vực, không gắn đạt/trượt.)*
  - **`KPI-03` (`alpha = 0,10` — trần `FPR tố oan <= 10%` trên `OpSpam`):** Baseline `v1` đang tố oan `15,72%` (`25/159` — đã xấp xỉ mức `0,15` của `v0`). Giữ `0,15` sẽ không tạo áp lực cải thiện Tầng 2, nên chốt cứng **`alpha = 0,10`** khi quét $(\tau_1, \tau_2)$ (Task 35), luôn báo kèm `CI95` phân tầng và ưu tiên đưa vùng xám vào **hàng đợi kiểm duyệt** (`KPI.csv` Task 27).
  - **`KPI-04` (`F1_AI >= 0,95` trên S2 & `FPR <= 0,01` trên review Người ngoài S2):** Tầng 1 không được train trên S1 nhưng vẫn bắt buộc giữ tỷ lệ tố oan `<= 1,00%` trên `OpSpam S1` (`0,31%` hiện tại) và báo cáo cảnh báo tương tự trên `v1_deception` (`0,35%` hiện tại), đồng thời đẩy `F1_AI >= 0,95` để giảm tràn AI xuống Tầng 2.
- **Phê duyệt ngưỡng chấp nhận (`Task 20`):**
  - **Người đề xuất:** Lâm (`Task 18`, PR #61).
  - **Người phê duyệt:** Kiệt (nhóm trưởng) — **Ngày duyệt:** `07/12/2026`.
  - **Quyết định:** Đồng ý `KPI-01`, `KPI-03` (`alpha = 0,10`), `KPI-04`; chuẩn hóa `KPI-02` thành **sàn bắt buộc `>= 0,80` / mục tiêu kỳ vọng `>= 0,85`** theo lập luận đánh đổi Neyman–Pearson và cỡ mẫu hữu hạn `N_Thật = 159`. Ngưỡng được khóa cứng từ thời điểm này cho đến khi kết thúc toàn bộ thí nghiệm `Task 23, 25, 31–38` và chỉ mở `test` một lần ở `Task 51`.

---

## 3. Hướng 1 — Shortlist ứng viên thuần văn bản, Cổng kiểm định G1–G4 & Đối chứng *(Task 28 — ĐÃ CHỐT bản `v1`, 06/12/2026)*

- **Người đăng ký:** Kiệt (nhóm trưởng).
- **Cơ sở khảo sát:** `06_Results/h1_nang_cao/khao_sat_lam_giau.md` (Task 19 bản `v1` — đã loại toàn bộ ứng viên phụ thuộc `product_id`/`asin`, `VP`, `rating`, `review_date`, `review_title`, `n_helpful`, `n_photos`, hành vi người viết).
- **Đầu vào thực thi cho:** Task 30 (Kiệt làm lại `E_Nhóm` & `E_Hồi_quy`), Task 31 (Lên chạy thử nhanh trên `val` của `v1_opspam`), Task 36 (chốt E1/E2 + giả thuyết cơ chế), Task 37 (4 ngữ cảnh Cơ bản D0–D3), Task 38 (H0–H3), Task 44 (Chương 2).

### 3.1 Shortlist 5 ứng viên thuần văn bản đưa vào thử nhanh (Task 31 bản `v1`)

| Mã | Tên ứng viên | Loại | Ngữ cảnh khai thác | Cách tính chi tiết (tương thích `v1-opspam` & `v1-deception`) | Rủi ro rò rỉ & Biện pháp chặn | Lý do chọn |
|---|---|---|---|---|---|---|
| **U1** | **`E_Nhóm` (Clustering & Outlier Features — thuần văn bản)** | **Ngang** | Nhóm & ngoại lai (Slide 8, Bước 5) | Fit K-means/GMM + LOF (`novelty=True`)/IsolationForest hoàn toàn trên vector đặc trưng **văn bản** (`preprocess()`) của `train` OOF (tách riêng cho Tầng 1 trên S2 và Tầng 2 trên OpSpam/Deception). Trích: `cluster_id`, khoảng cách tới tâm cụm gần nhất, điểm ngoại lai. | Không dùng nhãn đích hay `entity` (tên khách sạn) khi gom cụm; chuẩn hoá trước khi gom cụm; giữ nguyên nhãn cụm qua fold bằng Hungarian nếu cần. | Bắt buộc ở Bước 5 [BT3] và giúp kiểm chứng xem điểm ngoại lai/khoảng cách cụm trên không gian văn bản có giúp tách các ca biên hay không. |
| **U2** | **`E_Hồi_quy` (OOF Polarity Regression Features)** | **Ngang** | Giá trị hồi quy (Slide 10, Bước 5) | Huấn luyện mô hình hồi quy (Ridge / Logistic-probability Regressor) trên `train` OOF để dự đoán **điểm cực tính (`polarity`)** từ văn bản thuần túy, trích giá trị dự đoán liên tục `y_hat` và độ lệch/bất định cảm xúc làm đặc trưng cho **Tầng 2** (thay cho hồi quy `rating`/`n_helpful` không tồn tại trên OpSpam/Deception). | Không dùng nhãn đích `y_t2` hay cột `polarity` thô làm đặc trưng đầu vào (chỉ dùng `polarity` làm đích hồi quy trên 4 fold train của từng fold OOF); **không dùng cho Tầng 1**. | Bắt buộc ở Bước 5 [BT3] để giữ đủ 4 ngữ cảnh Cơ bản `Raw / Nhóm / Hồi quy / Nhóm+Hồi quy` theo quyết định 05/12/2026. |
| **U3** | **`E_LM_Style` (GLTR Token Ranks + Perplexity + Stylometry)** | **Ngang** | Mô hình ngôn ngữ & Phong cách (Tầng 1) | Thuần văn bản (`preprocess()`): (a) Thống kê phân bố hạng token (top-10, top-100, top-1000) & perplexity từ GPT-2 nhỏ (cache theo `review_id`); (b) Chỉ số phong cách & đọc hiểu (Flesch, type-token ratio, tỷ lệ từ dừng, độ dài câu TB). | Chỉ huấn luyện/đánh giá trên S2; không dùng metadata nguồn, không dùng `rating`, `category`; kiểm ablation bỏ dấu câu cuối. Bắt buộc qua G1 (`s_leak` trên S2). | Phù hợp đặc thù S2-CG (GPT-2) ở Tầng 1 và cung cấp bằng chứng định lượng giải thích cho kiểm duyệt viên (Demo A4). |
| **U4** | **`E_Sem_Style` (Cross-Entity Semantic Neighbor + Ott Psycholinguistics)** | **Ngang** | Ngữ nghĩa & Tâm lý-ngôn ngữ thuần văn bản (Tầng 2) | (a) Độ tương đồng cosine lớn nhất (`max_sim_other_entity`) với các review khác trong `train` **loại trừ cùng khách sạn (`entity`)**; (b) Đặc trưng tâm lý-ngôn ngữ thuần văn bản theo Ott et al. (2011): tỷ lệ đại từ ngôi 1, từ cảm xúc/so sánh nhất, tính cụ thể không gian (từ chỉ vị trí/tiện nghi), cảm xúc VADER. **Bỏ hoàn toàn `asin` và `review_title`.** | Tuyệt đối không lấy tỷ lệ nhãn của láng giềng cùng `entity`; không dùng cột `entity` hay `polarity` thô làm feature; chỉ dùng cho **Tầng 2**. | Khai thác trực tiếp cơ chế tâm lý-ngôn ngữ đã chứng minh trên chính OpSpam (Ott 2011) và phát hiện review thuê lặp mẫu mà không rò rỉ khách sạn. |
| **U5** | **`E_Aug_Text` (Targeted Text Augmentation: EDA / Back-Translation)** | **Dọc** | Tăng cường giữ nhãn cho cỡ mẫu nhỏ `train` OpSpam (`N = 959`) | Chỉ áp dụng trên tập `train` của OpSpam (áp dụng cân bằng cho cả 2 lớp `Thật` và `Giả`). Sinh tối đa `1` bản biến đổi cho mỗi dòng bằng **EDA** (Wei & Zou 2019, `alpha = 0,1`) hoặc **Back-Translation** (`en -> de -> en`, MarianMT). | **Cấm** đưa vào `val`/`test`; **cấm** dùng LLM cho Tầng 1; bắt buộc qua cổng G2 (`SBERT >= 0,85` và `p_AI` không tăng quá `delta = 0,05`) và đối chứng nhân bản. | Giải quyết bài toán cỡ mẫu nhỏ (`959` dòng `train` OpSpam) bằng tăng cường văn bản giữ nghĩa. |

### 3.2 Ngưỡng 4 cổng kiểm định G1–G4 (chốt trước — Plan §9.3, cập nhật `v1`)

Mỗi ứng viên làm giàu **chỉ được chấp nhận** vào dữ liệu chính thức khi vượt qua **đồng thời tất cả** các cổng áp dụng:

| Cổng | Áp dụng | Định nghĩa & Cách đo | Ngưỡng ĐẠT (Pass) | Hành động nếu TRƯỢT (Fail) |
|---|---|---|---|---|
| **G1 – Rò rỉ** | Ngang & Dọc | Huấn luyện Logistic Regression 5-fold (OOF) **chỉ trên các đặc trưng mới** để đoán `source` (`S1/S2`) hoặc `entity` (trên S1) và đoán `y_t1` (`AI/Người`, **chỉ tính trên S2** theo quyết định 05/12/2026), tính `s_leak = 1 - AUC_probe`. Với chiều Dọc: probe phân biệt "dòng sinh thêm vs dòng gốc". | - `AUC_probe < 0,90` (chặn cứng nếu `>= 0,90`).<br>- Nếu `0,70 <= AUC_probe < 0,90`: bắt buộc giải thích bằng cơ chế nội dung hợp lệ.<br>- Dòng sinh thêm: probe "sinh vs gốc" không mang thông tin nhãn (`AUC < 0,70`). | **Loại bỏ** đặc trưng/biến đổi gây rò nguồn, rò khách sạn hoặc rò nhãn. |
| **G2 – Trung thực nhãn** | **Dọc** | Đo trên mọi cặp `(x_gốc, x_tăng_cường)` thuộc `train`: (1) Độ tương đồng cosine SBERT (`all-MiniLM-L6-v2`); (2) Dự đoán của mô hình baseline Tầng 2 (`val_tier2` fit trên `train`); (3) Điểm `p_AI` từ mô hình Tầng 1. | - `SBERT_sim(x, x') >= 0,85`.<br>- Mô hình gốc giữ nguyên nhãn dự đoán (hoặc tỷ lệ lật nhãn `< 5%`).<br>- **`p_AI(x') - p_AI(x) <= 0,05`** (`delta = 0,05` chốt trước). | Lọc bỏ các dòng sinh không qua G2; nếu tỷ lệ bị lọc `> 30%`, loại bỏ phương pháp tăng cường đó. |
| **G3 – Hữu ích** | Ngang & Dọc | Chạy mô hình trên `val` với **5 seed** (`2026–2030`), đo `Delta Macro-F1 = Macro-F1(Raw + E) - Macro-F1(Raw)` và `CI95` bằng **bootstrap theo dòng phân tầng theo `khách sạn × nhãn × cực tính`** (`B = 2000`, `seed = 317`; đối chiếu thêm độ phân tán giữa các fold Ott). | - `mean(Delta Macro-F1) > 0`.<br>- **`CI95` không chứa 0** (cận dưới `CI95 > 0`). | Không đưa vào tổ hợp chính; ghi nhận kết quả âm trung thực. |
| **G4 – Ổn định** | Ngang & Dọc | Đo độ trôi phân phối `PSI(train -> val)` trên từng đặc trưng mới và chỉ số `S_san+` (tổng hợp CLDL theo Bước 4) trước và sau khi làm giàu. | - Mọi đặc trưng mới có `PSI(train -> val) < 0,10`.<br>- `S_san+(Raw + E) >= S_san+(Raw)`. | Loại đặc trưng có `PSI >= 0,10` hoặc làm giảm `S_san+`. |

### 3.3 Thiết kế các đối chứng bắt buộc (chống may mắn — Plan §9.1)

Để chứng minh lợi ích (nếu có) là **thật, không phải do may mắn hay thêm tham số**, mọi ứng viên vượt qua G1–G4 phải vượt qua thêm **3 điều kiện đối chứng**:

1. **Đối chứng xáo trộn (áp dụng cho E ngang):**
   - **Cách làm:** Giữ nguyên số cột, kiểu dữ liệu và phân phối biên của các cột làm giàu mới, nhưng **xáo trộn ngẫu nhiên giá trị các cột mới giữa các dòng** trong `train` và `val` (`seed = 317`).
   - **Điều kiện đạt:** Lợi ích `Delta Macro-F1(Raw + E_shuffled) - Macro-F1(Raw)` phải **biến mất** (về `≈ 0` hoặc `CI95` chứa `0`, và nhỏ hơn rõ rệt so với `Raw + E`).
2. **Đối chứng nhân bản (áp dụng cho E dọc):**
   - **Cách làm:** Thêm đúng `k` dòng vào tập `train` (bằng đúng số dòng đã thêm ở `E_dọc`) bằng cách **chép nguyên văn** các dòng gốc tương ứng trong `train` (oversampling nhân bản đơn thuần, `seed = 317`).
   - **Điều kiện đạt:** `Macro-F1(Raw + E_dọc) > Macro-F1(Raw + Nhân_bản)` trên `val` (trung bình 5 seed, `CI95` ghép cặp không chứa `0`).
3. **Nhất quán & vượt dao động seed:**
   - Lợi ích `Delta > 0` giữ **cùng chiều trên cả 5 fold OOF** và trên `val`.
   - Độ lớn lợi ích vượt dao động ngẫu nhiên giữa các seed: **`Delta > 2 * std(Macro-F1 của Raw trên 5 seed)`**.

---

## 4. Kết luận Task 36 — Đóng Hướng 1 (hủy Task 38), khóa `E_Nhóm` sạch 6 cột cho Task 37 & chính thức chuyển trụ cột Nâng cao sang Hướng 2 *(Bản `v1`, cập nhật 08/12/2026)*

> **Thay thế bản `v0-s1-hollenbeck` (05/12/2026 — đã lưu vĩnh viễn tại Git tag `v0-s1-hollenbeck`):** Toàn bộ mục 4 dưới đây được chốt trên kết quả sàng lọc bản `v1` (`06_Results/h1_nang_cao/thu_nhanh/BAO_CAO_THU_NHANH.md`, Task 31 — PR #64), thiết kế Hướng 2 thuần văn bản (`06_Results/h1_nang_cao/ID_34_thiet_ke_huong2_du_phong.md`, Task 34 — PR #65), và văn bản đề xuất–phản biện nhóm (`08_QuanLyNhom/DE_XUAT_CHUYEN_HUONG2_BO_TASK38.md`). **Ngày chốt `08/12/2026` — áp dụng trước khi chạy Task `37` và Full Hướng 2.**

### 4.1 Kết luận sàng lọc Task 31 (`v1`, `seed = 317`) & Quyết định đóng Hướng 1

| Ứng viên | Tầng / Bộ dữ liệu | Kết quả thử nhanh (`v1`, Task 31) | Quyết định chốt (`Task 36`) |
|---|---|---|---|
| **`U1 — E_Nhóm` (6 cột liên tục từ `e_nhom.parquet` Task 30)** | **Tầng 1 (`S2`, `v1-opspam`)** | `G1 = 0,653` (**ĐẠT**); `G4 PSI = 0,013` (**ĐẠT**); `Δ = +0,0061 [+0,0015; +0,0108]` (**CI95 > 0**); xáo trộn `−0,0013`. **Ablation bỏ 2 cột độ dài (`len_log`, `iqr_len_flag`): `Δ` tụt về `+0,0008 [−0,0031; +0,0050]` (CI95 chứa 0).** | **KHÔNG dùng để bảo vệ Hướng 1** (bản chất trùng `E_Nhóm` Bước 5 Cơ bản & lợi ích nghi do độ dài). **Khóa đúng 6 cột liên tục sạch này thay cho `E_Nhóm` cũ để chạy Task `37`.** |
| `U3 — E_LM_Style` | Tầng 1 (`S2`, `v1-opspam`) | `Δ = +0,0279 [+0,0223; +0,0337]`, nhưng **`G1` chặn cứng (`probe y_t1 AUC = 0,9375 ≥ 0,90`; bỏ dấu câu cuối vẫn `0,9382`; riêng `lm_top10 = 0,908`)**. | **LOẠI** (minh chứng G1 chặn detector hộp trắng GPT-2 trên S2-CG). |
| `U1 — E_Nhóm` (gồm `cluster_fake_rate_*`) | Tầng 2 (`OpSpam` & `Deception`) | `OpSpam`: `Δ = +0,0032 [−0,0313; +0,0376]` (thua xáo trộn `+0,0091`); `cluster_fake_rate_*` trượt nặng **G4 (`PSI = 3,95–5,51`)**. `Deception`: `probe domain = 0,9875`, `PSI = 6,37`, CI95 chứa 0. | **LOẠI hẳn `cluster_fake_rate_*`** khỏi Task 37; trên Task 37 chỉ dùng **6 cột liên tục sạch**, lấy `v1_opspam` làm benchmark chính & ghi cảnh báo `domain` trên `v1_deception`. |
| `U2 — E_HQ` (hồi quy cực tính OOF, Task 30) | Tầng 2 (`OpSpam` & `Deception`) | `OpSpam`: `Δ = −0,0095 [−0,0408; +0,0217]` (CI95 chứa 0). `Deception`: `Δ = +0,0048 [−0,0241; +0,0337]`, `probe domain = 0,854`. | **LOẠI** làm ứng viên nâng cao (vẫn đánh giá trong ma trận `D0–D3` Bước 5 Cơ bản ở Task `37`). |
| `U4 — E_Sem_Style` | Tầng 2 (`OpSpam` & `Deception`) | `OpSpam`: `Δ = −0,0095 [−0,0385; +0,0219]` (thua xáo trộn `+0,0126`). `Deception`: `Δ = +0,0044 [−0,0214; +0,0305]`, `probe domain = 0,717`. | **LOẠI** (không có lợi ích vượt nhiễu). |
| `U5-eda` (`EDA`, $\alpha=0,1$) | Tầng 2 (`OpSpam`, 959 dòng) | Qua G1 (`0,545`) & G2 (loại `10,0%`, lật nhãn `4,4%`), nhưng `Δ = +0,0095 [−0,0094; +0,0317]` (CI95 chứa 0) và **thua đối chứng nhân bản (`+0,0188`, `Δ_vs_dup = −0,009`)**. | **LOẠI** khỏi Hướng 1; **giữ kết quả Task 31 làm bằng chứng tăng cường dữ liệu phần Cơ bản**. |
| `U5-bt` (Back-Translation `en→de→en`) | Tầng 2 (`OpSpam`, 959 dòng) | **Trượt G2** (lật nhãn `6,0% > 5%`, `11,2%` tăng `p_AI > 0,05`), `Δ = +0,0126 [−0,0063; +0,0345]` (bằng đối chứng nhân bản). | **LOẠI** khỏi Hướng 1; **giữ kết quả Task 31 làm bằng chứng tăng cường dữ liệu phần Cơ bản**. |

- **Quyết định tổng hợp tại Task `36` (chốt 08/12/2026):**
  1. **Đóng hoàn toàn Hướng 1 & hủy Task `38`:** Trong 5 ứng viên `U1–U5`, 0/5 ứng viên Tầng 2 đạt chuẩn và ở Tầng 1 chỉ còn `U1` (thực chất là tập con 6 cột liên tục của `E_Nhóm` Bước 5 cơ bản, ablation bỏ độ dài cho `CI95` chứa `0`). Không có phương pháp làm giàu nâng cao mới nào đủ cơ sở để gánh Hướng 1 → **hủy hoàn toàn Task `38`** (không chạy bản rút gọn CPU). Kết quả `U5` (`EDA`, `Back-Translation` + đối chứng nhân bản) trong Task `31` được dùng trực tiếp làm bằng chứng tăng cường dữ liệu phần Cơ bản.
  2. **Khóa bộ cột sạch cho Task `37` (Bước 5 Cơ bản):** Thay thế bộ cột `E_Nhóm` cũ (có `cluster_fake_rate_*` trôi `PSI = 3,95–6,37`) bằng đúng **6 cột liên tục sạch (`U1/E1`: `km_dist`, `gmm_maxprob`, `if_score`, `lof_score`, `len_log`, `iqr_len_flag`)**, đánh giá cùng `E_HQ` (Tầng 2) trong ma trận `D0–D3` × **3 pipeline mô hình** × **5 seed (`2026–2030`)**. Lấy **`v1_opspam`** làm benchmark chính và ghi rõ cảnh báo `probe domain = 0,9875` (đặc tính nội tại 3 miền `hotel / restaurant / doctor`) khi đối chiếu trên `v1_deception`.
  3. **Chính thức chuyển trụ cột Nâng cao sang Hướng 2 (Cải tiến thuật toán/kiến trúc học máy):** Áp dụng giao thức ablation `M0 → M1 → M2` (§4.3) trực tiếp trên **backbone SOTA #1 Tầng 2** (chốt sau Task `40`).

### 4.2 Giả thuyết cơ chế đăng ký trước cho Task 37 & phân tích lỗi theo ô `polarity × độ dài` *(kiểm chứng ở Task 37 & Task 49)*

1. **Giả thuyết đối chứng ở Tầng 1 (`S2`, `D0` vs `D1`):**
   - Trên mô hình tuyến tính/cây cơ sở (`TF-IDF+LR`, `LightGBM TF-IDF-SVD`), 6 cột liên tục sạch của `E_Nhóm` có thể cải thiện nhẹ nhờ khôi phục tín hiệu độ dài (`len_log`, `iqr_len_flag`) ở ô review ngắn/rất dài; nhưng trên **SOTA `DeBERTa-v3` OOF (Pipeline C)** đã đạt `0,9815`, tín hiệu bổ sung sẽ tiến về `≈ 0` (`CI95` chứa `0`).
2. **Giả thuyết đối chứng ở Tầng 2 theo ô `polarity × độ dài` (`v1_opspam` & `v1_deception`):**
   - Trên `v1_opspam` (`positive / negative` × `ngắn / trung bình / dài` theo độ dài ký tự trên `train`), các đặc trưng bảng tổng quát (`E_Nhóm` 6 cột sạch, `E_HQ`) không cải thiện vượt nhiễu so với biểu diễn từ vựng/ngữ nghĩa trực tiếp (`TF-IDF+LR = 0,8527`, SOTA Task 33 `Qwen2.5-3B = 0,9248`) vì tín hiệu giả mạo trên OpSpam nằm ở **sắc thái tâm lý–ngôn ngữ tinh vi và ngữ nghĩa theo ngữ cảnh** (Ott 2011), đặc biệt dễ nhầm ở **ô review ngắn** và **ô `positive` khen chung chung**. Dự đoán này được kiểm chứng đồng thời khi đánh giá `D0–D3` (Task `37`) và phân tích lỗi (Task `49`).

### 4.3 Protocol Hướng 2 chính thức bản `v1` (Trụ cột Nâng cao — Cải tiến thuật toán/kiến trúc Tầng 2 thuần văn bản)

Chính thức kích hoạt giao thức ablation 3 cấu hình từ Task `34` (`06_Results/h1_nang_cao/ID_34_thiet_ke_huong2_du_phong.md`) độc lập trên **`v1_opspam`** (benchmark chính) và **`v1_deception`** (đo riêng, không gộp train), tuyệt đối không mở `test`:

| Mã | Cấu hình (cùng backbone SOTA #1 Tầng 2 chốt sau Task `33`/`40`, cùng `text_clean`, 5 seed `2026–2030`) | Mục đích kiểm chứng |
|---|---|---|
| **M0** | Backbone `text_only` + Cross-Entropy *(mốc SOTA Task 33/40)* | Đối chứng trực tiếp |
| **M1** | Backbone + **Gated Semantic–Psycholinguistic Fusion** (12 đặc trưng tâm lý–ngôn ngữ thuần văn bản) + Cross-Entropy | Tách riêng lợi ích của nhánh 12 đặc trưng + cổng $g$ |
| **M2** | Backbone + **Gated Semantic–Psycholinguistic Fusion** + **Asymmetric Focal Loss** (`α_That=0,60`, `α_Gia=0,40`, `γ=1,5`) + Temperature Scaling & quét $\tau_2$ trên OOF | Đánh giá hiệu quả tổng hợp lên `Macro-F1`, `FPR tố oan <= 0,10` & chéo lĩnh vực |

- **Input được phép (thuần văn bản 100%):** `text_clean` qua `normalize_text()` (khớp `src.serve.preprocess`) và 12 đặc trưng tâm lý–ngôn ngữ tính độc lập từng review (`rate_1st_sg`, `rate_spatial`, `rate_extraneous`, `rate_superlative`, `rate_digits`, `rate_1st_pl`, `rate_3rd_pr`, `rate_contrast`, `ttr`, `log_avg_sent_len`, `punct_excl_q_rate`, `upper_word_rate`), `StandardScaler` chỉ fit trên `train`. **Cấm tuyệt đối:** `entity`, `polarity`, `domain`, `source`, `writer_type`, `ott_fold`, `opspam_review_id` và mọi nhãn đích.
- **Protocol & điều kiện đạt:** `seed = 317` cho phát triển; 5 seed `2026–2030` cho đánh giá chính thức; 5-fold OOF trên `train` để fit Temperature Scaling & chọn $\tau_2$ giữ `FPR <= alpha = 0,10` (`KPI-03`); bootstrap phân tầng theo dòng (`B = 2000`, `seed = 317`: `entity × y_t2 × polarity` trên `v1_opspam`, `domain × y_t2 × polarity` trên `v1_deception`). Không tuyên bố cải thiện nếu `CI95` của `Δ Macro-F1(M2 - M0)` chứa `0` hoặc `FPR > 0,10`.
- **Giả thuyết cơ chế Hướng 2 (theo ô `polarity × độ dài` & chéo lĩnh vực):** Cổng $g$ kết hợp ngữ nghĩa sâu ($h_{\text{sem}}$) với 12 tín hiệu tâm lý–ngôn ngữ bất biến theo miền ($h_{\text{psy}}$) sẽ giảm quá khớp tên riêng khách sạn trên `val` (`ott_fold=1`), cải thiện rõ nhất ở **ô review dài & chéo lĩnh vực (`restaurant`, `doctor`)**, còn `Asymmetric Focal Loss` + tối ưu $\tau_2$ OOF giúp kéo `FPR tố oan` xuống `<= 10%` trong khi giữ `Recall_Giả >= 0,80` (mục tiêu `>= 0,85`).
- **Trạng thái hiện tại:** Task `34` pilot (`v1-opspam`, 3 epoch CPU) đã chứng minh khả thi (`Macro-F1 = 0,8350`, `ROC-AUC = 0,9377`, `PR-AUC = 0,9364`, `ECE = 0,0911`; vượt baseline `ROC-AUC` trên cả `restaurant` `0,9300` & `doctor` `0,8384`), sẵn sàng triển khai full GPU T4 5 seed sau khi chốt Task `40`.

### 4.4 Trách nhiệm tiếp theo & Phê duyệt đăng ký (`Task 36`)

- **Task `38` (Lên):** **ĐÃ HỦY / ĐÓNG** (không chạy bản rút gọn CPU). Đóng góp Task `31` của Lên được giữ nguyên làm bằng chứng sàng lọc Hướng 1 & tăng cường Cơ bản (`U5`); khối lượng thay thế chuyển sang **phân tích lỗi & cơ chế Hướng 2 theo ô `polarity × độ dài` / chéo lĩnh vực (Task `49`)** và **trang BI CLDL & tổng kết sàng lọc (Task `53`)**.
- **Task `39`, `40`, `41` (Khánh, Hải, Lâm):** Hoàn tất chạy ổn định 5 seed (`2026–2030`) cho Top-2 SOTA mỗi tầng (`39` đã merge PR #72; chờ `40` và `41` chốt đúng **SOTA #1 mỗi tầng**).
- **Task `37` (Kiệt — Bước 5 Cơ bản):** Đánh giá `D0–D3` trên `v1` (5 seed `2026–2030`) bằng **`E_Nhóm` bản sạch 6 cột liên tục (`U1/E1`)** và **`E_HQ`** (Tầng 2) trên **3 pipeline mô hình cùng split** (Baseline `LR`, Model 1 `LightGBM TF-IDF-SVD`, Model 2 `GBM Stacking` trên OOF của **SOTA #1 mỗi tầng** từ Task `25/41` và `33/40`) — chốt tổ hợp `(Model*, Ngữ cảnh*)` cuối cùng cho phần Cơ bản sau khi xong `39/40/41` *(có thể chuẩn bị code trước và điều chỉnh chi tiết pipeline trước khi chạy chính thức)*.
- **Full Hướng 2 (`M0/M1/M2`, 5 seed — Hải chủ trì, nhóm hỗ trợ GPU nếu cần):** Chạy chính thức trên backbone SOTA #1 Tầng 2 sau Task `40`.
- **Task `50` (Kiệt + Lâm):** Đồng quyết định cuối T5 đóng băng hệ thống 2 tầng cuối cùng (`T1 SOTA` + `T2 Cơ bản/Hướng 2` + ngưỡng `tau1/tau2`) và SHA-256 của `PRE_REGISTRATION.md` trước khi Lâm mở `test` đúng 1 lần ở Task `51`.
- **Người ghi & phê duyệt:** Kiệt (nhóm trưởng) — **Ngày chốt:** `08/12/2026`.

---

## 5. Đóng băng cuối T5 *(Task 50 — Chốt ngày 09/12/2026 trước khi mở `test` ở Task 51)*

> **CẢNH BÁO ĐÓNG BĂNG (Plan §10.5 & Task 50):** Mục 5 này chốt hoàn toàn dựa trên kết quả `val/OOF` (`Task 31, 36, 37, 39, 40, 40.1, 41, 49`), **tuyệt đối chưa mở `test.parquet`**. Sau khi tính SHA-256 đóng băng và ghi vào `06_Results/PRE_REGISTRATION_SHA256.txt` + `08_QuanLyNhom/BienBanHop/BB_Task50_Chot_Huong2_Dong_Bang_PreRegistration_20261209.md`, **tuyệt đối không sửa file này nữa** trước khi Lâm chạy `scripts/90_final_test.py` (Task `51`).

- **Quyết định nhánh nâng cao:** `[ ] Hướng 1 Đạt` / **`[x] Chuyển Hướng 2`** *(Đóng Hướng 1 tại Task `36`; xác nhận cơ chế đầy đủ Deep Gated Fusion + Asymmetric Focal Loss + OOF Calibration tại Task `40.1` & `49` Đợt 2).*
- **Ngữ cảnh dữ liệu đầu vào (chốt Task `37`):** **`D0_Raw` (thuần văn bản 100%, không ghép `E_Nhóm`/`E_HQ`)**.
- **Hệ thống chọn cho Tầng 1 (cố định cho mọi cụm SOTA):** **`DeBERTa-v3-base + CE`** (`T41_t1_deberta_ce_5seed_rep`, `seed = 2026`, `checkpoint_sha256 = 043b82d305c49e3a1bca6c3854f8b96a77d840d93227552857690b248c48fce9` trong `05_Model/checkpoint_lock.json`; `Val S2 = 0,9809`, `FPR_S1 = 1,00% <= 1%`; lưu kèm bản đối chứng `T25 seed_317` `6f3ded02d681...`).
- **Hệ thống chọn cho Tầng 2 (Primary — thuần văn bản `v1_opspam` & `v1_deception`):** **`H2-M2_cal` (`Qwen2.5-3B-Instruct + rsLoRA 4-bit` + Gated 12 đặc trưng tâm lý–ngôn ngữ Ott 2011 + Asymmetric Focal Loss `α_Thật=0,60, α_Giả=0,40, γ=1,5` + 5-fold OOF Calibration)** — 5-seed Ensemble `2026–2030` (khóa đủ 20 SHA-256 trong `05_Model/tier2/huong2_m1_m2_lock_task40_1.json`, `58/58` file trên Drive).
- **Hệ thống chính thức (Primary Full Pipeline 2 tầng 3 lớp):** **`SYS-05: C5(M2_cal)` = `DeBERTa-v3-base CE (T1)` + `H2-M2_cal (T2)`** (`Val 3 lớp N=3.343`: `Ens Macro-F1 = 0,90733`, `Recall_Giả = 93,75%`, `FPR tố oan = 8,81% <= 10%`, `ECE = 0,0319`, chéo miền `doctor FPR` cắt `45,0% → 27,5%`).
- **Ngưỡng ghép & hiệu chuẩn khóa cứng trên OOF (`train` only):**
  - Tầng 1: `tau1 = 0,50`, biên vùng xám `margin_t1 = 0,05` (`03_SourceCode/configs/thresholds.yaml`, `sha256 = 880436484834...`).
  - Tầng 2 (`H2-M2_cal`):
    - `v1_opspam` (benchmark chính): **`T* = 0,7696`**, **`tau2* = 0,550`**, biên vùng xám `margin_t2 = 0,05`.
    - `v1_deception` (benchmark đa miền, đo riêng): **`T* = 0,7517`**, **`tau2* = 0,605`**.
  - Các mốc đối chứng cùng chấm: `M0` (`@0,50` & `@t*_oof = 0,530` OpSpam / `0,580` Deception), `M1` (`@0,50`), `T41 HybridSVC #2a` (`tau2 = 0,61`), `Baseline LR` (`tau2 = 0,50`).

### 5.1 Danh sách 5 hệ thống Full Pipeline 2 tầng 3 lớp đăng ký chấm `test` CÙNG 1 LẦN (Task `51` — `scripts/90_final_test.py`)

> **Quy định bắt buộc cho Task `51`:** Chấm chính trên **Full Pipeline 2 tầng 3 lớp end-to-end** (`AI_Generated / Human_Fake / Human_Authentic` trên `v1_opspam/test`, đi qua đúng cổng định tuyến T1 $\tau_1$ → T2 $\tau_2$ + vùng xám). Từ **cùng 1 lượt inference duy nhất** (không mở `test` lần 2), xuất kèm bảng chẩn đoán phân rã Tầng 1 (`F1_AI`, `FPR_S1`) và Tầng 2 (`v1_opspam/test`, `v1_deception/test`, chéo miền `restaurant + doctor`) vào `06_Results/so_lieu_chot.json` và ghi `TEST_ACCESS_LOG.csv`.

| Mã hệ thống | Cấu hình Full Pipeline 2 tầng (nạp checkpoint đã khóa, cấm train lại) | Ngưỡng khóa trên OOF | Vai trò đăng ký trước |
|---|---|---|---|
| **`SYS-01`** | `Baseline 2 tầng`: `TF-IDF+LR (T1)` + `TF-IDF+LR (T2)` | `tau1=0,50, tau2=0,50` | Mốc Baseline thấp nhất (Task `13, 14, 26`) |
| **`SYS-02`** | `Pipeline nhẹ T41`: `DeBERTa-v3 CE (T1)` + `Hybrid CalibLinearSVC #2a (T2)` | `tau1=0,50, tau2=0,61` | Mốc Pipeline nhẹ không cần GPU T2 (Task `39, 41`) |
| **`SYS-03`** | `C5(M0)`: `DeBERTa-v3 CE (T1)` + `Qwen2.5-3B rsLoRA CE (M0, 5-seed)` | `tau1=0,50, tau2=0,50 & 0,530` | Mốc SOTA Cơ bản đối chứng Hướng 2 (Task `37, 40`) |
| **`SYS-04`** | `C5(M1)`: `DeBERTa-v3 CE (T1)` + `Qwen2.5-3B Gated + CE (M1, 5-seed)` | `tau1=0,50, tau2=0,50` | Ablation Hướng 2 — tách đóng góp **Kiến trúc Gated** (Task `40.1`) |
| **`SYS-05`** | **`C5(M2_cal)`**: `DeBERTa-v3 CE (T1)` + `Qwen2.5-3B Gated + AsymFocal + OOF (M2, 5-seed)` | **`tau1=0,50, T*=0,7696, tau2*=0,550`** | **HỆ THỐNG CHÍNH THỨC (PRIMARY)** — Hướng 2 đầy đủ (Task `40.1`) |

### 5.2 Độ đo, Ngưỡng chấp nhận, Luật kết luận & Khóa đóng băng

- **Độ đo & Bootstrap trên `test`:** `Macro-F1` 3 lớp (chính), `F1` từng lớp (`Thật / Giả / AI`), `Recall_Giả`, `FPR tố oan`, `ECE`, `ROC-AUC`, kèm paired bootstrap phân tầng (`B = 2.000`, `seed = 317`: `source × y_3lop × polarity` cho 3 lớp; `entity × y_t2 × polarity` cho T2 OpSpam; `domain × y_t2 × polarity` cho T2 Deception).
- **Ngưỡng chấp nhận `KPI-01..04` (giữ nguyên không đổi từ Task `20`):** `KPI-01 Macro-F1 >= 0,85` (mục tiêu `>= 0,88`), `KPI-02 Recall_Giả >= 0,80` (mục tiêu `>= 0,85`), `KPI-03 FPR tố oan <= 10%`, `KPI-04 F1_AI >= 0,95 & FPR_S1 <= 1%`.
- **Luật kết luận trên `test`:**
  1. Lấy kết quả của **`SYS-05 (C5-M2_cal)`** làm số liệu chính thức của hệ thống cuối cùng (không thay đổi Primary hay chỉnh lại ngưỡng sau khi mở `test`).
  2. Báo cáo đầy đủ toàn bộ bảng ablation `SYS-01..05` trên `test`; chỉ tuyên bố `M1/M2` vượt `M0` có ý nghĩa thống kê trên `test` tại các phép so sánh có `CI95(Δ) > 0`; nếu `CI95` chứa `0` trên `test`, báo cáo trung thực kèm phân tích cỡ mẫu và đối chiếu chéo miền.
- **File khóa checkpoint bắt buộc kiểm trước khi chạy Task `51`:** `05_Model/checkpoint_lock.json`, `05_Model/tier2/stability_5seed_lock_task40.json`, `05_Model/tier2/huong2_m1_m2_lock_task40_1.json`, `04_Data/processed/v1_opspam/HASHES.json`, `04_Data/processed/v1_deception/HASHES.json`.
- **SHA-256 đóng băng của `06_Results/PRE_REGISTRATION.md`:** Được tính trên đúng phiên bản bất biến này và lưu đồng bộ tại **`06_Results/PRE_REGISTRATION_SHA256.txt`** và **`08_QuanLyNhom/BienBanHop/BB_Task50_Chot_Huong2_Dong_Bang_PreRegistration_20261209.md`** *(không ghi ngược hash vào chính file này để bảo toàn tính bất biến SHA-256)*.
- **Người chốt & đóng băng:** Kiệt (nhóm trưởng) & Lâm (phụ trách tích hợp & Task `51`) — **Ngày đóng băng:** `09/12/2026`.
