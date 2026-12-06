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

## 4. Kết luận Task 36 — Hướng 1 chưa chốt E1/E2; đăng ký protocol Hướng 2 *(Bản `v0-s1-hollenbeck` — ĐÃ NGHỈ HƯU, chờ làm lại trên `v1`)*

> **[ĐÃ NGHỈ HƯU — bản `v0-s1-hollenbeck`]** Toàn bộ mục 4 dưới đây ghi nhận kết quả Task 31 và protocol Hướng 2 (Gated Text–Metadata Fusion) trên bộ S1 cũ ngày 05/12/2026. Trên bộ `v1-opspam` & `v1-deception` (thuần văn bản, bỏ nhánh metadata), Kiệt sẽ làm lại Task 36 sau khi Lên hoàn thành Task 31 trên `v1`. Không trộn kết quả dưới đây với `v1`.

### 4.1 Kết luận Hướng 1 sau thử nhanh

| Ứng viên | Kết quả | Quyết định |
|---|---|---|
| U3 — E_LM_Style | G1 probe `y_t1` AUC `0,9325` → vượt ngưỡng chặn `0,90` | Không chọn làm E1/E2 chính thức |
| U4 — E_Sem_Context | G1 đạt; PSI G4 đạt (`0,0065`); chưa có G3 chính thức dương | Chưa chốt; không chạy 2×2 trước khi có G3 |
| U5 EDA | G2 trượt: loại `26,7%`, lật nhãn `5,3%` | Không chọn |
| U5 Back-Translation | G2 trượt: loại `35,6%`, lật nhãn `10,3%` | Không chọn |
| U1/U2 | Chưa có bằng chứng thử nhanh đủ để chốt G3 | Không chốt |

**Quyết định:** E1 và E2 của Hướng 1 **chưa được chốt**. Không đưa U3/U4/U5 vào thí nghiệm H0–H3 chính thức và không tuyên bố Hướng 1 đạt. Các kết quả Task 31 chỉ là bằng chứng thăm dò, được báo cáo trung thực.

### 4.2 Protocol Hướng 2 đăng ký trước (chỉ kích hoạt sau quyết định Task 50)

Hướng 2 cải tiến mô hình, không dùng khái niệm E1/E2. Khi được Kiệt và Lâm kích hoạt ở Task 50, chạy ba cấu hình trên cùng `split_t11`, không mở test:

| Mã | Cấu hình | Mục đích |
|---|---|---|
| M0 | Baseline Task 14/Task 32 phù hợp cùng input | Đối chứng mô hình |
| M1 | Gated Text–Metadata Fusion + Cross-Entropy | Tách tác động của gating |
| M2 | Gated Text–Metadata Fusion + Asymmetric Focal Loss (`alpha_That=0,65`, `alpha_Gia=0,35`, `gamma=1,5`) | Cấu hình Hướng 2 đề xuất |

**Input được phép:** `text_clean` và metadata hợp lệ của S1: `review_title`, `n_helpful`, `n_photos` cùng các biến dẫn xuất đã fit trên train. Cấm `vp`, `rating`, `category_raw`, `product_id/asin`, `review_date` và mọi nhãn đích làm feature.

**Protocol:** seed mặc định `317` cho phát triển; OOF trên train theo `fold`; chọn epoch/siêu tham số/ngưỡng chỉ trên OOF/val; báo cáo text-only và text+metadata; chạy đủ 5 seed `2026–2030` nếu Hướng 2 được kích hoạt; bootstrap CI95 theo `group_id`, `B=2000`, seed `317`.

**Độ đo và điều kiện đạt:** Macro-F1 là độ đo chính; kèm F1 Thật/Giả, Balanced Accuracy, PR-AUC, ECE và FPR tố oan. Không tuyên bố cải thiện nếu CI95 của delta Macro-F1 chứa 0 hoặc FPR vượt `alpha=0,15`. Không cập nhật `so_lieu_chot.json` và không mở test ở Task 36.

**Giả thuyết Hướng 2:** Gated Fusion sẽ giảm việc metadata yếu/thiếu chi phối dự đoán bằng cách học trọng số giữa text và metadata; Asymmetric Focal Loss với trọng số cao hơn cho lớp Thật sẽ giảm `Thật → Giả`, tăng F1 Thật và giảm FPR tố oan so với M0. Đây là giả thuyết cần kiểm chứng, không phải kết quả đã xác nhận.

**Trạng thái:** Task 34 pilot là bằng chứng khả thi (`Macro-F1=0,67909` trên val S1, 2 epoch), chưa phải kết quả Hướng 2 chính thức. Full ablation M0/M1/M2 chỉ chạy sau khi Task 50 kích hoạt Hướng 2.

### 4.3 Trách nhiệm tiếp theo

- Task 37: vẫn đánh giá D0–D3 Bước 5 cơ bản, độc lập với Hướng 1/Hướng 2.
- Task 50: Kiệt và Lâm quyết định Hướng 1/Hướng 2 sau các kết quả stability/phân tích liên quan.
- Task 34: cung cấp khung pilot; không tự động kích hoạt full Hướng 2.
- Task 51: test chỉ mở một lần theo quy định, sau khi PRE_REGISTRATION được đóng băng.

### 4.4 Phê duyệt cập nhật

- **Người ghi:** Kiệt (nhóm trưởng)
- **Ngày:** 05/12/2026
- **Trạng thái:** Đăng ký trước Task 36; chờ đồng quyết định cuối Hướng 1/Hướng 2 tại Task 50.

---

## 5. Đóng băng cuối T5 *(Chờ cuối T5 trước khi mở `test`)*

- **Hệ thống chọn cho Tầng 1:** *(Chờ T5)*
- **Hệ thống chọn cho Tầng 2 (thuần văn bản — `v1_opspam` & `v1_deception`):** *(Chờ T5)*
- **Ngưỡng ghép `tau1`, `tau2` tối ưu trên OOF:** *(Chờ T5)*
- **Quyết định nhánh nâng cao:** `[ ] Hướng 1 Đạt` / `[ ] Chuyển Hướng 2` *(Chờ T5)*
- **SHA-256 của `PRE_REGISTRATION.md` khi đóng băng:** *(Điền cuối T5)*
