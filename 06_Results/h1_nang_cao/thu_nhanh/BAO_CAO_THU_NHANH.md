# Task 31 (bản v1): thử nhanh các ứng viên làm giàu của Hướng 1

Người làm: Lên. Ngày: 07/12/2026. Ứng viên lấy từ `PRE_REGISTRATION.md` §3.1 bản v1 (task 28, 5 ứng viên thuần văn bản). Bản v0 trên S1 cũ ở `_v0_s1_hollenbeck/`.

- **Code:**
  - `03_SourceCode/src/enrich/candidates.py`: hàm tính ứng viên và cổng.
  - `scripts/05_thu_nhanh_lam_giau.py`: ứng viên U1–U5, cổng G1, G2, G4 (PSI). Phần GPU (GPT-2, MiniLM, MarianMT) chạy trên máy, khoảng 85 phút; kết quả cache ở `04_Data/enriched/_cache_t31_v1/`, khoá theo sha256 danh sách `review_id`.
  - `scripts/06_thu_nhanh_g3.py`: Δ Macro-F1 trên val qua `run_contexts`, kèm đối chứng.
  - `notebooks/06_thu_nhanh_lam_giau.ipynb`: chạy lại hai script, so hash, giữ output.
- **Bảng gửi Kiệt để chốt E1, E2 (task 36):** `v1_opspam/bang_thu_nhanh.csv` và `v1_deception/bang_thu_nhanh.csv`. Chi tiết ở `g1_probe.csv`, `g2_tong_hop.csv`, `g4_psi.csv`, `g3_thu_nhanh_seed317.csv` trong từng thư mục.
- Không dùng LLM, nên plan mục 9.5 không áp dụng. Không mở test. Seed 317.

## 1. Cách thử

- **Dữ liệu:** đọc `04_Data/processed/v1_opspam` và `v1_deception` qua `load_split(..., processed_dir=...)`. Văn bản đầu vào là `preprocess_text_series(model_input(df)["text"])`, cùng hàm của baseline task 13/14.
- **Tầng 1:** chỉ S2 (train 28.259, val 6.057), nhãn AI/Người, theo quyết định 05/12/2026.
- **Tầng 2:** OpSpam (train 959, val 319) và Deception (train 1.701, val 566), nhãn Giả/Thật, đo riêng.
- **Raw:** LightGBM không nhận văn bản thô, nên Raw là một cột `txt_score`, tức xác suất lớp dương của TF-IDF + LR (công thức baseline task 13 cho Tầng 1, task 14 cho Tầng 2).
  - Trên train, `txt_score` tính OOF theo `fold`. Trên val, dùng mô hình fit trên toàn train.
  - Bản v0 có thêm 6 cột meta S1; bản v1 bỏ hẳn, Raw chỉ có văn bản.
- **Mô hình:** LightGBM (300 cây, lr 0,05, `n_jobs=1`), chạy qua `run_contexts` của task 30, 1 seed (317), chấm trên val.
- **CI95:** bootstrap ghép cặp theo dòng, phân tầng, B = 2000, seed 317, qua tham số `strata_col` của `run_contexts` (task 30 bản v1).
  - Tầng 2 OpSpam: khách sạn × nhãn × cực tính. Deception: lĩnh vực × nhãn × cực tính. Tầng 1: `category_raw` × nhãn.
  - Script fit lại đúng cấu hình đó để giữ dự đoán val (cần cho so sánh U5 với nhân bản), có `assert` Macro-F1 và CI khớp runner.
- **Đối chứng chạy kèm (PRE_REG §3.3):**
  - Ngang: xáo trộn giá trị cột mới giữa các dòng, riêng trong train và trong val.
  - Dọc: nhân bản nguyên văn đúng các dòng gốc của những dòng sinh đã qua G2.
- **Phạm vi:** đây là thử nhanh 1 seed theo CHI_TIET task 31. G3 chính thức (5 seed 2026–2030, cùng chiều trên 5 fold, Δ > 2·std của Raw) thuộc task 38.

### Ứng viên

| Mã | Tầng | Cách tính trong task này |
|---|---|---|
| U1 E_Nhóm | 1, 2 | `e_nhom.parquet` của task 30 (Kiệt), sinh lại bằng `scripts/05_enrich_b5.py` từ `cluster_oof` task 29. Cột liên tục `km_dist`, `gmm_maxprob`, `if_score`, `lof_score`, `len_log`, `iqr_len_flag`; bỏ id cụm vì KMeans trên OpSpam không ổn định qua fold (task 29: tỷ lệ trùng id thấp nhất 0,47). Tầng 2 thêm tỷ lệ Giả theo cụm OOF `cluster_fake_rate_km/gmm`; Tầng 1 cấm hai cột này (`TIER1_FORBIDDEN_ENRICH_COLS`). |
| U2 E_HQ | 2 | `e_hq.parquet` của task 30: `pol_prob_oof`, `pol_conf_oof`, `pol_entropy_oof` (hồi quy cực tính OOF từ văn bản). |
| U2 tạm | 2 | Bản đối chiếu do script 05 tự tính trước khi task 30 merge: TF-IDF + LR dự đoán `polarity`, OOF theo fold; `pol_hat`, `pol_bat_dinh` = 1 − \|2·pol_hat − 1\|. |
| U3 E_LM_Style | 1 | GLTR (tỷ lệ token theo hạng < 10, 10–99, 100–999, ≥ 1000) và log-perplexity của GPT-2 nhỏ (cắt 256 token), cộng 5 chỉ số phong cách tính tay (Flesch, TTR, tỷ lệ từ dừng, độ dài câu, độ dài từ). Kèm ablation bỏ dấu câu cuối. |
| U4 E_Sem_Style | 2 | Cosine lớn nhất (MiniLM) tới review train khác thực thể; dòng train chỉ so với fold khác. Deception: dòng thiếu `entity` (bác sĩ, nhà hàng) có khoá riêng từng dòng. Cộng 3 đặc trưng tâm lý-ngôn ngữ theo Ott 2011 (đại từ ngôi 1, dấu chấm than, từ so sánh nhất) và VADER; chưa có tính cụ thể không gian (xem mục 5). Không dùng `review_title`. |
| U5 E_Aug_Text | 2 (OpSpam) | Mỗi dòng train OpSpam (cả 2 lớp) sinh tối đa 1 bản bằng EDA (α = 0,1) hoặc dịch ngược en → de → en (MarianMT), rồi lọc qua G2. |

## 2. Bảng thử nhanh

### v1-opspam

| Mã | Tầng | G1 AUC lớn nhất (probe) | G2 | G4 PSI lớn nhất | Macro-F1 val | Δ so với Raw [CI95] | Δ của đối chứng |
|---|---|---|---|---|---|---|---|
| — | T1 | Raw | | | 0,9323 | | |
| **U1** | T1 | 0,653 (y_t1) ĐẠT | – | 0,013 | 0,9384 | **+0,0061 [+0,0015; +0,0108]** | xáo trộn −0,0013 |
| U1 bỏ 2 cột độ dài | T1 | | | | 0,9331 | +0,0008 [−0,0031; +0,0050] | |
| U3 | T1 | **0,9375 (y_t1) CHẶN** | – | 0,002 | 0,9602 | **+0,0279 [+0,0223; +0,0337]** | xáo trộn −0,0007 |
| — | T2 | Raw | | | 0,8274 | | |
| U1 | T2 | 0,633 (khách sạn) ĐẠT | – | **5,51** (tỷ lệ Giả theo cụm) | 0,8306 | +0,0032 [−0,0313; +0,0376] | xáo trộn +0,0091 |
| U2 | T2 | 0,485 (khách sạn) ĐẠT | – | 0,077 | 0,8179 | −0,0095 [−0,0408; +0,0217] | xáo trộn −0,0003 |
| U2 tạm | T2 | 0,478 (khách sạn) ĐẠT | – | 0,077 | 0,8242 | −0,0032 [−0,0321; +0,0282] | xáo trộn −0,0095 |
| U4 | T2 | 0,510 (khách sạn) ĐẠT | – | 0,086 | 0,8179 | −0,0095 [−0,0385; +0,0219] | xáo trộn +0,0126 |
| U5 EDA | T2 | 0,545 (sinh vs gốc) ĐẠT | ĐẠT (loại 10,0%, lật nhãn 4,4%) | – | 0,8369 | +0,0095 [−0,0094; +0,0317] | nhân bản +0,0188 |
| U5 dịch ngược | T2 | 0,540 (sinh vs gốc) ĐẠT | **TRƯỢT** (loại 17,1%, lật nhãn 6,0%) | – | 0,8400 | +0,0126 [−0,0063; +0,0345] | nhân bản +0,0126 |

### v1-deception (Tầng 2)

| Mã | G1 AUC lớn nhất (probe) | G4 PSI lớn nhất | Macro-F1 val | Δ so với Raw [CI95] | Δ xáo trộn |
|---|---|---|---|---|---|
| Raw | | | 0,7739 | | |
| U1 | **0,9875 (lĩnh vực) CHẶN** | **6,37** (tỷ lệ Giả theo cụm) | 0,7820 | +0,0082 [−0,0209; +0,0359] | +0,0038 |
| U2 | 0,854 (lĩnh vực) cần giải thích | 0,064 | 0,7787 | +0,0048 [−0,0241; +0,0337] | +0,0115 |
| U2 tạm | 0,855 (lĩnh vực) cần giải thích | 0,057 | 0,7676 | −0,0062 [−0,0333; +0,0196] | +0,0036 |
| U4 | 0,717 (lĩnh vực) cần giải thích | 0,050 | 0,7783 | +0,0044 [−0,0214; +0,0305] | −0,0072 |

## 3. Nhận xét

**Chỉ U1 ở Tầng 1 qua mọi cổng áp dụng được ở thử nhanh.** Tầng 2 không có ứng viên nào.

- **U1 Tầng 1 (E_Nhóm của task 30):** Δ +0,0061, CI95 không chứa 0; đối chứng xáo trộn về 0 (−0,0013). G1 đạt (probe y_t1 0,653), PSI 0,013.
  - **Toàn bộ phần lợi đến từ 2 cột độ dài** `len_log`, `iqr_len_flag`: bỏ hai cột này thì Δ chỉ còn +0,0008, CI95 chứa 0. Bốn cột cụm và ngoại lai không giúp.
  - Cơ chế hợp lý: TF-IDF chuẩn hoá L2 nên `txt_score` gần như mất thông tin độ dài; LightGBM lấy lại được. Riêng `len_log` đoán nhãn AI/Người chỉ với AUC 0,568 nên không phải rò nhãn. Mức lợi nhỏ (0,6 điểm), cần 5 seed ở task 38 mới kết luận được.
- **U3 (Tầng 1)** có Δ lớn nhất (+0,028, CI95 không chứa 0, xáo trộn về 0). Nhưng probe G1 đoán nhãn AI/Người chỉ từ 10 đặc trưng mới đạt AUC 0,9375 ≥ 0,90, nên bị **chặn** theo luật đăng ký trước, giống bản v0 (0,9325).
  - Ablation bỏ dấu câu cuối không đổi kết quả (0,9382), nên tín hiệu không nằm ở dấu câu cuối.
  - Từng cột: `lm_top10` một mình đã đạt 0,908, `lm_log_ppl` 0,889. Tín hiệu chính là "văn bản quá dễ đoán với GPT-2", khớp với việc phần AI của S2 do mô hình ngôn ngữ sinh ra. Đây đúng là trường hợp G1 được đặt ra để chặn: đặc trưng gần như là bản sao của nhãn.
- **U1 Tầng 2:** cột tỷ lệ Giả theo cụm có PSI train → val 3,9–6,4, trượt G4 rất xa.
  - Nguyên nhân: trên train, giá trị lấy theo 5 mô hình fold, nên có 20 giá trị khác nhau (OpSpam, k = 4). Trên val chỉ có 4 giá trị của mô hình toàn train. Trung bình gần như bằng nhau (0,504 và 0,504), nhưng phân phối rời rạc khác hẳn nên PSI phạt nặng.
  - Trên Deception, U1 còn bị G1 chặn: probe lĩnh vực 0,9875, vì cụm trùng lĩnh vực (task 29: Ward ARI 0,95 theo lĩnh vực).
  - Đề nghị Kiệt xem lại cách bàn giao cột tỷ lệ Giả nếu giữ U1 ở Tầng 2.
- **Tầng 2 OpSpam nói chung:** mọi Δ nằm trong khoảng ±0,013 và CI95 đều chứa 0. Đối chứng xáo trộn dao động cùng cỡ (−0,010 đến +0,013). Với 319 dòng val và 1 seed, mức này là nhiễu của LightGBM khi thêm cột, không phải lợi ích.
- **U2:** bản của task 30 và bản tạm cho kết quả cùng chiều (Δ âm hoặc ≈ 0 trên OpSpam), probe khách sạn ≈ 0,48.
- **U5:**
  - EDA qua G2 nhưng **thua đối chứng nhân bản** (Δ U5 − nhân bản = −0,009, CI95 [−0,028; +0,009]). Chép nguyên văn cùng số dòng còn tốt hơn, nên phần tăng không đến từ nội dung mới. U5 không qua điều kiện đối chứng của PRE_REG §3.3.2.
  - Dịch ngược trượt G2: lật nhãn 6,0% > 5%, và 11,2% cặp có p_AI tăng quá 0,05. Bằng đối chứng nhân bản (Δ ≈ 0).
- **Deception:**
  - Δ nằm trong vùng nhiễu.
  - U2, U4 đoán được lĩnh vực ở mức "cần giải thích" (AUC 0,72–0,85). Tỷ lệ Giả khác nhau theo lĩnh vực (bác sĩ 64%, nhà hàng 50%), nên đây là đường tắt tiềm ẩn.
  - Cơ chế của U2 rõ: review bác sĩ và nhà hàng trong Deception đều là cực tính dương, nên đoán cực tính kéo theo đoán được một phần lĩnh vực.
- **Raw Tầng 2 bằng LightGBM trên một cột điểm** (OpSpam 0,827) thấp hơn LR trực tiếp của task 14 (0,853). Đây là chi phí của việc cho mọi ngữ cảnh dùng chung một bộ phân loại dạng bảng. Δ được so trong cùng khung nên vẫn công bằng.

## 4. Bảo vệ chống rò rỉ đã kiểm

- **Phân tách tập:** không có `review_id`, văn bản đã chuẩn hoá hay `group_id` nào trùng giữa train và val, ở cả hai bộ.
  - Mỗi group nằm trọn một fold; mỗi khách sạn OpSpam nằm trọn một fold.
  - 1.600 review OpSpam nằm cùng tập ở cả v1-opspam và v1-deception.
- **Đặc trưng có học:** U1, U2 và `txt_score` của train đều OOF theo fold. Val dùng mô hình fit trên toàn train.
  - U4 của dòng train chỉ lấy láng giềng ở fold khác và khác thực thể; không dùng nhãn của láng giềng.
  - GPT-2, MiniLM, MarianMT dùng nguyên bản, không học từ dữ liệu.
- **U5:** chỉ sinh từ train.
  - Giám khảo nhãn Tầng 2 của G2 là OOF theo fold.
  - Giám khảo p_AI là baseline Tầng 1 fit trên S2 train, chưa thấy OpSpam.
  - `txt_score` của dòng sinh lấy từ mô hình của fold chứa dòng gốc.
- **Probe G1:**
  - Probe thực thể chia `StratifiedKFold` theo dòng, vì mỗi khách sạn OpSpam nằm trọn một fold nên chia theo fold sẽ không bao giờ thấy lớp cần đoán.
  - Probe lĩnh vực được thêm cho Deception.
  - Probe `source` không áp dụng vì Tầng 1 chỉ có S2 và Tầng 2 chỉ có S1.

## 5. Giới hạn

- 1 seed, val nhỏ ở Tầng 2. Kết luận "không có lợi" là thăm dò; G3 chính thức để task 38.
- `e_nhom.parquet` sinh lại trên máy có `content_sha256` `9b8f62f5…` khác bản Kiệt ghi trong `e_nhom_meta.json` (`4826c3e1…`), dù cùng `cluster_oof` (`95f927bf…`); `e_hq` khớp nội dung. Không có file gốc của Kiệt để so cột. U1 dùng các cột liên tục lấy thẳng từ `cluster_oof` nên không bị ảnh hưởng; riêng 2 cột tỷ lệ Giả theo cụm cần Kiệt xác nhận.
- Chưa đo `S_san+` của G4 (cần tích hợp với điểm CLDL task 21); G4 ở đây mới có phần PSI.
- `scripts/07_g1_probe_u1_u2.py` là bản v0 (đọc `e_nhom`, `e_hq` cũ), không chạy lại ở v1; phần probe G1 cho U1, U2 nay nằm trong script 05.
- **U4 thiếu một nhóm đặc trưng so với PRE_REG §3.1:** chưa có "tính cụ thể không gian" (tỷ lệ từ chỉ vị trí, tiện nghi) của Ott 2011. Hàm `psycholinguistic` hiện có đại từ ngôi 1, dấu chấm than, từ so sánh nhất và VADER. Nếu Kiệt chọn U4 ở task 36, cần bổ sung nhóm này trước task 38.
- **Code v0 của task 38 đọc file cũ:** `scripts/08_h0_h3_thu_gon.py`, `notebooks/07_h0_h3_thu_gon.ipynb` và `scripts/07_g1_probe_u1_u2.py` đọc `u3_lm_style.parquet`, `u4_sem_context.parquet`, `u5_aug_*.parquet` và kết quả ở gốc `thu_nhanh/`. Các file này đã đổi tên thành `*__v0-s1-hollenbeck.parquet` và chuyển vào `thu_nhanh/_v0_s1_hollenbeck/`, nên code v0 sẽ không chạy nữa cho tới khi task 38 làm lại trên v1.

## 6. Dữ liệu làm giàu (không commit, lưu Drive `DoAnFinal/04_Data/enriched/`)

Tải lên 07/12/2026 (Lên, bằng rclone). Tải về thì đổi lại tên trên máy và đặt vào `04_Data/enriched/`. Kích thước và MD5 đã so khớp với Drive sau khi tải lên. `u5_aug_bt` chỉ giữ dòng qua từng điều kiện G2 của dòng; ở mức phương pháp, dịch ngược trượt G2.

| Tên trên máy | Tên trên Drive | Bytes | SHA-256 |
|---|---|---:|---|
| `u2_hoi_quy_cuc_tinh_v1_opspam.parquet` | [`u2_hoi_quy_cuc_tinh_Len_20261207_task31_v1opspam.parquet`](https://drive.google.com/file/d/1CY_NLXtbqMnRWseGQi04L8904jmdVLXs/view) | 35.159 | `2bed42d9f950e7000cf115edb8cccc254f62b434fb53cf1353bf1abe89f7db7d` |
| `u2_hoi_quy_cuc_tinh_v1_deception.parquet` | [`u2_hoi_quy_cuc_tinh_Len_20261207_task31_v1deception.parquet`](https://drive.google.com/file/d/1UrTNFaWjj36oZNWgFYyTUPOaDltdeIiF/view) | 60.122 | `f49cc65a7493950694777647590aa561947d3cdca08b7d9f3c8f69f22be3f244` |
| `u3_lm_style_v1_opspam.parquet` | [`u3_lm_style_Len_20261207_task31_v1opspam.parquet`](https://drive.google.com/file/d/10C8yRVHn5BTDI0TllrNPjLro1DYTMPn4/view) | 1.273.839 | `a3784fa2ac621b44a5dbe60f385dbdfb3c6755447270d032cf791b697d060344` |
| `u4_sem_style_v1_opspam.parquet` | [`u4_sem_style_Len_20261207_task31_v1opspam.parquet`](https://drive.google.com/file/d/1X2-HDfCGB0XZjeEoUZTFgzJFerxppp5E/view) | 49.997 | `19424b168ef77ba45cd639a126c464665aa096533ec64a497c6797f7bce65038` |
| `u4_sem_style_v1_deception.parquet` | [`u4_sem_style_Len_20261207_task31_v1deception.parquet`](https://drive.google.com/file/d/1Q1aPF_cEasiEK5EMMO-HC6Mpun7CgQGn/view) | 72.674 | `d2f2d6a1ba9f31ab1da2e9223290df0e5a8745b25d4fdfdba64e016c3bc10992` |
| `u5_aug_eda_v1_opspam.parquet` | [`u5_aug_eda_Len_20261207_task31_v1opspam.parquet`](https://drive.google.com/file/d/1BIYW8yI9jY2bo_rIbLUTVfEa4D674QbB/view) | 455.320 | `9df8ac64ef492fbcbc49dff7c41715a9a02e212c396a10bc0d0c24b19160fe79` |
| `u5_aug_bt_v1_opspam.parquet` | [`u5_aug_bt_Len_20261207_task31_v1opspam.parquet`](https://drive.google.com/file/d/1p2biOvSaHuB7nT67a7azVzkfOpn6-fV3/view) | 396.142 | `2fbfff9decf093e7e86945f46a504ee6c52082f824906ef5ed96bd07e462d5f3` |
