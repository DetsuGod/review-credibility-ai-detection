# NGUON.md — Nguồn dữ liệu thô (Task 2)

Người tải: Lên. Ngày tải: 03/12/2026. File thô **không commit** (`.gitignore` chặn `04_Data/raw/`), chỉ để trên Drive `DS317_Nhom4/04_Data/raw/`. Số liệu bên dưới lấy từ `03_SourceCode/notebooks/00_kiem_tra_du_lieu_tho.ipynb`.

> **Thay đổi so với Thuyết minh:** S1 cũ (Kaggle `lievgarcia/amazon-reviews`, `amazon_reviews.txt`) bị **thay** vì không có giấy phép (Kaggle ghi `unknown`, không tìm thấy nguồn nào khác khai báo) và không rõ nguồn gốc nhãn. S1 mới là bộ của He, Hollenbeck, Proserpio et al. (MIT). Xem mục "S1 cũ" cuối file và `08_QuanLyNhom/nhat_ky_thay_doi.md`. Cần Kiệt và cô chấp thuận.

> **[Đổi dữ liệu T2 — chờ Kiệt duyệt] 05/12/2026:** benchmark Tầng 2 đổi từ S1 Hollenbeck sang **S1a = OpSpam v1.4** (benchmark chính), thêm **S1b = Deception** (Li et al. 2014) khi tác giả gửi; hai bộ đo riêng, không gộp để huấn luyện. Mục S1 Hollenbeck bên dưới giữ lại làm hồ sơ (`data_version = v0_s1_hollenbeck`), file thô chưa xoá; dọn hay chuyển thư mục do Kiệt quyết (task 3). Xem `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`.

## S1a — OpSpam v1.4 (Ott et al. 2011, 2013)

| Mục | Nội dung |
|---|---|
| Tên | Deceptive Opinion Spam Corpus v1.4 |
| Link | Trang tác giả `myleott.com/op-spam.html` đã 404; tải `op_spam_v1.4.zip` từ bản lưu Internet Archive của trang đó (Lên, 05/12/2026). Lưu tại `04_Data/raw/ott_opspam_v1.4/` (zip + thư mục giải nén) |
| Giấy phép | **CC BY-NC-SA 3.0** (file `LICENSE` trong zip) — dùng phi thương mại, phải trích dẫn, bản phái sinh cùng giấy phép |
| Đối chiếu | Bản Kaggle `deceptive-opinion.csv` khớp 1.600/1.600 dòng sau chuẩn hoá chữ–số; chỉ dùng đối chiếu, không làm nguồn chính |
| Quy mô (đếm bằng code) | 1.600 review (mỗi file `.txt` một review) = 2 cực tính × 2 nhãn × 400; 20 khách sạn Chicago, mỗi khách sạn đúng 20 review ở mỗi ô cực tính × nhãn; 5 fold của Ott, mỗi fold đúng 4 khách sạn trọn vẹn |
| Trùng lặp | 4 văn bản trùng chính xác, đều ở ô tiêu cực–thật, cùng khách sạn (monaco 17/20, affinia 14/19, omni 10/13, omni 5/9) → còn 1.596 dòng sau khi bỏ (task 10 làm) |
| Độ dài (từ, trung vị) | tiêu cực: Giả 160, Thật 157; tích cực: Giả 103, Thật 107,5 — độ dài lệch theo cực tính, gần như không lệch theo nhãn |
| Trích dẫn | Ott, M., Choi, Y., Cardie, C., & Hancock, J. T. (2011). Finding deceptive opinion spam by any stretch of the imagination. *ACL-HLT*, 309–319. — Ott, M., Cardie, C., & Hancock, J. T. (2013). Negative deceptive opinion spam. *NAACL-HLT*, 497–501. |

### Nguồn gốc nhãn

- **Giả (deceptive):** review do người trên Amazon Mechanical Turk viết theo yêu cầu, đóng vai nhân viên marketing của khách sạn (tích cực) hoặc đối thủ (tiêu cực).
- **Thật (truthful):** tích cực = review 5 sao trên TripAdvisor (Ott 2011); tiêu cực = review 1–2 sao từ Expedia, Hotels.com, Orbitz, Priceline, TripAdvisor, Yelp (Ott 2013).
- Nhãn gán theo cách thu thập, ở **mức từng review**, đúng bài toán Thật/Giả; không có cột metadata nào suy ra nhãn (chỉ có văn bản, khách sạn, cực tính, fold) nên không có rủi ro rò nhãn kiểu VP của S1 cũ.
- **Giới hạn:** dữ liệu dàn dựng (Giả viết theo đơn đặt hàng, không phải review giả ngoài thực tế); chỉ khách sạn Chicago; tỷ lệ 50/50 khác thực tế; lệch lĩnh vực với S2 (sản phẩm Amazon) nên đánh giá 3 lớp có nguy cơ lối tắt theo lĩnh vực.

## S1b — Deception (Li et al. 2014)

| Mục | Nội dung |
|---|---|
| Tên | Deception dataset (Li, Ott, Cardie, Hovy 2014), gồm khách sạn, nhà hàng, bác sĩ |
| Nguồn | Deception Archive, trang `https://deception-archive.net/datasets/li-2014`, nút "Download standardized CSV (2,836 rows)" (Lên tải, 06/12/2026). Tên gốc `lol-bulk-li-2014.csv`, đổi tên thành `04_Data/raw/li2014_deception/li2014_deception.csv`. Archive là kho chuẩn hoá các bộ dữ liệu lừa dối từ một tổng quan hệ thống, giữ nguyên văn bản và nhãn gốc, thêm metadata chung (các cột hằng số) |
| SHA-256 | `92dc9b5271eac4cbe76a0470650e7bb88ca515285bfc4364720e2bd6ccd7f960` |
| Giấy phép | Archive ghi "publicly available", không nêu giấy phép riêng (bài gốc ghi cấp theo yêu cầu tác giả); phần OpSpam bên trong theo CC BY-NC-SA 3.0. Chỉ dùng học thuật, phải trích dẫn |
| Cột | `dataset_id, participant_id, text, original_label, standardized_label` + 9 cột mô tả hằng số cho cả bộ (ngôn ngữ, thiết kế, loại lừa dối…). **Không có cột lĩnh vực, không có cột nguồn người viết** |
| Quy mô (đếm bằng code) | 2.836 review: Giả 1.636, Thật 1.200 |
| Phần trùng OpSpam | Khớp đủ **1.600/1.600** review OpSpam v1.4 (so sau chuẩn hoá chữ–số), gồm cả hai cực tính, 400 mỗi ô. Còn 1.236 review không thuộc OpSpam: khách sạn do nhân viên viết, nhà hàng, bác sĩ |
| Đối chiếu bài gốc | Li 2014: khách sạn 800 turker + 280 nhân viên + 800 khách; nhà hàng 200 + 120 + 200; bác sĩ 200 + 32 + 200 → 1.632 Giả, 1.200 Thật (2.832). File có thêm 4 Giả. Bài Mohawesh ghi 3.032, Bảng 2 cộng ra 3.118: không khớp cả bài gốc |
| Trùng lặp | 4 văn bản trùng, chính là 4 dòng trùng của OpSpam |
| Độ dài (từ, trung vị) | Giả 108, Thật 116,5 |
| Trích dẫn | Li, J., Ott, M., Cardie, C., & Hovy, E. (2014). Towards a general rule for identifying deceptive opinion spam. *ACL*, 1566–1576. |

- Theo kế hoạch đổi dữ liệu: đo riêng, không gộp với OpSpam để học, không train trên bộ này rồi chấm trên OpSpam (1.600 dòng trùng). Thí nghiệm chéo lĩnh vực hợp lệ: train OpSpam, chấm trên 1.236 dòng không thuộc OpSpam.
### Gán lại lĩnh vực, cực tính, người viết

`participant_id` giữ đúng thứ tự gốc: các khối liền nhau, nhãn đổi đúng ở ranh giới khối. Gán theo khối, đối chiếu mô tả mục 3 và Table 2 của Li 2014; từ khoá và khớp OpSpam chỉ để xác nhận. Code: `src.data.raw.LI2014_BLOCKS`, `load_li2014`.

| participant_id | Số dòng | Lĩnh vực | Cực tính | Nhãn | Người viết | Xác nhận |
|---|---|---|---|---|---|---|
| 1–140 | 140 | khách sạn | tích cực | Giả | nhân viên | Bài: 140 tích cực của khách sạn mình; từ tích cực/tiêu cực TB 1,48/0,15 |
| 141–540 | 400 | khách sạn | tích cực | Giả | turker | Khớp OpSpam 400/400 |
| 541–940 | 400 | khách sạn | tích cực | Thật | khách | Khớp OpSpam 400/400 |
| 941–1080 | 140 | khách sạn | tiêu cực | Giả | nhân viên | Bài: 140 tiêu cực về đối thủ; từ tích cực/tiêu cực 0,29/0,62 |
| 1081–1480 | 400 | khách sạn | tiêu cực | Giả | turker | Khớp OpSpam 400/400 |
| 1481–1880 | 400 | khách sạn | tiêu cực | Thật | khách | Khớp OpSpam 400/400 |
| 1881–2080 | 200 | bác sĩ | tích cực | Thật | khách | 96% có từ khoá y khoa |
| 2081–2436 | 356 | bác sĩ | tích cực | Giả | turker hoặc nhân viên | 98% từ khoá y khoa |
| 2437–2636 | 200 | nhà hàng | tích cực | Thật | khách | 91% từ khoá nhà hàng |
| 2637–2836 | 200 | nhà hàng | tích cực | Giả | turker hoặc nhân viên | 94% từ khoá nhà hàng |

- Không tách được turker/nhân viên ở hai khối Giả cuối: bài ghi bác sĩ 200 + 32 = 232 nhưng file có 356; nhà hàng 200 + 120 = 320 nhưng file có 200. Số 356 và 200 khớp Bảng 2 của Mohawesh, tức hai bài báo dùng đúng bản này.
- 280 review nhân viên khách sạn **không thuộc 20 khách sạn Chicago** của OpSpam (có review về Miami, NYC; bài ghi 14 khách sạn) và không có tên khách sạn.
- Bài Li ghi nhà hàng có 200 review Thật tiêu cực; file không có.

## S1 (v0, không dùng cho Tầng 2 nữa) — Amazon fake reviews (He, Hollenbeck, Proserpio et al.)

| Mục | Nội dung |
|---|---|
| Tên | fake-reviews-data — "Large set of Amazon reviews labeled fake or real", bản cập nhật 03/2026 |
| Link | https://github.com/bretthollenbeck/fake-reviews-data (commit `f4416ab`, 15/03/2026) |
| Tải trực tiếp | https://bretthollenbeckcom.wordpress.com/wp-content/uploads/2026/03/public_reviews_dataset_cleaned.csv_.zip (lưu thành `hollenbeck_public_reviews_dataset_cleaned.csv.zip`; đã xoá thư mục `__MACOSX` sau khi giải nén) |
| Giấy phép | **MIT** (file `LICENSE` trong repo) — được dùng, sửa, công bố; phải giữ thông báo bản quyền và trích dẫn |
| Quy mô (đếm bằng code) | 381.734 review × 23 cột; 3.389 sản phẩm (asin); 334.342 người viết; 2000-06-12 → 2021-01-19; không trùng review_id; 9.329 review_text trùng chính xác |
| Cột chính | asin, review_id, reviewer_id, review_title, review_text, review_rating, review_date, product_title, number_of_helpful, number_of_photos, fake_review_campaign_start_date, fake_review_product, reviewer_classified_fake/honest, reviewer_labeled_fake/honest, review_is_removed_by_amazon (+ các cột URL) |
| Trích dẫn | He, S., Hollenbeck, B., Overgoor, G., Proserpio, D., & Tosyali, A. (2022). Detecting fake-review buyers using network structure: Direct evidence from Amazon. *PNAS*, 119(47). https://doi.org/10.1073/pnas.2211932119 — He, S., Hollenbeck, B., & Proserpio, D. (2022). The market for fake reviews. *Marketing Science*, 41(5), 896–921. https://doi.org/10.1287/mksc.2022.1353 |

### Nguồn gốc nhãn và cách nhóm dựng nhãn

Bộ dữ liệu **không có cột nhãn Thật/Giả cho từng review**. Tác giả theo dõi các nhóm Facebook nơi người bán thuê người mua sản phẩm và viết review 5 sao (10/2019–06/2020); `fake_review_campaign_start_date` là ngày đầu tiên thấy sản phẩm được rao thuê — đây là **bằng chứng trực tiếp ở mức sản phẩm**. Các cột `fake_review_product`, `reviewer_classified_*`, `reviewer_labeled_*` là kết quả **mô hình phân loại** của tác giả (He et al. 2022b; Feldman et al. 2025) → nhóm **không dùng** làm nhãn hay đặc trưng (học theo chúng là bắt chước mô hình khác, không phải phát hiện review giả).

Luật **đã chốt ở task 10** (03/12/2026, `strict_real: false` trong `03_SourceCode/configs/data.yaml`; hàm `src.data.raw.s1_direct_label`). Số đếm dưới đây là trên file thô, trước khi khử trùng:

| Nhãn | Luật | Số review | Số sản phẩm |
|---|---|---|---|
| Giả | Sản phẩm có ngày bắt đầu chiến dịch; review đăng từ ngày đó trở đi; 5 sao | 36.093 | 1.302 |
| Thật | Sản phẩm không bị bắt gặp thuê review; 5 sao; đăng trong khoảng 24/08/2019–23/11/2020 (cùng khoảng với lớp Giả) | 13.728 | 1.435 |
| Bỏ | Còn lại | 331.913 | — |

Giới hạn 5 sao ở **cả hai lớp** để số sao không thành lối tắt; giới hạn khoảng ngày để năm đăng không thành lối tắt. Không sản phẩm nào có mặt ở cả hai lớp.

Sau khử trùng (task 10, `06_Results/b3_eda/build_summary.json`): Giả **35.914** review / 1.300 sản phẩm; Thật **13.051** review / 1.401 sản phẩm. Phần bị bỏ chủ yếu là review rất ngắn trùng văn bản mà khác nhãn ("good", "great product"…), xem `log_conflict.csv`.

### Rủi ro đã thấy (task 2) và cách xử lý (task 10)

1. **Nhãn nhiễu:** nhãn Giả ở mức sản phẩm, không phải mọi review 5 sao sau ngày bắt đầu đều là review thuê. Đối chiếu: 37,0% lớp Giả bị Amazon xoá về sau, so với 2,9% lớp Thật — cùng chiều với nhãn nhưng còn nhiều review "Giả" không bị xoá.
2. **Lớp Thật chưa sạch hẳn:** 33,3% review lớp Thật thuộc sản phẩm mà mô hình của tác giả xếp là có mua review giả (`fake_review_product = True`). Tuỳ chọn chặt hơn: loại các sản phẩm này khỏi lớp Thật (chỉ dùng cột này để **loại bớt**, không để gán nhãn). **Đã quyết ở task 10: không áp dụng.** Bản chặt làm lớp Thật còn 8.563 review (mất 34%) và làm lối tắt Tầng 2 nặng hơn (AUC quý đăng 0,70 → 0,77; độ dài 0,64 → 0,70). Kết quả bản chặt lưu ở `06_Results/b3_eda/bien_the_strict_real/` để đối chiếu.
3. **Lệch theo thời gian:** trong khoảng ngày chung, phân bố theo quý vẫn khác (Thật dồn 2019Q3–Q4, Giả dồn 2020Q2). `s_leak`: quý đăng đoán Thật/Giả với AUC **0,70** → Tầng 2 bản metadata không được dùng ngày thô.
4. **Mất cân bằng:** Giả 72% / Thật 28%; độ dài trung bình Giả 57 từ vs Thật 43 từ. `s_leak`: độ dài (log số từ) AUC **0,64** với Thật/Giả.
5. **Không có Verified Purchase và danh mục sản phẩm** như S1 cũ → bản "văn bản + metadata" của Tầng 2 dùng các cột còn lại (số helpful, số ảnh, tiêu đề…); không dùng `review_is_removed_by_amazon` làm đặc trưng (hậu nghiệm, và không đo được sau 15/06/2020).
6. **Phân bố số sao bất thường:** ở sản phẩm không có chiến dịch, 5 sao chỉ có 15.185 review trong khi 4 sao là 78.485 (bất thường so với Amazon thông thường). Chưa rõ do cách tác giả lấy mẫu hay do mã hoá; vẫn còn mở. Luật nhãn đã giới hạn cả hai lớp ở 5 sao nên không ảnh hưởng trực tiếp tới nhãn, nhưng cần nêu trong phần giới hạn của báo cáo.

### Rủi ro mới phát hiện ở task 10 (bảng `06_Results/b3_eda/s_leak.csv`)

7. **Hai khoảng trắng liên tiếp (S1):** 87,8% review lớp Thật có, so với 56,3% lớp Giả → AUC **0,66** khi đoán Thật/Giả. Nhiều khả năng là dấu vết định dạng (cách gõ/cách lưu theo thời kỳ), không phải nội dung → phải chuẩn hoá khoảng trắng trước khi đưa văn bản vào mô hình Tầng 2.
8. **Dấu câu cuối (S2-CG):** chỉ 35,0% review AI kết thúc bằng `.`, `!`, `?`, so với 82,4% review Người → AUC **0,74** khi đoán AI/Người. Nhiều khả năng do GPT-2 bị cắt giữa câu khi sinh → Bước 4 cần kiểm xem mô hình Tầng 1 có học theo dấu hiệu này không (vd. đánh giá lại trên văn bản đã bỏ câu cuối dở dang).
9. **Cột chỉ một nguồn có:** tiêu đề, số helpful/ảnh, ngày đăng (chỉ S1) và danh mục (chỉ S2) đoán được nguồn với AUC 0,97–1,0, và đoán AI/Người với AUC khoảng 0,85 → **Tầng 1 chỉ dùng văn bản.** Nháy cong (19,5% ở S1, 0% ở S2) có AUC 0,60 khi đoán nguồn, nên cũng cần chuẩn hoá về nháy thẳng.

## S2 — Salminen et al. (2022), Fake Reviews Dataset

| Mục | Nội dung |
|---|---|
| Tên | Fake Reviews Dataset (OSF `tyue9`) |
| Link | https://osf.io/tyue9/ ; tải trực tiếp https://osf.io/download/3vds7/ |
| Giấy phép | CC-BY 4.0 (theo OSF) — được dùng cho nghiên cứu học thuật, phải trích dẫn |
| Mô tả nguồn | OR = review gốc do người viết (lấy từ Amazon Review Data); CG = review giả do GPT-2 sinh |
| Quy mô (đếm bằng code) | 40.432 dòng × 4 cột (category, rating, label, text_); 20.216 CG / 20.216 OR; 10 danh mục, cân bằng CG/OR trong từng danh mục; 20 text_ trùng chính xác |
| Trích dẫn | Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). Creating and detecting fake reviews of online products. *Journal of Retailing and Consumer Services*, 64, 102771. https://doi.org/10.1016/j.jretconser.2021.102771 |
| Ghi chú | Bảng nguồn của nhóm có nhắc Ott et al. (2011). Theo plan mục 3.1 chỉ dùng **2 nguồn S1, S2**; Ott et al. chỉ trích dẫn ở phần công trình liên quan, không ghép dữ liệu. |

## SHA-256

| File | Bytes | SHA-256 |
|---|---|---|
| `public_reviews_dataset_cleaned.csv` (S1) | 279.920.660 | `b8f332513a5573b54a545b3fce4a32f79eba8bac321799de46cde91b6f7d3b11` |
| `hollenbeck_public_reviews_dataset_cleaned.csv.zip` (S1, file tải về) | 64.369.322 | `d8021fa8adb8664324eee2645d14a740e182ec778ef2be423f804a5fa4c5e7a8` |
| `ott_opspam_v1.4/op_spam_v1.4.zip` (S1a OpSpam) | 1.172.634 | `e3a61b3709ccaca842aeec7f525e273988cf3b1bab35151712cf89759a6724fa` |
| `fake reviews dataset.csv` (S2) | 15.324.616 | `ea03422988824bc917b5f7217e3867e27b597c647d5261adfae73cd7a85e1e1a` (khớp SHA-256 OSF công bố) |

## Bản lưu trên Drive và đối chiếu tên

Thư mục Drive: `DoAnFinal/04_Data/raw/` — https://drive.google.com/drive/folders/1gwR6eAPMnEuy-hFO_0HkG4Gx9XOghj1n (tải lên 03/12/2026, Lên, task 2, v1). Trên Drive file được đổi tên theo quy định (người tạo, ngày, task, phiên bản); **trên máy phải giữ tên gốc** vì `src.data.raw.RAW_FILES` đọc theo tên gốc. Tải từ Drive về thì đổi lại tên gốc rồi đặt vào `04_Data/raw/`, sau đó kiểm SHA-256 theo bảng trên.

| Tên trên Drive | Tên trên máy (`04_Data/raw/`) | Bytes |
|---|---|---|
| `S1_hollenbeck_public_reviews_dataset_cleaned_Len_20261203_task02_v1.csv` | `public_reviews_dataset_cleaned.csv` | 279.920.660 |
| `S1a_ott_opspam_v1.4_Len_20261205_task02_v1.zip` (tải lên 05/12/2026; https://drive.google.com/file/d/1fsi-1190bqXX06SRME8BaTXhZr4lMwrT/view) | `ott_opspam_v1.4/op_spam_v1.4.zip` (giải nén tại chỗ thành `ott_opspam_v1.4/op_spam_v1.4/`) | 1.172.634 |
| `S1b_li2014_deception_Len_20261206_task02_v1.csv` (tải lên 06/12/2026; https://drive.google.com/file/d/1VAxoY4q_qUB4O5c7STbsU3WWSZw5MxS1/view) | `li2014_deception/li2014_deception.csv` | 2.446.270 |
| `S2_salminen2022_fake_reviews_dataset_Len_20261203_task02_v1.csv` | `fake reviews dataset.csv` | 15.324.616 |
| `NGUON_Len_20261203_task02_v1.md` | `NGUON.md` (bản trên Drive là bản lúc tải lên; bản mới nhất ở repo) | — |

## S1 cũ (không dùng nữa)

Kaggle `lievgarcia/amazon-reviews`, `amazon_reviews.txt` (21.000 dòng; SHA-256 `b07dea603f3f7e8fa9ae39e3405ef4dbd28e90912920a9b8177baf88e24522c1`). Lý do bỏ: (1) giấy phép không xác định — Kaggle ghi `licenses: unknown`, mô tả trống; repo GitHub từng chứa file (aayush210789/Deception-Detection-on-Amazon-reviews, được arXiv 2009.09102 trỏ tới) đã 404; không tìm thấy nguồn nào xác nhận CC0 (dòng "CC0" trong bảng nguồn cũ không có căn cứ); (2) không rõ nhãn được tạo thế nào, và nhãn tương quan mạnh với VERIFIED_PURCHASE (chỉ dùng VP đoán nhãn đạt AUC 0,783) — dấu hiệu rò nhãn.
