# Kế hoạch đổi dữ liệu Tầng 2 sang hai benchmark OpSpam và Deception (đo riêng) và làm lại từ task 02

Người lập: Lên. Ngày: 05/12/2026. Trạng thái: **bản nháp, cần Kiệt và cả nhóm đồng ý** trước khi làm, vì kế hoạch chạm vào task của mọi người và vào repo, Drive chung.

Tài liệu đi kèm:
- Chi tiết từng task: `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`, các khối **[Đổi dữ liệu T2 — chờ Kiệt duyệt]** dưới từng task.
- Quy định: `CONTRIBUTION.md`, mục "Quy tắc đổi bộ dữ liệu".
- Nhật ký: `08_QuanLyNhom/nhat_ky_thay_doi.md`, dòng 05/12/2026.
- Chưa đồng bộ: plan `KE_HOACH_DO_AN_DS317.md` và sheet phân công (Kiệt sửa khi duyệt).

## 0. Hai bộ dữ liệu: có giống nhau không

Cả hai bài báo (Mohawesh et al. 2021, arXiv 2112.14343; Mohawesh et al. 2024, IJCCE 5) đều dùng **cùng hai bộ**: OpSpam (Ott et al. 2011) và Deception (Li et al. 2014). Hai bộ **không giống nhau, nhưng Deception chứa trọn OpSpam**.

Theo Li et al. (2014, ACL), mục 3 và Bảng 2:
- Phần khách sạn lấy nguyên văn của Ott: "Hotel-Turker: We directly borrowed datasets from Ott…", "Hotel-Customer: We borrowed from Ott et al.'s dataset".

| | Giả do người trên MTurk viết | Giả do nhân viên viết | Thật (khách hàng) | Tổng |
|---|---|---|---|---|
| Khách sạn (tích cực / tiêu cực) | 400 / 400 (**= OpSpam**) | 140 / 140 | 400 / 400 (**= OpSpam**) | 1.880 |
| Nhà hàng | 200 / 0 | 120 / 0 | 200 / 200 | 720 |
| Bác sĩ | 200 / 0 | 32 / 0 | 200 / 0 | 432 |
| **Tổng** | | | | **3.032** |

Hệ quả:
- **Không gộp OpSpam với Deception để học**, và không train trên bộ này rồi chấm trên bộ kia: 1.600 dòng trùng sẽ gây rò rỉ giữa train và test.
- Cách dùng (giống Mohawesh et al. 2021, 2024): **hai benchmark đo riêng**, mỗi bộ có split, huấn luyện, chọn siêu tham số và số liệu riêng.
  - **OpSpam (1.600 dòng)**: benchmark khách sạn kinh điển, là benchmark chính (KPI Tầng 2 đặt trên bộ này).
  - **Deception (3.032 dòng)**: benchmark đa lĩnh vực (khách sạn 62%, nhà hàng, bác sĩ), có thêm giả do nhân viên viết. Phần khách sạn chứa trọn OpSpam, nên nó không độc lập với OpSpam.
  - Thêm một thí nghiệm hợp lệ nhờ Deception: train trên OpSpam, chấm trên phần nhà hàng và bác sĩ (chéo lĩnh vực như Li et al. 2014).
- **Cách lấy:**

  | Bộ | Cách lấy | Giấy phép | Trạng thái |
  |---|---|---|---|
  | OpSpam v1.4 | Công khai. Trang gốc 404, có bản lưu Internet Archive | CC BY-NC-SA 3.0 | **Đã tải**: `04_Data/raw/ott_opspam_v1.4/`, 1.600 file, SHA-256 `e3a61b37…24fa` |
  | Deception (Li et al. 2014) | **Chỉ cấp theo yêu cầu** ("Dataset available by request from the first author", Jiwei Li). Repo `alesiali/selective-decision-fake-review` cũng ghi là xin tác giả | Theo tác giả | Chưa có. Đã soạn email, Lên gửi |

  Bản Kaggle `deceptive-opinion.csv` (1.600 dòng, cột `deceptive, hotel, polarity, source, text`) **là OpSpam, không phải Deception**. Khớp 1.600/1.600 với bản gốc sau chuẩn hoá chữ–số; chỉ dùng để đối chiếu.

- **Đề xuất:** làm ngay với OpSpam. Gửi email xin Deception song song. Khi nhận được thì **thêm** làm benchmark thứ hai, không thay OpSpam. Hạn chót nhận: trước task 32, 33.
- Mức số liệu đã công bố (cách chia 80/20):

  | Bộ | Accuracy | F1 |
  |---|---|---|
  | OpSpam | 94–96% | 94–95% |
  | Deception | 92–93% | 90–91% |

  Task 22 (Khánh) đã có Macro-F1 0,889 trên OpSpam với TF-IDF + SVM. Mục tiêu F1 ≥ 80% đạt được ngay từ baseline.

## 1. Thiết kế dữ liệu mới

| Nguồn | Vai trò | Nhãn |
|---|---|---|
| **S1a = OpSpam** (benchmark chính) | Tầng 2 và lớp Người–Thật / Người–Giả của tập 3 lớp | Giả = MTurk; Thật = khách hàng |
| **S1b = Deception** (khi có, đo riêng) | Tầng 2, bảng số riêng và thí nghiệm chéo lĩnh vực | Giả = MTurk, nhân viên; Thật = khách hàng |
| **S2 = Salminen 2022** (giữ nguyên) | Tầng 1 (CG = AI, OR = Người) | Giữ nguyên |

### Bốn vấn đề thiết kế phải chốt trước task 10

1. **Lệch lĩnh vực trong tập 3 lớp (quan trọng nhất).**
   - Lớp AI (S2-CG) là review sản phẩm Amazon. Lớp Người–Thật và Người–Giả (OpSpam) là review khách sạn. Trên tập 3 lớp, Tầng 1 có thể tách AI với Người chỉ nhờ lĩnh vực (sản phẩm hay khách sạn), làm số end-to-end (KPI-01) đẹp giả tạo.
   - Phương án:
     - (a) Tầng 1 chỉ train trên S2 (OR so với CG, cùng lĩnh vực), và báo cáo thẳng giới hạn này ở phần đánh giá 3 lớp.
     - (b) Bổ sung một bộ review khách sạn do AI sinh đã công bố (ví dụ MAiDE-up, GPT-4) làm lớp AI cùng lĩnh vực.
   - Bạn muốn giữ Tầng 1 như cũ nên mặc định là (a). Kiệt cần chốt.
2. **OpSpam không có metadata.** Không có ngày, số sao, người viết hay sản phẩm, chỉ có văn bản, khách sạn, cực tính và fold.
   - Bỏ bản "văn bản + metadata" của Tầng 2.
   - E_HQ (đặc trưng hành vi) không làm được. E_Nhóm (cụm văn bản) vẫn làm được.
   - Star schema dùng các chiều lĩnh vực, khách sạn, cực tính, nguồn, nhãn.
3. **Dữ liệu nhỏ và cách chia.**
   - Đã kiểm trên file gốc: mỗi fold của Ott gồm trọn 4 khách sạn; mỗi khách sạn có đúng 20 review ở mỗi ô cực tính × lớp. Chia theo khách sạn thì nhãn luôn cân bằng. 4 cặp trùng đều nằm trong ô tiêu cực–thật của cùng khách sạn, nên sau khử trùng còn 1.596 dòng.
   - Phương án A (đúng plan): 70/15/15 = 14/3/3 khách sạn, val và test khoảng 240 dòng, CI95 rộng khoảng ±4 điểm.
   - Phương án B: 60/20/20 = 12/4/4 khách sạn, val và test mỗi tập đúng 1 fold Ott (320 dòng).
   - Bảng đối chiếu bài báo (5-fold theo `ott_fold`) chỉ chạy trong train + val, không đụng khách sạn của test.
   - **Kiệt chốt A hay B.**
4. **Phần S2 của split.** Đề xuất giữ nguyên `split` và `fold` của các dòng S2 theo `review_id`, để các task Tầng 1 chỉ dùng S2 (13, 24, 25, 35) không phải làm lại từ đầu.

## 2. Làm lại từng task

Bảng dưới là tóm tắt. Bước làm cụ thể của từng task nằm trong `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`.

Ký hiệu: **LL** = làm lại hoàn toàn; **S** = sửa một phần; **G** = giữ nguyên.

### Lên (task của bạn)

| ID | Việc | Mức | Làm gì |
|---|---|---|---|
| 2 | Tải nguồn thô | **LL** | NGUON.md mới: S1a = OpSpam, S1b = Deception khi có (thêm, không thay), S2 giữ nguyên. Ghi giấy phép CC BY-NC-SA, SHA-256. Gửi email xin Deception |
| 4 | Bài nguồn dữ liệu trong Plan.xlsx | S | Thay bài Hollenbeck bằng Ott 2011, Ott 2013, Li 2014 |
| 10 | Dựng bộ dữ liệu | **LL** | Đọc 1.600 file vào lược đồ hợp nhất (thêm cột `domain`, `polarity`, `entity`, `writer_type`). Khử trùng (4 văn bản trùng). Audit `s_leak` mới: độ dài, cực tính, khách sạn, dấu câu |
| 11 | Chia tập, khoá hash | **LL** | Nhóm theo khách sạn, phân tầng theo nhãn × cực tính (phương án A hoặc B ở mục 1). Giữ phần S2 cũ. Giữ thêm cột `ott_fold`. Lưu trữ `HASHES.json` cũ |
| 12 | Từ điển dữ liệu, EDA ≥ 8 hình | **LL** | Câu hỏi EDA mới: cực tính, độ dài, từ ngữ cảm xúc, theo khách sạn |
| 21 | CLDL 6 khía cạnh, AccTEMPO | **LL** | Bỏ các quy tắc gắn với S1 cũ (5 sao, ngày, VP). Confident learning trên OOF baseline mới |
| 29 | Gom cụm, ngoại lai | **LL** | Chạy lại trên S1 mới |
| 31 | Thử nhanh làm giàu | **LL** | Chỉ còn ứng viên dựa trên văn bản |
| 38 | H0–H3 | **LL** | Sau khi Kiệt chốt lại E1, E2 |
| 53 | Trang Làm giàu trên demo | S | Thay nguồn số liệu |

### Các thành viên khác (để Kiệt phân lại)

| ID | Người | Mức | Ghi chú |
|---|---|---|---|
| 3 | Kiệt | Tuỳ quyết định repo (mục 3) | |
| 9, 20 | Kiệt | S | Thuyết minh: đổi mô tả dữ liệu, bỏ VP và metadata S1 |
| 13 | Lâm | S | Harness giữ, chạy lại baseline Tầng 1 trên split mới |
| 14 | Khánh | **LL** | Baseline Tầng 2 trên OpSpam. Không còn bản metadata |
| 18 | Lâm | **LL** | Ngưỡng chấp nhận mới. KPI-02 và KPI-03 đặt lại theo số baseline mới |
| 19, 28 | Kiệt | S | Bỏ ứng viên dựa trên sản phẩm, hành vi người viết |
| 22, 23 | Khánh, Hải | **G phần lớn** | Bảng 6.2 và việc tái lập trên Ott dùng lại được (task 22 đã chạy Ott) |
| 24, 25, 35, 41 | Lâm, Hải | S | Tầng 1: lớp Người không còn S1 cũ, nên chạy lại trên split mới |
| 26 | Lâm | S | Pipeline v0 chạy lại |
| 27, 43 | Khánh | S | Star schema, KPI, BI theo các chiều mới |
| 30, 36, 37 | Kiệt | **LL** | E_Nhóm làm lại. E_HQ bỏ hoặc thay bằng hồi quy cực tính. Chốt lại E1, E2 |
| 32, 33, 39, 40 | Khánh, Hải | S | Chạy lại trên S1 mới. Thêm bảng 5-fold so với bài báo |
| 42, 52 | Lâm | S | Demo đổi dữ liệu mẫu |
| 46, 47 | Khánh, Lâm | S | Giám sát: bỏ PSI theo thời gian (không có ngày). Giá trị nghiệp vụ tính lại theo tỷ lệ giả giả định |
| 34 | Hải | S | Khung Hướng 2 giữ, chạy lại trên S1 mới |
| 44, 45, 49, 51, 52, 54, 55 | Kiệt, cả nhóm, Lâm | S | Đổi bảng tách lỗi sang cực tính, khách sạn, độ dài. Test là split mới. Không trộn số S1 cũ với mới |

## 3. Repo và Drive: tạo mới hay dọn trong repo cũ

| | Tạo repo và Drive mới | Dọn trong repo cũ |
|---|---|---|
| Cách làm | Kiệt tạo repo mới, mời lại cả nhóm. Drive mới | Gắn tag `v0-s1-hollenbeck` ở main hiện tại. Mở nhánh dọn dẹp: xoá kết quả, notebook, file processed gắn với S1. Giữ `src/` dùng chung, harness, configs |
| Ưu | Sạch tuyệt đối | Giữ lịch sử, các PR cũ và quy trình review của Kiệt. Không mất code dùng chung (harness, AccTEMPO, pipeline) |
| Nhược | Mất lịch sử PR, phải cài lại quyền và CI. Code dùng chung phải chép tay | Lịch sử còn dấu vết bản cũ (đã gắn tag) |

- Repo `DetsuGod/ds317-nhom4` là repo chung, chỉ Kiệt merge. **Việc tạo hoặc xoá repo và Drive phải do Kiệt quyết và thực hiện.**
- **Đề xuất:** dọn trong repo cũ. Tự động hoá được bằng một PR "dọn S1 cũ".

## 4. Thứ tự thực hiện

1. Kiệt duyệt kế hoạch này, bốn vấn đề thiết kế ở mục 1 và quy định đổi bộ dữ liệu. Lên gửi email xin Deception.
2. Kiệt gắn tag `v0-s1-hollenbeck` (nếu dọn trong repo cũ), sửa plan và sheet phân công.
3. Task 2 → 10 → 11 → 12 (Lên). Đây là mốc chặn: mọi task khác cần split mới. Sau khi khoá split mới thì không đổi bộ dữ liệu nữa. Deception đến sau thì thêm làm benchmark riêng (split riêng, không chạm split OpSpam), miễn là trước task 32, 33.
4. Song song sau khi có split: 13, 14, 18, 21, 24, 29.
5. Tiếp theo theo plan cũ: 30 → 36 → 31 → 37, 38 …
