# KHUNG THUYẾT MINH ĐỀ TÀI ĐỒ ÁN DS317 — NHÓM 4 (13 MỤC)

> **Task 9** (`CHI_TIET_CONG_VIEC_THEO_ID.md`, Tuần T0 — **cập nhật 06/12/2026 theo `v1_opspam` & `v1_deception` và `TaiLieu/DS317_Huong_dan_viet_De_xuat_de_tai.pdf`**) — Bản khung chuẩn bị cho **Task 20 (Thuyết minh v1)** và **Thực hành Lab 3** (`ThucHanh/Lab3_ThuyetMinh/`).
> **Căn cứ biểu mẫu (khớp đồng bộ cả 3 file hướng dẫn chính thức của GVHD):**
> 1. **`TaiLieu/DS317_Huong_dan_viet_De_xuat_de_tai.pdf`**: chuẩn hóa Phần A (Tên đề tài tiếng Việt ≤ 25 từ + tiếng Anh), Bảng kiểm kê 7 tiêu chí (Mục 5), 6 yếu tố bối cảnh + câu phát biểu nhu cầu đúng khuôn (Mục 2), bảng phát biểu bài toán 9 thành phần (Mục 3), bảng thẩm định tính khả thi 4 nhóm + kiểm chứng nhanh baseline (Mục 10–12); độ dài Thuyết minh chuẩn 5–8 trang không tính phụ lục.
> 2. **`TaiLieu/DS317_Yeu_cau_noi_dung_do_an.pdf`**: đảm bảo Thuyết minh cam kết đủ **8 bước pipeline bắt buộc** (`[BT1]` CLDL 6 khía cạnh + AccTEMPO, `[BT2]` phân loại phương thức học + khung 5 tiêu chí + giám sát `PSI > 0,25`, `[BT3]` gom cụm/ngoại lai 4 góc đánh giá + làm giàu `Raw` vs `Raw+Enriched`) và yêu cầu **Loại Nâng cao — Hướng 1** (dự phòng Hướng 2).
> 3. **`TaiLieu/DS317_Huong_dan_DO_AN_MON_HOC.pdf`**: đảm bảo tính nhất quán xuyên suốt từ Thuyết minh → Báo cáo 7 chương (30–50 trang, DOCX+PDF) → Slides → Demo (50% điểm A4, bắt buộc chạy mô hình thật, độ đo khớp 100% báo cáo, ≤ 3 phút/lượt + video dự phòng) → Phụ lục Nhật ký thực nghiệm, Nhật ký thay đổi & Khai báo công cụ AI.
> - **4 nội dung bổ sung bắt buộc:** (1) Định nghĩa bài toán kèm tham số & hàm toán học (ngữ cảnh ứng dụng, input, output); (2) Quy trình nghiệp vụ được ứng dụng; (3) Khoảng trống kỹ thuật & ứng dụng sau khảo sát SOTA; (4) Mục tiêu phương pháp đề xuất.
> - **Quy tắc bất biến:** Mọi quy tắc minh bạch, tái lập và liêm chính học thuật (`seed = 317`, 5 seed `2026–2030`, mọi số liệu tự tính từ notebook đính kèm & `06_Results/nhat_ky_thuc_nghiem.csv`, khóa hash `HASHES.json`, không mở `test.parquet`, không trộn số `v0` với `v1`, khai báo công cụ AI trong `08_QuanLyNhom/khai_bao_cong_cu_AI.md`) vẫn áp dụng đầy đủ.

---

## Thông tin chung & Chốt ngày báo cáo *(Phần A theo `DS317_Huong_dan_viet_De_xuat_de_tai.pdf` tr. 13)*

- **Tên đề tài (tiếng Việt, ≤ 25 từ):** Phát hiện đánh giá giả và do AI tạo sinh theo kiến trúc hai tầng kèm làm giàu dữ liệu có kiểm chứng.
- **Tên đề tài (tiếng Anh):** Two-Tier Detection of Human Fake and AI-Generated Reviews with Verified Data Enrichment.
- **Loại đồ án:** Nâng cao — Hướng 1 (làm giàu dữ liệu có chứng minh lợi ích), dự phòng Hướng 2.
- **Nhóm thực hiện:** Nhóm 4 — DS317 (Kiệt – Nhóm trưởng, Lên, Khánh, Hải, Lâm).
- **Hạn hoàn thiện nội dung cho Thuyết minh v1 (Task 20):** Cuối Tuần T1 (`13/12/2026`).
- **Ngày báo cáo chính thức:** **Tuần T8 (`25–31/01/2027`, theo lịch 8 tuần chuẩn của Plan §14; giữ nguyên các mốc `T6–T8` và sẽ cập nhật lại nếu lịch thi/báo cáo chính thức của lớp thay đổi).**
  - *Quy tắc dời lịch (`KE_HOACH_DO_AN_DS317.md` §14):* Nếu ngày báo cáo chính thức khác Tuần T8, dời các mốc `T6–T8` tương ứng và thông báo cả nhóm; **không dời mốc `T5`** (mốc đóng băng `PRE_REGISTRATION.md` trước khi đọc `test`).

---

## Mục 1. Thông tin đề tài, thành viên và phân công vai trò
- **Người viết:** Kiệt (nhóm trưởng)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nguồn dữ liệu:** `08_QuanLyNhom/PhanCong/PhanCong_DS317_Nhom4.xlsx`, `KE_HOACH_DO_AN_DS317.md` §5.
- **Nội dung cần điền:** Tên đề tài, mã lớp, danh sách 5 thành viên (Kiệt, Lên, Khánh, Hải, Lâm), vai trò chính và nguyên tắc quản trị nhóm/git/liêm chính khoa học.

---

## Mục 2. Bối cảnh doanh nghiệp & Nhu cầu nghiệp vụ *(Đã điền sẵn từ Plan §2.1)*
- **Người viết:** Kiệt
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã điền sẵn bản nháp chuẩn*

| Yếu tố | Nội dung |
|---|---|
| **Doanh nghiệp** | Nền tảng đánh giá trực tuyến / sàn thương mại điện tử và dịch vụ. Bối cảnh **giả định**, sử dụng review sản phẩm Amazon (`S2`) cho Tầng 1 và review khách sạn (`S1a = OpSpam`, benchmark chính) cùng đa lĩnh vực khách sạn/nhà hàng/bác sĩ (`S1b = Deception`, đo riêng) cho Tầng 2. |
| **Chủ thể ra quyết định** | Bộ phận kiểm duyệt nội dung (Trust & Safety), gồm kiểm duyệt viên và trưởng bộ phận. |
| **Quyết định cần hỗ trợ** | Với mỗi review mới gửi lên: **Đăng**, **Đưa vào hàng đợi kiểm duyệt**, hay **Chặn / gắn nhãn**. Xử lý theo lô hằng ngày. |
| **Hiện trạng (baseline nghiệp vụ)** | Quy tắc cứng thuần văn bản (vd. ngưỡng độ dài / mật độ từ cảm xúc, do dữ liệu S1 chuẩn không có cờ `VP` hay metadata tài khoản) cộng kiểm duyệt thủ công ngẫu nhiên. Đây là mốc mô hình phải vượt. |
| **Chi phí của việc làm sai** | **FN:** review giả hoặc review AI được đăng, làm người mua bị lừa và sàn mất uy tín. **FP:** khách thật bị tố oan, dẫn đến khiếu nại và mất khách. Hai loại đều nghiêm trọng, nên dùng **Macro-F1 kèm trần tỷ lệ tố oan**. |
| **KPI nghiệp vụ** | Tỷ lệ review giả lọt lưới, tỷ lệ tố oan, kích thước hàng đợi so với năng lực kiểm duyệt. |

- **Câu phát biểu nhu cầu:** *"Bộ phận kiểm duyệt nội dung cần phát hiện, ngay khi review được gửi lên, review nào do AI sinh và review nào do người viết giả, để đưa đúng các review đó vào hàng đợi kiểm duyệt hằng ngày, nhằm giảm tỷ lệ review giả được đăng mà không làm tăng tỷ lệ tố oan khách thật."*

---

## Mục 3. Định nghĩa bài toán Khai phá dữ liệu — Cấu trúc 9 thành phần, Tham số & Hàm toán học $f(x)$ *(Theo `DS317_Huong_dan_viet_De_xuat_de_tai.pdf` tr. 8 & Plan §2.2–2.3)*
- **Người viết:** Kiệt
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã điền sẵn bản nháp chuẩn*

### 3.1 Phát biểu bài toán theo cấu trúc 9 thành phần chuẩn (Ngữ cảnh ứng dụng, Input, Output)
| Thành phần | Nội dung |
|---|---|
| **Nhóm bài toán** | Phân loại có giám sát, **phân cấp**: 2 bài toán nhị phân ghép thành 3 lớp. Bổ trợ: gom cụm và phát hiện ngoại lai (không giám sát), hồi quy cực tính OOF (để làm giàu Bước 5). |
| **Đơn vị phân tích** | 1 review đơn lẻ, tương ứng 1 dòng của bảng dữ liệu hợp nhất (`review_id`). |
| **Cho trước (Ngữ cảnh ứng dụng)** | Tập review tiếng Anh gửi lên nền tảng thương mại điện tử / dịch vụ tại thời điểm tiếp nhận kiểm duyệt theo lô hằng ngày; hệ thống chỉ sử dụng nội dung văn bản đã chuẩn hóa khoảng trắng (`preprocess()`), không có dữ liệu tương lai hay metadata tài khoản. |
| **Cần tìm** | Xác định mỗi review là **do AI sinh**, **do người viết giả**, hay **do người viết thật**, và ánh xạ sang hành động kiểm duyệt (**Đăng / Hàng đợi / Chặn**). |
| **Biến mục tiêu** | `y_t1` ∈ {AI, Người}; `y_t2` ∈ {Thật, Giả} (chỉ có nghĩa khi `y_t1` = Người); `y_3lop` ∈ {`Human_Authentic`, `Human_Fake`, `AI_Generated`}. |
| **Đầu vào (Input)** | Tầng 1: **chỉ văn bản** (`text` đã chuẩn hóa khoảng trắng qua `preprocess()`, huấn luyện trên S2). Tầng 2: **chỉ văn bản** (`text` đã chuẩn hóa — bỏ bản văn bản + metadata vì OpSpam/Deception không có `VP`, `rating`, `product_id`, ngày đăng; `polarity` chỉ dùng phân tầng & tách lỗi, không làm đặc trưng) + các đặc trưng làm giàu thuần văn bản đã qua cổng `G1–G4`. |
| **Đầu ra (Output)** | Xác suất hiệu chỉnh `p_AI` ∈ [0, 1], `p_Gia` ∈ [0, 1]; nhãn 3 lớp `y_hat` ∈ {`Human_Authentic`, `Human_Fake`, `AI_Generated`}; hành động kiểm duyệt $a(x)$ ∈ {**Đăng**, **Hàng đợi**, **Chặn**} kèm lý do giải thích. |
| **Ràng buộc** | Chạy được trên CPU khi demo (`<= 3 phút`/lượt); giải thích được cho kiểm duyệt viên; minh bạch & tái lập (`seed = 317`, 5 seed `2026–2030`, khóa hash `HASHES.json`); tuyệt đối không đọc `test` để chọn mô hình/tham số. **Giới hạn lệch lĩnh vực:** trên tập 3 lớp, lớp AI (`S2-CG`) là review sản phẩm Amazon còn lớp Người–Thật/Giả (`OpSpam`) là review khách sạn; do đó Tầng 1 chỉ train trên S2 và báo cáo thêm `FPR` Tầng 1 trên review Người của OpSpam cạnh `KPI-04`. |
| **Ngoài phạm vi** | Review từ LLM đời mới (GPT-4+, Claude, Gemini), review ngoài tiếng Anh, phát hiện mạng lưới/tài khoản spam theo đồ thị hành vi, và hệ thống kiểm duyệt tự động thời gian thực. |

### 3.2 Hàm toán học $f(x)$ và tham số $\tau_1, \tau_2$
- Đầu vào $x = t$, trong đó $t$ là văn bản review đã qua chuẩn hóa khoảng trắng (`preprocess()` gộp `\s+` thành một dấu cách và `strip`; không dùng metadata `VP`, `rating`, ngày đăng hay `product_id`).
- Tầng 1: $g_1(t) = P(\text{AI} \mid t)$, chỉ huấn luyện trên S2 (cùng lĩnh vực sản phẩm).
- Tầng 2: $g_2(t) = P(\text{Giả} \mid t, \text{Người})$, thuần văn bản (đo riêng trên `v1_opspam` và `v1_deception`).
- Hàm ghép phân cấp:
  - $f(x) = \text{AI}$ nếu $g_1(t) \ge \tau_1$;
  - $f(x) = \text{Giả}$ nếu $g_1(t) < \tau_1$ và $g_2(t) \ge \tau_2$;
  - $f(x) = \text{Thật}$ trong các trường hợp còn lại.
- Tham số $\tau_1, \tau_2$ chọn trên **OOF của train** sao cho tối đa hóa `Macro-F1(f)` với ràng buộc cứng $\text{FPR}_{\text{tố oan}}(f) \le \alpha$.
- Hành động $a(x)$: vùng xác suất chắc chắn thì **Đăng** hoặc **Chặn**; vùng xám quanh $\tau_1, \tau_2$ đưa vào **Hàng đợi kiểm duyệt**.

---

## Mục 4. Quy trình nghiệp vụ ứng dụng (Đăng / Hàng đợi / Chặn)
- **Người viết:** Kiệt (phối hợp Lâm, Khánh)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nội dung cần điền:** Sơ đồ và mô tả luồng kiểm duyệt theo lô hằng ngày (review mới → Tầng 1 → Tầng 2 → vùng chắc chắn Đăng/Chặn vs vùng xám vào Hàng đợi kèm lý do cho kiểm duyệt viên).

---

## Mục 5. Tài sản dữ liệu, Bảng kiểm kê 7 tiêu chí, lược đồ hợp nhất & chiến lược chia tập *(Theo `DS317_Huong_dan_viet_De_xuat_de_tai.pdf` tr. 3–5, 13–14)*
- **Người viết:** Lên
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nguồn dữ liệu:** Kết quả Task 2, 10, 11, 12 bản `v1` (`04_Data/raw/NGUON.md`, `04_Data/processed/v1_opspam/HASHES.json`, `04_Data/processed/v1_deception/HASHES.json`, `06_Results/b3_eda/BAO_CAO_EDA.md`).
- **Nội dung cần điền:**
  - **Bảng kiểm kê 7 tiêu chí** (Nguồn gốc & giấy phép, Quy mô, Cấu trúc, Nhãn, Chất lượng, Thời gian, Tính riêng tư + cột Đánh giá `Đạt / Cần lưu ý / Không đạt` + **3–5 nhận định dữ liệu cho phép / không cho phép làm gì**; mọi con số tự tính từ notebook, không chép mô tả nguồn).
  - Kiểm kê **S1a = OpSpam v1.4** (Ott et al. 2011, 2013 — 1.596 review khách sạn sau khử trùng, nhãn vàng từng review, chia phương án B `12/4/4` khách sạn: `test` = fold Ott 3, `val` = fold Ott 1, `train` = fold 2/4/5), **S1b = Deception** (Li et al. 2014 — 2.832 review khách sạn/nhà hàng/bác sĩ, **đo riêng**, không gộp học với OpSpam; phần 1.596 dòng OpSpam giữ đúng tập & fold), và **S2 = Salminen et al. (2022)** (40.372 dòng, giữ nguyên `split`/`fold` theo `review_id`); quy tắc gán nhãn 2 tầng (`S2-OR` chỉ dùng Tầng 1), chuẩn hóa khoảng trắng chống rò rỉ định dạng, audit `s_leak` và lưu dấu vết bản cũ ở tag `v0-s1-hollenbeck` (test chỉ mở 1 lần ở T6).

---

## Mục 6. Chất lượng dữ liệu (Bước 4 — CLDL & AccTEMPO)
- **Người viết:** Lên
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đang chạy lại Task 21 trên `v1_opspam` & `v1_deception`*
- **Nội dung cần điền:** Bộ rule CLDL trên dữ liệu mới (bỏ các rule gắn với `VP`, 5 sao, ngày đăng S1 cũ), đánh giá 6 khía cạnh ở mức hạt, confident learning trên OOF baseline mới, đo trước/sau cải thiện và khung AccTEMPO.

---

## Mục 7. Khảo sát tổng quan SOTA, Khoảng trống kỹ thuật & ứng dụng, và Mục tiêu phương pháp đề xuất
- **Người viết:** Khánh (Tầng 2 ML/DL), Hải (Tầng 2 Transformer/LLM), Lâm (Tầng 1), Kiệt (tổng hợp khoảng trống & mục tiêu phương pháp đề xuất)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã có sẵn kết quả khảo sát từ Task 5, 6, 7, 15, 16, 17*
- **Nguồn dữ liệu:** `BaiTap/01_KhaoSatTongQuan/Plan.xlsx`, `06_Results/b6_mo_hinh/khao_sat_sota_tang1.md`, `06_Results/b6_mo_hinh/khao_sat_sota_tang2.md`.
- **Nội dung cần điền:**
  - Tổng hợp công trình kinh điển + SOTA theo 4 họ phương pháp ở mỗi tầng.
  - **Khoảng trống kỹ thuật sau khảo sát SOTA:** tách biệt đánh giá chéo khách sạn / chéo lĩnh vực (nhiều bài SOTA chia ngẫu nhiên 80/20 gây rò rỉ khách sạn), bài toán thuần văn bản không phụ thuộc metadata độc quyền của sàn, thiếu kiểm chứng lợi ích thật của làm giàu dữ liệu bằng cổng rò rỉ & đối chứng.
  - **Khoảng trống ứng dụng kiểm duyệt thực tế:** các mô hình thường chỉ giải riêng lẻ AI-text hoặc riêng lẻ review giả do người viết; thiếu cơ chế ghép 2 tầng có kiểm soát cứng trần tố oan (`FPR <= alpha`), vùng xám cho hàng đợi kiểm duyệt và giải thích cho kiểm duyệt viên trong ràng buộc chạy CPU ≤ 3 phút.
  - **Mục tiêu phương pháp đề xuất:** đề xuất kiến trúc phân cấp 2 tầng thuần văn bản kết hợp **Hướng 1** (làm giàu dữ liệu có kiểm định 4 cổng `G1–G4` + đối chứng xáo trộn/nhân bản, dự phòng Hướng 2 nếu Hướng 1 không đạt), hướng tới đạt đồng thời `KPI-01..04` và quy trình tái lập minh bạch.

---

## Mục 8. Khảo sát & Thiết kế phương pháp Làm giàu dữ liệu (Hướng 1 — Bước 5)
- **Người viết:** Kiệt
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *cập nhật từ Task 19 & Task 28 bản `v1`*
- **Nguồn dữ liệu:** `06_Results/h1_nang_cao/khao_sat_lam_giau.md`, `06_Results/PRE_REGISTRATION.md` (Mục 3).
- **Nội dung cần điền:** Tổng hợp phương pháp làm giàu 2 chiều thuần văn bản (Ngang: `E_Nhóm`, `E_Hồi_quy` theo hồi quy cực tính OOF, `E_LM_Style`, `E_Sem_Style` không dùng `asin`/`review_title`; Dọc: tăng cường văn bản giữ nhãn EDA/Back-Translation), phân tích rủi ro rò rỉ và cơ chế 4 cổng kiểm định `G1–G4` + đối chứng xáo trộn/nhân bản.

---

## Mục 9. Kiến trúc hệ thống 7 thành phần & Thiết kế BI / Lưu trữ (Bước 2)
- **Người viết:** Khánh
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đang cập nhật Task 27 theo lược đồ `v1`*
- **Nội dung cần điền:** Kiến trúc 7 thành phần, lập luận chọn Delta Lake / mô hình lưu trữ, Star Schema theo các chiều mới (`dim_review` gồm `domain`, `polarity`, `dim_entity`, `dim_model`, `dim_time`, `dim_data_version`; bỏ `dim_product`) và bộ KPI nghiệp vụ (`KPI.csv`).

---

## Mục 10. Phương pháp đánh giá, Độ đo, Baseline & Ngưỡng chấp nhận
- **Người viết:** Lâm (Kiệt duyệt ngưỡng)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đang chạy lại Task 13, 14, 18 trên `v1_opspam` & `v1_deception`*
- **Nội dung cần điền:** Harness đánh giá (`src/eval/`), công thức độ đo (`Macro-F1`, `F1` từng lớp, `PR-AUC`, `ECE`, `FPR tố oan`), **bootstrap theo dòng phân tầng theo `khách sạn × nhãn × cực tính`** (thay cho bootstrap theo cụm sản phẩm), kết quả baseline `val` Tầng 1 & Tầng 2 trên `v1`, bảng ngưỡng `KPI-01..04` mới và trần `alpha`.

---

## Mục 11. Thiết kế thực nghiệm, Kịch bản kiểm chứng & Dự phòng Hướng 2
- **Người viết:** Kiệt (Hướng 1) & Hải (Hướng 2 dự phòng, kế hoạch GPU Kaggle)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nội dung cần điền:** Ma trận thực nghiệm `2×2` (Hướng 1), đối chiếu hai benchmark đo riêng (`v1_opspam` vs `v1_deception` + kiểm tra chéo lĩnh vực nhà hàng/bác sĩ), quy tắc ổn định 5 seed (`2026–2030`), tiêu chí chọn mô hình cuối, luật quyết định Hướng 1 vs Hướng 2 tại mốc đóng băng T5, và ước lượng quota GPU Kaggle (`ID_23_lich_gpu_kaggle_nhom4.md`).

---

## Mục 12. Kế hoạch vận hành, Giám sát mô hình & Bảng thẩm định tính khả thi 4 nhóm *(Theo `DS317_Huong_dan_viet_De_xuat_de_tai.pdf` tr. 9–11, 15)*
- **Người viết:** Khánh (giám sát mô hình) & Kiệt (bảng thẩm định khả thi 4 nhóm, quản lý rủi ro)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nội dung cần điền:**
  - **Bảng thẩm định tính khả thi 4 nhóm kiểm tra** (Dữ liệu, Kỹ thuật + kết quả kiểm chứng nhanh baseline, Nguồn lực, Đạo đức & pháp lý kèm trích điều khoản giấy phép CC BY-NC-SA 3.0 / CC-BY 4.0) cùng đoạn 3–5 câu chốt phương án đề nghị, rủi ro lớn nhất và phương án dự phòng.
  - Kế hoạch giám sát sau triển khai (≥ 4 chế độ lỗi & cơ chế retrain; bỏ PSI theo thời gian trên S1 mới vì không có ngày đăng, thay bằng PSI theo cực tính/độ dài/lĩnh vực) và giới hạn lệch lĩnh vực giữa S2 và OpSpam.

---

## Mục 13. Kế hoạch thực hiện 8 tuần, Phân công & Sản phẩm bàn giao
- **Người viết:** Kiệt (nhóm trưởng)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nguồn dữ liệu:** `KE_HOACH_DO_AN_DS317.md` §13–15, `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`, `08_QuanLyNhom/PhanCong/PhanCong_DS317_Nhom4.xlsx`.
- **Nội dung cần điền:** Lộ trình 8 tuần (`T0–T8`) kèm mốc nghiệm thu từng tuần, danh mục sản phẩm `01_BaoCao` (7 chương, 30–50 trang DOCX+PDF) → `08_QuanLyNhom` (Thuyết minh duyệt, bảng phân công, biên bản họp, nhật ký thay đổi, khai báo công cụ AI) + `ThucHanh/Lab3_ThuyetMinh`, yêu cầu Demo 4 chức năng bắt buộc (≤ 3 phút + video dự phòng), và quy tắc tái lập/liêm chính học thuật theo `DS317_Huong_dan_DO_AN_MON_HOC.pdf`.
