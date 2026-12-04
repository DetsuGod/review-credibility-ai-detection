# KHUNG THUYẾT MINH ĐỀ TÀI ĐỒ ÁN DS317 — NHÓM 4 (13 MỤC)

> **Task 9** (`CHI_TIET_CONG_VIEC_THEO_ID.md`, Tuần T0) — Bản khung chuẩn bị cho **Task 20 (Thuyết minh v1)** và **Thực hành Lab 3** (`ThucHanh/Lab3_ThuyetMinh/`).
> **Lưu ý cấu trúc:** Trong `DoAnFinal/ThucHanh/Lab3_ThuyetMinh/` chưa có file mẫu gốc từ lớp, nên khung 13 mục dưới đây được dựng bám sát cấu trúc đề cương/thuyết minh môn DS317 và toàn bộ nội dung `KE_HOACH_DO_AN_DS317.md` (Mục 2, 13, 14). Nếu phiếu mẫu Lab 3 của lớp có khác tên mục, chỉ cần giữ nguyên phân công và đổi tiêu đề tương ứng.

---

## Thông tin chung & Chốt ngày báo cáo

- **Tên đề tài:** Phát hiện đánh giá sản phẩm giả mạo và do AI tạo sinh theo kiến trúc phân cấp 2 tầng kèm làm giàu dữ liệu có kiểm chứng (Hướng 1).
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
| **Doanh nghiệp** | Sàn thương mại điện tử bán đa ngành hàng. Bối cảnh **giả định**, khớp với dữ liệu review sản phẩm Amazon. |
| **Chủ thể ra quyết định** | Bộ phận kiểm duyệt nội dung (Trust & Safety), gồm kiểm duyệt viên và trưởng bộ phận. |
| **Quyết định cần hỗ trợ** | Với mỗi review mới gửi lên: **Đăng**, **Đưa vào hàng đợi kiểm duyệt**, hay **Chặn / gắn nhãn**. Xử lý theo lô hằng ngày. |
| **Hiện trạng (baseline nghiệp vụ)** | Quy tắc cứng (ví dụ `VP = N` thì nghi ngờ), cộng kiểm duyệt thủ công ngẫu nhiên. Đây là mốc mô hình phải vượt. |
| **Chi phí của việc làm sai** | **FN:** review giả hoặc review AI được đăng, làm người mua bị lừa và sàn mất uy tín. **FP:** khách thật bị tố oan, dẫn đến khiếu nại và mất khách. Hai loại đều nghiêm trọng, nên dùng **Macro-F1 kèm trần tỷ lệ tố oan**. |
| **KPI nghiệp vụ** | Tỷ lệ review giả lọt lưới, tỷ lệ tố oan, kích thước hàng đợi so với năng lực kiểm duyệt. |

- **Câu phát biểu nhu cầu:** *"Bộ phận kiểm duyệt nội dung cần phát hiện, ngay khi review được gửi lên, review nào do AI sinh và review nào do người viết giả, để đưa đúng các review đó vào hàng đợi kiểm duyệt hằng ngày, nhằm giảm tỷ lệ review giả được đăng mà không làm tăng tỷ lệ tố oan khách thật."*

---

## Mục 3. Phát biểu bài toán Khai phá dữ liệu — 5 thành phần & Hàm toán học $f(x)$ *(Đã điền sẵn từ Plan §2.2–2.3)*
- **Người viết:** Kiệt
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã điền sẵn bản nháp chuẩn*

### 3.1 Phát biểu theo 5 thành phần chuẩn
| Thành phần | Nội dung |
|---|---|
| **Nhóm bài toán** | Phân loại có giám sát, **phân cấp**: 2 bài toán nhị phân ghép thành 3 lớp. Bổ trợ: gom cụm và phát hiện ngoại lai (không giám sát), hồi quy (để làm giàu). |
| **Đơn vị phân tích** | 1 review, tương ứng 1 dòng của bảng hợp nhất. |
| **Cho trước (Input)** | Tầng 1: **chỉ văn bản** (`text`). Tầng 2: văn bản + metadata hợp lệ (`review_title`, `n_helpful`, `n_photos` — báo cáo cả 2 bản `text_only` và `text_meta`), và các đặc trưng làm giàu đã qua cổng kiểm định G1–G4. |
| **Cần tìm / Biến mục tiêu** | `y_t1` ∈ {AI, Người}; `y_t2` ∈ {Thật, Giả} (chỉ có nghĩa khi `y_t1` = Người); `y_3lop` ∈ {`Human_Authentic`, `Human_Fake`, `AI_Generated`} và hành động kiểm duyệt tương ứng. |
| **Đầu ra (Output)** | `p_AI` ∈ [0, 1]; `p_Gia` ∈ [0, 1]; nhãn 3 lớp; hành động (**Đăng / Hàng đợi / Chặn**) kèm lý do giải thích. |
| **Ràng buộc & Ngoài phạm vi** | Chạy được trên CPU khi demo (`<= 3 phút`/lượt); giải thích được cho kiểm duyệt viên; tuyệt đối không đọc tập `test` để chọn bất kỳ tham số/mô hình nào. Ngoài phạm vi: review LLM đời mới (GPT-4+, Claude, Gemini), review ngoài tiếng Anh, phát hiện tài khoản spam theo hành vi. |

### 3.2 Hàm toán học $f(x)$ và tham số $\tau_1, \tau_2$
- Đầu vào $x = (t, m)$, trong đó $t$ là văn bản, $m$ là metadata hợp lệ của Tầng 2 (S1 mới: `review_title`, `n_helpful`, `n_photos`).
- Tầng 1: $g_1(t) = P(\text{AI} \mid t)$, chỉ dùng văn bản.
- Tầng 2: $g_2(t, m) = P(\text{Giả} \mid t, m, \text{Người})$.
- Hàm ghép phân cấp:
  - $f(x) = \text{AI}$ nếu $g_1(t) \ge \tau_1$;
  - $f(x) = \text{Giả}$ nếu $g_1(t) < \tau_1$ và $g_2(t, m) \ge \tau_2$;
  - $f(x) = \text{Thật}$ trong các trường hợp còn lại.
- Tham số $\tau_1, \tau_2$ chọn trên **OOF của train** sao cho tối đa hóa `Macro-F1(f)` với ràng buộc cứng $\text{FPR}_{\text{tố oan}}(f) \le \alpha$.
- Hành động $a(x)$: vùng xác suất chắc chắn thì **Đăng** hoặc **Chặn**; vùng xám quanh $\tau_1, \tau_2$ đưa vào **Hàng đợi kiểm duyệt**.

---

## Mục 4. Quy trình nghiệp vụ ứng dụng (Đăng / Hàng đợi / Chặn)
- **Người viết:** Kiệt (phối hợp Lâm, Khánh)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nội dung cần điền:** Sơ đồ và mô tả luồng kiểm duyệt theo lô hằng ngày (review mới → Tầng 1 → Tầng 2 → vùng chắc chắn Đăng/Chặn vs vùng xám vào Hàng đợi kèm lý do cho kiểm duyệt viên).

---

## Mục 5. Tài sản dữ liệu, lược đồ hợp nhất & chiến lược chia tập
- **Người viết:** Lên
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nguồn dữ liệu:** Kết quả Task 2, 10, 11, 12 (`scripts/00_build_dataset.py`, `HASHES.json`, `tu_dien_du_lieu.csv`, `BAO_CAO_EDA.md`).
- **Nội dung cần điền:** Kiểm kê 2 nguồn thô S1 (`Amazon_Reviews.txt`) và S2 (`Salminen et al. 2022`), quy tắc gán nhãn 2 tầng (`S2-OR` chỉ dùng Tầng 1), khử trùng/audit `s_leak`, và chia tập `train / val / test` khóa hash (test chỉ mở 1 lần).

---

## Mục 6. Chất lượng dữ liệu (Bước 4 — CLDL & AccTEMPO)
- **Người viết:** Lên
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã có số liệu từ Task 21 (`06_Results/b4_cldl/BAO_CAO_CLDL.md`)*
- **Nội dung cần điền:** Bộ rule CLDL, đánh giá 6 khía cạnh ở mức hạt, confident learning trên OOF baseline, đo trước/sau cải thiện và khung AccTEMPO.

---

## Mục 7. Khảo sát tổng quan SOTA & Khoảng trống kỹ thuật (Tầng 1 & Tầng 2)
- **Người viết:** Khánh (Tầng 2 ML/DL), Hải (Tầng 2 Transformer/LLM), Lâm (Tầng 1)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã có sẵn kết quả từ Task 6, 7, 15, 16, 17*
- **Nguồn dữ liệu:** `BaiTap/01_KhaoSatTongQuan/Plan.xlsx`, `06_Results/b6_mo_hinh/khao_sat_sota_tang1.md`, `06_Results/b6_mo_hinh/khao_sat_sota_tang2.md`.
- **Nội dung cần điền:** Tổng hợp công trình kinh điển + SOTA theo 4 họ phương pháp ở mỗi tầng và chỉ rõ **khoảng trống kỹ thuật** sau khảo sát (đặc biệt trên S1 mới thiếu `VP`, `rating=5`).

---

## Mục 8. Khảo sát & Thiết kế phương pháp Làm giàu dữ liệu (Hướng 1 — Bước 5)
- **Người viết:** Kiệt
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã có sẵn kết quả từ Task 19 & Task 28*
- **Nguồn dữ liệu:** `06_Results/h1_nang_cao/khao_sat_lam_giau.md`, `06_Results/PRE_REGISTRATION.md` (Mục 3).
- **Nội dung cần điền:** Tổng hợp phương pháp làm giàu 2 chiều (Ngang: `E_Nhóm`, `E_Hồi_quy`, `E_LM_Style`, `E_Sem_Context`; Dọc: `E_Aug_HumanAuth`), phân tích rủi ro rò rỉ và cơ chế 4 cổng kiểm định `G1–G4` + đối chứng xáo trộn/nhân bản.

---

## Mục 9. Kiến trúc hệ thống 7 thành phần & Thiết kế BI / Lưu trữ (Bước 2)
- **Người viết:** Khánh
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã có sẵn kết quả từ Task 27 (`06_Results/b2_kien_truc/`)*
- **Nội dung cần điền:** Kiến trúc 7 thành phần, lập luận chọn Delta Lake / mô hình lưu trữ, Star Schema (7 bảng) và bộ KPI nghiệp vụ (`KPI.csv`).

---

## Mục 10. Phương pháp đánh giá, Độ đo, Baseline & Ngưỡng chấp nhận
- **Người viết:** Lâm (Kiệt duyệt ngưỡng)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`) — *đã có sẵn kết quả từ Task 13, 14, 18 (`06_Results/PRE_REGISTRATION.md` Mục 1–2)*
- **Nội dung cần điền:** Harness đánh giá (`src/eval/`), công thức độ đo (`Macro-F1`, `F1` từng lớp, `PR-AUC`, `ECE`, `FPR tố oan`), bootstrap ghép cặp theo `group_id`, kết quả baseline `val` Tầng 1 & Tầng 2, bảng ngưỡng `KPI-01..04` và trần `alpha = 0,15`.

---

## Mục 11. Thiết kế thực nghiệm, Kịch bản kiểm chứng & Dự phòng Hướng 2
- **Người viết:** Kiệt (Hướng 1) & Hải (Hướng 2 dự phòng, kế hoạch GPU Kaggle)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nội dung cần điền:** Ma trận thực nghiệm `2×2` (Hướng 1), quy tắc ổn định 5 seed (`2026–2030`), tiêu chí chọn mô hình cuối, luật quyết định Hướng 1 vs Hướng 2 tại mốc đóng băng T5, và ước lượng quota GPU Kaggle (`ID_23_lich_gpu_kaggle_nhom4.md`).

---

## Mục 12. Kế hoạch vận hành, Giám sát mô hình & Thẩm định khả thi 4 nhóm
- **Người viết:** Khánh (giám sát mô hình) & Kiệt (thẩm định khả thi, quản lý rủi ro)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nội dung cần điền:** Kế hoạch giám sát sau triển khai (≥ 4 chế độ lỗi & cơ chế retrain), rủi ro kỹ thuật/dữ liệu/tài nguyên/liêm chính và phương án dự phòng.

---

## Mục 13. Kế hoạch thực hiện 8 tuần, Phân công & Sản phẩm bàn giao
- **Người viết:** Kiệt (nhóm trưởng)
- **Hạn hoàn thành:** Cuối T1 (`13/12/2026`)
- **Nguồn dữ liệu:** `KE_HOACH_DO_AN_DS317.md` §13–15, `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`, `08_QuanLyNhom/PhanCong/PhanCong_DS317_Nhom4.xlsx`.
- **Nội dung cần điền:** Lộ trình 8 tuần (`T0–T8`) kèm mốc nghiệm thu từng tuần, danh mục sản phẩm `01_BaoCao` → `08_QuanLyNhom` + `ThucHanh/Lab3_ThuyetMinh` (DOCX + PDF), và quy tắc tái lập.
