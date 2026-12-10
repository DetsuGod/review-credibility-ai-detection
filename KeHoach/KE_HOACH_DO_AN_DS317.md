# KẾ HOẠCH ĐỒ ÁN DS317 — LÀM LẠI TỪ ĐẦU

**Đề tài (tạm):** Phát hiện review giả do người viết và review do AI sinh bằng kiến trúc phân loại 2 tầng, phục vụ kiểm duyệt nội dung trên sàn thương mại điện tử.
**Loại đồ án:** Nâng cao (đã đăng ký) — Hướng 1 (CLDL nâng cao qua làm giàu dữ liệu), dự phòng Hướng 2.
**GVHD:** ThS. Nguyễn Thị Anh Thư — **Nhóm 4**, 5 thành viên.
**Lập ngày:** 02/12/2026. **Lịch:** 8 tuần, từ T1 (07/12/2026) đến T8 (31/01/2027). T8 là tuần dự phòng. Ngày báo cáo chính thức do nhóm trưởng chốt.

> Chi tiết từng việc theo ID (các bước, tiêu chí xong, phụ thuộc, mục notebook GV cần đọc): `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`.
>
> Notebook tham khảo của giảng viên (C4, C5, C7, C8, C9, C10) ở `TaiLieu/NotebookGV/`. README trong đó ghi notebook nào dùng cho phần nào và các lỗi phải tránh.
>
> Thư mục `KeHoach/` là tài liệu nội bộ, không thuộc hồ sơ nộp. Quy tắc làm việc tổng hợp ở `README.md` (mục Quy tắc chung). Hồ sơ nộp gồm `README.md` và `01_BaoCao/` đến `08_QuanLyNhom/`.

---

## 0. Các quyết định đã chốt (02/12/2026)

> **[CẬP NHẬT CHÍNH THỨC 06/12/2026 — Đổi dataset Tầng 2 (`v1-opspam` & `v1-deception`)]**
> Đã chốt thay nguồn S1 cũ (`v0-s1-hollenbeck`, đã khóa tag `v0-s1-hollenbeck`) bằng hai benchmark chuẩn **đo riêng**: **S1a = OpSpam v1.4** (`12/4/4` khách sạn, benchmark chính) và **S1b = Deception (Li 2014)** (đa lĩnh vực). Toàn bộ thay đổi về lược đồ (bỏ metadata Tầng 2 / `VP` / `rating`), `E_HQ` (đổi sang hồi quy cực tính OOF), bootstrap (phân tầng theo dòng `khách sạn × nhãn × cực tính`) và bảng task phải làm lại được quy định chính thức tại `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md` và `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`. Khi có điểm khác biệt giữa bản gốc 02/12 và bản cập nhật 06/12, **áp dụng bản cập nhật 06/12**.

| Hạng mục | Quyết định |
|---|---|
| Loại đồ án | **Nâng cao** (đã đăng ký). **Viết lại Thuyết minh Lab 3** theo plan này. |
| Thứ tự ưu tiên | Làm **chặt phần Cơ bản (đủ 8 bước, không thiếu mục nào) trước**, rồi mới làm Nâng cao. Cơ bản phải đạt SOTA trước khi bàn đến Nâng cao. |
| Kiến trúc | **2 tầng**: Tầng 1 tách **AI và Người**; Tầng 2 tách **Thật và Giả** trên nhánh Người. Kiến trúc này thuộc **phần Cơ bản**, không tính là Nâng cao (đã chốt, không cần hỏi cô). |
| Dữ liệu | **Chỉ 2 nguồn cũ**, dựng lại từ file thô, **chia tập lại từ đầu**. Không dùng lại `SPLIT_CHUAN`, `dataset_p0` hay bất kỳ file đã xử lý nào của bản cũ. Không ghép dữ liệu ngoài. |
| Dữ liệu LLM đời mới | **Ngoài phạm vi.** Dùng các hãng AI khác để kiểm tra tổng quát hoá là tạo dữ liệu mới, phải chứng minh rất nhiều, không được tính là Nâng cao. Chỉ ghi ở mục Giới hạn. Việc này khác với dùng LLM để **tăng cường** các dòng train có sẵn (mục 9.5). |
| Quy ước làm giàu | **Ngang = thêm cột** (thuộc tính, đặc trưng mới cho cùng bản ghi). **Dọc = thêm dòng** (bản ghi mới, tức tăng cường dữ liệu). Mọi cách làm giàu đều phải ghi rõ là ngang hay dọc. Đã chốt, không cần hỏi cô. |
| 4 ngữ cảnh dữ liệu, phần Cơ bản (Bước 5) | **Raw / Raw+Nhóm / Raw+Hồi quy / Raw+Nhóm+Hồi quy**, đúng đề BT Phân tích và làm giàu dữ liệu (khai thác thông tin nhóm và giá trị hồi quy). |
| 4 ngữ cảnh dữ liệu, Hướng 1 | **Raw / Raw+E1 / Raw+E2 / Raw+E1+E2**. E1, E2 là **cách làm giàu bất kỳ**, không bắt buộc một ngang một dọc. |
| Tiêu chí để được tính Hướng 1 | Chứng minh làm giàu **có lợi thật, không phải do may mắn**, và nhóm **hiểu vì sao** nó lợi (mục 9.1). Đã chốt, không cần hỏi cô. |
| Dự phòng | Mốc quyết định **cuối T5**, chỉ dùng val/OOF. Nếu Hướng 1 không đạt thì chuyển sang Hướng 2. |
| Công cụ tăng cường (thêm dòng) | **Chốt mặc định:** biến đổi giữ nhãn (back-translation, EDA, thay từ bằng masked LM) và LLM mã nguồn mở chạy trên Kaggle. Không dùng API trả phí. Việc có dùng LLM (nhóm sinh qua CLI) hay không sẽ chốt sau; nếu dùng thì phải là **tăng cường**, không được thành **bộ dữ liệu mới** (mục 9.5). Mọi dòng sinh ra phải qua cổng kiểm định. |
| Ngày báo cáo | Nhóm trưởng tự chốt. Mốc T6–T8 dời theo ngày này. |

---

## 1. Bài học từ bản cũ: không lặp lại

| # | Lỗi ở bản cũ | Hệ quả | Cách chặn trong plan mới |
|---|---|---|---|
| 1 | Hai bộ split (`SPLIT_CHUAN` và `dataset_p0`), MD5 test lệch giữa các thư mục | Số liệu cơ bản và nâng cao không so được với nhau | **Một split duy nhất**, khoá SHA-256 cả file lẫn từng dòng. Mọi script đọc dữ liệu qua `load_split()`, hàm này kiểm hash và dừng nếu lệch. |
| 2 | Mô hình chính lẫn lộn: README chọn TV2, số liệu cho thấy TV1 tốt hơn | Báo cáo tự mâu thuẫn | **Luật chọn mô hình ghi trước** trong `PRE_REGISTRATION.md`: chọn trên val, trung bình 5 seed. |
| 3 | Ngưỡng chấp nhận chưa chốt (`not_yet_defined`, trong khi KPI-01 ghi ≥ 0,80) | Vi phạm yêu cầu "đối chiếu ngưỡng đã cam kết" | **Chốt trong Thuyết minh** sau khi chạy baseline trên val ở T1, trước khi chạm test. |
| 4 | Test bị đọc 6 lần | Mất tính độc lập của kết quả | **Đọc test đúng 1 lần** ở T6, qua một script duy nhất, có nhật ký đọc test. |
| 5 | Rò nhãn: thiếu VP ở 100% review AI (AUC = 1,000), danh mục AI và người không trùng (Jaccard = 0), 64,6% review GPT-2 thiếu dấu câu cuối | Mô hình học lối tắt | Chặn **bằng thiết kế**: Tầng 1 không được dùng VP, category, nguồn. Thêm **probe rò rỉ `s_leak`** bắt buộc trước khi huấn luyện. |
| 6 | Làm giàu chỉ có 1 thí nghiệm, kết luận "không giúp" mà không giải thích vì sao | Bước 5 yếu, không có cơ sở cho Nâng cao | 4 ngữ cảnh dữ liệu ở cả 2 tầng, kèm phân tích **ở đâu, vì sao**. |
| 7 | Timeliness và Accuracy = `NOT_MEASURABLE` | Thiếu 2 trong 6 khía cạnh CLDL | **Accuracy**: đối chiếu nhãn với đặc tả nguồn và tỷ lệ nghi sai nhãn (confident learning trên OOF), không gán nhãn tay. **Timeliness**: công thức tuổi/độ biến động trong slide chương 4 (mục 7). |
| 8 | Notebook hardcode đường dẫn `DoAn/stepbystep/...` | Không chạy được trên máy khác | `paths.py` dùng `Path(__file__).resolve()` và file config. Chạy thử trên máy sạch ở T7. |
| 9 | Thư mục `09_NangCao` nằm ngoài cấu trúc chuẩn, phần nâng cao rời rạc | Sai cấu trúc hồ sơ nộp | Nâng cao nằm **trong** các thư mục chuẩn: code ở `03_SourceCode/src/enrich/`, kết quả ở `06_Results/h1_nang_cao/`, nội dung ở Chương 4–5. |
| 10 | Phần lớn mô hình chỉ chạy 1 seed | Không chứng minh được độ ổn định | **5 seed** (2026–2030) cho 2 ứng viên tốt nhất mỗi tầng và cho pipeline cuối; mọi lượt chạy khác seed 317. |
| 11 | Chưa có so sánh có kiểm soát giữa mô hình phẳng 3 lớp và 2 tầng | Không biết lợi ích đến từ đâu | Bắt buộc so sánh **phẳng và 2 tầng trên cùng đầu vào**. |
| 12 | Phân công 4 vai trò trong khi nhóm có 5 người | Sai bảng phân công | Bảng phân công 5 người, tỷ lệ đóng góp rõ ràng (mục 5). |

---

## 2. Bước 1 — Phát biểu bài toán (nháp cho Thuyết minh)

### 2.1 Bối cảnh doanh nghiệp (giả định, phải ghi rõ trong Thuyết minh)

| Yếu tố | Nội dung |
|---|---|
| Doanh nghiệp | Sàn thương mại điện tử bán đa ngành hàng. Bối cảnh **giả định**, khớp với dữ liệu review sản phẩm Amazon. |
| Chủ thể ra quyết định | Bộ phận kiểm duyệt nội dung (Trust & Safety), gồm kiểm duyệt viên và trưởng bộ phận. |
| Quyết định cần hỗ trợ | Với mỗi review mới gửi lên: **Đăng**, **Đưa vào hàng đợi kiểm duyệt**, hay **Chặn / gắn nhãn**. Xử lý theo lô hằng ngày. |
| Hiện trạng (baseline nghiệp vụ) | Quy tắc cứng, ví dụ "VP = N thì nghi ngờ", cộng kiểm duyệt thủ công ngẫu nhiên. Đây là mốc mô hình phải vượt. |
| Chi phí của việc làm sai | **FN**: review giả hoặc review AI được đăng, làm người mua bị lừa và sàn mất uy tín. **FP**: khách thật bị tố oan, dẫn đến khiếu nại và mất khách. Hai loại đều nghiêm trọng, nên dùng **Macro-F1 kèm trần tỷ lệ tố oan**. |
| KPI nghiệp vụ | Tỷ lệ review giả lọt lưới, tỷ lệ tố oan, kích thước hàng đợi so với năng lực kiểm duyệt. |

**Câu phát biểu nhu cầu (theo khuôn của cô):** "Bộ phận kiểm duyệt nội dung cần phát hiện, ngay khi review được gửi lên, review nào do AI sinh và review nào do người viết giả, để đưa đúng các review đó vào hàng đợi kiểm duyệt hằng ngày, nhằm giảm tỷ lệ review giả được đăng mà không làm tăng tỷ lệ tố oan khách thật."

### 2.2 Phát biểu theo cấu trúc chuẩn

| Thành phần | Nội dung |
|---|---|
| Nhóm bài toán | Phân loại có giám sát, **phân cấp**: 2 bài toán nhị phân ghép thành 3 lớp. Bổ trợ: gom cụm và phát hiện ngoại lai (không giám sát), hồi quy (để làm giàu). |
| Đơn vị phân tích | 1 review, tương ứng 1 dòng của bảng hợp nhất. |
| Cho trước | Review sản phẩm từ 2 nguồn công khai, có nhãn (mục 3). |
| Cần tìm | Nhãn của mỗi review thuộc {Human_Authentic, Human_Fake, AI_Generated} và hành động kiểm duyệt tương ứng. |
| Biến mục tiêu | `y_t1` ∈ {AI, Người}; `y_t2` ∈ {Thật, Giả}, chỉ có nghĩa khi `y_t1` = Người; `y_3lop` được ghép từ hai biến trên. |
| Đầu vào | Tầng 1: **chỉ văn bản**. Tầng 2: văn bản, rating, VP, tiêu đề review, ngữ cảnh sản phẩm tính trong dữ liệu, và các đặc trưng làm giàu đã qua cổng kiểm định. |
| Đầu ra | `p_AI` ∈ [0,1]; `p_Gia` ∈ [0,1]; nhãn 3 lớp; hành động (Đăng / Hàng đợi / Chặn) kèm lý do. |
| Ràng buộc | Chạy được trên CPU khi demo; 1 lượt demo ≤ 3 phút; giải thích được cho kiểm duyệt viên; không đọc test để chọn bất cứ thứ gì. |
| Ngoài phạm vi | Review do LLM đời mới sinh (Claude, GPT-4 trở lên, Gemini); review không phải tiếng Anh; phát hiện tài khoản spam theo hành vi (dữ liệu không có reviewer ID). |

### 2.3 Hàm toán học f(x) (đáp ứng `ThucHanh/.../plan.md`: tham số và hàm toán học)

- Đầu vào x = (t, m), trong đó t là văn bản, m = (r, v, h, p) là rating, VP, tiêu đề, sản phẩm.
- Tầng 1: g₁(t) = P(AI | t), chỉ dùng văn bản.
- Tầng 2: g₂(t, m) = P(Giả | t, m, Người).
- Hàm ghép:
  - f(x) = **AI** nếu g₁(t) ≥ τ₁;
  - f(x) = **Giả** nếu g₁(t) < τ₁ và g₂(t, m) ≥ τ₂;
  - f(x) = **Thật** trong các trường hợp còn lại.
- Tham số: τ₁ và τ₂ chọn trên **OOF của train**. Mục tiêu: max Macro-F1(f) với ràng buộc FPR_tố oan(f) ≤ α, α chốt trong Thuyết minh.
- Hành động a(x): vùng xác suất chắc chắn thì Đăng hoặc Chặn; vùng xám quanh τ thì đưa vào Hàng đợi.

---

## 3. Bước 3 — Dữ liệu và chia tập (dựng lại từ đầu)

### 3.1 Hai nguồn thô

> Mọi con số dưới đây phải **đếm lại trên file đã tải**, không chép mô tả từ trang nguồn. Ghi rõ đường dẫn, giấy phép và ngày truy cập.

| Mã | Nguồn | Nội dung chính | Dùng cho |
|---|---|---|---|
| **S1** | Bộ review Amazon có nhãn Thật/Giả (`Amazon_Reviews.txt`, khoảng 21.000 dòng) | Các cột LABEL, RATING, VERIFIED_PURCHASE, PRODUCT_CATEGORY, PRODUCT_ID, PRODUCT_TITLE, REVIEW_TITLE, REVIEW_TEXT | Tầng 2 và lớp "Người" của Tầng 1 |
| **S2** | Salminen et al. (2022), fake reviews dataset (khoảng 40.000 dòng) | Nhãn OR (người viết gốc) và CG (GPT-2 sinh); các cột category, rating, text | Tầng 1 |

**Phải kiểm tra sớm (T0–T1):** nhãn Giả của S1 được tạo ra thế nào. Nếu nhãn được suy ra một phần từ VP, thì VP là rò nhãn theo định nghĩa. Vì vậy Tầng 2 **luôn báo cáo hai bản**: chỉ văn bản và văn bản + metadata.

### 3.2 Gán nhãn theo tầng (điểm mấu chốt của thiết kế mới)

| Nguồn và nhãn gốc | y_t1 | y_t2 | y_3lop | Dùng ở |
|---|---|---|---|---|
| S1 real | Người | Thật | Human_Authentic | Tầng 1, Tầng 2, đánh giá 3 lớp |
| S1 fake | Người | Giả | Human_Fake | Tầng 1, Tầng 2, đánh giá 3 lớp |
| S2 CG | AI | — | AI_Generated | Tầng 1, đánh giá 3 lớp |
| S2 OR | Người | **— (không biết thật hay giả)** | **—** | **Chỉ Tầng 1** (train và đánh giá riêng của Tầng 1) |

**Lý do dùng S2-OR:** OR có cùng danh mục, cùng định dạng với CG. Khi có OR trong lớp Người, Tầng 1 buộc phải học nội dung, không học được "nguồn" hay "danh mục". Cách này phá các lối tắt category, VP-thiếu và định dạng mà bản cũ mắc phải. OR không vào tập 3 lớp vì không biết review đó thật hay giả.

### 3.3 Lược đồ hợp nhất

`review_id, source{S1,S2}, text, review_title?, rating, vp?{Y,N}, category_raw, product_id?, product_title?, y_t1, y_t2?, y_3lop?, group_id, split`

Dấu `?` là cột có thể trống theo nguồn. Thiếu cột theo nguồn là thiếu **có cấu trúc**, phải đo riêng theo nguồn.

### 3.4 Quy trình dựng bộ dữ liệu (`scripts/00_build_dataset.py`, thứ tự cố định)

1. Đọc file thô, ghi SHA-256 của từng file thô.
2. Chuẩn hoá về lược đồ hợp nhất.
3. Kiểm tra hợp lệ: nhãn, rating, encoding.
4. Khử trùng:
   - trùng chính xác, và gần trùng bằng MinHash/LSH với Jaccard ≥ 0,9;
   - xét cả trong một nguồn lẫn giữa hai nguồn;
   - cùng văn bản mà khác nhãn: loại và ghi log.
5. **Audit rò lối tắt.** Với từng đặc điểm, tính AUC khi đoán `y_t1` hoặc đoán nguồn **chỉ từ đặc điểm đó**. Các đặc điểm cần xét: thiếu VP, category, dấu câu cuối, độ dài, HTML entity, nháy cong. Kết quả là bảng `s_leak` cho Bước 4.
6. Chia tập **một lần duy nhất** (mục 3.5).
7. Khoá hash: SHA-256 từng file split và sổ hash từng dòng.

### 3.5 Chia tập

> **Notebook GV:** C7 §2.3 và §6.4 (4 kiểu rò rỉ), §4.5 (PSI giữa các split).

- **Không có trục thời gian:** cả hai nguồn không có ngày đăng (phải kiểm lại khi tải). Ghi rõ lý do không chia theo thời gian, kèm rủi ro rò rỉ thời gian khi triển khai (Bước 8).
- Tỷ lệ **70/15/15**, phân tầng theo `y_3lop` (S2-OR theo `y_t1`).
- **Chia theo nhóm** để chống rò rỉ thực thể:
  - S1 nhóm theo `PRODUCT_ID`, dùng `StratifiedGroupKFold`;
  - S2 nhóm theo cụm gần trùng (MinHash), để review CG và review OR có chung tiền tố rơi vào cùng split.
- Seed chia tập: **317**.
- Trong train: 5 fold có nhóm để sinh **OOF**. OOF dùng để chọn τ₁, τ₂, stacking, target encoding và mọi đặc trưng làm giàu có học tham số.
- **Val**: chọn mô hình, epoch, siêu tham số.
- **Test**: đọc 1 lần ở T6.
- Kiểm tra sau khi chia:
  - 0 văn bản trùng giữa các split;
  - 0 sản phẩm xuất hiện ở hai split;
  - PSI của độ dài, rating, nhãn giữa các split < 0,1.

### 3.6 Ground truth: dùng nhãn có sẵn

- Yêu cầu đề chỉ bắt buộc lập ground truth và đo κ **khi dữ liệu chưa có nhãn**. Cả S1 và S2 đã có nhãn từ nguồn, nên nhóm **không gán nhãn tay, không đo κ**.
- Ch.3 ghi rõ: định nghĩa từng nhãn (mục 3.2), nhãn lấy từ đâu, cách nguồn tạo nhãn (kết quả kiểm tra ở T0), và một câu giải thích vì sao không cần lập ground truth.
- Độ tin cậy của nhãn được đo tự động ở khía cạnh Accuracy (mục 7.2).

### 3.7 EDA (≥ 5 biểu đồ, mục tiêu 8; mỗi biểu đồ có câu hỏi, số liệu, nhận định nghiệp vụ, hành động)

Giữ format của báo cáo E3 cũ (Câu hỏi – Số – Nhận định nghiệp vụ – Hành động – Nguồn số). Danh sách biểu đồ:

1. Phân bố nhãn theo nguồn và theo split.
2. Độ dài theo nhãn.
3. Rating theo nhãn.
4. VP × nhãn, kèm tỷ lệ thiếu theo nguồn.
5. Category theo nguồn (minh hoạ rò rỉ).
6. Dấu câu cuối và các đặc điểm định dạng theo nhãn.
7. Số review trên mỗi sản phẩm.
8. Top n-gram phân biệt Thật và Giả.

---

## 4. Kiến trúc giải pháp 2 tầng (phần Cơ bản)

```
review mới (text, rating, VP, tiêu đề, sản phẩm)
        │
        ▼
[serve/preprocess.py]  ← cùng một hàm cho train, đánh giá và demo
        │
        ▼
Tầng 1: g1(text) = P(AI)        đầu vào CẤM: VP, category, nguồn
        │
        ├── g1 ≥ τ1 ──► AI_Generated ──► Chặn hoặc Hàng đợi
        ▼
Tầng 2: g2(text, meta) = P(Giả | Người)
        │   (nếu thiếu metadata: dùng mô hình dự phòng chỉ văn bản)
        ├── g2 ≥ τ2 ──► Human_Fake ──► Hàng đợi hoặc Chặn
        └── còn lại ──► Human_Authentic ──► Đăng
```

Hai so sánh bắt buộc:
- **Phẳng 3 lớp và 2 tầng, cùng đầu vào.** Báo cáo trung thực: nếu tách tầng không tự làm tăng điểm thì nói rõ, rồi nêu lợi ích khác (ngưỡng riêng cho từng quyết định, chặn rò VP bằng thiết kế, giải thích dễ hơn, thay được từng tầng).
- **Tầng 2 chỉ văn bản và Tầng 2 có metadata.** Tách phần đóng góp của VP (xem 3.1).

---

## 5. Phân công 5 thành viên

> Tỷ lệ đóng góp dự kiến khoảng 20% mỗi người; chốt lại ở T8 theo nhật ký công việc thực tế.

| Thành viên | Vai trò | Phụ trách chính | Bài tập gắn kèm | Báo cáo | Demo |
|---|---|---|---|---|---|
| **Lên** | Dữ liệu, CLDL, phân tích, làm giàu Hướng 1 | **Bước 3–4 và phần phân tích của Bước 5**: EDA, chia tập, CLDL 6 khía cạnh + AccTEMPO + cải thiện, gom cụm/ngoại lai (bàn giao kết quả cụm và điểm ngoại lai, tính OOF, cho Kiệt làm E_Nhóm). **Thực hiện làm giàu Hướng 1**: tăng cường không cổng và các thí nghiệm Hướng 1 (Raw / +E1 / +E2 / +E1+E2, cổng G1–G4, đối chứng xáo trộn và nhân bản). Người giữ dữ liệu: hash và split. | BT Đo lường và giám sát CLDL; BT Phân tích và làm giàu dữ liệu (phần phân tích) | Ch.3; Ch.4–5 (phân tích Bước 5, kết quả Hướng 1) | Trang Làm giàu (cả Bước 5 và Hướng 1); hàm tính 6 khía cạnh và PSI cho trang BI CLDL |
| **Khánh** | SOTA Tầng 2: ML và DL + kiến trúc và BI (Bước 2) | **Khảo sát paper** phát hiện review giả do người viết (nhánh ML/DL), chọn và **tái lập** phương pháp SOTA theo quy trình 6.1; 2 baseline (quy tắc hiện trạng, mô hình đơn giản); tinh chỉnh bằng Optuna. **Bước 2 trọn gói**: sơ đồ 7 thành phần + bảng công nghệ, chọn Delta, star schema, KPI, **dashboard BI** (gồm trang BI CLDL, dùng hàm tính CLDL của Lên) và demo A7. **Bước 8 trọn gói**: kế hoạch giám sát mô hình, ≥ 4 chế độ lỗi kèm hành động khắc phục, cơ chế huấn luyện lại (mục 11.1–11.2) và **trang Giám sát** trên demo (PSI, cảnh báo). | BT Công nghệ KPDL (phân loại phương thức học, phần ML/DL; kế hoạch giám sát, chế độ lỗi) | Ch.2, Ch.4, Ch.5 (Tầng 2 – ML/DL); Ch.6 (kiến trúc dữ liệu lớn, BI, giám sát, chế độ lỗi) | Trang BI CLDL (A7), trang Giám sát |
| **Hải** | SOTA Tầng 2: Transformer và LLM | **Khảo sát paper** (nhánh Transformer/LLM), chọn và **tái lập** phương pháp SOTA theo quy trình 6.1. **Chuẩn bị Hướng 2 dự phòng** từ T3. **Phụ Lâm ở Tầng 1:** chạy lại các bản tái lập cũ họ Transformer (DeBERTa, DistilBERT, CoCoDet) trên split mới và bổ sung họ LLM nếu Lâm chốt, dùng chung notebook Kaggle. Chuyển các bài Tầng 1 đã có vào `Plan.xlsx`. Video demo dự phòng và kịch bản demo (T7). | BT Công nghệ KPDL (phân loại phương thức học, phần Transformer/LLM) | Ch.2, Ch.4, Ch.5 (Tầng 2 – Transformer/LLM; phần Transformer của Tầng 1) | Video demo dự phòng |
| **Lâm** | SOTA Tầng 1 + tích hợp + đánh giá + demo ("thiếu gì bổ sung") | **Rà soát các bản tái lập Tầng 1 của đồ án cũ**, chốt bản giữ, chạy lại các bản họ cổ điển/ML trên split mới (Hải chạy các bản Transformer), bổ sung họ còn thiếu (mục 6.3). **Ghép 2 tầng**, chọn τ, so sánh phẳng và 2 tầng. Harness đánh giá dùng chung (độ đo, bootstrap, 5 seed, nhật ký). `final_test.py`. Khung app demo và backend (mỗi trang do người phụ trách nội dung viết). Người giữ số liệu (`so_lieu_chot.json`). | BT Công nghệ KPDL (bảng độ đo kèm công thức, độ đo chọn theo mục tiêu, kịch bản thực nghiệm) | Ch.4 (kiến trúc 2 tầng, Tầng 1); Ch.5 (tổng hợp); Ch.6 (demo, rủi ro, thiên lệch, quyền riêng tư); Phụ lục | Khung app, backend, trang Dự đoán, Lô, Độ đo |
| **Kiệt** | **Nhóm trưởng**; làm giàu Bước 5 + nghiên cứu cách làm giàu (cơ sở cho **Hướng 1**) | **Thực hiện làm giàu phần Cơ bản (Bước 5)**: tính E_Nhóm (từ kết quả gom cụm của Lên) và E_HQ, tính OOF; chạy 4 ngữ cảnh Raw / +Nhóm / +Hồi quy / +cả hai (5 seed, val), kết luận có ích hay không. Viết **bộ chạy 4 ngữ cảnh dùng chung** trong `src/enrich/`; Lên dùng lại đúng bộ này cho Hướng 1, không viết lại. **Hướng 1 chỉ nghiên cứu, không chạy** (Lên chạy): khảo sát các cách làm giàu (ngang/dọc, ngữ cảnh khai thác). Đề xuất ứng viên và lập luận chọn E1, E2. Viết **giả thuyết cơ chế "vì sao lợi"** trước khi Lên chạy. Thiết kế cổng G1–G4 và các đối chứng. Sau khi có kết quả: kiểm chứng giả thuyết (lợi ở đâu, vì sao). **Dựng repo và khung code ở T0**: tạo repo GitHub riêng tư và thư mục Drive, đẩy cây thư mục (mục 15), khung `src/` (paths, config, logger), `requirements.txt`, `.gitignore`; quản lý quyền truy cập repo và Drive. **Tái lập trên máy sạch ở T7** (clone, cài, chạy notebook 01–08, chạy demo, ghi biên bản), vì người không viết phần lớn code mới kiểm được khách quan. | BT Khảo sát tổng quan (tổng hợp); BT Phân tích và làm giàu dữ liệu (phần làm giàu và cơ sở lý thuyết) | Ch.2 (công trình liên quan, lý thuyết làm giàu); Ch.4 (làm giàu Bước 5, thiết kế Hướng 1); Ch.5 (kết quả làm giàu Bước 5, phân tích vì sao) | Bàn giao bảng kết quả Bước 5 cho trang Làm giàu (Lên code); nội dung diễn giải |

**Vai trò chéo:**
- **Nhóm trưởng: Kiệt.** Phụ trách Thuyết minh, Ch.1, Ch.7, lịch họp, repo GitHub và Drive. Chọn Kiệt vì lúc làm Thuyết minh (T0–T1) Kiệt rảnh nhất; Lên và Lâm không kiêm vì nắm các mốc găng (split, đọc test, demo). Vì Kiệt thiết kế Hướng 1, quyết định Hướng 1 hay Hướng 2 cuối T5 phải theo luật đã ghi trong pre-registration, chỉ dựa trên số val, và có Lâm cùng quyết.
- **Thư ký họp:** xoay vòng hằng tuần, ghi biên bản vào `08_QuanLyNhom/BienBanHop/`.
- **Cặp dự phòng** (mỗi phần có 2 người hiểu): Lên↔Kiệt, Khánh↔Hải, Lâm↔Khánh.

**Mọi thành viên phải giải thích được mọi phần** (nguyên tắc bắt buộc của cô):
- Mỗi tuần có 1 buổi "dạy lại" 30 phút: mỗi người trình bày lại phần **của người khác** trong 5 phút.
- T7 có buổi hỏi đáp thử với ngân hàng câu hỏi phản biện.

---

## 6. Bước 6 — SOTA từng tầng

Hai tầng xuất phát khác nhau, nên cách làm khác nhau:

| Tầng | Hiện trạng từ đồ án cũ | Cách làm |
|---|---|---|
| **Tầng 1** (AI và Người) | Đã có các phương pháp được chọn là SOTA và đã tái lập | **Rà soát lại** các bản tái lập cũ, **chốt** bản nào giữ, chạy lại trên split mới, rồi **bổ sung** họ phương pháp còn thiếu (ML, LLM, …) |
| **Tầng 2** (Thật và Giả) | **Chưa có** phương pháp SOTA nào | **Khảo sát paper trước, rồi mới tái lập.** Không chọn sẵn phương pháp. |

Vì vậy plan **không điền sẵn** danh sách phương pháp cho tầng nào. Người phụ trách điền và chốt danh sách ở bảng 6.2, 6.3, mốc cuối T2.

**Định nghĩa "đạt SOTA" cho phần Cơ bản** (phải đạt trước khi làm Nâng cao):
- (a) Mỗi tầng có **≥ 3 phương pháp và 1 baseline**, phủ **≥ 4 họ** (ML, DL, Transformer, LLM hoặc zero-shot).
- (b) Phương pháp mạnh nhất **tái lập theo bài báo** (có trích dẫn) và vượt baseline, với CI95 cặp không chứa 0.
- (c) 2 ứng viên tốt nhất mỗi tầng chạy **5 seed**.
- (d) Nếu bài báo dùng cùng bộ dữ liệu: đối chiếu số của bài gốc, giải thích nếu lệch.

Mọi phương pháp trình bày theo **khung 5 tiêu chí** (thời gian, loại mô hình, ý tưởng, ưu điểm, nhược điểm) kèm độ phức tạp. Tinh chỉnh siêu tham số trên val, ghi nhật ký mọi lượt chạy.

### 6.0 Kho paper đã có: tái dùng, không khảo sát lại

BT Khảo sát tổng quan cần hai loại bài: **bài kinh điển** (mốc của bài toán) và **bài công nghệ** (phương pháp gần đây). Nhóm đã có sẵn khá nhiều bài cho phía phát hiện văn bản AI, nên **không khảo sát lại** phần này, chỉ chuyển vào `Plan.xlsx` và đánh dấu "đã có".

| Nguồn có sẵn | Nội dung | Dùng cho |
|---|---|---|
| `Tài nguyên/paper/2 nhãn AI và Human real/` (5 bài) | AiGen-FoodReview; AiMNLP@DravidianLangTech 2025; Combat AI With AI; Finding fake reviews … hybrid algorithms; Multimodal detection … BERT and ResNet-50 | Tầng 1 |
| `Tài nguyên/paper/3 nhãn/` (4 bài) | CoCoNUTS; Detecting LLM-Generated Peer Review; ReviewGuard; Sem-Detect (2026) | Tầng 1 |
| Các bài đã tái lập ở `Đồ án cũ/` | Danh sách ở bảng 6.3 (CoCoNUTS/CoCoDet, DeBERTa, DistilBERT, các mô hình cổ điển, LightGBM, đề xuất 2 tầng của Zhao et al.) | Tầng 1 |

**Khoảng trống:** cả 9 bài trong `Tài nguyên/paper/` đều về **AI và Người**. Chưa có bài nào về **Người thật và Người giả** (review giả do người viết). Vì vậy công sức khảo sát mới **dồn vào Tầng 2** (Khánh, Hải, mục 6.2). Tầng 1 chỉ khảo sát bổ sung khi rà soát (mục 6.3) thấy thiếu họ phương pháp.

### 6.1 Quy trình chọn và tái lập (dùng chung cho 2 tầng)

**Tiêu chí để một paper được chọn làm phương pháp SOTA:**
1. Đã qua bình duyệt ở hội nghị hoặc tạp chí uy tín, ưu tiên 5 năm gần đây. Bài kinh điển dùng làm mốc. Preprint chỉ nhận khi có ảnh hưởng lớn, và phải ghi rõ là preprint.
2. Giải đúng bài toán của tầng: Tầng 2 là phân biệt review thật và review giả **do người viết**; Tầng 1 là phát hiện văn bản máy sinh.
3. Có kết quả trên dữ liệu gần với đề tài (review sản phẩm, nhà hàng, khách sạn). Tốt nhất là chính bộ S1 hoặc S2.
4. Tái lập được: có mã nguồn, hoặc bài mô tả đủ kiến trúc, siêu tham số, tiền xử lý.
5. Chạy được với tài nguyên của nhóm (Kaggle GPU).

**Các bước:**
1. **Khảo sát:** lập bảng ứng viên gồm các cột: paper, năm, nơi công bố, họ phương pháp, dữ liệu trong bài, kết quả bài báo, có code không, chi phí, quyết định chọn/loại và lý do. Bảng này dùng chung với BT Khảo sát tổng quan.
2. **Chọn:** đủ điều kiện (a) ở trên.
3. **Tái lập:**
   - nếu bài dùng dữ liệu công khai mà nhóm có, chạy lại đúng thiết lập của bài để đối chiếu số trước;
   - sau đó chạy trên split của đồ án.
4. **Phiếu tái lập** cho mỗi phương pháp: nguồn code, các điểm khác bài gốc và lý do, số của bài báo đặt cạnh số của nhóm.
5. **Baseline:** một mô hình đơn giản (gợi ý TF-IDF + LR) và quy tắc nghiệp vụ hiện trạng (ví dụ VP = N thì Giả). Chạy ngay ở T1 (dùng harness của Lâm) để Lâm đề xuất ngưỡng chấp nhận, nhóm trưởng duyệt. Baseline không phải phương pháp SOTA nên không cần chờ khảo sát; có thể đổi nếu khảo sát cho thấy baseline chuẩn khác.

Lưu tại `06_Results/b6_mo_hinh/`: `khao_sat_sota_tang1.md`, `khao_sat_sota_tang2.md`, thư mục `phieu_tai_lap/`.

### 6.2 Tầng 2: Thật và Giả (Khánh, Hải) — khảo sát paper rồi tái lập

- Đây là phần khảo sát mới chính của nhóm (xem 6.0). Chia theo họ: **Khánh** nhánh ML và DL; **Hải** nhánh Transformer và LLM. Mỗi người **≥ 8 paper**, gồm **bài kinh điển** của dòng phát hiện review giả do người viết (opinion spam), làm ở T0, và **bài công nghệ** gần đây, làm ở T1.
- Lịch: khảo sát T1; chốt danh sách cuối T2; tái lập T2–T3; 5 seed cho 2 ứng viên tốt nhất ở T4.

Bảng chốt (điền sau khảo sát):

| # | Phương pháp (paper) | Họ | Phương thức học | Người | Kết quả bài báo | Trạng thái tái lập |
|---|---|---|---|---|---|
| 0 | Baseline nghiệp vụ: quy tắc hiện trạng | Quy tắc | — | Khánh | — | Chạy ở T1 |
| 1 | Baseline mô hình đơn giản | ML | Giám sát | Khánh | — | Chạy ở T1 |
| 2… | *(điền sau khảo sát)* | | | | | |

### 6.3 Tầng 1: AI và Người (Lâm chủ trì; Hải chạy các bản Transformer) — rà soát bản tái lập cũ, chốt, bổ sung

**Danh sách cần rà soát** (lấy từ `Handoff/HANDOFF_REPORT_DS317.md` và `Đồ án cũ/`):

| Bản tái lập cũ | Nơi lưu ở đồ án cũ |
|---|---|
| DeBERTa-v3-base + CE (TV1 cũ) | `03_SourceCode/b6_b7_modeling/TV1_DEBERTA_CE/` |
| DeBERTa-v3-base + CoCoDet/CSM-Loss, theo CoCoNUTS (TV2 cũ) | `03_SourceCode/b6_b7_modeling/TV2_COCONUTS/` |
| DistilBERT-base + CE (TV3 cũ) | `03_SourceCode/b6_b7_modeling/TV3_DISTILBERT_BASE_UNCASED/` |
| Mô hình cổ điển: TF-IDF + CNB, SVD + LR, SVD + SVM, soft voting; LightGBM | `03_SourceCode/b6_b7_modeling/classical/`, `lightgbm/` |
| Các bản trong báo cáo SOTA cũ: SVM, TF-IDF + LR, Ensemble soft voting, DCOC, RoBERTa + BiLSTM, ModernBERT + hybrid pooling + focal, Qwen2.5-1.5B LoRA | HANDOFF mục 3.1 (thư mục `01_TAI_LIEU_SOTA` của repo cũ) |
| Detector zero-shot và mô hình 2 tầng theo đề xuất của Zhao et al. (phần nâng cao cũ) | `09_NangCao/03_XAY_DUNG_DE_XUAT_ZHAO.md` |

> Các bản cũ chạy trên bài toán **3 lớp phẳng** và **split cũ**, nên **không dùng lại số cũ**. Chỉ giữ lại lựa chọn phương pháp và code.

**Cách rà soát mỗi bản:**
1. Có paper gốc và trích dẫn đúng không.
2. Tái lập đúng bài báo, hay chỉ "lấy cảm hứng" từ bài báo.
3. Code còn chạy được không.
4. Quyết định giữ hay bỏ, kèm lý do.

Sau đó: chạy lại các bản được giữ trên split mới (nhị phân AI/Người); Lâm chạy các bản cổ điển/ML, Hải chạy các bản Transformer (DeBERTa, DistilBERT, CoCoDet) trên Kaggle; rồi bổ sung họ còn thiếu (ML, LLM, …) theo quy trình 6.1. Chốt cuối T2.

**Lưu ý khi dùng detector zero-shot:** lớp AI của dữ liệu sinh bằng GPT-2. Nếu dùng GPT-2 làm mô hình chấm thì đó là chấm "hộp trắng", phải ghi rõ trong báo cáo.

Bảng chốt (điền sau rà soát):

| # | Phương pháp (paper) | Họ | Phương thức học | Nguồn (bản cũ / bổ sung mới) | Giữ hay bỏ, lý do | Trạng thái |
|---|---|---|---|---|---|
| 0 | Baseline mô hình đơn giản | ML | Giám sát | — | Giữ | Chạy ở T1 |
| 1… | *(điền sau rà soát)* | | | | | |

**Bảng phân loại phương thức học** (cho BT Công nghệ KPDL): điền theo danh sách đã chốt của 2 tầng, xếp vào giám sát, học chuyển giao, zero-shot/in-context, không giám sát (các thuật toán ở Bước 5), bán giám sát và học tăng cường (nếu không dùng thì ghi lý do).

---

## 7. Bước 4 — Đo lường và giám sát CLDL (Lên)

> **Notebook GV:** C4 là chuẩn công thức cho cả mục này: 6 khía cạnh và quy ước tính (§2.2–2.4), AccTEMPO và mặt phẳng chẩn đoán (§2.5–2.6, §4.3), rule engine (§4.2), cảnh báo phân cấp (§4.4), case từ đầu đến cuối (§7.3–7.9). Kiểm code của nhóm bằng ví dụ tính tay ở §3.

### 7.1 Hạt dữ liệu và bộ quy tắc

- **Hạt dữ liệu:** 1 review (1 dòng của bảng hợp nhất).
- **Bộ quy tắc:** giữ format bảng `QUALITY_RULES.csv` cũ (Mã – Khía cạnh – Tiêu chí – Ngưỡng – Mức độ), viết lại cho lược đồ mới. Thêm:
  - Q-19: rò rỉ theo nhãn (`s_leak`);
  - Q-20: tính kịp thời của nguồn sinh.

### 7.2 Sáu khía cạnh

| Khía cạnh | Cách đo ở mức hạt (đo theo bảng/phiên bản, theo nguồn **và theo nhãn**) |
|---|---|
| Completeness | 1 − ô thiếu / ô bắt buộc. Cột bắt buộc khác nhau theo nguồn, ví dụ VP chỉ bắt buộc với S1. Báo cáo cả tỷ lệ thiếu **theo nhãn** để lộ rò VP. |
| Uniqueness | 1 − (trùng chính xác + gần trùng) / tổng; số văn bản trùng mà khác nhãn. |
| Timeliness | max(0; 1 − tuổi / độ biến động), theo slide chương 4. Tuổi = thời điểm hiện tại − năm thu thập, hoặc năm ra đời của mô hình sinh. Độ biến động = chu kỳ thế hệ LLM (cần trích nguồn để lập luận). Kết quả: lớp AI (GPT-2, 2019) có Timeliness gần 0. Đây là cách **định lượng** giới hạn "lớp AI không đại diện cho LLM hiện đại". |
| Validity | rating ∈ {1..5}; VP ∈ {Y, N}; UTF-8 sạch; độ dài ≥ k từ; nhãn hợp lệ. |
| Accuracy | (1) Nhãn khớp đặc tả nguồn: ánh xạ LABEL của S1 và OR/CG của S2 đúng 100%. (2) **Tỷ lệ nghi sai nhãn** bằng confident learning (cleanlab) trên xác suất OOF của baseline: Accuracy = 1 − tỷ lệ dòng nghi sai nhãn; báo cáo theo nguồn và theo nhãn, kèm vài ví dụ. Không sửa nhãn, chỉ đo. |
| Consistency | Lược đồ thống nhất giữa 2 nguồn; ánh xạ category; thang rating; cùng một review không mang 2 nhãn. |

**Cách tổng hợp:**
- Theo phiên bản: V0 (thô), V1 (đã làm sạch), V2 (đã khử trùng và xử lý VP).
- Theo nguồn và theo nhãn.
- Theo **lô giả lập**: chia luồng nạp thành 10 lô theo thứ tự ID, rồi vẽ biểu đồ theo lô. Ghi rõ đây là lô giả lập vì dữ liệu không có trục thời gian. Biểu đồ này cũng dùng cho trang giám sát của demo.

### 7.3 AccTEMPO (cô khuyến khích; dùng đúng công thức slide chương 4)

- **V** (phiên bản dữ liệu): V0, V1, V2; về sau thêm các phiên bản đã làm giàu.
- **M** (hội đồng mô hình): 3 mô hình nhẹ: LR, NB-SVM, LightGBM.
- **P** (pha): pha thông tin tích luỹ, pha trước là tiền tố của pha sau:
  - P1 chỉ văn bản (lúc review được gửi);
  - P2 thêm rating;
  - P3 thêm VP (sau khi đối soát đơn hàng);
  - P4 thêm ngữ cảnh sản phẩm.
  - Phương án thay thế cho Tầng 1: tiền tố văn bản 25/50/75/100%.
  - Lên chọn một phương án và lập luận.
- **Công thức:**
  - S_perf = trung bình nhân của (Macro-F1, Balanced Acc, (MCC+1)/2, (κ+1)/2).
  - S_san+ = trung bình nhân của (s_nan, s_maj/jsd, s_ent, s_drift, s_eff, s_leak).
  - M3 = S_perf^0,6 · S_san+^0,4; sau đó gộp thành M2, M1 với w_p = (0,4; 0,3; 0,2; 0,1).
  - Vẽ mặt phẳng chẩn đoán với ngưỡng (0,75; 0,70).
- **Điểm nhấn:** s_leak = 1 − AUC_probe. Trên dữ liệu thô, probe "thiếu VP" cho AUC = 1, nên s_leak = 0. Sau khi định tuyến 2 tầng, s_leak ≈ 0,5. Đây chính là ví dụ "rò rỉ lối tắt từ dữ liệu thiếu" trong slide của cô.

### 7.4 Cải thiện CLDL (yêu cầu ≥ 1; làm 4), đo lại trước/sau bằng **cùng** bộ độ đo và AccTEMPO

1. **Điền khuyết VP**: định tuyến 2 tầng, hoặc điền theo phân phối của lớp Người. So với cách điền mode, hằng số, −1 để thấy vì sao cách thông thường vẫn để lộ nhãn. Khía cạnh: Completeness, s_leak.
2. **Chuẩn hoá văn bản**: HTML unescape, Unicode NFC, khoảng trắng, nháy cong. Khía cạnh: Validity.
3. **Khử trùng gần**. Khía cạnh: Uniqueness.
4. **Hài hoà hoặc bỏ category**. Khía cạnh: Consistency.

> Loại Cơ bản yêu cầu **"ứng dụng BI giám sát và cải thiện CLDL đầu vào"**. Kết quả của mục 7 phải lên trang BI CLDL của demo (mục 11.3, A7), không chỉ nằm trong báo cáo.

---

## 8. Bước 5 — Phân tích và làm giàu, phần Cơ bản (phân tích: Lên; làm giàu: Kiệt)

Bước 5 tương ứng với **một bài tập chung**: BT Phân tích và làm giàu dữ liệu [BT3]. Mục 8.1 là phần phân tích, mục 8.2 là phần làm giàu; hai phần viết chung một báo cáo.

Chia việc: **Lên** làm phần phân tích (8.1) và bàn giao kết quả cụm, điểm ngoại lai (tính OOF) trước giữa T3. **Kiệt** làm phần làm giàu (8.2): tính E_Nhóm, E_HQ, chạy D0–D3 và viết kết luận.

### 8.1 Gom cụm và ngoại lai (phần phân tích của BT3)

> **Notebook GV:** C8 §2.4–2.8 (thuật toán, đánh giá, khung 5 tiêu chí), §6.4–6.5 (chọn ε, chọn k), §7.4–7.6 (so sánh ≥ 3 phương pháp, ngoại lai), §7.8 (gom cụm văn bản bằng TF-IDF + cosine, gần với dữ liệu của nhóm). Dùng Hungarian (§3.16, §4.13) để giữ id cụm giữa các fold khi tính E_Nhóm.

- **Biểu diễn:** TF-IDF → SVD 128 chiều, fit trên train; embedding câu có sẵn (all-MiniLM-L6-v2), không cần fit.
- **Gom cụm (≥ 3):** KMeans (baseline), GMM, HDBSCAN hoặc Agglomerative.
- **Ngoại lai (≥ 3):** IsolationForest, LOF (chế độ novelty), thống kê (IQR trên độ dài và độ lệch rating). Tuỳ chọn: Autoencoder.
- **Khung 5 tiêu chí** cho từng thuật toán: thời gian, loại mô hình, ý tưởng, ưu điểm, nhược điểm.
- **Đánh giá 4 góc:**

| Góc | Cách đánh giá |
|---|---|
| Nội bộ | Silhouette, Davies–Bouldin, Calinski–Harabasz |
| Bên ngoài | Purity, Entropy, ARI, NMI so với nhãn |
| Trực quan | UMAP hoặc PCA 2D; hồ sơ từng cụm |
| Nghiệp vụ | Tỷ lệ giả/AI theo cụm; mô tả cụm bằng top từ; ngoại lai có đáng đưa vào hàng đợi không |

### 8.2 Làm giàu 4 ngữ cảnh (phần làm giàu của BT3, Kiệt) — cả hai nhóm đều là **ngang (thêm cột)**

- **E_Nhóm:** `cluster_id`, khoảng cách tới tâm cụm, xác suất cụm (GMM), điểm ngoại lai, tỷ lệ Giả của cụm tính **OOF**.
- **E_HQ** (giá trị hồi quy):
  - rating dự đoán từ văn bản (Ridge hoặc LightGBM regressor, **OOF**), ký hiệu r̂;
  - phần dư r − r̂ và |r − r̂|, đo độ vênh giữa số sao và nội dung;
  - độ lệch rating so với rating trung bình của sản phẩm, tính OOF.
- **Bốn bộ dữ liệu:** D0 Raw, D1 Raw+Nhóm, D2 Raw+HQ, D3 Raw+Nhóm+HQ.
- **Kịch bản:**
  - cùng split, cùng mô hình. Dùng 2 mô hình: LightGBM trên [TF-IDF-SVD + metadata], và GBM stacking trên [xác suất Transformer OOF + metadata];
  - 5 seed, đánh giá trên val; test 1 lần ở T6;
  - mọi đặc trưng làm giàu fit trên fold train, nên không rò;
  - báo cáo **riêng theo tầng**, vì E_HQ dựa trên rating nên chỉ hợp lý ở Tầng 2.
- **Kết luận có ích hay không:** dựa trên Δ Macro-F1 và CI95 bootstrap cặp. Không kết luận khi CI chứa 0.

---

## 9. Nâng cao — Hướng 1: Làm giàu có chứng minh lợi ích (Lên thực hiện, Kiệt nghiên cứu)

Chia việc: **Lên làm toàn bộ phần chạy** (sinh đặc trưng và dòng mới, chạy cổng, chạy 2×2 và các đối chứng). **Kiệt làm phần nghiên cứu**: chọn cách làm giàu, viết giả thuyết vì sao trước khi chạy, rồi kiểm chứng giả thuyết trên kết quả của Lên.

### 9.1 Tiêu chí để được tính Hướng 1 (đã chốt)

E1, E2 là **cách làm giàu bất kỳ**: ngang, dọc, hoặc cả hai đều ngang. Mỗi E vẫn phải ghi rõ loại (ngang/dọc) và ngữ cảnh khai thác.

Hướng 1 được công nhận khi chứng minh đủ **2 điều**:
- làm giàu **có lợi thật, không phải do may mắn**;
- nhóm **hiểu vì sao** nó lợi.

| Yêu cầu | Bằng chứng bắt buộc |
|---|---|
| **Có lợi** (lợi bao nhiêu) | Δ Macro-F1 (và Δ AccTEMPO M1) của Raw+E so với Raw. Trung bình 5 seed trên val, CI95 bootstrap cặp theo sản phẩm (B = 2000), CI không chứa 0. Xác nhận bằng **1 lần đọc test** ở T6. |
| **Không phải do may mắn** | (1) **Cùng chiều** trên cả 5 fold OOF, trên val và trên test. (2) **Lợi lớn hơn dao động giữa các seed**: Δ > 2 × độ lệch chuẩn theo seed của bản Raw. (3) **Đối chứng xáo trộn** (làm giàu ngang): giữ nguyên số cột và phân phối, nhưng xáo trộn giá trị đặc trưng làm giàu giữa các dòng. Nếu lợi biến mất, lợi đến từ **thông tin** của đặc trưng, không phải từ việc thêm tham số hay từ ngẫu nhiên. (4) **Đối chứng nhân bản** (làm giàu dọc): thêm đúng số dòng đó bằng cách chép nguyên dòng gốc. Lợi của tăng cường phải lớn hơn lợi của việc chỉ nhân bản. |
| **Hiểu vì sao** (lợi ở đâu, theo cơ chế nào) | **Ghi giả thuyết cơ chế trước khi chạy** vào `PRE_REGISTRATION.md` (E sẽ giúp ở lớp nào, ô nào, vì lý do gì), sau đó kiểm chứng. Dự đoán trước mà đúng mới là hiểu; giải thích sau khi đã thấy kết quả thì không tính. Bằng chứng kiểm chứng: tách Δ theo lớp, tầng, ô VP × rating, độ dài, loại lỗi; đếm ca **được sửa** và ca **bị làm hỏng**, kèm ví dụ; ablation từng thành phần của E; SHAP hoặc độ quan trọng đặc trưng; thay đổi các độ đo CLDL (s_leak, s_drift, s_ent trong S_san+; vị trí trên mặt phẳng chẩn đoán); điều kiện nào thì E **không** lợi. |

Phần "mới" về phương pháp mà nhóm đề xuất là **quy trình làm giàu có cổng kiểm định CLDL** (mục 9.3). So sánh với bản làm giàu/tăng cường **không có cổng** của phần Cơ bản để chứng minh giá trị của các cổng.

### 9.2 Nghiên cứu và chọn E1, E2 (Kiệt đề xuất, Lên chạy thử; T1–T3)

- **T1–T2:** khảo sát **≥ 12 công trình** về làm giàu và tăng cường dữ liệu cho phát hiện review giả và cho văn bản. Lập bảng: tên, ngang/dọc, ngữ cảnh khai thác, dữ liệu cần, rủi ro rò rỉ, chi phí, bằng chứng trong bài.
- **T3:** Lên thử nhanh 4–6 ứng viên do Kiệt đề xuất trên val. Kiệt **chốt E1, E2 trước T4**, kèm giả thuyết cơ chế. Luật chọn và giả thuyết ghi vào `PRE_REGISTRATION.md` **trước khi** chạy.

Nhóm ứng viên gợi ý. Tất cả lấy **từ chính 2 nguồn** và từ mô hình có sẵn, không dùng dữ liệu ngoài.

| Ứng viên | Loại | Ngữ cảnh khai thác |
|---|---|---|
| (a) Ngữ cảnh sản phẩm trong dữ liệu: số review/sản phẩm, rating trung bình sản phẩm (OOF), độ lệch rating, độ tương đồng tiêu đề review – tên sản phẩm – nội dung | Ngang | Sản phẩm (S1, Tầng 2) |
| (b) Phong cách ngôn ngữ: đại từ ngôi thứ nhất, từ so sánh nhất, dấu cảm thán, độ dễ đọc Flesch, đa dạng từ vựng, cảm xúc (VADER), độ chủ quan | Ngang | Ngôn ngữ |
| (c) Thống kê mô hình ngôn ngữ: perplexity GPT-2, thống kê hạng token kiểu GLTR | Ngang | Mô hình ngôn ngữ (Tầng 1) |
| (d) Láng giềng ngữ nghĩa: tỷ lệ nhãn của k láng giềng gần nhất (OOF); độ tương đồng lớn nhất với review cùng sản phẩm (dấu hiệu review sao chép) | Ngang | Ngữ nghĩa |
| (e) Bản cải tiến của E_Nhóm / E_HQ từ Bước 5 | Ngang | Nhóm / Hồi quy |
| (f) Back-translation qua MarianMT/NLLB (Sennrich et al., 2016) | Dọc | Tăng cường giữ nhãn |
| (g) EDA: thay từ đồng nghĩa, chèn, đổi chỗ, xoá ngẫu nhiên (Wei & Zou, 2019); thay từ bằng masked LM theo ngữ cảnh (Kobayashi, 2018) | Dọc | Tăng cường giữ nhãn |
| (h) **Tăng cường có mục tiêu** vào ô yếu tìm được qua phân tích lỗi, ví dụ Giả có VP = Y | Dọc | Ô dữ liệu thiếu đại diện |
| (i) Diễn đạt lại bằng LLM (nhóm tự sinh qua CLI) | Dọc | Chỉ dùng nếu thoả ranh giới tăng cường (mục 9.5) |

### 9.3 Cổng kiểm định (ngưỡng chốt trước trong `PRE_REGISTRATION.md`)

Mỗi E chỉ được đưa vào dữ liệu khi qua cả 4 cổng:

| Cổng | Kiểm tra | Áp dụng cho |
|---|---|---|
| **G1 – Rò rỉ** | s_leak = 1 − AUC_probe của riêng đặc trưng mới khi đoán nguồn hoặc nhãn Tầng 1. AUC ≥ 0,9 thì chặn; 0,7–0,9 thì phải giải thích bằng nội dung. Với dòng sinh thêm: probe "dòng sinh hay dòng gốc" không được mang thông tin nhãn. | Ngang và dọc |
| **G2 – Trung thực nhãn** | Độ tương đồng SBERT với câu gốc ≥ 0,85. Mô hình gốc vẫn giữ nhãn. **p_AI của Tầng 1 không tăng quá δ**: review người sau khi biến đổi không được "giống AI", nếu không sẽ làm hỏng Tầng 1. | Dọc |
| **G3 – Hữu ích** | Δ Macro-F1 trên val (5 seed) > 0 và CI95 cặp không chứa 0. | Ngang và dọc |
| **G4 – Ổn định** | PSI train→val của đặc trưng mới < 0,1. S_san+ không giảm. | Ngang và dọc |

### 9.4 Thiết kế thí nghiệm và mốc quyết định

- **Thiết kế 2×2:** H0 Raw / H1 Raw+E1 / H2 Raw+E2 / H3 Raw+E1+E2. Báo cáo cả **hiệu ứng tương tác** giữa E1 và E2.
- Mỗi cấu hình chạy **có cổng** và **không có cổng**.
- **Mốc quyết định cuối T5 (chỉ dùng val/OOF):**
  - **Hướng 1 đạt** nếu ít nhất một trong E1, E2, E1+E2 qua cả 4 cổng, có Δ với CI không chứa 0, vượt đối chứng xáo trộn/nhân bản, và giả thuyết cơ chế ghi trước được kiểm chứng (mục 9.1).
  - **Nếu không đạt:** chuyển sang Hướng 2. Hải đã chuẩn bị khung từ T3, ví dụ hàm mất mát có tiên nghiệm theo ô VP × rating cho Tầng 2, hoặc hợp nhất văn bản và metadata có cơ chế gating. Kết quả âm của Hướng 1 vẫn được báo cáo trung thực.
- **Demo:** trang "Làm giàu" (mục 11.3).

### 9.5 Ranh giới: tăng cường bằng LLM, không phải tạo bộ dữ liệu mới

Áp dụng nếu nhóm quyết định dùng LLM (sinh qua CLI) để làm giàu theo chiều dọc. Mỗi dòng sinh ra phải thoả **toàn bộ** cột bên trái. Vi phạm bất kỳ điều nào ở cột bên phải thì đó là bộ dữ liệu mới, phải chứng minh lại từ đầu, nên **không làm**.

| Được tính là **tăng cường** | Là **bộ dữ liệu mới** (không làm) |
|---|---|
| Mỗi dòng mới sinh từ **đúng 1 dòng train có sẵn**, có ghi `source_review_id` | Sinh review từ prompt mà không có dòng gốc |
| Giữ nguyên nhãn và ý nghĩa của dòng gốc (qua cổng G2) | Tạo nhãn hoặc lớp mới, ví dụ lớp "AI do LLM đời mới viết" |
| Chỉ thêm vào **train**; val và test giữ nguyên | Đưa vào val/test, hoặc dùng để đánh giá khả năng tổng quát hoá |
| Cùng sản phẩm, cùng danh mục với dòng gốc | Sản phẩm hoặc miền mới |
| Tỷ lệ tăng cường là siêu tham số **chốt trước** (ví dụ tối đa 1 dòng mới cho mỗi dòng gốc) | Số dòng sinh tuỳ ý, không có trần |

**Quy tắc riêng cho 2 tầng:** văn bản do LLM diễn đạt lại từ một review người là **văn bản máy sinh**. Vì vậy:
- **không** đưa dòng này vào train Tầng 1 với nhãn "Người", vì như vậy là dạy Tầng 1 rằng văn bản LLM là người viết;
- chỉ dùng ở Tầng 2 (Thật/Giả), và vẫn phải qua G2 (p_AI của Tầng 1 không tăng quá δ).

**Nhật ký khi sinh qua CLI** (đáp ứng tái lập và khai báo công cụ AI):
- Script gọi CLI để trong `03_SourceCode/scripts/`, đọc prompt từ file mẫu, ghi kết quả ra JSONL.
- Mỗi dòng kết quả ghi: `source_review_id`, công cụ CLI và phiên bản, tên mô hình, file prompt, ngày sinh, tham số sinh, văn bản đầu ra.
- Lưu ở `04_Data/enriched/aug_llm/`, kèm `manifest.json` và SHA-256 của file kết quả.
- LLM không cho ra cùng một câu khi chạy lại. Vì vậy **đóng băng file kết quả bằng hash**, và pipeline chỉ đọc file đã đóng băng. Ghi rõ điều này trong báo cáo.
- Khai báo vào `08_QuanLyNhom/khai_bao_cong_cu_AI.md`: công cụ, mục đích, cách nhóm đã kiểm chứng (cổng G2).

---

## 10. Bước 7 — Đánh giá (Lâm điều phối; mọi người dùng chung harness `src/eval/`)

> **Notebook GV:** C7 §4.1–4.4 (độ đo, cài đặt từ đầu, đối chiếu sklearn ở §5), §4.7 (bootstrap theo cụm và ghép cặp, độ quan trọng hoán vị), §3.11 + §4.3 (ngưỡng theo chi phí), §7.8–7.10 (giá trị nghiệp vụ, ổn định, phân tích lỗi).

### 10.1 Độ đo

Bảng độ đo ghi đủ tên, công dụng, công thức:
- Accuracy, Precision, Recall, F1.
- **Macro-F1 (độ đo chính)**.
- Balanced Accuracy, MCC, Cohen's κ.
- ROC-AUC, PR-AUC.
- FPR tố oan (Thật bị gọi Giả hoặc AI).
- ECE/Brier, để kiểm tra hiệu chỉnh xác suất trước khi đặt ngưỡng.

### 10.2 Ngưỡng chấp nhận

Đề xuất dưới đây. **Chốt số cụ thể trong Thuyết minh sau khi chạy baseline trên val ở T1, trước khi chạm test.**

| KPI | Định nghĩa | Ngưỡng đề xuất |
|---|---|---|
| KPI-01 (chính) | Macro-F1 3 lớp, end-to-end, trên test | ≥ 0,85, **và** cao hơn baseline TF-IDF+LR ≥ 0,05 với CI95 cặp không chứa 0 |
| KPI-02 | Recall lớp Giả | ≥ 0,80 |
| KPI-03 | Tỷ lệ tố oan (Thật → Giả hoặc AI) | ≤ 15% |
| KPI-04 | Tầng 1 | FPR (Người → AI) ≤ 1% và F1_AI ≥ 0,95 |

### 10.3 Kịch bản thực nghiệm

- **Chia dữ liệu:** như mục 3.5 (train/OOF, val, test).
- **Công cụ:** Python 3.12, scikit-learn, LightGBM, PyTorch, transformers, peft, bitsandbytes, Optuna.
- **Môi trường:** Kaggle GPU (T4×2 hoặc P100) cho mô hình nặng; CPU cục bộ cho ML cổ điển. Ghi `pip freeze` cho mọi lượt chạy.

### 10.4 Tinh chỉnh, ổn định, phân tích lỗi, giá trị nghiệp vụ

- **Tinh chỉnh:** Optuna 50 lượt trên val cho ML cổ điển; lưới nhỏ cho Transformer (learning rate, số epoch, max_len 256/512).
- **Độ ổn định:**
  - 5 seed (2026–2030), báo cáo trung bình ± độ lệch chuẩn và min–max; mọi lượt chạy đơn khác dùng seed 317;
  - CI bootstrap theo sản phẩm, B = 2000, seed 317.
- **Phân tích lỗi:**
  - ma trận nhầm lẫn;
  - lỗi theo ô VP × rating, theo độ dài, theo category;
  - đọc tay 50 mẫu sai và phân loại nguyên nhân;
  - giải thích bằng SHAP (GBM), LIME hoặc Integrated Gradients (Transformer).
- **Giá trị nghiệp vụ** (trên mỗi 10.000 review):
  - số review giả bị chặn, số khách thật bị tố oan, kích thước hàng đợi;
  - số giờ kiểm duyệt cần dùng (giả định thời gian/review, ghi rõ là giả định);
  - chi phí theo ma trận C_FN, C_FP;
  - so với hiện trạng (quy tắc VP = N, kiểm duyệt ngẫu nhiên).

### 10.5 Quy trình đọc test 1 lần

1. **Cuối T5:** đóng băng `06_Results/PRE_REGISTRATION.md` và ghi hash. File gồm: danh sách hệ thống, τ đã chọn trên OOF, độ đo, ngưỡng chấp nhận, luật kết luận.
2. **T6:** chạy `scripts/90_final_test.py` **đúng 1 lần** cho mọi hệ thống đã đăng ký. Mỗi lần mở test được ghi vào `TEST_ACCESS_LOG.csv`.
3. Kết quả ghi vào `06_Results/so_lieu_chot.json`, nguồn số liệu duy nhất cho báo cáo, slide và demo.
4. Nếu phát hiện lỗi code sau khi đọc test: sửa, chạy lại, báo cáo **cả hai** lần trong Nhật ký thay đổi.

---

## 11. Bước 8 — Triển khai, giám sát và demo

### 11.1 Kế hoạch giám sát (Khánh: lập kế hoạch và làm trang Giám sát của demo)

> **Notebook GV:** C7 §7.14–7.15 (mẫu kế hoạch giám sát theo slide 62), §4.5 + §6.7 (PSI, JSD, KS); C4 §2.6 (4 chế độ lỗi); C7 §7.13 (FastAPI + Streamlit, nhãn + xác suất + lý do) cho demo mục 11.3.

| Chỉ số | Ngưỡng | Tần suất | Hành động |
|---|---|---|---|
| PSI của độ dài, rating, tỷ lệ VP, phân phối p_AI, phân phối p_Gia | 0,1–0,25 cảnh báo; **> 0,25 xem xét huấn luyện lại** | Mỗi lô ngày | Điều tra nguồn trôi; kích hoạt huấn luyện lại |
| Điểm CLDL 6 khía cạnh của lô đầu vào | < 0,95 | Mỗi lô | Quality gate chặn lô và báo đội dữ liệu |
| Tỷ lệ gắn cờ / kích thước hàng đợi | > năng lực kiểm duyệt | Mỗi ngày | Điều chỉnh τ trong vùng xám |
| Macro-F1 trên mẫu đã kiểm duyệt có nhãn (≥ 200 mẫu) | Giảm > 5 điểm | Hằng tuần | Champion–challenger |
| Tỷ lệ tố oan (từ khiếu nại) | > KPI-03 | Hằng tuần | Nâng τ₂; xem lại ô VP = N |

### 11.2 Chế độ lỗi (≥ 4) và hành động khắc phục (Khánh)

1. **Rò rỉ thời gian:** dữ liệu không có ngày nên không kiểm được. Khi triển khai, mô hình có thể được huấn luyện trên review "tương lai". Hành động: chia theo thời gian khi có timestamp.
2. **Thiếu dữ liệu, bất nhất nguồn:** VP thiếu, category lệch lược đồ. Hành động: Tầng 2 dùng mô hình dự phòng chỉ văn bản; quality gate chặn lô hỏng.
3. **Trôi phân phối:** LLM thế hệ mới, danh mục sản phẩm mới. Hành động: theo dõi PSI và recall Tầng 1 trên mẫu đã kiểm duyệt; huấn luyện lại.
4. **Nhãn nhiễu và mất cân bằng:** tỷ lệ review giả thực tế thấp hơn nhiều so với 50% trong dữ liệu. Hành động: hiệu chỉnh prior và ngưỡng, ưu tiên PR-AUC, kiểm duyệt lại mẫu ngẫu nhiên định kỳ.
5. **Metadata bị làm giả:** VP thật do kẻ gian mua hàng thật rồi viết review giả.

**Cơ chế huấn luyện lại:**
- Định kỳ: hằng tháng.
- Theo kích hoạt: PSI > 0,25, hoặc Macro-F1 trên mẫu đã kiểm duyệt giảm > 5 điểm.
- Champion–challenger: chạy song song 2 tuần, chỉ thay khi CI của chênh lệch không chứa 0.

### 11.3 Demo: phải đạt **yêu cầu phân tích (Giai đoạn A)** trước khi làm giao diện (Giai đoạn B)

**Giai đoạn A — checklist chức năng.** Phải đạt toàn bộ A1–A7 thì mới làm Giai đoạn B.

| Mã | Chức năng | Tiêu chí đạt | Mức yêu cầu |
|---|---|---|---|
| A1 | Nạp dữ liệu: nhập 1 review (văn bản, rating, VP, tiêu đề, sản phẩm) và tải lên CSV theo lô | Chạy được cả 2 kiểu nạp | Bắt buộc |
| A2 | Tiền xử lý **giống hệt lúc huấn luyện** | Gọi đúng `src.serve.preprocess`. Có `pytest` so khớp kết quả của pipeline train và pipeline serve trên 500 dòng, trùng 100% | Bắt buộc |
| A3 | Chạy **chính mô hình đã huấn luyện** | Checkpoint có SHA-256 khớp `05_Model/`; không có kết quả cố định | Bắt buộc |
| A4 | Hiển thị kết quả | Nhãn, p_AI, p_Gia, hành động, lý do (top đặc trưng/từ); có bảng và biểu đồ | Bắt buộc |
| A5 | Độ đo trên test | Tính lại trực tiếp từ file dự đoán test đã chốt; **khớp 100%** `so_lieu_chot.json`; nút kiểm tra hash | Bắt buộc |
| A6 | Diễn giải nghiệp vụ | Danh sách review cần ưu tiên kiểm duyệt kèm lý do; kích thước hàng đợi; số tố oan dự kiến | Bắt buộc |
| A7 | **BI CLDL** | Chấm 6 khía cạnh và PSI cho lô vừa tải lên; trước/sau cải thiện | Bắt buộc (trục của loại Cơ bản) |
| A8 | Tương tác và mở rộng | Thanh trượt τ₁, τ₂ để xem đánh đổi Precision/Recall/hàng đợi; xuất báo cáo CSV; trang Làm giàu H1 (Raw và có làm giàu, kèm trạng thái cổng); đóng gói Docker | Khuyến khích (H1 là bắt buộc với Nâng cao) |
| A9 | Thời gian | ≤ 3 phút một lượt (nạp sẵn mô hình, cache); có video dự phòng | Bắt buộc |

**Giai đoạn B (chỉ sau khi A đạt):** bố cục, màu sắc, tối ưu trải nghiệm. Công cụ: Streamlit, dùng một app chung có các trang: Dự đoán, Lô, Độ đo test, BI CLDL, Làm giàu (H1), Giám sát.

---

## 12. Bước 2 — Kiến trúc dữ liệu lớn và BI (Khánh trọn gói; Lên cung cấp hàm tính CLDL cho trang BI; trang BI đặt trong app demo do Lâm dựng khung)

> **Notebook GV:** C5 §2.1–2.6 (5 thành phần BI), §4.3 (OLAP, độ đo không cộng được), §7.2–7.6 (Bronze → Silver → Gold hình sao trên Parquet, dashboard); C4 §7.7 (cổng chất lượng Bronze → Silver), §7.4–7.6 (kho độ đo cho trang BI CLDL).

### 12.1 Sơ đồ 7 thành phần và bảng công nghệ

| Thành phần | Trong luồng của đề tài | Công nghệ đề xuất |
|---|---|---|
| Data sources | Review gửi lên từ sàn (luồng) và file lịch sử (lô) | — |
| Ingest | Nhận luồng review và nạp lô lịch sử | Kafka hoặc Azure Event Hubs; Azure Data Factory cho lô |
| Store | Delta Lake theo kiến trúc medallion: Bronze (thô) / Silver (đã làm sạch) / Gold (đặc trưng, dự đoán) | Delta Lake |
| Process | Làm sạch, khử trùng, quality gate | Spark/Databricks; demo cục bộ dùng pandas |
| Enrich | Đặc trưng nhóm, hồi quy, phong cách; chấm điểm Tầng 1 và Tầng 2 | Spark + mô hình đã huấn luyện |
| Serve | API mô hình; bảng Gold; dashboard | FastAPI; Streamlit hoặc Power BI |
| Business users | Kiểm duyệt viên, trưởng bộ phận Trust & Safety, quản lý sản phẩm | — |

### 12.2 Chọn kiến trúc: **Delta**

- Một bảng Delta phục vụ được cả luồng (chấm review mới) và lô (huấn luyện lại).
- Có ACID và *time travel*, nên quản lý được phiên bản dữ liệu V0–V3. Điều này khớp trực tiếp với việc đo CLDL theo phiên bản.
- So với **Lambda**: Lambda phải duy trì 2 đường code (luồng và lô), tốn công và dễ lệch nhau.
- So với **Kappa**: huấn luyện lại theo lô trên toàn bộ lịch sử kém thuận tiện hơn.

### 12.3 Lược đồ hình sao

- **Bảng fact:** `fact_review_moderation`. Hạt dữ liệu: 1 review × 1 lần chấm × 1 phiên bản mô hình.
- **Các bảng chiều:** `dim_review`, `dim_product`, `dim_model`, `dim_time` (lô), `dim_data_version`. Như vậy có 5 chiều, vượt yêu cầu ≥ 3.
- **Tuỳ chọn:** thêm `fact_dq_check` (hạt: 1 rule × 1 lô) cho trang BI CLDL.

### 12.4 KPI (3–5, mỗi KPI có công thức, mục tiêu, tần suất)

| KPI | Mục tiêu | Tần suất |
|---|---|---|
| Macro-F1 | Theo ngưỡng chấp nhận | Sau mỗi đợt kiểm duyệt mẫu hoặc huấn luyện lại |
| Recall lớp Giả | ≥ 0,80 | Hằng tuần |
| Tỷ lệ tố oan | ≤ 15% | Hằng tuần |
| Tỷ lệ đưa vào hàng đợi | ≤ năng lực kiểm duyệt | Hằng ngày |
| Điểm CLDL lô đầu vào và PSI | Điểm ≥ 0,95; PSI < 0,25 | Mỗi lô |

Dashboard đặt trong app demo, trang BI. Nếu dùng Power BI thì để riêng một file.

---

## 13. Bài tập gắn với đồ án (dùng format cũ, chỉ sửa ít)

Môn có **6 bài tập**, theo đúng thứ tự trên lớp. Bài tập làm chung với đồ án và lấy số liệu từ chính pipeline đồ án. Không xét hạn nộp của từng bài; thứ tự làm theo lịch đồ án ở mục 14.

| # | Bài tập | Gắn với | Người chính | Sản phẩm |
|---|---|---|---|---|
| 1 | BT Khảo sát tổng quan | Ch.2 báo cáo; Mục 4 Thuyết minh | Kiệt tổng hợp. **Tái dùng** 9 bài trong `Tài nguyên/paper/` và các bài đã tái lập ở đồ án cũ (Hải chuyển vào, mục 6.0). **Khảo sát mới:** Khánh, Hải mỗi người ≥ 8 bài Tầng 2 (kinh điển + công nghệ); Kiệt ≥ 12 bài làm giàu; Lên ≥ 3 bài về nguồn dữ liệu và CLDL | `Plan.xlsx` (giữ 6 sheet) + file `.md` BibTeX theo `Instruction-Review-Ref.md`. Ghi rõ mỗi bài là **kinh điển** hay **công nghệ**, và **đã có** hay **mới**. Mục tiêu ≥ 30 tài liệu, ≥ 10 trích trong báo cáo, ≥ 5 công trình để so sánh phương pháp |
| 2 | BT Xác định bài toán khai phá dữ liệu | Bước 1; Đề xuất đề tài | Kiệt + cả nhóm | 4 bước: rà soát tài sản dữ liệu (bảng kiểm kê 7 tiêu chí), bối cảnh và nhu cầu, chuyển sang bài toán KPDL (5 thành phần), thẩm định khả thi 4 nhóm |
| 3 | BT Đo lường và giám sát độ đo CLDL **[BT1]** | Bước 4 | Lên | Giữ format báo cáo E4 cũ: bảng rule, 6 khía cạnh ở mức hạt, Before/After, hình so sánh |
| 4 | BT Thuyết minh đề tài (Ver 1) | Thuyết minh; Ch.1 | Kiệt + cả nhóm | Đủ 4 ý trong `ThucHanh/.../plan.md`: (1) định nghĩa bài toán có tham số và hàm toán học, ngữ cảnh ứng dụng, input, output (mục 2.2–2.3); (2) quy trình nghiệp vụ được ứng dụng (luồng kiểm duyệt Đăng / Hàng đợi / Chặn, mục 2.1 và 4); (3) khoảng trống kỹ thuật và ứng dụng sau khi khảo sát SOTA (lấy từ BT 1); (4) mục tiêu phương pháp đề xuất (2 tầng và Hướng 1, mục 4 và 9). Bản Ver 1 là nền cho Thuyết minh Lab 3 hoàn chỉnh. |
| 5 | BT Công nghệ khai phá dữ liệu **[BT2]** | Bước 6–8 | Khánh, Hải, Lâm | Khánh, Hải: phân loại phương thức học (mỗi người nhánh mình). Lâm: bảng độ đo kèm công thức, độ đo chọn theo mục tiêu, kịch bản thực nghiệm (khớp với code trong harness). Khánh: kế hoạch giám sát. Nội dung: bảng độ đo kèm công thức; độ đo chọn theo mục tiêu đề tài; kịch bản thực nghiệm; kế hoạch giám sát mô hình và chế độ lỗi kèm hành động khắc phục |
| 6 | BT Phân tích và làm giàu dữ liệu **[BT3]** (một bài chung) | Bước 5 + Hướng 1 | Lên (phần phân tích: gom cụm, ngoại lai, đánh giá 4 góc); Kiệt (phần làm giàu: E_Nhóm, E_HQ, 4 ngữ cảnh, cơ sở lý thuyết) | Giữ format E5 cũ, gộp 2 phần trong một báo cáo. **Phân tích:** gom cụm và ngoại lai, khung 5 tiêu chí, đánh giá 4 góc. **Làm giàu:** khai thác thông tin nhóm và giá trị hồi quy; bảng Raw / +Nhóm / +Hồi quy / +cả hai; kết luận có ích hay không. Kết quả gom cụm của phần phân tích chính là đầu vào E_Nhóm của phần làm giàu. |

Ngoài 6 bài tập: **Thực hành Lab 3** (thư mục `ThucHanh/`) nộp Thuyết minh hoàn chỉnh 13 mục, gồm `ThuyetMinh` (PDF + DOCX), `DataInventory.xlsx`, Code, Slides, PhanCong.

---

## 14. Lịch 8 tuần

| Tuần | Thời gian | Mục tiêu | Việc chính theo người | Mốc nghiệm thu |
|---|---|---|---|---|
| **T0** | 02–06/12 | Khởi động | Cả nhóm: đọc plan; Kiệt là nhóm trưởng. **Lên:** tải 2 nguồn thô, kiểm tra giấy phép và nguồn gốc nhãn, đếm số dòng/cột. **Kiệt:** tạo repo GitHub riêng tư và Drive, đẩy cây thư mục, khung `src/` (paths, config, logger). **Plan.xlsx:** Hải chuyển 9 bài có sẵn và các bài đã tái lập vào (đánh dấu "đã có"); Khánh, Hải mỗi người ≥ 4 bài kinh điển Tầng 2; Lên ≥ 3 bài nguồn dữ liệu/CLDL; Kiệt bắt đầu bảng làm giàu. | Cây thư mục và repo; dữ liệu thô có hash |
| **T1** | 07–13/12 | Dữ liệu + bài toán | **Lên:** `build_dataset` (lược đồ, khử trùng, audit rò rỉ), **khoá split**, từ điển dữ liệu, EDA ≥ 8 hình. **Khánh:** 2 baseline Tầng 2 trên val; khảo sát paper Tầng 2 nhánh ML/DL. **Hải:** khảo sát paper Tầng 2 nhánh Transformer/LLM; dựng notebook Kaggle. **Lâm:** **harness đánh giá xong đầu tuần** (độ đo, bootstrap theo nhóm, nhật ký), mọi baseline dùng chung; baseline Tầng 1 trên val; rà soát các bản tái lập Tầng 1 cũ; **đề xuất ngưỡng chấp nhận** từ số val của baseline, ghi vào PRE_REGISTRATION. **Kiệt:** khảo sát ≥ 12 bài về làm giàu, lập bảng ngang/dọc. **Kiệt (nhóm trưởng)** + cả nhóm: Thuyết minh v1, duyệt ngưỡng chấp nhận do Lâm đề xuất, nộp cô. | Split đã khoá hash; Thuyết minh v1; baseline val |
| **T2** | 14–20/12 | CLDL + ML/DL | **Lên:** Bước 4 (rule, 6 khía cạnh, 4 cải thiện, AccTEMPO; Accuracy dùng OOF baseline của T1). **Khánh, Hải:** **chốt danh sách phương pháp Tầng 2** từ khảo sát (bảng 6.2), bắt đầu tái lập, viết phiếu tái lập. **Lâm:** **chốt danh sách Tầng 1** (bảng 6.3), chạy lại các bản cổ điển/ML trên split mới, bổ sung họ còn thiếu. **Hải:** chạy lại các bản Tầng 1 họ Transformer trên split mới. **Lâm:** pipeline 2 tầng v0. **Khánh:** Bước 2 (kiến trúc 7 thành phần, chọn Delta, star schema, KPI); nếu T2 quá dày thì dời sang đầu T3, vì dashboard đến T4 mới cần. **Kiệt:** shortlist ứng viên E kèm lập luận; thiết kế cổng G1–G4 và các đối chứng, viết vào pre-registration. | Báo cáo CLDL trước/sau; ≥ 3 phương pháp mỗi tầng có số val |
| **T3** | 21–27/12 | Bước 5 + Transformer | **Lên:** gom cụm/ngoại lai và đánh giá 4 góc; bàn giao kết quả cụm (OOF) cho Kiệt. **Khánh, Hải:** tái lập xong các phương pháp Tầng 2 đã chốt, tinh chỉnh; **Hải:** khung Hướng 2 dự phòng. **Lâm:** xong các phương pháp Tầng 1 bổ sung; chọn τ trên OOF; so sánh phẳng và 2 tầng. **Lên** (làm giàu): thử nhanh ứng viên E; sinh dữ liệu dọc qua cổng G2. **Kiệt:** E_Nhóm, E_HQ (OOF); **chốt E1, E2** kèm giả thuyết cơ chế. | **M-SOTA:** mỗi tầng ≥ 4 họ phương pháp, có bảng so sánh val |
| **T4** | 28/12–03/01 | Làm giàu + ổn định | **Khánh, Hải:** 5 seed cho top-2 Tầng 2. **Lâm:** 5 seed cho top-2 Tầng 1; pipeline cuối v1; **demo Giai đoạn A, A1–A6**. **Khánh:** dashboard BI v1 (KPI + trang BI CLDL). **Lên** (làm giàu): tăng cường không cổng; H0–H3 (5 seed, val) qua cổng G1–G4; đối chứng xáo trộn và nhân bản. **Kiệt:** D0–D3 (5 seed, val), kết luận Bước 5; viết Ch.2 (công trình liên quan, lý thuyết làm giàu); chuẩn bị khung phân tích vì sao. | Kết luận Bước 5 (val); demo A1–A6 |
| **T5** | 04–10/01 | Phân tích lỗi + **quyết định H1/H2** + đóng băng | **Cả nhóm:** phân tích lỗi trên val, giải thích mô hình. **Khánh:** kế hoạch giám sát, ≥ 4 chế độ lỗi, cơ chế huấn luyện lại, trang Giám sát; demo A7 (BI CLDL). **Lâm:** giá trị nghiệp vụ. **Kiệt:** kiểm chứng giả thuyết trên kết quả của Lên ("lợi ở đâu, vì sao"). **Cuối tuần:** quyết định Hướng 1 hay Hướng 2; **đóng băng PRE_REGISTRATION**. | Pre-registration có hash; demo A7 |
| **T6** | 11–17/01 | **Đọc test 1 lần** + demo đủ | **Lâm:** chạy `90_final_test.py` 1 lần; tạo `so_lieu_chot.json`. **Cả nhóm:** sinh bảng và hình từ số liệu chốt; demo A5 khớp 100%; demo Giai đoạn B; viết chương báo cáo. | Số liệu chốt; demo A1–A9 đạt |
| **T7** | 18–24/01 | Hồ sơ | **Kiệt:** tái lập trên máy sạch (clone, cài, chạy notebook 01–08 không lỗi, chạy demo). Báo cáo 30–50 trang (DOCX + PDF); slide (PPTX + PDF); **Hải:** video demo dự phòng; video thuyết trình đủ thành viên; tập dượt; hỏi đáp thử. | Hồ sơ hoàn chỉnh |
| **T8** | 25–31/01 | Dự phòng + nộp | Sửa lỗi phát sinh, nộp Drive, báo cáo trước lớp. | Nộp |

> Ngày báo cáo chính thức do nhóm trưởng chốt; dời mốc T6–T8 theo ngày đó. **Không** dời T5, vì đó là mốc đóng băng trước khi đọc test.

---

## 15. Cây thư mục `DoAnFinal/`

```
DoAnFinal/
├── README.md                 [NỘP] giới thiệu, cài đặt, cách chạy, thành viên
├── 01_BaoCao/                [NỘP] báo cáo .docx + .pdf; chuong/ (nháp từng chương), hinh/, bang/
├── 02_Slides/                [NỘP] .pptx + .pdf
├── 03_SourceCode/            [NỘP]
│   ├── README.md, requirements.txt (ghim phiên bản)
│   ├── configs/              data.yaml, tier1_*.yaml, tier2_*.yaml, enrich.yaml, seeds.yaml
│   ├── src/                  paths, data, quality, eda, mining, enrich (gồm H1), models/tier1, models/tier2,
│   │                         pipeline, eval, monitor, serve
│   ├── scripts/              00_build_dataset.py … 90_final_test.py, 91_collect_numbers.py
│   ├── kaggle/               notebook huấn luyện GPU (mỗi mô hình 1 file)
│   ├── notebooks/            01_…08_ theo từng bước; chỉ gọi src, không chép logic
│   ├── demo/                 app Streamlit (Dự đoán, Lô, Độ đo test, BI CLDL, Làm giàu, Giám sát)
│   └── tests/                kiểm rò rỉ, toàn vẹn split, khớp tiền xử lý train và serve
├── 04_Data/                  [NỘP phần mẫu] raw/ (chỉ để link + hash, không nộp), interim/, processed/,
│                             enriched/, sample/
├── 05_Model/                 [NỘP] tier1/, tier2/, pipeline/ + checkpoint_lock.json (SHA-256)
├── 06_Results/               [NỘP] so_lieu_chot.json, PRE_REGISTRATION.md, TEST_ACCESS_LOG.csv,
│                             nhat_ky_thuc_nghiem.csv, b2_…/ b3_…/ b4_…/ b5_…/ b6_…/ b7_…/ b8_…/ h1_nang_cao/
├── 07_Demo/                  [NỘP] video dự phòng, kịch bản demo
├── 08_QuanLyNhom/            [NỘP] Thuyết minh, phân công + đánh giá, biên bản họp, khai báo công cụ AI,
│                             nhật ký thay đổi
├── KeHoach/                  [NỘI BỘ] plan này, checklist tuần
├── BaiTap/                   [NỘI BỘ / nộp lớp] 6 bài tập
├── ThucHanh/                 [NỘI BỘ / nộp lớp] Lab 1–3, Đề xuất đề tài, Thuyết minh nháp
└── TaiLieu/                  [NỘI BỘ] tài liệu môn (đã có); NotebookGV/ (6 notebook của giảng viên + README)
```

**Quy tắc:** thư mục có số `01`–`08` cùng `README.md` là hồ sơ nộp. Thư mục không đánh số là nội bộ. **Không tạo `09_NangCao`**: phần nâng cao nằm trong các thư mục chuẩn (xem mục 1, dòng 9).

---

## 16. Quy ước tái lập và liêm chính

- **Seed: mọi thứ dùng 317.** Gồm: chia tập và chia fold, mọi lượt huấn luyện đơn (kể cả mô hình cuối dùng cho test và demo), tinh chỉnh siêu tham số (sampler Optuna), bootstrap, thuật toán có ngẫu nhiên (KMeans, GMM, IsolationForest, UMAP, MinHash), xáo trộn ở đối chứng, sinh dữ liệu tăng cường.
  - **Ngoại lệ 1:** các lượt **chạy 5 seed** để đo độ ổn định (top-2 mỗi tầng, D0–D3 Bước 5, H0–H3 Hướng 1) dùng 2026, 2027, 2028, 2029, 2030.
  - **Ngoại lệ 2 (đã chốt 03/12/2026):** sinh dữ liệu tăng cường bằng LLM qua CLI không đặt seed được, nên **sinh một lần rồi đóng băng file kết quả bằng SHA-256**; pipeline chỉ đọc file đã đóng băng (mục 9.5).
  - Khai báo trong `configs/seeds.yaml`: `default: 317`, `stability: [2026, 2027, 2028, 2029, 2030]`. Code luôn đọc seed từ file này, không gõ số trực tiếp.
  - Thấy chỗ nào không áp được rule này thì **báo nhóm trưởng trước khi chạy**, ghi vào `nhat_ky_thay_doi.md`.
- **Đường dẫn:** chỉ dùng `src.paths.ROOT`, xác định bằng `Path(__file__).resolve()`. Cấm đường dẫn tuyệt đối.
- **Dữ liệu:** chỉ đọc qua `load_split(name)`, hàm này kiểm SHA-256 với `04_Data/processed/HASHES.json`.
- **Nhật ký thực nghiệm** (`06_Results/nhat_ky_thuc_nghiem.csv`). Mỗi lượt chạy 1 dòng, gồm các cột: `run_id, ngay, nguoi, buoc, tang, mo_hinh, phien_ban_du_lieu, hash_du_lieu, seed, sieu_tham_so, tap_danh_gia{oof,val,test}, macro_f1, f1_tung_lop, notebook, checkpoint_sha256, ghi_chu, duong_dan_artifact`.
- **Số liệu duy nhất:** `06_Results/so_lieu_chot.json`. Bảng trong báo cáo, slide và demo đều sinh từ file này bằng script. **Không gõ tay số liệu.**
- **Mọi con số phải có notebook chứng minh, đã lưu sẵn output.** Mỗi thông số và kết quả (siêu tham số đã chọn, τ, ngưỡng chấp nhận, độ đo, kết quả CLDL, kết quả gom cụm, kết quả làm giàu) và **mỗi lượt huấn luyện** phải có một notebook chạy hết từ đầu đến cuối, **giữ nguyên output** (bảng, hình, log huấn luyện, số liệu):
  - notebook theo bước để ở `03_SourceCode/notebooks/`, notebook huấn luyện GPU để ở `03_SourceCode/kaggle/`; notebook gọi code trong `src/`, không chép logic;
  - không xoá output trước khi commit; trên Kaggle dùng *Save Version → Save & Run All* rồi tải file `.ipynb` có output về repo;
  - tinh chỉnh siêu tham số (ví dụ Optuna): notebook lưu toàn bộ các lượt thử và lý do chọn bộ cuối;
  - nhật ký thực nghiệm có thêm cột `notebook` trỏ tới notebook đó;
  - số nào không có notebook chứng minh thì **không được** đưa vào `so_lieu_chot.json`, báo cáo, slide hay demo.
- **Lưu checkpoint khi huấn luyện:**
  - lưu checkpoint định kỳ (mỗi epoch hoặc mỗi N bước) và checkpoint tốt nhất theo val; kèm trạng thái optimizer, scheduler và seed để **chạy tiếp được** khi Kaggle ngắt phiên;
  - checkpoint tốt nhất và checkpoint cuối đưa lên Drive hoặc Hugging Face (riêng tư); ghi SHA-256 cùng `run_id` vào `05_Model/checkpoint_lock.json`;
  - notebook đánh giá và `90_final_test.py` chỉ **nạp checkpoint đã khoá hash**, không huấn luyện lại.
- **Khai báo công cụ AI:** `08_QuanLyNhom/khai_bao_cong_cu_AI.md`, gồm ngày, người, công cụ, dùng cho phần nào, đã kiểm chứng ra sao. File này đưa vào phụ lục báo cáo.
- **Nhật ký thay đổi so với Thuyết minh:** `08_QuanLyNhom/nhat_ky_thay_doi.md`. Mọi thay đổi về bài toán, dữ liệu hoặc phạm vi phải được cô chấp thuận.
- **Git:** thư mục hiện chưa phải git repo. Kiệt tạo và quản lý repo GitHub **riêng tư** cho mã nguồn và tài liệu. Trọng số mô hình và dữ liệu lớn để trên Drive hoặc Hugging Face (riêng tư), trong repo chỉ có link và hash.
- **Bảo mật:** không commit khoá API, token, email. Chạy quét bí mật trước khi nộp.

---

## 17. Bố cục báo cáo và slide

### 17.1 Báo cáo (30–50 trang; A4; Times New Roman 13; giãn dòng 1,5; lề trái 3 cm, các lề khác 2 cm)

| Phần / Chương | Người viết chính | Số trang |
|---|---|---|
| Phần đầu: Bìa chính & bìa phụ (mẫu UIT), Lời cảm ơn, Nhận xét GV (để trống), Mục lục, Danh mục bảng/hình/từ viết tắt, Bảng phân công & đánh giá nhóm | Kiệt (tự động dựng qua `92_build_bao_cao_cuoi_ky_docx_pdf.py`) | *(đánh số La Mã `i, ii...`, không tính vào 30–50 trang)* |
| 1. Tổng quan (bối cảnh, 5 thành phần bài toán, phạm vi, đóng góp, bố cục) | Kiệt + Lâm | 4 |
| 2. Cơ sở lý thuyết và công trình liên quan (nguyên lý, ưu/nhược, độ phức tạp, ≥ 5 công trình so sánh, lý thuyết làm giàu & Hướng 2) | Mỗi người phần phương pháp của mình; Kiệt tổng hợp | 8 |
| 3. Dữ liệu (nguồn, từ điển, CLDL 6 khía cạnh, tiền xử lý, EDA) | Lên | 8 |
| 4. Phương pháp đề xuất (2 tầng, Tầng 1, Tầng 2, làm giàu Bước 5, Hướng 1 đóng có bằng chứng & Hướng 2 `SYS-05 C5-M2_cal`, kịch bản thực nghiệm) | Lâm, Khánh, Hải, Lên, Kiệt | 8 |
| 5. Kết quả thực nghiệm và bàn luận (so sánh trên `so_lieu_chot.json`, ổn định 5 seed, phân tích lỗi, giải thích mô hình, giá trị nghiệp vụ, đối chiếu ngưỡng KPI) | Lâm tổng hợp; mỗi người phần mình | 10 |
| 6. Ứng dụng và triển khai (demo A1–A9, kiến trúc 7 thành phần, BI, giám sát PSI, 6 chế độ lỗi, rủi ro, thiên lệch, quyền riêng tư) | Lâm (demo, rủi ro, thiên lệch, quyền riêng tư); Khánh (kiến trúc dữ liệu lớn, BI, giám sát, chế độ lỗi) | 5 |
| 7. Kết luận và hướng phát triển | Kiệt | 2 |
| Tài liệu tham khảo (≥ 10 tài liệu, chuẩn IEEE nhất quán toàn báo cáo) | Kiệt + cả nhóm | — |
| Phụ lục: hướng dẫn cài đặt & chạy, cấu trúc mã nguồn, nhật ký thực nghiệm, nhật ký thay đổi so với Thuyết minh (đổi S1 `v0→v1`, chốt Hướng 2), khai báo công cụ AI | Lâm + cả nhóm | — |

### 17.2 Slide (bố cục 10 mục của cô; mỗi thành viên trình bày một phần)

| Mục | Người trình bày |
|---|---|
| 1. Bìa, bối cảnh doanh nghiệp, bài toán & mục tiêu | Kiệt |
| 2. Dữ liệu, CLDL 6 khía cạnh & tiền xử lý | Lên |
| 3. Phân tích & Làm giàu Bước 5 (`D0–D3`) + kết quả đóng Hướng 1 (`G1–G4`) | Kiệt + Lên |
| 4. Phương pháp: kiến trúc 2 tầng, Tầng 1 (`DeBERTa-v3`) & Tầng 2 (`ML/DL`, `Qwen2.5-3B` Hướng 2 `M1/M2`) | Lâm, Khánh, Hải |
| 5. Kết quả thực nghiệm chốt `TEST` (`SYS-05 = 0,92651`, `FPR = 5,06%`), ổn định 5 seed & phân tích lỗi | Lâm, Hải |
| 6. Giá trị nghiệp vụ & Demo chương trình chạy thật (`A1–A9`, `< 3` phút) | Lâm |
| 7. Kiến trúc dữ liệu lớn, BI 7 thành phần & kế hoạch giám sát PSI | Khánh |
| 8. Kết luận, hạn chế, hướng phát triển & phân công nhóm | Kiệt |

---

## 18. Rủi ro và phương án dự phòng

| Rủi ro | Mức độ | Biện pháp |
|---|---|---|
| Hết quota GPU Kaggle | Cao | 5 tài khoản × 30 giờ/tuần, xếp lịch GPU theo tuần. Chọn cấu hình gọn cho phương pháp đã chốt (max_len vừa đủ, fp16, LoRA nếu dùng LLM); cache embedding và xác suất OOF. |
| Tầng 2 chạm trần khi chỉ dùng văn bản | Cao | Thêm metadata và stacking. Ngưỡng chấp nhận đặt dựa trên baseline val. Báo cáo cả bản chỉ văn bản. |
| Hướng 1 không có lợi | Trung bình | Mốc quyết định T5, chuyển sang Hướng 2. Kết quả âm vẫn báo cáo. |
| Nhãn S1 phụ thuộc VP (rò rỉ do cách gán nhãn) | Trung bình | Kiểm tra nguồn gốc nhãn ở T0; luôn báo cáo Tầng 2 chỉ văn bản. |
| Rò rỉ chưa phát hiện | Trung bình | Probe s_leak bắt buộc trước khi huấn luyện; `pytest` kiểm rò rỉ. |
| Số liệu lệch giữa báo cáo, slide, demo | Trung bình | Một nguồn số liệu duy nhất (`so_lieu_chot.json`) + trang demo A5. |
| Thành viên trễ hoặc nghỉ | Trung bình | Cặp dự phòng; nhật ký công việc hằng tuần. |
| Demo quá 3 phút hoặc lỗi tại lớp | Trung bình | Nạp sẵn mô hình, cache, chạy thử trên máy trình chiếu; video dự phòng. |
| Tăng cường làm review người "giống AI" | Trung bình | Cổng G2 (kiểm p_AI của Tầng 1). |
| Giấy phép dữ liệu không rõ | Thấp | Ghi rõ nguồn, chỉ dùng cho học thuật, chỉ nộp dữ liệu mẫu kèm link. |

---

## 19. Checklist "điểm gần tuyệt đối" (đối chiếu `DS317_Yeu_cau_noi_dung_do_an.pdf`)

| Yêu cầu | Sản phẩm chứng minh | Người | Tuần |
|---|---|---|---|
| B1: 5 thành phần; loại bài toán KPDL; người dùng cuối; quyết định nghiệp vụ | Mục 2; Thuyết minh; Ch.1 | Kiệt | T1 |
| B2: sơ đồ 7 thành phần + bảng công nghệ; chọn Delta có lập luận | `06_Results/b2_*`; Ch.6 | Khánh | T2 |
| B2: star schema (1 fact + ≥ 3 chiều); 3–5 KPI; dashboard | DDL, KPI.csv, trang BI | Khánh | T2–T4 |
| B3: phân loại dữ liệu; từ điển dữ liệu; EDA ≥ 5 hình có nhận định | `b3_eda/`; Ch.3 | Lên | T1 |
| B3: kế hoạch tiền xử lý (phát hiện – hành động – lý do); ground truth (nhãn có sẵn, nêu lý do không cần đo κ); chia tập chống rò rỉ | Bảng tiền xử lý; HASHES | Lên | T1 |
| B4: rule + 6 khía cạnh ở mức hạt; theo bảng/phiên bản/lô; ≥ 1 cải thiện, đo trước/sau | `b4_cldl/`; trang BI A7 | Lên | T2 |
| Cơ bản: AccTEMPO (khuyến khích) | `b4_cldl/acctempo*` | Lên | T2, T4 |
| Cơ bản: điền khuyết + tăng cường + làm giàu | Mục 7.4, 8.2; tăng cường không cổng | Lên (điền khuyết, tăng cường); Kiệt (làm giàu) | T2–T4 |
| B5: gom cụm + ngoại lai; khung 5 tiêu chí; đánh giá 4 góc | `b5_*` | Lên | T3 |
| B5: Raw và Raw + làm giàu (4 ngữ cảnh), kết luận có ích hay không | `b5_*/raw_vs_enriched` | Kiệt | T4 |
| B6: phân loại phương thức học; ≥ 3 phương pháp + baseline (mỗi tầng); 5 tiêu chí; tinh chỉnh; nhật ký | Mục 6; `nhat_ky_thuc_nghiem.csv` | Khánh, Hải, Lâm | T1–T4 |
| Cơ bản: phương pháp SOTA có trích dẫn | Bảng chốt 6.2, 6.3; phiếu tái lập; Ch.2 | Khánh, Hải, Lâm | T2 (chốt), T3 (tái lập xong) |
| B7: độ đo có công thức; độ đo chính và ngưỡng chốt trước | Thuyết minh; `PRE_REGISTRATION.md` | Lâm | T1, T5 |
| B7: kịch bản thực nghiệm; bảng so sánh; ổn định 5 seed; phân tích lỗi; giá trị nghiệp vụ | `b7_*`; Ch.5 | Lâm + cả nhóm | T4–T6 |
| B8: kế hoạch giám sát; ≥ 4 chế độ lỗi; cơ chế huấn luyện lại | `b8_*`; Ch.6 | Khánh | T5 |
| B8: demo A1–A9 | `03_SourceCode/demo`; `07_Demo` | Lâm, A, B, E; C (video dự phòng) | T4–T6 |
| Nâng cao H1: phương pháp cải thiện CLDL mới, chứng minh có lợi thật (không do may mắn) và hiểu vì sao, có demo | `h1_nang_cao/`; trang Làm giàu | Lên (thực hiện), Kiệt (nghiên cứu, giải thích) | T2–T6 |
| Hồ sơ nộp: báo cáo, slide, video, mã nguồn + README + requirements, dữ liệu mẫu, mô hình, nhật ký, phân công | `01`–`08` | Cả nhóm | T7 |
| Tái lập: seed cố định; số liệu khớp; chạy lại được | Chạy trên máy sạch T7 | Kiệt | T7 |
| Báo cáo: ≥ 10 tài liệu, ≥ 5 công trình so sánh; đúng định dạng; phụ lục đủ | Ch.2; phụ lục | Kiệt + cả nhóm | T7 |
| Rubric: Phân tích dữ liệu 15%, Phương pháp 15%, Thực nghiệm 15% | Ch.3, Ch.4, Ch.5 viết dày nhất | — | T6–T7 |

---

## 20. Việc cần làm ngay (tuần 0: 02–06/12)

1. Kiệt là nhóm trưởng; tạo nhóm chat và lịch họp cố định (ví dụ tối Chủ nhật).
2. **Kiệt:** tạo repo GitHub riêng tư và thư mục Drive; đẩy cây thư mục mục 15; mời cả nhóm vào.
3. **Lên:** tải 2 nguồn thô về `04_Data/raw/`; ghi hash, giấy phép, ngày truy cập; đếm lại số dòng/cột; tìm hiểu nguồn gốc nhãn Giả của S1.
4. **Kiệt:** dựng khung `src/` (paths, config, logger), `requirements.txt`, `.gitignore`. `load_split` do Lên viết cùng lúc khoá split (T1); khung độ đo do Lâm viết trong harness đánh giá (T1).
5. **Plan.xlsx** (mục 6.0): Hải chuyển 9 bài trong `Tài nguyên/paper/` và các bài đã tái lập ở đồ án cũ vào, đánh dấu "đã có"; Khánh, Hải bắt đầu bài kinh điển Tầng 2; Lên ≥ 3 bài về nguồn dữ liệu và CLDL; Kiệt làm bảng khảo sát làm giàu.
6. **Kiệt (nhóm trưởng):** khung Thuyết minh 13 mục; chốt ngày báo cáo chính thức.

## 21. Điểm còn mở, cần chốt

Đã chốt ngày 02/12, không cần hỏi cô: ngang = thêm cột; kiến trúc 2 tầng thuộc Cơ bản; tiêu chí Hướng 1 (mục 9.1); công cụ tăng cường theo mặc định (mục 0).

Còn mở:
1. Ngày báo cáo chính thức (nhóm trưởng chốt).
2. Có dùng LLM (sinh qua CLI) để tăng cường hay không. Chốt sau; nếu dùng thì theo đúng mục 9.5.
3. Số cụ thể của ngưỡng chấp nhận: Lâm đề xuất cuối T1 từ baseline val, nhóm trưởng duyệt.
4. Dùng S2-OR làm lớp "Người" chỉ cho Tầng 1, không đưa vào tập 3 lớp.

---

## Tài liệu tham khảo dự kiến (kiểm lại BibTeX trên Google Scholar theo `Instruction-Review-Ref.md`)

- **Dữ liệu và bài toán:** Ott et al. (2011, ACL); Mukherjee et al. (2013, ICWSM); Salminen et al. (2022, JRCS); Zhao et al. (2025, JRCS).
- **Phương pháp Tầng 1:** lấy từ danh sách đã chốt sau khi Lâm rà soát các bản tái lập cũ (mục 6.3). Đồ án cũ có trích dẫn các bài như CoCoNUTS (Chen et al., 2025), DeBERTaV3 (He et al., 2023) và các detector zero-shot (GLTR, DetectGPT, Fast-DetectGPT, Binoculars); giữ bài nào tuỳ kết quả rà soát.
- **Phương pháp Tầng 2:** **điền sau khảo sát** (Khánh, Hải, mục 6.2).
- **Làm giàu và tăng cường:** điền sau khảo sát của Kiệt (mục 9.2). Một số bài nền có thể dùng: Sennrich et al. (2016, back-translation); Wei & Zou (2019, EDA); Kobayashi (2018, contextual augmentation).
- **CLDL, phân tích, giải thích:** Nguyen et al. (2027, IP&M, TEMPO-DQ); Liu et al. (2008, IsolationForest); Breunig et al. (2000, LOF); McInnes et al. (2017, HDBSCAN); Lundberg & Lee (2017, SHAP).
