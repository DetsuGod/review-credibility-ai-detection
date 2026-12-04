# Bước 4 — Đo lường, cải thiện và giám sát CLDL (task 21)

- **Người làm:** Lên. **Ngày:** 04/12/2026. **Mục plan:** 7.1–7.4. **Chuẩn công thức:** Notebook GV C4.
- **Tái lập:** `$env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/03_cldl.py` (khoảng 11 phút, CPU, seed 317). Notebook `03_SourceCode/notebooks/04_cldl.ipynb` đọc kết quả và kiểm lại các bước tính tay.
- **Dữ liệu:** chỉ đọc train/val qua `load_split` (có kiểm hash), **không mở test**.
- **Mã:** `03_SourceCode/src/quality/` (`dq.py`: 6 khía cạnh, cải thiện; `acctempo.py`). Test: `tests/test_quality.py` (10 test, có đối chiếu số tính tay C4 slide 25 và bài 3).

## 1. Hạt dữ liệu, bộ quy tắc, phiên bản

- **Hạt:** 1 review. **Bộ quy tắc:** [`QUALITY_RULES.csv`](QUALITY_RULES.csv), 21 quy tắc, giữ format cũ (Mã – Khía cạnh – Cột – Tiêu chí – Công thức – Ngưỡng – Mức độ – Hành động). Thêm Q-19 (rò rỉ theo nhãn, `s_leak`), Q-20 (kịp thời của nguồn sinh), Q-21 (nghi sai nhãn bằng confident learning).
- **Phiên bản:**
  - **V0** = thô sau khi đưa về lược đồ hợp nhất (90.253 dòng);
  - **V1** = V0 + chuẩn hoá văn bản + hài hoà category (90.253);
  - **V2** = V1 + khử trùng chính xác/gần, bỏ nhóm mâu thuẫn nhãn (= các dòng của `dataset_t10`, 89.337) + **định tuyến 2 tầng** (Tầng 1 chỉ nhận văn bản).
- **Quy ước tính:** điểm hạt trong [0; 1]; điều kiện không áp dụng cho dòng thì bỏ khỏi mẫu số (C4 §9); điểm bảng = trung bình các hạt áp dụng.

### 1.1 Thay ví dụ VP dựa trên số liệu thăm dò (thay_doi_so_voi_plan.md dòng 8)

S1 mới không có VP. Plan dùng VP làm ví dụ cho Completeness, Validity, `s_leak` và cải thiện 1. Cột thay thế được chọn theo audit lối tắt của task 10 ([`b3_eda/s_leak.csv`](../b3_eda/s_leak.csv)) và EDA hình 4 của task 12 ([`b3_eda/BAO_CAO_EDA.md`](../b3_eda/BAO_CAO_EDA.md) mục `eda_04`), tóm tắt ở [`loi_tat_ngoai_chi_bao_thieu.csv`](loi_tat_ngoai_chi_bao_thieu.csv):

| Đặc điểm | AUC đoán nguồn | AUC đoán AI/Người (Tầng 1) | AUC đoán Thật/Giả (Tầng 2) |
|---|---|---|---|
| thiếu VP | 0,500 (hằng số) | 0,500 | 0,500 |
| thiếu tiêu đề | 0,993 | 0,848 | 0,509 |
| thiếu helpful/photos | 0,974 | 0,835 | 0,501 |
| category | 1,000 | 0,850 | 0,500 |
| quý đăng | 1,000 | **0,853** | **0,696** |

Tỷ lệ thiếu theo nhóm nhãn ([`ty_le_thieu_theo_nhan.csv`](ty_le_thieu_theo_nhan.csv)): S2 thiếu 100% tiêu đề/sản phẩm/ngày/helpful/photos; S1 thiếu 100% category; trong S1, `product_title` thiếu 27,2% ở Thật và 17,2% ở Giả.

Kết luận: "thiếu VP" không còn mang thông tin; các cờ thiếu tiêu đề, helpful/photos, category đóng đúng vai trò lối tắt nguồn mà VP có trong plan, nên được dùng cho Completeness và `s_leak`. **Quý đăng** (AUC 0,853 ở Tầng 1, 0,696 ở Tầng 2) là lối tắt mạnh nhất nhưng không phải chỉ báo thiếu, nên không nằm trong probe `s_leak` theo định nghĩa C4; nó được báo riêng ở bảng trên và đã bị cấm làm đặc trưng ở task 13/14.

## 2. Sáu khía cạnh ([`diem_6_khia_canh_theo_phien_ban.csv`](diem_6_khia_canh_theo_phien_ban.csv))

| Phiên bản | Completeness | Uniqueness | Timeliness | Validity | Accuracy | Consistency |
|---|---|---|---|---|---|---|
| V0 | 0,981 | 0,990 | 0,000 | 0,892 | 0,947 | 0,886 |
| V1 | 0,981 | 0,990 | 0,000 | 0,998 | 0,947 | 0,998 |
| V2 | 0,981 | 1,000 | 0,000 | 0,999 | 0,947 | 1,000 |

- **Timeliness (Q-20) = 0 là kết quả hợp lệ, không phải lỗi triển khai:**
  - *Công thức:* Pipino (C4 §2.9, `pipino_timeliness`): max(0; 1 − tuổi/độ biến động), s = 1.
  - *Áp dụng cho dòng nào:* chỉ 20.157 dòng lớp AI (S2-CG). Review người viết không có "nguồn sinh" để lỗi thời nên không áp dụng (NaN, bỏ khỏi mẫu số theo C4 §9). Vì vậy điểm bảng chính là điểm của lớp AI.
  - *Tuổi:* ngày đo (04/12/2026 ≈ 2026,92) − năm ra đời mô hình sinh. Lớp AI của S2 sinh bằng GPT-2 (Salminen et al., 2022), GPT-2 công bố 02/2019 (Radford et al., 2019) ≈ 2019,1. Tuổi = 7,8 năm.
  - *Độ biến động:* chu kỳ thế hệ LLM, lấy từ ngày công bố 3 thế hệ GPT: GPT-2 02/2019 → GPT-3 05/2020 (Brown et al., 2020) → GPT-4 03/2023 (OpenAI, 2023); khoảng cách 1,25 và 2,83 năm, trung bình ≈ 2,0 năm.
  - *Kết quả:* 1 − 7,8/2,0 = −2,9 → cắt về **0**. Độ nhạy: muốn Timeliness > 0 thì độ biến động phải > 7,8 năm; với 3, 5 năm vẫn bằng 0. Kiểm thử `test_timeliness_only_ai_rows` khẳng định điểm 0 chỉ rơi vào dòng AI.
  - *Ý nghĩa:* đây là **giới hạn đại diện của S2/GPT-2**: lớp AI phản ánh văn bản máy sinh thế hệ 2019, không đại diện cho LLM hiện đại. Không cải thiện nào trong mục 3 sửa được (Timeliness giữ 0 ở mọi bước); phải ghi ở phần giới hạn của báo cáo và Thuyết minh.
- **Accuracy:** (1) ánh xạ nhãn đúng đặc tả 100%; (2) confident learning trên OOF baseline ([`accuracy_cleanlab_theo_nhan.csv`](accuracy_cleanlab_theo_nhan.csv)). OOF được **tạo lại** vì file của task 13/14 không có trong repo; cấu hình y hệt (TF-IDF 1–2 gram, min_df 2, LR C=1, cùng cột `fold`), Macro-F1 khớp nhật ký: T1 0,9302; T2 0,6191.

| Tầng | Lớp | n | Bị baseline nghi ngờ | Accuracy |
|---|---|---|---|---|
| T1 | Người | 48.425 | 111 | 0,998 |
| T1 | AI | 14.109 | 188 | 0,987 |
| T2 | Thật | 9.135 | 3.231 | **0,646** (1 − tỷ lệ bị nghi ngờ) |
| T2 | Giả | 25.140 | 1.253 | 0,950 |

  **Phát hiện:** 35,4% dòng lớp Thật của S1 (3.231/9.135; cả Tầng 2: 4.484/34.275) **bị baseline OOF nghi ngờ** sai nhãn. Đây **không phải tỷ lệ nhãn sai thật**: cleanlab chỉ đánh dấu dòng mà xác suất OOF của baseline TF-IDF + LR (Macro-F1 0,62) mâu thuẫn mạnh với nhãn; baseline yếu đoán sai nhiều dòng khó, nên các dòng này bị đánh dấu dù nhãn có thể vẫn đúng. Con số chỉ cho thấy nhãn Tầng 2 cần kiểm tra, khớp rủi ro 1 của NGUON.md (nhãn S1 dựng ở mức sản phẩm). Chỉ đo, không sửa nhãn; danh sách và ví dụ ở [`nghi_sai_nhan_cleanlab.csv`](nghi_sai_nhan_cleanlab.csv). Gợi ý cho Tầng 2 (Khánh, Hải): báo cáo thêm điểm trên tập đã bỏ các dòng nghi sai như một phân tích độ nhạy. Muốn biết tỷ lệ sai thật cần mẫu kiểm toán do người gán (chưa có).
- **Theo nhãn** ([`diem_6_khia_canh_theo_nhan.csv`](diem_6_khia_canh_theo_nhan.csv)): Uniqueness thấp nhất ở S1-Thật (0,951 ở V0; trùng chính xác các câu ngắn như "Great"); Validity thô thấp nhất ở S1-Thật (0,840, do 2 khoảng trắng đầu dòng); Consistency thô của S2 = 0,75 vì category còn hậu tố `_5`.
- **Theo nguồn:** [`diem_6_khia_canh_theo_nguon.csv`](diem_6_khia_canh_theo_nguon.csv).
- **Q-07:** không có văn bản chuẩn hoá nào xuất hiện ở hai tập khác nhau, không có `review_id` trùng (đối chiếu `row_hashes.csv.gz`; khử trùng làm trước khi chia).

### 2.1 Lô giả lập ([`cldl_theo_lo_gia_lap.png`](cldl_theo_lo_gia_lap.png))

Chia 10 lô theo thứ tự `review_id`. **Đây là lô giả lập**, dữ liệu không có trục thời gian nạp. Vì `review_id` bắt đầu bằng `S1_`/`S2_`, các lô đầu là S1 và các lô cuối là S2, nên biểu đồ theo lô thực chất cho thấy chênh lệch giữa hai nguồn (ví dụ Consistency V0 từ 0,996 xuống 0,750 ở lô S2). Sau cải thiện (V2), Uniqueness, Validity, Consistency phẳng ở mức ≈ 1; Completeness và Accuracy vẫn dao động theo nguồn (0,94–1,00 và 0,90–0,995). Trang giám sát dùng cùng hàm này cho lô thật.

## 3. Bốn cách cải thiện, đo trước/sau ([`truoc_sau_cai_thien.csv`](truoc_sau_cai_thien.csv), [`.png`](truoc_sau_cai_thien.png))

| Bước (cộng dồn) | Số dòng | Completeness | Uniqueness | Validity | Accuracy | Consistency |
|---|---|---|---|---|---|---|
| V0 thô | 90.253 | 0,981 | 0,990 | 0,892 | 0,947 | 0,886 |
| + (2) chuẩn hoá văn bản | 90.253 | 0,981 | 0,990 | **0,998** | 0,947 | 0,886 |
| + (4) hài hoà category | 90.253 | 0,981 | 0,990 | 0,998 | 0,947 | **0,998** |
| + (3) khử trùng gần + bỏ nhóm mâu thuẫn | 89.337 | 0,981 | **1,000** | 0,999 | 0,947 | **1,000** |
| + (1) điền khuyết tiêu đề (phân phối lớp Người) | 89.337 | **0,994** | 1,000 | 0,999 | 0,947 | 1,000 |

Timeliness giữ 0 ở mọi bước: không cải thiện nào sửa được tuổi của nguồn sinh, phải ghi là giới hạn.

**So sánh cách điền khuyết** ([`dien_khuyet_so_sanh.csv`](dien_khuyet_so_sanh.csv); `s_leak` = 1 − AUC của probe LR đọc độ dài tiêu đề/tên sản phẩm sau khi điền, nhãn y_t1, train):

| Cách | Completeness | s_leak |
|---|---|---|
| không điền | 0,982 | 0,148 |
| hằng số "(khong co)" | 0,994 | 0,175 |
| −1 | 0,994 | 0,153 |
| mode | 0,994 | 0,421 |
| rút theo phân phối lớp Người | 0,994 | **0,503** |
| định tuyến 2 tầng | 1,000 | **0,500** |

Cách điền thông thường làm Completeness đẹp lên nhưng vẫn để lộ nguồn (s_leak 0,15–0,18). Mode tốt hơn dự kiến (0,42) nhưng vẫn dưới 0,5. Chỉ rút theo phân phối lớp Người hoặc định tuyến mới đưa s_leak về ≈ 0,5. Hệ thống chọn **định tuyến** vì không tạo giá trị giả.

## 4. AccTEMPO ([`acctempo_cau_hinh.csv`](acctempo_cau_hinh.csv), [`acctempo_M2_M1.csv`](acctempo_M2_M1.csv), [`acctempo_mat_phang_chan_doan.png`](acctempo_mat_phang_chan_doan.png))

- **Bài toán:** Tầng 1 (AI = 1 / Người = 0). Train = train của task 11; với V0/V1 thêm các dòng bị khử trùng, đi theo phía của bản được giữ (theo `log_duplicates.csv`), và các dòng mâu thuẫn. Đánh giá trên **cùng** 13.402 dòng val cho cả 3 phiên bản.
- **Pha:** chọn **tiền tố văn bản 25/50/75/100%** thay vì P1–P4. Lý do từ dữ liệu: rating của S1 luôn là 5, VP không có, nên P2 (thêm rating) và P3 (thêm VP) không thêm thông tin. Tiền tố văn bản vẫn đúng ý "bằng chứng tích luỹ, quyết định sớm" (đọc một phần review đã phải ra quyết định). w_p = (0,4; 0,3; 0,2; 0,1).
- **Hội đồng mô hình:** LR, NB-SVM, LightGBM trên TF-IDF 1–2 gram. V0/V1 = một mô hình nhận mọi cột (văn bản + chỉ báo thiếu metadata + rating); V2 = định tuyến, Tầng 1 chỉ nhận văn bản.

| Phiên bản | Macro-F1 TB | S_perf | S_san+ | s_leak | s_eff | s_ent | M2 P1 → P4 | **M1** | Vùng |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 0,902 | 0,900 | 0,146 | 0,146 | 0,627 | 0,001 | 0,367 → 0,424 | **0,398** | 12/12 Q2 |
| V1 | 0,902 | 0,901 | 0,133 | 0,146 | 0,627 | 0,001 | 0,334 → 0,395 | **0,380** | 12/12 Q2 |
| V2 | 0,869 | 0,865 | 0,785 | 0,500 | 1,000 | 0,540 | 0,790 → 0,838 | **0,822** | 9 Q1, 3 Q2 |

**Đọc kết quả:**
- Chỉ nhìn hiệu năng thì V0/V1 "tốt hơn" V2 khoảng 3 điểm Macro-F1. AccTEMPO cho thấy điều ngược lại: hiệu năng đó đến từ lối tắt chỉ báo thiếu (s_leak 0,146 ≈ AUC probe 0,85) và mô hình quá tự tin (s_ent ≈ 0), nên cả 12 cấu hình rơi vào **Q2**. Đây là chế độ lỗi F1 của C4 và là ví dụ "rò rỉ lối tắt từ dữ liệu thiếu" trong slide.
- Plan dự đoán s_leak thô = 0 (AUC 1). Đo được **0,146**, không phải 0: lối tắt "thiếu metadata" tách được nguồn gần hoàn toàn, nhưng S2 còn lớp Người (OR), nên khi đoán AI/Người probe chỉ đạt AUC 0,85. Sau định tuyến s_leak = 0,5, đúng dự đoán.
- Độ đo truyền thống V1 và V2 gần bằng nhau (chênh ≤ 0,01 ở mọi khía cạnh) nhưng M1 cách nhau 0,44: đúng hiện tượng "độ đo truyền thống bão hoà, AccTEMPO vẫn phân biệt" của C4 §2.5.
- V1 có M1 thấp hơn V0 một chút (0,380 so với 0,398) dù Macro-F1 như nhau (0,902). Toàn bộ chênh lệch đến từ s_ent rất gần 0 ở cả hai (0,00082 và 0,00078), mà trung bình nhân khuếch đại tỷ lệ giữa hai số nhỏ. Đây là nhiễu của một chỉ số đã bão hoà, không kết luận là V1 kém hơn.

## 5. Bàn giao

- **Khánh (task 43, trang BI CLDL):** `from src.quality import score_quality, summarize, psi`. `score_quality(df, near_dup=False)` trả điểm 6 khía cạnh từng review; `summarize(scores, by="source")` ra điểm bảng; `psi(ref, cur)` so lô mới với lô tham chiếu. Có docstring và ví dụ.
- **Lên (task 29):** dùng V2 và danh sách nghi sai nhãn làm đầu vào cho phân tích ngoại lai.
- **Ghi vào `nhat_ky_thay_doi.md`:** pha AccTEMPO là tiền tố văn bản; s_leak thô đo được 0,146 thay vì 0.

## 6. Giới hạn

- Lô là giả lập và trùng với ranh giới nguồn.
- Accuracy dựa trên confident learning của baseline yếu, không có mẫu kiểm toán người gán.
- Độ biến động 2 năm lấy từ khoảng cách giữa 3 thế hệ GPT; đổi thành 3–5 năm thì Timeliness vẫn bằng 0 (tuổi 7,8 năm).
- AccTEMPO mỗi ô một lần chạy (seed 317), chưa có khoảng tin cậy.
