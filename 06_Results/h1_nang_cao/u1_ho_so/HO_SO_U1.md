# Hồ sơ U1 (E_Nhóm, Tầng 1): tài liệu để Kiệt xét lại E1

Người làm: Lên. Ngày: 05/12/2026. Trạng thái: **chờ Kiệt duyệt**.

## 0. Bối cảnh

- Task 36 không chốt E1/E2. Lý do với U1/U2: "chưa có bằng chứng thử nhanh đủ để chốt G3". Lúc đó U1 chưa có kết quả G1.
- Tình trạng hiện tại của U1 ở Tầng 1 (bộ cột bỏ 4 cột rating/nhãn):
  - **G3:** đạt. Kết quả task 38 nhánh không cổng: Δ +0,0086, CI dương, cùng chiều trên 5/5 fold, xáo trộn về 0.
  - **G4 PSI:** đạt.
  - **G1:** 0,745–0,774, nằm trong vùng phải giải thích (PR #33).
  - **Còn thiếu:** `S_san+` và giả thuyết cơ chế.
- Theo KE_HOACH §9.4, Hướng 1 đạt nếu **một** E qua đủ 4 cổng, vượt đối chứng, và giả thuyết cơ chế ghi trước được kiểm chứng.
- Hồ sơ này chuẩn bị ba phần để Kiệt quyết có mở lại task 36 cho U1 hay không:
  1. Đo `S_san+`.
  2. Kiểm tra phân định cho G1.
  3. Bản nháp giả thuyết cơ chế.
- Mục 1–3 được commit **trước** khi chạy. Phần 1 và 2 chạy ngay sau đó. Phần 3 **chưa chạy**: script kiểm chứng chỉ chạy sau khi Kiệt duyệt hoặc sửa giả thuyết, để giữ đúng quy trình "ghi trước rồi mới kiểm".

## 1. G4 phần `S_san+` (chốt cách đo trước)

- **Công thức:** AccTEMPO của Bước 4 (`src/quality/acctempo.py`, `config_row`).
  - `S_san+ = (s_nan · s_maj/jsd · s_ent · s_drift · s_eff · s_leak)^(1/6)`
- **Mô hình:** LightGBM giống task 38. Tầng 1, mọi dòng, seed 2026–2030. Chấm trên val.
  - Raw = `txt_score`.
  - Raw + U1 = `txt_score` + bộ cột Tầng 1 của U1.
- **Khác Bước 4:**
  - Chỉ dùng **một pha** (toàn văn bản), vì U1 tính trên toàn văn bản nên không cắt tiền tố được.
  - Chỉ dùng **một mô hình** (LightGBM) thay vì hội đồng 3 mô hình.
- **Các thành phần:**
  - `s_nan` theo xác suất dự đoán.
  - `s_maj/jsd` so với phân phối nhãn train.
  - `s_drift` so với phân phối nhãn val.
  - `s_ent` theo trung vị entropy chuẩn hoá.
  - `s_eff = 1` cho cả hai nhánh: đầu vào không có ô thiếu, vì U1 có 0 NaN.
  - `s_leak = 0,5` cho cả hai nhánh: Tầng 1 đã định tuyến nên không có chỉ báo thiếu (giống V2 ở Bước 4).
- **Luật đọc (chốt trước):**
  - Báo cáo **từng thành phần** và `S_san+` trung bình 5 seed của mỗi nhánh.
  - Nếu `s_ent` < 0,01 ở **cả hai** nhánh: ghi kết quả G4-`S_san+` là **"không phân biệt được"**, không ghi đạt hay trượt. Lý do: trung bình nhân bị một thành phần bão hoà chi phối, đúng như Bước 4 đã ghi ở V0/V1.
  - Ngược lại: **đạt** nếu `S_san+(Raw+U1) ≥ S_san+(Raw)` (PRE_REG §3.2).

## 2. Kiểm tra phân định cho G1 (chốt luật đọc trước)

- **Vấn đề:** probe đoán nguồn S1/S2 trong dòng Người đạt 0,745. Cách giải thích "cụm GMM bắt khác biệt chủ đề giữa S1 và S2" thực chất là **nhận diện nguồn**, đúng loại lối tắt mà G1 chặn.
- **Phép thử:**
  - Trong val, S2 có cả AI (3.024 dòng) lẫn Người (3.033), còn S1 toàn Người (7.345). Trong S2, biết nguồn không giúp đoán nhãn.
  - (a) Δ Macro-F1 (+U1 so với Raw) **chỉ trên các dòng S2 của val**. Trung bình 5 seed; CI95 ghép cặp theo `group_id` trên seed 2026.
  - (b) Thay đổi FPR (Người → AI) **chỉ trên các dòng S1 của val**. Trung bình 5 seed.
  - Cả hai dùng chung mô hình đã fit trên toàn bộ train như ở mục 1. Chỉ tách lúc chấm.
- **Luật đọc (chốt trước):**
  - **(a) có Δ > 0 và CI95 > 0:** U1 có lợi ngay trong một nguồn, nên phần lợi không đi qua việc nhận diện nguồn. Kết quả này ủng hộ lời giải thích bằng cơ chế nội dung.
  - **(a) có CI95 chứa 0 hoặc Δ ≤ 0, và FPR trên S1 giảm:** phần lợi đến từ việc nhận ra dòng S1 (toàn Người). U1 là **lối tắt nguồn**, và hồ sơ sẽ ghi thẳng như vậy cho Kiệt.
  - **Các trường hợp khác:** ghi "không kết luận được", kèm số liệu.

## 3. Bản nháp giả thuyết cơ chế (Kiệt duyệt hoặc sửa trước khi kiểm)

**Không dùng làm "dự đoán"** những gì đã thấy: Δ toàn val, FPR toàn val (task 31, 38), và tách theo nguồn (mục 2). Dự đoán dưới đây nhắm vào những phần **chưa ai xem**: nhóm độ dài, loại lỗi trong S2, và đếm ca được sửa / bị làm hỏng. Dự đoán của val chưa từng được lưu.

- **U1 gồm:**
  - Cụm và khoảng cách cụm KMeans/GMM trong không gian văn bản.
  - Điểm ngoại lai IsolationForest/LOF.
  - `len_log` và cờ IQR độ dài.
- **Cơ chế đề xuất:** `txt_score` (TF-IDF+LR) yếu nhất ở review ngắn, vì có ít n-gram. Vị trí cụm và độ ngoại lai cung cấp thông tin dạng "review này giống nhóm nào", không phụ thuộc số từ. Vì vậy U1 sẽ bù chủ yếu ở review ngắn.
- **Dự đoán kiểm được:**
  - **P1:** chia val thành 3 nhóm độ dài theo số từ, ngưỡng là phân vị 33/67 của train. Δ Macro-F1 ở nhóm **ngắn** lớn hơn Δ ở nhóm **dài**, và CI95 của hiệu (ngắn − dài) không chứa 0.
  - **P2 (điều kiện E không lợi):** ở nhóm **dài**, CI95 của Δ chứa 0.
  - **P3:** trong S2, số ca AI bị bỏ sót (AI → Người) được U1 sửa nhiều hơn số ca Người bị tố oan (Người → AI) được sửa. Nói cách khác, U1 chủ yếu tăng recall AI.
  - **P4:** trên toàn val, số ca được sửa ≥ 1,5 lần số ca bị làm hỏng. Đếm theo seed 2026, ngưỡng 0,5.
- **Đánh giá:** P1 và P2 đúng thì cơ chế được kiểm chứng. P3 và P4 chỉ bổ sung.
- **Script kiểm chứng:** `03_SourceCode/scripts/10_u1_kiem_gia_thuyet.py`. **Chưa chạy.** Chỉ chạy sau khi Kiệt ghi duyệt vào `nhat_ky_thay_doi.md`. Nếu Kiệt sửa giả thuyết thì sửa script tương ứng trước khi chạy.

---

*Từ mục 4 là kết quả của phần 1–2, thêm sau khi chạy (commit chốt cách đo: `c93dad6`). Phần 3 chưa chạy.*

- **Code:** `03_SourceCode/scripts/09_u1_san_va_g1.py`, `03_SourceCode/src/enrich/h1_t1.py`
- **Notebook:** `03_SourceCode/notebooks/08_u1_ho_so.ipynb` (giữ output)
- **Bảng:** `san_plus_tung_seed.csv`, `g1_phan_dinh_tung_seed.csv`, `u1_san_g1_ket_qua.json`

## 4. Kết quả

### 4.1 G4 phần `S_san+`: **TRƯỢT** theo luật đã chốt

| Nhánh | s_nan | s_maj/jsd | s_ent | s_drift | s_eff | s_leak | **S_san+** | S_perf | Macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| Raw | 1,000 | 1,000 | 0,0743 | 1,000 | 1,0 | 0,5 | **0,5776** | 0,9431 | 0,9437 |
| Raw + U1 | 1,000 | 1,000 | 0,0271 | 1,000 | 1,0 | 0,5 | **0,4882** | 0,9516 | 0,9523 |

*(Trung bình 5 seed.)*

- `s_ent` của cả hai nhánh đều ≥ 0,01, nên không rơi vào trường hợp "không phân biệt được". Theo luật mục 1: `S_san+(Raw+U1)` = 0,488 < 0,578 = `S_san+(Raw)`, tức **trượt**.
- Toàn bộ phần giảm đến từ `s_ent`. Thêm U1 làm mô hình tự tin hơn: trung vị entropy chuẩn hoá xa mức 0,5 hơn. Mọi thành phần khác gần như không đổi.
- **Ghi nhận cho Kiệt (không đề xuất đổi luật):** với Tầng 1, `s_ent` phạt mọi đặc trưng làm mô hình tự tin hơn. Vì vậy luật "`S_san+` không giảm" gần như chặn mọi E có lợi ở Tầng 1. U3 nhiều khả năng cũng trượt điều kiện này (chưa đo). Đây là hạn chế của luật, có thể nêu trong phần thảo luận của báo cáo. Không được dùng điểm này để nới G4 sau khi đã thấy kết quả.

### 4.2 Phép thử phân định G1: **ủng hộ lời giải thích bằng cơ chế nội dung**

| Nhánh | Macro-F1 chỉ trên S2 (6.057 dòng) | FPR chỉ trên S1 (7.345 dòng Người) |
|---|---|---|
| Raw | 0,9247 | 0,0094 |
| Raw + U1 | 0,9354 | 0,0072 |
| Δ | **+0,0107**, CI95 [+0,0073; +0,0168] | −0,0022 |

- Trong S2, nơi biết nguồn không giúp đoán nhãn, U1 vẫn tăng Macro-F1 với CI dương. Như vậy phần lợi của U1 **không** đi qua việc nhận diện nguồn.
- Theo luật mục 2, kết quả này ủng hộ lời giải thích bằng cơ chế nội dung. FPR trên S1 cũng giảm, nhưng không phải nguồn lợi chính.
- Kiệt có thể dùng bằng chứng này để chấp nhận G1 (vùng 0,70–0,90) cho U1.

## 5. Kết luận hồ sơ

- U1 ở Tầng 1:
  - **G1:** có bằng chứng ủng hộ (mục 4.2), chờ Kiệt chấp nhận.
  - **G3 và đối chứng xáo trộn:** đạt (task 38).
  - **G4 PSI:** đạt.
  - **G4 `S_san+`:** **trượt** theo luật đã đăng ký.
- Vì vậy **U1 không qua đủ 4 cổng**, nên không làm E1 được theo PRE_REG. Kết luận "Hướng 1 không đạt" ở task 36 và task 38 vẫn giữ nguyên.
- Phần 3 (giả thuyết cơ chế) không còn cần thiết, vì U1 đã trượt một cổng. Script `10_u1_kiem_gia_thuyet.py` để nguyên, chưa chạy. Chỉ chạy nếu Kiệt quyết định khác về G4.
