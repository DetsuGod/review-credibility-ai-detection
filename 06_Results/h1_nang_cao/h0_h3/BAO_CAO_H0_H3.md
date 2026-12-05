# Task 38 (thu gọn): Hướng 1 có cổng và không cổng sau khi task 36 không chốt E1, E2

Người làm: Lên. Ngày: 05/12/2026. Trạng thái phạm vi: **chờ Kiệt duyệt** (`08_QuanLyNhom/nhat_ky_thay_doi.md`).

## 0. Vì sao thu gọn

- **Mô tả gốc của task 38:** 2×2 H0 Raw, H1 +E1, H2 +E2, H3 +E1+E2, mỗi cấu hình chạy có cổng và không cổng, 5 seed, kèm đối chứng.
- **Kết luận task 36 (PRE_REG §4.1):** không chốt E1, E2.
  - U3 trượt G1 (probe y_t1 0,933).
  - U5 trượt G2.
  - U1, U2, U4 chưa có G3 dương.
  - Không đưa U3/U4/U5 vào H0–H3 chính thức.
- **Hệ quả:** nếu giữ nguyên mô tả gốc thì task 38 không chạy được. Task 50 (quyết định Hướng 1 hay Hướng 2) và task 53 (trang Làm giàu) lại cần kết quả task 38.
- **Cách xử lý:** task 38 vẫn làm, với hai nhánh:
  - **Nhánh có cổng (chính thức):** không ứng viên nào qua đủ G1–G4, nên hệ có cổng chính là H0 = Raw. Đây là kết quả âm của Hướng 1, làm đầu vào cho luật của task 50 ("không đạt thì chuyển Hướng 2"). Quyết định cuối vẫn thuộc Kiệt và Lâm.
  - **Nhánh không cổng (tham khảo, không chính thức):** bước 1 của task 38 gốc yêu cầu bản này làm mốc so sánh với bản có cổng. Nhánh này cho thấy nếu bỏ qua cổng thì sẽ tuyên bố được gì, và cổng đã chặn những gì.
- **Không làm:**
  - 2×2 ở Tầng 2, vì Tầng 2 không có hai ứng viên ngang nào có Δ thử nhanh dương.
  - Lọc U3 theo từng cột để cứu G1, vì như vậy là diễn giải lại luật sau khi đã thấy kết quả, trái §4.1.
  - Tính `S_san+`.

## 1. Thiết kế chốt trước khi chạy

Mục này được commit **trước** khi chạy script `08_h0_h3_thu_gon.py`. Số liệu ở mục 2 trở đi chỉ được thêm sau đó.

### 1.1 Cố định chung

- **Dữ liệu:** split_t11, train và val; không mở test.
- **Mô hình:** LightGBM giống hệt task 31 (300 cây, lr 0,05, num_leaves 31, subsample 0,8, colsample 0,8).
- **Raw:** giống task 31.
  - Tầng 1 dùng `txt_score`: TF-IDF+LR, OOF theo fold trên train; val chấm bằng mô hình fit trên toàn train.
  - Tầng 2 dùng `txt_score` cộng 6 cột meta S1.
- **Seed:** 2026–2030 (`configs/seeds.yaml`, stability).
- **CI95:** bootstrap ghép cặp theo `group_id`, B = 2000, seed 317, chạy qua `run_contexts`. Lưu ý: runner chỉ bootstrap dự đoán của **seed đầu (2026)** so với Raw ở seed 2026, không dùng trung bình 5 seed. Báo cáo ghi đúng như vậy.

### 1.2 Danh sách ngữ cảnh (cố định)

**Tầng 1 (mọi dòng, AI/Người): 2×2, E1 = U3, E2 = U1 (bộ cột Tầng 1)**

Tầng 1 là tầng duy nhất có hai ứng viên dương ở bước thử nhanh.

| Mã | Ngữ cảnh |
|---|---|
| H0 | Raw |
| H1 | +U3 |
| H2 | +U1 (bỏ 4 cột rating/nhãn) |
| H3 | +U3 +U1 |
| X1 | +U3 xáo trộn |
| X2 | +U1 xáo trộn |
| X3 | +U3 +U1 xáo trộn |

**Tầng 2 (S1, Giả/Thật)**

| Mã | Ngữ cảnh |
|---|---|
| H0 | Raw |
| N1 | +U1 (đủ cột) |
| N2 | +U2 |
| N4 | +U4 |
| XN1, XN2, XN4 | Bản xáo trộn tương ứng |
| D-eda-kc | +U5 EDA **không cổng**: cả 9.135 dòng sinh, không lọc G2 |
| C-eda-kc | Nhân bản đối chứng 9.135 dòng |
| D-eda-l | +U5 EDA **lọc dòng qua G2**: 6.694 dòng như task 31 (cổng một phần, vì phương pháp đã trượt G2) |
| C-eda-l | Nhân bản đối chứng 6.694 dòng |
| D-bt-kc, C-bt-kc, D-bt-l, C-bt-l | Tương tự cho back-translation (9.135 và 5.880 dòng) |

### 1.3 Đối chứng và luật đạt (PRE_REG §3.2 G3, §3.3)

- **Xáo trộn:**
  - Hoán vị trong từng split riêng (train riêng, val riêng), seed 317.
  - Một hoán vị dùng chung cho cả khối cột mới. `review_id` giữ nguyên, chỉ giá trị cột mới đổi dòng.
  - **Đạt** khi Δ của bản xáo trộn có CI95 chứa 0 và nhỏ hơn rõ so với Δ của bản thật.
- **Nhân bản:**
  - Chép nguyên văn đúng các dòng gốc tương ứng với dòng sinh.
  - **Đạt** khi Macro-F1(E dọc) > Macro-F1(nhân bản) tính trên trung bình 5 seed, và CI95 ghép cặp (E so với nhân bản, seed 2026) không chứa 0.
- **Luật G3 cho mỗi ngữ cảnh:**
  - Trung bình Δ trên 5 seed > 0.
  - Cận dưới CI95 > 0.
  - Δ > 2 × std(Macro-F1 của H0 trên 5 seed).
  - Δ cùng chiều trên cả 5 fold OOF và trên val.
- **Kiểm cùng chiều theo fold:**
  - Với mỗi fold f: fit trên các dòng train thuộc fold khác f (dòng sinh cũng chỉ lấy từ fold khác f), chấm trên dòng gốc của fold f, seed 2026.
  - Giới hạn: `txt_score` của dòng train là OOF từ các mô hình LR đã thấy fold f. Rò rỉ này là bậc hai và chung cho mọi ngữ cảnh, nên chỉ dùng để xét chiều của Δ.
- **Dòng sinh không cổng:**
  - Lấy từ cache `_cache_t31` theo đúng thứ tự khung `src` của script 05.
  - Kiểm text trùng với các parquet đã qua G2.
  - Các cột fold, group_id, nhãn và meta chép từ dòng gốc.
  - `txt_score` chấm bằng mô hình của fold chứa dòng gốc.

### 1.4 Cách đọc kết quả

- **Nhánh có cổng:** kết quả chính thức. Hệ có cổng = H0. Hướng 1 không đạt theo PRE_REG.
- **Nhánh không cổng:** chỉ để tham khảo.
  - Nếu một ứng viên bị cổng chặn mà vẫn đạt G3 và đối chứng ở nhánh này, báo cáo ghi: **cổng đã loại một tín hiệu có thật nhưng bị gắn cờ rò rỉ**.
  - Không dùng kết quả đó làm bằng chứng rằng cổng sai, cũng không dùng để nới ngưỡng.
