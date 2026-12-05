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

---

*Từ mục 2 trở đi là kết quả, thêm sau khi chạy (commit thiết kế: `9e92f26`).*

- **Code:** `03_SourceCode/scripts/08_h0_h3_thu_gon.py`
- **Notebook:** `03_SourceCode/notebooks/07_h0_h3_thu_gon.ipynb` (giữ output)
- **Bảng:**
  - `h0_h3_tom_tat_5seed.csv`, `h0_h3_tung_seed.csv`
  - `h0_h3_theo_fold_seed2026.csv`
  - `luat_dat_khong_cong.csv`, `doi_chung_nhan_ban.csv`
  - `g4_psi_u1_u2.csv`, `h0_h3_meta.json`

## 2. Nhánh có cổng (chính thức)

| Ứng viên | G1 | G2 | G3 | G4 (PSI) | Qua đủ cổng? |
|---|---|---|---|---|---|
| U1, Tầng 1 | 0,745–0,774: cần giải thích; phép thử trong S2 ủng hộ cơ chế nội dung (hồ sơ U1) | – | Đạt ở mục 3 (5 seed) | PSI đạt (0,052); **`S_san+` trượt** (0,578 → 0,488, hồ sơ U1) | Không |
| U1, Tầng 2 | Không áp dụng (chỉ S1) | – | Trượt (Δ −0,0024) | Trượt: 4 cột > 0,10, xem mục 4 | Không |
| U2, Tầng 2 | Không áp dụng (chỉ S1) | – | Trượt (Δ −0,0002) | Trượt: `rating_prod_dev` 4,87, xem mục 4 | Không |
| U3, Tầng 1 | **Chặn** (y_t1 0,933) | – | Đạt ở mục 3 | Đạt (0,0017) | Không |
| U4, Tầng 2 | Không áp dụng; tham khảo y_t2 0,625 | – | Trượt (Δ −0,0043) | Đạt (0,0065) | Không |
| U5 EDA | Đạt (0,543) | **Trượt** (lật nhãn 5,3%) | Trượt, thua nhân bản | – | Không |
| U5 BT | Đạt (0,547) | **Trượt** (loại 35,6%, lật nhãn 10,3%) | Trượt, thua nhân bản | – | Không |

**Kết luận chính thức:**
- Không ứng viên nào qua đủ G1–G4. Vì vậy hệ có cổng là H0 = Raw: Tầng 1 Macro-F1 0,9437, Tầng 2 0,6313 (trung bình 5 seed).
- Theo PRE_REG, **Hướng 1 không đạt**. Đây là đầu vào cho luật của task 50 ("không đạt thì chuyển Hướng 2"). Quyết định cuối thuộc Kiệt và Lâm.

**Riêng U1 ở Tầng 1** đã được xét kỹ trong `06_Results/h1_nang_cao/u1_ho_so/HO_SO_U1.md`:
- G1 có bằng chứng ủng hộ: U1 vẫn có lợi ngay trong S2 (Δ +0,0107, CI dương).
- Nhưng U1 **trượt G4-`S_san+`** theo luật đã chốt trước: `s_ent` giảm khi mô hình tự tin hơn.
- Vì vậy U1 cũng không qua đủ cổng.

## 3. Nhánh không cổng (tham khảo): trung bình 5 seed 2026–2030

| Tầng | Ngữ cảnh | Macro-F1 | std | Δ so với H0 | CI95 (seed 2026) | FPR tố oan |
|---|---|---|---|---|---|---|
| T1 | H0 Raw | 0,9437 | 0,0000 | – | – | 0,023 |
| T1 | H1 +U3 | 0,9703 | 0,0005 | **+0,0267** | [+0,0228; +0,0314] | 0,013 |
| T1 | H2 +U1 | 0,9523 | 0,0009 | **+0,0086** | [+0,0059; +0,0131] | 0,019 |
| T1 | H3 +U3+U1 | 0,9731 | 0,0004 | **+0,0294** | [+0,0249; +0,0343] | 0,013 |
| T1 | X1 U3 xáo trộn | 0,9440 | 0,0003 | +0,0004 | [−0,0016; +0,0022] | 0,021 |
| T1 | X2 U1 xáo trộn | 0,9435 | 0,0012 | −0,0001 | [−0,0014; +0,0021] | 0,021 |
| T1 | X3 U3+U1 xáo trộn | 0,9433 | 0,0010 | −0,0004 | [−0,0038; +0,0001] | 0,021 |
| T2 | H0 Raw | 0,6313 | 0,0021 | – | – | 0,678 |
| T2 | N1 +U1 | 0,6290 | 0,0016 | −0,0024 | [−0,0105; +0,0044] | 0,676 |
| T2 | N2 +U2 | 0,6311 | 0,0013 | −0,0002 | [−0,0059; +0,0084] | 0,679 |
| T2 | N4 +U4 | 0,6270 | 0,0018 | −0,0043 | [−0,0134; +0,0044] | 0,690 |
| T2 | D-eda-kc (9.135 dòng, không cổng) | 0,6540 | 0,0019 | +0,0227 | [−0,0196; +0,0648] | 0,506 |
| T2 | C-eda-kc (nhân bản 9.135) | 0,6558 | 0,0009 | +0,0244 | [−0,0185; +0,0624] | 0,512 |
| T2 | D-eda-l (6.694 dòng, lọc qua G2) | 0,6508 | 0,0011 | +0,0195 | [−0,0202; +0,0536] | 0,536 |
| T2 | C-eda-l (nhân bản 6.694) | 0,6527 | 0,0016 | +0,0214 | [−0,0190; +0,0552] | 0,541 |
| T2 | D-bt-kc (9.135 dòng, không cổng) | 0,6523 | 0,0018 | +0,0210 | [−0,0222; +0,0606] | 0,507 |
| T2 | D-bt-l (5.880 dòng, lọc qua G2) | 0,6520 | 0,0015 | +0,0207 | [−0,0111; +0,0490] | 0,557 |
| T2 | C-bt-l (nhân bản 5.880) | 0,6536 | 0,0013 | +0,0223 | [−0,0134; +0,0519] | 0,558 |

- C-bt-kc trùng hệt C-eda-kc vì cả hai đều nhân bản đúng 9.135 dòng Human_Authentic. Bản xáo trộn của Tầng 2 nằm trong `h0_h3_tom_tat_5seed.csv`.

**Luật đạt (mục 1.3), `luat_dat_khong_cong.csv`:**

| Ngữ cảnh | Δ > 0 | CI > 0 | Δ > 2·std H0 | Cùng chiều 5 fold + val | Đối chứng | Đạt |
|---|---|---|---|---|---|---|
| T1 H1 +U3 | ✓ | ✓ | ✓ | ✓ (5/5) | ✓ xáo trộn về 0 | **Đạt** |
| T1 H2 +U1 | ✓ | ✓ | ✓ | ✓ (5/5) | ✓ xáo trộn về 0 | **Đạt** |
| T1 H3 +U3+U1 | ✓ | ✓ | ✓ | ✓ (5/5) | ✓ xáo trộn về 0 | **Đạt** |
| T2 N1, N2, N4 | ✗ | ✗ | ✗ | ✗ (3/5, 1/5, 2/5) | – | Trượt |
| T2 U5 (cả 4 bản) | ✓ | ✗ | ✓ | ✓ (5/5) | ✗ thua nhân bản 0,0016–0,0035 | Trượt |

**Nhận xét:**
- **Tầng 1:**
  - U3 và U1 đều có lợi thật: lợi biến mất khi xáo trộn, và cùng chiều trên mọi fold.
  - Gộp hai ứng viên (H3) tăng thêm khoảng 0,003 so với chỉ U3. Như vậy tương tác gần như cộng dồn một phần: +0,0267 và +0,0086 cho ra +0,0294, nhỏ hơn tổng +0,0353.
  - Theo mục 1.4: **cổng G1 đã loại một tín hiệu có thật (U3) nhưng bị gắn cờ rò rỉ**. Kết quả này không phải bằng chứng rằng cổng sai.
- **Tầng 2:**
  - Không ứng viên ngang nào có lợi; bản xáo trộn cho Δ tương đương bản thật.
  - U5 tăng khoảng +0,02 nhưng **luôn thua nhân bản** ở cả bản không cổng lẫn bản lọc dòng. Lợi ích đến từ việc thêm dòng lớp Thật (cân bằng lớp), không đến từ nội dung mới.
  - Lọc qua G2 không làm thay đổi kết luận này.
- **Có cổng so với không cổng:**
  - Tầng 1: bỏ cổng sẽ "tuyên bố" được +0,029 nhờ U3, là tín hiệu G1 đã chặn.
  - Tầng 2: bỏ cổng cũng không có gì để tuyên bố.

## 4. Lưu ý về PSI của U1/U2 (đo bổ sung)

- 4 cột có PSI rất lớn: `rating_prod_dev` 4,87, `rating_dev` 4,34, `cluster_fake_rate_km` 4,21, `cluster_fake_rate_gmm` 3,70.
- **Đây chủ yếu là do cách chia bin, không phải dữ liệu trôi thật.**
  - Ở train, các cột này là mã hoá OOF, nên mỗi giá trị gốc có khoảng 5 bản gần bằng nhau (mỗi fold một bản; ví dụ `rating_dev` có 30 giá trị riêng).
  - Ở val, chỉ có một giá trị từ mô hình fit trên toàn train (6 giá trị riêng). Ví dụ: train 0,3329 / 0,3352 / 0,3358, còn val 0,3342.
  - PSI chia bin theo phân vị của train, nên tách các bản gần bằng nhau vào nhiều bin, trong khi val dồn vào một bin.
- Theo câu chữ của PRE_REG (PSI < 0,10), các cột này trượt.
- Không ảnh hưởng kết luận:
  - Bộ cột Tầng 1 của U1 không chứa 4 cột này.
  - U1 Tầng 2 và U2 đã trượt G3.
- Kiệt (task 30) nên biết điểm này nếu dùng E_Nhóm/E_HQ ở task 37.

## 5. Giới hạn

- **std của H0 Tầng 1 bằng 0:** Raw Tầng 1 chỉ có một cột `txt_score`, nên LightGBM cho kết quả giống hệt nhau ở mọi seed. Vì vậy luật "Δ > 2·std" ở Tầng 1 luôn đúng và không phân biệt được gì. Ở Tầng 1, chỉ CI, kiểm theo fold và xáo trộn là có ý nghĩa.
- **CI95 chỉ trên seed 2026**, đúng cách của `run_contexts`, không phải trên trung bình 5 seed.
- **Kiểm theo fold:** `txt_score` của dòng train là OOF từ các mô hình đã thấy fold được chấm. Rò rỉ này là bậc hai và chung cho mọi ngữ cảnh, nên chỉ dùng để xét chiều.
- **`S_san+`:** chỉ đo cho U1 ở Tầng 1 (hồ sơ U1); chưa đo cho các ứng viên khác.
- **Chưa chấm test.**
