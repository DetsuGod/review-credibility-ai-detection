# BT1: ĐO LƯỜNG VÀ GIÁM SÁT ĐỘ ĐO CHẤT LƯỢNG DỮ LIỆU

- **Người thực hiện:** Lên (DS317, Nhóm 4). Gắn với Bước 4 của đồ án (task 21).
- **Dữ liệu:**
  - **v1-opspam:** S1 OpSpam v1.4 (Ott 2011, 2013) và S2 Salminen 2022.
  - **v1-deception:** Deception (Li 2014): khách sạn, nhà hàng, bác sĩ. Bộ này đo riêng, không gộp với v1-opspam.
- **SHA-256 tập train / val:**
  - v1-opspam: `6211af39…620b` / `bf061ad1…3033`
  - v1-deception: `41afa5eb…fd2f` / `31021d0c…f2e1`
  - Đủ chuỗi hash ở `cldl_summary.json` của từng bộ.
- **Code:**
  - Đo 6 khía cạnh: `03_SourceCode/src/quality/dq.py`
  - AccTEMPO: `03_SourceCode/src/quality/acctempo.py`
  - Script chạy: `03_SourceCode/scripts/03_cldl.py --data-version {opspam, deception}`
  - Notebook: `03_SourceCode/notebooks/04_cldl.ipynb`
  - Kiểm thử bằng số tính tay: `03_SourceCode/tests/test_quality.py`
- **Nguồn số liệu:** `06_Results/b4_cldl/v1_opspam/` và `06_Results/b4_cldl/v1_deception/`. Mọi con số dưới đây lấy từ các file CSV trong hai thư mục này.
- **Phạm vi:** chỉ đọc train và val qua `load_split`, có kiểm hash. **Không mở test.**

---

## 1. Thiết kế bộ rule

- **Hạt dữ liệu:** 1 review (1 dòng của bảng hợp nhất).
- **Cách cho điểm:** mỗi khía cạnh cho điểm từng dòng trong [0; 1]. Dòng mà quy tắc không áp dụng nhận NaN, ví dụ quy tắc về `rating` không áp dụng cho OpSpam. Điểm của bảng, nguồn, nhãn hoặc lô là trung bình các dòng có áp dụng.
- **Bộ quy tắc:** `QUALITY_RULES.csv` có **25 quy tắc**, từ Q-01 đến Q-25, dùng chung cho cả hai bộ dữ liệu. Bộ này giữ format cũ (Mã, Khía cạnh, Tiêu chí, Ngưỡng, Mức độ) và thêm cột **Hành động**. Cột Hành động nói hệ thống làm gì khi quy tắc không đạt, và là cơ sở cho phần giám sát ở mục 6.

*Bảng 1. Bộ 25 quy tắc CLDL ở mức hạt*

| Khía cạnh | Mã | Tiêu chí kiểm tra | Ngưỡng | Mức độ | Hành động |
|:---|:---|:---|:---:|:---:|:---|
| **Completeness** | Q-01 | `text` không rỗng sau khi trim | = 1,0 | block | reject_row |
| | Q-02 | `label_raw` không null | = 1,0 | block | reject_split |
| | Q-03 | Cột bắt buộc của S1 có mặt (`entity`, `polarity`, `writer_type`, `ott_fold`; Deception theo lĩnh vực) | ≥ 0,99 | warn | report_only |
| | Q-04 | Cột bắt buộc của S2 có mặt, gồm cả `polarity` của lược đồ chung | ≥ 0,99 | warn | report_only |
| **Uniqueness** | Q-05 | Không trùng chính xác sau chuẩn hoá | ≥ 0,99 | info | flag_dup |
| | Q-06 | Không gần trùng (MinHash 5 từ, Jaccard ≥ 0,9) | ≥ 0,99 | info | flag_dup |
| | Q-07 | Không trùng giữa train, val và test (kiểm bằng hash, không mở test) | = 0 | block | investigate |
| | Q-08 | Không có văn bản trùng mà khác nhãn | = 0 | block | drop_group |
| **Timeliness** | Q-09 | Kịp thời của review người viết theo năm thu thập, ở mức nguồn | ≥ 0,5 | warn | report_limitation |
| | Q-20 | Kịp thời của nguồn sinh lớp AI (GPT-2, 02/2019) | ≥ 0,5 | warn | report_limitation |
| **Validity** | Q-10 | `rating` thuộc {1..5} (chỉ S2) | = 1,0 | block | reject_row |
| | Q-11 | Nhãn gốc hợp lệ theo nguồn | = 1,0 | block | reject_row |
| | Q-12 | UTF-8 sạch, không U+FFFD, không ký tự điều khiển | = 1,0 | block | reject_row |
| | Q-13 | Không còn HTML entity | ≥ 0,999 | warn | normalize |
| | Q-14 | Văn bản ≥ 3 từ | ≥ 0,99 | warn | report_only |
| | Q-15 | Không khoảng trắng đôi, xuống dòng, nháy cong | ≥ 0,99 | warn | normalize |
| | Q-21 | Review OpSpam dài ≥ 150 ký tự (tiêu chí chọn mẫu của Ott 2011) | = 1,0 | warn | report_only |
| | Q-22 | Không ký tự lạ ngoài ASCII in được | ≥ 0,999 | info | normalize |
| **Accuracy** | Q-16 | Nhãn tầng khớp đặc tả ánh xạ nguồn | = 1,0 | block | reject_split |
| | Q-19 | Rò rỉ theo nhãn: s_leak = 1 − AUC của probe LR chỉ học trên cột không phải văn bản | ≥ 0,40 | block | route_or_drop_feature |
| | Q-25 | 1 − tỷ lệ nghi sai nhãn (confident learning trên OOF baseline) | ≥ 0,95 | warn | report_only |
| **Consistency** | Q-17 | `rating` là số nguyên thang 1 đến 5 (chỉ S2) | = 1,0 | block | reject_split |
| | Q-18 | Danh mục thuộc từ vựng chung 10 danh mục | = 1,0 | warn | harmonize |
| | Q-23 | Mỗi ô OpSpam khách sạn × cực tính × nhãn đủ 20 review | = 1,0 | warn | report_only |
| | Q-24 | Kiểu người viết khớp nhãn gốc | = 1,0 | block | investigate |

**Ba điểm khác với bản E4 cũ** (hai khía cạnh đo theo cách mới và một quy tắc mới):
- **Timeliness:** dùng công thức max(0; 1 − tuổi/độ biến động).
  - Tuổi tính từ năm thu thập: OpSpam 2011, Deception 2013, S2 2018 và 2019.
  - Độ biến động là chu kỳ thế hệ LLM, khoảng 2,0 năm (GPT-2 02/2019, GPT-3 05/2020, GPT-4 03/2023).
- **Accuracy:** không còn để `not_measurable` như E4. Q-25 chạy `cleanlab.filter.find_label_issues` trên xác suất OOF của baseline TF-IDF + LR (task 13 và 14). Chỉ đo, không sửa nhãn.
- **Q-19 (rò rỉ):** quy tắc mới. Một cột có thể đầy đủ và hợp lệ mà vẫn làm hỏng dữ liệu, nếu cột đó trùng với nhãn.

---

## 2. Kết quả BEFORE (V0)

- **V0** là bản thô: đọc lại file gốc, chuẩn hoá về lược đồ v1, chưa khử trùng. v1-opspam có 42.032 dòng, v1-deception có 2.836 dòng.
- **Nguồn số:** `diem_6_khia_canh_theo_phien_ban.csv`, `ty_le_dat_theo_quy_tac.csv`.
- **Kiểm 25 quy tắc ở V0:**
  - v1-opspam: **17 PASS, 7 WARN, 1 BLOCK**.
  - v1-deception: **15 PASS, 4 WARN, 1 BLOCK, 5 không áp dụng**. Các quy tắc chỉ dành cho S2 là Q-04, Q-10, Q-17, Q-18, Q-20.

*Bảng 2. Sáu khía cạnh ở V0*

| Khía cạnh | v1-opspam | v1-deception | Quy tắc vi phạm / ghi chú |
|:---|:---:|:---:|:---|
| **Completeness** | 0,8397 | 1,0000 | Q-04 WARN: S2 thiếu `polarity` ở 100% dòng (điểm hạt 5/6 = 0,8333) |
| **Uniqueness** | 0,9985 | 0,9986 | 31 dòng trùng chính xác và 33 dòng gần trùng (opspam); 4 dòng trùng (deception); vẫn qua ngưỡng ≥ 0,99 |
| **Timeliness** | 0,0000 | 0,0000 | Q-09 và Q-20 WARN: mọi nguồn cũ hơn một chu kỳ LLM |
| **Validity** | 0,9274 | 0,9900 | Q-15 WARN: 21.180 dòng (opspam, toàn bộ ở S2) và 170 dòng (deception) có khoảng trắng đôi, xuống dòng hoặc nháy cong; Q-13 WARN chỉ ở opspam: 167 dòng còn HTML entity (deception: 0) |
| **Accuracy** | 0,9914 | 0,9697 | Q-19 **BLOCK** ở cả hai bộ (s_leak = 0); Q-25 WARN ở deception (0,9494 < 0,95) |
| **Consistency** | 0,7595 | 1,0000 | Q-18 WARN: cả 40.432 dòng S2 ghi danh mục kèm hậu tố `_5` |

**Vì sao Q-19 là BLOCK duy nhất:**
- `writer_type` (turker, employee, customer) được suy ra từ nhãn, nên trùng 100% với nhãn Thật/Giả.
- Probe chỉ học trên các cột không phải văn bản đạt AUC = 1,0, nên s_leak = 0.
- Mọi khía cạnh khác của cột này đều đạt. Chỉ Q-19 phát hiện được vấn đề.

**Accuracy theo nhãn** (`accuracy_cleanlab_theo_nhan.csv`):

*Bảng 3. Tỷ lệ nghi sai nhãn bằng confident learning*

| Bộ | Tầng / lĩnh vực | Nhãn | n | Nghi sai | Accuracy |
|:---|:---|:---|---:|---:|---:|
| v1-opspam | T1 (S2) | Người | 14.150 | 99 | 0,9930 |
| v1-opspam | T1 (S2) | AI | 14.109 | 240 | 0,9830 |
| v1-opspam | T2 (S1) | Thật | 479 | 12 | 0,9749 |
| v1-opspam | T2 (S1) | Giả | 480 | 11 | 0,9771 |
| v1-deception | Tất cả | Thật | 719 | 49 | 0,9318 |
| v1-deception | Tất cả | Giả | 982 | 37 | 0,9623 |

Nhận xét:
- Lớp AI bị nghi sai nhiều gấp 2,4 lần lớp Người.
- Ở v1-deception, lớp Thật của nhà hàng và bác sĩ bị nghi sai 10,8%. Hai lĩnh vực này chỉ có 120 dòng Thật ở train, và baseline lệch về lớp Giả.

---

## 3. Can thiệp

**Bốn cách cải thiện**, chạy cộng dồn. Sau mỗi bước đo lại bằng **cùng** hàm `score_quality` và cùng 25 quy tắc.

*Bảng 4. Các bước cải thiện*

| Bước | Thao tác | Khía cạnh nhắm tới | Dòng vào / ra (opspam) | Dòng vào / ra (deception) |
|:---|:---|:---|:---:|:---:|
| (1) Chuẩn hoá | `normalize_text`: HTML unescape, Unicode NFC, gộp khoảng trắng, đổi nháy cong; bỏ hậu tố `_5` của danh mục S2 | Validity, Consistency | 42.032 / 42.032 | 2.836 / 2.836 |
| (2) Khử trùng chính xác | Bỏ bản trùng sau chuẩn hoá và bỏ nhóm mâu thuẫn nhãn (không có nhóm nào) | Uniqueness | 42.032 / 42.001 | 2.836 / 2.832 |
| (3) Khử gần trùng | MinHash 5 từ, Jaccard ≥ 0,9, seed 317 | Uniqueness | 42.001 / 41.968 | 2.832 / 2.832 |
| (4) Điền khuyết `polarity` cho S2 | Suy từ `rating`: 4 đến 5 sao là tích cực, 1 đến 2 sao là tiêu cực, 3 sao rút ngẫu nhiên | Completeness | 41.968 / 41.968 | không áp dụng |

**Không đổi nhãn.**
- Các bước chỉ sửa cột `text` và `category_raw`, bỏ dòng trùng, và điền `polarity`.
- Nhãn gốc và nhãn tầng giữ nguyên.
- Confident learning (Q-25) chỉ đo, không sửa.

**Lý do chọn cách điền ở bước (4).** Năm cách điền được so trên train V2 (`dien_khuyet_so_sanh.csv`).
- Thước đo là AUC của probe LR học từ `polarity` để đoán nguồn S1/S2.
- Giá trị 0,5 nghĩa là cột không còn làm lộ nguồn.

*Bảng 5. So sánh các cách điền khuyết `polarity` của S2*

| Cách điền | Completeness | AUC đoán nguồn | AUC đoán AI/Người |
|:---|:---:|:---:|:---:|
| Không điền | 0,8388 | 1,000 | 0,531 |
| Mode | 1,0000 | 0,741 | 0,515 |
| Hằng số "(không có)" | 1,0000 | 1,000 | 0,531 |
| Rút từ phân phối S1 | 1,0000 | 0,481 | 0,493 |
| Suy từ rating (chọn) | 1,0000 | 0,667 | 0,507 |

- Điền hằng số đưa Completeness lên 1,0 nhưng AUC vẫn 1,0. Giá trị điền vào trở thành chỉ báo nguồn mới.
- Rút từ phân phối S1 xoá được rò rỉ nhưng gán cực tính sai nghĩa cho S2.
- Suy từ rating giữ được nghĩa. Cột này chỉ dùng để báo cáo và tách kết quả theo cực tính.
- Mô hình không nhận cột `polarity`: `model_input()` trong `src/data/columns.py` chỉ cho `text` đi qua.

---

## 4. Kết quả AFTER (V2)

- **V2** là V1 (bước 1) cộng khử trùng (bước 2 và 3).
- **Kiểm 25 quy tắc ở V2:**
  - v1-opspam: **20 PASS, 5 WARN, 0 BLOCK**. Thêm bước (4) thì Q-04 đạt, còn **21 PASS, 4 WARN**.
  - v1-deception: **16 PASS, 4 WARN, 0 BLOCK, 5 không áp dụng**.

*Bảng 6. Sáu khía cạnh trước và sau cải thiện (v1-opspam)*

| Khía cạnh | V0 | Sau (1) | Sau (2) | Sau (3) = V2 | Sau (4) | Chênh lệch V0 và sau (4) | Trạng thái |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Completeness** | 0,8397 | 0,8397 | 0,8397 | 0,8397 | **1,0000** | +0,1603 | PASS sau (4) |
| **Uniqueness** | 0,9985 | 0,9985 | 0,9992 | **1,0000** | 1,0000 | +0,0015 | PASS |
| **Timeliness** | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0 | WARN (giới hạn của nguồn) |
| **Validity** | 0,9274 | **0,9999** | 0,9999 | 0,9999 | 0,9999 | +0,0725 | PASS; còn Q-21 WARN (1 dòng) |
| **Accuracy** | 0,9914 | 0,9914 | 0,9914 | 0,9914 | 0,9914 | 0 | PASS; Q-19 hết BLOCK |
| **Consistency** | 0,7595 | **1,0000** | 0,9996 | 0,9996 | 0,9996 | +0,2401 | PASS; còn Q-23 WARN (56 dòng) |

*Bảng 7. Sáu khía cạnh trước và sau cải thiện (v1-deception)*

| Khía cạnh | V0 | V2 | Chênh lệch | Trạng thái |
|:---|:---:|:---:|:---:|:---|
| **Completeness** | 1,0000 | 1,0000 | 0 | PASS |
| **Uniqueness** | 0,9986 | **1,0000** | +0,0014 | PASS |
| **Timeliness** | 0,0000 | 0,0000 | 0 | WARN |
| **Validity** | 0,9900 | **0,9999** | +0,0099 | PASS; còn Q-21 WARN (1 dòng) |
| **Accuracy** | 0,9697 | 0,9696 | −0,0001 | Q-19 hết BLOCK; Q-25 vẫn WARN |
| **Consistency** | 1,0000 | 0,9934 | −0,0066 | Q-23 WARN (56 dòng) |

**Chênh lệch "Sau (4)" ở Bảng 6** tính trên bản sau bước (4), không phải V2. Ở V2, Completeness chưa đổi (0,8397), vì bước (4) chưa chạy.

**Q-19 hết BLOCK nhờ cổng chặn cột, không nhờ sửa dữ liệu.**
- Ở V2, mô hình đi qua `model_input()` và chỉ thấy văn bản, nên s_leak = 0,5.
- Các cột `writer_type`, `entity` và `polarity` vẫn nằm trong bảng để phân tích, nhưng không vào mô hình.

---

## 5. Hình so sánh

![Hình 1. Sáu khía cạnh qua các bước cải thiện trên v1-opspam](../../06_Results/b4_cldl/v1_opspam/truoc_sau_cai_thien.png)

![Hình 2. Sáu khía cạnh qua các bước cải thiện trên v1-deception](../../06_Results/b4_cldl/v1_deception/truoc_sau_cai_thien.png)

**Khía cạnh cải thiện:**
- **Validity** tăng mạnh nhất ở bước (1). Q-15 (định dạng khoảng trắng và nháy) giảm từ 21.180 dòng vi phạm xuống 0.
  - Trước chuẩn hoá, S2-AI vi phạm nhiều hơn S2-Người, tức định dạng là một dấu vết lộ lớp.
  - Chuẩn hoá vừa sửa Validity vừa xoá dấu vết này khỏi đầu vào mô hình.
- **Consistency** của v1-opspam tăng từ 0,7595 lên 1,0000 ở bước (1) nhờ hài hoà danh mục.
- **Completeness** của v1-opspam tăng từ 0,8397 lên 1,0000 ở bước (4).

**Biến động phụ:**
- **Consistency giảm nhẹ ở bước (2):** 0,9996 ở v1-opspam, 0,9934 ở v1-deception.
  - Khử trùng bỏ 4 review OpSpam trùng nhau.
  - Vì vậy 3 ô khách sạn × cực tính × nhãn chỉ còn 18 hoặc 19 review, và 56 dòng nằm trong ô không đủ 20 (Q-23).
  - Đây là đánh đổi đúng: giữ bản trùng để đủ 20/ô sẽ làm hỏng Uniqueness. Q-23 chỉ ở mức `report_only`.
- **Q-22 (ký tự lạ) tăng từ 4 lên 14 dòng sau chuẩn hoá**, vì `html.unescape` biến `&eacute;` thành `é`. Đây là ký tự hợp lệ; quy tắc ở mức `info` và vẫn đạt ngưỡng.
- **Timeliness và Accuracy không đổi:** can thiệp lên văn bản không thay đổi năm thu thập hay nhãn.

---

## 6. Giám sát độ đo CLDL

### 6.1 Cảnh báo theo mức độ

Mỗi lô dữ liệu mới được chấm lại bằng 25 quy tắc. Kết quả quyết định cách xử lý lô:

*Bảng 8. Ánh xạ mức độ sang hành động*

| Mức độ | Hành động khi quy tắc không đạt | Quy tắc |
|:---|:---|:---|
| **block** | Chặn dòng (`reject_row`), chặn cả tập (`reject_split`), bỏ nhóm (`drop_group`), điều tra (`investigate`), hoặc chặn cột khỏi mô hình (`route_or_drop_feature`) | Q-01, Q-02, Q-07, Q-08, Q-10, Q-11, Q-12, Q-16, Q-17, Q-19, Q-24 |
| **warn** | Tự sửa (`normalize`, `harmonize`) hoặc ghi vào báo cáo (`report_only`, `report_limitation`) | Q-03, Q-04, Q-09, Q-13, Q-14, Q-15, Q-18, Q-20, Q-21, Q-23, Q-25 |
| **info** | Chỉ gắn cờ (`flag_dup`, `normalize`) | Q-05, Q-06, Q-22 |

**Mỗi quy tắc block xử lý ở phạm vi riêng của nó**, không phải lúc nào cũng chặn cả lô:
- `reject_row` bỏ dòng vi phạm.
- `reject_split` và `investigate` dừng cả tập để kiểm tra.
- `drop_group` bỏ cả nhóm trùng mâu thuẫn nhãn.
- `route_or_drop_feature` cắt cột khỏi đầu vào mô hình.

**Áp vào hai bộ dữ liệu:**
- **V0:** BLOCK duy nhất là Q-19, với hành động `route_or_drop_feature`. Vì vậy dữ liệu không bị bỏ. Cột `writer_type` (cùng `entity`, `polarity`) bị cắt khỏi đầu vào mô hình bằng `model_input()`, như mục 4.
- **V2:** chỉ còn WARN, và các WARN còn lại đều đã có lý do:
  - Timeliness là giới hạn của nguồn.
  - Q-21 và Q-23 là đặc điểm thiết kế của OpSpam.
  - Q-25 phản ánh độ yếu của baseline trên bộ đa lĩnh vực.

**Cổng chất lượng trên demo đơn giản hơn chính sách theo quy tắc ở trên.** Hàm `evaluate_live_batch` trong `src/quality/bi_metrics.py` (task 48) chấm theo điểm khía cạnh và PSI, không theo từng quy tắc:
- **Từng khía cạnh sau làm sạch:** PASS nếu ≥ 0,95; WARN nếu từ 0,85 đến dưới 0,95; QUARANTINE nếu dưới 0,85.
- **Cả lô:** lấy trung bình 5 khía cạnh (bỏ Timeliness vì luôn bằng 0) và PSI lớn nhất so với train.
  - QUARANTINE nếu trung bình < 0,85 hoặc PSI ≥ 0,25.
  - WARN nếu trung bình < 0,95 hoặc PSI ≥ 0,10.
  - Còn lại là PASS.
- **Hệ quả:** cổng demo không thấy Q-19. Lối tắt theo cột được chặn ở chỗ khác, bằng `model_input()` trước khi dữ liệu vào mô hình.

### 6.2 Theo dõi theo lô

![Hình 3. Sáu khía cạnh theo 10 lô giả lập trên v1-opspam](../../06_Results/b4_cldl/v1_opspam/cldl_theo_lo_gia_lap.png)

**Cách chia lô:** luồng nạp được chia thành 10 lô theo thứ tự `review_id` (`diem_theo_lo_gia_lap.csv`). **Lô là giả lập**, vì dữ liệu không có trục thời gian nạp.

**Kết quả theo lô:**
- **V0:**
  - Validity dao động từ 0,9149 đến 0,9625 giữa các lô.
  - Consistency của lô 1 đến 9 đều bằng 0,75.
- **V2:**
  - Validity của mọi lô ≥ 0,9999.
  - Consistency ≥ 0,9956.
  - Uniqueness bằng 1,0.
- **Lô 0 khác các lô sau là do khác nguồn**, không phải do chất lượng trôi theo thời gian. Lô 0 gồm S1 và phần đầu S2, còn lô 1 đến 9 chỉ có S2. Completeness của lô 0 là 0,8968, các lô khác là 0,8333.
- **Đọc biểu đồ:** khi giám sát thật, một lô có điểm lệch khỏi dải của các lô trước phải được kiểm tra thành phần nguồn trước, rồi mới kết luận là dữ liệu xuống cấp.

### 6.3 AccTEMPO: giám sát qua hành vi của mô hình

Sáu khía cạnh đo dữ liệu. AccTEMPO đo dữ liệu thông qua một hội đồng mô hình. Thiết lập:
- **Hội đồng mô hình:** LR, NB-SVM, LightGBM trên TF-IDF, seed 317.
- **Bốn pha:** tiền tố văn bản 25, 50, 75 và 100%.
- **Dữ liệu:** huấn luyện trên train Tầng 2, chấm trên val.
- **Công thức** (đúng slide chương 4, kiểm bằng số tính tay):
  - S_perf = (Macro-F1 · BalancedAcc · (MCC+1)/2 · (κ+1)/2)^(1/4)
  - S_san+ = (s_nan · s_jsd · s_ent · s_drift · s_eff · s_leak)^(1/6)
  - M3 = S_perf^0,6 · S_san+^0,4
  - M1 là trung bình M2 có trọng số (0,4; 0,3; 0,2; 0,1) theo pha.

*Bảng 9. AccTEMPO theo phiên bản (`acctempo_cau_hinh.csv`, `acctempo_M2_M1.csv`)*

| Bộ | Phiên bản | Macro-F1 TB | S_san+ TB | s_leak | M1 | Vị trí trên mặt phẳng chẩn đoán |
|:---|:---|:---:|:---:|:---:|:---:|:---|
| v1-opspam | V0, V1 | 1,0000 | 0,0000 | 0,0 | **0,0000** | 24/24 điểm ở Q2 |
| v1-opspam | V2 | 0,7734 | 0,6506 | 0,5 | **0,7105** | 3 điểm Q1, 8 điểm Q2, 1 điểm Q4 |
| v1-deception | V0, V1 | 1,0000 | 0,0000 | 0,0 | **0,0000** | 24/24 điểm ở Q2 |
| v1-deception | V2 | 0,7131 | 0,6553 | 0,5 | **0,6853** | 2 điểm Q1, 7 điểm Q2, 1 điểm Q3, 2 điểm Q4 |

![Hình 4. AccTEMPO trên v1-opspam: mặt phẳng chẩn đoán, ngưỡng (0,75; 0,70) (trái) và M2 theo pha (phải); điểm V0 nằm dưới điểm V1 ở góc (0; 1)](../../06_Results/b4_cldl/v1_opspam/acctempo_mat_phang_chan_doan.png)

**Mặt phẳng chẩn đoán:** trục hoành là S_san+, ngưỡng 0,75; trục tung là S_perf, ngưỡng 0,70.

**V0 và V1 đạt Macro-F1 = 1,0 nhưng M1 = 0.**
- Mô hình dùng `writer_type`, cột trùng với nhãn.
- s_leak = 0 kéo S_san+ về 0, vì S_san+ là trung bình nhân.
- Cả 24 điểm nằm ở Q2 (hiệu năng cao, sức khoẻ thấp), đúng dấu hiệu "điểm cao vì lối tắt".
- Nếu chỉ giám sát Macro-F1, nhóm sẽ thấy V0 là phiên bản tốt nhất.

**V2 (chỉ văn bản):**
- M1 = 0,7105 (opspam) và 0,6853 (deception). Bộ đa lĩnh vực khó hơn.
- S_san+ còn thấp (khoảng 0,65) vì s_ent thấp.
  - LR và NB-SVM có s_ent khoảng 0,05 đến 0,08: xác suất dồn sát 0,5, tức mô hình thiếu tự tin.
  - LightGBM có s_ent 0,88 (opspam) và 0,54 (deception).
- Đây là tín hiệu cần theo dõi khi chọn mô hình, không phải lỗi dữ liệu.

### 6.4 Đưa lên BI

Các hàm `score_quality`, `summarize`, `psi` của bước này được dùng lại ở trang BI CLDL của demo (trang `04_BI_KPI_va_CLDL`, task 43 và 48 do Khánh làm). Trên trang này, người dùng tải lên một lô CSV và xem:
- 6 khía cạnh của lô, trước và sau 4 bước cải thiện ở mục 3;
- cổng chất lượng PASS / WARN / QUARANTINE như mục 6.1;
- PSI của lô so với train trên `word_count`, `char_len` và `rating`.

Phần giám sát mô hình và chế độ lỗi thuộc BT2.

---

## 7. Hạn chế

1. **Timeliness chỉ đo được ở mức nguồn và bằng 0 ở mọi nguồn.**
   - S1 không có ngày của từng review.
   - Giá trị 0 là cách định lượng giới hạn "dữ liệu có trước thời LLM đời mới", không phải lỗi cần sửa.
   - *Đề xuất:* khi thu thêm dữ liệu, thêm cột `collected_at` (ISO-8601) và `generator_model` để đo Timeliness ở mức hạt.
2. **Accuracy phụ thuộc baseline.**
   - Dòng nghi sai là dòng mà TF-IDF + LR đoán ngược với độ tự tin cao, chưa phải nhãn sai đã kiểm bằng tay.
   - Tầng 2 chỉ có 959 dòng (opspam) và 1.701 dòng (deception).
   - Dòng val chỉ được kiểm bằng Q-16, vì không có OOF.
   - *Đề xuất:* hai người chấm độc lập một mẫu ≥ 100 dòng nghi sai, đo Cohen's κ.
3. **Lô là giả lập.** Biểu đồ theo lô minh hoạ cơ chế giám sát, không phản ánh trôi dữ liệu theo thời gian thật.
4. **AccTEMPO V0 và V1** dùng một cột trùng nhãn, nên M1 = 0 là kết quả hiển nhiên. Giá trị của phần này là cho thấy bộ độ đo bắt được lối tắt mà Macro-F1 không thấy, không phải để so sánh mô hình.

---

## 8. Kết luận

**Bộ 25 quy tắc ở mức hạt** đo được cả 6 khía cạnh. Khác với bản E4 cũ, Accuracy và Timeliness đều có số, không còn để `not_measurable`.

**Kết quả bốn bước cải thiện:**
- **v1-opspam:**
  - Validity từ 0,9274 lên 0,9999.
  - Consistency từ 0,7595 lên 0,9996.
  - Uniqueness từ 0,9985 lên 1,0000.
  - Completeness từ 0,8397 lên 1,0000.
- **v1-deception:**
  - Validity từ 0,9900 lên 0,9999.
  - Uniqueness từ 0,9986 lên 1,0000.
- **Trạng thái kiểm quy tắc:** cả hai bộ chuyển từ có 1 BLOCK sang 0 BLOCK.

**Phát hiện quan trọng nhất đến từ Q-19 và AccTEMPO:** một cột đầy đủ và hợp lệ vẫn có thể làm hỏng dữ liệu vì trùng nhãn.
- Macro-F1 = 1,0 nhưng M1 = 0.
- Xử lý bằng cách chặn cột ở đầu vào mô hình. Không xử lý bằng cách điền hay sửa giá trị.

**Dữ liệu V2 đủ điều kiện đưa vào Bước 5 và Bước 6.** Các cảnh báo còn lại đều đã ghi rõ lý do ở mục 6.1.
