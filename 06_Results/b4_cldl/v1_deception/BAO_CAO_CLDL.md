# Bước 4: CLDL trên v1-deception (task 21)

- **Người làm:** Lên. **Dữ liệu:** v1-deception = Deception (Li et al. 2014): khách sạn, nhà hàng, bác sĩ. Bộ này đo riêng, không gộp với v1-opspam.
- **Code và hàm:** dùng chung với v1-opspam (`src/quality/dq.py`, `scripts/03_cldl.py --data-version deception`). Bộ quy tắc giống hệt: [`QUALITY_RULES.csv`](QUALITY_RULES.csv).
- **Phạm vi đọc:** train và val qua `load_split(..., processed_dir=04_Data/processed/v1_deception)`. Không mở test.
- Báo cáo đầy đủ cách đo ở [`../v1_opspam/BAO_CAO_CLDL.md`](../v1_opspam/BAO_CAO_CLDL.md); ở đây chỉ ghi số và điểm khác.

## 1. Phiên bản và sáu khía cạnh ([`diem_6_khia_canh_theo_phien_ban.csv`](diem_6_khia_canh_theo_phien_ban.csv))

**Phiên bản:**
- **V0:** đọc lại file gốc, khớp 1.600 dòng OpSpam, chuẩn hoá về lược đồ v1-deception. 2.836 dòng.
- **V1:** V0 + chuẩn hoá văn bản.
- **V2:** các dòng của bộ task 10. 2.832 dòng.

| Phiên bản | Số dòng | Completeness | Uniqueness | Timeliness | Validity | Accuracy | Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 | 2.836 | 1,0000 | 0,9986 | 0,0000 | 0,9900 | 0,9697 | 1,0000 |
| V1 | 2.836 | 1,0000 | 0,9986 | 0,0000 | 0,9999 | 0,9697 | 1,0000 |
| V2 | 2.832 | 1,0000 | 1,0000 | 0,0000 | 0,9999 | 0,9696 | 0,9934 |

Bảng theo lĩnh vực: [`diem_6_khia_canh_theo_nguon.csv`](diem_6_khia_canh_theo_nguon.csv). Bảng theo lĩnh vực × nhãn: [`diem_6_khia_canh_theo_nhan.csv`](diem_6_khia_canh_theo_nhan.csv). Tỷ lệ đạt từng quy tắc: [`ty_le_dat_theo_quy_tac.csv`](ty_le_dat_theo_quy_tac.csv).

- **Completeness = 1,0.** `entity` và `ott_fold` chỉ bắt buộc với khối OpSpam (khách sạn, turker/customer).
  - Review nhân viên khách sạn, nhà hàng và bác sĩ không có tên thực thể theo thiết kế của Li 2014, nên không tính là thiếu.
  - Riêng về rò rỉ: [`ty_le_thieu_theo_nhan.csv`](ty_le_thieu_theo_nhan.csv) cho thấy 26% dòng hotel-Gia thiếu `entity` (đều là review nhân viên viết), còn hotel-That không thiếu dòng nào. Thiếu `entity` vì thế là chỉ báo lớp Giả trong khách sạn; `columns.py` đã đánh dấu `entity` là `cam`.
- **Validity V0 0,990 → V1 1,000.** Q-15 có 170 dòng có khoảng trắng đôi hoặc xuống dòng, chuẩn hoá xong là hết. Còn 1 review OpSpam dưới 150 ký tự (Q-21), cùng dòng với bên v1-opspam.
- **Consistency V2 0,9934.** Cùng 4 review OpSpam trùng nhau bị bỏ ở task 10, nên 56 dòng nằm trong ô khách sạn × cực tính × nhãn không đủ 20 (Q-23).
  - Q-24 (người viết khớp nhãn) đạt 100%. Nhãn `turker_or_employee` của nhà hàng và bác sĩ là đúng file gốc: Li 2014 không tách hai nhóm người viết này.
- **Uniqueness:** 4 dòng trùng chính xác, 0 gần trùng, 0 mâu thuẫn nhãn.
- **Timeliness = 0:** Li 2014 thu năm 2013, cũ hơn một chu kỳ LLM 2 năm (cùng công thức với v1-opspam).

## 2. Accuracy: confident learning trên OOF baseline task 14 ([`accuracy_cleanlab_theo_nhan.csv`](accuracy_cleanlab_theo_nhan.csv), [`nghi_sai_nhan_cleanlab.csv`](nghi_sai_nhan_cleanlab.csv))

Đầu vào là `oof_v1_deception_tfidf_text.parquet` do task 14 sinh: 1.701 dòng train, Macro-F1 OOF 0,776491, khớp nhật ký `T14_v1_deception_tfidf_text_oof`. v1-deception không có OOF Tầng 1, vì task 13 chỉ đo FPR trên bộ này.

| Lĩnh vực | Nhãn | n | Nghi sai | Accuracy |
|---|---|---:|---:|---:|
| Tất cả | That | 719 | 49 | 0,9318 |
| Tất cả | Gia | 982 | 37 | 0,9623 |
| doctor | That | 120 | 13 | 0,8917 |
| doctor | Gia | 214 | 2 | 0,9907 |
| hotel | That | 479 | 23 | 0,9520 |
| hotel | Gia | 648 | 32 | 0,9506 |
| restaurant | That | 120 | 13 | 0,8917 |
| restaurant | Gia | 120 | 3 | 0,9750 |

- Tổng cộng 86/1.701 dòng (5,1%) bị nghi sai, gấp đôi v1-opspam (2,4%). Baseline trên bộ đa lĩnh vực yếu hơn, nên confident learning cũng kém tin cậy hơn.
- Lớp Thật của nhà hàng và bác sĩ bị nghi sai nhiều nhất (10,8%). Hai lĩnh vực này có ít dòng Thật (120 mỗi lĩnh vực ở train). Baseline lệch về lớp Giả (FPR OOF 0,43 theo nhật ký task 14), nên review Thật dễ bị đoán ngược.
- Chỉ đo, không sửa nhãn.

## 3. Cải thiện, đo trước/sau ([`truoc_sau_cai_thien.csv`](truoc_sau_cai_thien.csv), [`.png`](truoc_sau_cai_thien.png))

| Bước | Số dòng | Uniqueness | Validity | Consistency |
|---|---:|---:|---:|---:|
| V0 (thô) | 2.836 | 0,9986 | 0,9900 | 1,0000 |
| + (1) chuẩn hoá văn bản | 2.836 | 0,9986 | 0,9999 | 1,0000 |
| + (2) khử trùng chính xác | 2.832 | 1,0000 | 0,9999 | 0,9934 |
| + (3) khử gần trùng | 2.832 | 1,0000 | 0,9999 | 0,9934 |

Cải thiện (4), điền khuyết cột S2, không áp dụng: bộ này không có S2, và các ô trống (`entity`, `ott_fold` ngoài khối OpSpam) là trống theo thiết kế.

## 4. AccTEMPO Tầng 2 ([`acctempo_cau_hinh.csv`](acctempo_cau_hinh.csv), [`acctempo_M2_M1.csv`](acctempo_M2_M1.csv), [`acctempo_mat_phang_chan_doan.png`](acctempo_mat_phang_chan_doan.png))

Thiết lập giống v1-opspam: huấn luyện 1.701 dòng train, chấm 566 dòng val. V0 và V1 cho mô hình thấy thêm `polarity`, `writer_type`, `domain`; V2 chỉ thấy văn bản.

| Phiên bản | Macro-F1 TB | S_san+ TB | s_leak | M2 P1 | M2 P2 | M2 P3 | M2 P4 | **M1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | 1,0000 | 0,0000 | 0,000 | 0 | 0 | 0 | 0 | **0,0000** |
| V1 | 1,0000 | 0,0000 | 0,000 | 0 | 0 | 0 | 0 | **0,0000** |
| V2 | 0,7131 | 0,6553 | 0,500 | 0,6806 | 0,6811 | 0,6888 | 0,7102 | **0,6853** |

- Như ở v1-opspam: `writer_type` trùng nhãn, nên V0 và V1 có Macro-F1 = 1,0 nhưng M1 = 0 (nằm ở Q2).
- V2: Macro-F1 P4 của LR là 0,7508, bằng số val của baseline task 14 (0,750771).
- M1 của v1-deception (0,685) thấp hơn v1-opspam (0,711). Bộ đa lĩnh vực khó hơn, và LR, NB-SVM vẫn thiếu tự tin (s_ent ≈ 0,08).

## 5. Giới hạn

Giống v1-opspam. Thêm hai điểm:
- Nhà hàng và bác sĩ chỉ có 120 dòng Thật ở train, nên tỷ lệ nghi sai theo lĩnh vực dao động lớn.
- Không có Accuracy cho Tầng 1, vì bộ này toàn review người viết.
