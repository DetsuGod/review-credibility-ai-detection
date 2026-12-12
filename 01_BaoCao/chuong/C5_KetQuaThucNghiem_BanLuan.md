# CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN

## 5.1. Kết quả trên tập thẩm định và độ ổn định năm hạt giống nhánh Transformer và LLM

### 5.1.1. Kết quả nhánh Transformer Tầng 1

Trên tập val nguồn S2 (6.057 đánh giá) ở seed 317, cả ba cấu hình Transformer Tầng 1 đều vượt ngưỡng phân tách AI. DeBERTa-v3-base + Cross-Entropy [1] dẫn đầu với Macro-F1 0,9815 (CI95 [0,9780; 0,9849]), F1 lớp AI 0,9815, ROC-AUC 0,9986, PR-AUC 0,9987, ECE 0,0095 và FPR trên S2 2,18% tại ngưỡng 0,50 (OOF 5-fold 0,9754); kiểm tra lệch miền trên 319 đánh giá người thật OpSpam chỉ có FPR 0,31% (1/319), đạt chặt KPI-04 dưới 1%.

Biến thể DeBERTa-v3-base + CoCoDet CSM-Loss [2] đạt OOF 0,9764, Macro-F1 trên S2 0,9771 (CI95 [0,9732; 0,9807], F1 lớp AI 0,9774, ROC-AUC 0,9985, PR-AUC 0,9979) và FPR lệch miền OpSpam 0,63% (2/319), nhưng hệ số phóng đại s = 30 làm xác suất sắc hơn (ECE 0,0230, FPR trên S2 3,96%). DistilBERT [3] đạt Macro-F1 0,9761 (F1 lớp AI 0,9764, OOF 0,9772, ECE 0,0190) với learning rate nhanh gấp 4,2 lần (255,46 MB), nhưng FPR lệch miền OpSpam lên tới 1,57% (5/319), vượt trần KPI-04. Khi bỏ dấu câu cuối, Macro-F1 giảm xuống 0,9544 (DeBERTa CE, ROC-AUC 0,9975), 0,9471 (CoCoDet) và 0,9532 (DistilBERT), chứng tỏ mô hình khai thác dấu câu nhưng vẫn giữ năng lực ngữ nghĩa. Do đó, DeBERTa-v3-base + CE được chọn cho Tầng 1, đáp ứng KPI-04 với chi phí GPU hợp lý; hạn chế là S2 chỉ đại diện cho GPT-2.

### 5.1.2. Kết quả nhánh Transformer và LLM Tầng 2 trên tập thẩm định

Ở seed 317 (ngưỡng 0,50), Qwen2.5-3B + rsLoRA 4-bit (M0) [6] vượt hai Transformer mã hóa trên mọi lát cắt: Macro-F1 đạt 0,9248 trên v1-opspam (FPR 6,92%, ECE 0,0526; 4-fold Ott 0,9304 +/- 0,0082), 0,9121 trên v1-deception (FPR 13,81%) và 0,8983 ở chéo lĩnh vực nhà hàng và bác sĩ (FPR 10,00%). DeBERTa-v3-base [4] đạt lần lượt 0,8765 (FPR 22,01%; 4-fold Ott 0,8901 +/- 0,0098), 0,8486 và 0,7425; RoBERTa-base + Enhanced LSTM [5] đạt 0,8273 (4-fold Ott 0,8862 +/- 0,0499), 0,8727 (miền bác sĩ 0,9189) và 0,7228.

Trên 5 seed (2026 đến 2030) và tổ hợp (Bảng 5.1, Hình 5.1), Qwen2.5-3B M0 vượt DeBERTa-v3-base có ý nghĩa thống kê theo bootstrap ghép cặp tổ hợp: +0,0770 trên v1-opspam (CI95 [+0,0418; +0,1129]), +0,0768 trên v1-deception ([+0,0515; +0,1031]) và +0,1382 ở chéo lĩnh vực ([+0,0802; +0,2005]). Tuy nhiên, ở ngưỡng 0,50, M0 vẫn có FPR trung bình vượt KPI-03 10% (11,82% OpSpam, 12,55% Deception, 28,50% chéo lĩnh vực); dù ngưỡng OOF (0,530 và 0,580) đưa FPR tổ hợp về 9,43% và 9,21%, nhánh vẫn cần cơ chế giảm tố oan và hiệu chuẩn sâu hơn ở Hướng 2.

*Bảng 5.1. Kết quả năm hạt giống và tổ hợp của hai mô hình Transformer và LLM Tầng 2 trên tập thẩm định*

| Bộ dữ liệu              | Mô hình (ngưỡng)   | Macro-F1 (5 seed) | Recall lớp Giả (5 seed) | FPR tố oan (5 seed) | ECE (5 seed) | Macro-F1 (Tổ hợp) | FPR (Tổ hợp) |
| -------------------------- | ---------------------- | ----------------- | ------------------------- | -------------------- | ------------ | ------------------- | -------------- |
| v1-opspam (N = 319)        | DeBERTa-v3-base (0,50) | 0,8443 +/- 0,0212 | 94,75%                    | 25,53%               | 0,0899       | 0,8446              | 25,79%         |
| v1-opspam (N = 319)        | Qwen2.5-3B M0 (0,50)   | 0,9015 +/- 0,0175 | 92,13%                    | 11,82%               | 0,0659       | 0,9216              | 10,06%         |
| v1-opspam (N = 319)        | Qwen2.5-3B M0 (0,530)  | -                 | -                         | -                    | -            | 0,9216              | 9,43%          |
| v1-deception (N = 566)     | DeBERTa-v3-base (0,50) | 0,8400 +/- 0,0095 | 95,35%                    | 29,12%               | 0,0831       | 0,8431              | 29,29%         |
| v1-deception (N = 566)     | Qwen2.5-3B M0 (0,50)   | 0,9082 +/- 0,0047 | 93,76%                    | 12,55%               | 0,0643       | 0,9199              | 11,30%         |
| v1-deception (N = 566)     | Qwen2.5-3B M0 (0,580)  | -                 | -                         | -                    | -            | 0,9274              | 9,21%          |
| Chéo lĩnh vực (N = 191) | DeBERTa-v3-base (0,50) | 0,7175 +/- 0,0756 | -                         | 55,00%               | -            | 0,7153              | 56,25%         |
| Chéo lĩnh vực (N = 191) | Qwen2.5-3B M0 (0,50)   | 0,8457 +/- 0,0441 | -                         | 28,50%               | -            | 0,8534              | 28,75%         |

![Hình 5.1. Độ ổn định năm hạt giống của hai mô hình Transformer và LLM Tầng 2 trên tập thẩm định](../../06_Results/b6_mo_hinh/id40_outputs/t40_v1_5seed_stability.png)

## 5.2. Kết quả đối chứng bốn nấc kiến trúc nâng cao Hướng 2 trên tập thẩm định

Đối chứng bốn M0, M1, M2 và M2_cal trên 5 seed và tổ hợp được tổng hợp ở Bảng 5.2 và Hình 5.2. Trên v1-opspam, M1 (bổ sung Gated Fusion 12 đặc trưng Ott [7]) tăng Macro-F1 năm hạt giống từ 0,9015 +/- 0,0175 lên 0,9209 +/- 0,0027, giảm độ lệch chuẩn 6,6 lần và thắng 5/5 hạt giống (bootstrap +0,0195, CI95 [+0,0063; +0,0339]), đưa FPR từ 11,82% xuống 9,81%. Chuyển sang M2_cal (T* = 0,7696, tau_2* = 0,550), FPR giảm sâu còn 8,30% (tổ hợp 8,81%, Recall lớp Giả 94,38%, Macro-F1 tổ hợp 0,9279), ECE giảm từ 0,0668 xuống 0,0453 (tổ hợp 0,0319); tuy nhiên chênh lệch tổ hợp M2_cal so với M0 không có ý nghĩa thống kê (+0,0063, CI95 [-0,0126; +0,0252]).

Trên chéo lĩnh vực (191 mẫu nhà hàng và bác sĩ), Macro-F1 năm hạt giống tăng từ 0,8457 lên 0,8808 +/- 0,0107 ở M2 (bootstrap +0,0351, CI95 [+0,0079; +0,0627]), còn FPR giảm từ 28,50% xuống 17,00% ở M2_cal (nhà hàng đạt 0,9375, FPR 7,50%; bác sĩ 0,8288, FPR 27,50%). Trên v1-deception hỗn hợp, M2_cal (T* = 0,7517, ngưỡng 0,605) kéo ECE từ 0,0643 xuống 0,0294 nhưng FPR dừng ở 10,80% (tổ hợp 10,46%) do đánh giá giả nhân viên nội bộ khó tách. Như vậy, Hướng 2 đáp ứng tốt KPI-01 đến KPI-03 trên khách sạn và nhà hàng, nhưng còn hạn chế ở miền bác sĩ khi thiếu mẫu huấn luyện đích.

*Bảng 5.2. Kết quả đối chứng bốn nấc kiến trúc nâng cao Hướng 2 trên tập thẩm định*

| Bộ dữ liệu              | Cấu hình (ngưỡng) | Macro-F1 (5 seed) | FPR tố oan (5 seed) | ECE (5 seed) | Macro-F1 (Tổ hợp) | FPR (Tổ hợp) | ECE (Tổ hợp) |
| -------------------------- | --------------------- | ----------------- | -------------------- | ------------ | ------------------- | -------------- | -------------- |
| v1-opspam (N = 319)        | M0 (0,50)             | 0,9015 +/- 0,0175 | 11,82%               | 0,0659       | 0,9216              | 10,06%         | 0,0334         |
| v1-opspam (N = 319)        | M0 (0,530)            | 0,9059 +/- 0,0154 | 10,82%               | -            | 0,9216              | 9,43%          | 0,0334         |
| v1-opspam (N = 319)        | M1 (0,50)             | 0,9209 +/- 0,0027 | 9,81%                | 0,0557       | 0,9279              | 9,43%          | 0,0424         |
| v1-opspam (N = 319)        | M2 (0,50)             | 0,9153 +/- 0,0104 | 9,81%                | 0,0668       | 0,9247              | 9,43%          | 0,0503         |
| v1-opspam (N = 319)        | M2_cal (0,550)        | 0,9153 +/- 0,0122 | 8,30%                | 0,0453       | 0,9279              | 8,81%          | 0,0319         |
| v1-deception (N = 566)     | M0 (0,50)             | 0,9082 +/- 0,0047 | 12,55%               | 0,0643       | 0,9199              | 11,30%         | 0,0389         |
| v1-deception (N = 566)     | M1 (0,50)             | 0,9149 +/- 0,0086 | 11,05%               | 0,0578       | 0,9254              | 10,46%         | 0,0283         |
| v1-deception (N = 566)     | M2 (0,50)             | 0,9098 +/- 0,0088 | 13,14%               | 0,0349       | 0,9213              | 12,55%         | 0,0327         |
| v1-deception (N = 566)     | M2_cal (0,605)        | 0,9090 +/- 0,0117 | 10,80%               | 0,0294       | 0,9130              | 10,46%         | 0,0295         |
| Chéo lĩnh vực (N = 191) | M0 (0,50)             | 0,8457 +/- 0,0441 | 28,50%               | -            | 0,8534              | 28,75%         | 0,0909         |
| Chéo lĩnh vực (N = 191) | M1 (0,50)             | 0,8685 +/- 0,0090 | 22,50%               | -            | 0,8833              | 22,50%         | 0,0794         |
| Chéo lĩnh vực (N = 191) | M2 (0,50)             | 0,8808 +/- 0,0107 | 18,50%               | -            | 0,8845              | 20,00%         | 0,0819         |
| Chéo lĩnh vực (N = 191) | M2_cal (0,550)        | 0,8628 +/- 0,0127 | 17,00%               | -            | 0,8803              | 17,50%         | 0,0325         |

![Hình 5.2. Kết quả đối chứng bốn nấc kiến trúc nâng cao Hướng 2 trên năm hạt giống và tổ hợp](../../06_Results/h1_nang_cao/huong2_full/t40_1_huong2_ablation_m0_m1_m2.png)

## 5.3. Đối chiếu kết quả kiểm thử chính thức của SYS-05 và nhánh Transformer và LLM

Khi mở tập test một lần duy nhất theo số liệu chốt, hệ thống SYS-05 (Tầng 1 DeBERTa-v3-base + CE ngưỡng 0,50 và Tầng 2 M2_cal tại T* = 0,7696, ngưỡng 0,550 trên 3.342 mẫu) đạt 7/7 cờ KPI-01 đến KPI-04: Macro-F1 ba lớp 0,9265 (CI95 [0,9077; 0,9452]), F1 lớp Thật 0,8850, F1 lớp Giả 0,9009, F1 lớp AI 0,9937, Recall lớp Giả 93,75%, FPR 5,06% (8/158), FPR lệch miền S1 0,31%, độ chính xác 98,35%, MCC 0,9130, ROC-AUC 0,9985 và ECE 0,0046 (vùng xám 0,18% hay 6/3.342 mẫu). Trung bình 5 seed trên tập kiểm thử đạt Macro-F1 0,9186 +/- 0,0019, Recall lớp Giả 92,88% +/- 1,05%, FPR 6,71% +/- 0,72% và ECE 0,0053 +/- 0,0004.

Phân rã từng tầng trên tập test trình bày tại Bảng 5.3. Ở Tầng 1, DeBERTa-v3-base + CE đạt Macro-F1 0,9744 trên S2 (6.056 mẫu, F1 AI 0,9747, ECE 0,0171) và FPR lệch miền 0,31% trên OpSpam (0,71% trên Deception: khách sạn 0,27%, nhà hàng 1,25%, bác sĩ 1,80%), đạt KPI-04. Ở Tầng 2 trên v1-opspam (318 mẫu), M2_raw đạt 0,9497 (vượt M0 +0,0157, CI95 [+0,0031; +0,0346]), còn M2_cal đạt 0,9465 (CI95 [0,9214; 0,9686]), giảm FPR từ 7,59% xuống 5,06% (Recall 94,38%). Trên v1-deception (565 mẫu), M2_cal đạt 0,9382 và kéo FPR từ 8,82% xuống 7,56% (bác sĩ 0,9613, nhà hàng 0,9500, khách sạn 0,9284). Trên chéo lĩnh vực (191 mẫu), M2_cal nâng Macro-F1 từ 0,8780 lên 0,8813 và cắt FPR từ 22,50% xuống 15,00% (nhà hàng 0,9375 / FPR 5,00%; bác sĩ 0,8310 / FPR 25,00%). Đối chiếu cho thấy không có quá khớp giữa validation và test.

*Bảng 5.3. Tổng hợp kết quả kiểm thử chính thức của SYS-05 và phân rã hai tầng nhánh Transformer và LLM*

| Phạm vi / Lát cắt               | Mô hình / Cấu hình          | Macro-F1          | Recall lớp Giả | FPR tố oan      | ECE              | Ghi chú KPI / Chi tiết                               |
| ---------------------------------- | ------------------------------- | ----------------- | ---------------- | ---------------- | ---------------- | ------------------------------------------------------ |
| Hệ 3 lớp v1-opspam (N = 3.342)   | SYS-05 (T1 DeBERTa + T2 M2_cal) | 0,9265            | 93,75%           | 5,06%            | 0,0046           | Đạt 7/7 cờ KPI-01 đến KPI-04; MCC 0,9130          |
| Hệ 3 lớp v1-opspam (5 seed)      | SYS-05 (trung bình 5 seed)     | 0,9186 +/- 0,0019 | 92,88% +/- 1,05% | 6,71% +/- 0,72%  | 0,0053           | Ổn định cao qua 5 hạt giống                       |
| Tầng 1 S2 (N = 6.056)             | DeBERTa-v3-base + CE            | 0,9744            | -                | 3,89% (S2)       | 0,0171           | F1 lớp AI 0,9747; FPR lệch miền S1 0,31% (KPI-04)   |
| Tầng 2 v1-opspam (N = 318)        | M0 (0,50) -> M2_cal (0,550)     | 0,9339 -> 0,9465  | 94,38% -> 94,38% | 7,59% -> 5,06%   | 0,0314 -> 0,0375 | M2_raw đạt 0,9497 (+0,0157 vs M0)                    |
| Tầng 2 v1-deception (N = 565)     | M0 (0,50) -> M2_cal (0,605)     | 0,9344 -> 0,9382  | -                | 8,82% -> 7,56%   | 0,0450 -> 0,0300 | Bác sĩ 0,9613; nhà hàng 0,9500; khách sạn 0,9284 |
| Tầng 2 chéo lĩnh vực (N = 191) | M0 (0,50) -> M2_cal (0,550)     | 0,8780 -> 0,8813  | -                | 22,50% -> 15,00% | 0,0962 -> 0,0543 | Nhà hàng FPR 5,00%; bác sĩ FPR 25,00%              |

## 5.4. Phân tích lỗi và giải thích mô hình nhánh Transformer và LLM

### 5.4.1. Hồ sơ bốn góc, phân tích năm mươi mẫu sai và tác động vùng xám

Phân tích hồ sơ bốn góc (dự đoán đúng và sai trên tập validation) của mô hình Hướng 2 M2 cho thấy hai quy luật định lượng rõ rệt: nhóm bị tố oan có trung vị tỷ lệ chi tiết chữ số bằng 0,000 (so với 0,901 ở đánh giá thật đoán đúng trên OpSpam và 0,840 trên Deception) cùng tỷ lệ từ nối tương phản thấp (0,307 và 0,000); ngược lại, nhóm đánh giá giả bị bỏ sót có trung vị từ tột bậc bằng 0,000 và tỷ lệ từ nối tương phản rất cao (0,897 và 0,917).

Đọc thủ công 50 mẫu sai duy nhất không trùng lặp (25 mẫu từ v1-opspam và 25 mẫu phi-OpSpam từ v1-deception) phân loại 13 nhóm lỗi cụ thể, tóm tắt trọng tâm trong Bảng 5.4. Đáng chú ý nhất là điểm mù ở đánh giá giả do nhân viên nội bộ viết (chiếm 11/50 mẫu sai, toàn bộ ở Deception), với tỷ lệ bỏ sót lên tới 19,64% (11/56 mẫu), cao gấp 4,5 lần so với đánh giá giả viết thuê (4,38%), do nhân viên hiểu rõ chi tiết dịch vụ thực tế. Các nhóm tố oan chủ yếu rơi vào đánh giá thật viết hoa mỹ kiểu quảng bá (5/50), phàn nàn kịch tính (5/50) hoặc văn phong chéo lĩnh vực thiếu neo không gian (5/50). Ngược lại, cơ chế hợp nhất có cổng Hướng 2 sửa đúng 6 ca mà M0 đoán sai (chiếm 6/50 mẫu đối chứng). Thử nghiệm vùng xám cho thấy khi chuyển các ca bất định sát ngưỡng (biên 0,10 trên OpSpam và Deception; 0,15 trên chéo lĩnh vực) sang kiểm duyệt viên, hệ thống chặn được 39,13% lỗi (9/23 ca) trên OpSpam (đưa tỷ lệ tố oan tự động về 4,70%, Macro-F1 tự động đạt 0,9532 với hàng đợi chỉ 6,27%), chặn 31,25% lỗi trên Deception (tỷ lệ tố oan tự động 8,33%) và chặn 50,00% lỗi (11/22 ca) trên tập chéo lĩnh vực (Macro-F1 tự động đạt 0,9310).

*Bảng 5.4. Tổng hợp các nhóm lỗi trọng tâm từ phân tích thủ công 50 mẫu sai của Tầng 2*

| Nhóm lỗi / Cơ chế                                 | Số mẫu (OpSpam / Deception) | Cơ chế gây lỗi điển hình                                                         | Tác động tới KPI                                     |
| ----------------------------------------------------- | ----------------------------- | --------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| Bỏ sót đánh giá giả do nhân viên nội bộ     | 11/50 (0 / 11)                | Nhân viên nội bộ dùng chi tiết thật, tỷ lệ sót 19,64% (gấp 4,5x viết thuê) | Giảm Recall lớp Giả ở Deception (KPI-02)             |
| Tố oan đánh giá thật khen hoa mỹ kiểu PR       | 5/50 (5 / 0)                  | Khách thật dùng nhiều từ tích cực cực đoan, thiếu chữ số                    | Tăng FPR tố oan trên OpSpam (KPI-03)                  |
| Tố oan đánh giá thật phàn nàn kịch tính      | 5/50 (5 / 0)                  | Văn phong cảm thán, phàn nàn gay gắt giống mẫu giả tiêu cực                  | Tăng FPR tố oan trên OpSpam (KPI-03)                  |
| Tố oan đánh giá thật chéo lĩnh vực thiếu neo | 5/50 (0 / 5)                  | Nhận xét ngắn ở bác sĩ và nhà hàng thiếu từ chỉ không gian                 | Tăng FPR chéo lĩnh vực lên 25,00% ở bác sĩ       |
| Ca giả sát dưới ngưỡng quyết định            | 4/50 (2 / 2)                  | Xác suất nằm ngay dưới ngưỡng tau_2*, vùng xám giữ lại được               | Hỗ trợ bởi hàng đợi vùng xám kiểm duyệt viên  |
| Các ca sửa đúng nhờ Hướng 2 Gated Fusion       | 6/50 (2 / 4)                  | M0 sai nhưng nhánh tâm lý-ngôn ngữ Hướng 2 kéo lại đúng                     | Nâng độ ổn định và giảm tố oan (KPI-01, KPI-03) |

### 5.4.2. Giải thích mô hình và khuyến nghị hành động

Để kiểm chứng cơ chế ra quyết định Hướng 2, nghiên cứu chạy Permutation Importance (5-fold OOF, 20 lần/fold kèm 2 cột nhiễu đối chứng) và Integrated Gradients [8] (20 điểm Gauss-Legendre) kết hợp che từ trên DeBERTa-v3-base (Hình 5.3). Mô hình giải thích cổng g đạt R^2 = 0,8011 (Spearman 0,8990) trên v1-opspam với từ ngữ cảnh ngoài lề (+0,3820) và từ nối tương phản (+0,3012) dẫn đầu (nhiễu đối chứng <= 0,0004); trên v1-deception đạt R^2 = 0,7322 (Spearman 0,8628) với đại từ ngôi 1 số ít (+0,6007) và tỷ lệ chữ số (+0,1775) dẫn đầu (nhiễu <= 0,0011). Ở xác suất đầu ra cuối, bộ ba dẫn dắt ổn định nhất là tỷ lệ chữ số (+0,1921 OpSpam, +0,2567 Deception), đại từ ngôi 1 số ít và từ chỉ không gian (nhiễu <= 0,0061).

Ở mức từng từ trên DeBERTa-v3-base [8], tổng Integrated Gradients khớp dấu độ chênh logit trên 10/10 mẫu thẩm định: chi tiết bãi đỗ xe ở Hilton kéo về Thật (-0,518), từ địa danh lặp theo tên thương hiệu Sofitel kéo về Giả (+0,288), còn phép che từ xác nhận loại bỏ tên bác sĩ viết hoa làm giảm xác suất 0,1416. Từ đó, nghiên cứu đề xuất bốn hành động: (1) kích hoạt vùng xám biên 0,10 (0,15 cho miền mới) để chặn 31% đến 50% lỗi trước khi tố oan (giữ KPI-03); (2) bổ sung dữ liệu hoặc ngưỡng riêng cho miền bác sĩ và giả nhân viên nội bộ; (3) kẹp trần (winsorize) đặc trưng tỷ lệ chữ viết hoa trong nhánh tâm lý-ngôn ngữ Hướng 2 để loại bỏ định kiến với đánh giá giả viết hoa toàn bài; và (4) xử lý đầu-cuối văn bản vượt 512 token (tránh cắt cụt mẫu 564 từ).

![Hình 5.3. Giải thích cơ chế cổng Hướng 2 bằng Permutation Importance có nhiễu đối chứng và Integrated Gradients mức từ trên DeBERTa-v3-base](../../06_Results/b7_danh_gia/id45_t2_llm_outputs/t45_llm_explainability_ig_perm.png)

## Tài liệu tham khảo (Phần nhánh Transformer, LLM và Hướng 2 - Kiệt ghép vào REF_TaiLieuThamKhao.md và đánh lại số toàn báo cáo)

[1] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023, doi: 10.48550/arXiv.2111.09543.

[2] Y. Chen, J. Chen, G. Mo, X. Chen, B. He, X. Han, and L. Sun, "CoCoNUTS: Concentrating on content while neglecting uninformative textual styles for AI-generated peer review detection," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2026, doi: 10.18653/v1/2026.acl-long.1240.

[3] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," *arXiv preprint arXiv:1910.01108*, 2019, doi: 10.48550/arXiv.1910.01108.

[4] R. Geetha et al., "High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm," *Sci. Rep.*, vol. 15, 2025.

[5] R. Mohawesh et al., "Fake review detection using transformer-based enhanced LSTM and RoBERTa," *Int. J. Cogn. Comput. Eng.*, vol. 5, pp. 250-258, 2024.

[6] M. S. U. Miah, M. M. Anika, W. Shi, and R. Huang, "Hidden in plain sight: Evaluation of the deception detection capabilities of LLMs in multimodal settings," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2025.

[7] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in *Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT)*, Portland, OR, USA, 2011, pp. 309-319.

[8] M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 3319-3328.
