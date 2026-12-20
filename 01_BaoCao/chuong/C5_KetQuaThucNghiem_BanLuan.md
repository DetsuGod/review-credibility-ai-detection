# CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN

Chương này báo cáo toàn bộ kết quả thực nghiệm trên dữ liệu thuần văn bản đã khóa theo đúng trình tự tách biệt giữa giai đoạn chọn mô hình trên tập thẩm định và lượt kiểm thử chính thức một lần duy nhất.

## 5.1. Kết quả trên tập thẩm định và độ ổn định năm hạt giống

Toàn bộ quá trình sàng lọc, tinh chỉnh siêu tham số và đánh giá ổn định năm hạt giống (2026 đến 2030) chỉ thực hiện trên tập thẩm định của OpSpam (319 mẫu từ 4 khách sạn mới) và Deception (566 mẫu ba lĩnh vực); tập kiểm thử được niêm phong hoàn toàn.

### 5.1.1. Tầng 1: phân loại văn bản do AI tạo sinh và văn bản của người

Trên 6.057 mẫu thẩm định S2, trong nhóm học máy cổ điển (hạt giống 317), LightGBM (SVD128 + 12 đặc trưng văn phong) dẫn đầu với Macro-F1 đạt 0,94766 (vượt mốc Hồi quy logistic 0,93477 với mức tăng +0,01289 có ý nghĩa thống kê), ECE 0,01356 và nhận nhầm ngoài miền chỉ 0,31% trên OpSpam, 0,35% trên Deception. Calibrated LinearSVC đạt 0,94435, NBSVM đạt 0,92215 (0,00% trên OpSpam), trong khi TextCNN (0,92945) và GPT-2 không tinh chỉnh [39] (0,93809) đều có nhận nhầm ngoài miền vượt trần 1,00% (1,25% và 2,19%).

Ở nhánh Transformer (Bảng 5.1 và Hình 5.1), cả ba cấu hình đều vượt xa ngưỡng 0,95 của KPI-04. DistilBERT đạt 0,9761 nhưng nhận nhầm OpSpam tới 1,57%; CoCoDet [17] đạt trung bình năm hạt giống 0,98144 nhưng nhận nhầm trung bình 1,25%. Ngược lại, DeBERTa-v3-base dùng entropy chéo [16] đạt 0,98094 (tổ hợp 0,98398), giữ nhận nhầm trung bình 1,00% (hạt giống 2026 chỉ 0,31% trên OpSpam và 0,78% trên Deception) và vẫn đạt 0,9544 khi bỏ dấu câu cuối, nên được chốt làm bộ lọc Tầng 1 chính thức.

![Hình 5.1. Độ ổn định năm hạt giống của hai ứng viên Transformer Tầng 1 trên tập thẩm định S2 và tỷ lệ nhận nhầm ngoài miền](../../06_Results/b6_mo_hinh/id41_outputs/t41_t1_5seed_stability.png)

### 5.1.2. Tầng 2: đối chứng học máy, học sâu với Transformer và mô hình ngôn ngữ lớn

Kiểm chứng tái lập chuẩn theo bài báo gốc trên Ott 1.600 bài cho thấy LinearSVC đạt độ chính xác 88,88% (so với 89,6% đến 89,8% của Ott [2]) và Multi-View Stacking đạt F1 dương 0,8889 (so với 0,891 của Melleng [30]). Trên tập thẩm định thuần văn bản, Hybrid Calibrated LinearSVC dẫn đầu nhánh nhẹ trên cả OpSpam (0,8679, tất định 5 hạt giống) và Deception (0,8328, vượt cơ sở +0,0820), theo sau là Inductive Attr-Attn (0,8432 / 0,8192 ở lượt Optuna; trung bình 5 hạt giống 0,8131 / 0,7861). Hai mạng học sâu thuần chuỗi PosAtt-BiLSTM (0,7677) và Aspect-CNN-LSTM (0,6995) quá khớp trên cỡ mẫu nhỏ. Tuy nhiên, toàn bộ nhánh học máy và học sâu chạm trần dưới 0,87 với FPR 15,7% đến 23,9% (chưa đạt KPI-03).

Ở nhánh Transformer và LLM (Bảng 5.1 tổng hợp các đại diện tiêu biểu của từng họ ở cả hai tầng; Hình 5.2 minh họa độ ổn định năm hạt giống), Qwen2.5-3B rsLoRA 4-bit (M0) [29] vượt trội cả DeBERTa-v3-base [27] lẫn RoBERTa-LSTM (0,8273 trên OpSpam và 0,8727 trên Deception). Kiểm định Bootstrap 2.000 lượt xác nhận tổ hợp 5 hạt giống Qwen2.5-3B vượt DeBERTa-v3-base tới +0,07695 trên OpSpam, +0,07680 trên Deception và +0,13817 trên 191 mẫu chéo lĩnh vực (nhà hàng và bác sĩ). Tại ngưỡng OOF (0,530 và 0,580), M0 là ứng viên cơ bản duy nhất thỏa đồng thời KPI-02 (Recall 93,75% và 94,50%) và KPI-03 (FPR 9,43% và 9,21%), dù còn yếu ở ô tiêu cực ngắn Deception (0,7471) và chéo miền bác sĩ (FPR 45,00%).

*Bảng 5.1. Tổng hợp hiệu năng tập thẩm định và độ ổn định năm hạt giống (2026 đến 2030) ở hai tầng*

| Tầng và bộ dữ liệu | Mô hình thuần văn bản | Macro-F1 5 hạt giống | Tổ hợp 5 hạt giống | Recall đích | FPR tố oan | ROC-AUC | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| T1: S2 (6.057) | TF-IDF + Hồi quy logistic | 0,93477 (seed 317) | - | 92,16% | 5,21% (S1: 0,31%) | 0,9821 | 0,0924 |
| T1: S2 (6.057) | LightGBM (SVD128 + văn phong) | 0,94766 (seed 317) | - | 94,41% | 4,85% (S1: 0,31%) | 0,9899 | 0,0136 |
| T1: S2 (6.057) | DeBERTa-v3-base + CoCoDet | 0,98144 ± 0,00196 | 0,98365 | 98,64% | 2,36% (S1: 1,25%) | 0,9978 | 0,0112 |
| T1: S2 (6.057) | DeBERTa-v3-base + CE (chính) | 0,98094 ± 0,00407 | 0,98398 | 98,94% | 2,89% (S1: 1,00%) | 0,9981 | 0,0105 |
| T2: OpSpam (319) | TF-IDF + Hồi quy logistic | 0,85270 (seed 317) | - | 85,62% | 15,09% | 0,9149 | 0,2499 |
| T2: OpSpam (319) | Hybrid CalibLinearSVC | 0,86787 ± 0,00000 | 0,86787 | 92,50% | 18,87% | 0,9232 | 0,0685 |
| T2: OpSpam (319) | Inductive Attr-Attn | 0,81310 ± 0,01700 | 0,82130 | 81,25% | 16,98% | 0,9152 | 0,0856 |
| T2: OpSpam (319) | DeBERTa-v3-base | 0,84428 ± 0,02116 | 0,84463 | 95,00% | 25,79% | 0,9479 | 0,0889 |
| T2: OpSpam (319) | Qwen2.5-3B rsLoRA M0 (0,530) | 0,90589 ± 0,01536 | 0,92160 | 93,75% | 9,43% | 0,9761 | 0,0333 |
| T2: Deception (566) | Hybrid CalibLinearSVC | 0,83279 ± 0,00000 | 0,83279 | 89,60% | 23,85% | 0,9070 | 0,0581 |
| T2: Deception (566) | Inductive Attr-Attn | 0,78610 ± 0,01020 | 0,78830 | 79,20% | 20,92% | 0,8836 | 0,0542 |
| T2: Deception (566) | DeBERTa-v3-base | 0,84001 ± 0,00948 | 0,84306 | 96,02% | 29,29% | 0,9409 | 0,0763 |
| T2: Deception (566) | Qwen2.5-3B rsLoRA M0 (0,580) | 0,90662 ± 0,00558 | 0,92741 | 94,50% | 9,21% | 0,9738 | 0,0389 |

![Hình 5.2. So sánh độ ổn định năm hạt giống và hiệu năng tổ hợp giữa Qwen2.5-3B rsLoRA và DeBERTa-v3-base trên ba lát cắt Tầng 2](../../06_Results/b6_mo_hinh/id40_outputs/t40_v1_5seed_stability.png)

## 5.2. Kết quả làm giàu dữ liệu và kiến trúc hợp nhất có cổng Qwen2.5-3B

### 5.2.1. Đối chứng bốn ngữ cảnh làm giàu dữ liệu (D0 đến D3)

Toàn bộ 84 cấu hình thử nghiệm làm giàu (60 đơn tầng và 24 đường ống hai tầng, 5 hạt giống trên 3.343 mẫu thẩm định có nhãn ba lớp đầy đủ, tức loại phần Người của S2 không có nhãn thật hay giả) khẳng định ghép bảng làm giàu không cải thiện các mô hình ngôn ngữ tiền huấn luyện (Bảng 5.2 và Hình 5.3). Trong 42 phép kiểm định đơn tầng so với D0, chỉ 1 phép tăng có ý nghĩa (HistGBDT Tầng 1 tăng +0,0058 ở D1 nhờ 2 cột độ dài bù thông tin mất khi nén SVD, còn 4 cột cụm và ngoại lai làm giảm -0,00066); trên Transformer và LLM có 0 trên 14 phép cải thiện. Ở đường ống ba lớp, cụm dẫn đầu C5 đạt 0,8632 (FPR 7,55%) ngay tại D0: thêm D2 chỉ nhích +0,0019 không có ý nghĩa thống kê, còn thêm D1 (-0,0078) hay D3 (-0,0061) làm giảm Macro-F1 do logit LLM đã áp đảo gấp 25 lần trên OpSpam và 364 lần trên Deception.

![Hình 5.3. Đối chiếu trực diện sáu cụm đường ống hai tầng trên bốn ngữ cảnh làm giàu về Macro-F1, vùng chấp nhận KPI và F1 từng lớp](../../06_Results/b5_phan_tich_lam_giau/raw_vs_enriched/t37_v1_clusters_head_to_head.png)

### 5.2.2. Đối chứng bốn nấc kiến trúc hợp nhất có cổng và cơ chế cổng trộn

Trái ngược với ghép bảng ở đầu ra, hợp nhất sâu 12 đặc trưng tâm lý ngôn ngữ Ott [2] vào tầng ẩn 512 chiều của Qwen2.5-3B qua cổng trộn học được (M1), hàm mất mát bất đối xứng (M2) và hiệu chuẩn OOF (M2 hiệu chuẩn) tạo bước tiến rõ rệt (Bảng 5.2 và Hình 5.4). Thêm cổng trộn M1 nâng trung bình 5 hạt giống thêm +0,01945 trên OpSpam (thắng 5 trên 5 hạt giống) và +0,01211 trên ba lớp, đồng thời giảm độ lệch chuẩn 6,6 lần (từ 0,01752 xuống 0,00267). Ở cấu hình hoàn thiện, M2 hiệu chuẩn đạt tổ hợp cao nhất (0,92787 trên Tầng 2 và 0,90733 trên ba lớp), hạ FPR xuống 8,81% và ECE xuống 0,0319.

Lợi ích của kiến trúc cổng thể hiện rõ nhất khi chuyển sang 191 mẫu chéo lĩnh vực (nhà hàng và bác sĩ): M2 tăng trung bình 5 hạt giống thêm +0,03510 có ý nghĩa thống kê. Ở mức tổ hợp, M2 hiệu chuẩn giảm mạnh FPR miền bác sĩ từ 45,00% xuống 27,50%, giữ miền nhà hàng ở 7,50% (tổng chéo miền 17,50%) và giảm sai số hiệu chuẩn ECE gần 2,8 lần (từ 0,0909 xuống 0,0325).

*Bảng 5.2. Kết quả sáu cụm đường ống làm giàu (D0) và đối chứng bốn nấc kiến trúc hợp nhất có cổng trên tập thẩm định*

| Nhóm thí nghiệm | Cấu hình đánh giá | Macro-F1 5 hạt giống | Tổ hợp 5 hạt giống | Recall giả | FPR tố oan | ECE | Chéo miền (191 mẫu) |
|---|---|---:|---:|---:|---:|---:|---:|
| Làm giàu (3 lớp, D0) | C0 Baseline (LR + LR) | 0,7619 | - | 86,25% | 15,09% | - | - |
| Làm giàu (3 lớp, D0) | C1 Tuyến tính (CalibSVC x2) | 0,8173 | - | 87,50% | 16,35% | - | - |
| Làm giàu (3 lớp, D0) | C2 GBDT (HistGBDT x2) | 0,6666 | - | 82,50% | 25,16% | - | - |
| Làm giàu (3 lớp, D0) | C3 Học sâu nhẹ (MLP; D1: 0,7191) | 0,6916 | - | 83,13% | 21,26% | - | - |
| Làm giàu (3 lớp, D0) | C4 Transformer (DeBERTa x2) | 0,8358 | - | 95,63% | 19,50% | - | - |
| Làm giàu (3 lớp, D0) | C5 SOTA cơ bản (DeBERTa + Qwen) | 0,8632 | - | 92,50% | 7,55% | - | - |
| Cổng (T2 OpSpam) | M0 Qwen3B + CE (0,530) | 0,90589 ± 0,01536 | 0,92160 | 93,75% | 9,43% | 0,0333 | 0,8534 (FPR 28,75%) |
| Cổng (T2 OpSpam) | M1 Hợp nhất cổng + CE (0,50) | 0,92093 ± 0,00267 | 0,92785 | 94,00% | 9,43% | 0,0424 | 0,8833 (FPR 22,50%) |
| Cổng (T2 OpSpam) | M2 Cổng + Bất đối xứng + OOF (0,550) | 0,91531 ± 0,01219 | 0,92787 | 94,38% | 8,81% | 0,0319 | 0,8803 (FPR 17,50%) |
| Đường ống 3 lớp C5 | C5 kết hợp M0 (0,50) | 0,89016 ± 0,01082 | 0,90266 | 93,75% | 10,06% | 0,0061 | - |
| Đường ống 3 lớp C5 | C5 kết hợp M1 (0,50) | 0,90227 ± 0,00171 | 0,90657 | 94,38% | 9,43% | 0,0068 | - |
| Đường ống 3 lớp C5 | C5 kết hợp M2 hiệu chuẩn (0,550) | 0,89981 ± 0,00736 | 0,90733 | 93,75% | 8,81% | 0,0051 | - |

Cổng trộn duy trì ổn định quanh 0,616 đến 0,624 (khoảng 62% ngữ nghĩa và 38% tâm lý) và tự điều tiết theo từng bài (Hình 5.4): giảm về 0,612 đến 0,617 ở bài ngắn giàu đại từ để mượn tín hiệu tâm lý (nâng ô tích cực ngắn chéo miền +0,0718 và giảm FPR từ 40,00% xuống 25,00%), tăng lên 0,625 đến 0,628 ở bài dài giàu chữ số giúp ô tiêu cực dài OpSpam đạt FPR 0,00%.

![Hình 5.4. Cơ chế phân hóa cổng trộn theo nhãn và độ dài, hiệu quả trên sáu ô cực tính nhân độ dài và mức cắt giảm tố oan chéo lĩnh vực](../../06_Results/h1_nang_cao/phan_tich_vi_sao/t49_huong2_gate_and_slices.png)

## 5.3. Kết quả kiểm thử chính thức một lần duy nhất trên tập kiểm thử

Tập kiểm thử OpSpam hợp nhất có nhãn ba lớp đầy đủ gồm 3.342 mẫu (158 Thật và 160 Giả từ 4 khách sạn hoàn toàn mới, kết hợp 3.024 AI; loại các dòng Người thuộc S2 không rõ thật hay giả) được mở đúng một lần duy nhất cho cả năm hệ thống đăng ký trước (Bảng 5.3 và Hình 5.5).

*Bảng 5.3. Kết quả kiểm thử chính thức một lần duy nhất của năm hệ thống đăng ký trước trên tập kiểm thử OpSpam (3.342 mẫu)*

| Hệ thống (ngưỡng T1 / T2) | Macro-F1 (CI 95%) | F1 Thật | F1 Giả | F1 AI | Recall Giả | FPR tố oan | ECE | Vùng xám (Auto FPR) | Đối chiếu KPI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SYS-01 Baseline (LR+LR; 0,50/0,500) | 0,72741 (0,7049-0,7503) | 0,5147 | 0,7177 | 0,9498 | 85,00% | 11,39% | 0,1580 | 8,68% (6,40%) | Không đạt |
| SYS-02 Nhẹ (CE+HybridSVC; 0,50/0,610) | 0,86913 (0,8438-0,8956) | 0,7859 | 0,8278 | 0,9937 | 85,62% | 15,19% | 0,0083 | 0,93% (9,72%) | Không đạt (FPR) |
| SYS-03 (M0 0,50; 0,50/0,500) | 0,91867 (0,8978-0,9391) | 0,8902 | 0,8721 | 0,9937 | 93,75% | 7,59% | 0,0037 | 0,45% (5,26%) | Đạt KPI-01..04 |
| SYS-03 (M0 0,530; 0,50/0,530) | 0,91861 (0,8981-0,9393) | 0,8916 | 0,8706 | 0,9937 | 92,50% | 6,33% | 0,0037 | 0,42% (5,19%) | Đạt KPI-01..04 |
| SYS-04 (M1 0,50; 0,50/0,500) | 0,92064 (0,8996-0,9404) | 0,8936 | 0,8746 | 0,9937 | 93,75% | 6,96% | 0,0075 | 0,15% (6,37%) | Đạt KPI-01..04 |
| SYS-05 (M2 thô; 0,50/0,500) | 0,92846 (0,9094-0,9472) | 0,8902 | 0,9015 | 0,9937 | 94,38% | 5,06% | 0,0059 | 0,42% (5,26%) | Đạt KPI-01..04 |
| SYS-05 chính thức (M2 OOF; 0,50/0,550) | 0,92651 (0,9077-0,9452) | 0,8850 | 0,9009 | 0,9937 | 93,75% | 5,06% | 0,0046 | 0,18% (5,06%) | Đạt 7/7 cờ KPI |

Hệ thống chính thức SYS-05 đạt trọn 7/7 cờ KPI-01 đến KPI-04: Macro-F1 0,92651 (Accuracy 98,35%, MCC 0,9130, Kappa 0,9115, ROC-AUC 0,9985), Recall Giả 93,75% (150/160 bài), FPR chỉ 5,06% (8/158 khách thật nhầm Giả, 0 ca nhầm AI) và ECE 0,0046; cả 5/5 hạt giống đơn lẻ ổn định trong 0,91864 ± 0,00188. Riêng Tầng 1 trên 6.056 mẫu S2 đạt Macro-F1 0,97440 (F1 AI 0,97471) với nhận nhầm ngoài miền 0,31% trên OpSpam và 0,71% trên Deception.

![Hình 5.5. Tổng hợp kết quả kiểm thử chính thức năm hệ thống đăng ký trước trên tập kiểm thử và đối chiếu các ngưỡng KPI](../../06_Results/b7_danh_gia/id51_outputs/t51_final_test_summary.png)

Bảng 5.4 phân rã hiệu năng Tầng 2 trên ba lát cắt kiểm thử và trình bày kiểm định Bootstrap ghép cặp 2.000 lượt. M2 hiệu chuẩn đạt 0,94654 trên OpSpam (độ lệch chuẩn 0,00314), 0,93822 trên Deception (bác sĩ 0,9613, nhà hàng 0,9500, khách sạn 0,9284) và trên 191 mẫu chéo miền giảm FPR từ 21,25% xuống 15,00% (bác sĩ từ 37,50% xuống 25,00%, nhà hàng giữ 5,00%) cùng ECE từ 0,0962 xuống 0,0543. Trên ba lớp, SYS-05 vượt trội có ý nghĩa thống kê chặt so với SYS-01 (+0,19911) và SYS-02 (+0,05738). So với SYS-03 và SYS-04, khoảng tin cậy 95% của chênh lệch Macro-F1 cắt qua 0 do cỡ mẫu kiểm thử Tầng 2 chỉ gồm 318 bài, nhưng giá trị thực tiễn quyết định của SYS-05 nằm ở việc giảm tố oan xuống mức thấp nhất (5,06% so với 6,33% và 6,96%), ổn định 5 hạt giống chặt hơn (độ lệch chuẩn 0,00314) và giúp toàn hệ thống vượt điểm hòa vốn kinh tế ở mục 5.5.

*Bảng 5.4. Phân rã hiệu năng Tầng 2 trên ba lát cắt kiểm thử và kiểm định Bootstrap ghép cặp ba lớp (2.000 lượt)*

| Tập kiểm thử / phép so sánh | Cấu hình (tổ hợp 5 hạt giống) | Macro-F1 (CI 95%) hoặc Chênh lệch | TB 5 hạt giống ± ĐLC | Recall Giả | FPR tố oan | ECE | Ý nghĩa |
|---|---|---:|---:|---:|---:|---:|:---:|
| T2: OpSpam (318) | M0 (0,530) | 0,93396 (0,9056-0,9591) | 0,91568 ± 0,01167 | 93,12% | 6,33% | 0,0314 | - |
| T2: OpSpam (318) | M1 (0,500) | 0,93710 (0,9088-0,9623) | 0,93893 ± 0,01157 | 94,38% | 6,96% | 0,0450 | - |
| T2: OpSpam (318) | M2 hiệu chuẩn (0,550) | 0,94654 (0,9214-0,9686) | 0,93395 ± 0,00314 | 94,38% | 5,06% | 0,0375 | - |
| T2: Deception (565) | M0 (0,580) | 0,93651 (0,9146-0,9564) | 0,92582 ± 0,00247 | 94,50% | 7,14% | 0,0450 | - |
| T2: Deception (565) | M2 hiệu chuẩn (0,605) | 0,93822 (0,9165-0,9582) | 0,92667 ± 0,00328 | 95,11% | 7,56% | 0,0300 | - |
| T2: Chéo miền (191) | M0 (0,530) | 0,88389 (0,8370-0,9232) | 0,86208 ± 0,01545 | 96,40% | 21,25% | 0,0962 | - |
| T2: Chéo miền (191) | M2 hiệu chuẩn (0,550) | 0,88127 (0,8345-0,9232) | 0,87130 ± 0,01525 | 90,99% | 15,00% | 0,0543 | - |
| Bootstrap 3 lớp | SYS-05 so với SYS-01 | +0,19911 (+0,1725 đến +0,2247) | - | - | - | - | Có |
| Bootstrap 3 lớp | SYS-05 so với SYS-02 | +0,05738 (+0,0351 đến +0,0814) | - | - | - | - | Có |
| Bootstrap 3 lớp | SYS-05 so với SYS-03 (0,530) | +0,00790 (-0,0022 đến +0,0198) | - | - | - | - | Cắt 0 |
| Bootstrap 3 lớp | SYS-05 so với SYS-04 (0,500) | +0,00587 (-0,0022 đến +0,0144) | - | - | - | - | Cắt 0 |

## 5.4. Phân tích lỗi và giải thích mô hình xuyên kiến trúc

Phân tích lỗi đọc thủ công được thực hiện hoàn toàn trên tập thẩm định (50 ca Tầng 1, 50 ca ML/DL và 50 ca duy nhất phủ 100% lỗi còn lại của M2 hiệu chuẩn). Chuyển sang M2 giảm gần 3 lần số ca tố oan (từ 41 xuống 14 ca trên OpSpam và từ 70 xuống 25 ca trên Deception). Phân tích định lượng chỉ ra hai mẫu hình đối lập rõ rệt: nhóm khách thật bị tố oan có trung vị mật độ chữ số bằng 0,000 (so với 0,840 đến 0,901 ở bài thật đoán đúng), còn nhóm bài giả bị bỏ sót viết tiết chế (trung vị tính từ cực đại bằng 0,000) và chủ động cài chữ số cụ thể (1,031).

Điểm mù lớn nhất của mô hình thuần văn bản là đánh giá giả do nhân viên nội bộ viết trên Deception (tỷ lệ bỏ sót 19,64%, gấp 4,5 lần người viết thuê ở mức 4,38%) và nhóm đánh giá tiêu cực ngắn (22,73%). Khi bật vùng xám biên 0,10 trên M2 hiệu chuẩn, chỉ 6,27% mẫu OpSpam vào hàng đợi nhưng đã chặn được 39,13% tổng số lỗi, kéo tỷ lệ tố oan tự động xuống 4,70% và nâng Macro-F1 tự động lên 0,9532 (Bảng 5.5).

*Bảng 5.5. Tổng hợp các nhóm nguyên nhân lỗi điển hình trên tập thẩm định và tín hiệu giải thích*

| Nhóm nguyên nhân lỗi | Tần suất | Đặc điểm văn bản thực tế | Bằng chứng giải thích mô hình |
|---|---|---|---|
| T1 bỏ sót AI ngắn | 17/50 (T1) | Dưới 110 ký tự, dấu chấm chuẩn, ít lặp cú pháp | TreeSHAP cho thấy độ dài ngắn đẩy về Người |
| T2 bỏ sót giả nhân viên | 11/50 (19,64%) | Nêu đúng tên nhà hàng nội bộ, hạng phòng, biểu phí | IG trên DeBERTa: cụm hội thoại tự nhiên kéo về Thật |
| T2 tố oan khách viết kịch tính | 10/50 (LLM), 15/50 (ML) | Khen bóng bẩy lặp tên, nhiều dấu chấm than, thiếu số | Đồng thuận LinearSVC, TreeSHAP, IG: thiếu số đẩy về Giả |
| T2 tố oan lệch miền | 5/50 (LLM) | Lời cảm ơn ngắn bác sĩ, thiếu từ không gian khách sạn | IG: tính từ cảm tính lấn át; M2 hạ FPR bác sĩ từ 45% xuống 27,5% |
| T2 bỏ sót giả tiết chế | 6/50 (LLM), 12/50 (ML) | Tránh ngôi thứ nhất, cài địa danh, giá tiền cụ thể | IG: chi tiết bãi xe, cỡ giường kéo mạnh về Thật |
| Trường hợp biên | 3/50 (LLM) | Nhiễu nhãn gốc, viết hoa 100%, vượt 512 token | Bỏ tên bác sĩ viết hoa làm xác suất giảm ngay 0,1416 |

Bốn kỹ thuật giải thích gồm TreeSHAP [48], LIME [49], tầm quan trọng hoán vị gắn hai cột nhiễu đối chứng trên M2 và Integrated Gradients [50] trên DeBERTa (biểu đồ tại Phụ lục F) đều vượt kiểm định chặt: hai cột nhiễu có ảnh hưởng gần 0 (nhỏ hơn 350 đến 550 lần đặc trưng dẫn đầu), mô hình thay thế giải thích 80,11% phương sai cổng trên OpSpam (Spearman 0,8990), bộ ba tín hiệu dẫn dắt (mật độ chữ số, đại từ ngôi thứ nhất, từ không gian) đồng thuận xuyên mọi kiến trúc và khớp lý thuyết Ott [2]. Từ đó nhóm đề xuất bốn khuyến nghị: mở vùng xám biên 0,10 (0,15 cho miền mới), bổ sung ngưỡng riêng cho miền bác sĩ và giả nội bộ, kẹp trần tỷ lệ chữ in hoa và cắt ghép đầu kết hợp cuối cho bài vượt 512 token.

## 5.5. Quy đổi giá trị nghiệp vụ và phân tích độ nhạy chi phí

Các xác suất điều kiện từ kiểm thử chính thức được quy đổi sang lô chuẩn 10.000 đánh giá dưới ba kịch bản tỷ lệ bài xấu (5%, 10% và 15%, gồm 70% giả người và 30% AI), tốc độ duyệt 40 bài mỗi giờ, độ chính xác kiểm duyệt viên 90% và chi phí tính theo đơn vị chi phí chuẩn hóa (viết tắt là CU: 1 CU duyệt tay, 10 CU bỏ sót, 20 CU tố oan ở tỷ lệ phạt 2:1) theo công thức (5.1):

[EQ:(5.1)] Tổng chi phí = C_{review} · N_{queue} + C_{FN} · N_{FN} + C_{FP} · N_{FP}

Trong đó: Tổng chi phí là chi phí kỳ vọng trên 10.000 đánh giá (đơn vị: CU); N_{queue}, N_{FN} và N_{FP} lần lượt là số bài vào hàng đợi, số bài xấu bỏ sót và số khách thật bị tố oan (đơn vị: bài đánh giá); C_{review}, C_{FN} và C_{FP} là chi phí đơn vị tương ứng (1, 10 và 20 CU ở tỷ lệ 2:1). Kết quả tổng hợp tại Bảng 5.6 và Hình 5.6.

*Bảng 5.6. Quy đổi giá trị nghiệp vụ trên 10.000 đánh giá tại kịch bản chuẩn 10% xấu và độ nhạy chi phí*

| Phương án kiểm duyệt (số liệu kiểm thử) | Bắt xấu (/1.000) | Oan thật (/9.000) | Hàng đợi (giờ) | Chi phí 5% (2:1) | Chi phí 10% (2:1) | Chi phí 15% (2:1) | Độ nhạy 1:1 (10%) | Độ nhạy 3:1 (10%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Không kiểm duyệt (đăng 100%) | 0,0 (0,0%) | 0,0 (0,00%) | 0 (0,0g) | 5.000,0 | 10.000,0 | 15.000,0 | 10.000,0 | 10.000,0 |
| 1. Duyệt thủ công ngẫu nhiên 15% | 135,0 (13,5%) | 135,0 (1,50%) | 1.500 (37,5g) | 8.675,0 | 12.850,0 | 17.025,0 | 11.500,0 | 14.200,0 |
| 2. Quy tắc lọc cứng 1 đặc trưng | 625,0 (62,5%) | 4.075,5 (45,28%) | 0 (0,0g) | 87.912,7 | 85.259,4 | 82.606,1 | 44.504,7 | 126.014,2 |
| 3. SYS-01 Baseline (LR + LR) | 873,0 (87,3%) | 1.025,3 (11,39%) | 0 (0,0g) | 22.280,7 | 21.776,6 | 21.272,4 | 11.523,4 | 32.029,7 |
| 4. SYS-02 Nhẹ (tự động) | 901,1 (90,1%) | 1.367,1 (15,19%) | 0 (0,0g) | 29.355,4 | 28.331,1 | 27.306,7 | 14.660,2 | 42.001,9 |
| 5. SYS-02 Nhẹ + Vùng xám (±0,05) | 922,6 (92,3%) | 877,2 (9,75%) | 846 (21,1g) | 19.771,9 | 19.164,0 | 18.556,1 | 10.391,9 | 27.936,2 |
| 6. SYS-03 (M0 ngưỡng 0,530) | 950,4 (95,0%) | 569,6 (6,33%) | 0 (0,0g) | 12.273,4 | 11.888,5 | 11.503,7 | 6.192,3 | 17.584,7 |
| 7. SYS-04 (M1 ngưỡng 0,50) | 959,1 (95,9%) | 626,6 (6,96%) | 0 (0,0g) | 13.432,2 | 12.940,3 | 12.448,4 | 6.674,5 | 19.206,1 |
| 8. SYS-05 chính thức (tự động) | 958,4 (95,8%) | 455,7 (5,06%) | 0 (0,0g) | 9.828,0 | 9.529,5 | 9.231,0 | 4.972,5 | 14.086,5 |
| 9. SYS-05 + Vùng xám (±0,05) | 962,5 (96,2%) | 455,7 (5,06%) | 5 (0,1g) | 9.810,0 | 9.493,5 | 9.177,0 | 4.936,5 | 14.050,5 |

SYS-05 là phương án duy nhất vượt điểm hòa vốn kinh tế ở tỷ lệ phạt 2:1 (9.529,5 CU tự động và 9.493,5 CU kèm vùng xám chỉ tốn 0,1 giờ công, rẻ hơn mốc không kiểm duyệt 10.000 CU), giảm 88,8% chi phí so với quy tắc lọc cứng, 66,4% so với SYS-02 và tiết kiệm 2.359,0 CU so với SYS-03 (2.272,7 CU ở đợt tấn công 15%, khi SYS-05 rẻ hơn mốc không kiểm duyệt tới 5.769,0 CU). Khi tỷ lệ gian lận thấp (5%) hoặc tỷ lệ phạt từ 3:1 trở lên, doanh nghiệp nên mở rộng vùng xám lên biên 0,10 và áp dụng hành động mềm thay vì chặn cứng tự động.

![Hình 5.6. So sánh tổng chi phí vận hành trên 10.000 đánh giá qua ba kịch bản tỷ lệ gian lận và độ nhạy chi phí](../../06_Results/b7_danh_gia/id47_outputs/t47_business_value_cost_analysis.png)
