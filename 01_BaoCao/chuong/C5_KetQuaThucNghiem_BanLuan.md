# CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN

Chương này tổng hợp toàn bộ kết quả thực nghiệm trên tập dữ liệu thuần văn bản phiên bản v1, theo đúng trình tự tách biệt nghiêm ngặt giữa giai đoạn chọn mô hình trên tập thẩm định và giai đoạn kiểm thử một lần duy nhất trên tập kiểm thử. Mọi số liệu báo cáo được truy xuất trực tiếp từ nhật ký thực nghiệm và tệp khóa `06_Results/so_lieu_chot.json`, không hiệu chỉnh thủ công.

## 5.1. Kết quả trên tập thẩm định và độ ổn định năm hạt giống

Quá trình sàng lọc và đánh giá độ ổn định trên năm hạt giống ngẫu nhiên độc lập (2026 đến 2030) được tiến hành hoàn toàn trên tập thẩm định của hai bộ kiểm chuẩn tách biệt: bộ chính v1-opspam và bộ đa lĩnh vực v1-deception. Tập kiểm thử được niêm phong tuyệt đối trong toàn bộ quá trình này để ngăn ngừa rò rỉ lựa chọn mô hình.

### 5.1.1. Tầng 1: phân loại văn bản do AI tạo sinh và văn bản của người

Ở Tầng 1, mọi mô hình đều chỉ huấn luyện trên 28.259 đánh giá nguồn S2 và thẩm định trên 6.057 đánh giá S2 nhằm tránh học lối tắt phân biệt lĩnh vực giữa sản phẩm và khách sạn. Tỷ lệ nhận nhầm người thành AI ngoài lĩnh vực được giám sát chặt trên toàn bộ 319 đánh giá khách sạn của OpSpam và 566 đánh giá đa lĩnh vực của Deception.

Trên nhánh học máy cổ điển, học sâu cơ bản và mô hình ngôn ngữ không tinh chỉnh tại hạt giống 317, LightGBM kết hợp nén SVD 128 chiều cùng 12 đặc trưng văn phong dẫn đầu với Macro-F1 trên S2 đạt 0,94766 (vượt mốc cơ sở hồi quy logistic TF-IDF là 0,93477 với chênh lệch +0,01289 có ý nghĩa thống kê), sai số hiệu chuẩn ECE chỉ 0,01356 và tỷ lệ nhận nhầm ngoài miền đạt 0,31% trên OpSpam, 0,35% trên Deception. Calibrated LinearSVC đứng thứ hai ở nhóm nhẹ với Macro-F1 đạt 0,94435, trong khi NBSVM đạt 0,92215 nhưng bảo thủ nhất khi chuyển miền (0,00% trên OpSpam). Ngược lại, TextCNN huấn luyện từ đầu đạt 0,92945 nhưng tỷ lệ nhận nhầm ngoài miền vượt trần 1,00% (1,25% trên OpSpam và 1,06% trên Deception). Mô hình GPT-2 đánh giá theo xác suất ngôn ngữ không tinh chỉnh [8] tuy đạt 0,93809 trên S2 nhưng ghi nhận tỷ lệ nhận nhầm ngoài miền cao nhất (2,19% trên OpSpam và 1,94% trên Deception), khẳng định việc không sử dụng phương pháp hộp trắng phụ thuộc họ mô hình sinh cho hệ thống chính.

Khi nâng cấp lên hai ứng viên Transformer tinh chỉnh mạnh nhất trên nền DeBERTa-v3-base [9] và chạy kiểm định năm hạt giống (Bảng 5.1, Hình 5.1), hiệu năng Tầng 1 vượt xa ngưỡng sàn 0,95 của KPI-04. Biến thể dùng hàm mất mát biên nhạy chi phí CoCoDet [10] đạt Macro-F1 trung bình 5 hạt giống trên S2 cao nhất là 0,98144 với độ lệch chuẩn chỉ 0,00196 (bằng một nửa biến thể entropy chéo), nhưng tỷ lệ nhận nhầm trên đánh giá người OpSpam trung bình là 1,25% (3 trên 5 hạt giống dao động từ 1,57% đến 1,88%), vượt nhẹ trần 1,00% của KPI-04. Trong khi đó, DeBERTa-v3-base kết hợp hàm mất mát entropy chéo đạt Macro-F1 trung bình 0,98094 (độ lệch chuẩn 0,00407; tổ hợp năm hạt giống đạt 0,98398), đồng thời giữ chặt tỷ lệ nhận nhầm trung bình ở mức 1,00% trên OpSpam (hạt giống đại diện 2026 chỉ 0,31%, tương ứng 1 trên 319 ca) và 0,78% trên Deception. Khi lắp ghép vào đường ống hai tầng thuần văn bản cùng bộ phân loại Tầng 2 nhẹ (Hybrid Calibrated LinearSVC), nhánh entropy chéo cũng vượt CoCoDet về Macro-F1 ba lớp trung bình năm hạt giống (0,8756 so với 0,8629). Nhờ đáp ứng trọn vẹn KPI-04 và giảm tối đa sai số truyền tầng sang Tầng 2, DeBERTa-v3-base kết hợp entropy chéo tại hạt giống đại diện 2026 được chốt làm bộ lọc Tầng 1 chính thức.

![Hình 5.1. Độ ổn định năm hạt giống của hai ứng viên Transformer Tầng 1 trên tập thẩm định S2 và tỷ lệ nhận nhầm ngoài miền](../../06_Results/b6_mo_hinh/id41_outputs/t41_t1_5seed_stability.png)

### 5.1.2. Tầng 2: phân loại đánh giá giả và đánh giá thật do người viết

Ở Tầng 2, nghiên cứu so sánh hai nhóm giải pháp thuần văn bản qua năm hạt giống độc lập: hai ứng viên học máy và học sâu hàng đầu (Hybrid Calibrated LinearSVC và mạng chú ý quy nạp Inductive Attr-Attn) và hai ứng viên Transformer cùng mô hình ngôn ngữ lớn (DeBERTa-v3-base [11] và Qwen2.5-3B-Instruct tinh chỉnh bằng rsLoRA 4-bit [12]). Bảng 5.1 tổng hợp chỉ số trên cả hai bộ kiểm chuẩn v1-opspam (319 mẫu thẩm định từ 4 khách sạn độc lập) và v1-deception (566 mẫu thẩm định ba lĩnh vực).

*Bảng 5.1. Tổng hợp hiệu năng trên tập thẩm định và độ ổn định năm hạt giống (2026 đến 2030) ở Tầng 1 và Tầng 2*

| Tầng và bộ dữ liệu | Mô hình (thuần văn bản) | Macro-F1 5 hạt giống (TB +/- Std) | Tổ hợp 5 hạt giống | Recall lớp đích | FPR tố oan | ROC-AUC | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| T1: S2 (N = 6.057) | TF-IDF + Hồi quy logistic (mốc cơ sở) | 0,93477 (seed 317) | - | 92,16% | 5,21% (S1: 0,31%) | 0,9821 | 0,0924 |
| T1: S2 (N = 6.057) | LightGBM (SVD 128 + văn phong) | 0,94766 (seed 317) | - | 94,41% | 4,85% (S1: 0,31%) | 0,9899 | 0,0136 |
| T1: S2 (N = 6.057) | DeBERTa-v3-base + CoCoDet | 0,98144 +/- 0,00196 | 0,98365 | 98,64% | 2,36% (S1: 1,25%) | 0,9978 | 0,0112 |
| T1: S2 (N = 6.057) | DeBERTa-v3-base + CE (chọn chính) | 0,98094 +/- 0,00407 | 0,98398 | 98,94% | 2,89% (S1: 1,00%) | 0,9981 | 0,0105 |
| T2: v1-opspam (N = 319) | TF-IDF + Hồi quy logistic (mốc cơ sở) | 0,85270 (seed 317) | - | 85,62% | 15,09% | 0,9285 | 0,0842 |
| T2: v1-opspam (N = 319) | Hybrid CalibLinearSVC (ML #1) | 0,86787 +/- 0,00000 | 0,86787 | 92,50% | 18,87% | 0,9232 | 0,0685 |
| T2: v1-opspam (N = 319) | Inductive Attr-Attn (DL #2) | 0,81310 +/- 0,01700 | 0,82130 | 81,25% | 16,98% | 0,9152 | 0,0856 |
| T2: v1-opspam (N = 319) | DeBERTa-v3-base (Transformer #2) | 0,84428 +/- 0,02116 | 0,84463 | 95,00% | 25,79% | 0,9479 | 0,0889 |
| T2: v1-opspam (N = 319) | Qwen2.5-3B + rsLoRA M0 (@0,50) | 0,90149 +/- 0,01752 | 0,92158 | 94,38% | 10,06% | 0,9761 | 0,0333 |
| T2: v1-opspam (N = 319) | Qwen2.5-3B + rsLoRA M0 (@t*_oof 0,530) | 0,90589 +/- 0,01536 | 0,92160 | 93,75% | 9,43% | 0,9761 | 0,0333 |
| T2: v1-deception (N = 566) | Hybrid CalibLinearSVC (ML #1) | 0,83279 +/- 0,00000 | 0,83279 | 89,60% | 23,85% | 0,9070 | 0,0581 |
| T2: v1-deception (N = 566) | Inductive Attr-Attn (DL #2) | 0,78610 +/- 0,01020 | 0,78830 | 79,20% | 20,92% | 0,8836 | 0,0542 |
| T2: v1-deception (N = 566) | DeBERTa-v3-base (Transformer #2) | 0,84001 +/- 0,00948 | 0,84306 | 96,02% | 29,29% | 0,9409 | 0,0763 |
| T2: v1-deception (N = 566) | Qwen2.5-3B + rsLoRA M0 (@t*_oof 0,580) | 0,90662 +/- 0,00558 | 0,92741 | 94,50% | 9,21% | 0,9738 | 0,0389 |

Kết quả ở Bảng 5.1 và Hình 5.2 làm nổi bật ba quy luật rõ rệt về cấu trúc mô hình ở Tầng 2. Thứ nhất, trong nhánh học máy và học sâu cổ điển, Hybrid Calibrated LinearSVC hoàn toàn tất định qua cả 5 hạt giống (độ lệch chuẩn bằng 0,0000) nhờ bài toán tối ưu lồi và vượt xa mốc cơ sở trên tập đa lĩnh vực Deception (+0,0820 có ý nghĩa thống kê). Ngược lại, mạng chú ý quy nạp nhạy mạnh với khởi tạo ngẫu nhiên trên tập huấn luyện cỡ vừa (959 mẫu OpSpam), dao động 4,71 điểm phần trăm giữa hạt giống tốt nhất và kém nhất, đồng thời thấp hơn cả mốc hồi quy logistic trên OpSpam. Tuy nhiên, tỷ lệ tố oan ở ngưỡng 0,50 của cả hai mô hình cổ điển vẫn ở mức 16,98% đến 23,85%, chưa đáp ứng trần 10,0% của KPI-03.

Thứ hai, trong nhánh mô hình ngôn ngữ tiền huấn luyện, Qwen2.5-3B-Instruct tinh chỉnh bằng rsLoRA 4-bit khẳng định vị thế vượt trội tuyệt đối so với DeBERTa-v3-base trên mọi lát cắt (Hình 5.2). Phép kiểm định bootstrap ghép cặp 2.000 lượt cho thấy tổ hợp 5 hạt giống của Qwen2.5-3B vượt DeBERTa-v3-base +0,07695 trên v1-opspam (khoảng tin cậy 95% từ +0,0418 đến +0,1129), +0,07680 trên v1-deception và +0,13817 trên tập chéo lĩnh vực nhà hàng và bác sĩ (191 mẫu không trùng OpSpam). Khi áp dụng ngưỡng ngoài fold tối ưu hóa trần tố oan (0,530 cho OpSpam và 0,580 cho Deception), tổ hợp 5 hạt giống Qwen2.5-3B là ứng viên duy nhất ở giai đoạn cơ bản đạt đồng thời KPI-02 (độ phủ lớp giả 93,75% và 94,50%) và KPI-03 (tỷ lệ tố oan 9,43% và 9,21%, đều dưới trần 10,0%) với sai số hiệu chuẩn ECE chỉ 0,033 đến 0,039.

Thứ ba, phân tích lỗi theo sáu ô cực tính kết hợp độ dài của mốc M0 (Qwen2.5-3B) chỉ ra đúng hai nút thắt cố hữu: đánh giá ngắn (nhất là tiêu cực ngắn trên Deception chỉ đạt Macro-F1 là 0,7471 với tỷ lệ tố oan 28,57%) và lệch lĩnh vực khi chuyển từ khách sạn sang bác sĩ (tỷ lệ tố oan lên tới 45,00%). Đây là căn cứ định lượng trực tiếp để xây dựng và kiểm chứng cơ chế nâng cao Hướng 2 ở mục 5.2.

![Hình 5.2. So sánh độ ổn định năm hạt giống và hiệu năng tổ hợp giữa Qwen2.5-3B rsLoRA và DeBERTa-v3-base trên ba lát cắt Tầng 2](../../06_Results/b6_mo_hinh/id40_outputs/t40_v1_5seed_stability.png)

## 5.2. Kết quả làm giàu dữ liệu Bước 5, đánh giá Hướng 2 và phân tích cơ chế

### 5.2.1. Đối chứng bốn ngữ cảnh làm giàu Bước 5 và bằng chứng đóng Hướng 1

Toàn bộ bộ đặc trưng làm giàu thuần văn bản đã vượt qua bốn cổng kiểm định rò rỉ (G1 đến G4) gồm 6 cột liên tục từ gom cụm và phát hiện ngoại lai (nhóm E_Nhom) cùng 3 cột hồi quy cực tính ngoài fold (nhóm E_HQ) được đưa vào kiểm chứng trên bốn ngữ cảnh D0 (văn bản gốc), D1 (thêm E_Nhom), D2 (thêm E_HQ) và D3 (kết hợp cả hai). Thí nghiệm chạy 300 lượt qua 6 họ mô hình trên từng tầng và 120 lượt qua 6 cụm đường ống hai tầng kết hợp (C0 đến C5) trên 3.343 mẫu thẩm định ba lớp của v1-opspam (Bảng 5.2, Hình 5.3).

Trên phạm vi từng tầng (42 phép kiểm định ghép cặp đối chiếu D1 đến D3 với D0), chỉ duy nhất 1 trên 42 phép thử có cận dưới khoảng tin cậy 95% lớn hơn 0, đó là HistGBDT trên không gian nén SVD 128 chiều ở Tầng 1 (+0,0058 khi thêm E_Nhom). Trên toàn bộ các mô hình Transformer và LLM mạnh nhất (DeBERTa-v3-base ở Tầng 1 và Qwen2.5-3B ở Tầng 2), 0 trên 14 phép thử làm giàu mang lại cải thiện có ý nghĩa thống kê. Tương tự, khi ghép hoàn chỉnh 6 cụm đường ống hai tầng ba lớp (Bảng 5.2), chỉ cụm yếu nhất C3 (MLP hai tầng) tăng có ý nghĩa ở D1 (+0,0275), còn cụm dẫn đầu C5 (DeBERTa-v3-base CE kết hợp Qwen2.5-3B rsLoRA) đạt hiệu năng tối ưu ngay trên ngữ cảnh gốc D0 với Macro-F1 đạt 0,8632, độ phủ lớp giả 92,50% và tỷ lệ tố oan 7,55%, trở thành tổ hợp cơ bản duy nhất thỏa mãn trọn bộ KPI-01 đến KPI-04 (Hình 5.3). Việc thêm D1 hoặc D3 vào cụm C5 thậm chí làm giảm nhẹ Macro-F1 (-0,0078 và -0,0061).

![Hình 5.3. Đối chiếu trực diện sáu cụm đường ống hai tầng trên bốn ngữ cảnh Bước 5 về Macro-F1, vùng chấp nhận KPI và F1 từng lớp](../../06_Results/b5_phan_tich_lam_giau/raw_vs_enriched/t37_v1_clusters_head_to_head.png)

Phân tích cơ chế loại bỏ từng nhóm cột và tầm quan trọng hoán vị giải thích trọn vẹn kết quả âm này và chứng minh ba giả thuyết đã đăng ký trước. Thứ nhất, ở Tầng 1 trên HistGBDT, khi tách 6 cột của E_Nhom thành 4 cột cụm/ngoại lai và 2 cột độ dài, 4 cột cụm/ngoại lai làm giảm nhẹ hiệu năng (-0,00066), còn toàn bộ lợi ích (+0,00628) đến từ độ dài văn bản bù lại thông tin bị triệt tiêu khi chuẩn hóa L2 và nén SVD. Trên DeBERTa-v3-base, cả ba biến thể đều âm (-0,0010 đến -0,0020) vì Transformer đã mã hóa đầy đủ độ dài chuỗi token trong cơ chế chú ý. Có tới 88,6% ca cải thiện của HistGBDT rơi vào đánh giá ngắn dưới 130 ký tự, nhưng trên DeBERTa-v3-base quy tắc độ dài lại gây lỗ ròng 12 ca ở chính nhóm ngắn do đẩy nhầm đánh giá AI ngắn về lớp Người.

Thứ hai, tầm quan trọng hoán vị trên Qwen2.5-3B ghép muộn với D3 cho thấy đặc trưng logit từ mô hình ngôn ngữ lớn áp đảo hoàn toàn với độ sụt giảm 0,4249 trên OpSpam (gấp 25 lần cột làm giàu mạnh nhất) và 0,4005 trên Deception (7 trên 9 cột làm giàu mang dấu âm, cột dương duy nhất nhỏ hơn logit 364 lần). Thứ ba, trên mặt phẳng chẩn đoán sức khỏe mô hình AccTEMPO, đặc trưng gom cụm trên tập đa lĩnh vực Deception đạt AUC thăm dò lĩnh vực lên tới 0,9875, tức gom cụm không giám sát học phân biệt khách sạn, nhà hàng và bác sĩ thay vì tách thật và giả. Các bằng chứng định lượng này xác nhận Hướng 1 (làm giàu bằng ghép bảng ở tầng xác suất) không mang lại lợi ích vượt nhiễu trên bài toán thuần văn bản dùng mô hình ngôn ngữ lớn, làm cơ sở đóng Hướng 1 một cách minh bạch và chuyển trụ cột nâng cao sang Hướng 2.

### 5.2.2. Đánh giá từng thành phần Hướng 2 và giải mã cơ chế cổng trộn

Hướng 2 tích hợp trực tiếp 12 đặc trưng tâm lý ngôn ngữ bất biến miền theo lý thuyết Ott [1] vào tầng ẩn 512 chiều của Qwen2.5-3B-Instruct thông qua cơ chế trộn có cổng học được (biến thể M1), sau đó bổ sung hàm mất mát tiêu điểm bất đối xứng ưu tiên giảm tố oan (trọng số 0,60 cho lớp Thật và 0,40 cho lớp Giả) kèm hiệu chuẩn nhiệt độ ngoài fold và ngưỡng tối ưu ngoài fold (biến thể M2). Kết quả đánh giá năm hạt giống trên Tầng 2 và trên cụm đường ống hai tầng C5 được đối chiếu trực tiếp trong Bảng 5.2.

*Bảng 5.2. Kết quả sáu cụm đường ống Bước 5 (N = 3.343) và đánh giá thành phần Hướng 2 (M0, M1, M2) trên tập thẩm định*

| Nhóm thí nghiệm | Cấu hình đánh giá | Macro-F1 5 hạt giống (TB +/- Std) | Tổ hợp 5 hạt giống | Recall lớp giả | FPR tố oan | ECE | Chéo miền (N = 191) |
|---|---|---:|---:|---:|---:|---:|---:|
| Bước 5 (3 lớp, D0) | C0 Baseline (LR + LR) | 0,7619 | - | 86,25% | 15,10% | - | - |
| Bước 5 (3 lớp, D0) | C1 ML tuyến tính (CalibSVC + CalibSVC) | 0,8173 | - | 86,88% | 16,40% | - | - |
| Bước 5 (3 lớp, D0) | C2 GBDT (HistGBDT + HistGBDT) | 0,6666 | - | 81,25% | 25,20% | - | - |
| Bước 5 (3 lớp, D0) | C3 DL nhẹ (MLP + MLP, D1 tốt nhất: 0,7191) | 0,6916 | - | 81,88% | 21,30% | - | - |
| Bước 5 (3 lớp, D0) | C4 Transformer (DeBERTa-CE + DeBERTa) | 0,8358 | - | 91,25% | 19,50% | - | - |
| Bước 5 (3 lớp, D0) | C5 SOTA cơ bản (DeBERTa-CE + Qwen3B OOF) | 0,8632 | - | 92,50% | 7,55% | - | - |
| Hướng 2 (T2 OpSpam) | M0 Qwen3B + CE (@0,50 / @t*_oof 0,530) | 0,90149 +/- 0,01752 | 0,92160 | 93,75% | 9,43% | 0,0333 | 0,8534 (FPR 28,75%) |
| Hướng 2 (T2 OpSpam) | M1 Gated PsyLing + CE (@0,50) | 0,92093 +/- 0,00267 | 0,92785 | 94,00% | 9,43% | 0,0424 | 0,8833 (FPR 22,50%) |
| Hướng 2 (T2 OpSpam) | M2 Gated AsymFocal + Cal (@0,550) | 0,91531 +/- 0,01219 | 0,92787 | 94,38% | 8,81% | 0,0319 | 0,8803 (FPR 17,50%) |
| Hướng 2 (3 lớp C5) | C5(M0 @0,50) | 0,89016 +/- 0,01082 | 0,90266 | 93,75% | 10,06% | 0,0061 | - |
| Hướng 2 (3 lớp C5) | C5(M1 @0,50) | 0,90227 +/- 0,00171 | 0,90657 | 94,38% | 9,43% | 0,0068 | - |
| Hướng 2 (3 lớp C5) | C5(M2_cal @0,550, chọn Primary) | 0,89981 +/- 0,00736 | 0,90733 | 93,75% | 8,81% | 0,0051 | - |

Dữ liệu ở Bảng 5.2 và Hình 5.4 chứng minh rõ vai trò riêng biệt của từng cơ chế trong Hướng 2. Việc bổ sung nhánh trộn có cổng (M1) tạo ra bước nhảy có ý nghĩa thống kê chặt ở mức trung bình năm hạt giống so với M0 trên cả Tầng 2 OpSpam (+0,01945 với khoảng tin cậy 95% từ +0,00626 đến +0,03385; thắng trọn 5 trên 5 hạt giống) lẫn toàn bộ đường ống ba lớp C5 (+0,01211 với khoảng tin cậy từ +0,00394 đến +0,02113), đồng thời thu hẹp độ lệch chuẩn tới 6,6 lần (từ 0,01752 xuống còn 0,00267). Bước tiếp theo chuyển từ M1 sang M2 không nhằm đẩy thêm Macro-F1 đơn lẻ mà đánh đổi nhẹ để ép sâu tỷ lệ tố oan và cải thiện hiệu chuẩn: trên OpSpam, tổ hợp M2 đạt Macro-F1 cao nhất ở mức 0,92787 (C5 đạt 0,90733), hạ tỷ lệ tố oan xuống 8,81% và ECE xuống 0,0319. Quan trọng hơn cả, trên tập chéo lĩnh vực chưa từng xuất hiện lúc huấn luyện, M2 cải thiện có ý nghĩa thống kê +0,03510 so với M0 ở mức trung bình năm hạt giống, cắt giảm tỷ lệ tố oan ở lĩnh vực bác sĩ từ 45,00% xuống 27,50% (-17,50 điểm phần trăm) và đưa lĩnh vực nhà hàng xuống 7,50% (đạt chuẩn dưới 10%) với ECE giảm gần 2,8 lần từ 0,0909 xuống 0,0325.

Phân tích phân bố giá trị cổng trộn g (Hình 5.4) giải thích vì sao ghép sâu ở tầng ẩn thành công trong khi ghép bảng ở Hướng 1 thất bại. Giá trị cổng g không suy biến về 0 hay 1 mà duy trì ổn định quanh mức 0,616 đến 0,624, tức phân bổ khoảng 62% trọng số cho biểu diễn ngữ nghĩa sâu của Qwen2.5-3B và 38% cho 12 tín hiệu tâm lý ngôn ngữ. Đặc biệt, cổng g tự động điều tiết theo cấu trúc văn bản: với đánh giá ngắn và giàu đại từ ngôi thứ nhất hoặc cảm thán, cổng g giảm xuống (0,612 đến 0,617) để tăng tỷ trọng cho nhánh tâm lý ngôn ngữ, qua đó nâng Macro-F1 ô tích cực ngắn chéo miền thêm +0,0718 và kéo tỷ lệ tố oan từ 40,00% xuống 25,00%; ngược lại với đánh giá dài giàu chi tiết chữ số và tương phản, cổng g tăng lên (0,625 đến 0,628) giúp kết hợp ngữ cảnh dài chặt chẽ và đưa ô tiêu cực dài trên OpSpam đạt tỷ lệ tố oan 0,00%. Nhóm cũng ghi nhận trung thực hai giới hạn còn tồn tại trên tập thẩm định: ở cấp độ tổ hợp 5 hạt giống, chênh lệch dương của M1 và M2 so với M0 đã tối ưu ngưỡng vẫn có khoảng tin cậy cắt qua 0 do M0 đã tiệm cận trần 0,9216 trên cỡ mẫu 319 dòng, và ô tiêu cực ngắn trên Deception (44 mẫu) vẫn dừng ở mức 0,7471 trên cả ba cấu hình.

![Hình 5.4. Cơ chế phân hóa cổng trộn g theo nhãn và độ dài, hiệu quả trên sáu ô cực tính nhân độ dài và mức cắt giảm tố oan chéo lĩnh vực của Hướng 2](../../06_Results/h1_nang_cao/phan_tich_vi_sao/t49_huong2_gate_and_slices.png)

## 5.3. Kết quả kiểm thử chính thức một lần duy nhất trên tập kiểm thử

Sau khi đóng băng toàn bộ trọng số, ngưỡng quyết định và bản đăng ký trước `06_Results/PRE_REGISTRATION.md` kèm hàm băm SHA-256 cố định, tập kiểm thử được mở đúng một lần duy nhất (ghi nhận tại `06_Results/TEST_ACCESS_LOG.csv`) cho cả năm hệ thống đã đăng ký từ SYS-01 đến SYS-05. Toàn bộ số liệu chốt được lưu tại `06_Results/so_lieu_chot.json` cùng tệp dự đoán kiểm chứng có mã băm tại `06_Results/test_predictions/`.

### 5.3.1. Hiệu năng toàn đường ống ba lớp trên bộ kiểm chuẩn chính

Bảng 5.3 và Hình 5.5 trình bày kết quả chính thức trên 3.342 đánh giá thuộc tập kiểm thử v1-opspam (gồm 158 đánh giá Thật, 160 đánh giá Giả từ 4 khách sạn hoàn toàn mới chưa từng gặp trong huấn luyện lẫn thẩm định, và 3.024 đánh giá AI từ S2).

*Bảng 5.3. Kết quả kiểm thử chính thức một lần duy nhất của năm hệ thống đăng ký trước trên v1-opspam/test (N = 3.342)*

| Hệ thống (ngưỡng tau1 / tau2) | Macro-F1 (CI95) | F1 Thật | F1 Giả | F1 AI | Recall Giả | FPR tố oan | ECE | Hàng đợi +/-0,05 (Auto FPR) | Đối chiếu KPI-01 đến KPI-04 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SYS-01 Baseline 2 tầng (LR + LR; 0,50 / 0,500) | 0,72741 [0,7049; 0,7503] | 0,5147 | 0,7177 | 0,9498 | 85,00% | 11,39% | 0,1580 | 8,68% (6,40%) | Không đạt (F1, FPR, F1 AI) |
| SYS-02 Đường ống nhẹ T41 (CE + HybridSVC; 0,50 / 0,610) | 0,86913 [0,8438; 0,8956] | 0,7859 | 0,8278 | 0,9937 | 85,62% | 15,19% | 0,0083 | 0,93% (9,72%) | Không đạt (FPR > 10%) |
| SYS-03 C5(M0 @0,50; 0,50 / 0,500) | 0,91867 [0,8978; 0,9391] | 0,8902 | 0,8721 | 0,9937 | 93,75% | 7,59% | 0,0037 | 0,45% (5,26%) | Đạt đủ KPI-01 đến KPI-04 |
| SYS-03 C5(M0 @0,530; 0,50 / 0,530) | 0,91861 [0,8981; 0,9393] | 0,8916 | 0,8706 | 0,9937 | 92,50% | 6,33% | 0,0037 | 0,42% (5,19%) | Đạt đủ KPI-01 đến KPI-04 |
| SYS-04 C5(M1 @0,50; 0,50 / 0,500) | 0,92064 [0,8996; 0,9404] | 0,8936 | 0,8746 | 0,9937 | 93,75% | 6,96% | 0,0075 | 0,15% (6,37%) | Đạt đủ KPI-01 đến KPI-04 |
| SYS-05 C5(M2 thô @0,50; 0,50 / 0,500) | 0,92846 [0,9094; 0,9472] | 0,8902 | 0,9015 | 0,9937 | 94,38% | 5,06% | 0,0059 | 0,42% (5,26%) | Đạt đủ KPI-01 đến KPI-04 |
| SYS-05 chính thức C5(M2_cal @0,550; 0,50 / 0,550) | 0,92651 [0,9077; 0,9452] | 0,8850 | 0,9009 | 0,9937 | 93,75% | 5,06% | 0,0046 | 0,18% (5,06%) | Đạt trọn bộ KPI (vượt mọi mục tiêu) |

Hệ thống chính thức đã đăng ký trước là SYS-05 kết hợp Tầng 1 DeBERTa-v3-base CE với Tầng 2 Hướng 2 M2 đã hiệu chuẩn nhiệt độ (tau2 = 0,550) đạt kết quả nổi bật và nhất quán hoàn toàn với dự đoán từ tập thẩm định. Trên 3.342 mẫu kiểm thử, SYS-05 đạt Macro-F1 ba lớp 0,92651 (khoảng tin cậy 95% từ 0,9077 đến 0,9452; độ chính xác tổng thể 98,35%; MCC 0,9130; Kappa 0,9115; ROC-AUC 0,9985), vượt mốc sàn 0,85 của KPI-01 tới +7,65 điểm và vượt xa mốc mục tiêu 0,88. Độ phủ lớp giả đạt 93,75% (bắt đúng 150 trên 160 đánh giá giả), vượt mục tiêu 85,0% của KPI-02. Tỷ lệ tố oan khách hàng thật chỉ ở mức 5,06% (chỉ 8 trên 158 khách thật bị nhầm sang lớp Giả và 0 ca bị nhầm sang lớp AI), bằng một nửa trần cho phép 10,0% của KPI-03. Độ hiệu chuẩn xác suất toàn hệ thống đạt ECE 0,0046, cho thấy xác suất đầu ra đáng tin cậy cao khi triển khai quyết định tự động. Khi xét từng hạt giống đơn lẻ của SYS-05 trên tập kiểm thử, cả 5 trên 5 hạt giống đều giữ Macro-F1 trong biên độ cực hẹp 0,91864 +/- 0,00188 (từ 0,91673 đến 0,92052) và tỷ lệ tố oan từ 5,70% đến 7,59%, khẳng định hệ thống không phụ thuộc may rủi khởi tạo.

Xét riêng phân rã Tầng 1 trên tập kiểm thử (6.056 mẫu S2), DeBERTa-v3-base CE đạt Macro-F1 là 0,97440 và F1 lớp AI là 0,97471 (vượt trội mốc cơ sở hồi quy logistic là 0,92681), đồng thời giữ tỷ lệ nhận nhầm người thành AI chỉ 0,31% trên OpSpam (1 trên 318 đánh giá) và 0,71% trên Deception (4 trên 565 đánh giá), thỏa mãn trọn vẹn KPI-04.

![Hình 5.5. Tổng hợp kết quả kiểm thử chính thức năm hệ thống đăng ký trước trên tập test và đối chiếu các ngưỡng KPI](../../06_Results/b7_danh_gia/id51_outputs/t51_final_test_summary.png)

### 5.3.2. Phân rã Tầng 2 trên ba lát cắt kiểm thử và kiểm định bootstrap ghép cặp

Để đánh giá chặt chẽ khả năng tổng quát hóa sang khách sạn mới và lĩnh vực chưa từng huấn luyện, Bảng 5.4 tách riêng hiệu năng Tầng 2 trên tập kiểm thử v1-opspam (318 mẫu), v1-deception (565 mẫu) và lát cắt chéo lĩnh vực nhà hàng cùng bác sĩ (191 mẫu), đồng thời báo cáo kiểm định bootstrap ghép cặp phân tầng 2.000 lượt giữa các hệ thống toàn đường ống.

*Bảng 5.4. Phân rã hiệu năng Tầng 2 trên ba tập kiểm thử và kiểm định bootstrap ghép cặp ba lớp (B = 2.000, seed = 317)*

| Tập kiểm thử / Phép so sánh | Cấu hình (Tổ hợp 5 hạt giống) | Macro-F1 (CI95) hoặc Chênh lệch | Trung bình 5 hạt giống +/- Std | Recall Giả | FPR tố oan | ECE | Ý nghĩa thống kê |
|---|---|---:|---:|---:|---:|---:|:---:|
| T2: v1-opspam (N = 318) | M0 (@0,530) | 0,93396 [0,9056; 0,9591] | 0,91568 +/- 0,01167 | 93,12% | 6,33% | 0,0314 | - |
| T2: v1-opspam (N = 318) | M1 (@0,500) | 0,93710 [0,9088; 0,9623] | 0,93893 +/- 0,01157 | 94,38% | 6,96% | 0,0450 | - |
| T2: v1-opspam (N = 318) | M2_cal (@0,550, chính thức) | 0,94654 [0,9214; 0,9686] | 0,93395 +/- 0,00314 | 94,38% | 5,06% | 0,0375 | - |
| T2: v1-deception (N = 565) | M0 (@0,580) | 0,93651 [0,9146; 0,9564] | 0,92582 +/- 0,00247 | 94,50% | 7,14% | 0,0450 | - |
| T2: v1-deception (N = 565) | M2_cal (@0,605, chính thức) | 0,93822 [0,9165; 0,9582] | 0,92667 +/- 0,00328 | 95,11% | 7,56% | 0,0300 | - |
| T2: Chéo miền (N = 191) | M0 (@0,530) | 0,88389 [0,8370; 0,9232] | 0,86208 +/- 0,01545 | 96,40% | 21,25% | 0,0962 | - |
| T2: Chéo miền (N = 191) | M2_cal (@0,550, chính thức) | 0,88127 [0,8345; 0,9232] | 0,87130 +/- 0,01525 | 90,99% | 15,00% | 0,0543 | - |
| Bootstrap 3 lớp (N = 3.342) | SYS-05 trừ SYS-01 (Baseline) | +0,19911 [+0,17252; +0,22471] | - | - | - | - | Có (CI95 > 0) |
| Bootstrap 3 lớp (N = 3.342) | SYS-05 trừ SYS-02 (T41 nhẹ) | +0,05738 [+0,03509; +0,08137] | - | - | - | - | Có (CI95 > 0) |
| Bootstrap 3 lớp (N = 3.342) | SYS-05 trừ SYS-03 (M0 @0,530) | +0,00790 [-0,00220; +0,01982] | - | - | - | - | Không (cắt 0) |
| Bootstrap 3 lớp (N = 3.342) | SYS-05 trừ SYS-04 (M1 @0,500) | +0,00587 [-0,00220; +0,01442] | - | - | - | - | Không (cắt 0) |

Các số liệu trong Bảng 5.4 tái khẳng định hai phát hiện khoa học then chốt. Về mặt tổng quát hóa, hệ thống M2 đã hiệu chuẩn không bị quá khớp vào tập thẩm định mà thậm chí đạt hiệu năng cao hơn trên cả hai tập kiểm thử chính (0,94654 trên OpSpam với độ lệch chuẩn 5 hạt giống chỉ 0,00314; 0,93822 trên Deception với ECE giảm còn 0,0300). Đặc biệt trên tập chéo lĩnh vực nhà hàng và bác sĩ, dù Macro-F1 tổ hợp xấp xỉ M0 (0,88127 so với 0,88389), M2 đã cắt giảm mạnh tỷ lệ tố oan khách thật từ 21,25% xuống 15,00% (-6,25 điểm phần trăm), nâng trung bình 5 hạt giống thêm +0,00922 và thu hẹp gần một nửa sai số hiệu chuẩn (ECE từ 0,0962 xuống 0,0543). Về mặt kiểm định thống kê trên đường ống ba lớp, SYS-05 vượt trội có ý nghĩa thống kê rất chặt so với cả mốc cơ sở SYS-01 (+0,19911) và đường ống nhẹ dùng học máy Tầng 2 SYS-02 (+0,05738). So với các biến thể dùng cùng nền tảng Qwen2.5-3B (SYS-03 M0 và SYS-04 M1), SYS-05 dẫn đầu nhất quán (+0,00790 và +0,00587) đồng thời giảm tỷ lệ tố oan xuống mức thấp nhất (5,06% so với 6,33% và 6,96%), tuy nhiên khoảng tin cậy 95% vẫn cắt nhẹ qua 0 do tổng số lỗi trên phần OpSpam chỉ còn 17 trên 318 mẫu.

## 5.4. Phân tích lỗi và giải thích mô hình

Toàn bộ công tác phân tích lỗi, kiểm tra thủ công từng mẫu sai và giải thích cơ chế mô hình được thực hiện độc lập trên tập thẩm định để không làm lộ hay rò rỉ tập kiểm thử. Nhóm thực hiện đối chiếu đồng thời ba nhánh: Tầng 1 và đường ống nhẹ (50 mẫu lỗi), Tầng 2 học máy và học sâu (50 mẫu lỗi trên OpSpam và Deception), và Tầng 2 Transformer/LLM cùng Hướng 2 (50 mẫu độc nhất bao phủ 100% số ca lỗi còn lại của H2-M2).

### 5.4.1. Phân rã lỗi theo lát cắt, hồ sơ bốn góc và phân nhóm nguyên nhân

Đối chiếu ma trận nhầm lẫn trên tập thẩm định cho thấy bước nhảy từ học máy cổ điển (Hybrid CalibLinearSVC) và Encoder (DeBERTa-v3-base) sang mô hình ngôn ngữ lớn Hướng 2 (H2-M2) giúp cắt giảm gần ba lần số ca tố oan khách hàng thật (từ 41 ca xuống 14 ca trên OpSpam; từ 70 ca xuống 25 ca trên Deception). Khảo sát hồ sơ bốn góc (TP, FP, FN, TN) của H2-M2 làm lộ hai quy luật ngôn ngữ cực kỳ nhất quán: nhóm tố oan khách thật (FP) có trung vị mật độ chữ số bằng 0,000 (giống hệt đánh giá giả, trong khi khách thật đoán đúng có trung vị 0,840 đến 0,901), rất ít từ tương phản cân bằng và thường ngắn hơn rõ rệt trên Deception (436 so với 678,5 ký tự); ngược lại, nhóm bỏ sót đánh giá giả (FN) có trung vị từ khen/chê tột bậc bằng 0,000 (văn phong tiết chế), mật độ từ tương phản cao (0,897 đến 0,917) và thậm chí cài nhiều chữ số cụ thể hơn khách thật (1,031 so với 0,901 trên OpSpam).

Phân rã theo lát cắt khách sạn, cực tính nhân độ dài và nguồn người viết chỉ ra ba điểm nghẽn trọng yếu. Trên OpSpam, khách sạn Sofitel từng là nút thắt lớn của nhánh học máy (tỷ lệ tố oan 27,50% đến 30,00%), nhưng H2-M2 đã kéo xuống còn 10,00% đến 12,50%, đồng thời đưa khách sạn Hilton xuống mức 2,50%. Ở chiều cực tính nhân độ dài, H2-M2 xóa sạch lỗi tố oan ở ô tiêu cực dài trên OpSpam (0,00%) và kéo lỗi ô tích cực ngắn xuống 5,48%, nhưng ô tiêu cực ngắn trên Deception vẫn duy trì tỷ lệ lỗi cao nhất (22,73%). Đặc biệt, khi phân tách theo nguồn người viết trên Deception, nhóm đánh giá giả do nhân viên nội bộ khách sạn viết (`writer_type = employee`, 56 mẫu) ghi nhận tỷ lệ bỏ sót lên tới 19,64% (11 ca FN), cao gấp 4,5 lần nhóm đánh giá giả do người làm thuê trực tuyến viết (`turker`, chỉ 4,38%). Do nhân viên nội bộ nắm vững tên nhà hàng, hạng phòng và biểu phí thực tế, việc phát hiện thuần văn bản trên nhóm này chạm giới hạn thông tin rõ rệt.

*Bảng 5.5. Tổng hợp các nhóm nguyên nhân lỗi điển hình trên tập thẩm định và tín hiệu giải thích tương ứng*

| Phạm vi và nhóm nguyên nhân | Tần suất tiêu biểu | Đặc điểm nhận diện trên văn bản thực tế | Bằng chứng giải thích mô hình |
|---|---:|---|---|
| T1 bỏ sót AI ngắn (S2) | 17/50 ca (T1/Pipeline) | Câu rất ngắn dưới 110 ký tự, kết thúc bằng dấu chấm chuẩn, ít lặp cấu trúc sinh của GPT-2 (`S2_09032`, `S2_33785`) | TreeSHAP LightGBM cho thấy cờ kết thúc câu (`mean\|SHAP\| = 2,1167`) và độ dài ký tự (`0,8645`) đẩy ngược xác suất về lớp Người |
| T2 bỏ sót giả do nhân viên nội bộ (`employee`) | 11/50 ca (LLM, 19,64% nhóm) | Đóng vai khách quen lâu năm, nêu chính xác tên nhà hàng nội bộ, hạng phòng và phí trả phòng muộn (`S1b_0959`) | Integrated Gradients trên DeBERTa cho thấy các cụm hội thoại tự nhiên kéo mạnh về Thật; cả bốn mô hình T2 đều bỏ sót |
| T2 tố oan khách thật viết cảm xúc kiểu PR hoặc kịch tính | 10/50 ca (LLM) và 15/50 ca (ML) | Khách thật khen bóng bẩy kiểu văn quảng bá, lặp tên thương hiệu, dùng nhiều dấu chấm than hoặc kể trải nghiệm bức xúc mà không nêu số liệu cụ thể (`S1_pos_t_sofitel_1`, `S1_pos_t_james_2`) | Trọng số LinearSVC, TreeSHAP và IG đồng thuận: thiếu chữ số (`rate_digits = 0`) cùng lặp ngôi thứ nhất và tên thương hiệu đẩy mạnh về Giả |
| T2 tố oan do lệch lĩnh vực bác sĩ và nhà hàng | 5/50 ca (LLM) | Bệnh nhân cảm ơn chân thành hoặc thực khách dùng giọng tạp chí, thiếu từ vựng mô tả không gian khách sạn (`S1b_1957`, `S1b_2487`) | IG chỉ ra các từ khen cảm tính (`happy`, `ever`) lấn át danh từ bối cảnh; H2-M2 đã giảm tố oan miền bác sĩ từ 45,0% xuống 27,5% |
| T2 bỏ sót giả viết tiết chế hoặc cài chi tiết không gian | 6/50 ca (LLM) và 12/50 ca (ML) | Giảm tối đa đại từ ngôi 1 (`rate_1st_sg = 0`), liệt kê địa danh thật, giá tiền hoặc chu kỳ thời gian (`S1_pos_d_sofitel_18`, `S1_neg_d_hilton_10`) | IG xác nhận các cụm bãi đỗ xe, cỡ giường và địa danh tạo đóng góp âm rất mạnh kéo dự đoán về lớp Thật |
| Trường hợp biên đặc thù (nhiễu nhãn, chữ hoa toàn bài, cắt cụt) | 3/50 ca (LLM) | Nhiễu nhãn cực tính gốc (`S1_neg_t_monaco_6`), đánh giá giả viết hoa toàn bộ (`S1b_2402`) hoặc bài quá dài vượt 512 token (`S1_neg_d_james_1`) | Ở `S1b_2402`, bỏ từ lặp tên bác sĩ làm xác suất DeBERTa sụt 0,1416, nhưng nhánh tâm lý bị thiên lệch bởi 100% chữ hoa vốn là tín hiệu người thật |

Phân tích vùng xám kiểm duyệt trên tập thẩm định cũng cho thấy tác dụng hiệp đồng rất mạnh của bước hiệu chuẩn nhiệt độ trên H2-M2: vì xác suất đầu ra không bị cực đoan hóa về 0 hoặc 1, khi mở nửa độ rộng vùng xám lên 0,10 quanh ngưỡng tau2, hàng đợi chỉ chiếm 6,27% lô trên OpSpam (và 4,77% trên Deception) nhưng giữ lại tới 39,13% tổng số lỗi (31,25% trên Deception), kéo tỷ lệ tố oan tự động xuống chỉ còn 4,70% và nâng Macro-F1 phần tự động lên 0,9532.

### 5.4.2. Giải thích mô hình xuyên kiến trúc và kiểm định với nhiễu đối chứng

Nghiên cứu áp dụng kết hợp bốn kỹ thuật giải thích phù hợp từng họ mô hình: TreeSHAP chính xác [13] trên LightGBM (Tầng 1 và Tầng 2), trọng số tuyến tính và nhiễu cục bộ LIME [14] trên Calibrated LinearSVC, tầm quan trọng hoán vị gắn hai cột nhiễu ngẫu nhiên đối chứng (phân phối đều và phân phối chuẩn) trên H2-M2, và tích phân gradient Integrated Gradients 20 điểm Gauss-Legendre [15] kèm phép che từng từ trên các checkpoint DeBERTa-v3-base thật.

Kết quả kiểm định chất lượng giải thích trên H2-M2 khẳng định độ tin cậy rất cao: cả hai cột nhiễu ngẫu nhiên đối chứng đều cho mức suy giảm R-bình phương xấp xỉ 0 (trị tuyệt đối không quá 0,0011 khi giải thích cổng g và không quá 0,0061 khi giải thích xác suất đầu ra), nhỏ hơn từ 350 đến 550 lần so với đặc trưng thật dẫn đầu. Mô hình thay thế giải thích được 80,11% phương sai ngoài fold của cổng g trên OpSpam (tương quan Spearman 0,8990) và 73,22% trên Deception (Spearman 0,8628), cho thấy cổng g chịu chi phối trực tiếp bởi mật độ từ ngoài lề (+0,3820), từ tương phản (+0,3012), ngôi thứ nhất số ít (+0,6007 trên Deception) và mật độ chữ số (+0,1775). Đáng chú ý, ba tín hiệu hàng đầu chi phối xác suất dự đoán của H2-M2 gồm mật độ chữ số (kéo về Thật), đại từ ngôi thứ nhất số ít (kéo về Giả) và từ vựng không gian (kéo về Thật) trùng khớp hoàn toàn với TreeSHAP của LightGBM, trọng số tuyến tính của LinearSVC và lý thuyết ngôn ngữ lừa dối của Ott [1]. Ở mức từ vựng cục bộ, Integrated Gradients khớp dấu 10 trên 10 mẫu với độ biến thiên logit và được kiểm chứng trực tiếp bằng phép bỏ từ, chẳng hạn việc loại bỏ tên riêng lặp lại trên ca spam bác sĩ viết hoa làm xác suất dự đoán sụt giảm ngay 0,1416. Các biểu đồ giải thích chi tiết (TreeSHAP, Integrated Gradients và Permutation Importance) được trình bày bổ sung tại Phụ lục F để bảo đảm bố cục gọn gàng cho thân bài.

## 5.5. Quy đổi giá trị nghiệp vụ và độ nhạy chi phí

Để đánh giá ý nghĩa kinh tế thực tế khi vận hành trên sàn thương mại điện tử và dịch vụ, nghiên cứu quy đổi các xác suất điều kiện từ kết quả kiểm thử chính thức một lần duy nhất (`06_Results/so_lieu_chot.json`) sang quy mô chuẩn 10.000 đánh giá mới tiếp nhận theo lô. Vì tỷ lệ 50/50 của OpSpam không phản ánh tỷ lệ gian lận thực tế ngoài thị trường, mô phỏng xét ba kịch bản tỷ lệ đánh giá xấu (gồm 70% người viết giả và 30% do AI tạo sinh): kịch bản thấp 5% (500 ca xấu), kịch bản chuẩn 10% (1.000 ca xấu và 9.000 đánh giá thật) và kịch bản đợt tấn công 15% (1.500 ca xấu). Thời gian kiểm duyệt thủ công giả định là 1,5 phút mỗi bài (tương ứng 40 bài mỗi giờ) với độ chính xác kiểm duyệt viên vùng xám là 90%. Tổng chi phí vận hành kỳ vọng theo ma trận chi phí bất đối xứng chuẩn hóa 1-10-100 (đơn vị chi phí CU, trong đó chi phí duyệt một bài là 1 CU, chi phí bỏ sót một bài xấu là 10 CU và chi phí tố oan một khách hàng thật là 20 CU ở tỷ số chuẩn 2:1) được tính theo công thức (5.1).

[EQ:(5.1)] TongChiPhi = C_review * N_queue + C_FN * N_FN + C_FP * N_FP

Trong công thức (5.1), N_queue là số đánh giá đưa vào hàng đợi kiểm duyệt thủ công, N_FN là số đánh giá giả hoặc do AI tạo sinh bị bỏ sót đăng tải, và N_FP là số đánh giá chân thực bị chặn oan sau toàn bộ quy trình. Bảng 5.6 và Hình 5.6 so sánh toàn diện các phương án vận hành từ không kiểm duyệt, kiểm duyệt ngẫu nhiên 15% lô, quy tắc lọc cứng một đặc trưng cho đến năm hệ thống chính thức SYS-01 đến SYS-05.

*Bảng 5.6. Quy đổi giá trị nghiệp vụ trên 10.000 đánh giá tại kịch bản chuẩn 10% xấu và phân tích độ nhạy theo tỷ số C_FP : C_FN*

| Phương án kiểm duyệt (số liệu TEST chính thức) | Bắt được xấu (/1.000) | Khách thật bị oan (/9.000) | Hàng đợi (giờ duyệt) | Chi phí mốc 5% xấu (2:1) | Chi phí mốc 10% xấu (2:1) | Chi phí mốc 15% xấu (2:1) | Độ nhạy 1:1 (10% xấu) | Độ nhạy 3:1 (10% xấu) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. Không kiểm duyệt (đăng 100%) | 0,0 (0,0%) | 0,0 (0,00%) | 0 (0,0 giờ) | 5.000,0 | 10.000,0 | 15.000,0 | 10.000,0 | 10.000,0 |
| 1. Kiểm duyệt thủ công ngẫu nhiên (15% lô) | 135,0 (13,5%) | 135,0 (1,50%) | 1.500 (37,5 giờ) | 8.675,0 | 12.850,0 | 17.025,0 | 11.500,0 | 14.200,0 |
| 2. Quy tắc lọc cứng một đặc trưng (Task 14) | 625,0 (62,5%) | 4.075,5 (45,28%) | 0 (0,0 giờ) | 87.912,7 | 85.259,4 | 82.606,1 | 44.504,7 | 126.014,2 |
| 3. SYS-01 Baseline hai tầng (LR + LR) | 873,0 (87,3%) | 1.025,3 (11,39%) | 0 (0,0 giờ) | 22.280,7 | 21.776,6 | 21.272,4 | 11.523,4 | 32.029,7 |
| 4. SYS-02 Đường ống nhẹ T41 (tự động) | 901,1 (90,1%) | 1.367,1 (15,19%) | 0 (0,0 giờ) | 29.355,4 | 28.331,1 | 27.306,7 | 14.660,2 | 42.001,9 |
| 5. SYS-02 Đường ống nhẹ T41 + Vùng xám (+/-0,05) | 922,6 (92,3%) | 877,2 (9,75%) | 846 (21,1 giờ) | 19.771,9 | 19.164,0 | 18.556,1 | 10.391,9 | 27.936,2 |
| 6. SYS-03 C5(M0 @0,530) | 950,4 (95,0%) | 569,6 (6,33%) | 0 (0,0 giờ) | 12.273,4 | 11.888,5 | 11.503,7 | 6.192,3 | 17.584,7 |
| 7. SYS-04 C5(M1 @0,50) | 959,1 (95,9%) | 626,6 (6,96%) | 0 (0,0 giờ) | 13.432,2 | 12.940,3 | 12.448,4 | 6.674,5 | 19.206,1 |
| 8. SYS-05 chính thức C5(M2_cal @0,550, tự động) | 958,4 (95,8%) | 455,7 (5,06%) | 0 (0,0 giờ) | 9.828,0 | 9.529,5 | 9.231,0 | 4.972,5 | 14.086,5 |
| 9. SYS-05 chính thức + Vùng xám (+/-0,05) | 962,5 (96,2%) | 455,7 (5,06%) | 5 (0,1 giờ) | 9.810,0 | 9.493,5 | 9.177,0 | 4.936,5 | 14.050,5 |

Bảng 5.6 và Hình 5.6 cho thấy một bước ngoặt kinh tế rất có ý nghĩa đối với quyết định triển khai doanh nghiệp. Thứ nhất, các phương pháp hiện trạng và mô hình cơ sở đều gây tổn thất lớn: quy tắc lọc cứng một đặc trưng tố oan tới 4.075,5 khách thật trên 9.000 bài (tổng chi phí 85.259,4 CU); kiểm duyệt ngẫu nhiên 15% lô tiêu tốn 37,5 giờ công nhưng bỏ sót tới 86,5% đánh giá xấu (12.850,0 CU); ngay cả hai đường ống SYS-01 và SYS-02 cũng có chi phí cao hơn không kiểm duyệt do tỷ lệ tố oan vượt ngưỡng 11% đến 15%. Riêng khi bật hàng đợi vùng xám +/-0,05 cho SYS-02, số khách bị tố oan giảm ngay từ 1.367 xuống 877 ca, tiết kiệm 9.167,1 CU đổi lấy 21,1 giờ kiểm duyệt.

Thứ hai, hệ thống chính thức SYS-05 đạt được điểm hòa vốn kinh tế ngay tại tỷ số phạt tố oan gấp đôi (C_FP : C_FN = 2 : 1). Với tỷ lệ bắt đánh giá xấu đạt 95,8% (958,4 trên 1.000 ca) và tỷ lệ tố oan chỉ 5,06% (455,7 trên 9.000 khách thật), SYS-05 tiêu tốn tổng chi phí 9.529,5 CU (và giảm thêm còn 9.493,5 CU với chỉ 0,1 giờ kiểm duyệt vùng xám), thấp hơn cả phương án không kiểm duyệt (10.000,0 CU). Đây là hệ thống duy nhất trong cả năm hệ thống đăng ký vượt qua điểm hòa vốn kinh tế ở tỷ số 2:1, giảm 88,8% chi phí so với quy tắc lọc cứng, giảm 66,4% so với đường ống nhẹ SYS-02 và tiết kiệm 2.359,0 CU trên mỗi 10.000 đánh giá so với mốc SOTA cơ bản SYS-03 M0.

Thứ ba, phân tích độ nhạy xác định rõ ranh giới hành động tối ưu cho đội ngũ vận hành. Ở chế độ chi phí đối xứng 1:1, SYS-05 giảm gần một nửa chi phí so với không kiểm duyệt (4.972,5 CU so với 10.000,0 CU). Trong đợt tấn công 15% đánh giá xấu, SYS-05 tiết kiệm tới 5.769,0 CU ở tỷ số 2:1 (9.231,0 CU so với 15.000,0 CU). Ngược lại, trong giai đoạn tỷ lệ gian lận thấp (5%) hoặc khi chính sách sàn đánh phạt tố oan rất nặng (tỷ số từ 3:1 trở lên, khiến chi phí tự động của SYS-05 lên 14.086,5 CU), doanh nghiệp không nên chặn cứng tự động mà cần mở rộng vùng xám lên +/-0,10 (kết hợp kết quả mục 5.4.1) và chuyển sang hành động mềm như tạm hạ thứ hạng hiển thị hoặc gắn cờ chờ kiểm duyệt viên xác nhận.

![Hình 5.6. So sánh tổng chi phí vận hành trên 10.000 đánh giá qua ba kịch bản tỷ lệ gian lận và độ nhạy theo tỷ số chi phí C_FP : C_FN](../../06_Results/b7_danh_gia/id47_outputs/t47_business_value_cost_analysis.png)

## Tài liệu tham khảo của Chương 5 (Kiệt ghép vào `REF_TaiLieuThamKhao.md`, đánh lại số trong chương rồi xóa mục này)

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[8] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, "Language models are unsupervised multitask learners," OpenAI, San Francisco, CA, USA, Tech. Rep., 2019.

[9] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in Proc. 11th Int. Conf. Learn. Represent. (ICLR), Kigali, Rwanda, 2023.

[10] Y. Chen et al., "CoCoNUTS / CoCoDet: Cost-Sensitive Margin Learning for AI-Generated Text Detection," in Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL), 2026.

[11] S. Geetha, E. Elakiya, R. Sujithra Kanmani, and M. K. Das, "High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm," Sci. Rep., vol. 15, no. 1, Art. no. 7445, 2025, doi: 10.1038/s41598-025-89453-8.

[12] M. M. M. Miah, A. Anika, X. Shi, and R. Huang, "Hidden in plain sight: Evaluation of the deception detection capabilities of LLMs in multimodal settings," in Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL), vol. 1, 2025, pp. 31013-31034, doi: 10.18653/v1/2025.acl-long.1497.

[13] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," Nature Mach. Intell., vol. 2, no. 1, pp. 56-67, 2020, doi: 10.1038/s42256-019-0138-9.

[14] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining (KDD), San Francisco, CA, USA, 2016, pp. 1135-1144.

[15] M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in Proc. 34th Int. Conf. Mach. Learn. (ICML), Sydney, Australia, 2017, pp. 3319-3328.
