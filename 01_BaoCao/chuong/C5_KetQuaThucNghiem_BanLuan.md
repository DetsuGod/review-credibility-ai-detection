# CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN


## 5.1. Kết quả tái lập, tinh chỉnh Optuna và độ ổn định 5 seed nhánh học máy, học sâu Tầng 2

### 5.1.1. Đối chiếu tái lập theo bài báo gốc và hiệu năng sau tinh chỉnh trên tập thẩm định

Trước khi tinh chỉnh siêu tham số cho bài toán thuần văn bản, nghiên cứu kiểm chứng khả năng tái lập của các thuật toán theo đúng thiết lập công khai trong từng bài báo gốc. Trên bộ Ott Corpus gồm 1.600 đánh giá khách sạn, bản tái lập mốc TF-IDF kết hợp LinearSVC đạt Accuracy 88,88% (`Macro-F1 = 0,8887`, so với mức 89,6% đến 89,8% của Ott và cộng sự [1] dùng LIWC thương mại), còn bản kết hợp thêm 22 đặc trưng mở (`Hybrid CalibLinearSVC`) đạt Accuracy 85,75% (`Macro-F1 = 0,8574`) trên 5-fold StratifiedCV; kiến trúc Multi-View Stacking (meta hồi quy logistic) đạt F1 lớp dương 0,8889 (`Macro-F1 = 0,8875`, so với mức 0,891 trong Melleng và cộng sự [2]). Kết quả tái lập xác nhận cài đặt chuẩn xác các thuật toán trước khi chuyển sang bộ dữ liệu sạch chuẩn hóa opspam và deception ở chế độ thuần văn bản 100%.

Bảng 5.1 tổng hợp hiệu năng toàn bộ sáu phương pháp nhánh machine learning và deep learning trên tập thẩm định sau tinh chỉnh Optuna, đặt cạnh mốc cơ sở `TF-IDF + Logistic Regression`.

*Bảng 5.1. Kết quả nhánh machine learning và deep learning Tầng 2 trên tập thẩm định sau tinh chỉnh Optuna*

| Bộ dữ liệu (`val`) | Mô hình | OOF Macro-F1 | Val Macro-F1 | PR-AUC | ROC-AUC | FPR tố oan (%) | ECE | Chênh lệch F1 vs Baseline T14 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| opspam (`N = 319`) | Baseline T14: TF-IDF + LR | - | 0,8527 | 0,9142 | 0,9149 | 15,09% | 0,2499 | Mốc chuẩn |
| opspam (`N = 319`) | PP #2a: Hybrid CalibLinearSVC | 0,8697 | 0,8679 | 0,9222 | 0,9232 | 18,87% | 0,0685 | +0,0152 (KĐ không rõ rệt) |
| opspam (`N = 319`) | PP #6: Inductive Attr-Attn | 0,8236 | 0,8432 | 0,8867 | 0,9039 | 17,61% | 0,0858 | -0,0095 (KĐ không rõ rệt) |
| opspam (`N = 319`) | PP #4: Multi-View Stacking | 0,8534 | 0,8244 | 0,9058 | 0,9015 | 15,72% | 0,0589 | -0,0283 (KĐ không rõ rệt) |
| opspam (`N = 319`) | PP #2b: Hybrid LightGBM | 0,8508 | 0,8148 | 0,8958 | 0,8967 | 22,01% | 0,0721 | -0,0379 (KĐ có ý nghĩa) |
| opspam (`N = 319`) | PP #3: PosAtt-BiLSTM (CPU scratch) | 0,7589 | 0,7677 | 0,8317 | 0,8373 | 26,42% | 0,1109 | -0,0849 (KĐ có ý nghĩa) |
| opspam (`N = 319`) | PP #5: Aspect-CNN-LSTM (CPU scratch) | 0,6271 | 0,6995 | 0,7207 | 0,7421 | 38,99% | 0,2291 | -0,1531 (KĐ có ý nghĩa) |
| deception (`N = 566`) | Baseline T14: TF-IDF + LR | - | 0,7508 | 0,9122 | 0,8873 | 47,70% | 0,1876 | Mốc chuẩn |
| deception (`N = 566`) | PP #2a: Hybrid CalibLinearSVC | 0,8480 | 0,8328 | 0,9336 | 0,9070 | 23,85% | 0,0581 | +0,0820 (Có ý nghĩa thống kê) |
| deception (`N = 566`) | PP #6: Inductive Attr-Attn | 0,8032 | 0,8192 | 0,8801 | 0,8816 | 16,32% | 0,0665 | +0,0684 (Có ý nghĩa thống kê) |
| deception (`N = 566`) | PP #4: Multi-View Stacking | 0,8228 | 0,8066 | 0,8949 | 0,8692 | 21,76% | 0,0261 | +0,0558 (Có ý nghĩa thống kê) |
| deception (`N = 566`) | PP #2b: Hybrid LightGBM | 0,8112 | 0,8028 | 0,9120 | 0,8889 | 25,52% | 0,0881 | +0,0520 (Có ý nghĩa thống kê) |
| deception (`N = 566`) | PP #3: PosAtt-BiLSTM (CPU scratch) | 0,7965 | 0,7844 | 0,8971 | 0,8674 | 25,10% | 0,1469 | +0,0337 (KĐ không rõ rệt) |
| deception (`N = 566`) | PP #5: Aspect-CNN-LSTM (CPU scratch) | 0,6549 | 0,7430 | 0,8060 | 0,7943 | 31,80% | 0,2023 | -0,0077 (KĐ không rõ rệt) |

Từ Bảng 5.1 và biểu đồ tổng hợp ở Hình 5.1, nghiên cứu rút ra ba nhận định chính:

1. **Ưu thế rõ rệt của phương pháp tuyến tính kết hợp đặc trưng tâm lý trên tập cỡ vừa và nhỏ:** Trên cả hai bộ dữ liệu, `PP #2a (Hybrid CalibLinearSVC)` dẫn đầu toàn nhánh với Macro-F1 đạt 0,8679 trên opspam (đối chiếu 4-fold trên `train+val` gồm `folds [1, 2, 4, 5]`, bỏ qua `fold 3` khóa làm test, đạt `0,8739 +/- 0,0204`, lưu ý có độ lạc quan nhẹ do `fold 1` chính là tập `val` dùng để Optuna chọn siêu tham số) và 0,8328 trên deception. Đặc biệt trên tập đa lĩnh vực deception vốn có phân bố lớp lệch, `PP #2a` vượt qua baseline T14 tới +0,0820 điểm (khoảng tin cậy 95% từ +0,0481 đến +0,1149, khác biệt có ý nghĩa thống kê) đồng thời cắt giảm gần một nửa tỷ lệ tố oan từ 47,70% xuống 23,85% và giảm sai lệch hiệu chuẩn ECE từ 0,1876 xuống 0,0581.

2. **Vai trò bổ trợ của học sâu quy nạp và đa góc nhìn về hiệu chuẩn xác suất:** `PP #6 (Inductive Attr-Attn)` xếp thứ hai trên cả hai bộ (0,8432 trên opspam và 0,8192 trên deception), đạt FPR tố oan thấp nhất nhóm trên deception là 16,32% (cắt giảm hơn 31 điểm phần trăm so với baseline). Trong khi đó, `PP #4 (Multi-View Stacking)` đạt độ lệch hiệu chuẩn xác suất ECE thấp nhất trên cả hai bộ (0,0589 và 0,0261). Ngược lại, hai mô hình học sâu thuần chuỗi là `PP #3 (PosAtt-BiLSTM)` và `PP #5 (Aspect-CNN-LSTM)` khi huấn luyện nhúng từ đầu trên CPU với cỡ mẫu dưới 1.700 dòng bị quá khớp mạnh hơn, đạt hiệu năng thấp hơn tuyến tính.

3. **Giới hạn tổng quát chéo miền và chạm trần thuần văn bản:** Khi huấn luyện trên opspam và chấm chéo sang 191 đánh giá nhà hàng và bác sĩ của deception, `PP #2a` giảm từ 0,8679 xuống 0,7666 (nhà hàng 0,7968; bác sĩ 0,7426; FPR tăng lên 30,00%), còn `PP #6` giảm xuống 0,6784 (FPR 41,25%). Ngay cả ở bộ chính opspam, cả sáu mô hình nhánh ML/DL đều dừng ở ngưỡng Macro-F1 dưới 0,87 và FPR từ 15,7% đến 18,9%, chưa thể đáp ứng trần KPI-03 (FPR không quá 10%). Đây chính là bằng chứng định lượng khẳng định mô hình từ vựng và đặc trưng bề mặt đã chạm trần, là cơ sở chuyển trọng tâm lên mô hình ngôn ngữ lớn Qwen2.5-3B và Hướng 2 ở vòng sau.

![Hình 5.1. So sánh hiệu năng 6 mô hình nhánh ML/DL Tầng 2 sau tinh chỉnh Optuna trên hai bộ dữ liệu v1](../../06_Results/b6_mo_hinh/id32_outputs/t32_v1_model_comparison.png)

### 5.1.2. Độ ổn định 5 seed (2026 đến 2030) của hai mô hình đứng đầu nhánh ML/DL

Hai ứng viên cao nhất là `PP #2a (Hybrid CalibLinearSVC)` và `PP #6 (Inductive Attr-Attn)` được kiểm định độ ổn định qua 5 seed ngẫu nhiên độc lập `2026, 2027, 2028, 2029, 2030`

*Bảng 5.2. Độ ổn định 5 seed và kết quả tổ hợp của Top-2 nhánh ML/DL Tầng 2*

| Bộ dữ liệu | Ứng viên (thuần văn bản) | Macro-F1 (TB +/- ĐLC 5 seed) | Khoảng biến thiên 5 seed | Macro-F1 tổ hợp 5 seed | PR-AUC tổ hợp | FPR tổ hợp (%) | ECE tổ hợp |
|---|---|---|---|---:|---:|---:|---:|
| opspam | Top-1: PP #2a Hybrid CalibSVC | 0,8679 +/- 0,0000 | [0,8679, 0,8679] | 0,8679 | 0,9222 | 18,87% | 0,0685 |
| opspam | Top-2: PP #6 Inductive Attr-Attn | 0,8131 +/- 0,0170 | [0,7867, 0,8338] | 0,8213 | 0,9072 | 16,98% | 0,0856 |
| deception | Top-1: PP #2a Hybrid CalibSVC | 0,8328 +/- 0,0000 | [0,8328, 0,8328] | 0,8328 | 0,9336 | 23,85% | 0,0581 |
| deception | Top-2: PP #6 Inductive Attr-Attn | 0,7861 +/- 0,0102 | [0,7726, 0,7970] | 0,7883 | 0,8951 | 20,92% | 0,0542 |

Kết quả 5 seed cho thấy `PP #2a` ổn định gần như tuyệt đối với độ lệch chuẩn bằng 0,0000 trên Macro-F1. Ngược lại, mạng học sâu `PP #6` chịu ảnh hưởng từ khởi tạo trọng số ngẫu nhiên (`std = 0,0170` trên opspam, `0,0102` trên deception), nhưng việc lấy trung bình xác suất 5 seed giúp tăng hiệu năng tổ hợp lên 0,8213 và 0,7883 đồng thời hạ ECE xuống mức rất tốt (0,0542 trên deception). Kết hợp hai mô hình tổ hợp theo hướng phân tích giao thoa cho thấy trên opspam, cả hai cùng đúng 252/319 đánh giá (79,00%), riêng `PP #6` cứu đúng thêm 10 ca mà `PP #2a` sai (đưa trần hợp nhất lý thuyết lên 89,97%); trên deception, `PP #6` cứu thêm 29 ca giúp trần hợp nhất đạt 89,05%.

![Hình 5.2. Độ ổn định 5 seed và phân phối hiệu năng Top-2 Tầng 2 ML/DL trên v1_opspam và v1_deception](../../06_Results/b6_mo_hinh/id39_outputs/t39_v1_5seed_stability.png)

## 5.4. Phân tích lỗi và giải thích mô hình Tầng 2 nhánh học máy, học sâu

### 5.4.1. Phân rã lỗi theo cực tính, độ dài, thực thể và tác động vùng xám

Phân rã chi tiết sai số trên tập thẩm định `val` của hai mô hình 5-seed `PP #2a` và `PP #6` (Hình 5.3) cho thấy lỗ hổng nhất quán ở các nhóm con sau:

1. **Cực tính nhân độ dài (`polarity x len_bin`):** Các đánh giá ngắn ở cả hai cực tính (`neg|ngan` và `pos|ngan`) đều là điểm mù lớn nhất. Trên deception, ô `neg|ngan` (`PP #2a`) có tỷ lệ lỗi lên tới 36,36% và FPR đạt 50,00%, còn trên opspam, ô `pos|ngan` có FPR 27,27% trong khi `pos|trung_binh` chỉ sai 3,51% (FPR 3,33%). Nguyên nhân là đánh giá ngắn thiếu ngữ cảnh không gian và mốc trải nghiệm để phân biệt khách thật khen chê gọn với người viết thuê.

2. **nhóm con theo thực thể khách sạn và lĩnh vực:** Trên opspam, khách sạn `sofitel` là nút thắt nặng nhất (`PP #2a` sai 22,50%, FPR 27,50%; `PP #6` sai 25,00%) trong khi `monaco` chỉ sai 8,86%. Trên deception, lĩnh vực `doctor` có FPR tới 27,50% ở cả hai mô hình do đặc thù lời khen tổng quát của bệnh nhân khác với mô tả phòng khách sạn; ngược lại ở lĩnh vực `restaurant`, `PP #6` đạt Macro-F1 0,8997 với FPR chỉ còn 5,00%.

3. **Tác động của hàng đợi vùng xám A6:** Thử nghiệm đặt biên vùng xám `|p_Gia - 0,5| <= margin` trên `PP #2a` cho thấy khi bật `margin = 0,10` trên opspam, chỉ cần đưa 8,15% lô (26/319 bài) vào hàng đợi đã chặn được 19,05% ca sai và hạ FPR tự động từ 18,87% xuống 16,67%. Trên deception, bật `margin = 0,15` giữ lại 19,61% lô giúp giữ trúng 46,15% toàn bộ lỗi (42/91 ca), kéo FPR tự động giảm mạnh từ 23,85% xuống 15,43% và nâng Macro-F1 tự động lên 0,8856.

![Hình 5.3. Ma trận nhầm lẫn và phân rã lỗi theo nhóm con của nhánh học máy, học sâu Tầng 2](../../06_Results/b7_danh_gia/id45_t2_outputs/t45_t2_confusion_and_slices.png)

### 5.4.2. Tổng hợp 50 mẫu sai và giải thích đặc trưng bằng TreeSHAP, trọng số tuyến tính và Attention

Kiểm tra thủ công 50 mẫu dự đoán sai (25 mẫu trên opspam và 25 mẫu trên deception) phân nhóm nguyên nhân thành ba cụm lớn:

1. **Nhóm tố oan khách thật (False Positive, 24/50 ca):** Tập trung vào khách thật viết nặng cảm xúc chung giống văn quảng bá (`T2_FP_Affective_Prose`, 10 ca), khen quá khích dùng nhiều dấu chấm than (`T2_FP_Superlative_Excl`, 5 ca), review ngắn thiếu neo thời gian hoặc không gian (`T2_FP_Short_NoAnchor`, 5 ca) và lệch miền bác sĩ/nhà hàng (`T2_FP_Domain_Grey` 3 ca và `T2_FP_Domain_Shift` 1 ca).
2. **Nhóm bỏ sót bài giả (False Negative, 16/50 ca):** Gồm bài giả viết tiết chế trung tính (`T2_FN_Measured_Narrative`, 6 ca), bài giả chủ động cài ngôi thứ nhất kèm mốc thời gian giả lập (`T2_FN_Mimic_1sg_Temporal`, 6 ca, điển hình là nhóm đánh giá giả do nhân viên viết trong bộ Li 2014 có tỷ lệ sót tới 19,64%), bài giả tự nhiên ở miền nhà hàng/bác sĩ (`T2_FN_Domain_Neutral`, 3 ca) và ca giả sát biên quyết định (`T2_FN_Grey_Boundary`, 1 ca).
3. **Nhóm sai biệt giữa `#6` và `#2a` (10/50 ca):** Gồm 9 ca riêng `PP #6` bỏ sót (`PP6_Solo_FN_AttrAttn`) và 1 ca riêng `PP #6` tố oan (`PP6_Solo_FP_AttrAttn`) trong khi `PP #2a` dự đoán đúng.

Phân tích TreeSHAP trên `PP #2b` (Hình 5.4) và trọng số tuyến tính `PP #2a` khớp chặt với quy luật ngôn ngữ học của Ott [1] và giải thích rõ cơ chế các lỗi trên. Trong `PP #2b`, bên cạnh các thành phần nén SVD chủ đạo (`svd_word_3` có `mean|SHAP| = 1,3969` và `perm_drop = +0,1115` trên opspam), nhóm đặc trưng tâm lý ngôn ngữ giữ vai trò phân giải quan trọng: tỷ lệ ngôi thứ nhất số ít `psy_pron_1sg_ratio` đẩy mạnh về lớp Giả (`mean|SHAP| = 0,5728` trên deception, trọng số `+1,6330` trong `#2a`), tiếp theo là tỷ lệ chữ số `spl_digit_ratio` (`mean|SHAP| = 0,5645` trên deception, trọng số `-1,8732` kéo mạnh về Thật) và từ chỉ không gian `psy_spatial_ratio` (`mean|SHAP| = 0,1521` và `mean SHAP = -0,0216` trên opspam kéo về lớp Thật). Với mạng học sâu quy nạp `PP #6`, cơ chế chú ý động tự dồn tỷ trọng cao hơn sang nhánh tâm lý khi gặp đánh giá ngắn (`w_psy` tăng lên 22,09% ở opspam và 21,83% ở deception) cũng như ở lĩnh vực `restaurant` (`22,79%`, giúp giữ FPR ở mức 5,00%). Tuy vậy, việc các đánh giá giả tinh vi bắt đầu bắt chước mốc thời gian và ngôi kể, cộng với giới hạn hiểu ngữ nghĩa sâu của túi từ n-gram, khẳng định sự cần thiết phải nâng cấp Tầng 2 lên mô hình ngôn ngữ lớn Qwen2.5-3B kết hợp trộn cổng tâm lý ở Hướng 2 để đạt KPI-03 dưới 10%.

![Hình 5.4. Giải thích tầm quan trọng đặc trưng bằng TreeSHAP và Permutation Importance cho PP #2b Hybrid LightGBM](../../06_Results/b7_danh_gia/id45_t2_outputs/t45_t2_lgbm_treeshap_summary.png)

## Tài liệu tham khảo phần Chương 5 của Khánh

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[2] A. Melleng, A.-J. Loughrey, and Deepak P., "Data fusion for better fake reviews detection," in Proc. Int. Conf. Recent Adv. Nat. Lang. Process. (RANLP), Varna, Bulgaria, 2023, pp. 730-738, doi: 10.26615/978-954-452-092-2_079.