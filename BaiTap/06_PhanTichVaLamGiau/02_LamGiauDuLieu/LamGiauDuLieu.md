# BÀI TẬP: LÀM GIÀU DỮ LIỆU VÀ ĐÁNH GIÁ HIỆU QUẢ

| Mục thông tin | Chi tiết |
|:---|:---|
| Học phần | DS317 - Khai phá dữ liệu trong doanh nghiệp |
| Tên đề tài | Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến |
| Nhóm trưởng | Huỳnh Châu Kiệt (24520899, 24520899@gm.uit.edu.vn) |
| Các thành viên | Huỳnh Văn Lên (24520948, 24520948@gm.uit.edu.vn)<br>Trần Duy Khánh (24520798, 24520798@gm.uit.edu.vn)<br>Vũ Đình Hải (24520444, 24520444@gm.uit.edu.vn)<br>Ngô Bảo Lâm (24520931, 24520931@gm.uit.edu.vn) |
| Mã nguồn cài đặt | `ma_nguon/LamGiauDuLieu.ipynb` |

## 1. Khai thác đặc trưng thông tin nhóm và giá trị hồi quy

Bài toán làm giàu dữ liệu đánh giá liệu việc bổ sung các đặc trưng dẫn xuất từ cấu trúc cụm không giám sát và giá trị dự đoán hồi quy ngoài mẫu có giúp nâng cao hiệu năng phân loại so với việc chỉ dùng văn bản gốc (Raw) hay không. Nhằm loại trừ hoàn toàn rò rỉ dữ liệu, mọi bộ biến đổi đặc trưng đều chỉ khớp trên tập huấn luyện (tính ngoài mẫu theo từng phân đoạn chéo cho tập huấn luyện và áp dụng mô hình toàn tập huấn luyện lên tập thẩm định), tuyệt đối không mở tập kiểm thử.

Nhóm xây dựng hai nhóm đặc trưng làm giàu thuần văn bản gồm nhóm thông tin cấu trúc cụm và ngoại lai (ký hiệu E_Nhóm) và nhóm giá trị hồi quy cực tính cảm xúc ngoài mẫu (ký hiệu E_HQ). Đối với nhóm E_Nhóm, các đặc trưng tỷ lệ nhãn theo mã cụm bị loại bỏ ngay từ bước kiểm tra ổn định vì có chỉ số trôi phân phối PSI rất cao (từ 3,95 đến 6,37), không qua cổng ổn định G4 của bản Đề xuất (PSI dưới 0,10). Nhóm chỉ giữ lại sáu đặc trưng liên tục ổn định gồm khoảng cách tới tâm K-Means, xác suất cực đại của mô hình hỗn hợp Gauss, điểm ngoại lai Isolation Forest, điểm mật độ cục bộ LOF, logarit độ dài văn bản và cờ ngoại lai độ dài IQR. Đối với nhóm E_HQ (áp dụng cho tầng hai), nhóm huấn luyện bộ hồi quy xác suất cực tính cảm xúc chỉ từ văn bản ngoài mẫu để trích ra ba giá trị gồm xác suất cực tính tích cực, độ tự tin dự đoán và độ hỗn loạn entropy.

Từ văn bản gốc và hai nhóm đặc trưng trên, nhóm thiết kế bốn ngữ cảnh thực nghiệm tăng dần gồm D0 (chỉ văn bản Raw), D1 (Raw cộng E_Nhóm), D2 (Raw cộng E_HQ) và D3 (Raw cộng đồng thời E_Nhóm và E_HQ). Để tránh kết luận phiến diện do chỉ thử trên một thuật toán đơn lẻ, cả bốn ngữ cảnh được đánh giá xuyên suốt trên sáu họ mô hình trải dài từ học máy cổ điển đến mô hình ngôn ngữ lớn gồm Hồi quy Logistic (M0), Calibrated LinearSVC (M1), HistGBDT trên SVD 128 chiều (M2), mạng MLP trên SVD 128 chiều (M3), Transformer DeBERTa-v3 xếp chồng xác suất ngoài mẫu (M4) và mô hình SOTA dẫn đầu xếp chồng xác suất ngoài mẫu (M5: DeBERTa-CoCoDet ở tầng một và Qwen2.5-3B rsLoRA ở tầng hai). Mỗi cấu hình chạy lặp lại trên năm hạt giống ngẫu nhiên (2026 đến 2030) và kiểm định bằng bootstrap ghép cặp phân tầng 2.000 lần (hạt giống 317). Dữ liệu làm giàu chỉ được kết luận là có ích khi cận dưới khoảng tin cậy 95% của mức tăng Macro-F1 lớn hơn 0 (cổng hữu ích G3). Mốc M0 ở đây giới hạn TF-IDF ở 30.000 từ và dùng hệ số điều chuẩn C bằng 2, trong khi mốc cơ sở của bản Đề xuất không giới hạn từ vựng và dùng C bằng 1, nên số liệu M0 và C0 chênh nhẹ so với Phụ lục B của bản Đề xuất.

## 2. Đánh giá Raw so với Raw cộng dữ liệu làm giàu theo từng tầng

### 2.1. Kết quả trên tầng một (phát hiện văn bản AI)

Trên tập thẩm định tầng một gồm 6.057 bài đánh giá sản phẩm (chỉ áp dụng D0 và D1 do nguồn sản phẩm không có cột cực tính cảm xúc gốc), kết quả so sánh trung bình năm hạt giống giữa Raw và Raw cộng E_Nhóm của sáu họ mô hình được trình bày trong Bảng 1.

| Họ mô hình | D0 Raw (Macro-F1) | D1 Raw + E_Nhóm | Chênh lệch (D1 - D0) | Ý nghĩa thống kê (CI95 > 0) | Quyết định |
|:---|---:|---:|---:|:---:|:---|
| M0: Baseline TF-IDF + LR | 0,9417 | 0,9396 | -0,0021 | Không | Giữ D0 Raw |
| M1: ML CalibLinearSVC | 0,9452 | 0,9457 | +0,0005 | Không | Giữ D0 Raw |
| M2: ML HistGBDT (SVD 128) | 0,9085 | 0,9143 | +0,0058 | Có | D1 cải thiện trên SVD |
| M3: DL MLP (SVD 128) | 0,9031 | 0,9095 | +0,0064 | Không | Giữ D0 Raw |
| M4: Transformer DeBERTa-v3 CE | 0,9802 | 0,9782 | -0,0020 | Không | Chốt (M4, D0 Raw) |
| M5: Transformer DeBERTa-CoCoDet | 0,9775 | 0,9779 | +0,0003 | Không | Giữ D0 Raw |

*Bảng 1. So sánh hiệu năng Macro-F1 giữa D0 Raw và D1 Raw + E_Nhóm trên tầng một (6.057 mẫu thẩm định)*

Bảng 1 chỉ ra rằng ở tầng một chỉ duy nhất mô hình cây HistGBDT trên không gian nén SVD (M2) đạt mức cải thiện có ý nghĩa thống kê (+0,0058), nguyên nhân là đặc trưng độ dài trong E_Nhóm giúp khôi phục thông tin độ dài văn bản bị mất khi nén chiều SVD. Ngược lại, trên các mô hình mạnh hơn như DeBERTa-v3 (0,9802), việc ghép thêm E_Nhóm không mang lại cải thiện mà còn làm giảm 0,0020 điểm, mức giảm có ý nghĩa thống kê (cận trên khoảng tin cậy 95% là -0,0005).

### 2.2. Kết quả trên tầng hai (OpSpam chính và Deception đa lĩnh vực)

Trên tập thẩm định tầng hai gồm 319 bài đánh giá khách sạn OpSpam (đủ bốn ngữ cảnh D0 đến D3), kết quả đối chứng trung bình năm hạt giống của sáu họ mô hình được tổng hợp tại Bảng 2.

| Họ mô hình | D0 Raw | D1 (+E_Nhóm) | D2 (+E_HQ) | D3 (+E_Nhóm+E_HQ) | Số ngữ cảnh đạt CI95 > 0 |
|:---|---:|---:|---:|---:|:---:|
| M0: Baseline TF-IDF + LR | 0,8558 | 0,8107 (-0,0450) | 0,8335 (-0,0223) | 0,8016 (-0,0542) | 0/3 |
| M1: ML CalibLinearSVC | 0,8589 | 0,8367 (-0,0222) | 0,8585 (-0,0004) | 0,8489 (-0,0100) | 0/3 |
| M2: ML HistGBDT (SVD 128) | 0,7865 | 0,7959 (+0,0095) | 0,7928 (+0,0063) | 0,7958 (+0,0094) | 0/3 |
| M3: DL MLP (SVD 128) | 0,8129 | 0,8222 (+0,0092) | 0,8325 (+0,0196) | 0,8106 (-0,0024) | 0/3 |
| M4: Transformer DeBERTa-v3 | 0,8801 | 0,8832 (+0,0031) | 0,8864 (+0,0063) | 0,8864 (+0,0063) | 0/3 |
| M5: LLM Qwen2.5-3B rsLoRA | 0,9248 | 0,9279 (+0,0031) | 0,9279 (+0,0031) | 0,9310 (+0,0063) | 0/3 |

*Bảng 2. So sánh Macro-F1 của sáu họ mô hình qua bốn ngữ cảnh làm giàu trên tầng hai OpSpam (319 mẫu)*

Tương tự, trên tập kiểm chứng đa lĩnh vực Deception (566 mẫu thẩm định, đo độc lập), kết quả so sánh bốn ngữ cảnh được ghi nhận trong Bảng 3.

| Họ mô hình | D0 Raw | D1 (+E_Nhóm) | D2 (+E_HQ) | D3 (+E_Nhóm+E_HQ) | Số ngữ cảnh đạt CI95 > 0 |
|:---|---:|---:|---:|---:|:---:|
| M0: Baseline TF-IDF + LR | 0,7751 | 0,7799 (+0,0048) | 0,7803 (+0,0053) | 0,7823 (+0,0072) | 0/3 |
| M1: ML CalibLinearSVC | 0,7938 | 0,8050 (+0,0112) | 0,8014 (+0,0077) | 0,8077 (+0,0139) | 0/3 |
| M2: ML HistGBDT (SVD 128) | 0,7716 | 0,7749 (+0,0033) | 0,7810 (+0,0094) | 0,7831 (+0,0115) | 0/3 |
| M3: DL MLP (SVD 128) | 0,7867 | 0,7957 (+0,0091) | 0,7879 (+0,0012) | 0,8004 (+0,0137) | 0/3 |
| M4: Transformer DeBERTa-v3 | 0,8567 | 0,8587 (+0,0020) | 0,8547 (-0,0020) | 0,8547 (-0,0020) | 0/3 |
| M5: LLM Qwen2.5-3B rsLoRA | 0,9082 | 0,9083 (+0,0001) | 0,9063 (-0,0019) | 0,9045 (-0,0037) | 0/3 |

*Bảng 3. So sánh Macro-F1 của sáu họ mô hình qua bốn ngữ cảnh làm giàu trên tầng hai Deception (566 mẫu)*

Hình 1 trực quan hóa toàn cảnh 42 phép so sánh giữa D0 Raw và các ngữ cảnh làm giàu trên cả ba phạm vi dữ liệu. Trên toàn bộ 36 phép kiểm định ở tầng hai (18 trên OpSpam và 18 trên Deception), không có bất kỳ phép thử nào đạt cận dưới khoảng tin cậy 95% lớn hơn 0. Riêng trên Deception, mức tăng nhẹ ở các họ cổ điển M0 đến M3 chủ yếu do nhóm cụm phản ánh ranh giới ba lĩnh vực dịch vụ chứ không phải tín hiệu gian lận tổng quát. Ngược lại, trên OpSpam, ghép E_Nhóm vào M0 (D1 và D3) và M1 (D1) còn làm giảm Macro-F1 có ý nghĩa thống kê, với cận trên khoảng tin cậy 95% nằm dưới 0.

![Hình 1. So sánh bốn ngữ cảnh làm giàu trên sáu họ mô hình qua ba phạm vi dữ liệu](hinh/so_sanh_4_ngu_canh_6_mo_hinh.png)

## 3. Đánh giá end-to-end trên sáu cụm đường ống hai tầng

Để kiểm chứng tác động thực tế khi vận hành toàn hệ thống phân loại ba lớp (3.343 mẫu thẩm định hợp nhất), nhóm ghép cặp sáu cụm đường ống hai tầng từ C0 (Baseline LR + LR) đến C5 (DeBERTa-v3 CE + Qwen2.5-3B rsLoRA) và đo đồng thời Macro-F1 ba lớp cùng tỷ lệ tố oan FPR trên cả bốn ngữ cảnh D0 đến D3. Kết quả chi tiết được tổng hợp tại Bảng 4.

| Cụm đường ống hai tầng (3.343 mẫu) | D0 Raw | D1 +E_Nhóm | D2 +E_HQ | D3 +E_Nhóm+E_HQ | Đạt CI95 > 0 |
|:---|---:|---:|---:|---:|:---:|
| C0: Baseline (LR + LR) | 0,7619 (FPR 15,09%) | 0,7508 (Δ -0,0111, FPR 26,42%) | 0,7538 (Δ -0,0081, FPR 20,75%) | 0,7479 (Δ -0,0140, FPR 26,42%) | 0/3 |
| C1: ML tuyến tính (CalibSVC + CalibSVC) | 0,8173 (FPR 16,35%) | 0,8152 (Δ -0,0021, FPR 20,13%) | 0,8165 (Δ -0,0008, FPR 20,13%) | 0,8235 (Δ +0,0062, FPR 21,38%) | 0/3 |
| C2: ML cây (HistGBDT + HistGBDT) | 0,6666 (FPR 25,16%) | 0,6783 (Δ +0,0117, FPR 24,53%) | 0,6699 (Δ +0,0033, FPR 24,53%) | 0,6781 (Δ +0,0115, FPR 25,16%) | 0/3 |
| C3: Mạng nơ-ron (MLP + MLP) | 0,6916 (FPR 21,26%) | 0,7191 (Δ +0,0275, FPR 22,26%) | 0,7037 (Δ +0,0121, FPR 17,61%) | 0,7070 (Δ +0,0154, FPR 24,65%) | 1/3 (D1) |
| C4: Transformer (DeBERTa + DeBERTa) | 0,8358 (FPR 19,50%) | 0,8266 (Δ -0,0092, FPR 19,50%) | 0,8394 (Δ +0,0036, FPR 18,87%) | 0,8285 (Δ -0,0073, FPR 18,87%) | 0/3 |
| C5: SOTA (DeBERTa-CE + Qwen2.5-3B) | 0,8632 (FPR 7,55%) | 0,8554 (Δ -0,0078, FPR 7,55%) | 0,8651 (Δ +0,0019, FPR 6,92%) | 0,8571 (Δ -0,0061, FPR 7,55%) | 0/3 |

*Bảng 4. Đánh giá end-to-end sáu cụm đường ống hai tầng trên bốn ngữ cảnh làm giàu (3.343 mẫu thẩm định)*

Hình 2 biểu diễn biến thiên Macro-F1 và FPR của sáu cụm đường ống qua bốn ngữ cảnh, còn Hình 3 đối chiếu trực diện sáu cụm trên mốc D0 Raw về xếp hạng Macro-F1, vùng đạt KPI (FPR tối đa 10%, Recall trên 80% tức bỏ sót dưới 20%) và F1 từng lớp.

![Hình 2. So sánh Macro-F1 và tỷ lệ tố oan FPR của sáu cụm đường ống hai tầng qua bốn ngữ cảnh](hinh/so_sanh_6_cum_pipeline_2_tang.png)

![Hình 3. Đối chiếu trực diện sáu cụm đường ống hai tầng trên tập thẩm định ba lớp](hinh/so_sanh_truc_dien_6_cum_pipeline.png)

## 4. Kết luận đánh giá dữ liệu làm giàu có ích hay không có ích

Dựa trên bằng chứng thực nghiệm nhất quán qua 42 phép kiểm định đơn tầng và 18 phép kiểm định end-to-end trên năm hạt giống ngẫu nhiên, nhóm rút ra kết luận khoa học rõ ràng về tính hữu ích của dữ liệu làm giàu thuần văn bản như sau.

Thứ nhất, dữ liệu làm giàu chỉ có ích cục bộ trên nhóm mô hình biểu diễn yếu bị nén mất thông tin văn bản, cụ thể là HistGBDT trên SVD 128 chiều ở tầng một (tăng 0,0058 có ý nghĩa thống kê) và mạng MLP ở đường ống end-to-end C3 (tăng 0,0275 với D1). Nguyên nhân là các đặc trưng độ dài và khoảng cách tâm bù đắp phần tín hiệu bị mất khi ép chiều TF-IDF xuống 128 thành phần.

Thứ hai, đối với các mô hình mạnh thuộc họ Transformer và mô hình ngôn ngữ lớn (DeBERTa-v3 và Qwen2.5-3B), dữ liệu làm giàu từ thông tin nhóm và hồi quy cực tính không có ích về mặt thống kê (0 trên 14 phép thử đơn tầng và 0 trên 6 phép thử end-to-end đạt CI95 > 0). Trong bài toán thuần văn bản 100% không có siêu dữ liệu hành vi tài khoản, các mô hình ngôn ngữ tiền huấn luyện đã tự trích xuất được sắc thái cực tính, độ dài và cấu trúc văn phong ngay từ chuỗi đầu vào. Việc ghép thêm đặc trưng bảng dẫn xuất chỉ làm tăng phương sai mà không mang lại thông tin mới.

Do đó, nhóm chốt lựa chọn chính thức ngữ cảnh D0 Raw cho tổ hợp mạnh nhất C5 (DeBERTa-v3-base kết hợp Qwen2.5-3B rsLoRA, đạt Macro-F1 0,8632, Recall lớp Người-Giả 92,50% và FPR 7,55% thỏa mãn trọn bộ KPI). Phát hiện trung thực này cũng là cơ sở khoa học trực tiếp để nhóm đầu tư nhánh nâng cao vào việc hợp nhất có cổng 12 đặc trưng tâm lý ngôn ngữ cùng hàm mất mát bất đối xứng thay vì dùng đặc trưng cụm hay hồi quy bảng thông thường.
