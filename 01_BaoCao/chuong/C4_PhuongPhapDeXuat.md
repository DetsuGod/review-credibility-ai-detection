# CHƯƠNG 4. PHƯƠNG PHÁP ĐỀ XUẤT

## 4.1. Kiến trúc phân cấp hai tầng thuần văn bản và cơ chế vùng xám

Để phân loại đồng thời ba lớp đánh giá (AI, Người-Giả, Người-Thật) trên hai nguồn khác lĩnh vực (sản phẩm Amazon ở S2 và dịch vụ khách sạn, nhà hàng, bác sĩ ở S1), nhóm thiết kế kiến trúc phân cấp hai tầng thuần văn bản thay vì mô hình phẳng ba lớp. Toàn bộ văn bản ở huấn luyện và phục vụ đều đi qua cùng một hàm chuẩn hóa thống nhất (khử khoảng trắng đôi, thực thể HTML, ký tự xuống dòng) và loại bỏ hoàn toàn siêu dữ liệu hành vi, số sao, tên thực thể và cực tính khỏi đầu vào mô hình.

Kiến trúc tách bài toán thành hai bộ phân loại nhị phân nối tiếp độc lập: Tầng 1 chỉ huấn luyện trên 28.259 bài nguồn S2 để ước lượng xác suất AI nhằm triệt tiêu lối tắt phân biệt sản phẩm với khách sạn; các đánh giá vượt qua Tầng 1 với nhãn Người mới chuyển xuống Tầng 2 (huấn luyện trên nguồn S1) để phân tách Người-Giả và Người-Thật. Bằng chứng trên tập thẩm định khẳng định ưu thế này: khi chuyển sang 247 bài người viết thuộc nhà hàng, bác sĩ và nhân viên trong Deception, mọi mô hình phẳng đều gán nhầm từ 47,77% đến 83,40% văn bản người sang lớp AI (kéo tổng tố oan lên 65,00% đến 95,00%), trong khi kiến trúc hai tầng giữ tỷ lệ này chỉ ở mức 0,31% đến 0,63% trên OpSpam và 0,40% trên Deception.

Ở bước ra quyết định vận hành, hệ thống kết hợp cặp ngưỡng hai tầng với vùng xám có nửa độ rộng bằng 0,05 ở mỗi tầng theo công thức (4.1):

[EQ:(4.1)] Hành động(x) = Chặn AI, nếu p_{AI} ≥ τ_{1} + δ_{1} \\ Hàng đợi, nếu |p_{AI} − τ_{1}| < δ_{1} hoặc |p_{Giả} − τ_{2}| < δ_{2} \\ Chặn Giả, nếu p_{AI} ≤ τ_{1} − δ_{1} và p_{Giả} ≥ τ_{2} + δ_{2} \\ Đăng, trong các trường hợp còn lại

Trong đó: p_{AI} và p_{Giả} lần lượt là xác suất dự đoán lớp AI ở Tầng 1 và lớp Giả ở Tầng 2 (không đơn vị, từ 0 đến 1); τ_{1} và τ_{2} là ngưỡng khóa ở hai tầng; δ_{1} và δ_{2} là nửa độ rộng vùng xám đặt bằng 0,05. Các mẫu trong vùng xám được chuyển hàng đợi kiểm duyệt viên kèm giải thích cục bộ. Cặp ngưỡng được quét lưới hoàn toàn trên xác suất ngoài phân đoạn của 15.068 mẫu huấn luyện có nhãn ba lớp dưới ba ràng buộc cứng: FPR tối đa 10,0%, Recall lớp Giả tối thiểu 80,0% và ngưỡng Tầng 1 từ 0,50 trở lên để giữ nhận nhầm ngoài miền dưới 1,0% (Hình 4.1).

![Hình 4.1. Chẩn đoán tối ưu cặp ngưỡng trên xác suất ngoài phân đoạn và đối chiếu kiến trúc phẳng ba lớp với phân cấp hai tầng](../../06_Results/b6_mo_hinh/id35_outputs/t35_diagnostics.png)

## 4.2. Thiết kế mô hình Tầng 1 (phân loại văn bản AI và văn bản người)

Trên 28.259 bài huấn luyện nguồn S2 (hạt giống 317), Tầng 1 triển khai chín cấu hình thuộc năm họ mô hình để đối chiếu hiệu năng, độ tin cậy xác suất và tỷ lệ nhận nhầm người ngoài miền (Bảng 4.1): tuyến tính cơ sở (TF-IDF kết hợp Hồi quy logistic), học máy cổ điển (NBSVM, LinearSVC hiệu chuẩn năm phân đoạn, LightGBM trên 128 chiều TruncatedSVD ghép 12 đặc trưng văn phong), học sâu từ đầu (TextCNN cửa sổ 3, 4, 5 từ), mô hình ngôn ngữ hộp trắng không huấn luyện lại (GPT-2), và Transformer tinh chỉnh toàn phần (DistilBERT-base [46], DeBERTa-v3-base dùng entropy chéo [16] và biến thể nhạy chi phí biên góc CoCoDet với hệ số phóng đại 30,0, biên lớp Người 0,45 lớn hơn lớp AI 0,25 [17]).

*Bảng 4.1. Tổng hợp năm họ mô hình và cấu hình thiết kế ở Tầng 1 (huấn luyện trên nguồn S2)*

| Họ mô hình | Cấu hình triển khai | Thiết lập biểu diễn và tinh chỉnh chính | Vai trò kiểm thử và lựa chọn |
|---|---|---|---|
| Tuyến tính cơ sở | TF-IDF + Hồi quy logistic | 50.000 đặc trưng 1-2 gram, L2, C = 1,0 | Mốc cơ sở chuẩn (SYS-01) |
| Học máy cổ điển | NBSVM, Calibrated LinearSVC | Tỷ số log-count L2; hiệu chuẩn sigmoid 5 đoạn | Đối chứng bảo thủ và ứng viên CPU |
| Học máy cổ điển (cây) | LightGBM (SVD128 + văn phong) | 128 chiều TruncatedSVD + 12 đặc trưng văn phong | Động cơ CPU mặc định Demo (ECE 0,0136; FPR OpSpam 0,31%) |
| Học sâu từ đầu | TextCNN | Tích chập đa cửa sổ 3, 4, 5 từ trên GPU | Đối chứng mạng nơ-ron không tiền huấn luyện |
| LLM hộp trắng | GPT-2 Zero-shot | Log-likelihood và entropy hiệu chuẩn logistic | Đối chứng hộp trắng (loại do lệch miền 2,19%) |
| Transformer tinh chỉnh | DistilBERT-base (~66M) | 256 token, tốc độ học 3e-5, lô 32, 3 epoch | Đối chứng Transformer gọn nhẹ |
| Transformer tinh chỉnh | DeBERTa-v3-base + CoCoDet (184,42M) | 256 token, biên góc 0,45 / 0,25, 3 epoch | Ứng viên tốp 2 kiểm định 5 hạt giống |
| Transformer tinh chỉnh | DeBERTa-v3-base + CE (184,42M) | 256 token, tốc độ học 2e-5, lô 16, 3 epoch | Mô hình Tầng 1 chính thức (SYS-02 đến SYS-05; FPR 0,31%) |

Qua kiểm định năm hạt giống (2026 đến 2030), nhóm chốt LightGBM (SVD128 + văn phong) cho chế độ CPU của Web Demo và DeBERTa-v3-base entropy chéo làm mô hình Tầng 1 chính thức cho toàn bộ hệ thống nâng cao.

## 4.3. Thiết kế mô hình Tầng 2 (phân loại đánh giá giả và thật do người viết)

Ở Tầng 2 thuần văn bản trên OpSpam (chia 12/4/4 khách sạn) và Deception đa lĩnh vực, nhóm đối chứng đầy đủ bốn họ mô hình gồm mốc cơ sở tuyến tính, học máy lai đặc trưng tâm lý ngôn ngữ, học sâu từ đầu, cùng Transformer và mô hình ngôn ngữ lớn để chọn đại diện mạnh nhất từng họ (Bảng 4.2).

### 4.3.1. Nhánh học máy lai và học sâu thuần văn bản

Nhóm tự xây dựng bộ 22 đặc trưng tâm lý ngôn ngữ và phong cách thuần văn bản mã nguồn mở (đại từ theo ngôi, từ không gian, thời gian, loại trừ, phủ định, cực đại, chữ số, dấu câu, độ dài câu, chữ hoa và đa dạng từ vựng; chuẩn hóa nội bộ từng phân đoạn). Bên cạnh mốc cơ sở Hồi quy logistic, sáu phương pháp được cài đặt và tinh chỉnh bằng Optuna TPE (hạt giống 317; 50 lượt cho bốn mô hình nhanh, 20 lượt cho Aspect-CNN-LSTM, 12 lượt cho PosAtt-BiLSTM): LinearSVC lai hiệu chuẩn, LightGBM lai (64 chiều từ + 32 ký tự + 22 tâm lý), PosAtt-BiLSTM [15] với mã hóa vị trí hình sin không âm và chú ý lai, Multi-View Stacking bốn góc nhìn [30], Aspect-CNN-LSTM ba tầng tích chập [31] và Inductive Attr-Attn rút gọn quy nạp [32]. Hybrid Calibrated LinearSVC nổi lên là đại diện học máy CPU mạnh nhất và được chọn vào hệ thống gọn nhẹ SYS-02.

### 4.3.2. Nhánh Transformer và mô hình ngôn ngữ lớn

Ba kiến trúc được lưới tìm kiếm có kiểm soát trên hạt giống 317: DeBERTa-v3-base (184,42 triệu tham số) [27] chốt tại 256 token và 2 epoch; RoBERTa-base kết hợp BiLSTM hai tầng và chú ý có mặt nạ (128,33 triệu tham số) [25] với tốc độ học phần đầu gấp 5 lần phần mã hóa; và mô hình ngôn ngữ lớn Qwen2.5-3B-Instruct (3,12 tỷ tham số) lượng tử hóa kép 4-bit NF4 kết hợp rsLoRA (hạng 16, alpha 8, dropout 0,05, chỉ huấn luyện 29,94 triệu tham số tương đương 0,96%) với lô hiệu dụng 16 (4 x 4), tốc độ học 2e-4 và độ dài 512 token [29], [35].

*Bảng 4.2. Cấu hình thiết kế và siêu tham số chốt của các mô hình đại diện mỗi họ ở Tầng 2*

| Họ và mô hình đại diện Tầng 2 | Quy mô / đặc trưng đầu vào | Cấu hình tinh chỉnh chốt (OpSpam / Deception) | Vai trò trong hệ thống |
|---|---|---|---|
| Học máy: Hybrid CalibLinearSVC | TF-IDF từ, ký tự 3-4 + 22 đặc trưng tâm lý | 50 lượt Optuna; C = 4,286 / 1,549; hiệu chuẩn isotonic / sigmoid | Đại diện CPU nhẹ (SYS-02) |
| Học máy cây: Hybrid LightGBM | 64 chiều từ + 32 ký tự + 22 tâm lý | 50 lượt Optuna; 350 / 400 cây; tốc độ học 0,081 / 0,131 | Đối chứng cây tăng cường |
| Học sâu: Inductive Attr-Attn | Nén 96 chiều + cổng chú ý 22 tâm lý | 50 lượt Optuna; ẩn 96 / 48; dropout 0,344 / 0,334 | Đại diện học sâu từ đầu |
| Transformer: DeBERTa-v3-base | 184,42 triệu tham số (toàn phần) | 256 token, lô 16, 2 epoch; tốc độ học 2e-5 / 3e-5 | Đối chứng Transformer mã hóa |
| Transformer lai: RoBERTa-LSTM | 128,33 triệu tham số, BiLSTM 2 tầng | Tốc độ học 3e-5 (đầu x5); 512 / 256 token; 2 / 3 epoch | Đối chứng Transformer hồi tiếp |
| LLM (PEFT): Qwen2.5-3B rsLoRA | 29,94 triệu / 3,12 tỷ tham số (0,96%) | 512 token, lô 16 (4x4), 3 epoch, 2e-4, NF4 4-bit | Mốc LLM (SYS-03) và nền cổng |

## 4.4. Khai phá không nhãn, thực nghiệm làm giàu dữ liệu và sàng lọc bốn cổng

Sau khi chọn đại diện từng họ ở hai tầng, nhóm tiến hành khai phá không giám sát trên ba phạm vi tập huấn luyện (S2, OpSpam, Deception) với biểu diễn TF-IDF nén 128 chiều (đối chứng MiniLM [41]) qua bốn thuật toán gom cụm (K-Means [5], GMM [6], Ward [7], HDBSCAN [8]) và bốn phương pháp ngoại lai (Isolation Forest [10], LOF [11], khoảng cách tâm cụm, khoảng tứ phân vị [40]). Kết quả bốn góc đánh giá được tóm tắt tại Bảng 4.3 và minh họa qua chiếu PCA tại Hình 4.2.

*Bảng 4.3. Kết quả gom cụm và phát hiện ngoại lai trên ba phạm vi tập huấn luyện (hạt giống 317)*

| Chỉ số đánh giá | Tầng 1 (nguồn S2) | Tầng 2 (OpSpam) | Tầng 2 (Deception) |
|---|---:|---:|---:|
| Silhouette của K-Means (TF-IDF nén / MiniLM) | 0,045 / 0,086 | 0,021 / 0,115 | 0,064 / 0,194 |
| HDBSCAN (số cụm và tỷ lệ điểm nhiễu) | 3 cụm, 68% nhiễu | 0 cụm, 100% nhiễu | 2 cụm, 35% nhiễu |
| ARI của cụm K-Means so với nhãn mục tiêu | 0,054 | 0,008 | 0,001 |
| ARI cao nhất so với thuộc tính chủ đề | Danh mục: 0,423 | Cực tính: 0,458 | Lĩnh vực: 0,947 |
| AUC ngoại lai tốt nhất theo nhãn mục tiêu | 0,587 | 0,524 | 0,591 |
| AUC ngoại lai tốt nhất theo dòng nghi sai nhãn | 0,679 | 0,572 | 0,587 |

Bảng 4.3 và Hình 4.2 cho thấy cụm văn bản phản ánh cấu trúc chủ đề (ARI lĩnh vực tới 0,947) chứ không tách trực tiếp nhãn thật và giả (ARI tối đa 0,054); điểm ngoại lai không đủ mạnh để chặn tự động nhưng hỗ trợ ưu tiên rà soát chất lượng nhãn (nhóm 1% xa tâm nhất trên S2 có tỷ lệ nghi sai nhãn cao gấp 4,4 lần mức nền). Nhóm bàn giao 6 đặc trưng liên tục sạch tính ngoài phân đoạn (gồm 4 đặc trưng khoảng cách cụm và điểm ngoại lai đã căn chỉnh cụm bằng thuật toán Hungarian [42], kết hợp 2 đặc trưng độ dài chuẩn hóa) cho bước làm giàu.

![Hình 4.2. Chiếu PCA hai chiều không gian văn bản trên tập huấn luyện OpSpam giữa phân cụm K-Means, HDBSCAN và nhãn đối chiếu](../../06_Results/b5_phan_tich_lam_giau/v1_opspam/tang2/pca_2d.png)

Trên 6 họ mô hình đại diện và 6 cụm đường ống hai tầng (C0 cơ sở, C1 tuyến tính, C2 cây tăng cường, C3 học sâu nhẹ, C4 Transformer và C5 mô hình ngôn ngữ lớn), nhóm chạy đối chứng bốn ngữ cảnh làm giàu tăng dần (D0 đến D3) với tổng cộng 84 cấu hình (60 đơn tầng, 24 hai tầng), mỗi cấu hình lặp trên năm hạt giống từ 2026 đến 2030 (Bảng 4.4).

*Bảng 4.4. Thiết kế bốn ngữ cảnh làm giàu dữ liệu và số lượng cấu hình thử nghiệm ở giai đoạn làm giàu*

| Ngữ cảnh | Cột thêm | Thành phần đặc trưng bổ sung | Phạm vi áp dụng | Cấu hình đơn tầng | Cấu hình hai tầng |
|---|---:|---|---|---:|---:|
| D0 (Dữ liệu gốc) | 0 | Văn bản chuẩn hóa gốc thuần túy | S2, OpSpam, Deception và hai tầng | 18 | 6 |
| D1 (Làm giàu nhóm) | 6 | 4 đặc trưng cụm, ngoại lai OOF và 2 đặc trưng độ dài | S2, OpSpam, Deception và hai tầng | 18 | 6 |
| D2 (Làm giàu hồi quy) | 3 | 3 dự đoán hồi quy cực tính và văn phong OOF | OpSpam, Deception và hai tầng | 12 | 6 |
| D3 (Tổng hợp) | 9 | Kết hợp đồng thời 6 cột D1 và 3 cột D2 | OpSpam, Deception và hai tầng | 12 | 6 |
| Tổng cộng | 0 đến 9 | Lặp 5 hạt giống (2026 đến 2030) trên tập thẩm định | 6 họ đơn tầng và 6 cụm hai tầng | 60 | 24 |

Song song đó, nhóm sàng lọc năm ứng viên làm giàu nâng cao (cụm, dự đoán cực tính, thống kê GLTR và GPT-2 [43], MiniLM, tăng cường EDA [44] và dịch ngược MarianMT [45]) qua bốn cổng định lượng trên LightGBM [13] (chống rò rỉ AUC dưới 0,90; lật nhãn dưới 5%; CI95 trên 0; PSI dưới 0,10). Do không ứng viên Tầng 2 nào vượt qua bốn cổng (GLTR bị chặn rò rỉ AUC 0,9375; tỷ lệ giả theo cụm gây trôi PSI 3,95 đến 6,37; dịch ngược lật nhãn 6,0%), ngày 08/12/2026 nhóm đóng hướng làm giàu nâng cao có bằng chứng và chuyển trọng tâm sang cải tiến kiến trúc ở mục 4.5.

## 4.5. Thiết kế kiến trúc hợp nhất có cổng giữa Qwen2.5-3B và 12 đặc trưng tâm lý ngôn ngữ Ott

Kiến trúc nâng cao Tầng 2 phát triển qua bốn nấc trên nền Qwen2.5-3B-Instruct 4-bit NF4 kèm rsLoRA (Bảng 4.5). Trạng thái ẩn 2.048 chiều tại token cuối cùng không phải đệm được chiếu về 512 chiều tạo nhánh ngữ nghĩa; song song đó, 12 đặc trưng tâm lý ngôn ngữ chuẩn Ott [2] đi qua mạng chiếu hai tầng (12 lên 128 lên 512 chiều kèm chuẩn hóa lớp, GELU, dropout 0,2) tạo nhánh tâm lý. Ở nấc M1, hai nhánh hợp nhất động qua cơ chế cổng (1.645.954 tham số đầu phân loại, tốc độ học 2e-4 cho bộ thích nghi và 5e-4 cho đầu trong 3 epoch) theo công thức (4.2):

[EQ:(4.2)] g = σ(W_{g} · [h_{sem}; h_{psy}] + b_{g}) \\ h_{fused} = LayerNorm(g ⊙ h_{sem} + (1 − g) ⊙ h_{psy})

Trong đó: h_{sem} và h_{psy} là vector ngữ nghĩa và tâm lý 512 chiều (không đơn vị); [h_{sem}; h_{psy}] là phép ghép hai vector; W_{g} và b_{g} là trọng số và độ lệch khởi tạo cổng bằng 0,5; σ là hàm sigmoid; g là vector cổng trong khoảng từ 0 đến 1 điều tiết tỷ trọng hai nhánh cho từng đánh giá; ⊙ là phép nhân theo từng phần tử; h_{fused} là vector hợp nhất 512 chiều. Ở nấc M2, hàm mất mát đổi sang tiêu điểm bất đối xứng [47] với gamma bằng 1,5 và trọng số lớp Thật 0,60 lớn hơn lớp Giả 0,40 để siết trực tiếp tố oan. Ở nấc hoàn thiện (M2 hiệu chuẩn, tức SYS-05), logit thô được co giãn nhiệt độ ngoài phân đoạn năm đoạn khóa khách sạn [19], chốt nhiệt độ 0,7696 và ngưỡng 0,550 trên OpSpam (và đo riêng 0,7517, ngưỡng 0,605 trên Deception).

*Bảng 4.5. Lộ trình thiết kế bốn nấc kiến trúc hợp nhất có cổng trên nền Qwen2.5-3B-Instruct*

| Nấc thiết kế | Kiến trúc đầu phân loại | Tham số đầu | Hàm mục tiêu và hiệu chuẩn | Vai trò đánh giá |
|---|---|---:|---|---|
| M0 | Chiếu tuyến tính 2.048 xuống 2 | 4.096 | Cross-Entropy chuẩn, ngưỡng 0,50 | Mốc LLM tinh chỉnh rsLoRA cơ sở |
| M1 | Hợp nhất có cổng ngữ nghĩa + 12 tâm lý | 1.645.954 | Cross-Entropy chuẩn, ngưỡng 0,50 | Tách đóng góp riêng cơ chế cổng |
| M2 | Giữ kiến trúc hợp nhất có cổng M1 | 1.645.954 | Tiêu điểm bất đối xứng (0,60 / 0,40; gamma 1,5) | Giảm trực tiếp tố oan ở hàm mục tiêu |
| M2 hiệu chuẩn (SYS-05) | Giữ kiến trúc M2 trên 5 hạt giống | 1.645.954 | Nhiệt độ OOF (T = 0,7696; ngưỡng 0,550) | Khóa hiệu chuẩn và FPR dưới 10% |

## 4.6. Kịch bản thực nghiệm, đăng ký trước và quy chuẩn tái lập

Mọi thực nghiệm khóa chia tập một lần (hạt giống 317), chỉ tối ưu trên tập huấn luyện và thẩm định, kiểm định năm hạt giống (2026 đến 2030) kèm Bootstrap ghép cặp 2.000 lượt và chạy huấn luyện 3,12 tỷ tham số trong giới hạn 15,64 GB VRAM Tesla T4 (NF4 4-bit, fp16, tích lũy 4 bước). Toàn bộ giả thuyết, ngưỡng KPI, năm đường ống hai tầng (Bảng 4.6) và mã băm SHA-256 của 33 tệp dữ liệu cùng trọng số được đóng băng ngày 09/12/2026 trước lượt kiểm thử chính thức duy nhất ngày 10/12/2026.

*Bảng 4.6. Danh sách năm hệ thống đường ống hai tầng đăng ký trước cho lượt kiểm thử chính thức duy nhất*

| Mã hệ thống | Cấu hình đường ống hai tầng (trọng số khóa) | Ngưỡng khóa trên OOF | Vai trò đăng ký trước |
|---|---|---|---|
| SYS-01 | TF-IDF + Hồi quy logistic (T1) và TF-IDF + Hồi quy logistic (T2) | T1: 0,50; T2: 0,500 | Mốc cơ sở hai tầng thấp nhất |
| SYS-02 | DeBERTa-v3-base CE (T1) và Hybrid Calibrated LinearSVC (T2) | T1: 0,50; T2: 0,610 | Đường ống gọn nhẹ không GPU Tầng 2 |
| SYS-03 | DeBERTa-v3-base CE (T1) và Qwen2.5-3B rsLoRA M0 (5 hạt giống) | T1: 0,50; T2: 0,500 và 0,530 | Mốc LLM cơ sở đối chứng cổng |
| SYS-04 | DeBERTa-v3-base CE (T1) và Qwen2.5-3B hợp nhất cổng M1 (5 hạt giống) | T1: 0,50; T2: 0,500 | Tách đóng góp đầu hợp nhất cổng |
| SYS-05 (chính thức) | DeBERTa-v3-base CE (T1) và Qwen2.5-3B cổng + mất mát bất đối xứng + OOF M2 (5 hạt giống) | T1: 0,50; T = 0,7696; T2: 0,550 | Hệ thống chính thức (Primary) |
