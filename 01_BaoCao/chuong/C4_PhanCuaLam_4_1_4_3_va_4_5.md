<!-- Nháp phần của Lâm trong Chương 4: mục 4.1 (Kiến trúc phân cấp hai tầng thuần văn bản và cơ chế ngưỡng, vùng xám - Task 26, 35), mục 4.3.1 (Thiết kế mô hình Tầng 1 - Task 13, 17, 24, 25, 41) và mục 4.5 (Kịch bản thực nghiệm, đăng ký trước PRE_REGISTRATION và quy tắc mở test 1 lần - Task 18, 50, 51). Người ghép C4_PhuongPhapDeXuat.md ghép cùng C4_PhanCuaLen_4_2_va_4_4.md (4.2.1 và 4.4.1), phần của Kiệt (4.2.2 và cơ chế Hướng 1), và phần của Khánh/Hải (4.3.2 Tầng 2 và 4.4.2 Hướng 2). Đánh lại số Bảng/Hình/Công thức theo thứ tự xuất hiện toàn chương rồi xóa tệp này. -->

## 4.1. Kiến trúc phân cấp hai tầng thuần văn bản và cơ chế ngưỡng, vùng xám

Để phân loại đồng thời ba nhãn đánh giá (do AI tạo sinh, do con người viết giả và do con người viết thật) trên hai nguồn dữ liệu khác nhau về lĩnh vực (sản phẩm Amazon ở nguồn S2 và dịch vụ khách sạn, nhà hàng, bác sĩ ở nguồn S1), nhóm thực hiện thiết kế kiến trúc phân cấp hai tầng thuần văn bản thay vì huấn luyện một bộ phân loại phẳng ba lớp trực tiếp. Toàn bộ văn bản đầu vào ở cả huấn luyện lẫn phục vụ đều đi qua cùng một hàm chuẩn hóa `src.serve.preprocess.normalize_text` để khử khoảng trắng đôi, thực thể HTML và ký tự xuống dòng bất thường, đồng thời loại bỏ hoàn toàn siêu dữ liệu hành vi, số sao, tên thực thể và nhãn cực tính khỏi đầu vào mô hình.

Kiến trúc hai tầng tách bài toán thành hai bộ phân loại nhị phân nối tiếp có phạm vi dữ liệu hoàn toàn độc lập. Tầng 1 chỉ huấn luyện trên 28.259 đánh giá nguồn S2 để ước lượng xác suất văn bản do AI tạo sinh, ký hiệu `p_AI(x)`, nhờ đó loại bỏ triệt để lối tắt học phân biệt lĩnh vực sản phẩm với khách sạn. Những đánh giá vượt qua bộ lọc Tầng 1 (được nhận định là do người viết) tiếp tục đi vào Tầng 2, nơi mô hình huấn luyện trên nguồn S1 ước lượng xác suất đánh giá giả `p_Gia(x)` để phân tách giữa người viết giả và khách hàng thật. Bằng chứng đối chiếu trực tiếp trên tập thẩm định khẳng định ưu thế bản chất của thiết kế này: dù bộ phân loại phẳng ba lớp đạt Macro-F1 tương đương về mặt thống kê trên v1-opspam (chênh lệch -0,0145 với khoảng tin cậy 95% cắt qua 0), khi chuyển sang 247 đánh giá người thuộc lĩnh vực nhà hàng, bác sĩ và nhân viên của bộ Deception, mọi mô hình phẳng đều gán nhầm từ 47,77% đến 83,40% văn bản người sang lớp AI (tổng tỷ lệ tố oan bùng nổ từ 65,00% đến 95,00%). Ngược lại, kiến trúc hai tầng giữ tỷ lệ nhận nhầm người thành AI ở mức chỉ 0,31% đến 0,63% trên OpSpam và 0,40% trên Deception.

Tại bước ghép quyết định vận hành, hệ thống áp dụng cặp ngưỡng `(tau1, tau2)` kết hợp vùng xám có nửa độ rộng `delta1 = delta2 = 0,05` xung quanh từng ngưỡng theo quy tắc ở công thức (4.1).

[EQ:(4.1)] HanhDong(x) = Chan_AI (p_AI >= tau1 + delta1); HangDoi (|p_AI - tau1| < delta1 hoac |p_Gia - tau2| < delta2); Chan_Gia (p_AI <= tau1 - delta1 va p_Gia >= tau2 + delta2); Dang (con lai)

Trong công thức (4.1), các trường hợp nằm trong vùng xám quanh ngưỡng được chuyển vào hàng đợi kiểm duyệt thủ công sắp xếp theo mức độ bất định kèm lý do giải thích cục bộ thay vì ra phán quyết tự động. Cặp ngưỡng `(tau1, tau2)` được tối ưu hoàn toàn bằng quét lưới trên xác suất ngoài fold của tập huấn luyện (15.068 mẫu có nhãn ba lớp, tuyệt đối không dùng tập thẩm định hay tập kiểm thử) dưới ba ràng buộc cứng đã khóa trong `03_SourceCode/configs/thresholds.yaml`: tỷ lệ tố oan khách hàng thật không vượt quá 10,0% (KPI-03), độ phủ lớp giả tối thiểu 80,0% (KPI-02) và `tau1` tối thiểu 0,50 nhằm bảo toàn tỷ lệ nhận nhầm tầng một dưới 1,0% (KPI-04). Hình 4.2 minh họa bề mặt tối ưu ngưỡng ngoài fold và đối chiếu hiệu năng giữa kiến trúc phẳng ba lớp với kiến trúc hai tầng.

![Hình 4.2. Chẩn đoán tối ưu cặp ngưỡng trên xác suất ngoài fold và đối chiếu kiến trúc phẳng ba lớp với phân cấp hai tầng](../../06_Results/b6_mo_hinh/id35_outputs/t35_diagnostics.png)

## 4.3. Thiết kế mô hình Tầng 1 và Tầng 2

### 4.3.1. Nhánh Tầng 1: phân loại văn bản AI và văn bản người

Nhằm bảo đảm độ phủ đa dạng về họ phương pháp và kiểm chứng chặt đánh đổi giữa hiệu năng nhận diện với chi phí tính toán, nhánh Tầng 1 triển khai tám cấu hình thuộc năm họ phương pháp khác nhau trên cùng tập huấn luyện S2 thuần văn bản (28.259 dòng, hạt giống 317) và giám sát tỷ lệ nhận nhầm ngoài miền trên cả OpSpam lẫn Deception (Bảng 4.1).

*Bảng 4.1. Cấu hình kiến trúc và siêu tham số chính của các mô hình Tầng 1 trên tập v1-opspam (nguồn S2)*

| Họ phương pháp | Mô hình triển khai | Biểu diễn đầu vào và cấu hình tinh chỉnh | Vai trò trong hệ thống |
|---|---|---|---|
| Tuyến tính (cơ sở) | TF-IDF + Hồi quy logistic | TF-IDF từ 1-2 gram (50.000 đặc trưng, chuẩn hóa L2), C = 1,0 | Mốc cơ sở chuẩn (SYS-01) |
| Học máy cổ điển | NBSVM | Tỷ số log-count Naive Bayes kết hợp tuyến tính L2 | Đối chứng bảo thủ về tố oan ngoài miền |
| Học máy cổ điển | Calibrated LinearSVC | TF-IDF 1-2 gram + LinearSVC hiệu chuẩn xác suất 5-fold sigmoid | Ứng viên nhẹ phục vụ suy luận CPU |
| Cây tăng cường | LightGBM (SVD + văn phong) | TruncatedSVD 128 chiều ghép 12 đặc trưng văn phong (dấu câu, độ dài, chữ số, TTR) | Mô hình SOTA nhánh CPU mặc định cho Demo chế độ không GPU (ECE 0,0136) |
| Học sâu nhẹ | TextCNN | Mạng tích chập đa kích thước cửa sổ (3, 4, 5) huấn luyện từ đầu trên GPU T4 | Đối chứng mạng nơ-ron không tiền huấn luyện |
| LLM hộp trắng | GPT-2 Zero-shot | Điểm xác suất ngôn ngữ (log-likelihood, entropy) hiệu chuẩn logistic | Đối chứng hộp trắng (không chọn sản xuất do lệch miền 2,19%) |
| Transformer tinh chỉnh | DeBERTa-v3-base + CoCoDet | Encoder DeBERTa-v3-base, `max_len = 256`, 3 epoch, hàm mất mát CSM-Loss (`s = 30`, `m_Nguoi = 0,45`, `m_AI = 0,25`) | Top-2 ứng viên kiểm định 5 hạt giống (2026 đến 2030) |
| Transformer tinh chỉnh | DeBERTa-v3-base + CE | Encoder DeBERTa-v3-base, `max_len = 256`, 3 epoch, `AdamW` (`lr = 2e-5`), entropy chéo | Mô hình Tầng 1 chính thức khóa ở hạt giống 2026 (SYS-02 đến SYS-05; tích hợp nút chọn nhanh SYS-05 trên Demo) |

Hai điểm thiết kế kỹ thuật quan trọng ở Tầng 1 được rút ra trực tiếp từ khảo sát và thực nghiệm. Thứ nhất, nhánh LightGBM kết hợp nén SVD 128 chiều với 12 đặc trưng văn phong được lựa chọn làm động cơ suy luận CPU mặc định cho chế độ không GPU của ứng dụng Demo vì đạt sai số hiệu chuẩn tốt nhất nhóm nhẹ (ECE 0,0136), giữ tỷ lệ nhận nhầm ngoài miền chỉ 0,31% trên OpSpam và cho phép giải thích chính xác bằng TreeSHAP; còn trên máy có GPU CUDA, Web Demo hỗ trợ chuyển trực tiếp sang DeBERTa-v3-base + CE nằm trong nút chọn nhanh pipeline chính thức SYS-05 (1-seed 2026). Thứ hai, hai mô hình Transformer đứng đầu (DeBERTa-v3-base dùng entropy chéo và dùng hàm mất mát biên nhạy chi phí CoCoDet) cùng DistilBERT-base được đánh giá đồng bộ trên năm hạt giống độc lập (2026 đến 2030) để kiểm soát phương sai khởi tạo trước khi chốt bản đại diện hạt giống 2026 của DeBERTa-v3-base CE (tỷ lệ nhận nhầm trên OpSpam chỉ 0,31%, đáp ứng nghiêm ngặt KPI-04) vào đường ống cuối.

<!-- Phần 4.3.2 (Thiết kế mô hình Tầng 2: 6 phương pháp ML/DL của Khánh và 3 phương pháp Transformer/LLM của Hải) ghép ngay sau mục 4.3.1 này. -->

## 4.5. Kịch bản thực nghiệm, đăng ký trước và quy tắc mở tập kiểm thử một lần

Toàn bộ quy trình thực nghiệm được thiết kế theo kỷ luật chống rò rỉ dữ liệu và chống tinh chỉnh quá khớp lên tập kiểm thử. Dữ liệu được chia một lần duy nhất ở Bước 2 với hạt giống khóa 317 (theo 12/4/4 khách sạn độc lập trên v1-opspam và tách riêng hoàn toàn tập đa lĩnh vực v1-deception); mọi bước chọn đặc trưng, tinh chỉnh siêu tham số Optuna, chọn ngưỡng quyết định `(tau1, tau2)` và hiệu chuẩn nhiệt độ `T*` đều chỉ sử dụng tập huấn luyện (qua năm phân đoạn ngoài fold) và tập thẩm định. Để tách biệt cải thiện thực chất khỏi dao động ngẫu nhiên của quá trình khởi tạo trọng số, các ứng viên dẫn đầu ở cả hai tầng đều được kiểm định trên năm hạt giống độc lập (`2026, 2027, 2028, 2029, 2030` khóa trong `03_SourceCode/configs/seeds.yaml`), báo cáo trung bình kèm độ lệch chuẩn và kiểm định so sánh bằng bootstrap ghép cặp phân tầng 2.000 lượt (`seed = 317`).

Trước khi mở tập kiểm thử, toàn bộ giả thuyết, ngưỡng chấp nhận KPI-01 đến KPI-04, quyết định chuyển Hướng 2, danh sách năm hệ thống đường ống hai tầng (Bảng 4.2) cùng mã băm SHA-256 của 33 tệp dữ liệu và trọng số đã được đóng băng bất biến trong `06_Results/PRE_REGISTRATION.md` (mã băm `adf24788...` lưu tại `06_Results/PRE_REGISTRATION_SHA256.txt` ngày 09/12/2026).

*Bảng 4.2. Danh sách năm hệ thống đường ống hai tầng đăng ký trước cho lượt kiểm thử chính thức một lần duy nhất*

| Mã hệ thống | Cấu hình đường ống hai tầng (nạp checkpoint khóa, không huấn luyện lại) | Ngưỡng khóa trên OOF | Vai trò đăng ký trước |
|---|---|---|---|
| SYS-01 | TF-IDF + Hồi quy logistic (T1) kết hợp TF-IDF + Hồi quy logistic (T2) | `tau1 = 0,50`; `tau2 = 0,500` | Mốc cơ sở hai tầng thấp nhất |
| SYS-02 | DeBERTa-v3-base CE (T1) kết hợp Hybrid CalibLinearSVC (T2) | `tau1 = 0,50`; `tau2 = 0,610` | Đường ống nhẹ không cần GPU ở Tầng 2 |
| SYS-03 | DeBERTa-v3-base CE (T1) kết hợp Qwen2.5-3B rsLoRA CE M0 (T2, 5 hạt giống) | `tau1 = 0,50`; `tau2 = 0,500` và `0,530` | Mốc SOTA cơ bản đối chứng trực tiếp Hướng 2 |
| SYS-04 | DeBERTa-v3-base CE (T1) kết hợp Qwen2.5-3B Gated PsyLing + CE M1 (T2, 5 hạt giống) | `tau1 = 0,50`; `tau2 = 0,500` | Tách đóng góp riêng của kiến trúc trộn có cổng Hướng 2 |
| SYS-05 (chính thức) | DeBERTa-v3-base CE (T1) kết hợp Qwen2.5-3B Gated + AsymFocal + hiệu chuẩn OOF M2 (T2, 5 hạt giống) | `tau1 = 0,50`; `T* = 0,7696`; `tau2* = 0,550` | Hệ thống chính thức (Primary) chốt đại diện đồ án |

Lượt kiểm thử chính thức duy nhất được thực thi qua notebook GPU `03_SourceCode/kaggle/ID_51_final_test_gpu_inference_v1.ipynb` và script tổng hợp `03_SourceCode/scripts/90_final_test.py` vào ngày 10/12/2026. Trước khi đọc `test.parquet`, chương trình tự động kiểm khớp mã băm SHA-256 của tệp đóng băng đăng ký trước, hai tập kiểm thử và toàn bộ 31 tệp trọng số; sau khi hoàn tất suy luận cho cả năm hệ thống trong cùng một lượt chạy, toàn bộ số liệu chốt được ghi vào `06_Results/so_lieu_chot.json`, 11 tệp dự đoán được khóa băm trong `06_Results/test_predictions/manifest_sha256.json` và sự kiện truy cập duy nhất được lưu vết tại `06_Results/TEST_ACCESS_LOG.csv`. Luật kết luận đã đăng ký nghiêm cấm mọi thao tác điều chỉnh ngưỡng hay thay đổi hệ thống chính sau khi xem kết quả kiểm thử.
