# CHƯƠNG 4. PHƯƠNG PHÁP ĐỀ XUẤT

## 4.1. Thiết kế mô hình và tinh chỉnh siêu tham số nhánh Transformer Tầng 1

Trong nhánh mô hình Tầng 1 phân tách văn bản do trí tuệ nhân tạo tạo sinh khỏi văn bản người viết trên nguồn S2 thuần văn bản (28.259 mẫu huấn luyện), phương pháp đề xuất triển khai ba cấu hình tinh chỉnh toàn phần: DeBERTa-v3-base với hàm mất mát Cross-Entropy chuẩn [1], DeBERTa-v3-base kết hợp CoCoDet CSM-Loss [2], và DistilBERT [3] (~66 triệu tham số) làm đối chứng nhẹ trên CPU.

Quy trình tiền xử lý chuẩn hóa văn bản thuần nhất và loại bỏ mọi siêu dữ liệu. Các mô hình dùng bộ tách từ phụ chuẩn với độ dài tối đa L = 256 token và đệm động theo từng lô. Quá trình huấn luyện dùng AdamW (suy giảm trọng số 0,01), lịch học cosine làm nóng 10%, cắt chuẩn gradient 1,0, độ chính xác hỗn hợp AMP fp16 với trọng số chủ float32 trong 3 epoch.

Cấu hình DeBERTa-v3-base + CE [1] (184,42 triệu tham số) dùng tốc độ học 2e-5, lô huấn luyện 16 và lô đánh giá 32. DistilBERT-base-uncased [3] dùng tốc độ học 3e-5, lô huấn luyện 32 và lô đánh giá 64. Với DeBERTa-v3-base + CoCoDet CSM-Loss [2], biểu diễn sau Mean Pooling qua lớp chiếu tuyến tính, hàm Tanh, LayerNorm và chuẩn hóa L2 vào bộ phân loại cosine (hệ số phóng đại s = 30,0, biên cosine bất đối xứng m_Nguoi = 0,45 > m_AI = 0,25) nhằm siết chặt tỷ lệ tố oan ở Tầng 1; tốc độ học mã hóa đặt 2e-5 và đầu chiếu đặt 1e-4 (dropout 0,1). Cả ba cấu hình đều chạy kiểm định chéo 5-fold ngoài phân đoạn trên tập huấn luyện S2 để chọn ngưỡng tầng, lưu điểm kiểm tra tốt nhất theo Macro-F1 trên tập thẩm định, và chạy phép thử bỏ dấu câu cuối. Các siêu tham số chốt được tổng hợp tại Bảng 4.1.

## 4.2. Thiết kế mô hình và tinh chỉnh siêu tham số nhánh Transformer và LLM Tầng 2

Ở Tầng 2 phân biệt đánh giá giả do người viết với đánh giá thật trên hai bộ dữ liệu thuần văn bản v1-opspam (chia tách trọn khách sạn 12/4/4) và v1-deception (đo tách biệt theo cùng quy chuẩn chống rò rỉ), nhánh nghiên cứu thiết kế ba kiến trúc đại diện gồm DeBERTa-v3-base [4] (184,42 triệu tham số), kiến trúc lai RoBERTa-base kết hợp Enhanced LSTM [5] (128,33 triệu tham số), và mô hình ngôn ngữ lớn Qwen2.5-3B-Instruct tích hợp thích nghi bậc thấp ổn định theo hạng rsLoRA 4-bit NF4 [6], [7] (đóng vai trò mốc M0).

Để tránh chọn tham số cảm tính khi chuyển sang thiết lập thuần văn bản tách trọn khách sạn, mỗi kiến trúc Tầng 2 đều trải qua lưới tìm kiếm nhỏ có kiểm soát trên cùng hạt giống phát triển 317. Đối với DeBERTa-v3-base [4], lưới khảo sát tốc độ học trong tập {1e-5, 2e-5, 3e-5} và độ dài chuỗi trong {256, 512} qua tối đa 4 epoch với kích thước lô 16, trọng số suy giảm 0,01, làm nóng 10% và cắt gradient 1,0 (bổ sung trọng số lớp nghịch đảo trên v1-deception để xử lý lệch lớp); kết quả chọn cấu hình tối ưu tại độ dài 256 với 2 epoch (tốc độ học 2e-5 trên v1-opspam và 3e-5 trên v1-deception).

Đối với RoBERTa-base + Enhanced LSTM [5], biểu diễn ngữ cảnh từ bộ mã hóa RoBERTa-base được dẫn qua hai tầng BiLSTM (chiều ẩn 256 mỗi chiều) và lớp gom cụm chú ý có mặt nạ (Masked Attention Pooling) kèm LayerNorm và dropout 0,2. Kiến trúc áp dụng tốc độ học phân biệt với phần đầu hồi quy lớn gấp 5 lần phần mã hóa. Lưới tìm kiếm trên {1e-5, 2e-5, 3e-5} và {256, 512} chốt tốc độ học 3e-5 trên cả hai bộ, độ dài 512 với 2 epoch trên v1-opspam và độ dài 256 với 3 epoch trên v1-deception.

Đối với Qwen2.5-3B-Instruct + rsLoRA 4-bit (M0) [6], [7], mô hình gốc 3,12 tỷ tham số được lượng tử hóa kép NF4 4-bit (tính toán ở float16) và gắn bộ thích nghi rsLoRA (r = 16, alpha = 8, dropout = 0,05) lên toàn bộ các tầng tuyến tính, chỉ cập nhật 29,94 triệu tham số (0,96%). Do giới hạn bộ nhớ GPU, kích thước lô vật lý đặt bằng 4 kết hợp tích lũy gradient 4 bước để giữ lô hiệu dụng bằng 16 (lô đánh giá 8), kích hoạt checkpointing gradient khi độ dài chuỗi vượt 256. Lưới khảo sát trên tốc độ học {1e-4, 2e-4} và độ dài {256, 512} trong 3 epoch thống nhất chọn cấu hình 2e-4 và độ dài 512 trên cả hai bộ dữ liệu, như trình bày chi tiết tại Bảng 4.1.

*Bảng 4.1. Tổng hợp thiết kế và siêu tham số tinh chỉnh các mô hình Transformer và LLM (Tầng 1 và Tầng 2)*

| Tầng và mô hình | Tham số (huấn luyện) | Lưới / Tốc độ học | Độ dài tối đa và lô hiệu dụng | Số epoch và hàm mất mát | Kỹ thuật tối ưu chính |
|---|---|---|---|---|---|
| T1 - DeBERTa-v3-base + CE [1] | 184,42M (toàn phần) | 2e-5 | L = 256, lô 16 (16 x 1) | 3 epoch, Cross-Entropy | AdamW, wd = 0,01, cosine warmup 10%, AMP fp16 |
| T1 - DeBERTa-v3-base + CoCoDet [2] | 184,42M + đầu chiếu | lr_enc = 2e-5, lr_head = 1e-4 | L = 256, lô 16 (16 x 1) | 3 epoch, CSM-Loss (s = 30,0, m_Nguoi = 0,45, m_AI = 0,25) | Mean Pooling, chuẩn hóa L2, Cosine Classifier |
| T1 - DistilBERT-base-uncased [3] | ~66M (toàn phần) | 3e-5 | L = 256, lô 32 (32 x 1) | 3 epoch, Cross-Entropy | Gọn nhẹ đối chứng CPU, dynamic padding |
| T2 - DeBERTa-v3-base [4] | 184,42M (toàn phần) | Lưới {1e-5, 2e-5, 3e-5}; chốt 2e-5 (OpSpam), 3e-5 (Deception) | Lưới {256, 512}; chốt 256, lô 16 | Lưới 4; chốt 2 epoch, CE (có trọng số lớp trên Deception) | Trọng số chủ float32 + AMP fp16, clip = 1,0 |
| T2 - RoBERTa-base + Enhanced LSTM [5] | 128,33M (toàn phần) | Lưới {1e-5, 2e-5, 3e-5}; chốt 3e-5, lr_head = 5x | Lưới {256, 512}; chốt 512 (OpSpam), 256 (Deception), lô 16 | Lưới 4; chốt 2 (OpSpam), 3 (Deception), CE | BiLSTM 2 tầng (hidden = 256), Masked Attention Pooling, dropout = 0,2 |
| T2 - Qwen2.5-3B + rsLoRA (M0) [6], [7] | 29,94M / 3,12B (0,96%) | Lưới {1e-4, 2e-4}; chốt 2e-4 | Lưới {256, 512}; chốt 512, lô 16 (4 x 4) | 3 epoch, Cross-Entropy | NF4 4-bit kép, rsLoRA (r = 16, alpha = 8, dropout = 0,05, all-linear), grad_ckpt |

## 4.3. Thiết kế kiến trúc nâng cao Hướng 2 và quy trình hiệu chuẩn ngoài phân đoạn

Khi phương án làm giàu dạng bảng ở giai đoạn trước không vượt qua các cổng kiểm định đăng ký trước, nghiên cứu kích hoạt kiến trúc nâng cao Hướng 2 trên nền Qwen2.5-3B-Instruct theo lộ trình bốn nấc tăng dần (M0, M1, M2 và M2_cal), tổng hợp ở Bảng 4.2. Cách phân tách từng nấc giúp cô lập chính xác đóng góp của cơ chế hợp nhất đặc trưng, hàm mất mát bất đối xứng và bước hiệu chuẩn xác suất.

Ở bước trích xuất biểu diễn, văn bản đánh giá được ghép sau một tiền tố chỉ dẫn phân loại cố định và đi qua mô hình Qwen2.5-3B-Instruct lượng tử 4-bit NF4 với rsLoRA (r = 16, alpha = 8, dropout = 0,05 trên toàn bộ tầng tuyến tính). Vectơ trạng thái ẩn 2.048 chiều tại vị trí token cuối cùng không phải đệm (last non-pad token pooling) được chiếu tuyến tính về không gian 512 chiều tạo thành nhánh ngữ nghĩa h_sem. Song song đó, 12 đặc trưng tâm lý-ngôn ngữ thuần văn bản kế thừa từ Ott và cộng sự [8] (tỷ lệ đại từ ngôi 1 số ít, từ mô tả không gian, ngữ cảnh ngoài lề, từ tột bậc, mật độ chữ số, ngôi 1 số nhiều, ngôi 3, từ nối tương phản, tỷ lệ đa dạng từ vựng TTR, log độ dài câu trung bình, tỷ lệ dấu cảm thán hoặc hỏi chấm và tỷ lệ từ viết hoa) được chuẩn hóa bằng StandardScaler khớp chặt chỉ trên tập huấn luyện hoặc từng fold huấn luyện để chống rò rỉ dữ liệu, rồi chiếu qua mạng hai tầng (12 -> 128 -> 512 với LayerNorm, GELU và dropout 0,2) tạo thành nhánh h_psy.

Ở nấc M1, hai nhánh h_sem và h_psy được trộn bằng cơ chế cổng theo từng chiều đặc trưng (độ lệch khởi tạo cổng 0,5) theo công thức (4.1):

[EQ:(4.1)] g = sigma(W_g * [h_sem; h_psy] + b_g);   h_fused = LayerNorm(g ⊙ h_sem + (1 - g) ⊙ h_psy)

Trong công thức (4.1), [h_sem; h_psy] là phép nối hai vectơ đặc trưng ngữ nghĩa và tâm lý-ngôn ngữ; W_g và b_g là ma trận trọng số và độ lệch của tầng cổng; sigma là hàm sigmoid; g thuộc (0, 1)^512 là vectơ cổng trọng số theo từng chiều; ký hiệu ⊙ là phép nhân từng phần tử; còn h_fused là vectơ biểu diễn hợp nhất 512 chiều sau LayerNorm đi vào lớp phân loại nhị phân. Toàn bộ đầu phân loại hợp nhất có cổng của M1 và M2 gồm 1.645.954 tham số (so với 4.096 tham số đầu tuyến tính của M0), huấn luyện với tốc độ học phần rsLoRA bằng 2e-4 và tốc độ học phần đầu bằng 5e-4 qua 3 epoch (độ dài 512, lô hiệu dụng 16).

Ở nấc M2, cấu hình giữ nguyên toàn bộ kiến trúc M1 nhưng thay Cross-Entropy bằng hàm mất mát tiêu điểm bất đối xứng kế thừa Lin và cộng sự [9] theo công thức (4.2):

[EQ:(4.2)] L_AF(p_t, y) = -alpha_y * (1 - p_t)^gamma * ln(p_t)

Trong công thức (4.2), p_t là xác suất dự đoán ứng với nhãn đúng y; gamma = 1,5 là hệ số tập trung vào các mẫu khó phân loại ở vùng biên; alpha_y là trọng số bất đối xứng theo lớp với alpha_That = 0,60 lớn hơn alpha_Gia = 0,40 nhằm phạt nặng hơn sai lầm tố oan đánh giá thật thành giả.

Ở nấc M2_cal (được chọn làm hệ thống chính thức SYS-05), đầu ra logit thô từ mô hình M2 được hiệu chuẩn bằng phương pháp nhiệt độ ngoài phân đoạn 5-fold (OOF) theo Guo và cộng sự [10]. Trên 5 fold khóa thực thể của tập huấn luyện (bảo đảm không có khách sạn nào trùng giữa fold huấn luyện và fold thẩm định, StandardScaler khớp độc lập trong từng fold), nghiên cứu thu thập logit thô 2 lớp z và tìm tham số nhiệt độ vô hướng T* trong khoảng [0,25; 5,0] bằng tối ưu hóa có ràng buộc cực tiểu hóa Negative Log-Likelihood theo công thức (4.3):

[EQ:(4.3)] p_cal = softmax(z / T*)

Trong công thức (4.3), z là vectơ logit 2 lớp thô trước kích hoạt; T* > 0 là tham số nhiệt độ tối ưu tìm được trên tập OOF; và p_cal là phân bố xác suất hai lớp sau hiệu chuẩn, từ đó trích xác suất lớp Giả để quét ngưỡng tau_2 trong khoảng 0,05 đến 0,95 (bước 0,005) sao cho tỷ lệ tố oan khách thật không vượt quá 10%. Bộ tham số hậu xử lý cố định này (T* = 0,7696 và tau_2* = 0,550 trên v1-opspam; đo riêng T* = 0,7517 và tau_2* = 0,605 trên v1-deception) được áp thẳng lên logit thô của cả 5 hạt giống mà không huấn luyện lại mô hình.

*Bảng 4.2. Lộ trình thiết kế bốn nấc kiến trúc nâng cao Hướng 2 trên Qwen2.5-3B-Instruct*

| Cấu hình | Kiến trúc đầu phân loại | Tham số đầu phân loại | Hàm mất mát và hiệu chuẩn | Mục tiêu thiết kế |
|---|---|---|---|---|
| M0 | Tuyến tính 2.048 -> 2 | 4.096 | Cross-Entropy chuẩn, ngưỡng 0,50 | Mốc LLM tinh chỉnh rsLoRA cơ sở |
| M1 | Gated Fusion (h_sem 2.048 -> 512, h_psy 12 -> 128 -> 512, cổng g) | 1.645.954 | Cross-Entropy chuẩn, ngưỡng 0,50 | Tách đóng góp cơ chế hợp nhất có cổng |
| M2 | Giữ nguyên kiến trúc Gated Fusion của M1 | 1.645.954 | Asymmetric Focal Loss (alpha_That = 0,60, alpha_Gia = 0,40, gamma = 1,5) | Siết tỷ lệ tố oan đánh giá thật ở hàm mục tiêu |
| M2_cal (SYS-05) | Giữ nguyên kiến trúc M2 trên 5 hạt giống | 1.645.954 | Hiệu chuẩn OOF 5-fold (T* = 0,7696, tau_2* = 0,550 trên OpSpam; T* = 0,7517, tau_2* = 0,605 trên Deception) | Tối ưu độ tin cậy xác suất và khóa cứng FPR <= 10% |

## 4.4. Quy chuẩn thực thi và kiểm soát tái lập

Để bảo đảm đối chiếu công bằng và khả năng tái lập trên phần cứng giới hạn, toàn bộ thực nghiệm nhánh Transformer và LLM tuân thủ sáu quy chuẩn trong Bảng 4.3.

Mọi mô hình vận hành thuần văn bản 100%, loại bỏ hoàn toàn siêu dữ liệu. Trên v1-opspam, dữ liệu tách trọn thực thể khách sạn theo tỷ lệ 12/4/4; v1-deception được đo tách biệt và kiểm tra chéo lĩnh vực trên 191 mẫu nhà hàng và bác sĩ có 0 mẫu trùng OpSpam. Giai đoạn chọn lưới dùng hạt giống 317, còn đánh giá ổn định chạy lặp 5 hạt giống [2026, 2027, 2028, 2029, 2030] với bộ sinh ngẫu nhiên riêng cho DataLoader. Quy trình hiệu chuẩn 5-fold OOF khóa 0 thực thể trùng giữa các fold và chỉ khớp StandardScaler trong từng fold huấn luyện. Huấn luyện LLM tối ưu trong giới hạn 15,64 GB VRAM của GPU Kaggle Tesla T4 nhờ lượng tử kép NF4 4-bit, AMP fp16, tích lũy gradient 4 bước, gradient checkpointing và tự động khôi phục. Cuối cùng, mọi dữ liệu và checkpoint được khóa mã băm SHA-256, giữ nguyên kỷ luật không mở tập kiểm thử trước đánh giá cuối.

*Bảng 4.3. Quy chuẩn thực thi, phân chia dữ liệu và kiểm soát tái lập phần nhánh Transformer và LLM*

| Hạng mục quy chuẩn | Thiết lập áp dụng thực tế | Mục đích kiểm soát |
|---|---|---|
| Tiền xử lý và phạm vi đầu vào | Chỉ dùng văn bản đã chuẩn hóa, loại bỏ hoàn toàn siêu dữ liệu và cực tính | Ngăn mô hình học lối tắt nguồn dữ liệu |
| Phân chia tập chống rò rỉ | v1-opspam tách trọn khách sạn 12/4/4; v1-deception đo riêng, chéo lĩnh vực 191 mẫu (0 trùng) | Loại trừ rò rỉ thực thể giữa huấn luyện và kiểm thử |
| Hạt giống và kiểm định ổn định | Hạt giống 317 cho phát triển lưới; 5 hạt giống [2026..2030] với bộ sinh DataLoader riêng | Đo lường độ dao động ngẫu nhiên của huấn luyện |
| Hiệu chuẩn OOF khóa thực thể | 5-fold OOF có 0 thực thể trùng, StandardScaler khớp riêng từng fold, không chạm tập thẩm định/kiểm thử | Bảo đảm tính khách quan của T* và ngưỡng tau_2* |
| Tối ưu phần cứng GPU Kaggle T4 | Giới hạn 15,64 GB VRAM: NF4 4-bit kép, AMP fp16, tích lũy 4 bước, gradient checkpointing, tự động khôi phục | Vận hành ổn định mô hình 3B tham số trên GPU phổ thông |
| Khóa truy vết và kỷ luật kiểm thử | Khóa SHA-256 dữ liệu và checkpoint; tuyệt đối không mở tập kiểm thử trước đánh giá cuối | Bảo toàn tính vô tư khoa học của kết quả kiểm thử |

## Tài liệu tham khảo (Phần nhánh Transformer, LLM và Hướng 2 - Kiệt ghép vào REF_TaiLieuThamKhao.md và đánh lại số toàn báo cáo)

[1] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023, doi: 10.48550/arXiv.2111.09543.

[2] Y. Chen, J. Chen, G. Mo, X. Chen, B. He, X. Han, and L. Sun, "CoCoNUTS: Concentrating on content while neglecting uninformative textual styles for AI-generated peer review detection," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2026, doi: 10.18653/v1/2026.acl-long.1240.

[3] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," *arXiv preprint arXiv:1910.01108*, 2019, doi: 10.48550/arXiv.1910.01108.

[4] R. Geetha et al., "High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm," *Sci. Rep.*, vol. 15, 2025.

[5] R. Mohawesh et al., "Fake review detection using transformer-based enhanced LSTM and RoBERTa," *Int. J. Cogn. Comput. Eng.*, vol. 5, pp. 250-258, 2024.

[6] M. S. U. Miah, M. M. Anika, W. Shi, and R. Huang, "Hidden in plain sight: Evaluation of the deception detection capabilities of LLMs in multimodal settings," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2025.

[7] K. Papantoniou, P. Papadakos, and D. Plexousakis, "Evaluating LLMs on deceptive text across cultures," in *Proc. Recent Adv. Natural Lang. Process. (RANLP)*, 2025.

[8] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in *Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT)*, Portland, OR, USA, 2011, pp. 309-319.

[9] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2980-2988.

[10] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321-1330.
