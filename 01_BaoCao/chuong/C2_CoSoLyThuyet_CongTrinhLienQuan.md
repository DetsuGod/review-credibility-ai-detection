# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG TRÌNH LIÊN QUAN

## 2.1. Phân loại phương thức học nhánh Transformer và Mô hình ngôn ngữ lớn

Trên dữ liệu v1-opspam và v1-deception không sử dụng metadata như rating hay tên khách sạn làm đầu vào, nhánh Transformer và LLM áp dụng hai phương thức học chuyển giao chính: Full Fine-tuning và tinh chỉnh hiệu quả tham số (PEFT), tổng hợp ở Bảng 2.1.

Học chuyển giao tinh chỉnh toàn phần cập nhật toàn bộ trọng số tiền huấn luyện. Tại Tầng 1, nhánh nghiên cứu triển khai DeBERTa-v3-base [2] với hàm mục tiêu Cross-Entropy chuẩn và biến thể CoCoDet CSM-Loss kế thừa từ CoCoNUTS [4] nhằm giữ tỷ lệ tố oan lệch miền không quá 1%, kèm DistilBERT [3] (~66 triệu tham số) làm bản chưng cất nhẹ chạy CPU. Tại Tầng 2, tinh chỉnh toàn phần gồm DeBERTa-v3-base theo Geetha và cộng sự [10] cùng kiến trúc lai RoBERTa-base kết hợp Enhanced LSTM theo Mohawesh và cộng sự [8] (128,33 triệu tham số).

Học chuyển giao PEFT giải quyết bài toán thích nghi LLM dưới giới hạn bộ nhớ GPU. Mô hình Qwen2.5-3B-Instruct (3,12 tỷ tham số) được LoRA 4-bit NF4 và thích nghi bằng rsLoRA [13], [14], chỉ huấn luyện 29,94 triệu tham số (0,96%). Cấu hình này là mốc cơ sở M0 của Tầng 2, làm nền phát triển chuỗi Hướng 2 (M1, M2, M2_cal).

*Bảng 2.1. Phân loại phương thức học của các kiến trúc Transformer và LLM áp dụng*

| Phương thức học                                       | Kiến trúc đại diện                                         | Tầng và vai trò                                           | Đặc trưng đầu vào                                             |
| --------------------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------- |
| Tinh chỉnh toàn phần (Transformer Encoder)             | DeBERTa-v3-base (CE, CSM-Loss), DistilBERT; DeBERTa-v3-base     | Tầng 1 (chủ lực Transformer); Tầng 2 (đối chứng SOTA) | 512 tokens                                                          |
| Tinh chỉnh toàn phần (Transformer Lai)                 | RoBERTa-base + Enhanced LSTM                                    | Tầng 2 (đối chứng kiến trúc lai tuần tự)             | 512 tokens                                                          |
| Tinh chỉnh hiệu quả tham số PEFT (4-bit NF4 + rsLoRA) | Qwen2.5-3B-Instruct + rsLoRA (M0 và Hướng 2: M1, M2, M2_cal) | Tầng 2 (mốc LLM cơ sở và hệ thống SYS-05)             | Token lời nhắc thuần văn bản (kèm 12 tín hiệu Ott ở M1/M2) |

## 2.2. Nguyên lý, ưu nhược điểm và độ phức tạp các kiến trúc Transformer và LLM

Bảng 2.2 đối chiếu bốn nhóm kiến trúc Transformer và LLM theo năm tiêu chí: loại mô hình, ý tưởng cốt lõi, độ phức tạp và tham số, ưu điểm và nhược điểm.

Nhóm thứ nhất gồm DeBERTa-v3-base [2] (184,42 triệu tham số) và DistilBERT [3] (~66 triệu tham số). DeBERTa-v3 tách riêng biểu diễn nội dung và vị trí tương đối qua cơ chế chú ý tách rời (Disentangled Attention), kết hợp tiền huấn luyện ELECTRA giúp nắm bắt quan hệ ngữ nghĩa tầm xa với độ phức tạp O(L^2 * d), còn DistilBERT giữ năng lực cốt lõi để suy luận nhanh trên CPU.

Nhóm thứ hai là DeBERTa-v3-base + CoCoDet CSM-Loss ở Tầng 1, kế thừa khung CoCoNUTS [4]. Do dữ liệu Tầng 1 không có nhãn phong cách đa nguồn LLM, mô hình giữ nguyên lõi Cost-Sensitive Margin Loss trên bộ phân loại cosine (Mean Pooling, lớp chiếu Tanh + LayerNorm, chuẩn hóa L2) theo công thức (2.1):

[EQ:(2.1)] L_CSM = -ln( exp(s * (cos(theta_y) - m_y)) / (exp(s * (cos(theta_y) - m_y)) + Σ_{j != y} exp(s * cos(theta_j))) )

Trong công thức (2.1), L_CSM là hàm mất mát biên nhạy chi phí; s = 30,0 là hệ số phóng đại logit; theta_y và theta_j là góc giữa vectơ đặc trưng chuẩn hóa L2 với trọng số lớp đích y và lớp khác j; m_y là biên cosine bất đối xứng với m_Nguoi = m_base + m_cost = 0,25 + 0,20 = 0,45 lớn hơn m_AI = 0,25 nhằm siết chặt tỷ lệ tố oan đánh giá người thành AI.

Nhóm thứ ba là RoBERTa-base + Enhanced LSTM [8] (128,33 triệu tham số, độ phức tạp O(L^2 * d + L * h^2)) ở Tầng 2, nối đầu ra RoBERTa qua hai tầng BiLSTM và Masked Attention Pooling với tốc độ học phân biệt, bắt tốt diễn ngôn dài nhưng dễ quá khớp thực thể nếu chia tập ngẫu nhiên. Nhóm thứ tư là Qwen2.5-3B-Instruct lượng tử 4-bit NF4 + rsLoRA [13], [14] (O(L^2 * d_llm), cập nhật 29,94M / 3,12B = 0,96%), khắc phục thiên lệch tin thật của LLM zero-shot [11], [12].

*Bảng 2.2. So sánh khung năm tiêu chí bốn nhóm kiến trúc Transformer và LLM*

| Kiến trúc                        | Loại mô hình                  | Ý tưởng cốt lõi                                                           | Độ phức tạp và tham số           | Ưu điểm chính                             | Nhược điểm chính                        |
| ---------------------------------- | -------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------- | --------------------------------------------- | -------------------------------------------- |
| DeBERTa-v3-base (và DistilBERT)   | Transformer Encoder              | Chú ý tách rời nội dung - vị trí, ELECTRA (DistilBERT chưng cất nhẹ) | O(L^2 * d), 184,42M (DistilBERT ~66M)  | Chính xác cao; DistilBERT nhẹ cho CPU      | DeBERTa tốn GPU khi chạy 5-fold            |
| DeBERTa-v3-base + CoCoDet CSM-Loss | Encoder + Bộ phân loại Cosine | Mean Pooling, chuẩn hóa L2, biên cosine m_Nguoi = 0,45 > m_AI = 0,25        | O(L^2 * d), 184,42M + đầu chiếu     | Tập trung nội dung, siết FPR Tầng 1       | Hệ số s = 30 làm xác suất sắc          |
| RoBERTa-base + Enhanced LSTM       | Transformer Lai                  | Kết nối RoBERTa qua 2 tầng BiLSTM và Masked Attention Pooling              | O(L^2 * d + L * h^2), 128,33M          | Bắt cấu trúc tuần tự đánh giá dài    | Dễ quá khớp nếu không tách khách sạn |
| Qwen2.5-3B + rsLoRA 4-bit NF4      | LLM Decoder-only + PEFT          | Lượng tử NF4 4-bit + rsLoRA (r = 16, alpha = 8) trên mọi tầng linear     | O(L^2 * d_llm), 29,94M / 3,12B (0,96%) | Khắc phục truth-bias, dễ ghép nhánh phụ | Cần VRAM GPU và hiệu chuẩn xác suất    |

## 2.3. Cơ sở lý thuyết kiến trúc nâng cao Hướng 2

Ở Tầng 2 thuần văn bản, kiến trúc nâng cao Hướng 2 phát triển qua bốn nấc: M0 (Qwen2.5-3B-Instruct + rsLoRA + Cross-Entropy), M1 (thêm nhánh hợp nhất có cổng 12 đặc trưng Ott), M2 (thay bằng Asymmetric Focal Loss) và M2_cal (hiệu chuẩn nhiệt độ OOF 5-fold và tối ưu ngưỡng, chốt làm hệ thống chính thức SYS-05).

Thứ nhất, kỹ thuật rsLoRA [14] ổn định biên độ cập nhật gradient khi tăng hạng r bằng hệ số alpha / sqrt(r) theo công thức (2.2):

[EQ:(2.2)] W = W_0 + (alpha / sqrt(r)) * B * A

Trong đó W là ma trận trọng số sau thích nghi; W_0 là trọng số gốc đóng băng lượng tử NF4 4-bit; A và B là hai ma trận chiếu bậc thấp hạng r = 16; alpha = 8 là hệ số tỷ lệ (dropout = 0,05); mẫu số sqrt(r) ngăn suy giảm gradient.

Thứ hai, cơ chế hợp nhất có cổng theo từng chiều kết hợp biểu diễn ngữ nghĩa LLM với 12 đặc trưng tâm lý-ngôn ngữ thuần văn bản bất biến theo miền kế thừa Ott và cộng sự [1] (đại từ ngôi 1 số ít, từ mô tả không gian, ngữ cảnh ngoài lề, từ tột bậc, chi tiết chữ số, ngôi 1 số nhiều, ngôi 3, từ nối tương phản, tỷ lệ từ vựng đa dạng TTR, log độ dài câu trung bình, dấu cảm thán/hỏi, tỷ lệ từ viết hoa) theo công thức (2.3):

[EQ:(2.3)] g = sigma(W_g * [h_sem; h_psy] + b_g);   h_fused = LayerNorm(g ⊙ h_sem + (1 - g) ⊙ h_psy)

Trong công thức (2.3), h_sem (512 chiều) chiếu từ trạng thái ẩn 2.048 chiều của LLM; h_psy (512 chiều) chiếu từ 12 đặc trưng tâm lý-ngôn ngữ qua chuỗi 12 -> 128 -> 512 (StandardScaler chỉ khớp trên tập huấn luyện); [h_sem; h_psy] là phép nối hai vectơ đặc trưng; W_g, b_g là tham số tầng cổng; sigma là hàm sigmoid; g thuộc (0, 1)^512 là vectơ cổng trọng số; ⊙ là phép nhân từng phần tử; h_fused là vectơ hợp nhất 512 chiều sau LayerNorm. Toàn bộ đầu phân loại hợp nhất có 1.645.954 tham số (so với 4.096 của M0), giúp giảm quá khớp tên khách sạn.

Thứ ba, Asymmetric Focal Loss mở rộng từ Lin và cộng sự [15] phạt nặng hơn sai lầm tố oan khách thật theo công thức (2.4):

[EQ:(2.4)] L_AF(p_t, y) = -alpha_y * (1 - p_t)^gamma * ln(p_t)

Trong đó p_t là xác suất dự đoán cho nhãn đúng y; gamma = 1,5 tập trung mẫu khó ở biên; alpha_y bất đối xứng với alpha_That = 0,60 > alpha_Gia = 0,40.

Thứ tư, hiệu chuẩn nhiệt độ trên dự đoán 5-fold ngoài phân đoạn (OOF) theo Guo và cộng sự [16] khôi phục xác suất theo công thức (2.5):

[EQ:(2.5)] p_cal = sigma(z / T*)

Trong đó z là logit trước kích hoạt; T* > 0 tối ưu theo Negative Log-Likelihood trên tập OOF; sigma là hàm sigmoid; p_cal là xác suất đã hiệu chuẩn dùng quét ngưỡng tau_2* giữ tỷ lệ tố oan không quá 10% (đạt T* = 0,7696, tau_2* = 0,550 trên v1-opspam; T* = 0,7517, tau_2* = 0,605 trên v1-deception).

## 2.4. Khảo sát công trình liên quan và khoảng trống kỹ thuật

Các công trình nhánh Transformer, LLM và nền tảng tâm lý-ngôn ngữ được đối chiếu trong Bảng 2.3.

Ở nhánh Transformer, Kennedy và cộng sự (2019) [5] tinh chỉnh BERT trên OpSpam đạt Acc 90,5% (Bootstrap) và 89,1% (5-fold); Barsever và cộng sự (2020) [6] dùng BERT-BiLSTM-Attention đạt 93,6%; Catelli và cộng sự (2022) [7] đạt Acc 93,75% (F1 = 93,98%) trên DOSC. Mohawesh và cộng sự (2024) [8] dùng RoBERTa + Enhanced LSTM đạt Acc 96,03% (OpSpam) và 93,15% (Deception) nhưng chia ngẫu nhiên 80/20 làm lộ tên khách sạn. Shahariar và cộng sự (2024) [9] đạt Weighted F1 = 0,9843 trên BFRD; Geetha và cộng sự (2025) [10] tối ưu DeBERTa đạt Acc 91,0% (F1 = 90,0%); còn Chen và cộng sự (2026) [4] đề xuất CoCoNUTS giảm lệ thuộc phong cách cho văn bản AI.

Ở nhánh LLM, Markowitz và Hancock (2024) [11] ghi nhận prompt trung tính zero-shot chỉ đạt Acc tổng thể 51,42%, thiên lệch tin thật 99,36% và Acc lớp giả 1,05%. Ngược lại, Miah và cộng sự (2025) [12] chứng minh tinh chỉnh LLaMA-3.1 đạt F1 = 92,24% (Acc 92,25%, vượt GPT-4o few-shot 74,50% và LLaMA-3.1 few-shot 62,93%), còn Papantoniou và cộng sự (2025) [13] chuẩn hóa rsLoRA (r = 16, alpha = 8, dropout = 0,05) trên văn bản lừa dối đa văn hóa.

*Bảng 2.3. Đối chiếu các công trình liên quan nhánh Transformer và LLM với phần nghiên cứu đề xuất*

| Công trình                          | Bài toán và dữ liệu                        | Kiến trúc chính                       | Kết quả công bố                           | Hạn chế kỹ thuật                            | Kế thừa và khắc phục                 |
| ------------------------------------- | ----------------------------------------------- | ---------------------------------------- | --------------------------------------------- | ----------------------------------------------- | ----------------------------------------- |
| Kennedy và cộng sự (2019) [5]      | Đánh giá giả (OpSpam)                       | BERT fine-tuning                         | Acc 90,5% (Bootstrap), 89,1% (5-fold)         | Dễ quá khớp thực thể                       | Giữ tách fold, thêm tín hiệu Ott     |
| Catelli và cộng sự (2022) [7]      | DOSC/Ott (1.600), YelpNYC (23.832)              | BERT cased                               | Acc 93,75%, F1 93,98%                         | Thiếu kiểm chứng chéo lĩnh vực            | Kiểm chứng chéo v1-deception, OOF      |
| Mohawesh và cộng sự (2024) [8]     | OpSpam, Deception                               | RoBERTa + Enhanced LSTM                  | OpSpam Acc 96,03%, F1 95,36%                  | Chia 80/20 lộ tên khách sạn                 | Khóa chia trọn khách sạn 12/4/4       |
| Markowitz và Hancock (2024) [11]     | Lừa dối bằng LLM                             | LLM zero-shot (trung tính)              | Acc 51,42%, truth-bias 99,36%, giả 1,05%     | Thiên lệch tin thật nghiêm trọng           | Chuyển sang tinh chỉnh rsLoRA 4-bit     |
| Geetha và cộng sự (2025) [10]      | OpSpam, Amazon                                  | DeBERTa tối ưu siêu tham số          | OpSpam Acc 91,0%, F1 90,0%                    | Thiếu kiểm soát tố oan và đa seed         | Chuẩn hóa DeBERTa-v3 qua 5 seed         |
| Miah và cộng sự (2025) [12]        | Lừa dối đa nguồn                            | LLaMA-3.1 vs GPT-4o few-shot             | OpSpam Acc 92,25%, F1 92,24%                  | Chưa có cổng tâm lý, loss bất đối xứng | Dùng Qwen2.5-3B + Gated Fusion + AF Loss |
| Papantoniou và cộng sự (2025) [13] | Lừa dối đa văn hóa                         | LLM tinh chỉnh rsLoRA                   | Chuẩn hóa r = 16, alpha = 8, dropout = 0,05 | Chưa hiệu chuẩn OOF và ngưỡng FPR         | Kế thừa rsLoRA, thêm bước M2_cal     |
| Chen và cộng sự (2026) [4]         | Đánh giá học thuật AI                      | CoCoNUTS với CSM-Loss                   | Giảm lệ thuộc phong cách bề mặt         | Thiết kế cho nhãn đa nguồn                 | Lược 3 loss phụ, giữ CSM-Loss Tầng 1 |
| Nhánh Transformer/LLM và Hướng 2  | Tầng 1 (S2), Tầng 2 (v1-opspam, v1-deception) | DeBERTa-v3 CSM-Loss; Qwen2.5-3B (SYS-05) | M0->M1->M2->M2_cal, khóa FPR <= 10%          | Tốn GPU khi tinh chỉnh 5-fold                 | Thuần văn bản, 12 Ott, AF Loss, OOF T* |

Từ đối chiếu trên, phần nghiên cứu của nhánh giải quyết bốn khoảng trống kỹ thuật:

1. **Rò rỉ thực thể ở Transformer Tầng 2:** Khóa chia tách trọn khách sạn 12/4/4 trên OpSpam và đo độc lập trên v1-deception thay cho chia ngẫu nhiên 80/20 [8].
2. **Thiên lệch tin thật của LLM và thiếu tín hiệu tâm lý-ngôn ngữ:** Thay zero-shot [11] bằng Qwen2.5-3B rsLoRA 4-bit [14] kết hợp hợp nhất có cổng 12 đặc trưng Ott [1].
3. **Thiếu kiểm soát bất đối xứng và hiệu chuẩn xác suất:** Áp dụng biên cosine bất đối xứng CSM-Loss [4] ở Tầng 1 và Asymmetric Focal Loss [15] kèm hiệu chuẩn nhiệt độ OOF [16] ở Tầng 2.
4. **Thiếu đối chứng chuẩn hóa:** Đặt toàn bộ kiến trúc Transformer/LLM qua cùng quy trình tiền xử lý thuần văn bản và năm hạt giống ngẫu nhiên.

## Tài liệu tham khảo (Phần nhánh Transformer, LLM và Hướng 2 - Kiệt ghép vào REF_TaiLieuThamKhao.md và đánh lại số toàn báo cáo)

[1] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in *Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT)*, Portland, OR, USA, 2011, pp. 309-319.

[2] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023, doi: 10.48550/arXiv.2111.09543.

[3] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," *arXiv preprint arXiv:1910.01108*, 2019, doi: 10.48550/arXiv.1910.01108.

[4] Y. Chen, J. Chen, G. Mo, X. Chen, B. He, X. Han, and L. Sun, "CoCoNUTS: Concentrating on content while neglecting uninformative textual styles for AI-generated peer review detection," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2026, doi: 10.18653/v1/2026.acl-long.1240.

[5] S. Kennedy, N. Walsh, K. Sloka, A. McCarren, and J. Foster, "Fact or factitious? Contextualized opinion spam detection," in *Proc. 57th Annu. Meeting Assoc. Comput. Linguistics: Student Res. Workshop*, 2019, pp. 344-350, doi: 10.18653/v1/P19-2048.

[6] D. Barsever, S. Singh, and E. Neftci, "Building a better lie detector with BERT: The difference between truth and lies," in *Proc. Int. Joint Conf. Neural Netw. (IJCNN)*, 2020, doi: 10.1109/IJCNN48605.2020.9206937.

[7] R. Catelli, H. Fujita, G. De Pietro, and M. Esposito, "Deceptive reviews and sentiment polarity: Effective link by exploiting BERT," *Expert Syst. Appl.*, vol. 209, Art. no. 118290, 2022, doi: 10.1016/j.eswa.2022.118290.

[8] R. Mohawesh et al., "Fake review detection using transformer-based enhanced LSTM and RoBERTa," *Int. J. Cogn. Comput. Eng.*, vol. 5, pp. 250-258, 2024.

[9] G. M. Shahariar et al., "Bengali fake reviews: A benchmark dataset and detection system," *Neurocomputing*, 2024.

[10] R. Geetha et al., "High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm," *Sci. Rep.*, vol. 15, 2025.

[11] D. M. Markowitz and J. T. Hancock, "Generative AI are more truth-biased than humans: A replication and extension of core truth-default theory principles," *J. Lang. Soc. Psychol.*, vol. 43, no. 2, pp. 261-267, 2024, doi: 10.1177/0261927X231220404.

[12] M. S. U. Miah, M. M. Anika, W. Shi, and R. Huang, "Hidden in plain sight: Evaluation of the deception detection capabilities of LLMs in multimodal settings," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2025.

[13] K. Papantoniou, P. Papadakos, and D. Plexousakis, "Evaluating LLMs on deceptive text across cultures," in *Proc. Recent Adv. Natural Lang. Process. (RANLP)*, 2025.

[14] D. Kalajdzievski, "A rank stabilization scaling factor for fine-tuning with LoRA," *arXiv preprint arXiv:2312.03732*, 2023.

[15] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2980-2988.

[16] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321-1330.
