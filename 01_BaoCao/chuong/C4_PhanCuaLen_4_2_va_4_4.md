<!-- Nháp phần của Lên trong Chương 4: mục 4.2.1 (gom cụm và ngoại lai, task 29) và phần kết quả sàng lọc Hướng 1 của mục 4.4 (task 31). Người ghép C4_PhuongPhapDeXuat.md dán từng mục vào đúng vị trí; Kiệt viết 4.2.2 (làm giàu D0-D3) và phần lý do chọn ứng viên, cơ chế của Hướng 1; Lâm, Khánh, Hải viết 4.4.2 (Hướng 2). Đánh lại số bảng/hình theo thứ tự xuất hiện trong chương, ghép trích dẫn cuối tệp vào REF_TaiLieuThamKhao.md (bỏ trùng với Chương 2 và Chương 3) rồi xóa tệp này. Số liệu lấy từ 06_Results/b5_phan_tich_lam_giau/, 06_Results/h1_nang_cao/thu_nhanh/ và 06_Results/PRE_REGISTRATION.md mục 3, 4. -->

## 4.2. Khai phá không nhãn và làm giàu Bước 5

### 4.2.1. Gom cụm và phát hiện ngoại lai

Phần này kiểm tra dữ liệu có tự chia thành nhóm có ý nghĩa nghiệp vụ hay không, đánh giá "lạ" có đáng đưa vào hàng đợi kiểm tra hay không, và tạo đầu vào cho E_Nhóm ở mục 4.2.2.

**Thiết lập.** Mô hình được fit riêng trên ba phạm vi khớp kiến trúc hai tầng: S2 cho Tầng 1 (28.259 dòng train), OpSpam (959) và Deception (1.701) cho Tầng 2. Đầu vào chỉ là văn bản, mã hóa bằng TF-IDF (1-gram và 2-gram), giảm còn 128 chiều bằng TruncatedSVD và chuẩn hóa L2, fit trên train; embedding all-MiniLM-L6-v2 [9] dùng để đối chứng. Nhãn, khách sạn, cực tính, lĩnh vực và danh mục chỉ dùng để đánh giá bên ngoài. Nhóm so sánh bốn thuật toán gom cụm thuộc bốn họ: KMeans [1], GMM [2], Agglomerative Ward [3] và HDBSCAN [4]; và bốn cách tìm ngoại lai: IsolationForest [5], LOF chế độ novelty [6], khoảng cách tới tâm KMeans và luật IQR [7] trên log độ dài. Nguyên lý từng thuật toán theo khung 5 tiêu chí đã trình bày ở Chương 2.

Số cụm k được chọn theo luật ghi trước: trong khoảng 4 đến 10, giữ k có ARI ổn định (KMeans trên 80% dữ liệu, 5 seed) từ 0,9 trở lên rồi lấy Silhouette lớn nhất; nếu không có, lấy k ổn định nhất. Không phạm vi nào đạt ngưỡng nên cả ba dùng luật dự phòng (k = 9, 4, 4); cấu trúc ổn định thật chỉ có ở k = 2, là các lát cắt thô như tích cực với tiêu cực. Kết quả được đánh giá theo bốn góc: nội bộ (Silhouette, Davies-Bouldin, Calinski-Harabasz), bên ngoài (Purity, Entropy, ARI, NMI), trực quan (PCA 2 chiều, hồ sơ cụm) và nghiệp vụ (tỷ lệ Giả hoặc AI theo cụm, khả năng của điểm ngoại lai OOF trong việc bắt lớp cần tìm hoặc dòng bị cleanlab nghi sai nhãn ở mục 3.3).

*Bảng 4.1. Kết quả gom cụm và ngoại lai trên ba phạm vi (train, seed 317)*

| Chỉ số | Tầng 1 S2 | Tầng 2 OpSpam | Tầng 2 Deception |
|---|---:|---:|---:|
| Silhouette KMeans (TF-IDF+SVD / MiniLM) | 0,045 / 0,086 | 0,021 / 0,115 | 0,064 / 0,194 |
| HDBSCAN: số cụm, tỷ lệ nhiễu | 3 cụm, 68% | 0 cụm, 100% | 2 cụm, 35% |
| ARI của cụm KMeans so với nhãn | 0,054 | 0,008 | 0,001 |
| ARI cao nhất so với biến chủ đề | danh mục 0,423 | cực tính 0,458 | lĩnh vực 0,947 |
| AUC ngoại lai tốt nhất theo nhãn | 0,587 | 0,524 | 0,591 |
| AUC ngoại lai tốt nhất theo dòng nghi sai nhãn | 0,679 | 0,572 | 0,587 |

**Nhận định.** Thứ nhất, cụm văn bản phản ánh chủ đề chứ không phản ánh nhãn: ARI so với nhãn không vượt 0,054, trong khi cụm trùng rõ với danh mục, cực tính và lĩnh vực. Silhouette đều dưới 0,2, đúng đặc điểm văn bản chiều cao, và HDBSCAN không tìm được cụm nào trên OpSpam. Hình 4.1 cho thấy bốn cụm KMeans tách thành vùng rõ còn nhãn Thật và Giả trộn đều. Thứ hai, hồ sơ cụm vẫn mang tín hiệu nghiệp vụ: trên OpSpam, cụm ngôi thứ nhất số ít ("my", "me") có 62% là Giả so với nền 50%, khớp tín hiệu của Ott [8]; trên S2, cụm khuôn câu "the only problem is" có 95% là văn bản AI. Thứ ba, điểm ngoại lai không đoán được nhãn (AUC 0,42 đến 0,59) nhưng bắt dòng nghi sai nhãn tốt hơn ngẫu nhiên: 1% dòng xa tâm nhất trên S2 có tỷ lệ nghi sai gấp 4,4 lần nền. Vì vậy điểm ngoại lai hợp để xếp hàng đợi kiểm tra nhãn, không dùng để chặn đánh giá.

![Hình 4.1. PCA 2 chiều của biểu diễn TF-IDF+SVD trên train OpSpam: cụm KMeans k = 4, kết quả HDBSCAN (toàn bộ là nhiễu) và nhãn thật chỉ dùng để đối chiếu](../../06_Results/b5_phan_tich_lam_giau/v1_opspam/tang2/pca_2d.png)

**Bàn giao.** Id cụm, khoảng cách tâm, xác suất GMM và điểm ngoại lai được tính OOF trên train (fit 4 fold, gán fold còn lại, căn id cụm bằng thuật toán Hungarian [10]); val dùng mô hình toàn train; test chỉ được chấm một lần ở bước cuối. Vì id cụm KMeans trên OpSpam chỉ trùng 47% qua các fold, nhóm khuyến nghị E_Nhóm dùng đặc trưng liên tục thay cho id cụm.

### 4.2.2. Làm giàu Bước 5 (D0 đến D3)

*(Kiệt viết: E_Nhóm, E_HQ, bốn ngữ cảnh D0 đến D3 và luật kết luận có ích.)*

## 4.4. Nghiên cứu Nâng cao: đóng Hướng 1 có bằng chứng và kích hoạt Hướng 2

### 4.4.1. Sàng lọc Hướng 1 qua bốn cổng G1 đến G4

*(Kiệt viết đoạn mở: vì sao chọn năm ứng viên U1 đến U5 và giả thuyết cơ chế đăng ký trước.)*

Năm ứng viên thuần văn bản được chốt trước khi chạy: U1 E_Nhóm (mục 4.2.1), U2 E_HQ (cực tính dự đoán OOF), U3 E_LM_Style (hạng token GLTR [11] và perplexity GPT-2), U4 E_Sem_Style (độ tương đồng MiniLM và tín hiệu tâm lý ngôn ngữ) và U5 tăng cường dọc trên train OpSpam bằng EDA [12] hoặc dịch ngược qua MarianMT [13]. Ngưỡng bốn cổng đã nêu ở Chương 2: G1 chặn khi probe chỉ dùng đặc trưng mới đoán nhãn, thực thể hoặc lĩnh vực với AUC từ 0,90; G2 yêu cầu bản sinh lật nhãn dưới 5% và p_AI không tăng quá 0,05; G3 yêu cầu Δ Macro-F1 có CI95 không chứa 0; G4 yêu cầu PSI dưới 0,10. Ứng viên còn phải thắng đối chứng xáo trộn (làm giàu ngang) hoặc nhân bản (làm giàu dọc). Mỗi ứng viên được so với Raw (một cột điểm TF-IDF + hồi quy logistic tính OOF) trên cùng LightGBM [14], seed 317, chấm trên val; CI95 dùng bootstrap ghép cặp phân tầng, B = 2000.

*Bảng 4.2. Kết quả sàng lọc năm ứng viên Hướng 1 qua bốn cổng và đối chứng (val, seed 317)*

| Ứng viên | Tầng, bộ dữ liệu | G1 (AUC) | G4 (PSI) | Δ Macro-F1 [CI95] | Δ đối chứng | Kết luận |
|---|---|---:|---:|---|---:|---|
| U1 E_Nhóm | T1, S2 | 0,653 | 0,013 | +0,0061 [+0,0015; +0,0108] | −0,0013 | Qua cổng, lợi đến từ 2 cột độ dài |
| U3 E_LM_Style | T1, S2 | **0,9375** | 0,002 | +0,0279 [+0,0223; +0,0337] | −0,0007 | Bị G1 chặn |
| U1 E_Nhóm | T2, OpSpam | 0,633 | **5,51** | +0,0032 [−0,0313; +0,0376] | +0,0091 | Trượt G3, G4 |
| U2 E_HQ | T2, OpSpam | 0,485 | 0,077 | −0,0095 [−0,0408; +0,0217] | −0,0003 | Trượt G3 |
| U4 E_Sem_Style | T2, OpSpam | 0,510 | 0,086 | −0,0095 [−0,0385; +0,0219] | +0,0126 | Trượt G3 |
| U5 EDA | T2, OpSpam | 0,545 | | +0,0095 [−0,0094; +0,0317] | +0,0188 | Qua G2, trượt G3, thua nhân bản |
| U5 dịch ngược | T2, OpSpam | 0,540 | | +0,0126 [−0,0063; +0,0345] | +0,0126 | Trượt G2 (lật nhãn 6,0%) |
| U1 E_Nhóm | T2, Deception | **0,9875** | **6,37** | +0,0082 [−0,0209; +0,0359] | +0,0038 | Bị G1 chặn, trượt G4 |
| U2 E_HQ | T2, Deception | 0,854 | 0,064 | +0,0048 [−0,0241; +0,0337] | +0,0115 | Trượt G3 |
| U4 E_Sem_Style | T2, Deception | 0,717 | 0,050 | +0,0044 [−0,0214; +0,0305] | −0,0072 | Trượt G3 |

Macro-F1 của Raw trên val là 0,9323 (S2), 0,8274 (OpSpam) và 0,7739 (Deception). Giá trị in đậm vi phạm ngưỡng; đối chứng là xáo trộn với U1 đến U4 và nhân bản với U5.

**Đọc kết quả.** Mỗi cổng chặn được ít nhất một trường hợp cụ thể. G1 chặn U3 dù U3 có Δ lớn nhất: chỉ riêng đặc trưng mới đã đoán nhãn AI với AUC 0,9375, vì phần AI của S2 do chính GPT-2 sinh nên U3 là bộ phát hiện gắn với đúng mô hình sinh dữ liệu; G1 cũng chặn U1 trên Deception do cụm trùng lĩnh vực (khớp ARI 0,947 ở Bảng 4.1). G4 loại cột tỷ lệ Giả theo cụm (PSI 5,51 và 6,37) vì trên train giá trị lấy từ 5 mô hình fold còn val chỉ từ mô hình toàn train. G2 loại dịch ngược vì lật nhãn 6,0%. Ở Tầng 2, mọi Δ có CI95 chứa 0 và đối chứng xáo trộn dao động cùng cỡ; EDA còn thua việc chép nguyên văn. Ứng viên duy nhất qua mọi cổng là U1 ở Tầng 1, nhưng bỏ hai cột độ dài thì Δ chỉ còn +0,0008 [−0,0031; +0,0050], tức phần lợi đến từ thông tin độ dài mà TF-IDF chuẩn hóa L2 làm mất, và U1 vốn là E_Nhóm của Bước 5 chứ không phải phương pháp mới.

**Quyết định.** Ngày 08/12/2026, trước khi chạy D0 đến D3 và Hướng 2, nhóm ghi vào `PRE_REGISTRATION.md`: đóng Hướng 1 và không chạy G3 chính thức 5 seed; dùng 6 cột liên tục sạch (bỏ tỷ lệ Giả theo cụm) cho E_Nhóm ở mục 4.2.2; chuyển trụ cột Nâng cao sang Hướng 2 ở mục 4.4.2. Kết quả U5 được giữ làm bằng chứng tăng cường dữ liệu cho phần Cơ bản. Giới hạn của sàng lọc là chỉ dùng 1 seed trên val Tầng 2 nhỏ (319 và 566 dòng).

### 4.4.2. Kích hoạt Hướng 2

*(Lâm, Khánh, Hải viết: M1, M2, M2_cal trên Qwen2.5-3B.)*

## Tài liệu tham khảo của mục 4.2.1 và 4.4.1 (ghép vào `REF_TaiLieuThamKhao.md`, bỏ trùng với Chương 2 và Chương 3, đánh lại số [1] đến [14] rồi xóa mục này)

[1] S. P. Lloyd, "Least squares quantization in PCM," IEEE Trans. Inf. Theory, vol. 28, no. 2, pp. 129-137, 1982, doi: 10.1109/TIT.1982.1056489.

[2] A. P. Dempster, N. M. Laird, and D. B. Rubin, "Maximum likelihood from incomplete data via the EM algorithm," J. Roy. Statist. Soc. Ser. B, vol. 39, no. 1, pp. 1-38, 1977.

[3] J. H. Ward, "Hierarchical grouping to optimize an objective function," J. Amer. Statist. Assoc., vol. 58, no. 301, pp. 236-244, 1963, doi: 10.1080/01621459.1963.10500845.

[4] R. J. G. B. Campello, D. Moulavi, and J. Sander, "Density-based clustering based on hierarchical density estimates," in Proc. Pacific-Asia Conf. Knowl. Discovery Data Mining (PAKDD), Gold Coast, QLD, Australia, 2013, pp. 160-172, doi: 10.1007/978-3-642-37456-2_14.

[5] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in Proc. 8th IEEE Int. Conf. Data Mining (ICDM), Pisa, Italy, 2008, pp. 413-422, doi: 10.1109/ICDM.2008.17.

[6] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, "LOF: Identifying density-based local outliers," in Proc. ACM SIGMOD Int. Conf. Manage. Data, Dallas, TX, USA, 2000, pp. 93-104, doi: 10.1145/342009.335388.

[7] J. W. Tukey, Exploratory Data Analysis. Reading, MA, USA: Addison-Wesley, 1977.

[8] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[9] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in Proc. Conf. Empirical Methods Natural Lang. Process. and 9th Int. Joint Conf. Natural Lang. Process. (EMNLP-IJCNLP), Hong Kong, China, 2019, pp. 3982-3992, doi: 10.18653/v1/D19-1410.

[10] H. W. Kuhn, "The Hungarian method for the assignment problem," Naval Res. Logist. Quart., vol. 2, no. 1-2, pp. 83-97, 1955, doi: 10.1002/nav.3800020109.

[11] S. Gehrmann, H. Strobelt, and A. M. Rush, "GLTR: Statistical detection and visualization of generated text," in Proc. 57th Annu. Meeting Assoc. Comput. Linguistics: Syst. Demonstrations, Florence, Italy, 2019, pp. 111-116, doi: 10.18653/v1/P19-3019.

[12] J. Wei and K. Zou, "EDA: Easy data augmentation techniques for boosting performance on text classification tasks," in Proc. Conf. Empirical Methods Natural Lang. Process. and 9th Int. Joint Conf. Natural Lang. Process. (EMNLP-IJCNLP), Hong Kong, China, 2019, pp. 6382-6388, doi: 10.18653/v1/D19-1670.

[13] M. Junczys-Dowmunt et al., "Marian: Fast neural machine translation in C++," in Proc. ACL 2018, Syst. Demonstrations, Melbourne, VIC, Australia, 2018, pp. 116-121, doi: 10.18653/v1/P18-4020.

[14] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Proc. Adv. Neural Inf. Process. Syst. (NIPS), vol. 30, 2017, pp. 3146-3154.
