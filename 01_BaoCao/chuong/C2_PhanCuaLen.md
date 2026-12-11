<!-- Nháp phần của Lên trong Chương 2 (task 44 do Kiệt tổng hợp). Gồm: một tiểu mục cho 2.1 (chất lượng dữ liệu sáu khía cạnh và AccTEMPO), một tiểu mục cho 2.2 (gom cụm và phát hiện ngoại lai, kèm các dòng cho Bảng 2.2 khung 5 tiêu chí) và phần công trình về nguồn dữ liệu cho 2.5 (bốn dòng cho Bảng 2.4). Người ghép C2_CoSoLyThuyet_CongTrinhLienQuan.md dán từng phần vào đúng vị trí, đánh lại số tiểu mục, bảng và công thức (2.a) đến (2.f) theo thứ tự xuất hiện trong chương, ghép trích dẫn cuối tệp vào REF_TaiLieuThamKhao.md (bỏ trùng với Chương 3 và Chương 4) rồi xóa tệp này. Số liệu kết quả của bốn công trình lấy từ bản PDF gốc trong TaiLieu/Paper/. -->

## Phần cho mục 2.1. Khái niệm nền tảng

### 2.1.x. Chất lượng dữ liệu sáu khía cạnh và khung AccTEMPO

Chất lượng dữ liệu (CLDL) được hiểu theo nghĩa "phù hợp để sử dụng": dữ liệu tốt là dữ liệu đáp ứng được mục đích của người dùng nó, không chỉ là dữ liệu không có lỗi [1]. Đề tài đo CLDL theo sáu khía cạnh, ở **mức hạt** là từng đánh giá: mỗi dòng r nhận điểm q_d(r) từ 0 đến 1 cho khía cạnh d, và điểm của bảng là trung bình trên tập R_d các dòng mà quy tắc của khía cạnh đó áp dụng được (công thức 2.a). Cách đo này cho phép tổng hợp lại theo bảng, theo nguồn, theo phiên bản hay theo lô.

[EQ:(2.a)] Q_d = (1 / |R_d|) · Σ_{r ∈ R_d} q_d(r)

- **Completeness (đầy đủ):** tỷ lệ ô bắt buộc có giá trị trên số ô bắt buộc của dòng; cột bắt buộc khác nhau theo nguồn.
- **Uniqueness (duy nhất):** bằng 1 nếu dòng không phải bản trùng chính xác hay gần trùng bị loại và không thuộc nhóm trùng mâu thuẫn nhãn.
- **Validity (hợp lệ):** tỷ lệ điều kiện định dạng và miền giá trị đạt (nhãn thuộc tập cho phép, văn bản không chứa ký tự lạ, độ dài tối thiểu).
- **Consistency (nhất quán):** tỷ lệ điều kiện nhất quán giữa các cột và giữa các nguồn đạt (từ vựng danh mục chung, kiểu người viết khớp nhãn).
- **Accuracy (chính xác):** nhãn phải khớp ánh xạ từ nhãn gốc và không bị nghi sai nhãn. Vì không có nhãn chuẩn thứ hai để đối chiếu, nhãn nghi sai được ước lượng bằng *confident learning* [2]: từ xác suất dự đoán ngoài fold, phương pháp ước lượng ma trận đồng xuất hiện giữa nhãn quan sát và nhãn ẩn, rồi đánh dấu những dòng mà mô hình tự tin thuộc lớp khác với nhãn đang có.
- **Timeliness (kịp thời):** điểm giảm tuyến tính theo tuổi dữ liệu so với độ biến động của hiện tượng, về 0 khi tuổi vượt độ biến động (công thức 3.1 ở Chương 3).

Sáu khía cạnh trên đo bản thân dữ liệu, nhưng không cho biết mô hình học từ dữ liệu đó có lành mạnh hay không. Một mô hình có thể đạt Macro-F1 gần tuyệt đối chỉ nhờ một cột trùng nhãn. Khung **AccTEMPO** của môn học bổ sung góc nhìn này bằng cách chấm cùng lúc hiệu năng và "sức khỏe" của mô hình. Điểm hiệu năng S_perf là trung bình nhân của bốn độ đo đã đưa về khoảng 0 đến 1 (công thức 2.b); điểm sức khỏe S_san+ là trung bình nhân của sáu chỉ số con (công thức 2.c): s_nan (xác suất hợp lệ), s_jsd (phân phối dự đoán gần phân phối nhãn train, đo bằng khoảng cách Jensen-Shannon), s_ent (entropy dự đoán không quá thấp hay quá cao), s_drift (phân phối dự đoán gần phân phối nhãn của tập đánh giá), s_eff (đầy đủ của dữ liệu đầu vào) và s_leak = 1 - AUC của một probe chỉ học trên các cột ngoài nội dung, tức càng thấp khi càng có lối tắt.

[EQ:(2.b)] S_perf = (MacroF1 · BalancedAcc · (MCC + 1)/2 · (κ + 1)/2)^(1/4)

[EQ:(2.c)] S_san+ = (s_nan · s_jsd · s_ent · s_drift · s_eff · s_leak)^(1/6)

Mỗi cấu hình (một mô hình, một pha đọc văn bản) được chấm M3 theo công thức (2.d). M2 là trung bình M3 trên hội đồng mô hình, và M1 là tổng có trọng số của M2 qua bốn pha đọc 25%, 50%, 75% và 100% văn bản với trọng số 0,4; 0,3; 0,2; 0,1 (công thức 2.e), nên một bộ dữ liệu chỉ đạt M1 cao khi mô hình vừa đúng vừa lành mạnh ngay từ các pha đọc ít văn bản. Trên mặt phẳng chẩn đoán với trục hoành S_san+ và trục tung S_perf, ngưỡng (0,75; 0,70) chia bốn góc; góc "hiệu năng cao, sức khỏe thấp" là dấu hiệu của lối tắt. Vì dùng trung bình nhân, chỉ cần một chỉ số con bằng 0 (ví dụ s_leak = 0 khi có cột trùng nhãn) là M3 về 0, và đây chính là tính chất giúp AccTEMPO bắt được lối tắt ở Chương 3.

[EQ:(2.d)] M3 = S_perf^0,6 · S_san+^0,4

[EQ:(2.e)] M1 = 0,4 · M2(P1) + 0,3 · M2(P2) + 0,2 · M2(P3) + 0,1 · M2(P4)

## Phần cho mục 2.2. Phương thức học và thuật toán

### 2.2.x. Gom cụm và phát hiện ngoại lai (học không giám sát)

Gom cụm và phát hiện ngoại lai thuộc nhóm học không giám sát: thuật toán chỉ nhìn đặc trưng, không dùng nhãn. Đề tài dùng bốn thuật toán gom cụm thuộc bốn họ khác nhau để kết luận không phụ thuộc giả định của một họ, và ba thuật toán phát hiện ngoại lai cộng thêm khoảng cách tới tâm KMeans.

- **KMeans** [3] lặp hai bước: gán mỗi điểm vào tâm gần nhất, rồi cập nhật tâm bằng trung bình các điểm của cụm, nhằm cực tiểu tổng bình phương khoảng cách trong cụm (SSE). Trên vector đã chuẩn hóa L2, khoảng cách Euclid tương đương khoảng cách cosine nên KMeans phù hợp với văn bản.
- **GMM** coi dữ liệu là hỗn hợp k phân phối Gauss và ước lượng tham số bằng thuật toán EM [4]; mỗi điểm nhận xác suất thuộc từng cụm thay vì một nhãn cứng.
- **Agglomerative Ward** [5] bắt đầu với mỗi điểm là một cụm, mỗi bước gộp hai cụm làm SSE tăng ít nhất, rồi cắt cây phân cấp tại k cụm.
- **HDBSCAN** [6] dựng cây phân cấp theo mật độ và giữ các cụm bền vững nhất; điểm ở vùng thưa được gán là nhiễu, nên không cần chọn trước k.
- **IsolationForest** [7] dựa trên nhận xét rằng điểm bất thường bị cô lập sau ít lần chia ngẫu nhiên; điểm ngoại lai là độ sâu cô lập trung bình qua nhiều cây, đã chuẩn hóa.
- **LOF** [8] so mật độ tiếp cận cục bộ của một điểm với mật độ của k láng giềng; LOF xấp xỉ 1 là bình thường, lớn hơn 1 là thưa hơn xung quanh. Chế độ novelty cho phép chấm dòng mới mà không đưa dòng đó vào lúc fit.
- **Luật IQR** của Tukey [9] coi giá trị nằm ngoài đoạn [Q1 - 1,5·IQR; Q3 + 1,5·IQR] là ngoại lai; đề tài áp lên log độ dài văn bản.

Chất lượng gom cụm được đánh giá theo hai nhóm độ đo. Độ đo nội bộ không cần nhãn, tiêu biểu là Silhouette [10] (công thức 2.f), trong đó a(i) là khoảng cách trung bình từ điểm i tới các điểm cùng cụm và b(i) là khoảng cách trung bình nhỏ nhất tới một cụm khác; giá trị gần 1 nghĩa là cụm gọn và tách biệt, gần 0 nghĩa là các cụm chồng lấn. Độ đo bên ngoài so cụm với một phân hoạch tham chiếu như nhãn hay lĩnh vực, tiêu biểu là ARI [11], bằng 0 khi trùng khớp ở mức ngẫu nhiên và bằng 1 khi trùng hoàn toàn. Bảng 2.2 tóm tắt các thuật toán theo khung 5 tiêu chí.

[EQ:(2.f)] s(i) = (b(i) - a(i)) / max(a(i), b(i))

*Bảng 2.2 (các dòng gom cụm và ngoại lai). So sánh các thuật toán học không giám sát theo khung 5 tiêu chí*

| Thuật toán | Ra đời | Loại mô hình | Ưu điểm | Nhược điểm | Độ phức tạp |
|---|---|---|---|---|---|
| KMeans | 1957, công bố 1982 [3] | Phân hoạch theo tâm | Nhanh, dễ giải thích, gán trực tiếp dòng mới, cho khoảng cách tới tâm | Phải chọn k; giả định cụm dạng cầu, cỡ gần nhau; nhạy khởi tạo và ngoại lai | O(n·k·d·t) |
| GMM (EM) | 1977 [4] | Mô hình xác suất | Cho xác suất thuộc cụm, cụm dạng elip, chọn k bằng BIC | Chậm hơn KMeans; dễ suy biến ở chiều cao (cần hiệp phương sai chéo) | O(n·k·d·t) với hiệp phương sai chéo |
| Agglomerative Ward | 1963 [5] | Phân cấp, gộp dần | Không cần khởi tạo, tất định, cho cấu trúc lồng nhau | Bộ nhớ O(n²); không gán trực tiếp dòng mới | O(n²) bộ nhớ, O(n² log n) thời gian |
| HDBSCAN | 2013 [6] | Mật độ, phân cấp | Không cần k, cụm hình dạng bất kỳ, tự tách nhiễu | Ở chiều cao dễ dồn phần lớn điểm vào nhiễu; không có hàm dự đoán dòng mới | Xấu nhất O(n²) |
| IsolationForest | 2008 [7] | Ngoại lai, cây ngẫu nhiên | Nhanh, chịu được chiều cao, chấm dòng mới nhanh | Chỉ thấy bất thường toàn cục; cần chọn ngưỡng | O(t·ψ·log ψ) khi fit, ψ là cỡ mẫu con |
| LOF | 2000 [8] | Ngoại lai, mật độ cục bộ | Bắt ngoại lai cục bộ giữa các vùng mật độ khác nhau | Nhạy số láng giềng k; chậm khi dữ liệu lớn | O(n²) nếu tìm láng giềng vét cạn |
| IQR (Tukey) | 1977 [9] | Thống kê đơn biến | Rất đơn giản, giải thích được, ít bị che lấp hơn Z-score | Chỉ xét một biến; "dài hay ngắn bất thường" không đồng nghĩa với "giả" | O(n log n) |

Ký hiệu: n số điểm, k số cụm, d số chiều, t số vòng lặp hoặc số cây.

## Phần cho mục 2.5. Khảo sát công trình liên quan (nhóm công trình về nguồn dữ liệu)

Bốn công trình dưới đây vừa là nguồn của ba bộ dữ liệu đề tài sử dụng, vừa là các mốc so sánh cho hai tầng của bài toán.

- **Ott và cộng sự (2011)** [12] lần đầu tạo bộ dữ liệu chuẩn cho đánh giá giả: 400 đánh giá giả tích cực do người làm thuê trên Amazon Mechanical Turk viết cho 20 khách sạn Chicago, ghép với 400 đánh giá thật từ TripAdvisor. Bộ phân loại SVM trên bigram kết hợp đặc trưng tâm lý ngôn ngữ LIWC đạt độ chính xác 89,8%, trong khi ba người đọc chỉ đạt từ 53,1% đến 61,9%. Phân tích đặc trưng cho thấy đánh giá giả dùng nhiều ngôi thứ nhất số ít và ít chi tiết không gian, đây là các tín hiệu đề tài kiểm lại ở Chương 3.
- **Ott và cộng sự (2013)** [13] mở rộng sang 400 đánh giá giả và 400 đánh giá thật mang cực tính tiêu cực cho cùng 20 khách sạn. Bộ phân loại n-gram đạt 86,0% trên phần tiêu cực khi kiểm định chéo, và mô hình học trên một cực tính giảm rõ khi áp sang cực tính kia (75,1% và 81,4%), cho thấy cực tính là biến phải kiểm soát.
- **Li và cộng sự (2014)** [14] xây bộ Deception gồm ba lĩnh vực (khách sạn, nhà hàng, bác sĩ) và ba nguồn viết (khách hàng thật, người làm thuê và nhân viên trong ngành). Mô hình SVM unigram học trên khách sạn đạt 0,785 khi áp sang nhà hàng nhưng chỉ 0,550 khi áp sang bác sĩ, tức gần mức đoán ngẫu nhiên. Công trình cho thấy tín hiệu nhận diện đánh giá giả phụ thuộc lĩnh vực, đây là lý do đề tài đo riêng trên Deception và báo cáo cảnh báo lĩnh vực.
- **Salminen và cộng sự (2022)** [15] tinh chỉnh GPT-2 để sinh đánh giá sản phẩm Amazon trên 10 danh mục, tạo bộ dữ liệu cân bằng giữa văn bản do máy sinh (CG) và văn bản người viết (OR). Bộ phân loại RoBERTa tinh chỉnh (fakeRoBERTa) đạt độ chính xác 96,91% trên tập thẩm định của chính bộ này, trong khi người đánh giá thấp hơn rõ rệt. Khi áp sang bộ của Ott, AUC chỉ còn 0,696, nên văn bản AI và đánh giá giả do người viết là hai bài toán khác nhau. Đây là căn cứ trực tiếp cho kiến trúc phân cấp hai tầng của đề tài.

*Bảng 2.4 (bốn dòng đề xuất). Đối chiếu các công trình về nguồn dữ liệu với đề tài*

| Công trình | Dữ liệu | Phương pháp | Kết quả chính | Hạn chế và điểm đề tài khác |
|---|---|---|---|---|
| Ott 2011 [12] | 800 đánh giá khách sạn tích cực, giả do người làm thuê viết | SVM, Naive Bayes trên n-gram và LIWC | Độ chính xác 89,8% | Một lĩnh vực, một cực tính; đề tài thêm tầng phát hiện văn bản AI |
| Ott 2013 [13] | 800 đánh giá khách sạn tiêu cực | SVM trên n-gram | 86,0% trên phần tiêu cực | Giảm khi đổi cực tính; đề tài phân tầng theo cực tính khi chia tập và báo cáo |
| Li 2014 [14] | Deception, 3 lĩnh vực, 3 nguồn viết | SVM, SAGE trên unigram, LIWC, POS | Chéo lĩnh vực: 0,785 (nhà hàng), 0,550 (bác sĩ) | Tín hiệu không chuyển giao giữa lĩnh vực; đề tài đo riêng và kiểm rò rỉ lĩnh vực |
| Salminen 2022 [15] | 40.432 đánh giá Amazon, nửa do GPT-2 sinh | RoBERTa tinh chỉnh, so với người | 96,91% trên tập của mình; AUC 0,696 trên bộ của Ott | Chỉ phân biệt máy và người; đề tài ghép với tầng thật và giả do người viết |

## Tài liệu tham khảo của phần này (ghép vào `REF_TaiLieuThamKhao.md`, bỏ trùng với Chương 3 và Chương 4, đánh lại số [1] đến [15] rồi xóa mục này)

[1] R. Y. Wang and D. M. Strong, "Beyond accuracy: What data quality means to data consumers," J. Manage. Inf. Syst., vol. 12, no. 4, pp. 5-33, 1996, doi: 10.1080/07421222.1996.11518099.

[2] C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident learning: Estimating uncertainty in dataset labels," J. Artif. Intell. Res., vol. 70, pp. 1373-1411, 2021, doi: 10.1613/jair.1.12125.

[3] S. P. Lloyd, "Least squares quantization in PCM," IEEE Trans. Inf. Theory, vol. 28, no. 2, pp. 129-137, 1982, doi: 10.1109/TIT.1982.1056489.

[4] A. P. Dempster, N. M. Laird, and D. B. Rubin, "Maximum likelihood from incomplete data via the EM algorithm," J. Roy. Statist. Soc. Ser. B, vol. 39, no. 1, pp. 1-38, 1977.

[5] J. H. Ward, "Hierarchical grouping to optimize an objective function," J. Amer. Statist. Assoc., vol. 58, no. 301, pp. 236-244, 1963, doi: 10.1080/01621459.1963.10500845.

[6] R. J. G. B. Campello, D. Moulavi, and J. Sander, "Density-based clustering based on hierarchical density estimates," in Proc. Pacific-Asia Conf. Knowl. Discovery Data Mining (PAKDD), Gold Coast, QLD, Australia, 2013, pp. 160-172, doi: 10.1007/978-3-642-37456-2_14.

[7] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in Proc. 8th IEEE Int. Conf. Data Mining (ICDM), Pisa, Italy, 2008, pp. 413-422, doi: 10.1109/ICDM.2008.17.

[8] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, "LOF: Identifying density-based local outliers," in Proc. ACM SIGMOD Int. Conf. Manage. Data, Dallas, TX, USA, 2000, pp. 93-104, doi: 10.1145/342009.335388.

[9] J. W. Tukey, Exploratory Data Analysis. Reading, MA, USA: Addison-Wesley, 1977.

[10] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," J. Comput. Appl. Math., vol. 20, pp. 53-65, 1987, doi: 10.1016/0377-0427(87)90125-7.

[11] L. Hubert and P. Arabie, "Comparing partitions," J. Classif., vol. 2, no. 1, pp. 193-218, 1985, doi: 10.1007/BF01908075.

[12] M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in Proc. 49th Annu. Meeting Assoc. Comput. Linguistics: Human Lang. Technol. (ACL-HLT), Portland, OR, USA, 2011, pp. 309-319.

[13] M. Ott, C. Cardie, and J. T. Hancock, "Negative deceptive opinion spam," in Proc. 2013 Conf. North Amer. Chapter Assoc. Comput. Linguistics: Human Lang. Technol. (NAACL-HLT), Atlanta, GA, USA, 2013, pp. 497-501.

[14] J. Li, M. Ott, C. Cardie, and E. Hovy, "Towards a general rule for identifying deceptive opinion spam," in Proc. 52nd Annu. Meeting Assoc. Comput. Linguistics (ACL), Baltimore, MD, USA, 2014, pp. 1566-1576, doi: 10.3115/v1/P14-1147.

[15] J. Salminen, C. Kandpal, A. M. Kamel, S.-G. Jung, and B. J. Jansen, "Creating and detecting fake reviews of online products," J. Retailing Consum. Serv., vol. 64, Art. no. 102771, 2022, doi: 10.1016/j.jretconser.2021.102771.
