# Bước 5, phần phân tích: gom cụm và ngoại lai (task 29)

- **Người thực hiện:** Lên. **Mục plan:** 8.1. **Notebook GV:** C8 §2.4–2.8, §3.16, §6.4–6.5, §7.4–7.8, §9.
- **Chạy lại:** `$env:PYTHONPATH="03_SourceCode"; python 03_SourceCode/scripts/04_phan_tich.py` (~17 phút trên CPU, phần lớn là mã hoá MiniLM). Notebook: `03_SourceCode/notebooks/05_phan_tich.ipynb`.
- **Dữ liệu:** train (62.534 dòng, gom cụm và đánh giá), val (13.402 dòng, chỉ gán đặc trưng bàn giao). Không mở test.
- Mọi số dưới đây lấy từ các file CSV/JSON cùng thư mục.

## 1. Biểu diễn

| Biểu diễn | Cách làm | Ghi chú |
|---|---|---|
| TF-IDF → SVD | TF-IDF 1–2 gram, `min_df=3`, 50.000 từ, `sublinear_tf`; SVD 128 chiều; chuẩn hoá L2. Fit trên train. | SVD giữ 12,1% phương sai. Trên vector L2, khoảng cách Euclid tương đương cosine (C8 §7.8). |
| MiniLM | `all-MiniLM-L6-v2`, 384 chiều, chuẩn hoá L2, không fit. | Dùng để so sánh với KMeans trên TF-IDF. |

## 2. Chọn k (`chon_k_kmeans.csv`, `chon_k_gmm.csv`, `chon_k.png`)

- Silhouette (cosine, trên mẫu cố định 10.000 dòng) chỉ 0,035–0,064 và tăng dần theo k. C8 §7.8 đã cảnh báo điều này với văn bản thưa. Theo ngưỡng Kaufman–Rousseeuw, mức này là **không có cấu trúc cụm rõ**.
- Vì vậy k được chọn theo 3 điều kiện:
  1. nằm trong khoảng nghiệp vụ 4–10 (số nhóm đội kiểm duyệt theo dõi được);
  2. ổn định: ARI nhỏ nhất qua 5 seed (mỗi seed fit trên 80% train) ≥ 0,9;
  3. trong các k còn lại, lấy k có Silhouette cao nhất.
- Kết quả là **k = 5**: Silhouette 0,043, ARI ổn định nhỏ nhất 0,982. k = 9 có Silhouette cao hơn (0,056) nhưng ARI ổn định nhỏ nhất chỉ 0,50, nghĩa là chạy lại với seed khác sẽ ra cụm khác. Lần chạy thử đầu dùng k = 9 cho thấy id cụm OOF chỉ khớp 77–87% giữa các fold.
- **GMM:** BIC giảm đều đến tận k = 12, mức lớn nhất đã thử, nên BIC không chọn được k. Lý do là n lớn và số chiều cao. GMM dùng cùng k = 5 với KMeans để so sánh.

## 3. Gom cụm: đánh giá nội bộ và bên ngoài (`danh_gia_cum_noi_bo_ben_ngoai.csv`)

| Thuật toán | k | Silhouette ↑ | DB ↓ | CH ↑ | ARI nhãn T1 | NMI 4 nhóm | NMI nguồn | Purity T2 (S1) |
|---|---|---|---|---|---|---|---|---|
| KMeans (TF-IDF) | 5 | 0,043 | 5,06 | 190 | 0,039 | 0,109 | 0,106 | 0,734 |
| GMM (TF-IDF) | 5 | 0,015 | 7,46 | 145 | 0,033 | 0,113 | 0,116 | 0,733 |
| Agglomerative Ward (TF-IDF) | 5 | 0,046 | 5,28 | 180 | 0,047 | 0,114 | 0,124 | 0,734 |
| HDBSCAN (TF-IDF, mẫu 10k) | 2 | 0,172* | 2,79* | 68* | −0,003* | 0,168* | 0,279* | 0,717* |
| KMeans (MiniLM) | 5 | 0,080 | 4,47 | 263 | 0,044 | 0,124 | 0,151 | 0,734 |

\* HDBSCAN xếp 86,6% điểm vào nhiễu, nên các số chỉ tính trên 13,4% điểm còn lại (bỏ nhiễu khi tính Silhouette, theo C8 §9 lỗi 7). Không so ngang với các dòng khác được.

**Nhận xét:**
- **Nội bộ:**
  - Mọi thuật toán đều có Silhouette < 0,1, tức văn bản review không tạo cụm tách rời.
  - MiniLM tốt hơn TF-IDF trên cả 3 chỉ số (Silhouette 0,080 so với 0,043).
  - Ward và KMeans gần nhau. GMM kém nhất: với hiệp phương sai chéo trong 128 chiều, các thành phần chồng lên nhau.
- **Bên ngoài:**
  - ARI với nhãn Người/AI chỉ 0,03–0,05, và Purity T2 0,733–0,734 bằng đúng tỷ lệ lớp Giả trong S1 (0,733). Nghĩa là cụm **không** trùng với nhãn.
  - NMI với nguồn (0,11–0,15) xấp xỉ NMI với 4 nhóm. Cụm phản ánh **chủ đề**, và chủ đề lại gắn với nguồn (mục 4).
  - Theo C8 §9 lỗi 4: ARI thấp so với một nhãn tham chiếu không có nghĩa là gom cụm "sai". Nhãn giả/thật không phải chủ đề.

## 4. Trực quan và hồ sơ cụm (`pca_2d.png`, `ho_so_cum_kmeans.csv`)

| Cụm | n | Tỷ lệ S1 | Tỷ lệ AI | Giả trong S1 | Độ dài TB | Top từ |
|---|---|---|---|---|---|---|
| 0 | 5.977 | 0,1% | 57,2% | – | 437 | book, story, read, characters |
| 1 | 19.756 | 64,0% | 8,7% | 81,4% | 483 | the, it, to, and (review dài, chung) |
| 2 | 7.603 | 88,0% | 6,4% | 81,1% | 220 | easy, easy to, to use |
| 3 | 22.234 | 52,3% | 31,1% | 64,3% | 164 | it, great, for, my (review ngắn) |
| 4 | 6.964 | 47,6% | 22,5% | 58,8% | 317 | these, they, them |

- **Cụm 0 (sách) gần như chỉ có S2.** S1 là đồ dùng, đồ chơi; S2 có sách và phim. Đây là **lối tắt theo nguồn**: một mô hình Tầng 1 thấy "book, story" là gần như biết dòng đó thuộc S2, rồi đoán AI với xác suất khoảng 50%. Lối tắt này cùng loại với `s_leak` ở task 21.
- Cụm 2 ("easy to use") 88% là S1. Tỷ lệ Giả của S1 ở cụm 1–2 (81%) cao hơn ở cụm 3–4 (59–64%).
- Trên PCA 2D, các nhóm nhãn chồng lên nhau, không có vùng tách riêng. Điều này khớp với Silhouette thấp.

## 5. Ngoại lai (`danh_gia_ngoai_lai.csv`, `ngoai_lai_jaccard_top1pct.csv`, `vi_du_ngoai_lai.csv`)

- Điểm ngoại lai lấy từ file bàn giao, tính **OOF**: dòng được chấm bằng mô hình không thấy chính nó, nên LOF không tự chấm điểm cho dòng của mình.
- Theo C8 §2.6, bảng báo PR-AUC (AP) và P@k bên cạnh tỷ lệ nền, vì ROC-AUC dễ cho cảm giác lạc quan khi dữ liệu mất cân bằng.

| Phương pháp | Mục tiêu | Tỷ lệ nền | ROC-AUC | AP | P@top 1% | Lift |
|---|---|---|---|---|---|---|
| IsolationForest | AI (T1) | 0,226 | 0,466 | 0,221 | 0,254 | 1,13 |
| LOF (novelty) | AI (T1) | 0,226 | 0,460 | 0,254 | 0,626 | 2,77 |
| IsolationForest | Giả (T2, S1) | 0,733 | 0,437 | 0,680 | 0,409 | 0,56 |
| LOF (novelty) | Giả (T2, S1) | 0,733 | 0,548 | 0,744 | 0,626 | 0,85 |
| IsolationForest | cleanlab nghi sai T2 | 0,131 | 0,512 | 0,141 | 0,199 | 1,52 |
| Khoảng cách tâm KMeans | cleanlab nghi sai T2 | 0,131 | 0,536 | 0,154 | 0,190 | 1,45 |

| Phương pháp (cờ nhị phân) | Số cảnh báo | Precision AI | Precision Giả (S1) |
|---|---|---|---|
| IQR độ dài (log) | 465 (0,7%) | 0,000 | 0,203 |
| IQR độ lệch rating (chỉ S2) | 5.494 (19,4% S2) | 0,505 | – |

**Nhận xét:**
- **ROC-AUC 0,44–0,60 với cả nhãn lẫn danh sách nghi sai của cleanlab:** "bất thường về văn bản" gần như không trùng với "giả/AI".
- **LOF có lift 2,77 ở top 1% với AI**, nhưng ROC-AUC tổng thể chỉ 0,46. Trong 625 dòng top 1% của LOF, 516 dòng (83%) là S2: chủ yếu review sách ngắn, vài review tiếng Tây Ban Nha. Đây lại là lối tắt theo nguồn/chủ đề (mục 4), không phải tín hiệu AI.
- **IQR độ dài bắt toàn review cực dài hoặc cực ngắn:** không dòng AI nào, và chỉ 20% là Giả (thấp hơn nền 73%). Đúng như C8 §9 lỗi 5: "dài" không có nghĩa là "bất thường".
- **IQR độ lệch rating:** rating S1 luôn là 5 nên chỉ dùng được trên S2. Trên S2, nó cảnh báo 19% dòng, đúng bằng mọi review 1–3 sao (không dòng 4–5 sao nào bị cảnh báo), với precision AI bằng tỷ lệ nền. Quá nhiều cảnh báo và không có thông tin.
- **Top 1% của 4 phương pháp gần như không giao nhau** (Jaccard ≤ 0,2). Mỗi phương pháp bắt một kiểu "lạ" khác nhau.

## 6. Góc nghiệp vụ: kết luận

1. **Cụm có ích để mô tả, không dùng để phân loại.** Cụm cho thấy dữ liệu gồm vài chủ đề, và chủ đề gắn với nguồn. Đây là cảnh báo cho Tầng 1: nên kiểm tra mô hình theo từng cụm. Nếu Macro-F1 cao chủ yếu nhờ cụm sách/phim, thì đó là lối tắt.
2. **Ngoại lai không đáng đưa thẳng vào hàng đợi kiểm duyệt.** Ở năng lực top 1% (625 dòng/lô), chỉ LOF cao hơn tỷ lệ nền với AI. Với lớp Giả của S1 và với danh sách nghi sai của cleanlab, không phương pháp nào đạt lift > 1,6.
   - Đề xuất: dùng điểm ngoại lai làm **cờ phụ**, ví dụ báo "văn bản lạ so với dữ liệu huấn luyện, mô hình có thể không đáng tin" cho giám sát trôi. Không dùng làm tín hiệu giả.
3. **Với task 30 (E_Nhóm):** cột cụm và điểm ngoại lai ít liên quan đến nhãn, nên lợi ích kỳ vọng nhỏ. Kiệt nên ghi dự đoán này vào `PRE_REGISTRATION.md` trước khi chạy D0–D3.

## 7. Khung 5 tiêu chí (`khung_5_tieu_chi.csv`)

| Thuật toán | Thời gian ra đời | Loại mô hình | Ý tưởng | Ưu điểm | Nhược điểm | Thời gian fit đo được |
|---|---|---|---|---|---|---|
| KMeans | 1957/1967 | Phân hoạch, dựa trên tâm | Gán điểm vào tâm gần nhất, cập nhật tâm, cực tiểu SSE | Nhanh, dễ giải thích, có tâm để tính khoảng cách, gán dòng mới trực tiếp | Phải chọn k; giả định cụm cầu; nhạy ngoại lai, khởi tạo | 1,6 s |
| GMM | 1977 (EM) | Mô hình xác suất | Hỗn hợp k phân phối Gauss, ước lượng bằng EM | Xác suất mềm, cụm elip, chọn k bằng BIC | Chậm hơn; ở chiều cao dễ suy biến; BIC giảm mãi khi n lớn | 2,9 s |
| Agglomerative (Ward) | 1963 | Phân cấp, gộp dần | Mỗi bước gộp 2 cụm làm SSE tăng ít nhất | Tất định, cấu trúc lồng nhau | O(n²) bộ nhớ: fit trên mẫu 10k, gán phần còn lại theo tâm | 6,4 s (10k) |
| HDBSCAN | 2013 | Mật độ, phân cấp | Giữ các cụm bền vững nhất trên cây mật độ; điểm thưa là nhiễu | Không cần k, cụm hình bất kỳ, tự tách nhiễu | Ở chiều cao dồn phần lớn điểm vào nhiễu (86,6%); không gán được dòng mới | 26,8 s (10k) |
| IsolationForest | 2008 | Cây ngẫu nhiên | Điểm lạ bị cô lập sau ít lần chia | Nhanh, chịu được chiều cao | Chỉ thấy bất thường toàn cục; khó diễn giải | 0,8 s |
| LOF (novelty) | 2000 | Mật độ cục bộ | So mật độ của điểm với k láng giềng | Bắt ngoại lai cục bộ; `novelty=True` chấm dòng mới không rò | O(n²): fit trên mẫu 20k; nhạy `n_neighbors` | 0,9 s (20k) |
| IQR (Tukey) | 1977 | Thống kê đơn biến | Ngoài [Q1 − 1,5·IQR, Q3 + 1,5·IQR] | Đơn giản, không bị che lấp như Z-score | Một biến mỗi lần; rating vô nghĩa với S1 | < 0,01 s |

## 8. Bàn giao cho Kiệt (task 30)

- **File:** `04_Data/enriched/cluster_oof.parquet` (không commit, theo `.gitignore`; chạy lại script để sinh). Mô tả, hash và cột: `cluster_oof_meta.json`.
- **Cách tính:**
  - train: OOF theo cột `fold` (fit trên 4 fold, gán cho fold còn lại).
  - Id cụm của từng fold được ánh xạ về id của mô hình fit trên toàn train bằng Hungarian (C8 §3.16), trên chính các dòng train của fold. So tâm cụm trực tiếp không được, vì mỗi fold có không gian SVD riêng.
  - val: mô hình fit trên toàn train.
- **Test chưa chấm:** mô hình fit trên toàn train được lưu ở `04_Data/enriched/cluster_pipeline.joblib`. Gọi `.transform(df_test)` đúng 1 lần ở T6.
- **Độ ổn định id (`oof_can_chinh_hungarian.csv`):**
  - KMeans khớp 98,5–98,8%, dùng được.
  - **GMM chỉ 58–87%.** Vì vậy `gmm_cluster`/`gmm_p*` ở các fold khác nhau không hoàn toàn cùng nghĩa. Nên ưu tiên `km_cluster`, `km_dist`, hoặc chỉ dùng `gmm_maxprob`, cột này không phụ thuộc id.
- **Cột metadata:** `rating_dev` và `iqr_rating_flag` dùng rating, không đưa vào Tầng 1. Trên S1 luôn bằng 0.
- **Cột không có trong file:** tỷ lệ Giả theo cụm (OOF) là đặc trưng E_Nhóm của task 30.

## 9. Giới hạn

- Ward và HDBSCAN fit trên mẫu 10.000 dòng; LOF fit trên mẫu 20.000 dòng.
- Một seed (317) cho mô hình chính. Độ ổn định của k được kiểm bằng 5 seed.
- Chưa thử UMAP (chưa cài), dùng PCA 2D.
- Chưa phân tích cụm riêng cho Tầng 2 bằng văn bản + metadata. PRE_REGISTRATION U1 nêu ý này. Không gian hiện tại chỉ có văn bản, dùng chung cho cả hai tầng.
