# Bước 5, phần phân tích: gom cụm, ngoại lai, đánh giá 4 góc trên v1 (task 29)

- **Người làm:** Lên. **Code:** `03_SourceCode/src/mining/cluster.py`, `scripts/04_phan_tich.py`. **Notebook:** `notebooks/05_phan_tich.ipynb`.
- **Phạm vi đọc:** train/val qua `load_split(..., processed_dir=...)`, có kiểm hash. Không mở test. Seed 317.
- **Bản v0** (S1 Hollenbeck) ở `_v0_s1_hollenbeck/`; file cụm cũ đổi tên thành `04_Data/enriched/cluster_oof__v0-s1-hollenbeck.parquet`.

## 1. Thiết lập

**Ba phạm vi fit riêng** (PRE_REGISTRATION U1: tách Tầng 1 trên S2 và Tầng 2 trên OpSpam/Deception):

| Phạm vi | Dữ liệu | Train / val | Thư mục |
|---|---|---:|---|
| `T1_S2_v1_opspam` | S2 của v1-opspam, AI vs Người | 28.259 / 6.057 | `v1_opspam/tang1_s2/` |
| `T2_v1_opspam` | S1 OpSpam, Thật vs Giả | 959 / 319 | `v1_opspam/tang2/` |
| `T2_v1_deception` | v1-deception (khách sạn, nhà hàng, bác sĩ) | 1.701 / 566 | `v1_deception/tang2/` |

- **Chỉ dùng văn bản.** `ClusterPipeline` lấy cột `text` qua `model_input()` (task 12) rồi chuẩn hoá bằng `preprocess_text_series` (cùng hàm của baseline task 13/14). Nhãn, khách sạn, cực tính, lĩnh vực chỉ dùng để **đánh giá bên ngoài**, không đưa vào khi gom.
- **Biểu diễn:** TF-IDF (1–2 gram) → TruncatedSVD 128 chiều → chuẩn hoá L2, fit trên train. Phương sai giải thích: 14% ở S2, 25% ở OpSpam, 18% ở Deception. Thêm embedding all-MiniLM-L6-v2 (không fit), cache theo phạm vi kèm hash danh sách `review_id`.
- **S2 dùng mẫu 5.000 dòng** cố định (seed 317) cho Silhouette, Ward, HDBSCAN để giới hạn bộ nhớ; Ward gán phần còn lại theo tâm gần nhất. OpSpam và Deception dùng toàn train.
- **Đổi so với v0:**
  - bỏ độ lệch rating, vì S1 v1 không có rating; IQR chỉ đặt trên log độ dài;
  - đánh giá bên ngoài thêm khách sạn, cực tính (OpSpam), lĩnh vực, người viết (Deception), danh mục (S2).

## 2. Chọn k ([`chon_k.png`](v1_opspam/tang2/chon_k.png) và `chon_k_kmeans.csv` trong mỗi thư mục)

Luật như v0: xét k trong khoảng nghiệp vụ 4..10, giữ k có ARI ổn định nhỏ nhất ≥ 0,9 (KMeans trên 80% dữ liệu với 5 seed), rồi lấy Silhouette lớn nhất. Nếu không k nào đạt, lấy k có ARI ổn định nhỏ nhất lớn nhất. Script ghi luật đã dùng vào `phan_tich_summary.json`.

| Phạm vi | k chọn | ARI ổn định min tại k | k ổn định nhất (ngoài khoảng) | BIC GMM nhỏ nhất tại |
|---|---:|---:|---|---:|
| T1 S2 | 9 | 0,693 | k = 2 (0,993), k = 3 (0,983) | 12 (biên) |
| T2 OpSpam | 4 | 0,339 | k = 2 (0,863) | 2 |
| T2 Deception | 4 | 0,853 | k = 2 (1,000) | 3 |

- **Không phạm vi nào có k trong 4..10 đạt ngưỡng 0,9**, nên cả ba dùng luật dự phòng.
- **Cấu trúc ổn định thật chỉ có ở k = 2–3:**
  - S2: tách review sách/phim với phần còn lại;
  - OpSpam: tách review tích cực với tiêu cực;
  - Deception: tách theo lĩnh vực.
- Giữ k ≥ 4 vì đội kiểm duyệt cần nhiều nhóm hơn và để so được với v0. Cái giá: OpSpam k = 4 rất kém ổn định (mục 5).
- GMM dùng cùng k với KMeans để so trực tiếp. BIC ở S2 còn giảm đến biên k = 12, giống v0.

## 3. Bốn thuật toán gom cụm + KMeans trên MiniLM ([`danh_gia_cum_noi_bo_ben_ngoai.csv`](v1_opspam/tang2/danh_gia_cum_noi_bo_ben_ngoai.csv))

### 3.1 Nội bộ (Silhouette cosine; Davies–Bouldin)

| Thuật toán | T1 S2 | T2 OpSpam | T2 Deception |
|---|---|---|---|
| KMeans (TF-IDF+SVD) | 0,045; 4,29 | 0,021; 6,55 | 0,064; 5,08 |
| GMM | 0,005; 5,43 | 0,003; 7,74 | 0,054; 6,12 |
| Agglomerative (Ward) | 0,039; 3,97 | 0,024; 6,13 | 0,069; 4,04 |
| HDBSCAN | 0,150 (3 cụm, nhiễu 68%) | 0 cụm, nhiễu 100% | 0,080 (2 cụm, nhiễu 35%) |
| KMeans (MiniLM) | 0,086; 4,26 | 0,115; 3,86 | 0,194; 2,73 |

- **Silhouette văn bản rất thấp** (< 0,2), đúng như C8 §7.8 cảnh báo cho dữ liệu văn bản chiều cao. MiniLM cho cụm gọn hơn TF-IDF+SVD ở cả ba phạm vi.
- **HDBSCAN** dồn phần lớn điểm vào nhiễu. Trên OpSpam (959 dòng, 128 chiều) không tìm được cụm nào với `min_cluster_size` = 15. Thuật toán dựa trên mật độ không hợp với vector văn bản thưa và đều.

### 3.2 Bên ngoài (ARI; NMI)

| Thuật toán | Nhãn | Khách sạn / lĩnh vực / danh mục | Cực tính | Người viết |
|---|---|---|---|---|
| **T1 S2** KMeans | 0,054; 0,089 | danh mục 0,137; 0,271 | — | — |
| **T1 S2** KMeans (MiniLM) | 0,003; 0,004 | danh mục 0,423; 0,530 | — | — |
| **T2 OpSpam** KMeans | 0,008; 0,010 | khách sạn 0,000; 0,010 | 0,293; 0,301 | — |
| **T2 OpSpam** Ward | 0,028; 0,030 | khách sạn 0,010; 0,061 | 0,458; 0,423 | — |
| **T2 Deception** KMeans | 0,001; 0,002 | lĩnh vực 0,548; 0,743 | 0,261; 0,365 | 0,141; 0,274 |
| **T2 Deception** Ward | 0,001; 0,009 | lĩnh vực 0,947; 0,892 | −0,024; 0,205 | 0,180; 0,322 |

- **Cụm không trùng nhãn ở cả ba phạm vi** (ARI theo nhãn ≤ 0,054). Gom cụm không giám sát tìm ra chủ đề, không tìm ra Thật/Giả hay AI/Người.
  - S2: cụm theo danh mục sản phẩm (MiniLM NMI 0,53).
  - OpSpam: theo cực tính (Ward ARI 0,46). Theo khách sạn gần như không (ARI ≤ 0,01), nên chia tập theo khách sạn ở task 11 không bị cụm làm lộ.
  - Deception: theo lĩnh vực (Ward ARI 0,95).
- Khi dùng làm đặc trưng ở task 30, chủ đề và cực tính là biến cần kiểm soát: tỷ lệ Giả khác nhau giữa các cụm (mục 4) chủ yếu vì chủ đề.

## 4. Hồ sơ cụm và góc nghiệp vụ ([`ho_so_cum_kmeans.csv`](v1_opspam/tang2/ho_so_cum_kmeans.csv), `ty_le_nhan_theo_cum.csv`, [`pca_2d.png`](v1_opspam/tang2/pca_2d.png))

**T2 OpSpam (k = 4, tỷ lệ Giả nền 50%)**

| Cụm | n | Tỷ lệ Giả | Cực tính chính | Từ đặc trưng |
|---:|---:|---:|---|---|
| 0 | 244 | 42% | neg (58%) | the, is, you, hotel, are |
| 1 | 213 | 62% | neg (84%) | was, my, me, room |
| 2 | 173 | 53% | neg (87%) | we, our, were, us |
| 3 | 329 | 47% | pos (97%) | great, very, hotel |

Cụm 1 (ngôi thứ nhất số ít "my, me") có tỷ lệ Giả 62%, cao nhất. Điều này khớp tín hiệu Ott 2011 mà EDA task 12 đã thấy: review giả dùng ngôi 1 số ít nhiều hơn.

**T2 Deception (k = 4, nền 58%)**

Bốn cụm là nhà hàng, khách sạn tích cực, khách sạn tiêu cực và bác sĩ, tỷ lệ Giả 52–64%. Cụm bác sĩ cao nhất (64%) vì lĩnh vực này có nhiều review Giả (356/556 dòng trong toàn bộ dữ liệu).

**T1 S2 (k = 9, nền AI 50%)**

| Cụm | Tỷ lệ AI | Đặc điểm |
|---:|---:|---|
| 3 | 95% | "the only problem is" |
| 2 | 72% | sách |
| 8 | 71% | phim |
| 4 | 14% | dài (trung bình 587 ký tự) |
| 6 | 21% | sách dài |

- Cụm 3 có câu mẫu lặp lại "the only problem is", gợi ý khuôn câu của GPT-2.
- Review người viết dài hơn: GPT-2 sinh đoạn ngắn (EDA task 12).

## 5. Ngoại lai ([`danh_gia_ngoai_lai.csv`](v1_opspam/tang2/danh_gia_ngoai_lai.csv), `ngoai_lai_jaccard_top1pct.csv`, `vi_du_ngoai_lai.csv`)

Chấm trên điểm **OOF** của train. Đối chiếu với hai mục tiêu: nhãn (Giả hoặc AI) và danh sách nghi sai nhãn của cleanlab (task 21).

| Phạm vi | Phương pháp | AUC theo nhãn | AUC theo cleanlab nghi sai |
|---|---|---:|---:|
| T1 S2 | IsolationForest | 0,502 | 0,651 |
| T1 S2 | LOF (novelty) | 0,416 | 0,537 |
| T1 S2 | Khoảng cách tâm KMeans | 0,587 | 0,679 |
| T2 OpSpam | IsolationForest | 0,518 | 0,563 |
| T2 OpSpam | LOF (novelty) | 0,524 | 0,542 |
| T2 OpSpam | Khoảng cách tâm KMeans | 0,510 | 0,572 |
| T2 Deception | IsolationForest | 0,550 | 0,579 |
| T2 Deception | LOF (novelty) | 0,591 | 0,587 |
| T2 Deception | Khoảng cách tâm KMeans | 0,552 | 0,565 |

- **Điểm ngoại lai gần như không đoán được nhãn** (AUC 0,42–0,59). Review giả hay review AI không phải "điểm lạ" trong không gian văn bản.
- **Điểm ngoại lai bắt dòng nghi sai nhãn tốt hơn một chút** (AUC đến 0,68 ở S2, theo khoảng cách tâm KMeans; 1% xa tâm nhất có tỷ lệ nghi sai gấp 4,4 lần nền). Đây là cách dùng nghiệp vụ hợp lý: đưa dòng xa tâm vào hàng đợi kiểm tra nhãn, không dùng để chặn.
- **LOF trên S2: AUC theo AI 0,416** nhưng 1% điểm LOF cao nhất có 81% là AI. Đa số review AI nằm ở vùng dày (LOF thấp), còn một nhóm nhỏ AI lại rất lạ.
- **IQR trên log độ dài:**
  - S2: chỉ cảnh báo 1 dòng (rào rộng vì độ dài S2 phân tán).
  - OpSpam: 9 dòng (0,9%). Ott đã lọc review ngắn dưới 150 ký tự, nên đuôi ngắn bị cắt sẵn.
  - Deception: 19 dòng, 74% là Giả (nền 58%).
- **Các phương pháp chọn ra những tập khác nhau:** Jaccard giữa top 1% của IsolationForest, LOF và khoảng cách tâm chỉ 0–0,12.

## 6. Khung 5 tiêu chí ([`khung_5_tieu_chi.csv`](v1_opspam/tang2/khung_5_tieu_chi.csv))

Mỗi thuật toán (KMeans, GMM, Ward, HDBSCAN, IsolationForest, LOF, IQR) có: thời gian ra đời, loại mô hình, ý tưởng, ưu điểm, nhược điểm, cùng thời gian fit đo được (file trong mỗi thư mục phạm vi). Đổi so với v0: dòng IQR chỉ còn độ dài.

## 7. Bàn giao cho Kiệt (task 30) ([`cluster_oof_meta.json`](cluster_oof_meta.json))

- **File:** `04_Data/enriched/cluster_oof.parquet` (không commit, theo `.gitignore`; chạy lại script để sinh). Hash nội dung ghi trong `cluster_oof_meta.json`. Có cả file riêng từng phạm vi: `cluster_oof_<pham_vi>.parquet`.
- **Số dòng:** 37.861 = T1 S2 28.259 train + 6.057 val; T2 OpSpam 959 + 319; T2 Deception 1.701 + 566.
- **Cột:** `pham_vi, data_version, review_id, fold, split, km_cluster, km_dist, gmm_cluster, gmm_maxprob, gmm_p0.., if_score, lof_score, len_log, iqr_len_flag`.
  - **Lọc theo `pham_vi` trước khi dùng:** id cụm của các phạm vi không liên quan nhau.
  - Số cột `gmm_p*` theo k của phạm vi (S2: 9, Tầng 2: 4); cột thừa để trống.
- **Cách tính:**
  - train: OOF theo cột `fold`, fit trên 4 fold rồi gán fold còn lại; id cụm ánh xạ về mô hình toàn train bằng Hungarian;
  - val: dùng mô hình toàn train;
  - test: chưa chấm. `cluster_pipeline_<pham_vi>.joblib` có `.transform(df_test)`, dùng đúng 1 lần ở T6.
- **Đổi so với v0:** bỏ `rating_dev`, `iqr_rating_flag`; thêm `pham_vi`, `data_version`. `src/enrich/features.py` dùng `km_cluster`, `gmm_cluster`, nên vẫn chạy được sau khi lọc theo phạm vi.
- **Độ ổn định id cụm qua fold** (tỷ lệ dòng trùng id sau Hungarian, nhỏ nhất qua 5 fold, `oof_can_chinh_hungarian.csv`):

  | Phạm vi | KMeans | GMM |
  |---|---:|---:|
  | T1 S2 | 0,81 | 0,65 |
  | T2 OpSpam | 0,47 | 0,68 |
  | T2 Deception | 0,98 | 0,60 |

  - **Id cụm KMeans trên OpSpam không ổn định qua fold**, khớp với ARI ổn định thấp ở mục 2. Đặc trưng "tỷ lệ Giả theo cụm" trên OpSpam vì thế sẽ nhiễu.
  - Kiệt nên ưu tiên các đặc trưng liên tục, không phụ thuộc id cụm (`km_dist`, `gmm_maxprob`, `if_score`, `lof_score`), hoặc dùng k = 2.

## 8. Kết luận

1. Ở cả ba phạm vi, cụm văn bản phản ánh chủ đề (danh mục, cực tính, lĩnh vực), không phản ánh nhãn. Đặc trưng cụm khó giúp tách Thật/Giả trực tiếp, nhưng có thể dùng làm biến kiểm soát chủ đề.
2. Ngoại lai không đoán được nhãn, nhưng khoảng cách tâm và IsolationForest bắt dòng nghi sai nhãn tốt hơn ngẫu nhiên. Đây là hướng dùng cho hàng đợi kiểm tra.
3. Cụm "ngôi thứ nhất số ít" của OpSpam có tỷ lệ Giả cao nhất (62%), khớp tín hiệu Ott 2011.

## 9. Giới hạn

- Silhouette thấp ở mọi cấu hình.
- k ≥ 4 không đạt ngưỡng ổn định; k = 2 ổn định nhưng quá thô cho nghiệp vụ.
- OpSpam chỉ có 959 dòng, nên các tỷ lệ theo cụm có khoảng tin cậy rộng.
- HDBSCAN thất bại trên OpSpam.
- Ward trên S2 chỉ fit trên mẫu 5.000 dòng.
