# Báo cáo Task [13] — Harness đánh giá dùng chung & Baseline Tầng 1 (`TF-IDF 1–2 gram + LogisticRegression`)

- **Mã công việc:** `[13]` (Kế hoạch tổng thể: Mục `10.1`, `10.3`, `6.1`, `16`)
- **Người thực hiện:** Lâm *(triển khai bản hoàn chỉnh và báo cáo trong thư mục làm việc `khánh/`)*
- **Notebook thực thi (đã chạy hết, giữ nguyên toàn bộ output):** [ID_13_harness_baseline_t1.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_13_harness_baseline_t1.ipynb)
- **Tài liệu chuẩn đối chiếu:** [CHI_TIET_CONG_VIEC_THEO_ID.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md#L300-L321), [KE_HOACH_DO_AN_DS317.md](file:///d:/VS%20CODE/DS317/ds317-nhom4/KeHoach/KE_HOACH_DO_AN_DS317.md#L507-L550), Notebook GV `DS317_C7_he_thong_phan_loai_van_dung_do_an.ipynb` (§3.7–3.13, §4.1–4.4, §4.7, §5.1–5.3).

---

## 1. Tổng quan sản phẩm đã tạo (trong thư mục `khánh/`)

Toàn bộ mã nguồn thực thi, kiểm thử, artifact đầu ra và nhật ký được đặt gọn trong `khánh/` để **giữ nguyên trạng sạch của repository `ds317-nhom4`** (`git status --short` = trống) và tuyệt đối tuân thủ **Rule 3 (chỉ đọc `train` và `val`, không mở `test_Len_20261203_task11_v1.parquet`)**:

| Thành phần | Đường dẫn | Kích thước / Vai trò |
|---|---|---|
| Notebook chính (code + test + train + hình) | [ID_13_harness_baseline_t1.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_13_harness_baseline_t1.ipynb) | 21 cell (10 code, 11 markdown), đã chạy sạch từ đầu đến cuối |
| Dự đoán OOF 5-fold Tầng 1 | [oof_tier1_baseline.parquet](file:///d:/VS%20CODE/DS317/khánh/id13_outputs/oof_tier1_baseline.parquet) | 1,701,974 bytes (`62,534` dòng; cột `review_id, y_true, p, y_pred, group_id, product_id, source, fold`) |
| Dự đoán Val Tầng 1 | [val_tier1_baseline.parquet](file:///d:/VS%20CODE/DS317/khánh/id13_outputs/val_tier1_baseline.parquet) | 358,210 bytes (`13,402` dòng; cột `review_id, y_true, p, y_pred, group_id, product_id, source`) |
| Dự đoán Val đối chứng (Majority Dummy) | [val_tier1_dummy.parquet](file:///d:/VS%20CODE/DS317/khánh/id13_outputs/val_tier1_dummy.parquet) | 213,476 bytes (dùng để kiểm chứng `bootstrap_ci(a, b)` ghép cặp) |
| Checkpoint Pipeline TF-IDF + LR | [tier1_baseline_tfidf_lr.joblib](file:///d:/VS%20CODE/DS317/khánh/id13_outputs/tier1_baseline_tfidf_lr.joblib) | 7,668,516 bytes (`sha256`: `2ab6872a8510d170d2a721638a540c009404971c1871c65dc803c87045fa36a2`) |
| Nhật ký thực nghiệm (17 cột §16) | [nhat_ky_thuc_nghiem.csv](file:///d:/VS%20CODE/DS317/khánh/id13_outputs/nhat_ky_thuc_nghiem.csv) | 1,508 bytes (2 dòng `oof` và `val`, đúng 17 cột Kế hoạch §16) |
| Biểu đồ chẩn đoán trên Val | [tier1_baseline_val_diagnostics.png](file:///d:/VS%20CODE/DS317/khánh/id13_outputs/tier1_baseline_val_diagnostics.png) | 162,400 bytes (Confusion Matrix, ROC, Precision–Recall, Calibration 10-bin) |

---

## 2. Thiết kế Harness đánh giá & Kết quả kiểm chứng

### 2.1 Kiến trúc các hàm lõi (đối chiếu Notebook GV C7)

1. **`load_split(name, allow_test=False)`**
   - Tìm `{name}_*.parquet` trong `ds317-nhom4/04_Data/processed`, tính SHA-256 và đối chiếu `HASHES.json` (hiện tại `HASHES.json` trong repo là `{}` nên hàm ghi nhận trạng thái `unregistered_in_HASHES_json` và lưu lại hash thực tế).
   - Khóa cứng `name == "test"` (ném `PermissionError` nếu không truyền cờ tường minh) để bảo đảm Rule 3.
2. **Độ đo tự cài theo Notebook GV C7 (§4.1–4.4) + Hiệu chỉnh (§10.1)**
   - Nhị phân: `_safe_div` (`0/0 -> 0`), `binary_counts`, `binary_metrics` (Accuracy, Precision, Recall, Specificity, FPR, NPV, F1, F2, Balanced Acc, MCC).
   - Xếp hạng & đường cong: `_sorted_counts` (xử lý điểm trùng), `roc_points`, `auc_trapezoid`, `auc_rank` (Mann–Whitney U), `pr_points`, `average_precision` (**PR-AUC dùng công thức Average Precision** theo đúng chú thích C7 §5.2).
   - Đa lớp: `confusion_matrix_k`, `ovr_table`, `multiclass_metrics` (Accuracy, Macro-P/R/F1, Weighted-F1, Micro-F1, Balanced Acc, MCC Gorodkin, Cohen's κ), `s_perf`.
   - Hiệu chỉnh xác suất (§10.1): `brier_score` và `expected_calibration_error` (`ECE` với 10 bin đều trên `[0, 1]`).
3. **`evaluate(pred_file, ...)`**
   - Nhận `.parquet`, `.csv` hoặc `pd.DataFrame` có cột `review_id, y_true, p` (và `y_pred` nếu có; nếu thiếu `y_pred` tự suy ra từ `p >= threshold`). Hỗ trợ cả **nhị phân** (Tầng 1 `AI` vs `Nguoi`, Tầng 2 `Gia` vs `That`, `0/1`) lẫn **đa lớp 3 nhãn** (end-to-end `Human_Authentic`, `Human_Fake`, `AI_Generated`).
   - Định nghĩa nhất quán **`FPR_to_oan`**:
     - Tầng 1 (`pos_label='AI'`): `P(pred = AI | true = Nguoi)` (khớp KPI-04 `FPR (Người → AI) ≤ 1%`).
     - Tầng 2 (`pos_label='Gia'`): `P(pred = Gia | true = That)`.
     - End-to-end 3 lớp: `P(pred != Human_Authentic | true = Human_Authentic)` (khớp KPI-03).
4. **`bootstrap_ci(a, b=None, metric="macro_f1", n_boot=2000, seed=317)`**
   - Hỗ trợ cả **CI đơn** (khi chỉ truyền `a`) và **CI ghép cặp** `metric(a) - metric(b)` căn chỉnh 1–1 theo `review_id` (khi truyền cả `a` và `b`), dùng `seed = src.config.seed() = 317` từ [seeds.yaml](file:///d:/VS%20CODE/DS317/ds317-nhom4/03_SourceCode/configs/seeds.yaml).
   - **Xử lý an toàn lỗi `NaN` của cột nhóm trong dữ liệu Task 11:** Kiểm tra thực tế cho thấy `product_id` thiếu 100% ở nguồn S2 (`28,259` dòng ở `train`, `6,057` dòng ở `val`), còn cột `group_id` đầy đủ 100% (`P_<product_id>` cho S1; `C_<cluster_dup_id>` cho S2). Nếu gọi `pd.factorize` trực tiếp trên `product_id` có `NaN`, toàn bộ các dòng `NaN` sẽ bị gộp sai thành một siêu cụm `-1`. Harness ưu tiên `group_id` trước và tự động thay các phần tử `NaN` (nếu có) thành ID đơn vị duy nhất (`__rev_<review_id>`).
   - **Tối ưu tốc độ:** Áp dụng tái trọng số cụm vector hóa (`np.bincount` trên ma trận nhầm lẫn và trên thứ tự sắp điểm trước vòng lặp) cho kết quả tương đương toán học tuyệt đối (`< 1e-12`) so với tái lập chỉ số rời rạc C7 §4.7, giúp 5 phép đo `B = 2,000` cụm chạy xong chỉ trong vài giây.
5. **`log_run(...)`**
   - Kiểm tra `tap_danh_gia in {"oof", "val", "test"}`, tuần tự hóa `sieu_tham_so` và `f1_tung_lop` dạng JSON UTF-8, và ghi đúng 17 cột theo Kế hoạch §16 (`run_id, ngay, nguoi, buoc, tang, mo_hinh, phien_ban_du_lieu, hash_du_lieu, seed, sieu_tham_so, tap_danh_gia, macro_f1, f1_tung_lop, notebook, checkpoint_sha256, ghi_chu, duong_dan_artifact`).

### 2.2 Kết quả chạy bộ kiểm thử tự động (`run_eval_test_suite`, Cell 9)

Toàn bộ 6/6 nhóm kiểm thử đều **PASS**:

| Nhóm kiểm thử | Nội dung kiểm chứng | Trạng thái |
|---|---|---|
| `test_1_binary_vs_sklearn` | Ví dụ gian lận 10.000 dòng + mô hình ngây thơ `0/0` (C7 §3.7–3.8, §5.1) so với 8 độ đo của `sklearn.metrics` | **PASS** (khớp tuyệt đối, `atol=1e-12`) |
| `test_2_roc_pr_ties_vs_sklearn` | Ví dụ 10 mẫu (C7 §3.10) + 2.000 mẫu có điểm trùng làm tròn (C7 §5.2) so với `roc_curve`, `roc_auc_score`, `average_precision_score` | **PASS** (khớp tuyệt đối, `atol=1e-12`) |
| `test_3_multiclass_vs_sklearn` | Ma trận 300 ticket (C7 §3.12, §5.3) so với 9 độ đo đa lớp của `sklearn.metrics` | **PASS** (khớp tuyệt đối, `atol=1e-12`) |
| `test_4_evaluate_parquet_csv_3class` | Đọc `evaluate()` trên cả `.parquet` và `.csv`, kiểm tra nhãn chữ nhị phân + 3 lớp (`FPR_to_oan`, `Brier`, `ECE`) | **PASS** (khớp `sklearn.metrics`) |
| `test_5_bootstrap_ci_paired_nan_guard` | Tái lập cùng `seed=317`, bảo vệ nhóm có `NaN` không sụp về cụm `-1`, đối chứng `< 1e-12` với brute-force C7 §4.7 trên `macro_f1`, `pr_auc`, `roc_auc` | **PASS** |
| `test_6_log_run_17cols_validation` | Kiểm tra header 17 cột đúng thứ tự §16 và chặn ngoại lệ khi `tap_danh_gia` sai | **PASS** |

---

## 3. Kiểm tra dữ liệu Task 11 & Chống rò rỉ (trước khi huấn luyện)

- **`train_Len_20261203_task11_v1.parquet`** (`sha256`: `7c77d1e0f744d984a4228710c341304214ce3afbd5f8cac2647d88af1bdc4cf7`): `62,534` dòng (`Nguoi`: `48,425`, `AI`: `14,109`), chia thành 5 fold (`0..3`: `12,507` dòng/fold; `4`: `12,506` dòng), `29,616` cụm `group_id`.
- **`val_Len_20261203_task11_v1.parquet`** (`sha256`: `46701431ce31d07c9be9220542fdee47d559c88f7ceb750e60c6e047e4cfb780`): `13,402` dòng (`Nguoi`: `10,378`, `AI`: `3,024`), `6,341` cụm `group_id`.
- **Kiểm tra rò rỉ:**
  - Giao `group_id` giữa `train` và `val` = **`0`**.
  - Giao `group_id` giữa bất kỳ hai `fold` nào trong `train` = **`0`**.
  - Số dòng khuyết `text` hoặc `group_id` trên cả `train` và `val` = **`0`**.
  - Đặc trưng đầu vào của Baseline Tầng 1: **chỉ cột `text`** (loại bỏ hoàn toàn `vp`, `source`, `category_raw`, `rating`, `product_id`, `review_date`).

---

## 4. Kết quả Baseline Tầng 1 (`TF-IDF 1–2 gram + LogisticRegression`)

**Cấu hình chuẩn:** `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` + `LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', random_state=317)`, ngưỡng mặc định `0.5`.

### 4.1 Bảng kết quả OOF 5-fold, Val và Dummy đối chứng

| Độ đo (Mục 10.1) | OOF (5-fold train, `N = 62,534`) | Val (fit toàn train, `N = 13,402`) | Val Dummy (`most_frequent`) |
|---|---:|---:|---:|
| **Accuracy** | `0.95374` | `0.95814` | `0.77436` |
| **Precision (`AI`)** | `0.96278` | `0.96384` | `0.00000` |
| **Recall (`AI`)** | `0.82692` | `0.84623` | `0.00000` |
| **F1 (`AI`)** | `0.88969` | `0.90122` | `0.00000` |
| **F1 (`Nguoi`)** | `0.97073` | `0.97344` | `0.87283` |
| **Macro-F1 (chính)** | **`0.93021`** | **`0.93733`** | `0.43642` |
| **Weighted-F1** | `0.95245` | `0.95715` | `0.67589` |
| **Balanced Accuracy** | `0.90880` | `0.91849` | `0.50000` |
| **MCC** | `0.86462` | `0.87778` | `0.00000` |
| **Cohen's κ** | `0.86064` | `0.87480` | `0.00000` |
| **ROC-AUC** | `0.98596` | `0.98841` | `0.50000` |
| **PR-AUC (Average Precision)** | `0.96585` | `0.97107` | `0.22564` |
| **FPR tố oan (`Nguoi -> AI`)** | `0.00931` (`0.93%`) | **`0.00925` (`0.93%`)** | `0.00000` |
| **Brier score** | `0.03811` | `0.03510` | `0.22564` |
| **ECE (10 bin)** | `0.05477` | `0.05041` | `0.22564` |
| **S_perf** | `0.92536` | `0.93299` | `0.48328` |

### 4.2 Độ ổn định qua 5 fold (OOF)

| Fold | `n_val` | Số từ vựng | Số vòng L-BFGS | Thời gian (s) | Macro-F1 | `F1_AI` | `FPR_to_oan` | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12,507 | 193,236 | 52 | 16.53 | 0.9323 | 0.8931 | 0.0096 | 0.9869 | 0.9673 |
| 1 | 12,507 | 192,161 | 35 | 14.71 | 0.9291 | 0.8880 | 0.0099 | 0.9857 | 0.9638 |
| 2 | 12,507 | 191,703 | 50 | 16.10 | 0.9285 | 0.8868 | 0.0081 | 0.9859 | 0.9670 |
| 3 | 12,507 | 192,676 | 45 | 14.68 | 0.9311 | 0.8911 | 0.0087 | 0.9855 | 0.9656 |
| 4 | 12,506 | 192,509 | 53 | 15.21 | 0.9301 | 0.8896 | 0.0103 | 0.9859 | 0.9658 |

Fit toàn bộ `train` (`62,534` dòng) mất `19.26s`, từ điển `227,470` cụm 1–2 gram, hội tụ sau `41` vòng L-BFGS.

### 4.3 Ma trận nhầm lẫn & Bootstrap CI95 theo cụm (`group_id`, `B = 2,000`, `seed = 317`, `6,341` cụm)

- **Ma trận nhầm lẫn trên `val` (`N = 13,402`):**
  - `Nguoi` (`10,378`): đúng `10,282` (`TN`), tố oan sang `AI` = **`96` (`FP`, `0.93%`)**.
  - `AI` (`3,024`): bắt đúng `2,559` (`TP`), bỏ sót sang `Nguoi` = **`465` (`FN`)**.
- **Khoảng tin cậy Bootstrap CI95 trên `val` (`B = 2,000`, `seed = 317`):**
  - `Macro-F1`: `0.93733`, CI95 `[0.93192, 0.94254]` (`SE = 0.00275`)
  - `F1_AI`: `0.90122`, CI95 `[0.89313, 0.90900]` (`SE = 0.00420`)
  - `PR-AUC`: `0.97107`, CI95 `[0.96674, 0.97515]` (`SE = 0.00212`)
  - `FPR_to_oan`: `0.00925`, CI95 `[0.00696, 0.01175]` (`SE = 0.00120`)
  - **So sánh ghép cặp `LR - Dummy` (`Macro-F1`):** chênh lệch `+0.50091`, CI95 `[0.49161, 0.51129]` (`SE = 0.00501`).

### 4.4 Nhận xét kỹ thuật & Đối chiếu KPI-04 (Mục 10.2)

- **Đối chiếu KPI-04 (`FPR (Nguoi -> AI) ≤ 1%` và `F1_AI ≥ 0.95`):**
  - Baseline đạt ngưỡng **FPR tố oan `0.93% ≤ 1%`** (`Precision_AI = 96.38%`), nhưng **`F1_AI = 0.9012 < 0.95`** do `Recall_AI` mới đạt `84.62%` (bỏ sót `465` mẫu AI trên val).
  - **Rà soát ngưỡng trên OOF (Cell 19):** Hạ ngưỡng từ `0.50` xuống `0.35` chỉ nâng `F1_AI` từ `0.8897` lên `0.9072` nhưng đẩy `FPR` lên `2.43%` (vi phạm `≤ 1%`). Vì vậy cần mô hình biểu diễn ngữ nghĩa sâu hơn ở Tầng 1 (ví dụ Transformer/DeBERTa ở các bước tiếp theo) thay vì chỉ chỉnh ngưỡng trên TF-IDF+LR.
- **Hiệu chỉnh xác suất (`ECE = 0.0504`):** Biểu đồ Reliability trên `val` cho thấy ở dải xác suất dự đoán `0.45–0.85`, tần suất AI thực tế cao hơn xác suất mô hình dự đoán (mô hình hơi bảo thủ về phía `Nguoi`), giải thích vì sao ngưỡng mặc định `0.5` có Recall thấp hơn Precision. Nếu sau này dùng xác suất Tầng 1 để gộp Tầng 1 + Tầng 2, nên cân nhắc hiệu chỉnh Platt/Temperature trên OOF.
- **Kiểm tra từ/cụm trọng số lớn (Cell 17):** Các cụm n-gram đẩy mạnh về phía `AI` gồm `the only` (+9.289), `the` (+9.232), `will keep` (+7.286), `and the`, `and it`, `has the`, `wide`, `movie`; về phía `Nguoi` gồm `at` (-5.922), `so` (-5.124), `even`, `after`, `all`, `when`, `really`, `because`. Điều này cho thấy mô hình nắm bắt khá rõ văn phong cú pháp khuôn mẫu của AI so với văn viết tự nhiên của người dùng, nhưng vẫn nhạy với một số từ theo chủ đề (`movie`, `wide`) giữa hai nguồn S1/S2 — điểm cần chú ý trong đối chứng cross-domain.

---

## 5. Hướng dẫn 5 dòng cho Khánh / nhóm (Task 14, 18, 20, 21, 24, 26)

```python
from src.eval import evaluate, bootstrap_ci, log_run

metrics = evaluate("06_Results/b6_mo_hinh/val_tier2_baseline.parquet")
ci = bootstrap_ci("06_Results/b6_mo_hinh/val_tier2_baseline.parquet", "06_Results/b6_mo_hinh/val_tier2_rule.parquet", metric="macro_f1")
log_run(run_id="t2_lr_val_v1", nguoi="Khanh", buoc="14", tang="T2", mo_hinh="TFIDF+LR", phien_ban_du_lieu="task11_v1",
        hash_du_lieu=val_hash, tap_danh_gia="val", macro_f1=metrics["Macro-F1"], f1_tung_lop=metrics["f1_tung_lop"],
        notebook="03_SourceCode/notebooks/06_baseline_tier2.ipynb", duong_dan_artifact="06_Results/b6_mo_hinh/val_tier2_baseline.parquet",
        ghi_chu=f"CI95_vs_rule=[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]")
```

> **Ghi chú chuyển giao vào repo `ds317-nhom4` (nếu nhóm mở PR theo `CONTRIBUTION.md`):** Khi sẵn sàng tích hợp chính thức từ thư mục `khánh/` vào `ds317-nhom4`, toàn bộ các hàm ở Mục 3 của [ID_13_harness_baseline_t1.ipynb](file:///d:/VS%20CODE/DS317/khánh/ID_13_harness_baseline_t1.ipynb) có thể tách trực tiếp thành `03_SourceCode/src/eval/__init__.py` (`evaluate`, `bootstrap_ci`, `log_run`, `binary_metrics`, `multiclass_metrics`, ...), bộ test ở Cell 9 thành `03_SourceCode/tests/test_eval.py`, và chép 2 file `.parquet` + 2 dòng `nhat_ky_thuc_nghiem.csv` sang `06_Results/`.

---

## 6. Danh mục nghiệm thu Task [13]

- [x] `evaluate(pred_file)` nhận `review_id, y_true, p` (và `y_pred` nếu có), tính đủ bộ độ đo Mục 10.1 (`Accuracy, Precision, Recall, F1, Macro-F1, Balanced Acc, MCC, Cohen's κ, ROC-AUC, PR-AUC [Average Precision], FPR tố oan, Brier, ECE`).
- [x] `bootstrap_ci(a, b)`: CI95 theo cụm sản phẩm/nhóm (`group_id`), `B = 2,000`, `seed = 317`, hỗ trợ cả đơn mô hình và ghép cặp, kèm cơ chế chống gộp cụm `NaN`.
- [x] `log_run(...)`: ghi đủ 17 cột đúng chuẩn Kế hoạch §16 vào `nhat_ky_thuc_nghiem.csv`.
- [x] Kiểm thử đối chiếu với C7 §3/§5 và `sklearn.metrics` (6/6 nhóm kiểm thử PASS).
- [x] Baseline Tầng 1 (`TF-IDF 1–2 gram + LogisticRegression`, chỉ văn bản `text`) tạo OOF 5-fold trên `train` theo `fold` và chấm `val`, lưu `oof_tier1_baseline.parquet`, `val_tier1_baseline.parquet` và ghi nhật ký (`oof` + `val`), không chạm `test`.
- [x] Có đoạn code mẫu 5 dòng cho Khánh / nhóm sử dụng ngay.
