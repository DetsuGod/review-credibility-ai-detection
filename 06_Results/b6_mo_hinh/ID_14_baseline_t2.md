# [Task 14 — bản `v1`] Baseline Tầng 2 (`Thật` vs `Giả`) trên `v1_opspam` & `v1_deception`

> Cập nhật theo quyết định **`[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]`** trong `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`, `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md` và `KeHoach/KE_HOACH_DO_AN_DS317.md` (§10).
> Toàn bộ mã nguồn, kết quả `.json`, biểu đồ `.png`, bảng dự đoán `.parquet` và báo cáo tóm tắt của Task 14 được lưu gọn trong **`03_SourceCode/src/eval/`**.

---

## 1. Dữ liệu, chuẩn hoá và nguyên tắc không rò rỉ
- **Tuyệt đối không mở `test.parquet`** ở cả 2 benchmark và **không gộp `v1_opspam` với `v1_deception` khi huấn luyện**.
- **Loại bỏ cột metadata cũ**: `vp`, `rating`, `product_id`, `review_title` không còn dùng; văn bản được chuẩn hoá đồng nhất qua `src.serve.preprocess.preprocess_text_series` (`normalize_text`).
- **Quy mô phân chia**:
  - `04_Data/processed/v1_opspam` (lọc `source == "S1"` cho Tầng 2):
    - `train`: `959` (`Gia = 480`, `That = 479`), SHA-256 `6211af39f0e0df82083f68430678705a9f1fb92b445a073502f85e78495b620b`
    - `val`: `319` (`Gia = 160`, `That = 159`), SHA-256 `bf061ad1f0c898f096ec7a085724e716015bc334ffd3dbfe62cae37a87343033`
  - `04_Data/processed/v1_deception`:
    - `train`: `1,701` (`Gia = 982`, `That = 719`), SHA-256 `41afa5eb5e9a2c985efcc4726b3f1f88d3624230642cbb120be5cb1afe94fd2f`
    - `val`: `566` (`Gia = 327`, `That = 239`; gồm `hotel=375`, `doctor=111`, `restaurant=80`), SHA-256 `31021d0cef2836a0e105a4feac3fe1441ad0dda43808ab73f7ab619b8085f2e1`
- Kiểm tra rò rỉ: `0` trùng lặp `review_id` giữa `train` và `val` ở cả hai benchmark; đối chiếu `4-fold` OTT chỉ dùng `folds [1, 2, 4, 5]` trên `train + val` (tuyệt đối không chạm `fold 3` của `test`).

---

## 2. Kết quả tổng hợp trên `val` (chỉ benchmark riêng)

### 2.1. Benchmark `v1_opspam` (`N_train = 959`, `N_val = 319`, S1)
| Mô hình / Chiến lược | Split | Macro-F1 | F1 (`Giả`) | F1 (`Thật`) | Accuracy | ROC-AUC | PR-AUC | FPR tố oan | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier(most_frequent)` | val | 0.3340 | 0.6681 | 0.0000 | 0.5016 | 0.5000 | 0.5016 | 100.00% | 0.4984 |
| `DummyClassifier(stratified)` | val | 0.5294 | 0.5427 | 0.5161 | 0.5298 | 0.5297 | 0.5173 | 49.69% | 0.4702 |
| Rule 1 đặc trưng (`first_person_ratio >= 0.0333`) | val | 0.5855 | 0.6024 | 0.5686 | 0.5862 | 0.6647 | 0.6730 | 45.28% | 0.0934 |
| `TF-IDF (1-2) + LR (text_only)` | OOF | 0.8727 | 0.8694 | 0.8760 | 0.8728 | 0.9480 | 0.9502 | 10.02% | 0.2783 |
| **`TF-IDF (1-2) + LR (text_only)`** | **val** | **0.8527** | **0.8536** | **0.8517** | **0.8527** | **0.9149** | **0.9142** | **15.09%** | **0.2499** |
| `TF-IDF (1-2) + LR (text + polarity)` | OOF | 0.8727 | 0.8691 | 0.8763 | 0.8728 | 0.9485 | 0.9505 | 9.81% | 0.2782 |
| **`TF-IDF (1-2) + LR (text + polarity)`** | **val** | **0.8558** | **0.8571** | **0.8544** | **0.8558** | **0.9152** | **0.9141** | **15.09%** | **0.2532** |
| `TF-IDF (1-2) + LR (text_only, balanced)` | val | 0.8527 | 0.8536 | 0.8517 | 0.8527 | 0.9149 | 0.9142 | 15.09% | 0.2498 |

- **Bootstrap phân tầng CI95 (`B = 2,000, seed = 317`, `16` tầng `entity × y_t2 × polarity`)**:
  - `LR(text_only)` đơn lẻ: `0.8527` (`CI95 = [0.8149, 0.8902]`).
  - `LR(text_only) - Rule`: `+0.2671` (`CI95 = [0.2102, 0.3262]`, có ý nghĩa thống kê).
  - `LR(text + polarity) - LR(text_only)`: `+0.0031` (`CI95 = [0.0000, +0.0095]`, không có ý nghĩa thống kê).
- **Theo cực tính (`LR(text_only)`, val)**: `neg` (`n=159`): `Macro-F1 = 0.8424`, `FPR = 20.25%`; `pos` (`n=160`): `Macro-F1 = 0.8623`, `FPR = 10.00%`.

### 2.2. Benchmark `v1_deception` (`N_train = 1,701`, `N_val = 566`)
| Mô hình / Chiến lược | Split | Macro-F1 | F1 (`Giả`) | F1 (`Thật`) | Accuracy | ROC-AUC | PR-AUC | FPR tố oan | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier(most_frequent)` | val | 0.3662 | 0.7324 | 0.0000 | 0.5777 | 0.5000 | 0.5777 | 100.00% | 0.4223 |
| `DummyClassifier(stratified)` | val | 0.5653 | 0.6275 | 0.5031 | 0.5742 | 0.5656 | 0.6129 | 48.95% | 0.4258 |
| Rule 1 đặc trưng (`first_person_ratio >= 0.0333`) | val | 0.5956 | 0.6606 | 0.5305 | 0.6060 | 0.6557 | 0.6957 | 47.28% | 0.0880 |
| `TF-IDF (1-2) + LR (text_only)` | OOF | 0.7765 | 0.8464 | 0.7066 | 0.7984 | 0.9113 | 0.9301 | 42.56% | 0.2086 |
| **`TF-IDF (1-2) + LR (text_only)`** | **val** | **0.7508** | **0.8349** | **0.6667** | **0.7792** | **0.8873** | **0.9122** | **47.70%** | **0.1876** |
| `TF-IDF (1-2) + LR (text + polarity)` | OOF | 0.7726 | 0.8437 | 0.7015 | 0.7948 | 0.9129 | 0.9314 | 42.98% | 0.2086 |
| **`TF-IDF (1-2) + LR (text + polarity)`** | **val** | **0.7606** | **0.8389** | **0.6824** | **0.7862** | **0.8867** | **0.9124** | **45.61%** | **0.1716** |
| `TF-IDF (1-2) + LR (text_only, balanced)` | val | **0.7943** | 0.8296 | 0.7591 | 0.8004 | 0.8877 | 0.9126 | **25.52%** | 0.1862 |

- **Bootstrap phân tầng CI95 (`B = 2,000, seed = 317`, `8` tầng `domain × y_t2 × polarity`)**:
  - `LR(text_only)` đơn lẻ: `0.7508` (`CI95 = [0.7125, 0.7855]`).
  - `LR(text_only) - Rule`: `+0.1552` (`CI95 = [0.1038, +0.2039]`, có ý nghĩa thống kê).
  - `LR(text + polarity) - LR(text_only)`: `+0.0099` (`CI95 = [-0.0040, +0.0254]`, chưa đạt ý nghĩa ở mức 5%).
- **Theo lĩnh vực (`LR(text_only)`, val)**: `hotel` (`n=375`): `Macro-F1 = 0.7662` (`FPR = 44.03%`); `doctor` (`n=111`): `Macro-F1 = 0.7134` (`FPR = 60.00%`); `restaurant` (`n=80`): `Macro-F1 = 0.7103` (`FPR = 50.00%`).
- **Tín hiệu quan trọng về mất cân bằng & hiệu chỉnh**: trên `v1_deception` (`982 Giả / 719 Thật`), bản không tái trọng số có `FPR_to_oan = 47.70%` ở ngưỡng mặc định `0.50`, trong khi `class_weight='balanced'` nâng `Macro-F1` lên `0.7943` và cắt giảm gần một nửa `FPR_to_oan` xuống `25.52%`.

---

## 3. Đối chiếu 4-fold OTT & kiểm chứng chéo lĩnh vực (`v1_opspam -> v1_deception` ngoài OpSpam)
- **Đối chiếu 4-fold OTT (`train + val`, `folds [1, 2, 4, 5]`, `N = 1,278`, bỏ `fold 3` của `test`)**:
  - `per_fold_macro_f1`: `[0.8527, 0.8587, 0.8749, 0.9031]` → trung bình **`0.8723 ± 0.0225`** (`Accuracy = 0.8724`).
- **Kiểm chứng chéo lĩnh vực (`train v1_opspam -> val v1_deception` phần ngoài OpSpam, `N = 247`, `0` dòng trùng)**:
  - Tổng thể (`N = 247`): `Macro-F1 = 0.6789`, `Accuracy = 0.7085`, `ROC-AUC = 0.7575`, `PR-AUC = 0.8784`, `FPR_to_oan = 37.50%`.
  - Theo lĩnh vực:
    - `restaurant` (`n = 80`): `Macro-F1 = 0.8111`, `ROC-AUC = 0.9056`, `FPR = 27.50%`.
    - `doctor` (`n = 111`): `Macro-F1 = 0.6836`, `ROC-AUC = 0.7754`, `FPR = 47.50%`.
    - `hotel` ngoài OpSpam (`n = 56`, review nhân viên chỉ có nhãn `Giả`): `Macro-F1 = 0.3488`, `ROC-AUC = null`, `FPR = 0.00%`.

---

## 4. Artifact đã lưu tại `03_SourceCode/src/eval/`
- Code module: `03_SourceCode/src/eval/baseline_t2.py`
- Output directory: `03_SourceCode/src/eval/task14_outputs/`
  - `task14_baseline_v1_summary.json` (bản JSON chuẩn RFC 8259)
  - `task14_baseline_val_diagnostics.png` (biểu đồ Macro-F1, PR curve, FPR tố oan, chéo lĩnh vực)
  - Các file dự đoán `.parquet` (`oof_*` và `val_*`) cho cả `v1_opspam` & `v1_deception` (`dummy_majority`, `dummy_stratified`, `rule`, `tfidf_text`, `tfidf_text_polarity`, `tfidf_text_balanced`).
  - Các checkpoint `.joblib` (ignored bởi `.gitignore`, lưu SHA-256 trong JSON & nhật ký thực nghiệm):
    - `v1_opspam`: `tfidf_text = 58c2f2b0...`, `tfidf_text_polarity = a5903d85...`, `tfidf_text_balanced = c2b86060...`
    - `v1_deception`: `tfidf_text = e57260ec...`, `tfidf_text_polarity = 4dc8441c...`, `tfidf_text_balanced = 37a07548...`
- Notebook thực thi đầy đủ: `03_SourceCode/notebooks/ID_14_baseline_t2.ipynb`
- Unit test: `03_SourceCode/tests/test_baseline_t2.py`
- Nhật ký thực nghiệm: `06_Results/nhat_ky_thuc_nghiem.csv` (`10` dòng `T14_*`, giữ nguyên `100%` các dòng `main`).
