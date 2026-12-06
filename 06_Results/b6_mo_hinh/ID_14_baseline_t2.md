# [Task 14 — bản `v1`] Baseline Tầng 2 (`Thật` vs `Giả`) trên `v1_opspam` & `v1_deception`

> Tuân thủ Quyết định **`05–06/12/2026`** trong `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md` (Mục 1, Quyết định #2), `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`, `KeHoach/KE_HOACH_DO_AN_DS317.md` (§10, §15) và `CONTRIBUTION.md` (Quy tắc #12).
> Mã nguồn nằm tại **`03_SourceCode/src/eval/baseline_t2.py`**; các output `.json` và `.png` lưu tại **`06_Results/b6_mo_hinh/id14_outputs/`** (ghi đè bản `v0` cũ; không commit các file `.parquet` vào Git mà đồng bộ lên Drive).

---

## 1. Dữ liệu, chuẩn hoá và nguyên tắc không rò rỉ
- **Tuyệt đối không mở `test.parquet`** ở cả 2 benchmark và **không gộp `v1_opspam` với `v1_deception` khi huấn luyện**.
- **Không dùng `polarity` làm đặc trưng đầu vào** (theo Quyết định `05/12/2026` #2, ưu tiên hơn ghi chú cũ trong `CHI_TIET`): `polarity` chỉ dùng để phân tầng bootstrap và tách lỗi. Bỏ `vp`, `rating`, `product_id`, `review_title`; văn bản chuẩn hoá thống nhất qua `src.serve.preprocess.preprocess_text_series` (`normalize_text`).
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
| `TF-IDF (1-2) + LR (text_only, balanced)` | OOF | 0.8737 | 0.8703 | 0.8772 | 0.8738 | 0.9481 | 0.9503 | 9.81% | 0.2793 |
| `TF-IDF (1-2) + LR (text_only, balanced)` | val | 0.8527 | 0.8536 | 0.8517 | 0.8527 | 0.9149 | 0.9142 | 15.09% | 0.2498 |

- **Bootstrap phân tầng CI95 (`B = 2,000, seed = 317`, `16` tầng `entity × y_t2 × polarity`)**:
  - `LR(text_only)` đơn lẻ: `0.8527` (`CI95 = [0.8149, 0.8902]`).
  - `LR(text_only) - Rule`: `+0.2671` (`CI95 = [0.2102, 0.3262]`, có ý nghĩa thống kê).
  - `LR(text_only, balanced) - LR(text_only)`: `0.0000` (`CI95 = [0.0000, 0.0000]`).
- **Tách lỗi theo cực tính (`LR(text_only)`, val)**: `neg` (`n=159`): `Macro-F1 = 0.8424`, `FPR = 20.25%`; `pos` (`n=160`): `Macro-F1 = 0.8623`, `FPR = 10.00%`.

### 2.2. Benchmark `v1_deception` (`N_train = 1,701`, `N_val = 566`)
| Mô hình / Chiến lược | Split | Macro-F1 | F1 (`Giả`) | F1 (`Thật`) | Accuracy | ROC-AUC | PR-AUC | FPR tố oan | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier(most_frequent)` | val | 0.3662 | 0.7324 | 0.0000 | 0.5777 | 0.5000 | 0.5777 | 100.00% | 0.4223 |
| `DummyClassifier(stratified)` | val | 0.5653 | 0.6275 | 0.5031 | 0.5742 | 0.5656 | 0.6129 | 48.95% | 0.4258 |
| Rule 1 đặc trưng (`first_person_ratio >= 0.0333`) | val | 0.5956 | 0.6606 | 0.5305 | 0.6060 | 0.6557 | 0.6957 | 47.28% | 0.0880 |
| `TF-IDF (1-2) + LR (text_only)` | OOF | 0.7765 | 0.8464 | 0.7066 | 0.7984 | 0.9113 | 0.9301 | 42.56% | 0.2086 |
| **`TF-IDF (1-2) + LR (text_only)`** | **val** | **0.7508** | **0.8349** | **0.6667** | **0.7792** | **0.8873** | **0.9122** | **47.70%** | **0.1876** |
| `TF-IDF (1-2) + LR (text_only, balanced)` | OOF | 0.8388 | 0.8649 | 0.8126 | 0.8430 | 0.9120 | 0.9306 | 19.47% | 0.2386 |
| **`TF-IDF (1-2) + LR (text_only, balanced)`** | **val** | **0.7943** | **0.8296** | **0.7591** | **0.8004** | **0.8877** | **0.9126** | **25.52%** | **0.1862** |

- **Bootstrap phân tầng CI95 (`B = 2,000, seed = 317`, `8` tầng `domain × y_t2 × polarity`)**:
  - `LR(text_only)` đơn lẻ: `0.7508` (`CI95 = [0.7125, 0.7855]`).
  - `LR(text_only) - Rule`: `+0.1552` (`CI95 = [0.1038, +0.2039]`, có ý nghĩa thống kê).
  - `LR(text_only, balanced) - LR(text_only)`: `+0.0435` (`CI95 = [+0.0128, +0.0791]`, có ý nghĩa thống kê).
- **Tách lỗi theo cực tính (`val`)**:
  - `LR(text_only)`: `neg` (`n=188`): `Macro-F1 = 0.6912`, `FPR = 56.96%`; `pos` (`n=378`): `Macro-F1 = 0.7789`, `FPR = 43.13%`.
  - `LR(text_only, balanced)`: `neg` (`n=188`): `Macro-F1 = 0.7261`, `FPR = 32.91%`; `pos` (`n=378`): `Macro-F1 = 0.8283`, `FPR = 21.88%`.
- **Tách lỗi theo lĩnh vực (`LR(text_only)`, val)**: `hotel` (`n=375`): `Macro-F1 = 0.7662` (`FPR = 44.03%`); `doctor` (`n=111`): `Macro-F1 = 0.7134` (`FPR = 60.00%`); `restaurant` (`n=80`): `Macro-F1 = 0.7103` (`FPR = 50.00%`).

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

## 4. Artifact & mã nguồn đúng chuẩn Plan §15
- Mã nguồn Python (`src/`): `03_SourceCode/src/eval/baseline_t2.py`
- Output trong Git (`06_Results/b6_mo_hinh/id14_outputs/`):
  - `tier2_baseline_v1_summary.json` (bản JSON chuẩn RFC 8259)
  - `tier2_baseline_val_diagnostics.png` (ghi đè bản `v0` cũ theo Quy tắc #12)
- Các file dự đoán `.parquet` (lưu local để đẩy lên Drive, **không commit vào Git**) & checkpoint `.joblib` (ignored, SHA-256 trong JSON & log):
  - `v1_opspam`: `tfidf_text = 44ee4412...`, `tfidf_text_balanced = 2a683654...`
  - `v1_deception`: `tfidf_text = 062a8668...`, `tfidf_text_balanced = ba176e1b...`
- Notebook thực thi đầy đủ (`4/4` cell): `03_SourceCode/notebooks/ID_14_baseline_t2.ipynb`
- Unit test: `03_SourceCode/tests/test_baseline_t2.py`
- Nhật ký thực nghiệm: `06_Results/nhat_ky_thuc_nghiem.csv` (`8` dòng `T14_v1_*`, không có `text+polarity`, giữ nguyên `100%` các dòng `origin/main`).
- Khai báo AI: `08_QuanLyNhom/khai_bao_cong_cu_AI.md`.
