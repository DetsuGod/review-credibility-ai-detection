# Báo cáo Task [13] — Harness Đánh giá Dùng chung & Baseline Tầng 1 (`v1-opspam` & `v1-deception`)

- **Mã công việc:** `[13]` (Cập nhật bản `v1` theo Quyết định 06/12/2026 tại `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md` & `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md`)
- **Người thực hiện:** Khánh (`03_SourceCode/src/eval/`, `03_SourceCode/scripts/02_baseline_t1_v1.py`, `03_SourceCode/tests/test_eval.py`)
- **Notebook thực thi (đã chạy hết từ đầu đến cuối):** `03_SourceCode/notebooks/ID_13_harness_baseline_t1.ipynb`
- **Tài liệu chuẩn đối chiếu:** `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md` (dòng 344–367), `KeHoach/KE_HOACH_DO_AN_DS317.md` (§0, §10.1, §10.3), `06_Results/PRE_REGISTRATION.md`.

---

## 1. Cập nhật Harness `03_SourceCode/src/eval/` theo bản `v1`

1. **Bootstrap phân tầng theo dòng (`make_strata_key`, `strata`, `strata_col`):**
   - Bổ sung vào `bootstrap_ci()` và `paired_bootstrap_diff()` chế độ **bootstrap theo dòng phân tầng** (`bootstrap_type="stratified_row"`, mặc định cột `["entity", "y_t2", "polarity"]`) bên cạnh chế độ theo cụm (`groups`) nhằm giải quyết việc tập `val` / `test` của `v1_opspam` chỉ có 4 khách sạn (quá ít cho cluster bootstrap).
   - Cài đặt tái trọng số vector hóa giữ nguyên chuỗi RNG khớp `< 1e-12` với bản brute-force.
2. **Bảo vệ dòng cũ & kiểu `seed` trong `log_run()`:**
   - Khi append/upsert, đọc từng dòng gốc (`dtype=str, keep_default_na=False` + `csv.writer`) giữ nguyên 100% nguyên văn các dòng trước đó của `main` (tránh cả lỗi đổi `seed=317` thành `317.0` lẫn mất dấu ngoặc kép ở các dòng có dấu chấm phẩy như `T23-benchmark-100steps`).
3. **Kiểm thử tự động (`03_SourceCode/tests/test_eval.py`):** kiểm chứng độ đo nhị phân/đa lớp với `sklearn`, bootstrap cụm, bootstrap phân tầng 16 tầng `entity × y_t2 × polarity` đạt `atol=1e-12`, và giữ nguyên nguyên văn các dòng cũ trong `log_run`.

---

## 2. Kết quả Baseline Tầng 1 (`TF-IDF 1–2 gram + LogisticRegression`) trên `v1-opspam` & `v1-deception`

Theo đúng quyết định **(a)** tại `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`:
- Văn bản được chuẩn hóa qua `src.serve.preprocess.preprocess_text_series()` (gộp `\s+` về 1 khoảng trắng, `strip()`, giải mã HTML/nháy cong) để triệt tiêu lối tắt định dạng của `S2`.
- **Chỉ huấn luyện trên toàn bộ `S2`** (`AI_Generated` / `S2-CG` vs `Nguoi` / `S2-OR`) thuộc `04_Data/processed/v1_opspam` (`train`: `28,259` dòng, 5 fold theo `group_id`; `val`: `6,057` dòng — **tuyệt đối không mở `test`**).

### 2.1 Hiệu năng Tầng 1 trên `v1_opspam` (`S2` OOF, `S2` Val & Toàn bộ `val`)

| Tập đánh giá (`v1_opspam`) | N | Macro-F1 | F1 (`AI`) | F1 (`Nguoi`) | Accuracy | ROC-AUC | PR-AUC | **FPR (`Nguoi -> AI`)** | ECE | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **OOF 5-fold (`S2 train`)** | `28,259` | `0.92522` | `0.92353` | `0.92692` | `0.92526` | `0.97789` | `0.97979` | `5.34%` | `0.0928` | Toàn bộ S2 (`AI` vs `Nguoi/S2-OR`) |
| **Val (`S2 val`)** | `6,057` | **`0.93477`** | **`0.93382`** | `0.93572` | `0.93479` | `0.98206` | `0.98347` | **`5.21%`** (`158/3,033`) | `0.0924` | `TP=2,787, FP=158, FN=237, TN=2,875` |
| *Val Dummy (`most_frequent`, S2)* | `6,057` | `0.33366` | `0.00000` | `0.66733` | `0.50074` | `0.50000` | `0.49926` | `0.00%` | — | `ΔMacro-F1 = +0.60111` `CI95=[0.5929, 0.6089]` |
| **Val gộp (`S2 + S1`, toàn `v1_opspam val`)** | `6,376` | `0.93764` | `0.93367` | `0.94161` | — | `0.98352` | `0.98332` | `4.74%` (`159/3,352`) | — | `TP=2,787, FP=159, FN=237, TN=3,193` |

- `CI95` đơn (`group_id`, `B=2000, seed=317`) trên `S2 val`: `Macro-F1 ∈ [0.92867, 0.94094]`, `FPR ∈ [4.42%, 6.02%]`.
- **Nhận xét quan trọng:** Sau khi loại `S1` ra khỏi lớp `Nguoi` lúc train và chuẩn hóa khoảng trắng (`\s+ -> ' '`), `FPR` trên `S2 val` từ mức `0.93%` (bản `v0` cũ còn lẫn lối tắt nguồn) tăng lên **`5.21%`**, cho thấy rõ giới hạn của `TF-IDF + LR` so với mục tiêu `KPI-04` (`FPR <= 1.00%`, `F1_AI >= 0.95`) và là cơ sở đặt lại ngưỡng cho Task 18 & Task 24–25.

### 2.2 Kiểm chứng FPR lệch lĩnh vực (`Người -> AI`) trên `v1_opspam S1` và `v1_deception`

| Tập đánh giá `Human` (toàn bộ nhãn thật là `Người`) | N | Số bị đoán nhầm `AI` (`FP`) | **FPR (`Người -> AI`)** | `CI95` phân tầng (`B=2000`) | `mean p(AI)` |
|---|---:|---:|---:|---|---:|
| **`v1_opspam` S1 `val` (OpSpam hotel)** | `319` | `1` | **`0.31%`** | `[0.00%, 0.94%]` | `0.0723` |
| — Theo cực tính `neg` / `pos` | `159` / `160` | `0` / `1` | `0.00%` / `0.63%` | — | `0.0480` / `0.0965` |
| **`v1_deception` `val` (Toàn bộ 3 lĩnh vực)** | `566` | `2` | **`0.35%`** | `[0.00%, 0.88%]` | `0.0866` |
| — `hotel` (`val`) | `375` | `1` | `0.27%` | — | `0.0779` |
| — `restaurant` (`val`) | `80` | `0` | `0.00%` | — | `0.0882` |
| — `doctor` (`val`) | `111` | `1` | `0.90%` | — | `0.1146` |
| — Phần **ngoài OpSpam** (`non_opspam val`) | `247` | `1` | `0.40%` | — | — |

---

## 3. Sản phẩm & Nhật ký thực nghiệm (`v1-opspam` & `v1-deception`)

- Mã nguồn: `03_SourceCode/src/eval/{__init__.py,harness.py,metrics.py}`, `03_SourceCode/scripts/02_baseline_t1_v1.py`, `03_SourceCode/tests/test_eval.py`.
- Notebook: `03_SourceCode/notebooks/ID_13_harness_baseline_t1.ipynb`.
- Artifacts trong Git (`06_Results/b6_mo_hinh/id13_outputs/`):
  - `tier1_baseline_v1_summary.json`, `tier1_baseline_val_diagnostics.png`
  - Các file dự đoán `.parquet` (`oof_tier1_baseline_v1_opspam_s2.parquet`, `val_tier1_baseline_v1_opspam_s2.parquet`, `val_tier1_baseline_v1_opspam_all.parquet`, `val_tier1_dummy_v1_opspam_s2.parquet`, `val_tier1_fpr_v1_deception.parquet`) và checkpoint `.joblib` (`55b9247191b657b0eaa8296db4bab05e05441e98687cd7b63c441edb3472471b`) lưu local để đồng bộ lên Drive, **không commit vào Git** nhằm tránh phình repo.
- Nhật ký `06_Results/nhat_ky_thuc_nghiem.csv`: Đã ghi 4 dòng mới (`T13_t1_tfidf_lr_oof_v1_opspam_s2`, `T13_t1_tfidf_lr_val_v1_opspam_s2`, `T13_t1_tfidf_lr_val_v1_opspam_all`, `T13_t1_tfidf_lr_val_v1_deception_fpr`, `nguoi=Khanh`), giữ nguyên 100% nguyên văn các dòng trước đó của `main`.
- Khai báo AI: `08_QuanLyNhom/khai_bao_cong_cu_AI.md`.
