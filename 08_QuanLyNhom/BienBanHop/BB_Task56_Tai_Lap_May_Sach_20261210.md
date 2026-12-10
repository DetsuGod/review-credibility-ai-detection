# BIÊN BẢN TÁI LẬP TRÊN MÁY SẠCH — TASK 56 (DS317 NHÓM 4)

- **Ngày thực hiện:** 10/12/2026
- **Người thực hiện:** Huỳnh Châu Kiệt (Nhóm trưởng)
- **Commit `origin/main` kiểm thử:** `354dc41` (`Merge pull request #93 from DetsuGod/feature/task-52-demo-a5-va-a1-a9-v1`)
- **Môi trường sạch:** Windows 11, PowerShell 5.1, Python `3.13.12`, bản clone mới tách biệt hoàn toàn + môi trường ảo `.venv` mới tinh cài theo `03_SourceCode/README.md`.
- **Trạng thái tổng thể (Đợt 2 — ĐÃ CHỐT):** **ĐẠT HOÀN TOÀN ("chạy được" và khớp 100% số liệu `so_lieu_chot.json`)**. Toàn bộ **6/6 lỗi (`L56-01` → `L56-06`)** đã được khắc phục qua **PR #95** (Kiệt) và **PR #96** (Lâm); kiểm thử máy sạch Đợt 2 đạt **168/168 `pytest` PASSED** (`0` failed, `0` collection errors), `pip check` báo `No broken requirements found`, `4/4` tệp `.joblib` Demo tải từ Google Drive khớp 100% SHA-256 và toàn bộ Demo Streamlit (`01_Du_doan` → `06_Giam_sat`, A1–A9) chạy trọn vẹn trong `37,5s` (< 3 phút).

---

## 1. Xác minh nguồn dữ liệu thô & tập đã khóa (SHA-256)

Tải trực tiếp 3 tệp dữ liệu thô từ Google Drive nhóm (`DoAnFinal/04_Data/raw/`) / nguồn gốc OSF vào bản clone sạch và đối chiếu hàm băm SHA-256 với `04_Data/raw/NGUON.md`:

| Tệp dữ liệu | SHA-256 thực tế trên máy sạch | Đối chiếu `NGUON.md` / `HASHES.json` | Kết quả |
|---|---|---|---|
| `04_Data/raw/ott_opspam_v1.4/op_spam_v1.4.zip` | `e3a61b3709ccaca842aeec7f525e273988cf3b1bab35151712cf89759a6724fa` | Khớp 100% | **ĐẠT** |
| `04_Data/raw/li2014_deception/li2014_deception.csv` | `92dc9b5271eac4cbe76a0470650e7bb88ca515285bfc4364720e2bd6ccd7f960` | Khớp 100% | **ĐẠT** |
| `04_Data/raw/fake reviews dataset.csv` | `ea03422988824bc917b5f7217e3867e27b597c647d5261adfae73cd7a85e1e1a` | Khớp 100% | **ĐẠT** |
| `04_Data/processed/v1_opspam/{train,val}.parquet` | Xác thực tự động qua `src.data.load_split()` (`29.218 × 19`, `6.376 × 18`) | Khớp `HASHES.json` | **ĐẠT** |
| `04_Data/processed/v1_deception/{train,val}.parquet` | Xác thực tự động qua `src.data.load_split()` (`1.701`, `566`) | Khớp `HASHES.json` | **ĐẠT** |

---

## 2. Kết quả chạy tuần tự Notebook `01`–`08` và Script nền trên `.venv` sạch

| STT | Tệp chạy | Kết quả lần đầu (theo đúng README) | Hành động gỡ chặn trên máy sạch | Kết quả chạy lại | Thời gian | Đối chiếu số liệu |
|---|---|---|---|---|---|---|
| 1 | `01_build_dataset.ipynb` | **PASS** | Không cần sửa | **PASS** | `74,0s` | Khớp 100%: `41.968 × 18` (`S1=1.596`, `S2=40.372`); Deception `2.832 × 15`. |
| 2 | `02_split_dataset.ipynb` | **FAIL** *(Lỗi #2)* | `pyarrow 25.0.1` đổi byte footer Parquet → nạp bộ `processed/v1_*` đã khóa theo `04_Data/processed/README.md` | **ĐẠT qua bộ khóa** | `8,5s` | Nội dung từng dòng khớp 100%; `load_split()` xác thực SHA-256 PASS. |
| 3 | `03_eda.ipynb` | **FAIL** *(Lỗi #3)* | Cài `nltk` và chạy `nltk.download('vader_lexicon')` | **PASS** | `27,0s` | Sinh đủ bảng & hình EDA (`733 KB` notebook output). |
| 4 | `02_baseline_t1_v1.py` *(tiền điều kiện của `04`)* | Chưa ghi rõ trong README *(Lỗi #4)* | Chạy bổ sung trước `04_cldl.ipynb` | **PASS** | `28,5s` | Khớp 6 chữ số thập phân: `val_s2 Macro-F1 = 0,934772`, `FPR_human OpSpam = 0,003135`, `Deception = 0,003534`. |
| 5 | `ID_14_baseline_t2.ipynb` *(tiền điều kiện của `04`)* | Chưa ghi rõ trong README *(Lỗi #4)* | Chạy bổ sung trước `04_cldl.ipynb` | **PASS** | `84,1s` | Sinh đủ `oof_v1_opspam_tfidf_text.parquet`. |
| 6 | `04_cldl.ipynb` | **FAIL** *(Lỗi #4)* | Chạy sau khi có OOF từ `ID_13` & `ID_14` | **PASS** | `286,4s` | Chạy trọn Cleanlab trên `29.218` mẫu, không lỗi. |
| 7 | `05_phan_tich.ipynb` | **PASS** | Không cần sửa | **PASS** | `257,5s` | Chạy trọn gói phân tích khai phá, không lỗi. |
| 8 | `06_thu_nhanh_lam_giau.ipynb` | **FAIL** *(Lỗi #1)* | Thiếu `torch` trong `requirements.txt` | **Chờ vá `requirements.txt`** | `13,2s` | Phụ thuộc `torch` (CPU) để tính cosine embedding trong `src.enrich.candidates`. |
| 9 | `07_h0_h3_thu_gon.ipynb` | **FAIL** *(Lỗi #5)* | Notebook cũ bản `v0` trỏ `04_Data/processed/train.parquet` | **Lỗi di sản `v0`** | `10,0s` | Trên `v1`, logic đã chuyển sang `05_enrich_b5.py`, `07_task37_danh_gia_b5_v1.py`, `08_task37_2tier_clusters_v1.py`. |
| 10 | `08_u1_ho_so.ipynb` | **FAIL** *(Lỗi #5)* | Notebook cũ bản `v0` trỏ `04_Data/processed/train.parquet` | **Lỗi di sản `v0`** | `9,2s` | Đã thay bằng các script phân tích `v1` (Task 37, 49) và đã pass `pytest`. |

---

## 3. Kết quả kiểm thử tự động (`pytest`), Demo Streamlit & Đối chiếu `so_lieu_chot.json`

1. **Lượt `pytest` nguyên bản (chỉ cài đúng `03_SourceCode/requirements.txt`):**
   - **FAIL ngay lúc thu thập test (3 collection errors):** `test_task22_repro_v1.py`, `test_tier2_models.py` báo thiếu `torch`; `test_task32_tune_v1.py` báo thiếu `optuna`.
2. **Lượt `pytest` sau khi cài bổ sung `nbconvert`, `ipykernel`, `streamlit`, `optuna`, `nltk` (chưa cài `torch`, chưa tải `.joblib` vào `05_Model/`):**
   - **Bộ 7 tệp test lõi (`Task 46, 47, 49, 50, 51, 53, 54`):** **21/21 PASSED** trong `11,83s` — xác nhận `06_Results/so_lieu_chot.json` toàn vẹn, `test_task51_final_test.py` khớp 100%, trang Demo `05_Lam_giau_H1.py` và `06_Giam_sat.py` render không lỗi.
   - **Toàn bộ 35 tệp test non-torch:** **150 PASSED / 6 FAILED / 3 SKIPPED** trong `41,20s`. Cả 6 test fail đều rơi vào đúng 2 nguyên nhân:
     - 3 test fail vì thiếu `torch` (`test_t39_stability_helpers_and_seeds`, `test_max_sim_loai_cung_san_pham_va_cung_fold`, `test_entity_key_thieu_entity_khong_gop_chung`).
     - 3 test Demo (`test_explain_single_review_and_batch_queue_a1_a4_a6`, `test_streamlit_bi_pages_render_cleanly` tại `01_Du_doan.py`, `test_task52_a9_end_to_end_demo_walkthrough_under_3_minutes`) fail vì thiếu 4 tệp checkpoint `.joblib` trong `05_Model/` (`t1_lightgbm_v1.joblib`, `t1_linear_svc_v1.joblib`, `t1_nbsvm_v1.joblib`, `pipeline_v1_baselines.joblib`).
3. **Kiểm tra trạng thái Demo & `05_Model/` trên Google Drive:**
   - Tìm kiếm `t1_lightgbm_v1` và `pipeline_v1_baselines` trên Google Drive trả về **0 kết quả** (chưa được upload).
   - `05_Model/checkpoint_lock.json` vẫn còn các chuỗi giữ chỗ `"drive_link": "<DIEN_LINK_DRIVE_SAU_KHI_UPLOAD>"`.

---

## 4. Danh sách 6 lỗi tái lập cần vá & phân công sửa trước Task 61

| Mã lỗi | Mô tả lỗi gặp trên máy sạch | Mức độ | Trạng thái & Phụ trách | Hành động khắc phục cụ thể |
|---|---|---|---|---|
| **L56-01** | `03_SourceCode/requirements.txt` thiếu các thư viện bắt buộc để chạy notebook, `pytest` và Demo: `streamlit`, `nbconvert`, `ipykernel`, `optuna`, `nltk`, `torch`. | **Nghiêm trọng** | **ĐÃ VÁ (Kiệt)** | Đã bổ sung đủ 6 gói vào `03_SourceCode/requirements.txt`, kiểm chứng `pip check` sạch và `25/25` test `torch`/`optuna`/`enrich` PASS trên `.venv` sạch. |
| **L56-02** | `requirements.txt` ghim `pandas==2.2.*` và `pyarrow==25.*` lệch với môi trường lúc khóa `configs/data.yaml` (`pandas==2.3.3`, `pyarrow==25.0.1`), làm đổi byte footer Parquet. | **Cao** | **ĐÃ VÁ (Kiệt)** | Đã ghim `pandas==2.3.3` và `pyarrow==25.0.1` khớp `HASHES.json`, đồng thời làm rõ thông báo hướng dẫn trong `01_split_dataset.py` (giữ nguyên kiểm tra SHA-256 chặt). |
| **L56-03** | `03_eda.ipynb` báo `LookupError: Resource 'vader_lexicon' not found` trên máy sạch chưa từng tải dữ liệu NLTK. | **Trung bình** | **ĐÃ VÁ (Kiệt)** | Đã thêm tự động kiểm tra và `nltk.download('vader_lexicon', quiet=True)` tại cả 3 điểm gọi `SentimentIntensityAnalyzer` (`eda_v1.py`, `eda_deception.py`, `05_thu_nhanh_lam_giau.py`). |
| **L56-04** | `04_cldl.ipynb` đòi các file OOF từ `ID_13` (`02_baseline_t1_v1.py`) và `ID_14` (`ID_14_baseline_t2.ipynb`), nhưng `README.md` không ghi thứ tự chạy bắt buộc này. | **Trung bình** | **ĐÃ VÁ (Kiệt)** | Đã bổ sung đầy đủ mục *Clean-machine reproduction order* vào `03_SourceCode/README.md`. |
| **L56-05** | Hai notebook `07_h0_h3_thu_gon.ipynb` và `08_u1_ho_so.ipynb` là di sản từ bản `v0`, vẫn đọc `04_Data/processed/train.parquet` thay vì `v1_opspam/`. | **Cao** | **ĐÃ VÁ (Kiệt)** | Đã kiểm tra 0 tham chiếu cứng trong code/test, `git mv` giữ lịch sử vào `03_SourceCode/notebooks/_v0_s1_hollenbeck/` và ghi rõ các script `v1` thay thế trong `03_SourceCode/README.md`. |
| **L56-06** | Thiếu 4 tệp checkpoint `.joblib` của Demo (`t1_lightgbm_v1.joblib`, `t1_linear_svc_v1.joblib`, `t1_nbsvm_v1.joblib`, `pipeline_v1_baselines.joblib`) trên Google Drive và `05_Model/checkpoint_lock.json` còn placeholder `<DIEN_LINK_DRIVE_SAU_KHI_UPLOAD>`, làm Demo trang `01_Du_doan.py` lỗi trên máy sạch. | **Nghiêm trọng** | **ĐÃ VÁ (Lâm — PR #96 & Kiệt — PR #95)** | Lâm đã upload đủ 4/4 tệp `.joblib` Demo + 2 checkpoint T1 Task 41 lên Google Drive, thay trọn bộ 9/9 placeholder trong `05_Model/checkpoint_lock.json` (`12/12` mục có link thật) và cập nhật `05_Model/README.md`. Kiệt đã tải trực tiếp 4/4 tệp `.joblib` từ Drive xác thực khớp 100% SHA-256, ghim `scikit-learn==1.9.1` khớp bản lưu `.joblib`, và chạy lại bộ Demo A1–A9 đạt **16/16 PASSED** (tổng hệ thống **168/168 PASSED**). |

---

## 5. Bước tiếp theo để đóng Task 56 đạt 100% ("chạy được" hoàn toàn)

Sau khi 4 thành viên vá xong 6 lỗi **L56-01 → L56-06** (ưu tiên nhất là **L56-01** và **L56-06**), Kiệt sẽ chạy **Đợt 2** trên bản clone sạch để xác nhận:
1. `pytest 03_SourceCode/tests -q` đạt **100% PASS (0 failed, 0 collection errors)**.
2. Toàn bộ các trang Demo `01`–`06` chạy trơn tru từ trang chủ đến dự đoán thực tế trong $< 3$ phút.
3. Chốt trạng thái biên bản từ *"Đạt phần lõi — còn 6 lỗi cần vá"* sang **"ĐẠT HOÀN TOÀN"** trước khi nộp hồ sơ (`Task 61`).
