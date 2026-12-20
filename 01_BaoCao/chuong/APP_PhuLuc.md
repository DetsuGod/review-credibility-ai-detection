# PHỤ LỤC

## Phụ lục A. Hướng dẫn cài đặt, chạy trên máy sạch và biên bản tái lập Task 56

Toàn bộ mã nguồn, cấu hình và bộ kiểm thử của đồ án được tổ chức tại kho lưu trữ GitHub `ds317-nhom4`, không sử dụng đường dẫn tuyệt đối phụ thuộc máy cá nhân. Để tái lập toàn bộ kết quả trên một máy tính cài mới hoàn toàn (Windows PowerShell hoặc Linux/macOS, Python 3.11 đến 3.13), người dùng thực hiện theo đúng bốn bước sau từ thư mục gốc kho lưu trữ:

1. Khởi tạo môi trường ảo và cài đặt gói phụ thuộc đã ghim phiên bản chuẩn (`pandas==2.3.3`, `pyarrow==25.0.1`, `scikit-learn==1.9.1`, `torch>=2.5`, `streamlit`, `optuna`, `nltk`):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r 03_SourceCode\requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"
```

2. Tải ba tệp dữ liệu thô (`04_Data/raw/`) hoặc bộ chia tập đã khóa SHA-256 (`04_Data/processed/v1_opspam/` và `04_Data/processed/v1_deception/`) từ thư mục Google Drive của nhóm theo hướng dẫn trong `04_Data/raw/NGUON.md` và `04_Data/processed/README.md`.

3. Tải bốn tệp trọng số Demo CPU (`pipeline_v1_baselines.joblib`, `t1_lightgbm_v1.joblib`, `t1_linear_svc_v1.joblib`, `t1_nbsvm_v1.joblib`; tổng dung lượng khoảng 144 MB) đặt vào `05_Model/` và `05_Model/tier1/` theo bảng mã băm SHA-256 và liên kết tải trực tiếp trong `05_Model/README.md`. Tùy chọn cho chế độ GPU chạy trực tiếp pipeline chính thức SYS-05 (1-seed 2026): tải thêm ba tệp trọng số `.pt` từ Google Drive đặt đúng thư mục (`05_Model/tier1/best_deberta_v3_ce_seed_2026.pt` kèm tokenizer; `05_Model/tier2/best_t2_h2_m2_qwen3b_v1opspam_seed2026.pt` và `05_Model/tier2/best_t2_h2_m2_qwen3b_v1deception_seed2026.pt`, toàn bộ đều được xác thực SHA-256 tự động khi nạp), đồng thời bảo đảm môi trường GPU NVIDIA CUDA đã cài đặt `torch` hỗ trợ CUDA cùng hai gói `peft` và `bitsandbytes`.

4. Chạy xác thực tự động toàn bộ bộ kiểm thử và khởi chạy ứng dụng Demo Streamlit:

```powershell
$env:PYTHONPATH = "03_SourceCode"
pytest 03_SourceCode\tests -q
streamlit run 03_SourceCode\demo\app.py
```

Thứ tự chạy lại đường ống xử lý dữ liệu và mô hình trên CPU gồm: `01_build_dataset.ipynb`, `03_eda.ipynb`, hai bước sinh xác suất ngoài fold nền (`02_baseline_t1_v1.py` và `ID_14_baseline_t2.ipynb`), `04_cldl.ipynb`, `05_phan_tich.ipynb` và chuỗi script Bước 5 cùng phân tích cơ chế (`05_enrich_b5.py`, `07_task37_danh_gia_b5_v1.py`, `08_task37_2tier_clusters_v1.py`, `09_task49_phan_tich_vi_sao_v1.py`, `10_task49_huong2_mechanism_v1.py`). Các mô hình Transformer và LLM (`DeBERTa-v3-base`, `Qwen2.5-3B-Instruct`) được đóng gói trong các notebook GPU Kaggle tại `03_SourceCode/kaggle/` kèm khóa trọng số tại `05_Model/checkpoint_lock.json`, `05_Model/tier2/stability_5seed_lock_task40.json` và `05_Model/tier2/huong2_m1_m2_lock_task40_1.json`.

*Bảng A.1. Tóm tắt kết quả kiểm định tái lập trên máy sạch (Biên bản Task 56, ngày 10/12/2026)*

| Hạng mục kiểm định máy sạch | Kết quả Đợt 1 (phát hiện lỗi) | Hành động khắc phục (PR #95, #96, #97) | Kết quả chốt Đợt 2 |
|---|---|---|---|
| Xác thực SHA-256 dữ liệu thô và split khóa | 5/5 tệp khớp 100% `NGUON.md` và `HASHES.json` | Giữ nguyên kiểm tra SHA-256 chặt qua `load_split()` | Đạt 100% |
| Môi trường cài đặt (`requirements.txt`, `L56-01`, `L56-02`) | Thiếu 6 gói (`torch`, `streamlit`, `optuna`, `nltk`, `nbconvert`, `ipykernel`); lệch bản `pyarrow` | Bổ sung đủ gói, ghim `pandas==2.3.3`, `pyarrow==25.0.1`, `scikit-learn==1.9.1` | `pip check` sạch lỗi |
| Tài nguyên ngôn ngữ và thứ tự chạy (`L56-03`, `L56-04`, `L56-05`) | Thiếu tải `vader_lexicon`, thiếu ghi tiền điều kiện `04_cldl`, còn 2 notebook v0 cũ | Tự động tải `vader_lexicon`, bổ sung thứ tự chạy vào `README.md`, dời notebook v0 | Chạy sạch không cần can thiệp |
| Kho mô hình Demo và khóa Drive (`L56-06`) | Thiếu 4 tệp `.joblib` trên Drive; còn 9 chuỗi giữ chỗ link trong `checkpoint_lock.json` | Upload 4 `.joblib` Demo + 2 `.pt` T41 lên Drive; điền đủ 12/12 link thật | 4/4 `.joblib` khớp SHA-256 |
| Bộ kiểm thử tự động `pytest` và Demo A1 đến A9 | 150 đạt, 6 lỗi, 3 lỗi thu thập (do thiếu `torch` và `.joblib`) | Tái chạy toàn bộ trên bản clone và `.venv` mới hoàn toàn | 168/168 PASS; Demo chạy 37,5 giây |

## Phụ lục B. Cấu trúc cây thư mục và mã nguồn kho lưu trữ

Kho lưu trữ dự án được chuẩn hóa thành tám thư mục gốc tách biệt giữa báo cáo, mã nguồn, dữ liệu, trọng số mô hình, kết quả định lượng, demo và quản trị nhóm:

```text
ds317-nhom4/
├── 01_BaoCao/                     # Báo cáo cuối kỳ, quy cách viết (QUY_CACH_VIET_VA_GHEP_BAO_CAO.md) và chuong/
├── 02_Slides/                     # Bản trình chiếu bảo vệ đồ án (bố cục 10 mục)
├── 03_SourceCode/
│   ├── configs/                   # Cấu hình khóa: data.yaml, seeds.yaml (317 & 2026-2030), thresholds.yaml
│   ├── demo/                      # Ứng dụng Streamlit (app.py, serve_service.py, ui_theme.py, 6 pages 01-06)
│   ├── kaggle/                    # Các notebook GPU T4 có giữ nguyên output (ID_24, 25, 33, 34, 40, 40.1, 41, 51)
│   ├── notebooks/                 # Notebook CPU chuẩn (00 đến 06, ID_13, ID_14, ID_22, ID_24, ID_32, ID_39)
│   ├── scripts/                   # 20+ script tái lập tự động từ dựng dữ liệu, chấm test (90) đến dựng DOCX/PDF (92)
│   ├── src/
│   │   ├── data/                  # raw.py, build.py, build_deception.py, split.py, columns.py, leak.py
│   │   ├── eda/                   # eda_v1.py, eda_deception.py
│   │   ├── enrich/                # features.py, candidates.py, runner.py
│   │   ├── eval/                  # harness.py (evaluate, bootstrap_ci, paired_bootstrap_diff, log_run), baseline_t2.py
│   │   ├── mining/                # cluster.py (KMeans, GMM, Ward, HDBSCAN, IF, LOF, IQR)
│   │   ├── models/                # tier1/ (classical.py, deberta_infer.py), tier2/ (6 PP ML/DL, tune_v1.py, qwen_h2_infer.py)
│   │   ├── pipeline/              # two_tier.py (đường ống hai tầng và vùng xám A6)
│   │   ├── quality/               # dq.py (25 quy tắc CLDL, AccTEMPO), bi_metrics.py, monitoring.py (PSI/JSD/KS)
│   │   └── serve/                 # preprocess.py (normalize_text đồng nhất train = serve)
│   ├── tests/                     # 38 tệp kiểm thử tự động pytest (168 test PASS)
│   └── requirements.txt           # Danh sách thư viện đã ghim phiên bản cho máy sạch
├── 04_Data/                       # raw/ (NGUON.md), processed/v1_opspam & v1_deception (HASHES.json, row_hashes)
├── 05_Model/                      # README.md, checkpoint_lock.json và tier2/*_lock*.json (trọng số lưu trên Drive)
├── 06_Results/                    # PRE_REGISTRATION.md, so_lieu_chot.json, TEST_ACCESS_LOG.csv, nhat_ky_thuc_nghiem.csv,
│                                  # test_predictions/ và các thư mục kết quả b2 đến b8, h1_nang_cao
├── 07_Demo/                       # Kịch bản demo SYS-05 (A1-A9), lô mẫu val 28 dòng và metadata video dự phòng 09:40 (Drive)
└── 08_QuanLyNhom/                 # Biên bản họp, nhat_ky_thay_doi.md, khai_bao_cong_cu_AI.md, ThuyetMinh/
```

## Phụ lục C. Tóm tắt nhật ký thực nghiệm chính thức

Toàn bộ tiến trình thực nghiệm của nhóm được ghi vết tự động bằng hàm `src.eval.log_run` vào tệp `06_Results/nhat_ky_thuc_nghiem.csv` với tổng cộng 211 dòng chạy (gồm 88 dòng trên v1-opspam, 54 dòng trên v1-deception, 7 dòng chuyển giao chéo lĩnh vực và phần đối chứng lịch sử v0). Bảng C.1 trích lọc các mốc thực nghiệm bản v1 trọng yếu xuyên suốt từ mô hình cơ sở đến lượt kiểm thử chính thức một lần duy nhất.

*Bảng C.1. Trích yếu các mốc thực nghiệm bản v1 tiêu biểu trong `06_Results/nhat_ky_thuc_nghiem.csv`*

| Mã chạy (`run_id`) | Ngày | Phụ trách | Tầng | Mô hình / Cấu hình | Tập đánh giá | Macro-F1 |
|---|---|---|---|---|---|---:|
| `T13_baseline_t1_v1_val` | 06/12/2026 | Khánh | T1 | TF-IDF + Hồi quy logistic (mốc cơ sở T1) | val (S2) | 0,93477 |
| `T14_baseline_t2_v1_opspam_val` | 06/12/2026 | Khánh | T2 | TF-IDF + Hồi quy logistic thuần văn bản | val (OpSpam) | 0,85270 |
| `T24_lgbm_svd_sty_v1_opspam_s2_val` | 07/12/2026 | Lâm | T1 | LightGBM (SVD 128 + 12 đặc trưng văn phong) | val (S2) | 0,94766 |
| `T25_t1_deberta_v3_ce_v1_val` | 07/12/2026 | Hải | T1 | DeBERTa-v3-base + CE (seed 317) | val (S2) | 0,98151 |
| `T39_v1_opspam_pp2a_hybrid_svc_5seed_val` | 07/12/2026 | Khánh | T2 | Hybrid CalibLinearSVC (5 hạt giống) | val (OpSpam) | 0,86787 |
| `T41_t1_deberta_v3_ce_5seed_val` | 08/12/2026 | Lâm | T1 | DeBERTa-v3-base + CE (5 hạt giống) | val (S2) | 0,98095 |
| `T41_pipeline_v1_final_val` | 08/12/2026 | Lâm | Pipeline | DeBERTa-CE (seed 2026) + HybridSVC | val (3 lớp) | 0,87274 |
| `T40_t2_qwen3b_rslora_v1opspam_5seed_ens` | 08/12/2026 | Hải | T2 | Qwen2.5-3B + rsLoRA M0 (tổ hợp 5 hạt giống) | val (OpSpam) | 0,92158 |
| `T40_1_h2_m1_qwen3b_v1opspam_5seed` | 09/12/2026 | Hải | T2 | Hướng 2 M1 Gated PsyLing + CE (5 hạt giống) | val (OpSpam) | 0,92093 |
| `T40_1_c5_2tier_deberta_h2m2_cal` | 09/12/2026 | Hải | Pipeline | C5 (DeBERTa-CE + Qwen3B H2-M2 hiệu chuẩn) | val (3 lớp) | 0,90733 |
| `T51_final_test_sys-01` | 10/12/2026 | Lâm | Pipeline | SYS-01 Baseline hai tầng (LR + LR) | test (3 lớp) | 0,72741 |
| `T51_final_test_sys-02` | 10/12/2026 | Lâm | Pipeline | SYS-02 Đường ống nhẹ T41 (CE + HybridSVC) | test (3 lớp) | 0,86913 |
| `T51_final_test_sys-03_toof` | 10/12/2026 | Lâm | Pipeline | SYS-03 C5(M0 @0,530) | test (3 lớp) | 0,91861 |
| `T51_final_test_sys-04` | 10/12/2026 | Lâm | Pipeline | SYS-04 C5(M1 @0,500) | test (3 lớp) | 0,92064 |
| `T51_final_test_sys-05` | 10/12/2026 | Lâm | Pipeline | SYS-05 chính thức C5(M2_cal @0,550) | test (3 lớp) | 0,92651 |

## Phụ lục D. Nhật ký thay đổi lớn so với Thuyết minh và Kế hoạch ban đầu

Trong quá trình triển khai thực nghiệm, mọi thay đổi về dữ liệu, thiết kế chia tập và hướng nghiên cứu nâng cao đều được ghi nhận minh bạch trước khi chạy tại `08_QuanLyNhom/nhat_ky_thay_doi.md` và khóa trong `06_Results/PRE_REGISTRATION.md`. Bảng D.1 tóm tắt bốn quyết định chuyển hướng quan trọng nhất.

*Bảng D.1. Tóm tắt các thay đổi phương pháp luận trọng yếu trong quá trình thực hiện đồ án*

| Ngày | Nội dung thay đổi | Nguyên nhân kỹ thuật phát hiện trên dữ liệu thật | Ảnh hưởng và cách xử lý nhất quán |
|---|---|---|---|
| 03/12/2026 | Loại nguồn S1 Kaggle không rõ giấy phép sang bộ Hollenbeck (v0); đổi `StratifiedGroupKFold` sang chia nhóm tham lam cân bằng tầng | S1 cũ không có giấy phép và nhãn tương quan mạnh với cờ mua hàng xác thực (AUC 0,783); chia SGKF làm lệch mạnh phân bố tầng | Chặn rò rỉ nhãn ngay từ Bước 2; giảm PSI giữa val và test từ 0,127 xuống 0,0013 |
| 06/12/2026 | Chốt chuyển hẳn S1 sang OpSpam v1.4 (làm chuẩn chính) và Deception Li 2014 (đo riêng đa miền), khóa phiên bản v1 thuần văn bản 100% | Nhãn mức sản phẩm của Hollenbeck không khớp bài toán mức từng đánh giá đơn lẻ; Tầng 2 bản v0 chạm trần dưới 0,80 | Lưu trữ toàn bộ kết quả v0 vào `_v0_s1_hollenbeck/`; làm lại đồng bộ toàn bộ pipeline v1, bỏ metadata và bỏ quy tắc `VP = N`, siết trần KPI-03 từ 15% xuống 10% |
| 08/12/2026 | Đóng Hướng 1 (làm giàu bảng theo cổng G1 đến G4) có bằng chứng định lượng; hủy Task 38 và kích hoạt Hướng 2 (M0, M1 rồi M2) | Sàng lọc Task 31 và kiểm chứng Task 37 cho thấy 0/14 phép thử ghép bảng trên Transformer/LLM đạt CI95 > 0; đặc trưng cụm trên Deception học miền (`probe domain = 0,9875`) | Giữ nguyên kết quả âm làm bằng chứng khoa học; chuyển trọng tâm nâng cao sang ghép sâu có cổng 12 tín hiệu tâm lý ngôn ngữ trên Qwen2.5-3B |
| 09/12/2026 | Đóng băng `PRE_REGISTRATION.md` (SHA-256 `adf24788...`), chốt Primary `SYS-05 C5(M2_cal)` trước khi mở tập kiểm thử một lần (10/12/2026) | `M1/M2` vượt `M0` có ý nghĩa thống kê ở mức 5 hạt giống trên OpSpam, cụm C5 và chéo lĩnh vực, đạt ECE thấp nhất (0,0319) và FPR 8,81% không vượt 10% | Mở `test.parquet` đúng 1 lần duy nhất (`TEST_ACCESS_LOG.csv`), khóa kết quả tại `so_lieu_chot.json` và đối chiếu 100% trên Demo A5 |

## Phụ lục E. Khai báo sử dụng công cụ trí tuệ nhân tạo

Nhóm thực hiện tuân thủ nguyên tắc minh bạch học thuật: mọi lượt sử dụng công cụ trí tuệ nhân tạo hỗ trợ lập trình, viết kiểm thử tự động, tổng hợp tài liệu và rà soát biên tập đều được ghi nhận chi tiết theo ngày, thành viên, công cụ, phạm vi công việc và bằng chứng tự kiểm chứng độc lập tại `08_QuanLyNhom/khai_bao_cong_cu_AI.md` (78 mục khai báo xuyên suốt từ Task 2 đến hoàn thiện báo cáo cuối kỳ). Không sử dụng mô hình sinh để tạo dữ liệu huấn luyện nhân tạo hay chế tác số liệu thực nghiệm; mọi chỉ số trong báo cáo đều do mã nguồn Python thực thi trực tiếp trên dữ liệu đã khóa SHA-256 và vượt qua 168 kiểm thử tự động trên máy sạch.

*Bảng E.1. Tổng hợp khai báo sử dụng công cụ AI theo thành viên (trích yếu từ `khai_bao_cong_cu_AI.md`)*

| Thành viên | Công cụ AI hỗ trợ | Phạm vi công việc sử dụng hỗ trợ | Quy trình kiểm chứng độc lập của thành viên |
|---|---|---|---|
| Huỳnh Châu Kiệt | Antigravity (Google Gemini) | Khảo sát làm giàu (T19), khung `PRE_REGISTRATION.md` (T28, T36, T50), làm giàu Bước 5 (T30, T37), phân tích cơ chế (T49), bàn giao Demo (T54), kiểm định máy sạch (T56), script dựng báo cáo (T57) | Chạy thực thi lại script 3 lần khớp SHA-256, chạy bộ `pytest` độc lập trên bản clone và `.venv` mới hoàn toàn (168/168 PASS), đối chiếu số liệu CSV và JSON gốc |
| Huỳnh Văn Lên | Claude Code (Claude Opus) | Dựng và chia tập v0/v1 (T2, T10, T11), EDA (T12), CLDL 6 khía cạnh và AccTEMPO (T21), gom cụm và ngoại lai (T29), sàng lọc G1 đến G4 (T31), trang Làm giàu Demo (T53) | So khớp công thức với ví dụ tính tay bài giảng, kiểm tra bất biến SHA-256 trên 2 lượt chạy, tự đọc kiểm toàn bộ hình ảnh PNG và chạy `pytest` cho từng mô-đun |
| Trần Duy Khánh | Antigravity (Google Gemini) | Khung đánh giá và baseline T1/T2 (T13, T14), tái lập và tinh chỉnh Optuna 6 mô hình ML/DL T2 (T22, T32, T39), Dashboard BI CLDL (T43, T48), phân tích lỗi T2 ML/DL (T45), giám sát PSI và 6 chế độ lỗi (T46) | Thực thi trọn vẹn mọi notebook không mở tập kiểm thử, kiểm tra đối chiếu `sklearn` sai số tối đa 1e-12, xác thực SHA-256 20/20 checkpoint và kiểm render Streamlit `AppTest` |
| Vũ Đình Hải | Antigravity (Google Gemini) | Huấn luyện Transformer/LLM trên Kaggle T4 (T25, T33, T40), thiết kế và chạy Full Hướng 2 M0 đến M2 (T34, T40.1), phân tích lỗi và Integrated Gradients (T45), video Demo dự phòng (T59) | Giữ nguyên toàn bộ output notebook GPU Kaggle, đối chiếu 100% mã băm SHA-256 hơn 50 tệp trọng số và dự đoán, đọc thủ công 50 mẫu sai độc nhất và kiểm định nhiễu đối chứng |
| Ngô Bảo Lâm | Antigravity (Google Gemini) | Kiến trúc BI 7 thành phần (T27), khảo sát và mô hình T1 (T17, T18, T24, T26, T35, T41), phân tích lỗi T1/Pipeline (T45), quy đổi giá trị nghiệp vụ (T47), chấm `test` chính thức 1 lần (T51), hoàn thiện Demo A1 đến A9 (T42, T52) | Kiểm chứng DDL SQLite 7/7 bảng, xác thực 33/33 mã băm trước khi mở `test` 1 lần, kiểm khớp 54/54 độ đo A5 trong `so_lieu_chot.json` và chạy toàn bộ kiểm thử tự động |

## Phụ lục F. Tài liệu kỹ thuật và biểu đồ bổ sung

### F.1. Cách tải và chuẩn hóa bộ OpSpam và Deception

Trang gốc của tác giả OpSpam không còn truy cập được, nên nhóm tải tệp `op_spam_v1.4.zip` từ bản lưu trữ của trang đó trên Internet Archive và đối chiếu khớp 1.600 trên 1.600 dòng với một bản sao độc lập trên Kaggle sau khi chuẩn hóa chữ và số. Lớp Thật tích cực lấy từ đánh giá năm sao trên TripAdvisor [2]; lớp Thật tiêu cực lấy từ đánh giá một đến hai sao trên Expedia, Hotels.com, Orbitz, Priceline, TripAdvisor và Yelp [36].

Bộ Deception được tải dạng CSV chuẩn hóa từ Deception Archive. Tệp này không có cột lĩnh vực và cột người viết, nhưng giữ đúng thứ tự `participant_id` theo các khối liền nhau, nên nhóm gán lại lĩnh vực, cực tính và người viết theo từng khối, đối chiếu với mô tả trong bài báo gốc [22] (Bảng F.1). Bốn khối khách sạn do turker và khách viết khớp hoàn toàn với OpSpam; các khối nhà hàng và bác sĩ được xác nhận thêm bằng tỷ lệ từ khóa của lĩnh vực.

*Bảng F.1. Gán lại lĩnh vực, cực tính và người viết cho bộ Deception theo khối participant_id*

| participant_id | Số dòng | Lĩnh vực | Cực tính | Nhãn | Người viết | Xác nhận |
|---|---:|---|---|---|---|---|
| 1 đến 140 | 140 | Khách sạn | Tích cực | Giả | Nhân viên | Mô tả trong bài báo gốc |
| 141 đến 540 | 400 | Khách sạn | Tích cực | Giả | Turker | Khớp OpSpam 400/400 |
| 541 đến 940 | 400 | Khách sạn | Tích cực | Thật | Khách | Khớp OpSpam 400/400 |
| 941 đến 1080 | 140 | Khách sạn | Tiêu cực | Giả | Nhân viên | Mô tả trong bài báo gốc |
| 1081 đến 1480 | 400 | Khách sạn | Tiêu cực | Giả | Turker | Khớp OpSpam 400/400 |
| 1481 đến 1880 | 400 | Khách sạn | Tiêu cực | Thật | Khách | Khớp OpSpam 400/400 |
| 1881 đến 2080 | 200 | Bác sĩ | Tích cực | Thật | Khách | 96% có từ khóa y khoa |
| 2081 đến 2436 | 356 | Bác sĩ | Tích cực | Giả | Turker hoặc nhân viên | 98% có từ khóa y khoa |
| 2437 đến 2636 | 200 | Nhà hàng | Tích cực | Thật | Khách | 91% có từ khóa nhà hàng |
| 2637 đến 2836 | 200 | Nhà hàng | Tích cực | Giả | Turker hoặc nhân viên | 94% có từ khóa nhà hàng |

### F.2. So sánh các cách điền khuyết cột polarity của S2

Mức rò rỉ được đo bằng AUC của mô hình hồi quy logistic chỉ học từ cột `polarity` (mã one-hot, kiểm định chéo 5 fold) trên tập huấn luyện V2; AUC 0,5 nghĩa là không có lối tắt.

*Bảng F.2. So sánh các cách điền khuyết cột polarity của S2*

| Cách | Completeness | AUC đoán nguồn | AUC đoán AI/Người | Tỷ lệ tích cực ở S2 |
|---|---:|---:|---:|---:|
| Không điền | 0,8388 | 1,000 | 0,531 | Không áp dụng |
| Giá trị phổ biến nhất | 1,0000 | 0,741 | 0,515 | 1,00 |
| Hằng số "(không có)" | 1,0000 | 1,000 | 0,531 | 0,00 |
| Rút ngẫu nhiên từ phân phối S1 | 1,0000 | 0,481 | 0,493 | 0,50 |
| Suy từ số sao (4 đến 5 sao tích cực, 1 đến 2 sao tiêu cực, 3 sao rút ngẫu nhiên) | 1,0000 | 0,667 | 0,507 | 0,85 |
| Chặn ở đầu vào mô hình | Không áp dụng | 0,500 | 0,500 | Không áp dụng |

Điền hằng số nâng Completeness lên 1,00 nhưng không giảm rò rỉ, vì giá trị điền vào trở thành chỉ báo nguồn mới. Rút ngẫu nhiên từ phân phối S1 xóa được rò rỉ nhưng gán cực tính sai nghĩa cho S2. Suy từ số sao giữ được nghĩa nhưng còn AUC 0,667, vì 85% đánh giá S2 có bốn đến năm sao trong khi OpSpam cân bằng 50/50. Nhóm chọn suy từ số sao để báo cáo và tách kết quả theo cực tính, đồng thời chặn cột ở đầu vào mô hình nên mức rò rỉ tại đầu vào bằng 0,5 bất kể cách điền.

### F.3. Chất lượng dữ liệu theo lô giả lập

Dữ liệu không có trục thời gian nạp, nên nhóm chia bộ v1-opspam thành 10 lô theo thứ tự `review_id` để minh họa cách giám sát chất lượng theo lô cho trang BI (Hình F.1). Do `review_id` của S1 đứng trước S2, lô đầu gồm OpSpam và phần đầu S2, các lô sau chỉ có S2. Chênh lệch Completeness và Consistency giữa lô đầu và các lô sau vì thế phản ánh khác biệt nguồn chứ không phải chất lượng trôi theo thời gian.

![Hình F.1. Điểm chất lượng dữ liệu theo 10 lô giả lập của bộ v1-opspam](../../06_Results/b4_cldl/v1_opspam/cldl_theo_lo_gia_lap.png)

### F.4. Chất lượng dữ liệu của bộ Deception

Bộ Deception được đo bằng cùng bộ quy tắc và cùng hàm với bộ v1-opspam (Bảng F.3).

*Bảng F.3. Điểm chất lượng dữ liệu sáu khía cạnh của bộ Deception theo phiên bản*

| Phiên bản | Số dòng | Completeness | Uniqueness | Timeliness | Validity | Accuracy | Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 (thô) | 2.836 | 1,0000 | 0,9986 | 0,0000 | 0,9900 | 0,9697 | 1,0000 |
| V1 (chuẩn hóa văn bản) | 2.836 | 1,0000 | 0,9986 | 0,0000 | 0,9999 | 0,9697 | 1,0000 |
| V2 (khử trùng) | 2.832 | 1,0000 | 1,0000 | 0,0000 | 0,9999 | 0,9696 | 0,9934 |

Tỷ lệ dòng bị confident learning nghi sai nhãn là 5,1% (86 trên 1.701 dòng huấn luyện), gấp đôi phần OpSpam của Tầng 2 (2,4%), tập trung ở lớp Thật của nhà hàng và bác sĩ (10,8%), hai lĩnh vực chỉ có 120 dòng Thật trong tập huấn luyện. Ngoài ra 26% dòng khách sạn lớp Giả thiếu tên khách sạn (đều là đánh giá do nhân viên viết) trong khi lớp Thật không thiếu dòng nào, nên việc thiếu cột `entity` cũng là chỉ báo nhãn và cột này bị cấm.

### F.5. Biểu đồ bổ sung cho Chương 3, 5 và 6

Nhằm giữ độ dài thân bài chính trong giới hạn 30 đến 50 trang, năm biểu đồ chi tiết được trình bày bổ sung tại đây. Ba biểu đồ phục vụ Chương 5 gồm phân tích TreeSHAP và tầm quan trọng hoán vị trên LightGBM Tầng 1 (Hình F.2), kết quả kiểm định nhiễu đối chứng kết hợp Integrated Gradients trên nhánh Transformer và Hướng 2 (Hình F.3), và biểu đồ đối chứng đầy đủ ba mức M0, M1, M2 của Hướng 2 trên cả hai bộ kiểm chuẩn và ghép cụm C5 (Hình F.4). Hai biểu đồ còn lại là mặt phẳng chẩn đoán AccTEMPO cho mục 3.3 (Hình F.5) và PSI theo lô, khách sạn và lĩnh vực cho mục 6.3 (Hình F.6).

![Hình F.2. Tầm quan trọng đặc trưng văn phong theo TreeSHAP và hoán vị của mô hình LightGBM Tầng 1](../../06_Results/b7_danh_gia/id45_outputs/t45_lgbm_treeshap_summary.png)

![Hình F.3. Kiểm định tầm quan trọng hoán vị kèm hai cột nhiễu đối chứng trên H2-M2 và giải thích cục bộ Integrated Gradients trên DeBERTa-v3](../../06_Results/b7_danh_gia/id45_t2_llm_outputs/t45_llm_explainability_ig_perm.png)

![Hình F.4. Đối chứng từng thành phần Hướng 2 từ M0 sang M1 và M2 trên tập thẩm định và ghép đường ống C5](../../06_Results/h1_nang_cao/huong2_full/t40_1_huong2_ablation_m0_m1_m2.png)

![Hình F.5. Mặt phẳng chẩn đoán AccTEMPO của Tầng 2 qua ba phiên bản dữ liệu V0, V1 và V2](../../06_Results/b4_cldl/v1_opspam/acctempo_mat_phang_chan_doan.png)

![Hình F.6. Kết quả đo PSI đặc trưng văn bản qua mười lô giả lập, bốn khách sạn và ba lĩnh vực](../../06_Results/b8_giam_sat/t46_psi_batches_and_hotels.png)

### F.6. Bảng công thức toán học đầy đủ của các nhóm độ đo đánh giá

Nhằm giúp người đọc tra cứu công thức định lượng tương ứng với Bảng 2.3 tại Chương 2 mà không làm gián đoạn mạch lý thuyết chính, Bảng F.4 tổng hợp biểu thức toán học của các nhóm độ đo đánh giá chất lượng mô hình phân loại, hiệu chuẩn xác suất, phân cụm không giám sát và giám sát độ trôi vận hành.

*Bảng F.4. Công thức toán học chi tiết của các độ đo đánh giá sử dụng trong đồ án*

| Độ đo | Biểu thức toán học | Ý nghĩa và ngưỡng mục tiêu |
|---|---|---|
| Precision, Recall, F1 lớp c | P_{c} = TP_{c} / (TP_{c} + FP_{c}), R_{c} = TP_{c} / (TP_{c} + FN_{c}), F1_{c} = 2 · P_{c} · R_{c} / (P_{c} + R_{c}) | Cân bằng giữa độ chính xác dự báo và độ phủ từng lớp |
| Macro-F1 (C lớp) | Macro-F1 = (1 / C) · Σ_{c=1..C} F1_{c} | Độ đo chính cân bằng giữa 3 lớp (T1, T2, Pipeline) |
| PR-AUC (Average Precision) | AP = Σ_{k} (R_{k} − R_{k−1}) · P_{k} | Đánh giá khả năng xếp hạng khi mất cân bằng lớp |
| ROC-AUC | AUC = ∫_{0}^{1} TPR(FPR) d(FPR) | Xác suất xếp hạng mẫu dương cao hơn mẫu âm |
| FPR (Tỷ lệ tố oan) | FPR = FP / (FP + TN) | Ràng buộc nghiệp vụ KPI-03: FPR ≤ 10% |
| Matthews Correlation (MCC) | MCC = (TP · TN − FP · FN) / √((TP + FP)(TP + FN)(TN + FP)(TN + FN)) | Đánh giá cân đối cả bốn ô ma trận nhầm lẫn |
| Expected Calibration Error (ECE) | ECE = Σ_{m=1..M} (n_{m} / N) · abs(acc(B_{m}) − conf(B_{m})) | Độ lệch giữa xác suất dự báo và tần suất đúng thực tế (n_{m} là số mẫu trong khoảng B_{m}) |
| Brier Score | Brier = (1 / N) · Σ_{i=1..N} (p_{i} − y_{i})^{2} | Sai số bình phương trung bình của xác suất dự báo |
| Silhouette Score | s(i) = (b(i) − a(i)) / max(a(i), b(i)) | Độ tách biệt cụm không giám sát trong [-1, 1] |
| Population Stability Index (PSI) | PSI = Σ_{b=1..B} (q_{b} − p_{b}) · ln(q_{b} / p_{b}) | Đo trôi phân phối: dưới 0,10 là ổn định, từ 0,25 là cảnh báo đỏ |
| Jensen-Shannon Divergence (JSD) | JSD(P, Q) = 0,5 · KL(P, M) + 0,5 · KL(Q, M), với M = 0,5 · (P + Q) | Độ lệch phân phối xác suất đối xứng, bị chặn trong [0, ln 2] |
