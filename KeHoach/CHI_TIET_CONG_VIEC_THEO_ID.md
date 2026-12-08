# CHI TIẾT CÔNG VIỆC THEO ID — ĐỒ ÁN DS317, NHÓM 4

> Tài liệu nội bộ. Quy tắc chung đầy đủ ở `README.md`. ID khớp 1–1 với sheet **Công việc theo tuần** trong `08_QuanLyNhom/PhanCong/PhanCong_DS317_Nhom4.xlsx` và với plan `KE_HOACH_DO_AN_DS317.md`. Khi đổi task, sửa plan + bảng phân công rồi sinh lại file này; không sửa tay riêng file này.

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Đã chính thức thay S1 cũ (`v0-s1-hollenbeck`, đã khóa tag `v0-s1-hollenbeck`) bằng hai benchmark Tầng 2 **đo riêng như Mohawesh et al. (2021, 2024)**: **S1a = OpSpam v1.4** (`v1_opspam`, benchmark chính, chia `12/4/4` khách sạn) và **S1b = Deception** (`v1_deception`, Li et al. 2014 — khách sạn, nhà hàng, bác sĩ). **Task 02, 04, 10, 11, 12 cho cả hai bộ đã hoàn thành và khóa split trên `main`.** S2 (Salminen 2022) giữ nguyên `split`/`fold`. Khi làm lại task của mình trên dữ liệu mới, **bắt buộc tạo branch mới từ `main` và xóa sạch (hoặc chuyển sang `_v0_s1_hollenbeck/`) các file cũ / file sai quy trình của chính task đó** để tránh conflict và nạp nhầm số liệu cũ (xem `CONTRIBUTION.md` mục *Quy tắc đổi bộ dữ liệu* #12).
> - **Đã chốt 05/12/2026** (Lên, theo ủy quyền của Kiệt): 4 vấn đề thiết kế và các quyết định thêm ở `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md` mục 1 "Quyết định" — Tầng 1 chỉ train S2 và bắt buộc chuẩn hoá khoảng trắng; bỏ bản "văn bản + metadata"; chia phương án B (test = fold Ott 3, val = fold Ott 1); giữ split S2; bootstrap theo dòng phân tầng khách sạn × nhãn × cực tính. Quyết định ở đó ưu tiên hơn các khối `[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]` bên dưới nếu lệch nhau.
> - Deception chứa trọn 1.600 dòng OpSpam, nên hai bộ **không bao giờ gộp để học**, và **không train trên bộ này rồi chấm trên bộ kia** (trừ thí nghiệm chéo lĩnh vực ở task 32, chỉ chấm trên phần nhà hàng và bác sĩ).
> - Các khối có nhãn trên trong file này **thay thế** phần tương ứng của task. Phần gốc giữ lại để đối chiếu.
> - Kế hoạch tổng: `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`. Quy định: `CONTRIBUTION.md`, mục "Quy tắc đổi bộ dữ liệu".
> - **Trạng thái đồng bộ (06/12/2026):** Đã đồng bộ `README.md`, `CONTRIBUTION.md`, `KeHoach/KE_HOACH_DO_AN_DS317.md` (mục 0), `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`, `08_QuanLyNhom/nhat_ky_thay_doi.md`, `04_Data/processed/README.md` và toàn bộ khối trong file này. Riêng file Excel `PhanCong_DS317_Nhom4.xlsx` chưa sinh lại — thành viên ưu tiên đọc file này và `README.md`.

## Cách dùng

- Tìm việc của mình ở **mục 1** (theo người), rồi đọc chi tiết ở **mục 3** (theo tuần).
- **Cần kết quả của**: ID phải xong trước khi bắt đầu; `--` là làm được ngay.
- **Kết quả dùng cho**: ID đang chờ việc này; sắp trễ thì báo nhóm.
- **Xong khi**: tiêu chí để đổi Trạng thái sang *Xong* trong bảng phân công, kèm link minh chứng.
- Kiệt là nhóm trưởng. Việc "Cả nhóm" thì mỗi người làm phần của mình.

## Quy tắc chung (áp dụng cho mọi ID, xem plan mục 16)

1. Đọc dữ liệu chỉ qua `load_split(name)`; **không chia lại tập** sau task 11. Ngoại lệ duy nhất: đổi bộ dữ liệu đã được Kiệt duyệt theo `CONTRIBUTION.md`, mục "Quy tắc đổi bộ dữ liệu" (chia lại đúng 1 lần, khoá hash mới).
2. Mọi đặc trưng hoặc mô hình có học tham số chỉ fit trên train (OOF theo cột `fold`). Chọn mô hình, siêu tham số, τ trên OOF/val.
3. **Không ai mở test**, trừ Lâm ở task 51, đúng 1 lần.
4. Mỗi con số và mỗi lượt huấn luyện có **notebook chạy hết, giữ nguyên output**; huấn luyện lưu checkpoint định kỳ + tốt nhất, khoá SHA-256 vào `05_Model/checkpoint_lock.json`.
5. Mỗi lượt chạy ghi 1 dòng `06_Results/nhat_ky_thuc_nghiem.csv`. Số không có notebook và nhật ký thì không đưa vào báo cáo, slide, demo.
6. Code nằm trong `03_SourceCode/src/`; notebook chỉ gọi `src`, không chép logic. Không dùng đường dẫn tuyệt đối.
7. Dùng công cụ AI thì ghi `08_QuanLyNhom/khai_bao_cong_cu_AI.md`.
8. **Seed: mọi thứ dùng 317** (chia tập, fold, huấn luyện, Optuna, bootstrap, KMeans/GMM/IsolationForest/UMAP, MinHash, xáo trộn, tăng cường). Ngoại lệ: các lượt **chạy 5 seed** đo ổn định dùng 2026–2030; dữ liệu sinh bằng LLM qua CLI (không đặt seed được) thì sinh một lần rồi đóng băng bằng SHA-256. Đọc seed từ `configs/seeds.yaml`; chỗ nào không áp được thì báo Kiệt trước khi chạy.
9. **Notebook GV** (`TaiLieu/NotebookGV/`, xem README ở đó): task có dòng "Notebook GV" thì đọc các mục đó trước khi làm; công thức (độ đo CLDL, AccTEMPO, PSI, Silhouette…) phải khớp notebook GV; tái dùng hàm thì ghi nguồn trong docstring.

## 1. Việc theo người

| Người | Số việc | ID |
|---|---|---|
| Lên | 10 | 2, 4, 10, 11, 12, 21, 29, 31, 38, 53 |
| Khánh | 10 | 5, 14, 15, 22, 27, 32, 39, 43, 46, 48 |
| Hải | 9 | 6, 7, 16, 23, 25, 33, 34, 40, 59 |
| Lâm | 11 | 13, 17, 18, 24, 26, 35, 41, 42, 47, 51, 52 |
| Kiệt | 14 | 3, 8, 9, 19, 20, 28, 30, 36, 37, 44, 49, 50, 54, 56 |
| Cả nhóm | 11 | 1, 45, 55, 57, 58, 60, 61, 62, 63, 64, 65 |

## 2. Chuỗi phụ thuộc dài nhất (đường găng)

Trễ bất kỳ ID nào dưới đây là trễ cả đồ án:

**2** (Lên) → **10** (Lên) → **11** (Lên) → **13** (Lâm) → **14** (Khánh) → **21** (Lên) → **29** (Lên) → **30** (Kiệt) → **37** (Kiệt) → **50** (Kiệt) → **51** (Lâm) → **55** (Cả nhóm) → **57** (Cả nhóm) → **60** (Cả nhóm) → **61** (Cả nhóm) → **62** (Cả nhóm)

Ngoài ra, task **11** (khoá split) và **13** (harness đánh giá) có nhiều việc chờ nhất: task 11 được 6 việc dùng, task 13 được 6 việc dùng.

## 3. Chi tiết theo tuần

### T0 — Khởi động (02–06/12/2026)

Mốc nghiệm thu: *Cây thư mục và repo; dữ liệu thô có hash*

#### [1] Đọc plan; điền tên vào sheet Phân công; tạo nhóm chat và chốt lịch họp

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** Sheet Phân công đã điền
- **Mục plan:** 5, 20
- **Cần kết quả của:** --
- **Kết quả dùng cho:** 9
- **Các bước:**
  1. **Đọc plan trước buổi họp đầu**
     - Mỗi người đọc hết `KE_HOACH_DO_AN_DS317.md` và file này.
     - Ghi câu hỏi chưa rõ vào nhóm chat, đánh số để buổi họp trả lời lần lượt.
  2. **Phân vai (đã chốt)**
     - Lên: dữ liệu, CLDL, phân tích; Khánh: Tầng 2 ML/DL, kiến trúc và BI, giám sát; Hải: Tầng 2 Transformer/LLM; Lâm: Tầng 1, tích hợp, đánh giá, demo; Kiệt: nhóm trưởng, làm giàu.
     - Mở `PhanCong_DS317_Nhom4.xlsx`, sheet Phân công, điền MSSV và email vào ô vàng.
  3. **Công cụ làm việc**
     - Tạo nhóm chat; chốt giờ họp cố định mỗi tuần (ví dụ 20:00 Chủ nhật).
     - Mỗi người tạo/kiểm tra tài khoản Kaggle đã xác minh số điện thoại (bắt buộc để dùng GPU), tài khoản GitHub; gửi username cho Kiệt để được mời vào repo.
- **Xong khi:** Sheet Phân công đủ MSSV; có lịch họp; Kiệt đã nhận đủ username GitHub và Kaggle.

#### [2] Tải 2 nguồn thô (S1 Amazon labelled, S2 Salminen 2022); kiểm tra giấy phép và nguồn gốc nhãn Giả của S1; đếm lại số dòng/cột

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thay bước 1–4 như sau.
> 1. **S1 mới = OpSpam v1.4.** Tải `op_spam_v1.4.zip` từ bản lưu Internet Archive của trang tác giả (`myleott.com`, trang gốc đã 404). Đã tải: `04_Data/raw/ott_opspam_v1.4/`, SHA-256 `e3a61b3709ccaca842aeec7f525e273988cf3b1bab35151712cf89759a6724fa`, giấy phép CC BY-NC-SA 3.0 (file `LICENSE` trong zip). Bản Kaggle `deceptive-opinion.csv` chỉ dùng đối chiếu (1.600/1.600 dòng khớp sau chuẩn hoá chữ–số), không làm nguồn chính.
> 2. **S1b = Deception (Li et al. 2014)** chỉ cấp theo yêu cầu: Lên gửi email xin tác giả đầu (Jiwei Li). Khi nhận được: thêm vào `NGUON.md` (link, ngày, SHA-256, điều kiện dùng của tác giả) làm benchmark thứ hai, **không thay** OpSpam. Kiểm bằng hash văn bản rằng phần Hotel-Turker và Hotel-Customer trùng đúng 1.600 dòng OpSpam.
> 3. **S2 giữ nguyên**: link, giấy phép, SHA-256 như `NGUON.md` hiện tại.
> 4. **Notebook `00_kiem_tra_du_lieu_tho.ipynb`** đếm: 2 cực tính × 2 lớp × 5 fold × 20 khách sạn (mỗi khách sạn đúng 20 review mỗi ô); 4 văn bản trùng chính xác (đều ở ô tiêu cực–thật, cùng khách sạn: monaco 17/20, affinia 14/19, omni 10/13, omni 5/9).
> 5. **Đoạn kết luận về nhãn** (thay bước 4 cũ về VP): Giả = review do người trên Amazon Mechanical Turk viết theo yêu cầu; Thật = review 5 sao trên TripAdvisor (tích cực, Ott 2011) và review 1–2 sao từ nhiều trang đặt phòng (tiêu cực, Ott 2013). Nhãn ở mức từng review, đúng bài toán. Ghi giới hạn: dữ liệu dàn dựng, chỉ khách sạn Chicago, tỷ lệ 50/50 khác thực tế.
> - **Xong khi:** `NGUON.md` mới có SHA-256 và giấy phép của OpSpam và S2; notebook 00 có output; có đoạn kết luận nhãn; đã gửi email xin Deception. Phần Deception bổ sung sau, không chặn task 10.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 04_Data/raw/NGUON.md + SHA-256 file thô
- **Mục plan:** 3.1
- **Cần kết quả của:** --
- **Kết quả dùng cho:** 10
- **Các bước:**
  1. **Tải dữ liệu gốc**
     - S1: bộ Amazon có nhãn Thật/Giả (`Amazon_Reviews.txt`). S2: fake reviews dataset của Salminen et al. (2022).
     - Tải từ trang nguồn gốc, **không** lấy file đã xử lý trong `Đồ án cũ/`.
     - Đặt vào `04_Data/raw/` (thư mục này không commit lên git, chỉ để trên Drive).
  2. **Ghi nguồn**
     - Tạo `04_Data/raw/NGUON.md`: tên bộ dữ liệu, link, giấy phép, ngày tải, trích dẫn bài gốc.
     - Tính SHA-256 từng file (`hashlib.sha256` trong Python, hoặc `Get-FileHash` trên PowerShell) và ghi vào `NGUON.md`.
  3. **Đếm lại bằng code**
     - Tạo notebook `notebooks/00_kiem_tra_du_lieu_tho.ipynb`.
     - Đọc từng file, in số dòng, số cột, tên cột, kiểu dữ liệu, số ô trống mỗi cột, phân bố nhãn.
     - Chạy hết, **giữ nguyên output**, commit notebook.
  4. **Tìm hiểu nhãn Giả của S1 được tạo thế nào**
     - Đọc bài báo/trang mô tả của S1: nhãn do người gán, do bộ lọc của sàn, hay suy từ VERIFIED_PURCHASE (VP)?
     - Trong notebook, lập bảng chéo LABEL × VP. Nếu một giá trị VP gần như chỉ đi với một nhãn thì ghi rõ đây là dấu hiệu rò nhãn.
     - Viết 1 đoạn kết luận vào `NGUON.md`.
- **Xong khi:** Hai file thô có hash trong `NGUON.md`; notebook đếm dòng/cột/nhãn có output; có đoạn kết luận về nguồn gốc nhãn S1.
- **Lưu ý:** Nếu nhãn S1 suy ra từ VP: báo cả nhóm ngay, vì Tầng 2 phải luôn báo cáo bản chỉ văn bản (mục 3.1).

#### [3] Tạo repo GitHub riêng tư và thư mục Drive; đẩy cây thư mục; dựng khung src/ (paths, config, logger), requirements.txt, .gitignore; mời cả nhóm

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Kiệt quyết định giữ repo và Drive hiện tại hay tạo mới (xem kế hoạch mục 3). Nếu giữ: gắn tag `v0-s1-hollenbeck` ở `main` trước khi dọn, mở PR dọn artifact S1 cũ theo quy tắc đổi tên (mục 13 của CONTRIBUTION). Trên Drive: thêm `04_Data/raw/ott_opspam_v1.4/`, chuyển dữ liệu S1 cũ vào thư mục `_v0_s1_hollenbeck/`, không xoá.

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** Repo GitHub; Drive; 03_SourceCode/src/
- **Mục plan:** 15, 16, 20
- **Cần kết quả của:** --
- **Kết quả dùng cho:** 10, 13, 14
- **Các bước:**
  1. **Repo và Drive**
     - Tạo repo GitHub **riêng tư** (ví dụ `ds317-nhom4`), mời 4 thành viên quyền Write.
     - Tạo thư mục Drive chung `DS317_Nhom4/` với `04_Data/raw/` và `05_Model/` (chứa file lớn), chia quyền Editor cho cả nhóm.
  2. **Cây thư mục**
     - Tạo đúng cây ở plan mục 15; thư mục rỗng đặt file `.gitkeep` để git giữ lại.
     - Commit đầu tiên: "Khởi tạo cây thư mục".
  3. **Khung `03_SourceCode/src/`**
     - Tạo các thư mục package: `data`, `quality`, `eda`, `mining`, `enrich`, `models/tier1`, `models/tier2`, `pipeline`, `eval`, `monitor`, `serve`; mỗi thư mục có `__init__.py` rỗng; thêm `src/__init__.py`.
     - `src/paths.py`: `ROOT = Path(__file__).resolve().parents[2]` (trỏ về `DoAnFinal/`), cùng các hằng `DATA`, `RESULTS`, `MODEL`.
     - `src/config.py`: hàm `load_config(name)` đọc `configs/<name>.yaml`.
     - `src/logger.py`: hàm `get_logger(name)` dùng chung định dạng log.
     - `configs/seeds.yaml`: `default: 317` (dùng cho mọi thứ) và `stability: [2026, 2027, 2028, 2029, 2030]` (chỉ cho lượt chạy 5 seed). Viết hàm `src.config.seed()` trả về 317 để mọi code gọi, không gõ số trực tiếp.
  4. **Môi trường**
     - `requirements.txt` ghim phiên bản (ví dụ `pandas==2.2.*`, `scikit-learn==1.5.*`, `lightgbm`, `torch`, `transformers`, `optuna`, `streamlit`, `datasketch`, `cleanlab`, `pytest`).
     - `.gitignore`: `04_Data/raw/`, `*.pt`, `*.bin`, `*.safetensors`, `.env`, `__pycache__/`, `.ipynb_checkpoints/`.
     - `03_SourceCode/README.md`: cách tạo môi trường, cài thư viện, chạy notebook từ thư mục `03_SourceCode`.
  5. **Thử trên máy khác**
     - Nhờ 1 thành viên clone, cài, chạy `python -c "import src.paths; print(src.paths.ROOT)"`.
- **Xong khi:** Cả nhóm clone được; cài `requirements.txt` không lỗi; lệnh import `src.paths` in đúng đường dẫn.

#### [4] Điền ≥ 3 bài vào Plan.xlsx (nguồn dữ liệu S1/S2, CLDL)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thay bài nguồn S1 cũ bằng Ott et al. (2011, ACL), Ott et al. (2013, NAACL) và Li et al. (2014, ACL). Giữ Salminen et al. (2022) và bài CLDL.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** BaiTap/01_KhaoSatTongQuan/Plan.xlsx
- **Mục plan:** 6.0, 13 (BT 1)
- **Cần kết quả của:** --
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Chọn bài**
     - Bài gốc công bố S1; bài Salminen et al. (2022) của S2; ≥ 1 bài về đo CLDL (ví dụ TEMPO-DQ, Nguyen et al.).
  2. **Điền `BaiTap/01_KhaoSatTongQuan/Plan.xlsx`**
     - Theo đúng 6 sheet đang có; mỗi bài ghi: tên, năm, nơi công bố, loại (kinh điển/công nghệ), trạng thái "mới", tóm tắt 2–3 câu.
     - Lấy BibTeX từ Google Scholar, kiểm theo `Instruction-Review-Ref.md`.
- **Xong khi:** ≥ 3 bài trong Plan.xlsx đủ cột, có BibTeX.

#### [5] ≥ 4 bài kinh điển Tầng 2 (review giả do người viết), nhánh ML/DL, vào Plan.xlsx

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** BaiTap/01_KhaoSatTongQuan/Plan.xlsx
- **Mục plan:** 6.0, 6.2
- **Cần kết quả của:** --
- **Kết quả dùng cho:** 15
- **Các bước:**
  1. **Tìm bài kinh điển Tầng 2 (review giả do **người** viết)**
     - Gợi ý: Jindal & Liu (2008), Ott et al. (2011), Mukherjee et al. (2013); tìm thêm qua "opinion spam detection", "deceptive review detection".
     - Nhánh của Khánh: phương pháp đặc trưng thủ công, SVM, NB, CNN/LSTM.
  2. **Ghi vào Plan.xlsx**
     - Mỗi bài: dữ liệu dùng, phương pháp, kết quả chính, loại = kinh điển, trạng thái = mới.
     - Nhắn Hải danh sách để không trùng.
- **Xong khi:** ≥ 4 bài kinh điển nhánh ML/DL trong Plan.xlsx, không trùng Hải.

#### [6] ≥ 4 bài kinh điển Tầng 2 (review giả do người viết), nhánh Transformer/LLM, vào Plan.xlsx

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** BaiTap/01_KhaoSatTongQuan/Plan.xlsx
- **Mục plan:** 6.0, 6.2
- **Cần kết quả của:** --
- **Kết quả dùng cho:** 16
- **Các bước:**
  1. **Tìm bài kinh điển Tầng 2 nghiêng về biểu diễn ngôn ngữ**
     - Các bài đầu tiên dùng word embedding, BERT, RoBERTa cho phát hiện review giả.
     - Đối chiếu danh sách với Khánh để không trùng.
  2. **Ghi vào Plan.xlsx**
     - Như task 5: dữ liệu, phương pháp, kết quả, loại, trạng thái.
- **Xong khi:** ≥ 4 bài kinh điển nhánh Transformer/LLM trong Plan.xlsx.

#### [7] Chuyển 9 bài trong Tài nguyên/paper và các bài đã tái lập ở đồ án cũ vào Plan.xlsx, đánh dấu "đã có" (Tầng 1)

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** BaiTap/01_KhaoSatTongQuan/Plan.xlsx
- **Mục plan:** 6.0, 6.3
- **Cần kết quả của:** --
- **Kết quả dùng cho:** 17
- **Các bước:**
  1. **Chuyển bài có sẵn**
     - 9 PDF trong `Tài nguyên/paper/`: 5 bài ở `2 nhãn AI và Human real/`, 4 bài ở `3 nhãn/`.
     - Mỗi bài một dòng trong Plan.xlsx, trạng thái "đã có", gắn "Tầng 1".
  2. **Bài đã tái lập ở đồ án cũ**
     - CoCoNUTS/CoCoDet, DeBERTaV3, DistilBERT, các mô hình cổ điển, đề xuất 2 tầng của Zhao et al.
     - Ghi thêm cột đường dẫn tới code cũ (lấy từ bảng mục 6.3) để Lâm rà soát nhanh.
- **Xong khi:** Plan.xlsx có đủ bài Tầng 1 đã có, mỗi bài có đường dẫn code cũ nếu có.

#### [8] ~~Bắt đầu bảng khảo sát các cách làm giàu; đưa vào Plan.xlsx~~ *(Đã bỏ — gộp vào Task 19 theo quyết định của nhóm trưởng 03/12/2026)*

- **Trạng thái:** Đã gộp trọn vẹn vào **Task 19** (`06_Results/h1_nang_cao/khao_sat_lam_giau.md`). Không cần thực hiện riêng.

#### [9] Khung Thuyết minh 13 mục; chốt ngày báo cáo chính thức

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Phần dữ liệu của Thuyết minh: S1 = OpSpam (khách sạn, nhãn vàng từng review); bỏ VP, rating, ngày, sản phẩm khỏi mô tả S1; nêu giới hạn lệch lĩnh vực (lớp AI là sản phẩm Amazon).

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** 08_QuanLyNhom/ThuyetMinh/ (bản khung)
- **Mục plan:** 2, 13 (BT 4)
- **Cần kết quả của:** 1
- **Kết quả dùng cho:** 20
- **Các bước:**
  1. **Khung Thuyết minh**
     - Lấy mẫu 13 mục trong `ThucHanh/` (Lab 3), tạo file trong `08_QuanLyNhom/ThuyetMinh/`.
     - Dưới mỗi mục ghi tên người viết và hạn (cuối T1).
  2. **Điền sẵn từ plan**
     - Bối cảnh doanh nghiệp (mục 2.1), 5 thành phần bài toán (mục 2.2), hàm f(x) và tham số τ₁, τ₂ (mục 2.3).
  3. **Chốt ngày báo cáo chính thức**
     - Hỏi lịch lớp, chốt ngày; nếu khác T8 thì dời các mốc T6–T8 trong bảng phân công và báo cả nhóm.
- **Xong khi:** File khung đủ 13 mục, mỗi mục có người viết; ngày báo cáo đã chốt.

### T1 — Dữ liệu + bài toán (07–13/12/2026)

Mốc nghiệm thu: *Split đã khoá hash; Thuyết minh v1; baseline trên val*

#### [10] build_dataset: lược đồ hợp nhất, khử trùng (chính xác + gần trùng), audit rò lối tắt (s_leak)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thay bước 1, 2, 4, 5:
> 1. **Đọc**: duyệt 1.600 file `.txt` (cấu trúc `<cực tính>/<lớp>/fold<k>/<d|t>_<khách sạn>_<số>.txt`), kiểm SHA-256 file zip khớp `NGUON.md`.
> 2. **Lược đồ hợp nhất mới**: `review_id`, `text`, `source` (S1/S2), `domain` (hotel/product), `polarity` (pos/neg, chỉ S1), `entity` (tên khách sạn cho S1; category cho S2), `writer_type` (turker/customer cho S1; nhân viên nếu dùng Deception), `ott_fold` (1–5, chỉ S1), các cột S2 giữ nguyên. S1 để trống rating, VP, ngày, sản phẩm.
> 2a. **Cột `benchmark`** ∈ {`opspam`, `deception`, `s2`}. Mỗi benchmark Tầng 2 ra một file riêng (`dataset_t10_opspam.parquet`, sau này `dataset_t10_deception.parquet`); dòng Deception trùng OpSpam giữ thêm cột `opspam_review_id` để truy vết. `domain` của Deception gồm hotel/restaurant/doctor; `writer_type` thêm `employee`.
> 3. **Hợp lệ**: đủ 1.600 file, mỗi ô khách sạn × cực tính × lớp đúng 20; văn bản UTF-8 không rỗng.
> 4. **Khử trùng**: bỏ bản sau trong 4 cặp trùng chính xác (còn 1.596 dòng S1); gần trùng MinHash như cũ, trong S1 và giữa S1–S2.
> 5. **Nhãn**: `y_t2` = Giả (MTurk) / Thật (customer) cho S1; `y_t1` = Người cho S1; `y_3lop` cho S1 và S2-CG như cũ.
> 6. **`s_leak` mới**: thêm `domain`, `polarity`, `entity`, độ dài, dấu câu cuối, xuống dòng, số câu. Đo cả đoán `y_t1`, `source` (lường trước `domain` ≈ 1, tức lối tắt lĩnh vực ở tập 3 lớp) và đoán `y_t2` trong S1.
> - **Xong khi:** chạy 2 lần cùng hash; `dataset_t10.parquet` mới; log hợp lệ, log trùng, `s_leak.csv` mới.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** scripts/00_build_dataset.py; bảng s_leak
- **Mục plan:** 3.2, 3.3, 3.4
- **Notebook GV:** C4 §4.2 (rule engine 6 loại điều kiện), §5.4 (probe s_leak bằng Macro-AUC); C5 §4.2 (làm sạch có cách ly); C7 §7.3 (kiểm rò rỉ trước khi huấn luyện)
- **Cần kết quả của:** 2, 3
- **Kết quả dùng cho:** 11
- **Các bước:**
  1. **Đọc và chuẩn hoá**
     - Viết `scripts/00_build_dataset.py`; mỗi bước là một hàm trong `src/data/`.
     - Đọc 2 file thô, kiểm SHA-256 khớp `NGUON.md` (lệch thì dừng).
     - Đổi tên cột về lược đồ hợp nhất mục 3.3; cột nguồn không có thì để trống; thêm `source` = S1/S2 và `review_id` duy nhất.
  2. **Kiểm tra hợp lệ**
     - rating ∈ {1..5}; VP ∈ {Y, N}; văn bản UTF-8, không rỗng; nhãn thuộc tập cho phép.
     - Dòng vi phạm: ghi vào `log_invalid.csv` kèm lý do, không xoá im lặng.
  3. **Khử trùng**
     - Trùng chính xác: so văn bản sau khi chuẩn hoá khoảng trắng và chữ thường.
     - Gần trùng: MinHash/LSH (thư viện `datasketch`), shingle 5 từ, ngưỡng Jaccard ≥ 0,9; chạy trong từng nguồn và giữa hai nguồn.
     - Cùng văn bản mà khác nhãn: loại cả nhóm, ghi `log_conflict.csv`.
     - Lưu `cluster_dup_id` của S2 để task 11 nhóm khi chia tập.
  4. **Gán nhãn theo tầng (bảng mục 3.2)**
     - `y_t1` ∈ {AI, Người}; `y_t2` ∈ {Thật, Giả} chỉ cho S1; `y_3lop` cho S1 và S2-CG; S2-OR để trống `y_t2`, `y_3lop`.
  5. **Audit rò lối tắt (bảng `s_leak`)**
     - Với từng đặc điểm đơn lẻ: thiếu VP, category, có dấu câu cuối, độ dài, có HTML entity, có nháy cong.
     - Huấn luyện LR một biến (5-fold) để đoán `y_t1` và đoán `source`; ghi AUC. AUC gần 1 là lối tắt nguy hiểm.
     - Lưu `06_Results/b3_eda/s_leak.csv`.
  6. **Notebook chứng minh**
     - `notebooks/01_build_dataset.ipynb` gọi script, in số dòng trước/sau mỗi bước, bảng `s_leak`; giữ output.
- **Xong khi:** Chạy lại script 2 lần ra cùng file (cùng hash); có log hợp lệ, log khử trùng, bảng `s_leak`.

#### [11] Chia tập 1 lần (70/15/15, nhóm theo sản phẩm / cụm gần trùng, seed 317) và khoá hash

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thay bước 1–4:
> 1. **Phần S1**: nhóm theo `entity` (20 khách sạn), phân tầng theo `y_t2` × `polarity`. Mỗi khách sạn có đúng 20 review mỗi ô nên mọi cách chia theo khách sạn đều cân bằng nhãn (PSI nhãn = 0, trừ 4 dòng đã khử trùng).
>    - ~~Phương án A (đúng plan): 70/15/15 = 14/3/3 khách sạn, khoảng 1.116/240/240 dòng.~~
>    - **Đã chốt phương án B** (05/12/2026): 60/20/20 = 12/4/4 khách sạn, val và test mỗi tập đúng 1 fold Ott. Quy tắc tất định `np.random.default_rng(317).permutation([1, 2, 3, 4, 5])` = `[3, 1, 2, 5, 4]` → **test = fold Ott 3** (conrad, fairmont, hyatt, omni), **val = fold Ott 1** (hilton, james, monaco, sofitel), train = fold 2, 4, 5 (khoảng 956/320/320 dòng). Ghi quy tắc và kết quả vào `data.yaml`; lệch 70/15/15 ghi vào nhật ký thay đổi.
> 2. **Phần S2**: giữ nguyên `split` và `fold` hiện có theo `review_id`: `split` lấy từ `row_hashes.csv.gz`, `fold` từ `train.parquet` cũ, **không mở `test.parquet`**. Thêm pytest: không `group_id` S2 nào của v1 nằm ở hai split v0. Giữ S2 không tránh được việc train lại Tầng 1 (val cũ có dòng S1 cũ), chỉ giúp phần S2 so được với số cũ.
> 3. **Fold OOF trong train (S1)**: 12 khách sạn sắp theo tên, xáo bằng seed 317, chia 5 fold gồm 3/3/2/2/2 khách sạn; giữ cột `ott_fold` để đối chiếu. Bảng đối chiếu bài báo: 4-fold "bỏ ra một fold Ott" trên train + val, thêm một lượt fit train + val rồi chấm fold test.
> 3a. **Deception (khi có)**: split riêng, cùng seed 317. Phần khách sạn nhóm theo khách sạn và **dùng đúng phân bổ khách sạn của split OpSpam** (khách sạn ở test OpSpam thì cũng ở test Deception), nên 1.600 dòng trùng nằm cùng tập ở cả hai bộ. Phần nhà hàng, bác sĩ nhóm theo thực thể nếu có tên, nếu không thì theo cụm gần trùng; phân tầng theo `y_t2` × `domain` × `writer_type`. Split Deception khoá hash riêng trong `HASHES.json` và không làm đổi split OpSpam.
> 4. **Kiểm tra theo từng nguồn**: S2 giữ `stratum_share_tol: 0.02`; S1: đúng số khách sạn mỗi tập, 0 khách sạn nằm ở 2 tập, các ô nhãn × cực tính bằng nhau; 0 văn bản trùng giữa các tập; `psi_max` tính riêng từng nguồn — PSI độ dài S1 vượt 0,1 thì chỉ báo cáo, không rút lại.
> 5. **Khoá hash**: `HASHES.json` cũ chuyển thành `HASHES__v0-s1-hollenbeck.json`; file split cũ đổi tên theo quy tắc mục 13, **không mở** `test.parquet` cũ hay mới.
> - **Xong khi:** split mới có hash; `load_split` đọc được; `pytest` xanh. Từ đây không đổi bộ dữ liệu nữa. Thêm Deception theo bước 3a không tính là đổi, vì không chạm split OpSpam và S2; hạn chót nhận Deception là trước khi bắt đầu task 32, 33.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 04_Data/processed/ + HASHES.json
- **Mục plan:** 3.5
- **Notebook GV:** C7 §2.3, §6.4 (4 kiểu rò rỉ làm điểm "đẹp giả"), §4.5 (PSI giữa các split); C4 §9 lỗi 11 (không SMOTE/điền khuyết trước khi chia)
- **Cần kết quả của:** 10
- **Kết quả dùng cho:** 12, 13, 14, 21, 25, 29
- **Các bước:**
  1. **Chia tập một lần**
     - Seed 317; tỷ lệ 70/15/15; phân tầng theo `y_3lop` (S2-OR theo `y_t1`).
     - Nhóm để không rò thực thể: S1 theo `PRODUCT_ID`, S2 theo `cluster_dup_id`; dùng `StratifiedGroupKFold` (tách thành 20 fold rồi gộp 14/3/3 để ra 70/15/15).
  2. **Fold cho OOF**
     - Trong train tạo cột `fold` ∈ {0..4} bằng `StratifiedGroupKFold(5)` cùng nhóm.
     - Mọi người dùng cột này để sinh OOF; không ai tự chia fold riêng.
  3. **Kiểm tra sau khi chia**
     - 0 văn bản trùng giữa train/val/test; 0 sản phẩm nằm ở 2 tập.
     - PSI của độ dài, rating, nhãn giữa các tập < 0,1.
     - Viết thành `tests/test_split.py`, chạy `pytest` xanh.
  4. **Khoá hash**
     - Lưu `04_Data/processed/{train,val,test}.parquet`.
     - Ghi SHA-256 từng file và hash từng dòng (theo `review_id`) vào `04_Data/processed/HASHES.json`.
  5. **Hàm đọc dùng chung**
     - `src/data/load_split(name)`: đọc file, kiểm hash với `HASHES.json`, lệch thì báo lỗi và dừng.
     - Gửi cả nhóm cách dùng: `from src.data import load_split; tr = load_split("train")`.
- **Xong khi:** Ba file split có hash; `load_split` chạy được; `pytest` xanh. Từ đây không ai được chia lại tập.
- **Lưu ý:** Task găng: 6 việc đang chờ task này.

#### [12] Từ điển dữ liệu; EDA ≥ 8 hình, mỗi hình có câu hỏi, số liệu, nhận định nghiệp vụ, hành động

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Danh sách hình mới (≥ 8, chỉ train trừ hình 1):
> 1. Nhãn theo split × nguồn.
> 2. Độ dài theo `y_t2` × `polarity`.
> 3. Độ dài S1 so với S2 (minh hoạ lệch lĩnh vực).
> 4. Từ phân biệt Thật/Giả (log-odds có tiên nghiệm).
> 5. Đại từ ngôi 1, từ chỉ không gian và chi tiết cụ thể theo nhãn (tín hiệu Ott 2011 nêu).
> 6. Theo khách sạn: độ dài và từ đặc trưng.
> 7. Cảm xúc (lexicon) theo `polarity` × nhãn.
> 8. Phân bố độ giống gần trùng trong và giữa lớp.
> 9. Tỷ lệ thiếu theo cột × tầng (lược đồ mới).
> - Từ điển dữ liệu theo lược đồ mới. Bảng tiền xử lý bỏ các dòng về VP, rating, ngày của S1 cũ.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 06_Results/b3_eda/
- **Mục plan:** 3.7, 3 (PDF Bước 3)
- **Notebook GV:** C5 §2.6, §3.6 (Tukey), §9 lỗi 7 (quy tắc chọn biểu đồ); mẫu "insight → hành động → KPI" ở §8 mọi notebook
- **Cần kết quả của:** 11
- **Kết quả dùng cho:** 27
- **Các bước:**
  1. **Từ điển dữ liệu**
     - Bảng mỗi cột: tên, kiểu, loại (structured/semi-structured/unstructured), ý nghĩa, nguồn, tỷ lệ thiếu theo nguồn, ví dụ giá trị.
  2. **EDA 8 biểu đồ (danh sách mục 3.7)**
     - Chỉ dùng **train**, trừ biểu đồ 1 (phân bố nhãn theo split).
     - Mỗi biểu đồ ghi 5 ý: câu hỏi, số liệu, nhận định nghiệp vụ, hành động, nguồn số (giữ format E3 cũ).
     - Lưu hình PNG vào `06_Results/b3_eda/`.
  3. **Bảng tiền xử lý**
     - Mẫu: phát hiện – hành động – lý do (ví dụ: "VP thiếu 100% ở S2 → không dùng VP ở Tầng 1 → tránh lối tắt").
  4. **Notebook**
     - `notebooks/03_eda.ipynb`, giữ output.
- **Xong khi:** `06_Results/b3_eda/` có từ điển, 8 hình kèm nhận định, bảng tiền xử lý.

#### [13] Harness đánh giá dùng chung, xong đầu tuần (độ đo, bootstrap theo nhóm, nhật ký); baseline Tầng 1 trên val

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Harness giữ nguyên, cập nhật bootstrap sang **bootstrap theo dòng, phân tầng theo `khách sạn × nhãn × cực tính`** (do 4 khách sạn test quá ít cho bootstrap theo cụm; xem `KE_HOACH_DOI_DU_LIEU_T2.md`). Baseline Tầng 1 chạy lại trên split mới (lớp Người lấy theo quyết định đã chốt: chỉ S2-OR).

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** src/eval/; nhật ký thực nghiệm
- **Mục plan:** 10.1, 10.3, 6.1
- **Notebook GV:** C7 §4.1–4.4 (độ đo nhị phân, đa lớp, ROC/PR), §4.7 (bootstrap theo cụm, bootstrap ghép cặp), §5.1–5.3 (đối chiếu sklearn)
- **Cần kết quả của:** 3, 11
- **Kết quả dùng cho:** 14, 18, 20, 21, 24, 26
- **Các bước:**
  1. **Harness đánh giá `src/eval/` (xong **đầu tuần**)**
     - Hàm `evaluate(pred_file)` nhận file dự đoán có cột `review_id, y_true, p` (và `y_pred` nếu có).
     - Tính đủ độ đo mục 10.1: Accuracy, Precision, Recall, F1, Macro-F1, Balanced Acc, MCC, Cohen's κ, ROC-AUC, PR-AUC, FPR tố oan.
     - `bootstrap_ci(a, b)`: CI95 cặp theo sản phẩm, B = 2000, seed 317.
     - `log_run(...)`: thêm 1 dòng vào `06_Results/nhat_ky_thuc_nghiem.csv` đúng các cột ở mục 16.
     - Viết `tests/test_eval.py` so với `sklearn.metrics` trên dữ liệu nhỏ.
  2. **Baseline Tầng 1**
     - TF-IDF (1–2 gram) + LogisticRegression, đầu vào chỉ văn bản.
     - OOF trên train theo cột `fold`: huấn luyện trên 4 fold, dự đoán fold còn lại; rồi fit toàn train để chấm val.
     - Lưu `oof_tier1_baseline.parquet` và `val_tier1_baseline.parquet`; ghi nhật ký.
  3. **Hướng dẫn nhóm**
     - Gửi đoạn code mẫu 5 dòng cách gọi `evaluate` và `log_run`.
- **Xong khi:** Khánh gọi được harness; baseline Tầng 1 có số val, file OOF và 1 dòng nhật ký.

#### [14] Chạy 2 baseline Tầng 2 trên val (quy tắc hiện trạng, mô hình đơn giản)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thay bước 1–2:
> 1. **Baseline nghiệp vụ** (VP không còn): DummyClassifier (đa số và ngẫu nhiên phân tầng) và một quy tắc một đặc trưng chọn ngưỡng trên train (ví dụ độ dài hoặc tỷ lệ đại từ ngôi 1).
> 2. **Mô hình đơn giản**: TF-IDF + LR (a) chỉ văn bản; (b) văn bản + `polarity`. Bản "văn bản + rating + VP" bỏ.
> - **Xong khi:** 3 kết quả val (quy tắc, LR a, LR b) trong nhật ký, có file OOF.

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** Số val trong nhật ký thực nghiệm
- **Mục plan:** 6.1 (bước 5), 6.2
- **Notebook GV:** C7 §3.8 (nghịch lý Accuracy), §7.6 (≥ 3 phương pháp có baseline, DummyClassifier)
- **Cần kết quả của:** 3, 11, 13
- **Kết quả dùng cho:** 18, 20, 21, 22, 26
- **Các bước:**
  1. **Baseline nghiệp vụ**
     - Quy tắc hiện trạng: VP = N thì Giả, còn lại Thật. Áp lên val (chỉ S1), chấm bằng harness.
  2. **Baseline mô hình đơn giản Tầng 2**
     - TF-IDF + LR, chạy 2 bản: (a) chỉ văn bản; (b) văn bản + rating + VP (one-hot).
     - Sinh OOF trên train theo cột `fold`; fit toàn train rồi chấm val.
  3. **Lưu và ghi**
     - Lưu file OOF và val cho cả 2 bản (task 21 dùng OOF để đo Accuracy của dữ liệu).
     - Ghi nhật ký; notebook `kaggle/` hoặc `notebooks/06_baseline_tier2.ipynb` giữ output.
- **Xong khi:** 3 kết quả val (quy tắc, LR văn bản, LR văn bản + meta) trong nhật ký; có file OOF.

#### [15] Khảo sát bài công nghệ Tầng 2 nhánh ML/DL (tổng ≥ 8 bài cùng bài kinh điển) theo 5 tiêu chí chọn SOTA

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** 06_Results/b6_mo_hinh/khao_sat_sota_tang2.md
- **Mục plan:** 6.1, 6.2
- **Cần kết quả của:** 5
- **Kết quả dùng cho:** 20, 22
- **Các bước:**
  1. **Tìm bài công nghệ gần đây (≤ 5 năm) nhánh ML/DL**
     - Từ khoá: "fake review detection" + "graph", "behavioral features", "deep learning", "YelpChi", "Amazon"; ưu tiên bài có code.
  2. **Đánh giá theo 5 tiêu chí mục 6.1**
     - Bình duyệt, đúng bài toán Tầng 2, dữ liệu gần đề tài, tái lập được, chạy được trên Kaggle.
  3. **Điền `06_Results/b6_mo_hinh/khao_sat_sota_tang2.md`**
     - Cột: paper, năm, nơi công bố, họ, dữ liệu, kết quả bài báo, có code không, chi phí, chọn/loại, lý do.
     - Cuối file: đề xuất 2–3 ứng viên để chốt ở task 22.
- **Xong khi:** Tổng ≥ 8 bài (kể cả kinh điển ở task 5) đã đánh giá; có đề xuất ứng viên.

#### [16] Khảo sát bài công nghệ Tầng 2 nhánh Transformer/LLM (tổng ≥ 8 bài cùng bài kinh điển); dựng notebook Kaggle

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** khao_sat_sota_tang2.md; 03_SourceCode/kaggle/
- **Mục plan:** 6.1, 6.2, 16
- **Cần kết quả của:** 6
- **Kết quả dùng cho:** 20, 23, 25
- **Các bước:**
  1. **Khảo sát nhánh Transformer/LLM**
     - Như task 15: fine-tune encoder (BERT, RoBERTa, DeBERTa), LLM LoRA, zero-shot/in-context.
     - Ghi vào cùng file `khao_sat_sota_tang2.md`, phần riêng.
  2. **Notebook Kaggle mẫu dùng chung (`03_SourceCode/kaggle/_mau.ipynb`)**
     - Đọc split từ Kaggle Dataset riêng tư, kiểm hash bằng `HASHES.json`.
     - Đặt seed 317 (lượt chạy 5 seed thì nhận seed từ `stability`); huấn luyện; lưu checkpoint mỗi epoch và checkpoint tốt nhất theo val (kèm optimizer, scheduler, seed).
     - Có đoạn **resume**: nếu đã có checkpoint thì nạp và chạy tiếp.
     - Cuối notebook: tính SHA-256 checkpoint, gọi `log_run`, xuất file dự đoán OOF/val.
     - Hướng dẫn: Save Version → Save & Run All, tải `.ipynb` có output về repo.
  3. **Chia sẻ**
     - Gửi Khánh, Lâm; thử resume một lần cho chắc.
- **Xong khi:** ≥ 8 bài nhánh Transformer/LLM; notebook mẫu chạy được và resume được.

#### [17] Rà soát các bản tái lập Tầng 1 của đồ án cũ (paper gốc, tái lập đúng không, code chạy không, giữ/bỏ)

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 06_Results/b6_mo_hinh/khao_sat_sota_tang1.md
- **Mục plan:** 6.3
- **Cần kết quả của:** 7
- **Kết quả dùng cho:** 20, 24, 25
- **Các bước:**
  1. **Lấy danh sách**
     - Các bản tái lập cũ ở bảng mục 6.3 và các bài Hải đã chuyển vào Plan.xlsx (task 7).
  2. **Rà từng bản theo 4 câu**
     - Có paper gốc và trích dẫn đúng không?
     - Làm đúng bài báo (kiến trúc, loss, siêu tham số) hay chỉ lấy cảm hứng?
     - Code còn chạy với thư viện hiện tại không (chạy thử 1 epoch/1 fold nhỏ)?
     - Giữ hay bỏ, lý do.
  3. **Ghi `06_Results/b6_mo_hinh/khao_sat_sota_tang1.md`**
     - Mỗi bản 1 dòng; cột "người chạy lại": Lâm cho họ cổ điển/ML, Hải cho họ Transformer.
- **Xong khi:** Bảng rà soát đủ các bản cũ, mỗi bản có quyết định giữ/bỏ và người chạy lại.
- **Lưu ý:** Không dùng lại số cũ: số cũ chạy trên bài 3 lớp phẳng và split cũ.

#### [18] Đề xuất ngưỡng chấp nhận từ số val của baseline 2 tầng; ghi vào PRE_REGISTRATION

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Đặt lại KPI-01…04 và α theo số baseline mới (task 13, 14 chạy lại). KPI-02, KPI-03 (Tầng 2) đặt trên OpSpam (benchmark chính); Deception báo cùng độ đo nhưng không gắn ngưỡng đạt/trượt. Mức tham khảo đã công bố (chia 80/20, Mohawesh et al. 2024): OpSpam Accuracy 94–96%, F1 94–95%; Deception Accuracy 92–93%, F1 90–91%. Ngưỡng phải ghi vào PRE_REGISTRATION trước khi chạy mô hình chính.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 06_Results/PRE_REGISTRATION.md (ngưỡng)
- **Mục plan:** 10.2
- **Notebook GV:** C7 §2.5–2.7 (chọn độ đo), §6.1 (tỉ lệ lớp dương ảnh hưởng Accuracy/ROC-AUC/PR-AUC)
- **Cần kết quả của:** 13, 14
- **Kết quả dùng cho:** 20
- **Các bước:**
  1. **Lấy số baseline**
     - Số val của task 13 (Tầng 1) và task 14 (Tầng 2); ghép thử 2 baseline để có Macro-F1 3 lớp.
  2. **Đề xuất ngưỡng KPI-01…04 (bảng mục 10.2)**
     - Mỗi KPI ghi: số đề xuất, so với baseline cao hơn bao nhiêu, vì sao mức đó hợp lý với nghiệp vụ kiểm duyệt.
     - Chọn α (trần tỷ lệ tố oan) dùng khi chọn τ.
  3. **Ghi `06_Results/PRE_REGISTRATION.md`**
     - Phần "Ngưỡng chấp nhận"; gửi Kiệt duyệt ở task 20.
- **Xong khi:** PRE_REGISTRATION có số cụ thể cho 4 KPI và α, có lập luận.

#### [19] Khảo sát toàn bộ phương pháp làm giàu trong slide (2 chiều ngang/dọc) và ≥ 12 công trình khoa học; lập bảng ngữ cảnh, rủi ro rò rỉ

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Cột "dùng được với S1/S2 mới" đánh giá lại: loại các ứng viên cần sản phẩm, người viết, ngày, rating ở S1.

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** `06_Results/h1_nang_cao/khao_sat_lam_giau.md`
- **Mục plan:** 9.2
- **Cần kết quả của:** -- *(đã gộp Task 8 vào đây)*
- **Kết quả dùng cho:** 20, 28, 44
- **Các bước:**
  1. **Khảo sát theo khung slide DS317 (cả 2 chiều)**
     - Tổng hợp đầy đủ mọi phương pháp làm giàu dữ liệu được dạy trong slide môn học (Chương 2, 4, 5, 8, 10) theo 2 chiều: **Ngang** (bổ sung ngữ cảnh/master data, model scoring, AI service/LLM embedding, thông tin nhóm & ngoại lai `E_Nhóm`, giá trị hồi quy `E_Hồi_quy`, tổng hợp tầng Gold) và **Dọc** (data augmentation giữ nhãn, synthetic/oversampling, tăng cường bằng LLM có kiểm soát) + điền khuyết nền tảng.
  2. **Khảo sát ≥ 12 công trình khoa học**
     - Bao phủ cả làm giàu ngang (phong cách, ngữ cảnh sản phẩm, perplexity/GLTR, láng giềng ngữ nghĩa, đặc trưng đồ thị/hành vi, LLM embedding) và làm giàu dọc (back-translation, EDA, contextual augmentation, paraphrase/LLM, oversampling).
     - Ưu tiên bài trên review/phát hiện văn bản giả.
  3. **Đánh giá tương thích S1/S2 & 2 tầng**
     - Đủ cột: tên/công trình, năm, chiều (ngang/dọc), ngữ cảnh khai thác, dữ liệu cần, rủi ro rò rỉ, chi phí, bằng chứng, dùng được với S1/S2 mới không, ảnh hưởng tới Tầng 1 không.
- **Xong khi:** Đủ 2 phần (khung phương pháp slide theo 2 chiều + ≥ 12 công trình), mỗi dòng có đánh giá dùng được với S1/S2 và tác động Tầng 1.

#### [20] Thuyết minh v1 (cả nhóm góp); duyệt ngưỡng chấp nhận do Lâm đề xuất; nộp cô

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thuyết minh v1 dùng mô tả dữ liệu mới (`v1_opspam` & `v1_deception`) và ngưỡng mới (task 18 làm lại). Viết theo đúng khung của **`TaiLieu/DS317_Huong_dan_viet_De_xuat_de_tai.pdf`** (Bảng kiểm kê 7 tiêu chí, 6 yếu tố bối cảnh + câu phát biểu nhu cầu đúng khuôn, bảng phát biểu bài toán 9 dòng, bảng thẩm định tính khả thi 4 nhóm kiểm tra + kiểm chứng nhanh baseline, độ dài chuẩn 5–8 trang không tính phụ lục) và **bổ sung bắt buộc 4 nội dung chuyên sâu** (bước 2 bên dưới), đồng thời **giữ nguyên toàn bộ quy tắc minh bạch & tái lập của đồ án** (mọi số liệu tự tính từ notebook có output + `06_Results/nhat_ky_thuc_nghiem.csv`, seed `317`, không mở `test.parquet`, không trộn số `v0` với `v1`).

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** 08_QuanLyNhom/ThuyetMinh/ (v1)
- **Mục plan:** 2, 13 (BT 4), 10.2
- **Cần kết quả của:** 9, 13, 14, 15, 16, 17, 18, 19
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Gom nội dung theo khung chuẩn `TaiLieu/DS317_Huong_dan_viet_De_xuat_de_tai.pdf` & `KHUNG_THUYET_MINH_13_MUC.md`**
     - Bài toán, bối cảnh & mục tiêu (Kiệt); dữ liệu + bảng kiểm kê 7 tiêu chí (Lên, từ task 2, 10–12 bản `v1`); SOTA + khoảng trống kỹ thuật & ứng dụng (Khánh, Hải, Lâm từ task 15–17); làm giàu (Kiệt, task 19); độ đo, baseline kiểm chứng nhanh và ngưỡng (Lâm, task 13, 18; Khánh, task 14); bảng thẩm định 4 nhóm kiểm tra (Kiệt phối hợp cả nhóm).
  2. **Kiểm đủ 4 nội dung bổ sung bắt buộc (kèm các quy tắc minh bạch & tái lập của đồ án)**
     - **(1) Định nghĩa bài toán (có định nghĩa tham số và hàm toán học):** nêu rõ ngữ cảnh ứng dụng, đầu vào (input), đầu ra (output), hàm phân cấp $g_1(t), g_2(t), f(x)$, các tham số $\tau_1, \tau_2, \alpha$ và hàm hành động $a(x)$.
     - **(2) Quy trình nghiệp vụ được ứng dụng:** mô tả luồng kiểm duyệt theo lô hằng ngày (**Đăng / Hàng đợi kiểm duyệt / Chặn** kèm lý do giải thích cho kiểm duyệt viên).
     - **(3) Sau khi khảo sát SOTA, xác định rõ khoảng trống kỹ thuật và khoảng trống ứng dụng:** chỉ rõ các nghiên cứu hiện có còn thiếu gì về mặt kỹ thuật (nhãn mức review, tách khách sạn/lĩnh vực, thuần văn bản, chống rò rỉ) và về mặt ứng dụng kiểm duyệt thực tế (phân tách AI vs Người-Giả, kiểm soát FPR tố oan, khả năng giải thích & chạy CPU ≤ 3 phút).
     - **(4) Mục tiêu phương pháp đề xuất:** nêu rõ mục tiêu của kiến trúc phân cấp 2 tầng + Hướng 1 (làm giàu dữ liệu có cổng kiểm định G1–G4 & đối chứng, dự phòng Hướng 2) gắn trực tiếp với các KPI nghiệp vụ và kỹ thuật.
     - **Minh bạch & tái lập (không bỏ sót):** mọi con số đều tự tính trên dữ liệu thật (`v1_opspam` / `v1_deception` / `S2`) và truy vết được về notebook + `nhat_ky_thuc_nghiem.csv` + `HASHES.json`; tuyệt đối không mở `test.parquet` và không trộn số `v0` với `v1`.
  3. **Duyệt ngưỡng**
     - Đọc đề xuất của Lâm (task 18), đồng ý hoặc yêu cầu sửa; ghi tên người duyệt và ngày vào PRE_REGISTRATION.
  4. **Nộp**
     - Xuất PDF + DOCX, nộp cô; lưu bản nộp vào `08_QuanLyNhom/ThuyetMinh/v1/`.
- **Xong khi:** Thuyết minh v1 đã nộp; ngưỡng chấp nhận đã duyệt.

### T2 — CLDL + chốt danh sách phương pháp (14–20/12/2026)

Mốc nghiệm thu: *Báo cáo CLDL trước/sau; ≥ 3 phương pháp mỗi tầng có số val*

#### [21] Bước 4: bộ rule, 6 khía cạnh ở mức hạt (Accuracy = 1 − tỷ lệ nghi sai nhãn, confident learning trên OOF baseline), 4 cách cải thiện, đo trước/sau, AccTEMPO

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Thay bước 1, 3, 4:
> 1. **Bộ quy tắc**: bỏ các quy tắc gắn S1 cũ (5 sao, ngày, VP, thiếu tiêu đề sản phẩm). Thêm: độ dài ≥ 150 ký tự (tiêu chí chọn của Ott), cân bằng 20/ô khách sạn, trùng chính xác và gần trùng, ký tự lạ.
> 2. **Timeliness**: S1 không có ngày review; dùng năm thu thập (2011, 2013) ở mức nguồn và ghi rõ giới hạn.
> 3. **Accuracy**: confident learning trên OOF baseline Tầng 2 mới (task 14).
> 4. **4 cải thiện**: chuẩn hoá văn bản; khử trùng chính xác; khử gần trùng; điền khuyết cột S2 (thay cho điền khuyết VP).
> 5. **AccTEMPO**: giữ phương án tiền tố văn bản 25/50/75/100%.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 06_Results/b4_cldl/
- **Mục plan:** 7.1–7.4
- **Notebook GV:** C4 toàn bộ: §2.2–2.6, §4.1–4.4 (độ đo, rule engine, AccTEMPO, cảnh báo), §7.3–7.9 (case), §9 (quy ước tính; MCC/κ chuẩn hoá (x+1)/2; s_leak tốt nhất là 0,5; đo lại bằng cùng bộ độ đo)
- **Cần kết quả của:** 11, 13, 14
- **Kết quả dùng cho:** 29, 43
- **Các bước:**
  1. **Bộ quy tắc**
     - Viết `06_Results/b4_cldl/QUALITY_RULES.csv`: Mã – Khía cạnh – Tiêu chí – Ngưỡng – Mức độ (format cũ), cho lược đồ mới.
     - Thêm Q-19 (rò rỉ theo nhãn, dùng `s_leak`) và Q-20 (tính kịp thời của nguồn sinh).
  2. **Cài 6 khía cạnh ở mức hạt (1 review) trong `src/quality/`**
     - Mỗi khía cạnh 1 hàm trả về điểm từng dòng và điểm tổng; công thức theo bảng mục 7.2.
     - Accuracy: (1) kiểm ánh xạ nhãn đúng đặc tả nguồn; (2) chạy `cleanlab.filter.find_label_issues` trên xác suất OOF của baseline (task 13, 14); Accuracy = 1 − tỷ lệ dòng nghi sai nhãn. Chỉ đo, không sửa nhãn.
     - Timeliness: max(0; 1 − tuổi / độ biến động), ghi nguồn cho độ biến động.
  3. **Tổng hợp**
     - Theo phiên bản V0 (thô), V1 (làm sạch), V2 (khử trùng, xử lý VP); theo nguồn; theo nhãn.
     - Theo 10 lô giả lập (chia theo thứ tự `review_id`), vẽ biểu đồ điểm theo lô; ghi rõ lô là giả lập.
  4. **4 cải thiện (mục 7.4) và đo trước/sau**
     - Điền khuyết VP (so với mode, hằng số, −1); chuẩn hoá văn bản; khử trùng gần; hài hoà category.
     - Đo lại bằng **cùng** bộ hàm; bảng trước/sau và hình so sánh.
  5. **AccTEMPO (mục 7.3)**
     - Chọn phương án pha P (P1–P4 hoặc tiền tố văn bản), viết lập luận.
     - Tính S_perf, S_san+, M3 → M2 → M1; vẽ mặt phẳng chẩn đoán với ngưỡng (0,75; 0,70).
  6. **Bàn giao cho Khánh**
     - Hàm `score_quality(df)` và `psi(ref, cur)` import được từ `src.quality`, có docstring, để làm trang BI (task 43).
  7. **Notebook**
     - `notebooks/04_cldl.ipynb`, giữ output.
- **Xong khi:** `06_Results/b4_cldl/` có rule, bảng 6 khía cạnh, trước/sau, AccTEMPO; Khánh gọi được hàm CLDL.

#### [22] Chốt danh sách phương pháp Tầng 2 nhánh ML/DL (bảng 6.2); bắt đầu tái lập; viết phiếu tái lập

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Phần tái lập trên Ott đã làm ở task 22 dùng lại được và nay trùng dữ liệu chính của đồ án. Chạy lại trên split mới để có số val.

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** Bảng 6.2; phieu_tai_lap/
- **Mục plan:** 6.1, 6.2
- **Cần kết quả của:** 14, 15
- **Kết quả dùng cho:** 32
- **Các bước:**
  1. **Chốt danh sách**
     - Từ đề xuất ở task 15, chọn phương pháp nhánh ML/DL đạt 5 tiêu chí; điền bảng chốt mục 6.2 (họ, phương thức học, người, kết quả bài báo).
  2. **Phiếu tái lập (`06_Results/b6_mo_hinh/phieu_tai_lap/<ten>.md`)**
     - Nguồn code (link repo hoặc "tự cài theo bài"), cấu hình trong bài, điểm khác bài gốc và lý do, chỗ để ghi số bài báo cạnh số nhóm.
  3. **Đối chiếu bài gốc (nếu được)**
     - Nếu bài dùng dữ liệu công khai nhóm có, chạy lại đúng thiết lập của bài trước, ghi số vào phiếu.
- **Xong khi:** Bảng 6.2 phần ML/DL đã chốt; mỗi phương pháp có phiếu tái lập.

#### [23] Chốt danh sách phương pháp Tầng 2 nhánh Transformer/LLM (bảng 6.2); bắt đầu tái lập; viết phiếu tái lập

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Như task 22: đối chiếu bài gốc trên OpSpam là thí nghiệm chính.

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** Bảng 6.2; phieu_tai_lap/
- **Mục plan:** 6.1, 6.2
- **Cần kết quả của:** 16
- **Kết quả dùng cho:** 33, 34
- **Các bước:**
  1. **Chốt danh sách**
     - Như task 22, cho nhánh Transformer/LLM.
  2. **Phiếu tái lập**
     - Như task 22.
  3. **Lịch GPU**
     - Ước lượng giờ GPU mỗi phương pháp (thử 100 bước, nhân lên).
     - Lập lịch dùng GPU Kaggle theo tuần cho cả nhóm (mỗi tài khoản 30 giờ/tuần), gửi nhóm.
- **Xong khi:** Bảng 6.2 phần Transformer/LLM đã chốt; có phiếu tái lập; có lịch GPU.

#### [24] Chốt danh sách Tầng 1 (bảng 6.3); chạy lại bản giữ họ cổ điển/ML trên split mới; bổ sung họ còn thiếu

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Lớp Người của Tầng 1 theo kế hoạch mục 1.1 (mặc định chỉ S2-OR). Nếu phần S2 của split giữ nguyên (task 11 bước 2) thì chỉ chạy lại những mô hình từng dùng S1 cũ trong lớp Người.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** Bảng 6.3; phieu_tai_lap/
- **Mục plan:** 6.3
- **Notebook GV:** C7 §2.4 (khung 5 tiêu chí chọn thuật toán), §4.6 (thuật toán cốt lõi), §6.8 (chi phí huấn luyện/dự đoán)
- **Cần kết quả của:** 13, 17
- **Kết quả dùng cho:** 35
- **Các bước:**
  1. **Chốt bảng 6.3**
     - Từ kết quả rà soát task 17: bản giữ, bản bỏ, họ còn thiếu.
  2. **Chạy lại bản cổ điển/ML trên split mới**
     - Bài toán nhị phân AI/Người, chỉ văn bản; OOF trên train, chấm val bằng harness; ghi nhật ký.
  3. **Bổ sung họ còn thiếu**
     - Theo quy trình 6.1 (khảo sát nhanh, chọn, tái lập); nếu cần bản LLM thì báo Hải chạy (task 25).
- **Xong khi:** Bảng 6.3 chốt; Tầng 1 có ≥ 3 phương pháp + baseline có số val.
- **Lưu ý:** Nếu dùng detector zero-shot bằng GPT-2 thì ghi rõ là chấm "hộp trắng", vì lớp AI do GPT-2 sinh.

#### [25] Chạy lại các bản tái lập Tầng 1 họ Transformer (DeBERTa, DistilBERT, CoCoDet) trên split mới; bổ sung họ LLM nếu Lâm chốt

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Như task 24.

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** phieu_tai_lap/; nhật ký thực nghiệm
- **Mục plan:** 6.3, 16
- **Cần kết quả của:** 11, 16, 17
- **Kết quả dùng cho:** 35
- **Các bước:**
  1. **Chuẩn bị**
     - Copy notebook Kaggle mẫu (task 16) cho từng mô hình: DeBERTa, DistilBERT, CoCoDet; lấy code cũ từ đường dẫn ở bảng 6.3.
  2. **Chạy trên split mới**
     - Nhị phân AI/Người, chỉ văn bản.
     - OOF: huấn luyện 5 lần theo cột `fold` (cho Lâm chọn τ₁); 1 lần trên toàn train để chấm val.
     - Lưu checkpoint định kỳ + tốt nhất; ghi SHA-256 vào `05_Model/checkpoint_lock.json`; upload checkpoint lên Drive/HF riêng tư.
  3. **Ghi kết quả**
     - Tải `.ipynb` có output về `03_SourceCode/kaggle/`; ghi nhật ký; cập nhật phiếu tái lập.
  4. **Bản LLM**
     - Chỉ làm nếu Lâm chốt ở task 24.
- **Xong khi:** Mỗi mô hình có số val, file OOF, checkpoint khoá hash, phiếu tái lập.

#### [26] Pipeline 2 tầng v0

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Tầng 2 bản chỉ văn bản trở thành bản chính (S1 mới không có metadata). Báo Macro-F1 3 lớp kèm cảnh báo lệch lĩnh vực.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** src/pipeline/
- **Mục plan:** 2.3, 4
- **Notebook GV:** C7 §7.5 (tiền xử lý đóng gói trong Pipeline)
- **Cần kết quả của:** 13, 14
- **Kết quả dùng cho:** 35
- **Các bước:**
  1. **Tiền xử lý dùng chung**
     - `src/serve/preprocess.py`: một hàm `preprocess(df)` dùng cho train, đánh giá và demo.
  2. **Pipeline 2 tầng `src/pipeline/`**
     - Nhận g₁ (Tầng 1), g₂ (Tầng 2), τ₁, τ₂; trả nhãn 3 lớp theo hàm f(x) mục 2.3 và hành động Đăng/Hàng đợi/Chặn.
     - Nếu thiếu metadata thì Tầng 2 dùng mô hình dự phòng chỉ văn bản.
  3. **Chạy thử**
     - Dùng 2 baseline làm g₁, g₂, τ = 0,5; chấm Macro-F1 3 lớp trên val bằng harness.
- **Xong khi:** Pipeline v0 chạy end-to-end trên val, ra nhãn 3 lớp, có 1 dòng nhật ký.

#### [27] Bước 2: sơ đồ 7 thành phần + bảng công nghệ, chọn Delta, star schema, KPI

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Star schema: `dim_product` đổi thành `dim_entity` (khách sạn hoặc sản phẩm), thêm `dim_domain`, `dim_polarity`; `dim_time` chỉ là thời điểm chấm. KPI theo baseline mới.

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** 06_Results/b2_kien_truc_bi/
- **Mục plan:** 12.1–12.4
- **Notebook GV:** C5 §2.1–2.6 (5 thành phần BI), §4.3 (OLAP, độ đo không cộng được, partition pruning), §7.2–7.4 (Bronze → Silver → Gold hình sao), §9; C4 §7.7 (cổng chất lượng Bronze → Silver)
- **Cần kết quả của:** 12
- **Kết quả dùng cho:** 43
- **Các bước:**
  1. **Sơ đồ 7 thành phần**
     - Data sources → ingest → store → process → enrich → serve → business users; vẽ bằng draw.io, lưu PNG + file nguồn.
     - Bảng công nghệ theo mục 12.1.
  2. **Chọn kiến trúc**
     - Viết lập luận chọn Delta, so với Lambda và Kappa (mục 12.2).
  3. **Star schema**
     - `fact_review_moderation` (hạt: 1 review × 1 lần chấm × 1 phiên bản mô hình) và các chiều `dim_review`, `dim_product`, `dim_model`, `dim_time`, `dim_data_version`.
     - Viết DDL (SQL `CREATE TABLE`) và vẽ sơ đồ quan hệ.
  4. **KPI**
     - 3–5 KPI mục 12.4, mỗi KPI có công thức, mục tiêu, tần suất; lưu `KPI.csv`.
- **Xong khi:** `06_Results/b2_kien_truc_bi/` có sơ đồ, bảng công nghệ, lập luận Delta, DDL, KPI.csv.
- **Lưu ý:** Nếu T2 quá dày, dời sang đầu T3; dashboard (task 43) đến T4 mới cần.

#### [28] Shortlist ứng viên làm giàu kèm lập luận; thiết kế cổng G1–G4 và các đối chứng; viết vào PRE_REGISTRATION

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Bỏ ứng viên dựa trên sản phẩm, hành vi người viết, ngày, rating. Giữ ứng viên văn bản.

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** 06_Results/PRE_REGISTRATION.md (phần Hướng 1)
- **Mục plan:** 9.1–9.3
- **Cần kết quả của:** 19
- **Kết quả dùng cho:** 31, 36, 44
- **Các bước:**
  1. **Shortlist 4–6 ứng viên**
     - Lấy từ bảng khảo sát (task 19) và gợi ý bảng mục 9.2.
     - Mỗi ứng viên: loại (ngang/dọc), ngữ cảnh, cách tính, rủi ro rò rỉ, lý do chọn.
  2. **Thiết kế cổng G1–G4 (mục 9.3)**
     - Ghi ngưỡng cụ thể: G1 AUC probe; G2 SBERT ≥ 0,85 và δ cho p_AI; G3 Δ > 0 với CI không chứa 0; G4 PSI < 0,1.
  3. **Thiết kế đối chứng**
     - Xáo trộn (cho E ngang) và nhân bản (cho E dọc), cách tính và điều kiện đạt (mục 9.1).
  4. **Ghi PRE_REGISTRATION**
     - Phần Hướng 1; gửi Lên danh sách để thử nhanh (task 31).
- **Xong khi:** PRE_REGISTRATION có shortlist, ngưỡng 4 cổng, thiết kế đối chứng.

### T3 — Bước 5 + tái lập SOTA (21–27/12/2026)

Mốc nghiệm thu: *M-SOTA: mỗi tầng ≥ 4 họ phương pháp, có bảng so sánh val*

#### [29] Gom cụm và ngoại lai (≥ 3 thuật toán mỗi loại), khung 5 tiêu chí, đánh giá 4 góc; bàn giao kết quả cụm (OOF) cho Kiệt

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Chạy lại trên split mới. IQR trên độ dài thay cho độ lệch rating. Đánh giá bên ngoài thêm theo khách sạn và cực tính. Bàn giao `cluster_oof.parquet` mới; file cũ đổi tên theo quy tắc mục 13.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 06_Results/b5_phan_tich_lam_giau/
- **Mục plan:** 8.1
- **Notebook GV:** C8 §2.4–2.8 (thuật toán, đánh giá, 5 tiêu chí), §6.4–6.5 (chọn ε, chọn k), §7.4–7.6 (so sánh ≥ 3 phương pháp, ngoại lai), §7.8 (gom cụm văn bản TF-IDF + cosine), §9
- **Cần kết quả của:** 11, 21
- **Kết quả dùng cho:** 30
- **Các bước:**
  1. **Biểu diễn**
     - TF-IDF → TruncatedSVD 128 chiều, **fit trên train**.
     - Embedding câu all-MiniLM-L6-v2 (không cần fit); cache ra file.
  2. **Gom cụm**
     - KMeans (baseline; chọn k bằng Silhouette/elbow), GMM, HDBSCAN hoặc Agglomerative; mọi `random_state` = 317.
  3. **Ngoại lai**
     - IsolationForest, LOF (`novelty=True`), IQR trên độ dài và độ lệch rating.
  4. **Trình bày**
     - Mỗi thuật toán theo khung 5 tiêu chí: thời gian, loại mô hình, ý tưởng, ưu điểm, nhược điểm.
  5. **Đánh giá 4 góc (bảng mục 8.1)**
     - Nội bộ: Silhouette, Davies–Bouldin, Calinski–Harabasz.
     - Bên ngoài: Purity, Entropy, ARI, NMI so với nhãn.
     - Trực quan: UMAP/PCA 2D; hồ sơ từng cụm.
     - Nghiệp vụ: tỷ lệ giả/AI theo cụm; top từ của cụm; ngoại lai có đáng đưa vào hàng đợi không.
  6. **Bàn giao cho Kiệt (trước giữa T3)**
     - Tính `cluster_id`, khoảng cách tới tâm, xác suất cụm, điểm ngoại lai **theo OOF**: với mỗi fold, fit trên 4 fold còn lại rồi gán cho fold đó; val/test dùng mô hình fit trên toàn train.
     - Lưu `04_Data/enriched/cluster_oof.parquet` kèm hash.
  7. **Notebook**
     - `notebooks/05_phan_tich.ipynb`, giữ output.
- **Xong khi:** `b5_phan_tich_lam_giau/` có bảng 5 tiêu chí và 4 góc đánh giá; file cụm OOF đã bàn giao.

#### [30] Đặc trưng làm giàu E_Nhóm và E_HQ (tính OOF)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** E_Nhóm làm lại từ cụm mới. E_HQ (hồi quy rating) không làm được trên S1 vì không có rating: bỏ, hoặc thay bằng hồi quy cực tính (p̂ dự đoán `polarity` từ văn bản, phần dư |polarity − p̂|, tính OOF). **Kiệt chốt.**

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** 04_Data/enriched/
- **Mục plan:** 8.2
- **Notebook GV:** C8 §7.3 (đặc trưng không rò rỉ), §4.13 + §3.16 (Hungarian: giữ id cụm giữa các fold), §9 lỗi 1 (fit scaler chỉ trên train)
- **Cần kết quả của:** 29
- **Kết quả dùng cho:** 37
- **Các bước:**
  1. **E_Nhóm (từ file của Lên)**
     - `cluster_id`, khoảng cách tới tâm, xác suất cụm (GMM), điểm ngoại lai.
     - Tỷ lệ Giả của cụm, tính OOF: trong mỗi fold, tỷ lệ lấy từ 4 fold còn lại.
  2. **E_HQ (giá trị hồi quy)**
     - Huấn luyện Ridge hoặc LightGBM regressor dự đoán rating từ văn bản, OOF → r̂.
     - Phần dư r − r̂ và |r − r̂|.
     - Độ lệch rating so với rating trung bình của sản phẩm, trung bình tính OOF.
  3. **Lưu**
     - `04_Data/enriched/e_nhom.parquet`, `e_hq.parquet` kèm hash, cho train (OOF), val, test.
  4. **Bộ chạy 4 ngữ cảnh dùng chung `src/enrich/runner.py`**
     - Hàm `run_contexts(base, enrich_sets, model, seeds)`: ghép đặc trưng, huấn luyện, chấm val bằng harness, ghi nhật ký.
     - Lên dùng lại hàm này cho Hướng 1 (task 31, 38), không viết lại.
- **Xong khi:** Có 2 file đặc trưng làm giàu và bộ chạy 4 ngữ cảnh import được.
- **Lưu ý:** Mọi đặc trưng có học tham số phải fit trên fold train, nếu không là rò nhãn.

#### [31] Thử nhanh các ứng viên làm giàu do Kiệt đề xuất; sinh dữ liệu dọc qua cổng G2

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Chỉ còn ứng viên dựa trên văn bản. Thử nhanh lại trên split mới sau khi task 28 sửa shortlist.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 06_Results/h1_nang_cao/
- **Mục plan:** 9.2, 9.3, 9.5
- **Cần kết quả của:** 28
- **Kết quả dùng cho:** 36, 38
- **Các bước:**
  1. **Thử nhanh ứng viên do Kiệt đề xuất**
     - Mỗi ứng viên: tính đặc trưng/dòng mới, chạy `run_contexts` với seed 317, mô hình nhẹ (LightGBM), chấm val.
     - Ghi Δ Macro-F1 so với Raw vào bảng thử nhanh.
  2. **Ứng viên dọc (thêm dòng)**
     - Chỉ sinh từ train; mỗi dòng mới có `source_review_id`.
     - Qua cổng G2: SBERT ≥ 0,85 so với câu gốc; mô hình gốc vẫn giữ nhãn; p_AI của Tầng 1 không tăng quá δ.
     - Dòng không qua cổng: loại, ghi lý do.
  3. **Nếu dùng LLM qua CLI**
     - Làm đúng mục 9.5: script trong `scripts/`, log JSONL đủ trường, đóng băng file bằng hash.
  4. **Báo Kiệt**
     - Gửi bảng thử nhanh để Kiệt chốt E1, E2 (task 36).
- **Xong khi:** Bảng thử nhanh từng ứng viên; dữ liệu dọc đã qua G2 lưu ở `04_Data/enriched/`.

#### [32] Tái lập xong phương pháp Tầng 2 nhánh ML/DL; tinh chỉnh (Optuna)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Chạy lại trên split mới. Báo **hai cột riêng**: OpSpam và Deception (khi có), mỗi bộ train, chọn siêu tham số và chấm trên split của chính nó. Thêm:
> - Bảng đối chiếu bài báo: 5-fold theo `ott_fold` **chỉ trong train + val** của OpSpam (không dùng khách sạn của test), ghi rõ khác thiết lập 80/20 của bài báo.
> - Thí nghiệm chéo lĩnh vực (theo Li et al. 2014): mô hình train trên train OpSpam, chấm trên phần **nhà hàng và bác sĩ** của Deception (không trùng OpSpam). Không chấm chéo trên phần khách sạn của Deception.

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** Phiếu tái lập; nhật ký thực nghiệm
- **Mục plan:** 6.1, 10.4
- **Notebook GV:** C7 §7.7 (tinh chỉnh bằng CV), §6.3 (độ phức tạp mô hình)
- **Cần kết quả của:** 22
- **Kết quả dùng cho:** 39
- **Các bước:**
  1. **Hoàn tất tái lập**
     - Các phương pháp ML/DL đã chốt ở task 22, chạy trên split của đồ án.
  2. **Tinh chỉnh**
     - Optuna 50 lượt trên val (`TPESampler(seed=317)`); notebook lưu toàn bộ lượt thử (bảng trial) và lý do chọn bộ cuối.
  3. **Đối chiếu bài báo**
     - Đặt số nhóm cạnh số bài báo trong phiếu tái lập; lệch nhiều thì giải thích.
  4. **Bàn giao**
     - Xác suất OOF Tầng 2 cho Lâm chọn τ₂ và cho stacking; mô hình lưu và khoá hash.
- **Xong khi:** Phiếu tái lập hoàn chỉnh; số val, OOF, mô hình khoá hash.

#### [33] Tái lập xong phương pháp Tầng 2 nhánh Transformer/LLM; tinh chỉnh

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Như task 32.

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** Phiếu tái lập; nhật ký thực nghiệm
- **Mục plan:** 6.1, 10.4
- **Notebook GV:** C7 §7.7 (tinh chỉnh bằng CV), §6.3 (độ phức tạp mô hình)
- **Cần kết quả của:** 23
- **Kết quả dùng cho:** 37, 40
- **Các bước:**
  1. **Hoàn tất tái lập nhánh Transformer/LLM**
     - Phương pháp đã chốt ở task 23.
  2. **Tinh chỉnh**
     - Lưới nhỏ: learning rate, số epoch, max_len 256/512; notebook giữ bảng kết quả từng cấu hình.
  3. **Checkpoint**
     - Lưu định kỳ để resume khi Kaggle ngắt; khoá hash checkpoint tốt nhất.
  4. **Bàn giao**
     - Xác suất OOF Transformer Tầng 2 cho Kiệt (mô hình stacking ở task 37) và Lâm (τ₂).
- **Xong khi:** Phiếu tái lập hoàn chỉnh; OOF Transformer đã bàn giao.

#### [34] Dựng khung Hướng 2 dự phòng

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Khung Hướng 2 giữ nguyên; chạy lại trên S1 mới. Ý tưởng "tiên nghiệm theo ô VP × rating" không còn dùng được.

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** Ghi chú thiết kế Hướng 2
- **Mục plan:** 9.4
- **Cần kết quả của:** 23
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Thiết kế Hướng 2 dự phòng**
     - Chọn 1 ý tưởng cải tiến mô hình, ví dụ: hàm mất mát có tiên nghiệm theo ô VP × rating cho Tầng 2, hoặc ghép văn bản và metadata có cơ chế gating.
     - Viết ghi chú: ý tưởng, vì sao có thể lợi, cách đo.
  2. **Chạy thử nhỏ**
     - Seed 317, ít epoch, để chắc code chạy nếu cuối T5 phải chuyển.
- **Xong khi:** Ghi chú thiết kế + 1 lượt chạy thử có notebook.

#### [35] Xong các phương pháp Tầng 1 bổ sung; chọn τ trên OOF; so sánh phẳng và 2 tầng

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Chọn τ trên OOF mới. So sánh phẳng và 2 tầng kèm cảnh báo lệch lĩnh vực.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 06_Results/b6_mo_hinh/
- **Mục plan:** 2.3, 4, 6.3
- **Notebook GV:** C7 §3.9, §3.11, §4.3, §6.2 (chọn ngưỡng theo chi phí FN/FP)
- **Cần kết quả của:** 24, 25, 26
- **Kết quả dùng cho:** 41
- **Các bước:**
  1. **Hoàn tất Tầng 1**
     - Các phương pháp bổ sung ở task 24; bảng so sánh val Tầng 1.
  2. **Chọn τ₁, τ₂**
     - Trên **OOF của train**: quét lưới τ, chọn cặp max Macro-F1 3 lớp với ràng buộc FPR tố oan ≤ α (task 18).
     - Ghi τ vào `configs/` và nhật ký.
  3. **Hai so sánh bắt buộc (mục 4)**
     - Phẳng 3 lớp và 2 tầng, cùng đầu vào.
     - Tầng 2 chỉ văn bản và Tầng 2 có metadata.
- **Xong khi:** Bảng so sánh val mỗi tầng ≥ 4 họ phương pháp (mốc M-SOTA); τ đã chọn; 2 bảng so sánh.

#### [36] Chốt đóng Hướng 1 (hủy Task 38), khóa `E_Nhóm` sạch 6 cột cho Task 37 & chuyển trụ cột Nâng cao sang Hướng 2

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026 | Chốt chuyển Hướng 2 — 08/12/2026]** Dựa trên kết quả sàng lọc Task 31 (`BAO_CAO_THU_NHANH.md`, PR #64): 0/5 ứng viên Tầng 2 đạt chuẩn; ở Tầng 1 chỉ có `U1` (trùng 6 cột liên tục sạch của `E_Nhóm` Bước 5 cơ bản, ablation bỏ độ dài tụt về `+0,0008` có `CI95` chứa `0`). **Quyết định chốt (08/12/2026):** (1) Đóng Hướng 1 và **hủy hoàn toàn Task 38** (kết quả `U5` EDA/BT trong Task 31 dùng làm bằng chứng tăng cường dữ liệu phần Cơ bản); (2) Thay `E_Nhóm` cũ bằng đúng **6 cột liên tục sạch (`U1/E1`)** (loại `cluster_fake_rate_*` bị `PSI = 3,95–6,37`) để chạy Task 37; (3) Chính thức chuyển trụ cột Nâng cao sang **Hướng 2 (`M0 → M1 → M2`)** trên backbone SOTA #1 Tầng 2 (sau Task 40).

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** `06_Results/PRE_REGISTRATION.md` (§4), `08_QuanLyNhom/nhat_ky_thay_doi.md`
- **Mục plan:** 9.1, 9.2, 9.4
- **Cần kết quả của:** 28, 31, 34
- **Kết quả dùng cho:** 37, 49, 50, Hướng 2 Full
- **Các bước:**
  1. **Tổng hợp bằng chứng sàng lọc Task 31**
     - Ghi lý do đóng Hướng 1, giữ kết quả `U5` Task 31 làm bằng chứng tăng cường Cơ bản, và chốt 6 cột liên tục sạch (`U1/E1`) làm `E_Nhóm` chính thức cho Task 37.
  2. **Đăng ký giả thuyết cơ chế & protocol Hướng 2 (`M0/M1/M2`)**
     - Ghi giả thuyết theo ô `polarity × độ dài` & chéo lĩnh vực vào `PRE_REGISTRATION.md` §4.
  3. **Ghi `PRE_REGISTRATION.md` & `nhat_ky_thay_doi.md`**
     - Chốt ngày `08/12/2026` trước khi chạy Task 37 và Full Hướng 2.
- **Xong khi:** `PRE_REGISTRATION.md` §4 và `nhat_ky_thay_doi.md` đã ghi nhận đủ 3 quyết định chốt.

### T4 — Làm giàu + ổn định (28/12/2026–03/01/2027)

Mốc nghiệm thu: *Kết luận Bước 5 (val); demo A1–A6*

#### [37] 4 ngữ cảnh phần Cơ bản D0–D3 (5 seed, val); chốt `(Model*, Ngữ cảnh*)` mạnh nhất cho phần Cơ bản

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026 | Cập nhật 08/12/2026]** Dùng **`E_Nhóm` bản sạch 6 cột liên tục (`U1/E1`)** (đã loại `cluster_fake_rate_*` do `PSI = 3,95–6,37`) và **`E_HQ`** (hồi quy cực tính OOF, chỉ Tầng 2). Chốt kết luận cuối cùng **sau khi xong Task 39, 40, 41** để dùng đúng **SOTA #1 mỗi tầng** (`D_T1`, `D_T2`) trong Pipeline C *(code có thể chuẩn bị trước và điều chỉnh chi tiết pipeline trước khi chạy chính thức)*. Đo riêng `v1_opspam` (benchmark chính) và `v1_deception` (đối chiếu đa miền kèm cảnh báo `probe domain = 0,9875`).

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** `06_Results/b5_phan_tich_lam_giau/raw_vs_enriched`
- **Mục plan:** 8.2
- **Notebook GV:** C7 §2.7, §4.7 (bootstrap ghép cặp để so 2 cấu hình), §7.9 (độ ổn định)
- **Cần kết quả của:** 30, 31, 36, 39, 40, 41 *(OOF từ Task 25 & 33)*
- **Kết quả dùng cho:** 50, 53, 54
- **Các bước:**
  1. **Bốn ngữ cảnh dữ liệu**
     - Tầng 1 (`S2`): `D0 Raw`, `D1 Raw + E_Nhóm` (6 cột sạch).
     - Tầng 2 (`v1_opspam` chính & `v1_deception` đo riêng): `D0 Raw`, `D1 Raw + E_Nhóm` (6 cột sạch), `D2 Raw + E_HQ`, `D3 Raw + E_Nhóm + E_HQ`.
  2. **Ba pipeline mô hình, cùng split (`v1` thuần văn bản)**
     - **Pipeline A (Baseline):** `Logistic Regression` trên `[TF-IDF + cột làm giàu chuẩn hoá trên train]` (cả T1 & T2).
     - **Pipeline B (Model 1 — ML cây):** `LightGBM` trên `[TF-IDF-SVD(128) + cột làm giàu]` (cả T1 & T2).
     - **Pipeline C (Model 2 — SOTA Stacking):** `LightGBM` cây nông (`max_depth=3`) trên `[logit(p_SOTA_OOF) của SOTA #1 mỗi tầng (Task 25/41 cho T1; Task 33/40 cho T2) + cột làm giàu]`.
  3. **Chạy**
     - `run_contexts` với 5 seed (`2026–2030`), chấm `val` bằng bootstrap ghép cặp phân tầng theo dòng (`B = 2000`, `seed = 317`); báo cáo riêng theo tầng và theo từng bộ dữ liệu.
  4. **Kết luận chốt `(Model*, Ngữ cảnh*)` phần Cơ bản**
     - Δ Macro-F1 của `D1, D2, D3` so với `D0` trên từng pipeline, kèm `CI95` và `FPR tố oan`.
     - Chỉ chọn ngữ cảnh làm giàu thay `D0 (Raw)` khi cận dưới `CI95 > 0` và không vượt trần `FPR`; ngược lại chốt tối ưu là `D0 (Raw)`.
  5. **Notebook / Script**
     - `notebooks/05_lam_giau.ipynb` (hoặc script tương ứng), giữ output và ghi nhật ký thực nghiệm.
- **Xong khi:** `b5_phan_tich_lam_giau/raw_vs_enriched` có bảng `D0–D3 × 3 pipeline` và kết luận chốt `(Model*, Ngữ cảnh*)`.

#### [38] ~~Tăng cường không cổng; H0–H3 (5 seed, val) qua cổng G1–G4; đối chứng xáo trộn và nhân bản~~ *(ĐÃ HỦY — 08/12/2026)*

> **[ĐÃ HỦY — CHỐT 08/12/2026 (Task 36 & `08_QuanLyNhom/DE_XUAT_CHUYEN_HUONG2_BO_TASK38.md`)]** Hủy hoàn toàn Task 38 (không chạy bản rút gọn CPU) vì sau sàng lọc Task 31 (`v1`), không có phương pháp làm giàu nâng cao mới nào vượt cổng (`0/5` ứng viên Tầng 2 đạt; `U1` Tầng 1 trùng `E_Nhóm` 6 cột sạch đã chuyển sang Task 37 và ablation bỏ độ dài có `CI95` chứa `0`). Bằng chứng tăng cường dữ liệu phần Cơ bản (`U5`: `EDA`, `Back-Translation` + đối chứng nhân bản) giữ trực tiếp từ Task 31. Trụ cột Nâng cao chuyển sang **Hướng 2 (`M0 → M1 → M2`)**. Khối lượng thay thế cho **Lên**: phân tích lỗi & cơ chế Hướng 2 theo ô `polarity × độ dài` / chéo lĩnh vực (Task `49`) và trang BI CLDL & tổng kết sàng lọc (Task `53`).

- **Trạng thái:** Đã hủy (đóng Hướng 1; xem `06_Results/PRE_REGISTRATION.md` §4 và `08_QuanLyNhom/nhat_ky_thay_doi.md`).

#### [39] 5 seed cho ứng viên top-2 Tầng 2 thuộc nhánh ML/DL

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Như task 32: chạy lại 5 seed trên split mới.

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** Bảng ổn định 5 seed
- **Mục plan:** 10.4
- **Notebook GV:** C7 §2.7, §7.9 (độ ổn định)
- **Cần kết quả của:** 32
- **Kết quả dùng cho:** 45, 50
- **Các bước:**
  1. **Chọn top-2**
     - Hai phương pháp ML/DL tốt nhất trên val theo luật chọn trong PRE_REGISTRATION.
  2. **Chạy 5 seed**
     - Seed 2026–2030, cùng cấu hình đã tinh chỉnh.
  3. **Bảng ổn định**
     - Trung bình ± độ lệch chuẩn, min–max của Macro-F1 và F1 từng lớp.
- **Xong khi:** Bảng ổn định 5 seed cho top-2 nhánh ML/DL.

#### [40] 5 seed cho ứng viên top-2 Tầng 2 thuộc nhánh Transformer/LLM

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Như task 39.

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** Bảng ổn định 5 seed
- **Mục plan:** 10.4
- **Notebook GV:** C7 §2.7, §7.9 (độ ổn định)
- **Cần kết quả của:** 33
- **Kết quả dùng cho:** 40.1, 45, 49, 50
- **Các bước:**
  1. **Như task 39 cho nhánh Transformer/LLM**
     - Lưu checkpoint mọi seed; khoá hash checkpoint của seed dùng cho pipeline.
- **Xong khi:** Bảng ổn định 5 seed cho top-2 nhánh Transformer/LLM.

#### [40.1] Chạy Full Hướng 2 (`M1`, `M2` — 5 seed trên `Qwen2.5-3B`) & kiểm chứng nâng cao so với `M0` và cụm `C5` (Task 37)

> **[Bổ sung theo chốt Task 36 (`08/12/2026`) — Thế chỗ trụ cột Nâng cao sau khi hủy Task 38]** Thực thi giao thức Hướng 2 chính thức đã đăng ký trong `06_Results/PRE_REGISTRATION.md` (§4.3–4.4) trên đúng backbone SOTA #1 Tầng 2 (`Qwen2.5-3B-Instruct + rsLoRA`, mốc `M0` từ Task `40`) và ngữ cảnh **`D0_Raw` thuần văn bản** đã chốt tại Task `37` (không dùng `E_Nhóm`/`E_HQ`, tuyệt đối không mở `test.parquet`).

- **Người phụ trách:** Hải *(nhóm hỗ trợ chia seed GPU Kaggle nếu cần)*
- **Sản phẩm / minh chứng:** `06_Results/h1_nang_cao/huong2_full/` (báo cáo ablation `M0 → M1 → M2`, CSV 5 seed & lát cắt 6 ô `polarity × độ dài` / chéo miền, biểu đồ, bảng ghép Pipeline 2 tầng `C5`), notebook Kaggle giữ nguyên output, khóa SHA-256 checkpoint, `.pt/.parquet` trên Drive và dòng log `06_Results/nhat_ky_thuc_nghiem.csv`
- **Mục plan:** 9.4, 10.4
- **Cần kết quả của:** 34, 36, 37, 40, 41
- **Kết quả dùng cho:** 49 *(bổ sung Phụ lục §5)*, 50 *(đóng băng hệ thống)*, 47 *(cập nhật giá trị nghiệp vụ nếu `M2` thắng)*
- **Các bước:**
  1. **Chạy `M1` & `M2` trên Tầng 2 (`v1_opspam` & `v1_deception` tách riêng, 5 seed `2026–2030`)**
     - **`M0` (đối chứng sẵn từ Task 40):** `Qwen2.5-3B + rsLoRA` thuần văn bản (`text_clean`), Cross-Entropy chuẩn.
     - **`M1` (Gated Fusion + CE):** `Qwen2.5-3B + rsLoRA` + **Gated Semantic–Psycholinguistic Fusion** (12 đặc trưng tâm lý–ngôn ngữ Ott 2011 từ Task `34`, `StandardScaler` chỉ fit trên `train`, cấm `entity/polarity/domain/source/writer_type/ott_fold`) + Cross-Entropy.
     - **`M2` (Gated Fusion + Asymmetric Focal Loss + OOF Calibration):** Kiến trúc `M1` + **Asymmetric Focal Loss** (`α_That=0,60`, `α_Gia=0,40`, `γ=1,5`) + 5-fold OOF Temperature Scaling & quét ngưỡng $\tau_2$ giữ `FPR tố oan <= 10%` (`KPI-03`).
  2. **Đo riêng Tầng 2 & lát cắt cơ chế trên `val`**
     - So sánh `M1 − M0`, `M2 − M1`, `M2 − M0` bằng bootstrap phân tầng theo dòng (`B = 2.000`, `seed = 317`: `entity × y_t2 × polarity` trên `v1_opspam`; `domain × y_t2 × polarity` trên `v1_deception`).
     - Xuất đủ 6 ô `polarity × độ dài` (cùng ngưỡng cắt `train` như Task `40`/`49`), chéo lĩnh vực (`restaurant`, `doctor`) và phân bố giá trị cổng $g$ để Kiệt + Lên nối vào Phụ lục §5 Task `49`.
  3. **Kiểm chứng ghép trên cụm Pipeline mạnh nhất `C5` của Task `37` (`N_val = 3.343`)**
     - Giữ cố định Tầng 1 mạnh nhất (**`DeBERTa-v3-base + CE`**, nạp xác suất `val` sẵn có từ Task `41`/`37`, không train lại Tầng 1), thay Tầng 2 bằng `M1` và `M2` để so trực tiếp `Macro-F1(3 lớp)`, `Recall_Giả`, `FPR tố oan` với mốc **`C5(M0) = 0,8632` (`Recall_Giả = 92,50%`, `FPR = 7,55%`)**.
  4. **Kiểm tra chuẩn Nâng cao (`PRE_REGISTRATION.md` §4.3)**
     - Chỉ tuyên bố `M2` đạt Nâng cao vượt `M0` khi **`CI95` của `Δ Macro-F1 (M2 − M0)` nằm hoàn toàn trên `0`** và giữ **`FPR <= 10%`**, **`Recall_Giả >= 0,80`** (mục tiêu `>= 0,85`). Nếu `CI95` chứa `0`, vẫn báo cáo trung thực để Kiệt + Lâm chốt giữ `M0` ở Task `50`.
- **Xong khi:** Đủ kết quả 5 seed `M1/M2` trên `v1_opspam` & `v1_deception`, bảng ablation `M0 → M1 → M2`, đối chiếu ghép cụm `C5`, khóa SHA-256 checkpoint, up `.pt/.parquet` lên Drive, không mở `test.parquet`.

#### [41] 5 seed cho top-2 Tầng 1; pipeline cuối v1

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Pipeline cuối v1 dùng Tầng 2 chỉ văn bản (+ `polarity` nếu task 14 cho thấy có ích).

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** Bảng ổn định 5 seed; pipeline v1
- **Mục plan:** 10.4, 4
- **Notebook GV:** C7 §2.7, §7.9 (độ ổn định)
- **Cần kết quả của:** 35
- **Kết quả dùng cho:** 42, 45, 46, 47, 50
- **Các bước:**
  1. **5 seed cho top-2 Tầng 1**
     - Như task 39.
  2. **Pipeline cuối v1**
     - Chọn mô hình Tầng 1, Tầng 2 theo luật trong PRE_REGISTRATION (trung bình 5 seed trên val).
     - Ghép với τ đã chọn (task 35); chấm val.
  3. **Khoá**
     - Ghi SHA-256 checkpoint pipeline v1 vào `05_Model/checkpoint_lock.json`.
- **Xong khi:** Bảng ổn định Tầng 1; pipeline v1 chạy được trên val, checkpoint đã khoá.

#### [42] Demo Giai đoạn A: chức năng A1–A6

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** A1 nhập văn bản (+ cực tính tuỳ chọn); bỏ rating, VP, tiêu đề, sản phẩm. Dữ liệu mẫu lấy từ val mới.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 03_SourceCode/demo/
- **Mục plan:** 11.3
- **Notebook GV:** C7 §7.13 (FastAPI + Streamlit; nhãn + xác suất + lý do; thanh trượt ngưỡng); C8 §7.9 (chấm điểm có lý do)
- **Cần kết quả của:** 41
- **Kết quả dùng cho:** 46, 48, 52, 53
- **Các bước:**
  1. **Khung app Streamlit `03_SourceCode/demo/`**
     - Một app nhiều trang: Dự đoán, Lô, Độ đo test, BI CLDL, Làm giàu, Giám sát.
     - Trang của người khác để file trống có tiêu đề, họ chỉ cần viết nội dung.
  2. **A1–A4, A6**
     - A1: nhập 1 review (văn bản, rating, VP, tiêu đề, sản phẩm) và tải CSV theo lô.
     - A2: gọi đúng `src.serve.preprocess`; `tests/test_preprocess.py` so kết quả train và serve trên 500 dòng, trùng 100%.
     - A3: nạp checkpoint, kiểm SHA-256 khớp `checkpoint_lock.json`.
     - A4: hiện nhãn, p_AI, p_Gia, hành động, lý do (top từ/đặc trưng), bảng và biểu đồ.
     - A6: danh sách review cần ưu tiên kiểm duyệt kèm lý do; kích thước hàng đợi; số tố oan dự kiến.
  3. **A5**
     - Làm khung trang Độ đo test; số thật có ở T6 (task 52).
- **Xong khi:** A1–A4, A6 chạy được; các trang khác có khung để B và A cắm vào.

#### [43] Dashboard BI v1 (KPI + trang BI CLDL, dùng hàm tính CLDL của Lên)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Trang BI theo các chiều mới (lĩnh vực, khách sạn, cực tính, nguồn, nhãn).

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** Trang BI trong demo
- **Mục plan:** 12.4, 7, 11.3
- **Notebook GV:** C5 §7.6 (trực quan hoá), §9 lỗi 7 (dashboard ≤ 9 thành phần, con số có ngữ cảnh); C4 §7.4–7.6 (kho độ đo, cảnh báo phân cấp, 5 trụ cột quan sát)
- **Cần kết quả của:** 21, 27
- **Kết quả dùng cho:** 48
- **Các bước:**
  1. **Trang BI trong app**
     - Thẻ KPI (mục 12.4) với giá trị hiện tại và mục tiêu.
     - Trang BI CLDL: gọi `score_quality` của Lên, hiện 6 khía cạnh theo phiên bản và theo lô, biểu đồ theo lô.
  2. **Nếu dùng Power BI**
     - Để riêng 1 file `.pbix` trong `06_Results/b2_kien_truc_bi/`; trang trong app vẫn phải có.
- **Xong khi:** Trang BI v1 hiển thị KPI và CLDL từ dữ liệu thật.

#### [44] Viết Ch.2 (công trình liên quan, lý thuyết làm giàu); chuẩn bị khung phân tích vì sao

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Ch.2 thêm Ott 2011, Ott 2013, Li 2014 và các bài dùng OpSpam/Deception (Mohawesh et al. 2021, 2024).

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** 01_BaoCao/chuong/C2
- **Mục plan:** 17.1, 6.0, 9.2
- **Cần kết quả của:** 19, 28
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Viết Ch.2**
     - Công trình liên quan: gom bảng khảo sát của Lên, Khánh, Hải, Lâm, Kiệt; chia theo Tầng 1, Tầng 2, làm giàu, CLDL.
     - Bảng so sánh ≥ 5 công trình (dữ liệu, phương pháp, kết quả, hạn chế).
     - Lý thuyết làm giàu: ngang/dọc, các ngữ cảnh khai thác.
  2. **Khung phân tích "vì sao" cho task 49**
     - Mẫu bảng tách Δ theo lớp, tầng, ô VP × rating, độ dài; mẫu ví dụ ca được sửa/bị hỏng.
- **Xong khi:** Nháp Ch.2 trong `01_BaoCao/chuong/C2`; có khung phân tích vì sao.

### T5 — Phân tích lỗi + quyết định H1/H2 + đóng băng (04–10/01/2027)

Mốc nghiệm thu: *PRE_REGISTRATION có hash; demo A7*

#### [45] Phân tích lỗi trên val và giải thích mô hình (mỗi người phần mình)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Phân tích lỗi theo `polarity`, khách sạn, độ dài thay cho ô VP × rating và category.

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 06_Results/b7_danh_gia/
- **Mục plan:** 10.4
- **Notebook GV:** C7 §7.10 (phân tích lỗi, giải thích), §4.7 + §5.6 (độ quan trọng hoán vị); C10 §7.7 (phân tích lỗi trên ca dự đoán sai)
- **Cần kết quả của:** 39, 40, 41
- **Kết quả dùng cho:** 46, 47
- **Các bước:**
  1. **Mỗi người phân tích phần mình, chỉ trên **val****
     - Ma trận nhầm lẫn.
     - Lỗi theo ô VP × rating, theo độ dài, theo category.
     - Đọc tay 50 mẫu sai, xếp nhóm nguyên nhân (ví dụ: review quá ngắn, giọng quảng cáo, mâu thuẫn rating).
  2. **Giải thích mô hình**
     - SHAP cho mô hình GBM; LIME hoặc Integrated Gradients cho Transformer; vài ví dụ minh hoạ.
  3. **Gom**
     - Lâm ghép thành 1 mục chung trong `06_Results/b7_danh_gia/`.
- **Xong khi:** `b7_danh_gia/` có phân tích lỗi cho Tầng 1, Tầng 2 và pipeline.

#### [46] Bước 8: kế hoạch giám sát mô hình, ≥ 4 chế độ lỗi kèm hành động khắc phục, cơ chế huấn luyện lại; trang Giám sát trên demo (PSI, cảnh báo)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Bỏ PSI theo thời gian (S1 không có ngày); dùng PSI theo lô giả lập và theo khách sạn. Thêm chế độ lỗi "lệch lĩnh vực" (review ngoài khách sạn).

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** 06_Results/b8_giam_sat/; trang Giám sát
- **Mục plan:** 11.1, 11.2
- **Notebook GV:** C7 §2.9, §4.5, §6.7 (PSI, JSD, KS), §7.14–7.15 (mẫu kế hoạch giám sát slide 62); C4 §2.6 (4 chế độ lỗi), §4.4 (cảnh báo phân cấp); C8 §7.10; C10 §9 lỗi 7 (PSI cao chưa chắc phải huấn luyện lại)
- **Cần kết quả của:** 41, 42, 45
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Kế hoạch giám sát**
     - Bảng chỉ số – ngưỡng – tần suất – hành động theo mục 11.1 (PSI > 0,25 → xem xét huấn luyện lại).
  2. **Chế độ lỗi**
     - ≥ 4 chế độ lỗi (mục 11.2): rò rỉ thời gian; thiếu dữ liệu, bất nhất nguồn; trôi phân phối; nhãn nhiễu và mất cân bằng; mỗi cái có dấu hiệu nhận biết và hành động.
  3. **Cơ chế huấn luyện lại**
     - Định kỳ, theo kích hoạt, champion–challenger (điều kiện thay mô hình).
  4. **Trang Giám sát**
     - Tải 1 lô → tính PSI từng đặc trưng và phân phối p_AI, p_Gia so với train (dùng `psi` của Lên).
     - Tô màu theo ngưỡng 0,1 / 0,25; hiện cảnh báo và hành động gợi ý.
- **Xong khi:** `b8_giam_sat/` đủ 3 phần; trang Giám sát chạy trên lô tải lên.

#### [47] Giá trị nghiệp vụ: quy đổi kết quả ra chi phí kiểm duyệt, số review giả bắt được, tỷ lệ buộc tội oan

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Tỷ lệ Giả 50% của OpSpam khác thực tế: quy đổi theo tỷ lệ giả định (ví dụ 5%, 10%, 15%) và ghi rõ giả định. Bỏ quy tắc VP = N làm mốc so sánh; dùng baseline mới của task 14.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 06_Results/b7_danh_gia/
- **Mục plan:** 10.4
- **Notebook GV:** C7 §3.11, §4.3, §7.8 (quy đổi giá trị nghiệp vụ), §8; C4 §8.2 (quy tắc 1-10-100)
- **Cần kết quả của:** 41, 45
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Quy đổi trên mỗi 10.000 review (dùng số val)**
     - Số review giả/AI bị chặn; số khách thật bị tố oan; kích thước hàng đợi.
     - Số giờ kiểm duyệt (giả định thời gian/review, ghi rõ là giả định).
     - Chi phí theo ma trận C_FN, C_FP (ghi giả định).
  2. **So với hiện trạng**
     - Quy tắc VP = N và kiểm duyệt ngẫu nhiên.
  3. **T6**
     - Thay số val bằng số test sau task 51.
- **Xong khi:** Bảng giá trị nghiệp vụ, giả định ghi rõ.

#### [48] Demo A7 (BI CLDL cho lô tải lên)

- **Người phụ trách:** Khánh
- **Sản phẩm / minh chứng:** Trang BI CLDL
- **Mục plan:** 11.3 (A7)
- **Notebook GV:** C4 §7.4–7.7 (đo theo lô, cảnh báo, cổng chất lượng); C5 §7.6
- **Cần kết quả của:** 42, 43
- **Kết quả dùng cho:** 52
- **Các bước:**
  1. **Trang BI CLDL cho lô tải lên**
     - Người dùng tải CSV → chấm 6 khía cạnh và PSI cho lô đó.
     - Hiện trước/sau khi áp 4 cải thiện của Lên.
- **Xong khi:** A7 đạt: tải CSV lên là thấy điểm CLDL, PSI, trước/sau.

#### [49] Kiểm chứng giả thuyết cơ chế trên kết quả của Lên (lợi ở đâu, vì sao)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Tách Δ theo `polarity`, độ dài, loại lỗi thay cho ô VP × rating.

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** 06_Results/h1_nang_cao/phan_tich_vi_sao
- **Mục plan:** 9.1
- **Cần kết quả của:** 36, 38
- **Kết quả dùng cho:** 50
- **Các bước:**
  1. **Đối chiếu giả thuyết**
     - Lấy giả thuyết ghi trước (task 36), so với kết quả task 38: đúng, sai hay một phần.
  2. **Phân tích lợi ở đâu**
     - Tách Δ theo lớp, tầng, ô VP × rating, độ dài, loại lỗi.
     - Đếm ca được sửa và ca bị làm hỏng, mỗi loại 3–5 ví dụ.
  3. **Phân tích vì sao**
     - Ablation từng thành phần của E; SHAP/độ quan trọng đặc trưng.
     - Thay đổi s_leak, s_drift, s_ent và vị trí trên mặt phẳng chẩn đoán AccTEMPO.
  4. **Giới hạn**
     - Nêu điều kiện E không lợi.
- **Xong khi:** `h1_nang_cao/phan_tich_vi_sao` trả lời: giả thuyết đúng hay sai, lợi ở đâu, vì sao.

#### [50] Cùng Lâm: quyết định Hướng 1 hay Hướng 2; đóng băng PRE_REGISTRATION (ghi hash)

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** PRE_REGISTRATION.md có hash
- **Mục plan:** 9.4, 10.5
- **Cần kết quả của:** 37, 38, 39, 40, 41, 49
- **Kết quả dùng cho:** 51
- **Các bước:**
  1. **Quyết định H1/H2 (cùng Lâm)**
     - Áp đúng luật đã ghi trong PRE_REGISTRATION, chỉ dùng số val/OOF.
     - Không đạt thì chuyển sang khung Hướng 2 của Hải (task 34).
  2. **Hoàn chỉnh PRE_REGISTRATION**
     - Danh sách hệ thống sẽ chấm test, τ, độ đo, ngưỡng chấp nhận, luật kết luận.
  3. **Đóng băng**
     - Tính SHA-256 file, ghi vào biên bản họp; từ đây không sửa file nữa.
- **Xong khi:** PRE_REGISTRATION có hash; quyết định H1/H2 có biên bản.
- **Lưu ý:** Không dời mốc này: đây là mốc đóng băng trước khi đọc test.

### T6 — Đọc test 1 lần + demo đủ (11–17/01/2027)

Mốc nghiệm thu: *Số liệu chốt; demo A1–A9 đạt*

#### [51] Chạy 90_final_test.py đúng 1 lần; tạo so_lieu_chot.json; ghi TEST_ACCESS_LOG

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Test là split mới (task 11 làm lại), gồm test OpSpam và test Deception (nếu có), chấm cùng một lần. Test cũ đã nghỉ hưu, không mở.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 06_Results/so_lieu_chot.json
- **Mục plan:** 10.5
- **Cần kết quả của:** 50
- **Kết quả dùng cho:** 52, 55
- **Các bước:**
  1. **Chuẩn bị**
     - Kiểm PRE_REGISTRATION đúng hash; kiểm mọi checkpoint đúng `checkpoint_lock.json`.
  2. **Chạy `scripts/90_final_test.py` đúng 1 lần**
     - Script nạp checkpoint đã khoá, chấm test cho mọi hệ thống đã đăng ký, không huấn luyện lại.
     - Mỗi lần mở test ghi 1 dòng `TEST_ACCESS_LOG.csv` (ngày, người, lý do).
  3. **Lưu**
     - `06_Results/so_lieu_chot.json` và file dự đoán test; báo cả nhóm.
  4. **Nếu phát hiện lỗi code sau đó**
     - Sửa, chạy lại, báo cáo **cả hai** lần trong `nhat_ky_thay_doi.md`.
- **Xong khi:** `so_lieu_chot.json`, file dự đoán test, log truy cập test.

#### [52] Demo A5 khớp 100% số liệu chốt; đạt A1–A9; Giai đoạn B (giao diện)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Số liệu chốt lấy từ lần chạy trên dữ liệu mới.

- **Người phụ trách:** Lâm
- **Sản phẩm / minh chứng:** 03_SourceCode/demo/
- **Mục plan:** 11.3
- **Notebook GV:** C7 §7.13 (dịch vụ dự đoán, danh sách ưu tiên kèm lý do)
- **Cần kết quả của:** 42, 48, 51
- **Kết quả dùng cho:** 56, 59
- **Các bước:**
  1. **A5**
     - Trang Độ đo test tính lại độ đo trực tiếp từ file dự đoán test, so khớp 100% với `so_lieu_chot.json`; có nút kiểm hash.
  2. **Kiểm A1–A9**
     - Chạy lần lượt theo bảng mục 11.3; A9: một lượt ≤ 3 phút (nạp sẵn mô hình, `st.cache_resource`).
  3. **Giai đoạn B**
     - Bố cục, màu, chữ; chạy thử trên máy trình chiếu.
- **Xong khi:** Demo đạt A1–A9 trên máy trình chiếu.

#### [53] Trang Làm giàu trên demo, cả Bước 5 (4 ngữ cảnh) và Hướng 1 (Raw và có làm giàu, trạng thái cổng)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Đổi nguồn số liệu sang kết quả task 37, 38 chạy lại trên S1 mới.

- **Người phụ trách:** Lên
- **Sản phẩm / minh chứng:** 03_SourceCode/demo/
- **Mục plan:** 11.3, 8.2, 9.4
- **Cần kết quả của:** 37, 38, 42
- **Kết quả dùng cho:** 56
- **Các bước:**
  1. **Phần Bước 5**
     - Bảng D0–D3 do Kiệt bàn giao (task 54) và đoạn diễn giải.
  2. **Phần Hướng 1**
     - Raw và có làm giàu, trạng thái 4 cổng, kết quả đối chứng.
  3. **Tương tác**
     - Chọn 1 review để xem đặc trưng làm giàu và thay đổi dự đoán của nó.
- **Xong khi:** Trang Làm giàu đủ 2 phần, số khớp `so_lieu_chot.json`.

#### [54] Bàn giao bảng kết quả Bước 5 cho Lên đưa lên trang Làm giàu; viết nội dung diễn giải

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Bảng Bước 5 lấy từ task 37 chạy lại.

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** Bảng kết quả Bước 5; văn bản diễn giải
- **Mục plan:** 8.2
- **Cần kết quả của:** 37
- **Kết quả dùng cho:** 56
- **Các bước:**
  1. **Bàn giao**
     - Bảng kết quả Bước 5 (file CSV) cho Lên.
  2. **Viết diễn giải**
     - 3–5 câu tiếng nghiệp vụ: làm giàu nào có ích, cho tầng nào, vì sao.
- **Xong khi:** Lên nhận được bảng và văn bản, dán thẳng vào trang.

#### [55] Sinh bảng/hình từ số liệu chốt; viết chương báo cáo phần mình (xem sheet Báo cáo & Slide)

> **[Đổi dữ liệu T2 — ĐÃ CHỐT 06/12/2026]** Không trộn số của S1 cũ với S1 mới. Nếu nhắc kết quả cũ thì đặt trong mục riêng "bản S1 cũ (Hollenbeck)" và ghi rõ lý do đổi.

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 01_BaoCao/chuong/
- **Mục plan:** 16, 17.1
- **Notebook GV:** §8 mọi notebook (insight → hành động → KPI → hạn chế); C7 §2.12 (bảng hạng mục ↔ chương báo cáo)
- **Cần kết quả của:** 51
- **Kết quả dùng cho:** 57, 58
- **Các bước:**
  1. **Script sinh bảng/hình**
     - `scripts/91_collect_numbers.py` đọc `so_lieu_chot.json`, xuất bảng và hình cho báo cáo; không gõ tay số.
  2. **Viết chương**
     - Mỗi người viết phần mình theo bảng 17.1 vào `01_BaoCao/chuong/`.
- **Xong khi:** Mọi bảng/hình sinh từ số liệu chốt; nháp từng chương đủ.

### T7 — Hồ sơ (18–24/01/2027)

Mốc nghiệm thu: *Hồ sơ hoàn chỉnh*

#### [56] Tái lập trên máy sạch: clone, cài, chạy notebook 01–08 không lỗi, chạy demo

- **Người phụ trách:** Kiệt
- **Sản phẩm / minh chứng:** Biên bản tái lập
- **Mục plan:** 16, 18
- **Cần kết quả của:** 52, 53, 54
- **Kết quả dùng cho:** 61
- **Các bước:**
  1. **Máy sạch**
     - Máy chưa từng chạy dự án (hoặc môi trường ảo mới).
  2. **Làm theo README, không hỏi ai**
     - Clone repo, cài `requirements.txt`, tải dữ liệu và checkpoint theo hướng dẫn.
     - Chạy notebook 01–08 từ đầu tới cuối; chạy demo.
  3. **Biên bản**
     - Ghi từng lỗi gặp và người phụ trách sửa; chạy lại tới khi không lỗi; so số với `so_lieu_chot.json`.
- **Xong khi:** Biên bản tái lập ghi "chạy được" và số khớp.

#### [57] Báo cáo 30–50 trang (DOCX + PDF), đúng định dạng

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 01_BaoCao/
- **Mục plan:** 17.1
- **Notebook GV:** C7 §2.12 (hạng mục ↔ chương báo cáo); C10 §7.13 (bảng kiểm đồ án slide 63)
- **Cần kết quả của:** 55
- **Kết quả dùng cho:** 60, 61
- **Các bước:**
  1. **Ghép báo cáo**
     - 30–50 trang; A4; Times New Roman 13; giãn dòng 1,5; lề trái 3 cm, các lề khác 2 cm.
  2. **Phụ lục**
     - Cài đặt và chạy, cấu trúc mã, nhật ký thực nghiệm, nhật ký thay đổi, khai báo AI.
  3. **Kiểm**
     - Trích dẫn đủ; số khớp `so_lieu_chot.json`; xuất DOCX + PDF.
- **Xong khi:** Báo cáo hoàn chỉnh trong `01_BaoCao/`.

#### [58] Slide (PPTX + PDF)

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 02_Slides/
- **Mục plan:** 17.2
- **Cần kết quả của:** 55
- **Kết quả dùng cho:** 60, 61
- **Các bước:**
  1. **Slide**
     - Bố cục 10 mục; mỗi người làm phần mình trình bày (bảng 17.2); số lấy từ `so_lieu_chot.json`.
  2. **Xuất**
     - PPTX + PDF vào `02_Slides/`.
- **Xong khi:** Slide hoàn chỉnh.

#### [59] Video demo dự phòng (≤ 3 phút một lượt) và kịch bản demo

- **Người phụ trách:** Hải
- **Sản phẩm / minh chứng:** 07_Demo/
- **Mục plan:** 11.3 (A9)
- **Cần kết quả của:** 52
- **Kết quả dùng cho:** 60
- **Các bước:**
  1. **Kịch bản demo**
     - Thứ tự trang, câu nói, dữ liệu mẫu dùng khi demo.
  2. **Video dự phòng**
     - Quay màn hình 1 lượt ≤ 3 phút theo kịch bản; lưu `07_Demo/`.
- **Xong khi:** Video + kịch bản trong `07_Demo/`.

#### [60] Video thuyết trình đủ thành viên; tập dượt; hỏi đáp thử

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 07_Demo/; ngân hàng câu hỏi
- **Mục plan:** 5, 17.2
- **Notebook GV:** C7 §2.12 (4 câu hỏi bảo vệ thường gặp); §9 "Lỗi thường gặp" của C4, C5, C7, C8
- **Cần kết quả của:** 57, 58, 59
- **Kết quả dùng cho:** 61
- **Các bước:**
  1. **Video thuyết trình**
     - Đủ thành viên, mỗi người phần mình.
  2. **Tập dượt**
     - Bấm giờ; hỏi đáp thử với ngân hàng câu hỏi phản biện, mỗi người bị hỏi cả phần của người khác.
- **Xong khi:** Video thuyết trình; ngân hàng câu hỏi có đáp án.

### T8 — Dự phòng + nộp (25–31/01/2027)

Mốc nghiệm thu: *Nộp hồ sơ, báo cáo trước lớp*

#### [61] Sửa lỗi phát sinh; nộp hồ sơ lên Drive; báo cáo trước lớp

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** Hồ sơ 01–08 trên Drive
- **Mục plan:** 19; mục 4 của PDF yêu cầu
- **Cần kết quả của:** 56, 57, 58, 60
- **Kết quả dùng cho:** 62
- **Các bước:**
  1. **Kiểm hồ sơ**
     - Đối chiếu checklist mục 19; đủ thư mục 01–08 và README.
  2. **Quét bí mật**
     - Tìm khoá API, token, email trong repo trước khi nộp.
  3. **Nộp và báo cáo**
     - Đưa lên Drive của nhóm; báo cáo trước lớp.
- **Xong khi:** Hồ sơ đủ trên Drive; đã báo cáo.

#### [62] Chốt % đóng góp thực tế (sheet Đánh giá đóng góp)

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 08_QuanLyNhom/PhanCong/
- **Mục plan:** 5
- **Cần kết quả của:** 61
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Tự đánh giá**
     - Mỗi người đối chiếu số task Xong ở sheet Công việc theo tuần với nhật ký.
  2. **Chốt % đóng góp**
     - Điền sheet Đánh giá đóng góp, tổng đúng 100%.
- **Xong khi:** Sheet Đánh giá đóng góp đủ và tổng 100%.

### Hằng tuần — Việc lặp lại (Mỗi tuần)

Mốc nghiệm thu: *Biên bản họp; buổi dạy lại*

#### [63] Họp nhóm; thư ký xoay vòng ghi biên bản

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 08_QuanLyNhom/BienBanHop/
- **Mục plan:** 5
- **Cần kết quả của:** --
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Họp**
     - Mỗi người báo 3 ý: đã xong gì, đang kẹt gì, đang chờ kết quả ID nào.
  2. **Biên bản**
     - Thư ký tuần đó ghi vào `08_QuanLyNhom/BienBanHop/`; cập nhật cột Trạng thái, % trong bảng phân công.
- **Xong khi:** Mỗi tuần có 1 biên bản.

#### [64] Buổi "dạy lại" 30 phút: mỗi người trình bày lại phần của người khác 5 phút

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** Ghi trong biên bản họp
- **Mục plan:** 5
- **Cần kết quả của:** --
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Buổi dạy lại 30 phút**
     - Mỗi người trình bày lại phần **của người khác** trong 5 phút; người phụ trách sửa chỗ hiểu sai.
- **Xong khi:** Biên bản ghi ai trình bày phần nào.

#### [65] Ghi nhật ký thực nghiệm cho mọi lượt chạy (kèm notebook có output và hash checkpoint); ghi khai báo công cụ AI khi dùng

- **Người phụ trách:** Cả nhóm
- **Sản phẩm / minh chứng:** 06_Results/nhat_ky_thuc_nghiem.csv; khai_bao_cong_cu_AI.md
- **Mục plan:** 16
- **Cần kết quả của:** --
- **Kết quả dùng cho:** --
- **Các bước:**
  1. **Nhật ký thực nghiệm**
     - Mỗi lượt chạy gọi `log_run`, đủ cột `notebook` và `checkpoint_sha256`.
  2. **Notebook và checkpoint**
     - Giữ output khi commit; huấn luyện có checkpoint khoá hash.
  3. **Khai báo AI**
     - Ghi `khai_bao_cong_cu_AI.md`: ngày, người, công cụ, phần nào, đã kiểm chứng ra sao.
- **Xong khi:** Mọi số trong `so_lieu_chot.json` truy được về 1 dòng nhật ký và 1 notebook có output.
