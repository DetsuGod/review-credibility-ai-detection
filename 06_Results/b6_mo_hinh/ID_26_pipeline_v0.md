# Task [26 — bản `v1`] Pipeline 2 tầng (`src/serve/preprocess.py` & `src/pipeline/`)

> **Trạng thái (`v1`):** Hoàn tất chạy thử end-to-end trên **`v1_opspam`** (`val N = 6.376` tổng, **`N = 3.343` có nhãn 3 lớp `y_3lop`**, tuyệt đối không mở `test.parquet`) và kiểm tra **cảnh báo lệch lĩnh vực** trên **`v1_deception`** (`val N = 566`). Thay thế hoàn toàn bản `v0` cũ theo quy tắc #12 của `CONTRIBUTION.md`.
> **Script tái lập:** `03_SourceCode/scripts/04_pipeline_v0.py` (`seed = 317`).
> **Tệp kết quả máy:** `06_Results/b6_mo_hinh/id26_outputs/pipeline_v0_summary.json` và dòng `T26_pipeline_v1_val` trong `06_Results/nhat_ky_thuc_nghiem.csv`.

---

## 1. Kiến trúc mã nguồn dùng chung (`v1` thuần văn bản)

1. **Tiền xử lý thống nhất train / đánh giá / phục vụ (`03_SourceCode/src/serve/preprocess.py`):**
   - Tái sử dụng `src.quality.dq.normalize_text` (giải mã HTML entity, Unicode NFC, đổi nháy cong sang thẳng, bỏ ký tự điều khiển, gộp khoảng trắng `\s+` -> `' '` theo Quyết định `05/12/2026`).
   - Chạy trên bộ `v1` thuần văn bản (không có `review_title`, `n_helpful`, `n_photos`): tự gán `has_t2_meta = False`, `title_missing = 1.0`, `helpful_missing = 1.0`, và loại trừ thiết kế toàn bộ cột rò rỉ (`vp`, `rating`, `category_raw`, `product_id`, `product_title`, `review_date`).
   - Kiểm chứng **khớp 100% từng bit** giữa chạy lô (`batch`) và chạy từng dòng (`single-row serve`) trên `500` dòng thật của `v1_opspam/train.parquet` (`03_SourceCode/tests/test_preprocess.py`) và `20` dòng `v1_opspam/val.parquet` trong script.

2. **Pipeline 2 tầng (`03_SourceCode/src/pipeline/two_tier.py`):**
   - Thực thi đúng hàm $f(x)$ (Plan §2.3 & §4) với cấu hình chính bản `v1` là **Tầng 2 chỉ văn bản (`g2_meta=None, g2_text=g2_text`)**:
     - **Tầng 1 (`g₁`):** Train **chỉ trên nguồn `S2`** (`N = 28.259` dòng), chấm `p_ai` từ `text_clean`; nếu $p_{\text{AI}} \ge \tau_1$ → `AI_Generated`.
     - **Tầng 2 (`g₂_text`):** Train trên nguồn **`S1` (`v1_opspam`**, `N = 959` dòng); nếu $p_{\text{AI}} < \tau_1$, định tuyến qua `fallback_text` (tương thích luôn chế độ `meta` nếu sau này có ứng dụng phục vụ truyền thêm metadata), nếu $p_{\text{Giả}} \ge \tau_2$ → `Human_Fake`, ngược lại → `Human_Authentic`.
   - `predict_for_eval()` giữ đầy đủ cột phân tầng (`group_id`, `source`, `entity`, `polarity`, `domain`) để bootstrap phân tầng trên `v1_opspam` & `v1_deception`, đồng thời xuất nhãn hành động `Dang / Hang doi / Chan` (`allow / queue / block_ai / block_fake`).

---

## 2. Kết quả chạy thử trên `v1_opspam` `val` (`τ₁ = 0,5`, `τ₂ = 0,5`)

- **Thành phần tập đánh giá 3 lớp (`y_3lop` non-null, `N = 3.343`):** `AI_Generated = 3.024` (`90,46%`), `Human_Fake = 160` (`4,79%`), `Human_Authentic = 159` (`4,76%`) — loại `3.033` dòng `S2-OR` không có nhãn Thật/Giả.
- **Bootstrap phân tầng CI95 (`B = 2.000`, `seed = 317`, theo `source × y_true × polarity`):**

| Cấu hình Pipeline `v1` (`τ₁ = 0,5, τ₂ = 0,5`) | `Macro-F1` (3 lớp) [`CI95`] | `F1_Authentic` | `F1_Fake` | `F1_AI` | `Recall_Fake` | `FPR tố oan` [`CI95`] | `Balanced Acc` | `Accuracy` | `ROC-AUC` | `PR-AUC` |
|---|---|---|---|---|---|---|---|---|---|---|
| **`T1(LR S2) + T2(LR OpSpam Text-only)`** | **`0,740093`** `[0,7157, 0,7646]` | `0,545825` | `0,715405` | `0,959050` | `0,856250` | **`15,72%`** `[10,06%, 22,01%]` | `0,873548` | `0,914747` | `0,993580` | `0,921683` |

- **Ma trận nhầm lẫn trên `v1_opspam` `val` (`N = 3.343`):**
  - `true_Human_Authentic (159)`: đoán `Human_Authentic = 134`, `Human_Fake = 24`, `AI_Generated = 1`.
  - `true_Human_Fake (160)`: đoán `Human_Authentic = 23`, `Human_Fake = 137`, `AI_Generated = 0`.
  - `true_AI_Generated (3.024)`: đoán `Human_Authentic = 175`, `Human_Fake = 62`, `AI_Generated = 2.787`.
- **Phân nhánh định tuyến trên toàn `v1_opspam` `val` (`N = 6.376`, gồm `3.033` dòng `S2-OR`):**
  - `skipped_ai`: `2.946` dòng (`2.787` AI đúng + `1` S1 OpSpam bị tố oan + `158` `S2-OR` bị T1 đoán AI).
  - `fallback_text`: `3.430` dòng (`has_t2_meta = False` trên `100%` tập `v1`), hành động kiểm duyệt: `Chan = 3.725`, `Dang = 2.651`.
- **Nhận xét tích hợp:**
  - `Accuracy` đạt tới `91,47%` (`ROC-AUC = 0,9936`) dù `F1_Authentic` mới là `0,5458` — nguyên nhân trực tiếp do `AI_Generated` chiếm `90,46%` mẫu (đúng cảnh báo Notebook GV C7 §6.1), và `237` dòng AI sót từ Tầng 1 (`175 -> Authentic`, `62 -> Fake`) rơi xuống Tầng 2 kéo giảm mạnh `F1` của cả hai lớp Người so với chấm riêng Tầng 2 (`0,8517` & `0,8536`).
  - Việc nâng Tầng 1 lên `LightGBM` (Task 24 `v1`) / Transformer (Task 25) để giảm AI lọt T1 và tối ưu cặp $(\tau_1, \tau_2)$ ở Task 35 sẽ tác động trực tiếp lên `F1_Authentic` & `FPR_to_oan`.

---

## 3. Cảnh báo lệch lĩnh vực (`v1_opspam S1` & `v1_deception`)

| Tập kiểm tra lệch lĩnh vực (100% Người) | `N` | `T1 FPR (Nguoi -> AI)` | `F1_Authentic` | `F1_Fake` | `Macro-F1` (2 lớp Người) | `Macro-F1` (3 lớp)* | `FPR tố oan` (End-to-End) |
|---|---|---|---|---|---|---|---|
| `v1_opspam` S1 (`hotel` khách sạn unseen) | `319` | `0,31%` (`1/319`) | — | — | `0,8517 / 0,8536` | — | **`15,72%`** (`25/159`) |
| `v1_deception` toàn bộ `val` | `566` | `0,35%` (`2/566`) | `0,754098` | `0,813084` | **`0,783591`** | `0,522394` | **`23,01%`** |
| `v1_deception` **ngoài OpSpam** (`hotel emp + rest + doc`) | `247` | `0,40%` (`1/247`) | `0,581395` | `0,772586` | **`0,676991`** | `0,451327` | **`37,50%`** |
| — Miền `hotel` (`v1_deception`) | `375` | `0,27%` (`1/375`) | `0,783626` | `0,820639` | `0,802133` | `0,534755` | `15,72%` |
| — Miền `restaurant` (`v1_deception`) | `80` | `0,00%` (`0/80`) | `0,794521` | `0,827586` | `0,811054` | `0,540702` | `27,50%` |
| — Miền `doctor` (`v1_deception`) | `111` | `0,90%` (`1/111`) | `0,575342` | `0,783784` | `0,679563` | `0,453042` | **`47,50%`** |

> **Cảnh báo lệch lĩnh vực:** *(Ghi chú `*`: do `v1_deception` có `0` mẫu `AI_Generated`, `F1_AI = 0` khi có 1–2 ca dương giả T1 làm `Macro-F1` 3 lớp tụt về ~`2/3` giá trị 2 lớp).* Khi giữ Tầng 1 ổn định ở miền mới (`FPR_T1 = 0,31%–0,40%`), điểm nghẽn lệch lĩnh vực nằm ở **Tầng 2 train trên `hotel` MTurk (`v1_opspam`)**: sang miền `restaurant` `FPR` tăng lên `27,50%` và sang miền `doctor` nhảy vọt lên **`47,50%`** (`Macro-F1` 2 lớp rớt từ `0,80+` xuống `0,6796`, phần ngoài OpSpam `N=247` đạt `0,6770` với `FPR = 37,50%`). Do đó không được lấy ngưỡng chốt trên `OpSpam` áp dụng thẳng không kiểm chứng cho miền `doctor`/`restaurant` nếu chưa fine-tune hoặc hiệu chỉnh miền riêng.
