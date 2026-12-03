# BƯỚC 2: KIẾN TRÚC DỮ LIỆU LỚN, DELTA LAKEHOUSE VÀ LƯỢC ĐỒ HÌNH SAO (TASK 27)

- **Người thực hiện:** Lâm *(làm hỗ trợ/đổi Task 27 với Khánh)*
- **Tham chiếu kế hoạch:** `KeHoach/KE_HOACH_DO_AN_DS317.md` (§12.1–12.4) & `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md` (ID 27)
- **Tham chiếu Notebook GV:**
  - `TaiLieu/NotebookGV/DS317_C5_cac_thanh_phan_chinh_cua_bi.ipynb` (§2.1–2.6, §4.3, §7.2–7.4, §9)
  - `TaiLieu/NotebookGV/DS317_C4_do_luong_giam_sat_chat_luong_du_lieu.ipynb` (§7.7)
- **Đầu vào đối chiếu từ Task 12:** `06_Results/b3_eda/tu_dien_du_lieu.csv`, `06_Results/b3_eda/BAO_CAO_EDA.md`, `04_Data/processed/HASHES.json`
- **Phục vụ trực tiếp cho:** Task 43 (Dashboard BI v1) và Ch.6 Báo cáo đồ án

---

## 1. Sơ đồ 7 Thành phần Kiến trúc Dữ liệu Lớn & Bảng Công nghệ (§12.1)

Sơ đồ chi tiết được lưu tại:
- File nguồn chỉnh sửa được: `06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.drawio`
- Hình xuất chuẩn: `06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png`

### 1.1 Ánh xạ 7 Thành phần Kiến trúc ↔ 5 Thành phần BI (Notebook GV C5 §2.1–2.6)

| STT | 7 Thành phần Kiến trúc | Thành phần BI tương ứng (C5) | Vai trò trong luồng của đề tài | Công nghệ Production (Đề xuất) | Công nghệ Demo / Cục bộ |
|:---:|:---|:---|:---|:---|:---|
| **1** | **Data sources** | — *(Nguồn dữ liệu)* | Review gửi lên từ sàn TMĐT (luồng streaming) và hai tập lịch sử S1 (`fake-reviews-data`), S2 (`Salminen 2022`) | Hệ thống sự kiện sàn TMĐT; Kho tệp lịch sử | `04_Data/raw/`, `04_Data/processed/*.parquet` |
| **2** | **Ingest** | **1. Thu thập** *(Ingestion)* | Nhận luồng review mới và nạp tăng dần theo lô bằng watermark (`_run_id`, cập nhật watermark sau khi ghi Bronze) | Kafka / Azure Event Hubs (luồng); Azure Data Factory (lô) | Python `src.data.raw` + `src.data.build` |
| **3** | **Store** | **2. Lưu trữ** *(Storage)* | Lưu theo mô hình **Delta Lake Medallion**: Bronze (thô bất biến) $\rightarrow$ Silver (sạch, chuẩn hóa) $\rightarrow$ Gold (Star Schema) | Delta Lake trên Cloud Data Lake | Parquet + JSON Manifest (`HASHES.json`) |
| **4** | **Process** | **3. Xử lý** *(Processing)* | Làm sạch văn bản (`NFC`, khoảng trắng, HTML entity, nháy thẳng), khử trùng MinHash/LSH, kiểm tra **Quality Gate Bronze $\rightarrow$ Silver** (C4 §7.7) | Apache Spark / Databricks | `pandas`, `datasketch`, `src.serve.preprocess`, `src.quality` |
| **5** | **Enrich & AI** | **4. Phân tích** *(Analytics)* | Tính đặc trưng OOF (nhóm, hồi quy, phong cách) và chấm điểm mô hình 2 tầng: Tầng 1 (`AI/Người`, text-only) $\rightarrow$ Tầng 2 (`Thật/Giả`) | Spark ML / PyTorch + MLflow | `scikit-learn`, `PyTorch`, `Transformers` (`src.models`, `src.enrich`) |
| **6** | **Serve** | **5. Trực quan & Cung cấp** | Cung cấp API suy luận thời gian thực (khóa SHA-256), truy vấn OLAP bảng Gold, Dashboard BI (KPI, CLDL, PSI) | FastAPI + Power BI / Superset | FastAPI / Streamlit Web App (`03_SourceCode/demo/`) |
| **7** | **Business users** | — *(Người ra quyết định)* | Tiếp nhận cảnh báo, xử lý hàng đợi kiểm duyệt, theo dõi KPI và kích hoạt huấn luyện lại khi drift | Kiểm duyệt viên, Trưởng T&S, Quản lý SP | Kiểm duyệt viên & Nhóm phát triển (Demo B8) |

---

## 2. Lập luận Chọn Kiến trúc Lưu trữ: Delta Lakehouse vs Lambda & Kappa (§12.2)

### 2.1 Tại sao chọn **Delta Lakehouse (Medallion: Bronze → Silver → Gold)**?
1. **Hợp nhất xử lý Luồng và Lô trên một đường ống code duy nhất:**
   - Bài toán kiểm duyệt review vừa cần **chấm điểm trực tuyến/gần thời gian thực** khi review mới gửi lên sàn (streaming/micro-batch), vừa cần **huấn luyện lại định kỳ theo lô** trên toàn bộ dữ liệu lịch sử kết hợp nhãn hậu kiểm (*delayed labels*).
   - Một bảng Delta phục vụ đồng thời cả đọc/ghi luồng và đọc/ghi lô, bảo đảm tiền xử lý giữa lúc huấn luyện và lúc suy luận (`serve/preprocess.py`) khớp 100%, triệt tiêu nguy cơ *training–serving skew*.
2. **Giao dịch ACID & *Time Travel* quản lý phiên bản dữ liệu (`V0–V3`):**
   - Trong Bước 4 (Đo & cải thiện CLDL) và Bước 5 (Làm giàu), dữ liệu đi qua các phiên bản (`V0: Raw`, `V1: Cleaned`, `V2: Post-Quality-Gate`, `V3: Enriched`).
   - Delta Lake hỗ trợ giao dịch **ACID** (báo cáo BI không bao giờ đọc nhầm dữ liệu đang ghi dở) và cơ chế **Time Travel** (truy vấn lại đúng ảnh chụp dữ liệu ở bất kỳ phiên bản nào bằng `VERSION AS OF`), khớp trực tiếp với nhu cầu đối chiếu Pre vs Post CLDL và tái lập thực nghiệm.
3. **Kiểm soát chặt *Schema Enforcement* & Cổng Chất lượng Bronze $\rightarrow$ Silver (C4 §7.7):**
   - Từ kết quả EDA (Task 12), hai nguồn S1 và S2 có cấu trúc cột lệch nhau (thiếu có cấu trúc ở `vp`, `category_raw`, `review_date`, `product_id`). Cổng chất lượng giữa **Bronze $\rightarrow$ Silver** áp dụng 3 hành động **`warn / drop / fail-quarantine`**: gắn cờ cảnh báo dòng thiếu metadata ở mức `warn`, loại dòng vi phạm nặng ở mức `drop`, và cách ly cả lô nếu tỷ lệ đạt dưới ngưỡng `fail` — đồng thời ghi log vào `fact_dq_check` để hiển thị trên trang BI CLDL (Task 43).

### 2.2 So sánh đối chiếu với Lambda và Kappa

| Tiêu chí | **Delta Lakehouse (Được chọn)** | **Lambda Architecture** | **Kappa Architecture** |
|:---|:---|:---|:---|
| **Số lượng pipeline code** | **1 pipeline thống nhất** cho cả batch & stream | **2 pipeline tách biệt** (Speed layer + Batch layer) | 1 pipeline stream thuần túy |
| **Chi phí bảo trì & rủi ro lệch logic** | **Thấp**, không lo lệch hàm tiền xử lý giữa train và serve | **Rất cao**, dễ lệch ngưỡng/lệch logic làm sạch | Trung bình, xử lý join/lịch sử phức tạp hơn |
| **Quản lý phiên bản & ACID (`V0–V3`)** | **Hỗ trợ gốc** (Transaction log, Time Travel) | Khó đồng bộ phiên bản giữa 2 tầng lưu trữ | Phụ thuộc retention của message broker (Kafka) |
| **Huấn luyện lại toàn bộ lịch sử** | **Thuận tiện** (đọc trực tiếp Parquet/Delta ở Silver/Gold) | Thuận tiện ở Batch layer | **Kém thuận tiện** (phải replay toàn bộ topic stream) |

---

## 3. Thiết kế Lược đồ Hình sao (Gold Layer Star Schema — §12.3)

Sơ đồ quan hệ ER được lưu tại:
- File nguồn draw.io: `06_Results/b2_kien_truc_bi/star_schema.drawio`
- Hình xuất chuẩn: `06_Results/b2_kien_truc_bi/star_schema.png`
- DDL SQL thực thi được: `06_Results/b2_kien_truc_bi/STAR_SCHEMA_DDL.sql`

### 3.1 Khai báo Hạt dữ liệu (*Grain*) và Bảng Fact / Dimension

1. **Bảng Fact chính: `fact_review_moderation`**
   - **Hạt dữ liệu (*Grain*):** **1 review × 1 lần chấm điểm × 1 phiên bản mô hình** (`moderation_id`).
   - **Khóa ngoại (5 chiều):** `review_key`, `product_key`, `model_key`, `time_key`, `data_version_key`.
   - **Độ đo lưu trữ (base counts cộng được):** `p_ai`, `p_fake`, `y_pred_3class`, `y_true_3class` (*NULL cho tới khi có delayed label hậu kiểm*), `action_code`, `is_queued`, `is_flagged_ai`, `is_flagged_fake`, `is_tp_fake`, `is_fp_authentic`, `is_fn_fake`, `is_tn_authentic`, `latency_ms`.
2. **Bảng Fact bổ trợ (Trang BI CLDL): `fact_dq_check`**
   - **Hạt dữ liệu (*Grain*):** **1 quy tắc CLDL (`Q-01..Q-18`) × 1 lô nạp × 1 phiên bản dữ liệu** (`dq_check_id`).
   - **Độ đo:** `n_rows_checked`, `n_violations`, `pass_rate`, `gate_status` (`PASS` / `WARN` / `QUARANTINE`).
3. **5 Bảng Chiều (vượt yêu cầu $\ge 3$ chiều):**
   - `dim_review`: `review_id`, `source` (`S1`/`S2`), `text_sha256` (không lưu raw PII trên kho phân tích công khai), `char_len`, `word_len`, `length_band` (`short`/`medium`/`long`), `rating`, `has_title`, `n_helpful`, `n_photos`.
   - `dim_product`: `product_id` (ASIN hoặc `cluster_dup_id`), `category_raw` (S2), `n_reviews_in_split`, `product_avg_rating`.
   - `dim_model`: `model_version`, `tier1_model`, `tier2_model`, `tau1_threshold`, `tau2_threshold`, `is_champion`, `seed`, `checkpoint_sha256`.
   - `dim_time`: `batch_id`, `batch_date`, `year`, `quarter`, `month`, `week_of_year`.
   - `dim_data_version`: `version_code` (`V0`–`V3`), `delta_commit_version`, `split_name` (`train`/`val`/`test`/`prod`), `dataset_sha256`, `created_at`.

### 3.2 Quy tắc Lưu trữ & Truy vấn OLAP (Notebook GV C5 §4.3 & §9)
- **Partition Pruning & Data Skipping:** Bảng `fact_review_moderation` phân vùng vật lý (*PARTITION BY*) theo `batch_date` (hoặc `time_key`) và sắp xếp theo `model_key` / `product_key`. Khi Dashboard BI lọc theo tuần hoặc phiên bản mô hình mới nhất, công cụ truy vấn bỏ qua các phân vùng cũ (*partition pruning*), giảm mạnh chi phí I/O.
- **Xử lý Độ đo Không cộng được (*Non-additive Metrics* — C5 §4.3 & §9):**
  - Các chỉ số `Macro-F1`, `Recall lớp Giả`, `FPR tố oan`, `Tỷ lệ đưa vào hàng đợi`, `Điểm CLDL lô` là **tỷ lệ (không cộng được)**.
  - **Cấm tuyệt đối** lấy trung bình cộng của tỷ lệ từng ngày hoặc từng ngành hàng (`AVG(recall)`).
  - Bảng Fact lưu các **cờ đếm gốc cộng được** (`is_tp_fake`, `is_fn_fake`, `is_fp_authentic`, `is_tn_authentic`, `is_queued`, `n_violations`, `n_rows_checked`). Khi roll-up OLAP theo tuần/tháng/ngành hàng, luôn tính **tỷ lệ của tổng**:
    $$\text{Recall}_{\text{Giả}} = \frac{\sum \text{is\_tp\_fake}}{\sum \text{is\_tp\_fake} + \sum \text{is\_fn\_fake}}, \quad \text{FPR}_{\text{tố oan}} = \frac{\sum \text{is\_fp\_authentic}}{\sum \text{is\_fp\_authentic} + \sum \text{is\_tn\_authentic}}$$

---

## 4. Hệ thống KPI Giám sát & Yêu cầu Dashboard BI (§12.4)

Danh sách chuẩn 5 KPI được định nghĩa đầy đủ công thức, mục tiêu, tần suất và hành động kích hoạt tại `06_Results/b2_kien_truc_bi/KPI.csv`:
1. **`KPI-01` (`Macro-F1`)**: Độ chính xác cân bằng trên 3 lớp (`Human_Authentic`, `Human_Fake`, `AI_Generated`), mục tiêu theo ngưỡng chấp nhận trong `PRE_REGISTRATION.md` (đo sau mỗi đợt audit nhãn trễ hoặc retrain).
2. **`KPI-02` (`Recall lớp Giả`)**: Tỷ lệ bắt trúng review giả do người viết, mục tiêu $\ge 0{,}80$ (hằng tuần).
3. **`KPI-03` (`Tỷ lệ tố oan - FPR`)**: Tỷ lệ review thật bị gắn nhầm là giả/AI, mục tiêu $\le 15\%$ (hằng tuần).
4. **`KPI-04` (`Tỷ lệ đưa vào hàng đợi`)**: Phần trăm review lọt vùng xám cần kiểm duyệt thủ công, mục tiêu $\le$ năng lực xử lý kiểm duyệt viên (hằng ngày).
5. **`KPI-05` (`Điểm CLDL lô & PSI`)**: Điểm chất lượng lô đầu vào $\ge 0{,}95$ (mỗi lô) và chỉ số lệch phân phối `PSI < 0,25` (mỗi lô / hằng tuần).

**Ràng buộc trực quan hóa cho Task 43 (C5 §2.6 & §9):**
- Dashboard 1 trang có tối đa 9 thành phần (bố cục chữ Z: hàng trên là thẻ KPI kèm so sánh mục tiêu/kỳ trước).
- Không dùng biểu đồ tròn nhiều lát, không dùng biểu đồ 3D và không dùng đồ thị hai trục $y$.
