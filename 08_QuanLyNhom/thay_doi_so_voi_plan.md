# Thay đổi so với plan do đổi nguồn S1 (Task 2)

- Người ghi: Lên. Ngày: 03/12/2026.
- **Nguyên nhân:** task 2 đề xuất thay S1. Plan mục 3.1 dùng Kaggle `amazon_reviews.txt` (khoảng 21.000 dòng, có VP và category). Nhóm đổi sang bộ của He, Hollenbeck, Proserpio et al. (giấy phép MIT), vì S1 cũ không có giấy phép và nhãn tương quan mạnh với VP (AUC 0,783). Chi tiết ở `04_Data/raw/NGUON.md` và dòng đầu của `nhat_ky_thay_doi.md`.
- **Trạng thái:** đề xuất đổi S1 vẫn **chờ Kiệt và cô duyệt**. Nếu không được duyệt thì các mục dưới đây không áp dụng.
- **Mục đích file:** gom vào một chỗ các mục plan và các task bị ảnh hưởng, để từng người biết phải đổi gì trong phần việc của mình. Quyết định thay thế ở từng mục vẫn do người phụ trách đề xuất và Kiệt duyệt.
- **Nguồn số:** các số liệu đến từ task 10 (PR #6), task 11 (PR #7) và task 12 (nhánh `feature/task-12-eda`). Các nhánh này chưa merge vào `main`, nên số có thể đổi nếu PR phải sửa.

## 1. Dữ liệu S1 thay đổi thế nào

| | Plan (S1 cũ) | Thực tế (S1 mới, sau task 10) |
|---|---|---|
| Quy mô | ~21.000 dòng, gần cân bằng Thật/Giả | 48.965 dòng: 35.914 Giả / 13.051 Thật (Thật/Giả ≈ 0,36) |
| Nhãn | Có sẵn từng review, nguồn gốc không rõ | Dựng ở **mức sản phẩm**: sản phẩm có chiến dịch thuê review và review đăng từ ngày bắt đầu chiến dịch là Giả; sản phẩm không có chiến dịch là Thật; cả hai lớp chỉ lấy review 5 sao |
| VP (verified purchase) | Có | **Không có** |
| Category | Có | **Không có** |
| Ngày đăng | Plan ghi "không có" | **Có ở 100% dòng** (2019–2020) |
| Cột mới | — | `review_date`, `n_helpful`, `n_photos` |
| Sản phẩm | Không rõ | 2.701 sản phẩm, **mỗi sản phẩm chỉ một nhãn**, lớn nhất 526 dòng |

## 2. Các mục plan bị ảnh hưởng

| # | Mục plan / task | Plan ghi | Thực tế với S1 mới | Cần làm | Người phụ trách |
|---|---|---|---|---|---|
| 1 | 3.1, 3.3 (lược đồ); task 10 | Lược đồ có `vp`, `category_raw` cho S1 | S1 không có hai cột này; có thêm `review_date`, `n_helpful`, `n_photos` | Đã làm ở task 10 | Lên (xong, PR #6) |
| 2 | 2.1 (baseline hiện trạng), 6.1 bước 5, 10.4, **task 14, 47** | Quy tắc "VP = N thì Giả" | Không chạy được vì không có VP | Chọn quy tắc hiện trạng khác, ghi lý do, Kiệt duyệt | **Khánh** (task 14) |
| 3 | 2.2–2.3 (đầu vào Tầng 2 `m = (r, v, h, p)`), **task 14** bản (b), các task Tầng 2 | Tầng 2 dùng rating, VP, tiêu đề, sản phẩm | Không có VP. Rating của S1 luôn là 5 nên không mang thông tin. Cờ "thiếu `product_title`" lộ nhãn qua sản phẩm (Thật thiếu 27,2%, Giả 14,1%). Ngày đăng gắn với nhãn (AUC 0,70) | Bản "văn bản + metadata" của Tầng 2 dùng `review_title`, `n_helpful`, `n_photos`; không dùng VP, rating, ngày thô, cờ thiếu `product_title` | **Khánh, Hải** |
| 4 | 3.1 "Tầng 2 luôn báo cáo hai bản"; mục 4 "tách phần đóng góp của VP" | Đo đóng góp của VP | Không còn VP để đo | Vẫn báo hai bản (chỉ văn bản; văn bản + metadata ở dòng 3), đổi "đóng góp của VP" thành "đóng góp của metadata" | Khánh, Hải |
| 5 | 3.4 bước 5 (s_leak); task 10 | Đặc trưng "thiếu VP" là lối tắt chính (AUC 1,0) | "Thiếu VP" là hằng số (cả hai nguồn đều trống). Lối tắt nguồn mới: thiếu tiêu đề, thiếu helpful/photos, quý đăng (AUC 0,97–1,0) | Đã làm ở task 10 | Lên (xong, PR #6) |
| 6 | 3.5 (chia tập); task 11 | Không có trục thời gian; `StratifiedGroupKFold` | S1 có ngày nhưng không chia theo thời gian được (S2 không có ngày; ngày gắn với luật nhãn). Sản phẩm thuần một nhãn nên SGKF lệch tầng (PSI 0,127) | Đã đổi sang chia greedy theo nhóm | Lên (xong, PR #7) |
| 7 | 3.7 (EDA hình 4); task 12 | "VP × nhãn" | VP trống toàn bộ | Đổi thành "tỷ lệ thiếu theo nguồn"; thêm hình ngày đăng × nhãn | Lên (xong ở máy, chưa push) |
| 8 | Mục 7.2–7.4 (CLDL 6 khía cạnh), **task 21** | Completeness "VP bắt buộc với S1"; Validity "VP ∈ {Y, N}"; phiên bản V2 "xử lý VP"; cải thiện 1 "điền khuyết VP"; điểm nhấn "probe thiếu VP AUC = 1" | Không còn VP | Thay ví dụ VP bằng các cột chỉ một nguồn có (tiêu đề, helpful/photos, category) cho Completeness và s_leak. Thay "điền khuyết VP" bằng điền khuyết `review_title`, `product_title` (có kiểm rò nhãn qua sản phẩm). Chuẩn hoá định dạng (dòng 13) là một cách cải thiện | **Lên** (task 21) |
| 9 | Mục 9.2 (làm giàu), **task 36, 49** | Ví dụ ô "Giả có VP = Y"; dự đoán "Δ recall lớp Giả ở ô VP = Y" | Không còn ô VP | Đổi ví dụ ô sang độ dài × quý đăng, hoặc theo `n_photos` | **Kiệt** |
| 10 | Hướng 2, **task 34** | "Hàm mất mát có tiên nghiệm theo ô VP × rating" | Không có VP; rating của S1 luôn là 5 | Chọn ô khác để đặt tiên nghiệm (ví dụ độ dài, `n_photos`) | **Hải** |
| 11 | 10.4 (phân tích lỗi), **task 44, 45, 49** | Tách lỗi theo ô VP × rating, theo category | Ô này không tồn tại ở S1 | Tách theo độ dài, quý đăng, `n_photos`, sản phẩm (Macro-F1 trung bình theo sản phẩm) | Cả nhóm; Kiệt (44, 49) |
| 12 | Mục 10 (độ đo), **task 13, 14** | S1 cũ gần cân bằng | Thật/Giả ≈ 0,36: đoán toàn Giả đã đạt Accuracy 73,3% | Tầng 2 báo Macro-F1, Balanced Accuracy, FPR tố oan; không dùng Accuracy làm độ đo chính | **Lâm** (harness), Khánh |
| 13 | Mục 10, **task 13** (bootstrap) | Bootstrap theo sản phẩm | Sản phẩm thuần một nhãn; top 1% sản phẩm chiếm 16% review S1 | Bootstrap theo `group_id` (đã có trong split). Đặc trưng theo sản phẩm (target encoding, số review của sản phẩm) chỉ tính trên OOF | **Lâm**; mọi người làm đặc trưng |
| 14 | Mục 4 (Tầng 1 cấm VP, category, nguồn); task 13, 35 | Chưa cấm rating | Luật nhãn S1 chỉ lấy 5 sao, nên rating < 5 đồng nghĩa với S2 | **Cấm thêm rating ở Tầng 1.** Ghi giới hạn: hệ thống chưa được kiểm trên review dưới 5 sao của người thật | **Lâm** |
| 15 | `serve/preprocess.py` (mục 4), task 13, 42 | Không nêu | Trong S1, hai khoảng trắng liền: Thật 88% vs Giả 56%; nháy cong chỉ S1 có | Gộp khoảng trắng, đổi nháy cong thành nháy thẳng, áp dụng như nhau cho train, đánh giá, demo (gộp với dòng 2 của mục 3) | **Lâm** (preprocess dùng chung) |
| 16 | 11.1–11.2 (giám sát, chế độ lỗi), **Bước 8** | PSI "tỷ lệ VP"; KPI tố oan "xem lại ô VP = N"; rủi ro 1 "dữ liệu không có ngày" | Không có VP; S1 có ngày | Bỏ VP khỏi danh sách PSI. Rủi ro 1 sửa thành "S1 có ngày nhưng ngày gắn với luật nhãn" | **Khánh** |
| 17 | 11.3 (demo A1), **task 42, 52** | Ô nhập "văn bản, rating, VP, tiêu đề, sản phẩm" | Mô hình không dùng VP và rating | Bỏ ô VP hoặc ghi rõ là không dùng; rating chỉ để hiển thị | **Lâm** |
| 18 | Mục 18 (rủi ro) | "Nhãn S1 phụ thuộc VP" | Đã xử lý bằng cách đổi nguồn | Đổi thành "Nhãn S1 dựng ở mức sản phẩm, nhãn nhiễu" (NGUON.md rủi ro 1) | Kiệt (cập nhật plan) |
| 19 | 7.3 (pha AccTEMPO); task 21 | P1 văn bản → P2 + rating → P3 + VP → P4 + sản phẩm | Rating của S1 luôn là 5, không có VP: P2, P3 không thêm thông tin | Dùng phương án thay thế của plan: tiền tố văn bản 25/50/75/100% trên Tầng 1 | Lên (xong, task 21) |
| 20 | 7.3 (điểm nhấn s_leak); task 21 | s_leak thô = 0 (probe "thiếu VP" AUC 1), sau định tuyến ≈ 0,5 | Đo được s_leak thô = 0,146 (probe chỉ báo thiếu metadata, AUC 0,85 vì S2 còn lớp Người); sau định tuyến = 0,5. Confident learning nghi sai 35,4% lớp Thật của S1 | Báo đúng số đo; Tầng 2 nên thêm phân tích độ nhạy khi bỏ dòng nghi sai nhãn (`b4_cldl/nghi_sai_nhan_cleanlab.csv`) | Lên (xong); Khánh, Hải (Tầng 2) |

## 3. Không do đổi dữ liệu (để khỏi nhầm)

Các điểm dưới đây đến từ S2 hoặc đã có sẵn trong plan, nên không phải thay đổi so với plan:
- **Dấu câu cuối:** AI 35% vs OR 90%, nhiều khả năng do GPT-2 bị cắt giữa câu (plan mục 1, dòng 5). Tầng 1 nên báo thêm một bản bỏ dấu câu cuối (Lâm).
- **Xuống dòng và HTML entity chỉ có ở S2:** chuẩn hoá trong `serve/preprocess.py`.
- **Category của S2:** chỉ mã hoá nguồn, đã cấm ở Tầng 1 theo plan.

## 4. Tóm tắt theo người

| Người | Việc cần đổi |
|---|---|
| Khánh | Task 14: thay baseline "VP = N" (task 47 của Lâm so với baseline này); bản metadata của Tầng 2 theo dòng 3. Bước 8: bỏ VP khỏi giám sát (dòng 16) |
| Hải | Bản metadata của Tầng 2 theo dòng 3; task 34: đổi ô tiên nghiệm (dòng 10) |
| Lâm | Harness: độ đo cho dữ liệu lệch lớp, bootstrap theo `group_id`; Tầng 1: cấm rating, thêm bản bỏ dấu câu cuối; preprocess dùng chung; demo A1; task 47 so với baseline hiện trạng mới (dòng 2, 12–15, 17) |
| Kiệt | Duyệt đổi S1 và các thay thế trên; task 36, 44, 49: đổi ví dụ ô VP; cập nhật plan mục 18 (dòng 9, 11, 18) |
| Lên | Task 21: thay các ví dụ VP trong CLDL (dòng 8). Task 10, 11, 12 đã điều chỉnh xong |
