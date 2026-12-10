# QUY CÁCH VIẾT VÀ GHÉP BÁO CÁO ĐỒ ÁN CUỐI KỲ (DS317 - NHÓM 4)

Tài liệu này khóa thống nhất cấu trúc, quy ước Markdown và tiêu chuẩn trình bày cho 5 thành viên khi viết nháp từng chương vào `01_BaoCao/chuong/` (Task 44, Task 55) để script `03_SourceCode/scripts/92_build_bao_cao_cuoi_ky_docx_pdf.py` ghép tự động thành bản báo cáo hoàn chỉnh (30 đến 50 trang nội dung chính, định dạng DOCX và PDF) đúng 100% quy định ở Mục 4 của `TaiLieu/DS317_Huong_dan_DO_AN_MON_HOC.pdf`.

## 1. Tiêu chuẩn trình bày bắt buộc (Mục 4.4 Hướng dẫn đồ án)

| Yếu tố | Quy định chính thức | Cấu hình tự động trong script `92` |
|---|---|---|
| Khổ giấy và lề | A4 (21,0 x 29,7 cm); lề trái 3,0 cm; lề phải, trên, dưới 2,0 cm | Đã khóa tự động cho mọi Section |
| Phông chữ và cỡ chữ | 100% Times New Roman; nội dung chính cỡ 13 pt; giãn dòng 1,5; căn đều hai bên | Đã khóa ở style `Normal`, tiêu đề, bảng, đầu/chân trang |
| Độ dài nội dung chính | Từ 30 đến 50 trang (không tính bìa, mục lục, danh mục, tài liệu tham khảo và phụ lục) | Mục tiêu 42 đến 46 trang cho 7 chương (`C1` đến `C7`) |
| Đánh số trang | Đánh số trang liên tục | Phần đầu dùng số La Mã (`i, ii, iii...`); từ Chương 1 dùng số Ả Rập (`1, 2, 3...`) |
| Đánh số mục | Đánh số chương và tiểu mục theo cấp (`1.1`, `1.1.1`) | Tự động gắn cấp Heading 1/2/3 để Word sinh Mục lục TOC |
| Bảng và hình | Đánh số theo chương (`Bảng X.Y`, `Hình X.Y`); **bảng ghi tiêu đề phía trên**, **hình ghi tiêu đề phía dưới**; mọi bảng/hình phải được viện dẫn trong văn bản | Script hỗ trợ chuẩn hóa tiêu đề bảng phía trên, hình phía dưới, chống cắt dòng bảng (`cantSplit`) và lặp tiêu đề bảng (`tblHeader`) |
| Công thức toán học | **Đánh số ở lề phải** `(X.Y)`; giải thích đầy đủ mọi ký hiệu ngay sau công thức | Dùng cú pháp `[EQ:(X.Y)] nội dung công thức` để script tự đặt trong bảng 2 cột không viền căn giữa công thức và căn phải số `(X.Y)` |
| Trích dẫn & Tài liệu tham khảo | Tối thiểu 10 tài liệu, trình bày nhất quán theo **chuẩn IEEE** (`[1]`, `[2]`), không sao chép nguyên văn quá một câu ngắn | Đặt tệp `01_BaoCao/chuong/REF_TaiLieuThamKhao.md` |
| Định dạng nộp | Nộp cả **DOCX** và **PDF** | Script tự xuất DOCX và chuyển PDF qua Word COM (tự cập nhật TOC & số trang) |

## 2. Quy ước đặt tên tệp trong `01_BaoCao/chuong/`

Mỗi thành viên viết chương được phân công vào đúng tên tệp dưới đây để script ghép theo đúng thứ tự:

1. `01_BaoCao/chuong/C1_TongQuan.md` (Kiệt + Lâm, khoảng 4 trang)
2. `01_BaoCao/chuong/C2_CoSoLyThuyet_CongTrinhLienQuan.md` (Kiệt tổng hợp + phần phương pháp mỗi người, khoảng 8 trang)
3. `01_BaoCao/chuong/C3_DuLieu.md` (Lên, khoảng 8 trang)
4. `01_BaoCao/chuong/C4_PhuongPhapDeXuat.md` (Lâm, Khánh, Hải, Lên, Kiệt, khoảng 8 trang)
5. `01_BaoCao/chuong/C5_KetQuaThucNghiem_BanLuan.md` (Lâm tổng hợp + phân tích mỗi người, khoảng 10 trang)
6. `01_BaoCao/chuong/C6_UngDung_TrienKhai.md` (Lâm + Khánh, khoảng 5 trang)
7. `01_BaoCao/chuong/C7_KetLuan_HuongPhatTrien.md` (Kiệt, khoảng 2 trang)
8. `01_BaoCao/chuong/REF_TaiLieuThamKhao.md` (Tài liệu tham khảo chuẩn IEEE, tối thiểu 10 mục)
9. `01_BaoCao/chuong/APP_PhuLuc.md` (Phụ lục: cài đặt & chạy, cấu trúc mã nguồn, nhật ký thực nghiệm, nhật ký thay đổi so với Thuyết minh, khai báo công cụ AI)

## 3. Quy ước văn phong học thuật (bắt buộc cho cả 5 thành viên)

- Viết bằng **ngôi thứ ba** mạch lạc (*"nhóm thực hiện"*, *"nghiên cứu"*, *"hệ thống"*), tránh văn phong gạch đầu dòng rời rạc kiểu AI.
- **Không dùng dấu gạch nối dài** (`—`, `–`); dùng dấu phẩy, dấu chấm phẩy, dấu hai chấm, dấu gạch ngang ngắn (`-`) hoặc chữ *"đến"*.
- Hạn chế in đậm bừa bãi giữa câu văn và không viết kiểu chú thích tiếng Anh trong ngoặc thừa thãi; với thuật ngữ chuyên ngành chỉ giải thích lần đầu nếu thật cần thiết.
- Không đưa thẳng khối công thức hay tên biến mã nguồn thô vào giữa câu văn xuôi; công thức quan trọng tách riêng thành dòng với cú pháp `[EQ:(X.Y)] ...`.
- **Tuyệt đối không gõ tay số liệu khác với `06_Results/so_lieu_chot.json`** và `06_Results/nhat_ky_thuc_nghiem.csv`. Mọi hình vẽ lưu tại `01_BaoCao/hinh/` hoặc trỏ trực tiếp tới ảnh trong `06_Results/`.

## 4. Cú pháp Markdown hỗ trợ bởi script dựng báo cáo

- Tiêu đề chương: `# CHƯƠNG 1. TỔNG QUAN` (tự động ngắt trang trước mỗi chương mới, căn giữa, Heading 1, 16 pt in đậm).
- Tiêu đề mục cấp 2: `## 1.1. Bối cảnh doanh nghiệp` (Heading 2, 14 pt in đậm).
- Tiêu đề mục cấp 3: `### 1.1.1. Hiện trạng kiểm duyệt` (Heading 3, 13 pt in đậm nghiêng).
- Tiêu đề bảng (đặt ngay phía trên bảng Markdown): `*Bảng 1.1. Mô tả ngắn gọn bảng số liệu*` (căn giữa, in nghiêng, gắn `keep_with_next`).
- Hình ảnh (tiêu đề tự động đặt phía dưới hình): `![Mô tả hình minh họa](../../06_Results/duong_dan_anh.png)` với tiền tố `Hình X.Y.` ghi ngay trong mô tả hoặc để script tự gắn.
- Công thức đánh số lề phải: `[EQ:(4.1)] Macro-F1 = (1/K) * sum_{k=1..K} F1_k`.

## 5. Khung nội dung, bảng và hình vẽ chuẩn cho 7 chương (mục tiêu 40 đến 46 trang)

> Nguyên tắc kiểm soát độ dài: Mỗi tiểu mục chính chỉ giữ **1 hình đắt giá nhất** trong thân bài (tổng 14 đến 17 hình chính cho cả báo cáo); các biểu đồ phụ (ma trận nhầm lẫn nhánh con, EDA chi tiết Deception) đưa vào **Phụ lục F** để bảo đảm tổng nội dung chính nằm gọn trong giới hạn 30 đến 50 trang.

### Chương 1. Tổng quan (`C1_TongQuan.md` | Kiệt + Lâm | ~4 trang)
- **Tiểu mục:** `1.1.` Bối cảnh doanh nghiệp và chi phí làm sai; `1.2.` Mục tiêu đề tài và hệ thống KPI; `1.3.` Phát biểu bài toán 5 thành phần (Cho trước, Cần tìm, Đầu vào, Đầu ra, Ràng buộc) kèm hàm phân cấp hai tầng và vùng xám `delta = 0,05`; `1.4.` Phạm vi, giới hạn, đóng góp chính và bố cục báo cáo.
- **Bảng:** *Bảng 1.1.* Hệ thống chỉ số KPI và ngưỡng chấp nhận (`06_Results/b2_kien_truc_bi/KPI.csv`).
- **Hình chính (1 hình):** *Hình 1.1.* Hàm phân loại phân cấp hai tầng và miền quyết định (`08_QuanLyNhom/ThuyetMinh/hinh_ham_f_x_2_tang.png`).

### Chương 2. Cơ sở lý thuyết và công trình liên quan (`C2_CoSoLyThuyet_CongTrinhLienQuan.md` | Kiệt tổng hợp | ~8 trang | Task 44)
- **Tiểu mục:** `2.1.` Khái niệm nền tảng (đánh giá giả, văn bản AI, phân cấp hai tầng, CLDL 6 khía cạnh, PSI); `2.2.` **Phân loại phương thức học** (Supervised, Unsupervised, Transfer Learning/PEFT) và nguyên lý, ưu/nhược điểm, độ phức tạp của từng thuật toán theo khung 5 tiêu chí; `2.3.` **Hệ thống độ đo đánh giá** (tên, công dụng, công thức toán học đánh số lề phải `[EQ:(2.x)]` cho Macro-F1, Recall lớp giả, FPR tố oan, MCC, PR-AUC, ECE, PSI); `2.4.` Lý thuyết làm giàu dữ liệu (ngang/dọc, 4 ngữ cảnh `D0-D3`, 4 cổng `G1-G4`) và cơ chế nâng cao Hướng 2 (`rsLoRA`, nhánh trộn có cổng tâm lý ngôn ngữ, hàm mất mát bất đối xứng); `2.5.` Khảo sát công trình liên quan (tối thiểu 7 công trình: Ott 2011/2013, Li 2014, Salminen 2022, Mohawesh 2021/2024, Geetha 2025, Miah 2025, Chen 2026) và 7 khoảng trống đề tài giải quyết.
- **Bảng:** *Bảng 2.1.* Phân loại phương thức học của các thuật toán áp dụng; *Bảng 2.2.* So sánh khung 5 tiêu chí các thuật toán máy học và gom cụm; *Bảng 2.3.* Tổng hợp hệ thống độ đo đánh giá; *Bảng 2.4.* Đối chiếu 7 công trình liên quan và điểm khác biệt của đề tài.

### Chương 3. Dữ liệu (`C3_DuLieu.md` | Lên | ~8 trang)
- **Tiểu mục:** `3.1.` Nguồn gốc, giấy phép và quy mô 3 bộ dữ liệu thô (`OpSpam v1.4`, `Deception`, `Fake Reviews`); `3.2.` Từ điển dữ liệu và vai trò cột (cột khóa chống rò rỉ); `3.3.` Đánh giá CLDL 6 khía cạnh ở mức hạt, theo lô giả lập, cải thiện trước/sau và AccTEMPO; `3.4.` Kế hoạch tiền xử lý (*Phát hiện - Hành động - Lý do*), kiểm toán `s_leak` và chia tập khóa `12/4/4` khách sạn; `3.5.` Phân tích khám phá dữ liệu (EDA) kèm nhận định nghiệp vụ.
- **Bảng:** *Bảng 3.1.* Tổng hợp 3 nguồn dữ liệu thô; *Bảng 3.2.* Từ điển dữ liệu; *Bảng 3.3.* Kế hoạch tiền xử lý và kết quả `s_leak`; *Bảng 3.4.* Điểm CLDL 6 khía cạnh trước/sau cải thiện.
- **Hình chính (5 hình):** `eda_01_label_distribution.png`, `eda_03_length_sources.png`, `eda_05_ott_signals.png`, `truoc_sau_cai_thien.png`, `acctempo_mat_phang_chan_doan.png` (từ `06_Results/b3_eda/v1_opspam/` và `b4_cldl/v1_opspam/`).

### Chương 4. Phương pháp đề xuất (`C4_PhuongPhapDeXuat.md` | Lâm, Khánh, Hải, Lên, Kiệt | ~8 trang)
- **Tiểu mục:** `4.1.` Kiến trúc phân cấp hai tầng thuần văn bản và cơ chế ngưỡng/vùng xám; `4.2.` Khai phá không nhãn (gom cụm, ngoại lai 4 góc) và Làm giàu Bước 5 (`D0-D3`); `4.3.` Thiết kế mô hình Tầng 1 và Tầng 2 (tinh chỉnh siêu tham số); `4.4.` Nghiên cứu Nâng cao: đóng Hướng 1 có bằng chứng (`G1-G4`) và kích hoạt Hướng 2 (`M1`, `M2`, `M2_cal` trên `Qwen2.5-3B`); `4.5.` Kịch bản thực nghiệm, đăng ký trước `PRE_REGISTRATION.md` (`SYS-01` đến `SYS-05`), seed `317` & 5 seed ổn định `2026-2030`, quy tắc mở `test` 1 lần.
- **Bảng:** *Bảng 4.1.* Siêu tham số tinh chỉnh các mô hình Tầng 1 và Tầng 2; *Bảng 4.2.* Danh sách 5 hệ thống đăng ký trước (`SYS-01` đến `SYS-05`).
- **Hình chính (2 hình):** `06_Results/b5_phan_tich_lam_giau/v1_opspam/tang2/pca_2d.png`, `06_Results/b6_mo_hinh/id35_outputs/t35_diagnostics.png`.

### Chương 5. Kết quả thực nghiệm và bàn luận (`C5_KetQuaThucNghiem_BanLuan.md` | Lâm tổng hợp + cả nhóm | ~10 trang)
- **Tiểu mục:** `5.1.` Kết quả trên tập thẩm định `val` và độ ổn định 5 seed (Tầng 1, Tầng 2 ML/DL và Transformer/LLM); `5.2.` Kết quả Bước 5 (`D0-D3` trên 6 cụm pipeline), Ablation Hướng 2 (`M0-M2`) và phân tích cơ chế "vì sao" (Task 49); `5.3.` Kết quả kiểm thử chính thức 1 lần duy nhất trên tập `test` (`so_lieu_chot.json`, Primary `SYS-05 = 0,92651`, `FPR = 5,06%`, `Recall_Gia = 93,75%`, `ECE = 0,0046`), kiểm định bootstrap ghép cặp và đối chiếu `KPI-01` đến `KPI-04`; `5.4.` Phân tích lỗi (50 mẫu sai mỗi nhóm) và giải thích mô hình (TreeSHAP, Integrated Gradients, Permutation Importance); `5.5.` Quy đổi giá trị nghiệp vụ (10.000 đánh giá, 3 kịch bản tỷ lệ giả, độ nhạy `C_FP:C_FN`, `SYS-05 = 9.529,5 CU < 10.000 CU`).
- **Bảng:** *Bảng 5.1.* So sánh mô hình T1/T2 trên `val` (mean +/- std 5 seed); *Bảng 5.2.* Kết quả `D0-D3` 6 cụm pipeline và Ablation Hướng 2; *Bảng 5.3.* Kết quả `TEST` chính thức `SYS-01` đến `SYS-05` và đối chiếu KPI; *Bảng 5.4.* Quy đổi chi phí nghiệp vụ và độ nhạy `C_FP:C_FN`.
- **Hình chính (6 hình):**
  - `06_Results/b6_mo_hinh/id41_outputs/t41_t1_5seed_stability.png`
  - `06_Results/b6_mo_hinh/id40_outputs/t40_v1_5seed_stability.png`
  - `06_Results/b5_phan_tich_lam_giau/raw_vs_enriched/t37_v1_clusters_head_to_head.png`
  - `06_Results/h1_nang_cao/phan_tich_vi_sao/t49_huong2_gate_and_slices.png`
  - `06_Results/b7_danh_gia/id51_outputs/t51_final_test_summary.png`
  - `06_Results/b7_danh_gia/id47_outputs/t47_business_value_cost_analysis.png`
  *(Các hình giải thích chi tiết `t45_llm_explainability_ig_perm.png`, `t45_lgbm_treeshap_summary.png`, `t40_1_huong2_ablation_m0_m1_m2.png` đặt ở mục `5.4` hoặc Phụ lục F tùy cân đối số trang.)*

### Chương 6. Ứng dụng và triển khai (`C6_UngDung_TrienKhai.md` | Lâm + Khánh | ~5 trang)
- **Tiểu mục:** `6.1.` Chương trình Demo Streamlit (`A1-A9`, 6 trang chức năng, đối chiếu SHA-256 và `54/54` số liệu `so_lieu_chot.json`, thời gian dưới 3 phút); `6.2.` Kiến trúc dữ liệu lớn 7 thành phần (Delta Lake Medallion) và lược đồ hình sao BI; `6.3.` Kế hoạch giám sát PSI, 6 chế độ lỗi và 3 cơ chế huấn luyện lại; `6.4.` Rủi ro vận hành, thiên lệch lĩnh vực/cực tính và quyền riêng tư.
- **Bảng:** *Bảng 6.1.* Bảng công nghệ kiến trúc 7 thành phần; *Bảng 6.2.* Kế hoạch giám sát và 6 chế độ lỗi + biện pháp khắc phục.
- **Hình chính (3 hình):** `06_Results/b2_kien_truc_bi/kien_truc_7_thanh_phan.png`, `06_Results/b2_kien_truc_bi/star_schema.png`, `06_Results/b8_giam_sat/t46_psi_batches_and_hotels.png` *(kèm ảnh chụp giao diện Demo lưu tại `01_BaoCao/hinh/`)*.

### Chương 7. Kết luận và hướng phát triển (`C7_KetLuan_HuongPhatTrien.md` | Kiệt | ~2 trang)
- **Tiểu mục:** `7.1.` Tóm tắt kết quả đạt được đối chiếu mục tiêu/KPI; `7.2.` Hạn chế còn tồn tại; `7.3.` Hướng phát triển tiếp theo.

### Phần cuối (`REF_TaiLieuThamKhao.md` & `APP_PhuLuc.md`)
- **Tài liệu tham khảo:** Tối thiểu 10 tài liệu trình bày chuẩn IEEE.
- **Phụ lục A-F:** (A) Hướng dẫn cài đặt, chạy máy sạch và Biên bản tái lập Task 56 (`168/168` test PASS); (B) Cấu trúc cây mã nguồn; (C) Nhật ký thực nghiệm; (D) Nhật ký thay đổi so với Thuyết minh; (E) Khai báo công cụ AI; (F) Biểu đồ bổ sung (EDA Deception, ma trận nhầm lẫn nhánh con, TreeSHAP/IG chi tiết).
