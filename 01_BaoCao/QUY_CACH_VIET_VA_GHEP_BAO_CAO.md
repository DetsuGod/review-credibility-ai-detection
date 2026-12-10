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
