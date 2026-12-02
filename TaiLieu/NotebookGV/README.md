# Notebook tham khảo của giảng viên

Đây là 6 notebook của giảng viên môn DS317, mỗi notebook ứng với một chương. Bản gốc nằm ở `ds317/notebook-thamkhao/`. Thư mục này là tài liệu **nội bộ**, không nộp.

Notebook nào cũng có cùng bố cục: lý thuyết cô đọng (§2), tính tay (§3), cài đặt từ đầu (§4), đối chiếu thư viện (§5), thí nghiệm (§6), case doanh nghiệp giả lập DS317-Mart/Telecom (§7), diễn giải kinh doanh (§8), lỗi thường gặp (§9) và bài tập (§10).

## Mức liên quan tới đồ án

| Notebook | Chủ đề | Liên quan | Ai đọc chính | Dùng cho |
|---|---|---|---|---|
| `DS317_C4_do_luong_giam_sat_chat_luong_du_lieu.ipynb` | Đo lường và giám sát CLDL, AccTEMPO | **Rất cao** | Lên (Khánh đọc §7.4–7.7) | Bước 4 (plan mục 7), BI CLDL, cổng chất lượng |
| `DS317_C7_he_thong_phan_loai_van_dung_do_an.ipynb` | Hệ thống phân loại: từ đặc tả đến giám sát | **Rất cao** (bài toán của nhóm là phân loại) | Cả nhóm; Lâm (harness), Khánh (giám sát) | Chia tập, rò rỉ, harness, ngưỡng, ổn định, phân tích lỗi, demo, giám sát (plan mục 3.5, 10, 11) |
| `DS317_C8_gom_nhom_va_ngoai_lai_van_dung_do_an.ipynb` | Gom nhóm và ngoại lai | **Cao** | Lên, Kiệt | Gom cụm/ngoại lai Bước 5 (plan mục 8.1), E_Nhóm (8.2) |
| `DS317_C5_cac_thanh_phan_chinh_cua_bi.ipynb` | 5 thành phần BI | **Cao** | Khánh | Bước 2: kiến trúc, star schema, KPI, dashboard (plan mục 12) |
| `DS317_C10_hoi_quy_chuoi_thoi_gian_van_dung_do_an.ipynb` | Hồi quy và chuỗi thời gian | Thấp | Khánh, Lâm (chỉ vài mục) | Chỉ dùng PSI (§3.10, §6.8), phân tích lỗi (§7.7), bảng kiểm đồ án (§7.13) |
| `DS317_C9_luat_ket_hop_van_dung_do_an.ipynb` | Luật kết hợp | Không dùng trực tiếp | — | Plan không có luật kết hợp; chỉ tham khảo cấu trúc case và §8 |

## Task nào đọc mục nào

Mỗi task trong `KeHoach/CHI_TIET_CONG_VIEC_THEO_ID.md` có dòng **Notebook GV** ghi đúng các mục cần đọc. Tóm tắt:

| Việc | Task | Mục notebook |
|---|---|---|
| Dựng dữ liệu, audit lối tắt `s_leak` | 10 | C4 §4.2, §5.4; C5 §4.2; C7 §7.3 |
| Chia tập, chống rò rỉ, PSI giữa các split | 11 | C7 §2.3, §6.4, §4.5 |
| EDA và chọn biểu đồ | 12 | C5 §2.6, §3.6, §9 |
| Harness độ đo, bootstrap theo nhóm | 13 | C7 §4.1–4.4, §4.7, §5.1–5.3 |
| Baseline, chọn độ đo, ngưỡng chấp nhận | 14, 18 | C7 §2.5–2.7, §3.8, §6.1, §7.6 |
| CLDL 6 khía cạnh, AccTEMPO, cải thiện | 21 | C4 §2.2–2.6, §4.1–4.4, §7.3–7.9, §9 |
| Kiến trúc dữ liệu lớn, BI, KPI | 27, 43 | C5 §2.1–2.6, §4.3, §7.2–7.6; C4 §7.4–7.7 |
| Gom cụm và ngoại lai, E_Nhóm | 29, 30 | C8 §2.4–2.8, §3.16, §4.13, §6.4–6.5, §7.3–7.8 |
| Tinh chỉnh, chọn τ theo chi phí | 32, 33, 35 | C7 §3.9, §3.11, §4.3, §6.2, §6.3, §7.7 |
| Chạy 5 seed, so 2 cấu hình | 37–41 | C7 §2.7, §4.7, §7.9 |
| Phân tích lỗi, giải thích | 45 | C7 §7.10, §4.7, §5.6; C10 §7.7 |
| Giám sát, chế độ lỗi, huấn luyện lại | 46 | C7 §2.9, §4.5, §6.7, §7.14–7.15; C4 §2.6, §4.4; C8 §7.10 |
| Giá trị nghiệp vụ | 47 | C7 §3.11, §4.3, §7.8; C4 §8.2 |
| Demo (nhãn, xác suất, lý do, thanh trượt ngưỡng) | 42, 48, 52 | C7 §7.13; C8 §7.9; C4 §7.4–7.7 |
| Báo cáo, slide, hỏi đáp | 55, 57, 60 | §8 mọi notebook; C7 §2.12; C10 §7.13 |

## Những điểm phải theo (rút từ §9 "Lỗi thường gặp")

1. **Công thức CLDL theo C4.** Phải khai báo quy ước tính: hợp lệ tính trên giá trị có mặt hay trên toàn bộ ô, tính gộp hay trung bình mức hạt. Uniqueness = số mã khác nhau / số bản ghi. MCC và κ phải chuẩn hoá `(x+1)/2` trước khi nhân vào S_perf. Trong AccTEMPO, M3 dùng trung bình nhân, M2 và M1 dùng trung bình cộng. Mặt phẳng chẩn đoán có trục x = S_san+, trục y = S_perf. Giá trị `s_leak` tốt nhất là **0,5**, không phải 1.
2. **Không có hành động thì không tính.** Mỗi cảnh báo phải gắn hành động và người chịu trách nhiệm. Mỗi lần cải thiện phải đo lại bằng **cùng** bộ độ đo.
3. **Rò rỉ.** Chỉ fit scaler, encoder và SMOTE trên train. Không dùng giá trị chưa biết tại thời điểm dự đoán. C7 §6.4 liệt kê 4 kiểu rò rỉ cần kiểm.
4. **Độ đo phân loại.** Dữ liệu mất cân bằng thì báo PR-AUC hoặc Macro-F1, không chỉ Accuracy hay ROC-AUC. Mô hình ngoại lai thì báo Precision@k tại đúng năng lực kiểm duyệt.
5. **Gom cụm.** Chuẩn hoá trước K-means, DBSCAN và LOF. Chọn k theo nhiều chỉ số cộng thêm độ ổn định và khả năng hành động. Silhouette không tính điểm nhiễu. Chấm dữ liệu mới thì dùng `novelty=True`. Huấn luyện lại thì giữ tên cụm bằng thuật toán Hungarian.
6. **Giám sát.** Kết luận PSI theo 2 mốc 0,1 và 0,25, và phải đối chiếu thêm độ chính xác. PSI cao chưa chắc phải huấn luyện lại ngay (C10 §9). Phải có quy trình quay lui.
7. **BI.** Tỷ lệ thì lấy tỷ lệ của tổng, không lấy trung bình các tỷ lệ. Dashboard có tối đa 9 thành phần, con số nào cũng có ngữ cảnh (mục tiêu, kỳ trước). Không dùng biểu đồ tròn nhiều lát, biểu đồ 3D hay hai trục y.
8. **Bảo vệ.** Chuẩn bị trả lời 4 câu hỏi trong C7 §2.12: *Vì sao chọn phương pháp này? Vì sao chọn độ đo này? Kết quả có đáng tin không? Doanh nghiệp được lợi gì?*

## Quy tắc dùng

- Đọc mục được giao **trước** khi làm task.
- Tái dùng hàm từ notebook GV thì chép vào `03_SourceCode/src/` (notebook của nhóm chỉ gọi `src`), ghi nguồn trong docstring (ví dụ `Nguồn: notebook GV C4 §4.3`), và kiểm lại kết quả bằng ví dụ tính tay ở §3 của notebook đó.
- Không chép số liệu hay hình của case giả lập (DS317-Mart, DS317-Telecom) vào báo cáo. Chỉ học cách làm.
- Báo cáo trích công thức thì ghi nguồn là slide chương tương ứng, như notebook đã ghi.
