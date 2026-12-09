# [Task 54 — Bàn giao cho Task 53] Kết quả Bước 5 (`D0–D3`) & Văn bản diễn giải nghiệp vụ cho Trang Làm giàu trên Demo

- **Người bàn giao:** Kiệt (Task `54`, tổng hợp từ Task `37`, `40.1`, `49` & `50` — chỉ dùng số `val/OOF`, tuyệt đối không mở `test.parquet`).
- **Người nhận:** Lên (để nạp trực tiếp vào **Trang Làm giàu** trên ứng dụng Streamlit — **Task `53`**).

---

## 1. Đoạn văn bản diễn giải nghiệp vụ *(Lên dán thẳng lên phần Bước 5 của Trang Làm giàu)*

> **Tóm tắt nghiệp vụ — Làm giàu dữ liệu bảng (Bước 5, `D0–D3`) có ích ở đâu và vì sao nhóm chuyển sang Hướng 2?**
>
> 1. Trên dữ liệu review **thuần văn bản 100%** (không có metadata hành vi như Verified Purchase hay lịch sử tài khoản), việc ghép thêm đặc trưng làm giàu dạng bảng (`E_Nhóm` 6 cột sạch gom cụm/ngoại lai/độ dài và `E_HQ` cực tính OOF) **chỉ có ích nhẹ cho mô hình cây nén chiều SVD ở Tầng 1** (`HistGBDT SVD`: `+0,0058`, `CI95 > 0`), và kiểm chứng ablation cho thấy **100% lợi ích này đến từ độ dài `len_log`** bù cho việc nén SVD làm mất thông tin độ dài (riêng 4 cột cụm/ngoại lai cho `Δ = -0,0007`).
> 2. Với **các mô hình mạnh nhất (Transformer/LLM: `DeBERTa-v3`, `Qwen2.5-3B`)**, làm giàu bảng ở tầng cuối (*Late Fusion*) **không tạo ra cải thiện vượt nhiễu** (`0/14` phép thử riêng tầng và `0/6` cụm 2 tầng đạt `CI95 > 0`), vì xác suất của LLM áp đảo đặc trưng bảng gấp **25×** trên `v1_opspam` và **364×** trên `v1_deception`.
> 3. Do đó, ở **phần Cơ bản**, nhóm chốt giữ nguyên ngữ cảnh gốc **`D0_Raw` (thuần văn bản)** trên cụm Pipeline 2 tầng mạnh nhất **`C5: DeBERTa-v3 CE (T1) + Qwen2.5-3B (T2)`** — cụm duy nhất đạt trọn `KPI-01..04` (`Macro-F1 = 0,8632`, `Recall_Giả = 92,50%`, `FPR tố oan = 7,55% <= 10%`).
> 4. Thay vì ghép bảng ở tầng cuối (Hướng 1 đã đóng), nhóm chuyển trụ cột **Nâng cao sang Hướng 2 (Cải tiến kiến trúc & hàm mất mát)**: trộn trực tiếp **12 đặc trưng tâm lý–ngôn ngữ Ott (2011)** vào tầng ẩn của `Qwen2.5-3B` qua **cổng học được $g \approx 0,62$ (`M1`)** kết hợp **Asymmetric Focal Loss + hiệu chuẩn 5-fold OOF (`M2`)**, giúp nâng cụm `C5` lên **`Macro-F1 = 0,9073`**, giữ **`FPR = 8,81% <= 10%`**, hạ **`ECE = 0,0319`** và cắt mạnh tỷ lệ tố oan ở miền mới **`doctor` từ `45,0%` xuống `27,5%`**.

---

## 2. Danh mục file CSV sạch & Biểu đồ sẵn có cho Streamlit (`Task 53`)

| File bàn giao (`06_Results/b5_phan_tich_lam_giau/ban_giao_demo_task54/`) | Nội dung & Cách dùng trên Demo |
|---|---|
| `b5_demo_per_tier_d0_d3.csv` | **60 dòng** (6 họ mô hình × `D0–D3` trên `T1 S2`, `T2 v1_opspam`, `T2 v1_deception`, trung bình 5 seed `2026–2030` + `CI95` + `Sig_gt_0`). Dùng cho bảng/biểu đồ lọc theo Tầng & Họ mô hình. |
| `b5_demo_2tier_clusters_c0_c5.csv` | **24 dòng** (6 cụm Pipeline 2 tầng end-to-end `C0–C5` × `D0–D3`, `N_val = 3.343`, kèm `Macro_F1_3c_mean`, `Recall_Fake_mean`, `FPR_to_oan_mean`, `Pass_KPI01_02_03`, `Sig_gt_0`). Dùng cho bảng so sánh trực diện 6 cụm 2 tầng. |
| `b5_demo_h1_vs_h2_summary.csv` | **8 dòng** đối chiếu trực tiếp **Hướng 1 (Late Fusion bảng)** vs **Hướng 2 (Deep Gated Fusion `M1/M2` & Cụm `C5`)** từ Task `49` Đợt 2. Dùng cho thẻ chuyển tiếp Hướng 1 → Hướng 2 trên trang Làm giàu. |

- **Biểu đồ PNG độ phân giải cao sẵn sàng nhúng (`st.image`):**
  1. `06_Results/b5_phan_tich_lam_giau/raw_vs_enriched/t37_v1_clusters_head_to_head.png` *(So sánh trực diện 6 cụm 2 tầng `C0–C5` theo `Macro-F1`, `FPR` & `Δ`)*
  2. `06_Results/h1_nang_cao/phan_tich_vi_sao/t49_mechanism_analysis.png` *(Ablation `E_Nhóm`, 6 ô `polarity × độ dài`, Permutation Importance Hướng 1)*
  3. `06_Results/h1_nang_cao/phan_tich_vi_sao/t49_huong2_gate_and_slices.png` *(Cơ chế cổng $g$, 6 ô & cắt giảm `FPR` chéo miền Hướng 2)*
