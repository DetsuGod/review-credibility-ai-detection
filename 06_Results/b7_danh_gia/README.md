# Thư mục Tổng hợp Đánh giá & Phân tích lỗi (`06_Results/b7_danh_gia/` — Task [45] & Task [47])

> **Cập nhật lần cuối:** 08/12/2026 | **Người gom:** Lâm (Task 45 Bước 3) | **Nguyên tắc:** Mọi phân tích chỉ dùng tập `val` (`v1_opspam`, `v1_deception`), tuyệt đối không mở `test.parquet`.

---

## 1. Tiến độ đóng góp từng thành viên (Task [45])

| Thành viên | Phần phụ trách | Trạng thái | Tài liệu / Minh chứng |
|---|---|---|---|
| **Lâm** | Tầng 1 (`DeBERTa-CE`, `CoCoDet`, `LightGBM`) & Pipeline `T41_pipeline_v1_final` (ma trận nhầm lẫn, lát cắt `polarity`/`entity`/`độ dài`, 50 mẫu sai, TreeSHAP + LIME) | **Đã xong** | [ID_45_phan_tich_loi_t1_va_pipeline_v1.md](ID_45_phan_tich_loi_t1_va_pipeline_v1.md), `id45_outputs/` |
| **Hải** | Tầng 2 Transformer/LLM (`Qwen2.5-3B + rsLoRA`, `DeBERTa-v3`, bản đồ lỗi `polarity × độ dài` `M0` ở Task 40; bổ sung 50 mẫu & IG nếu cần) | **Đã có bản đồ lỗi `M0` từ Task 40** | [ID_40_t2_transformer_llm_5seed.md](../b6_mo_hinh/ID_40_t2_transformer_llm_5seed.md), `id40_outputs/summary_t40_t2_qwen3b_rslora.json` |
| **Khánh** | Tầng 2 ML/DL (`PP #2a Hybrid SVC`, `PP #6 Inductive Attr-Attn` 5-seed Task 39 + `PP #2b Hybrid LightGBM` Task 32) — ma trận nhầm lẫn, lát cắt đa chiều, 50 mẫu sai, TreeSHAP & Attention Fusion trên `val` | **Đã xong** | [ID_45_phan_tich_loi_t2_mldl_v1.md](ID_45_phan_tich_loi_t2_mldl_v1.md), `id45_t2_outputs/` |

---

## 2. Tóm tắt phát hiện chính xuyên suốt hai tầng (cập nhật tới Task 40 + 41 + 45)

1. **Tầng 1 (`DeBERTa-v3-base` — Task 41 & Task 45 phần Lâm):**
   - Hoạt động rất chắc trên cả `v1_opspam` (`S2 Macro-F1 = 0.9809–0.9814`) lẫn đa lĩnh vực `v1_deception` (`FPR <= 1%` với CE).
   - Các ca sót hiếm hoi ở Tầng 1 (`~1.5%` AI lọt xuống T2) chủ yếu là review AI ngắn (`char_len <= 200`) hoặc kể chuyện đời thường giống người thật.
2. **Nút thắt chung ở Tầng 2 trên `v1_opspam` & `v1_deception`:**
   - Trên Pipeline `T41_pipeline_v1_final` (ghép T2 ML `HybridSVC`): `FPR` tập trung chủ yếu ở lớp `Human_Authentic` bị đoán nhầm thành `Human_Fake` (`16.35%`) khi khách thật dùng từ ngữ khen ngợi/cảm thán mạnh hoặc viết ngắn.
   - Đối chiếu với **`Qwen2.5-3B + rsLoRA` 5-seed Ensemble (Task 40, `M0`)**: đã kéo `FPR` xuống **`9.43%`** (`v1_opspam`) và **`9.21%`** (`v1_deception`) — nhưng bản đồ lỗi của Hải vẫn chỉ ra cùng mẫu hình ở nhóm review **ngắn (`ngan`)** và **tiêu cực ngắn (`neg|ngan`)** (`deception neg|ngan` F1 chỉ `0.7471`, `FPR = 28.57%`; `opspam neg|ngan` `FPR = 11.11%`, `pos|ngan` `FPR = 15.15%`).
3. **Tầng 2 ML/DL (`PP #2a`, `PP #6`, `PP #2b` — Task 45 phần Khánh):**
   - `PP #2a Hybrid CalibSVC` 5-seed đạt **`0.8679`** (`v1_opspam`, Recall Giả `92.50%`, `FPR 18.87%`) và **`0.8328`** (`v1_deception`, Recall `89.60%`, `FPR 23.85%`); riêng `neg|ngan` của `v1_deception` là điểm mù nặng nhất (`36.36%` sai, `FPR = 50.0%`), và khách sạn `sofitel` đạt `FPR 27.5%` trên OpSpam.
   - `PP #6 Inductive Attr-Attn` (5-seed) tuy Macro-F1 thấp hơn `#2a` (`0.8213` / `0.7883`) nhưng **tố oan thấp hơn `#2a` trên cả hai bộ** (`16.98%` / `20.92%`, riêng `restaurant FPR = 5.00%`), tự tăng trọng số nhánh tâm lý `w_psy` trên review ngắn (`22.09%` / `21.83%`) và cứu đúng thêm `10` ca OpSpam + `29` ca Deception mà `#2a` sai (hợp nhất đạt `89.97%` / `89.05%`).
   - **Native TreeSHAP (`PP #2b`) & trọng số SVC (`#2a`)** xác nhận tín hiệu định danh mạnh nhất là **đại từ ngôi 1 (`psy_pron_1sg_ratio`, `psy_pron_1pl_ratio`)** và **mật độ chữ số (`spl_digit_ratio`)** — lý giải vì sao review thật kể chuyện cá nhân thiếu số liệu cụ thể hay bị tố oan `Gia`, còn review giả cài mốc thời gian/số tiền lại lọt thành `That`.
4. **Gợi ý hành động cho Demo & Hướng 2:**
   - Bật **hàng đợi vùng xám (`A6`)** giảm ngay `FPR` ca tự động (ví dụ `DeBERTa-CE + T2_LR_text` giảm từ `15.09% -> 10.83%`; hoặc trên `v1_deception PP #2a` vùng `±0.15` giữ `19.61%` lô, chặn `46.15%` lỗi và hạ `FPR` từ `23.85% -> 15.43%`).
   - Các mô hình T2 Hướng 2 (`M1/M2` của Hải) nên ưu tiên xử lý các ca `neg|ngan` và `pos|ngan` thông qua tín hiệu tâm lý-ngôn ngữ kết hợp.

---

## 3. Quy đổi Giá trị Nghiệp vụ (Task [47])

- **Báo cáo đầy đủ:** [ID_47_gia_tri_nghiep_vu_v1.md](ID_47_gia_tri_nghiep_vu_v1.md) (`id47_outputs/`).
- **Tóm tắt tại mốc `10%` review xấu / `10.000` review (`C_FP:C_FN = 2:1`):** `T41 + Vùng xám` giảm tố oan từ `1472` xuống `1245` ca (cần `15.6h` kiểm duyệt), còn ghép giải tích `DeBERTa-CE + Qwen2.5-3B Ensemble` đạt chi phí thấp nhất nhóm kiểm duyệt tự động (`17,961.0 CU` ở `2:1`; `9,214.9 CU` ở `1:1` — rẻ hơn Không kiểm duyệt `10,000.0 CU`; `FPR = 9.72% <= 10%`, bắt `95.3%` review xấu).
