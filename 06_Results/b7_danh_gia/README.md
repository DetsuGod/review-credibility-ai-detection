# Thư mục Tổng hợp Đánh giá & Phân tích lỗi (`06_Results/b7_danh_gia/` — Task [45] & Task [47])

> **Cập nhật lần cuối:** 09/12/2026 | **Người gom:** Lâm (khung chung), Khánh (T2 ML/DL), Hải (T2 Transformer/LLM & Hướng 2) | **Nguyên tắc:** Mọi phân tích chỉ dùng tập `val` (`v1_opspam`, `v1_deception`), tuyệt đối không mở `test.parquet`.

---

## 1. Tiến độ đóng góp từng thành viên (Task [45])

| Thành viên | Phần phụ trách | Trạng thái | Tài liệu / Minh chứng |
|---|---|---|---|
| **Lâm** | Tầng 1 (`DeBERTa-CE`, `CoCoDet`, `LightGBM`) & Pipeline `T41_pipeline_v1_final` (ma trận nhầm lẫn, lát cắt `polarity`/`entity`/`độ dài`, 50 mẫu sai, TreeSHAP + LIME) | **Đã xong** | [ID_45_phan_tich_loi_t1_va_pipeline_v1.md](ID_45_phan_tich_loi_t1_va_pipeline_v1.md), `id45_outputs/` |
| **Hải** | Tầng 2 Transformer/LLM & Full Hướng 2 (`DeBERTa-v3`, `Qwen2.5-3B M0`, `H2-M1`, `H2-M2`) — ma trận nhầm lẫn, hồ sơ 4 góc `TP/FN/FP/TN`, lát cắt đa chiều (`writer_type`), 50 mẫu sai duy nhất, Permutation Importance (+ nhiễu đối chứng) & Integrated Gradients `DeBERTa-v3` | **Đã xong** | [ID_45_phan_tich_loi_t2_transformer_llm_v1.md](ID_45_phan_tich_loi_t2_transformer_llm_v1.md), `id45_t2_llm_outputs/` |
| **Khánh** | Tầng 2 ML/DL (`PP #2a Hybrid SVC`, `PP #6 Inductive Attr-Attn` 5-seed Task 39 + `PP #2b Hybrid LightGBM` Task 32) — ma trận nhầm lẫn, lát cắt đa chiều, 50 mẫu sai, TreeSHAP & Attention Fusion trên `val` | **Đã xong** | [ID_45_phan_tich_loi_t2_mldl_v1.md](ID_45_phan_tich_loi_t2_mldl_v1.md), `id45_t2_outputs/` |

---

## 2. Tóm tắt phát hiện chính xuyên suốt hai tầng (cập nhật tới Task 40 + 40.1 + 41 + 45)

1. **Tầng 1 (`DeBERTa-v3-base` — Task 41 & Task 45 phần Lâm):**
   - Hoạt động rất chắc trên cả `v1_opspam` (`S2 Macro-F1 = 0.9809–0.9814`) lẫn đa lĩnh vực `v1_deception` (`FPR <= 1%` với CE).
   - Các ca sót hiếm hoi ở Tầng 1 (`~1.5%` AI lọt xuống T2) chủ yếu là review AI ngắn (`char_len <= 200`) hoặc kể chuyện đời thường giống người thật.
2. **Nút thắt chung ở Tầng 2 trên `v1_opspam` & `v1_deception`:**
   - Trên Pipeline `T41_pipeline_v1_final` (ghép T2 ML `HybridSVC`): `FPR` tập trung chủ yếu ở lớp `Human_Authentic` bị đoán nhầm thành `Human_Fake` (`16.35%`) khi khách thật dùng từ ngữ khen ngợi/cảm thán mạnh hoặc viết ngắn.
   - Đối chiếu với **`Qwen2.5-3B + rsLoRA` 5-seed Ensemble (Task 40, `M0`)**: đã kéo `FPR` xuống **`9.43%`** (`v1_opspam`) và **`9.21%`** (`v1_deception`) — nhưng bản đồ lỗi vẫn chỉ ra cùng mẫu hình ở nhóm review **ngắn (`ngan`)** và **tiêu cực ngắn (`neg|ngan`)** (`deception neg|ngan` F1 chỉ `0.7471`, `FPR = 28.57%`; `opspam neg|ngan` `FPR = 11.11%`, `pos|ngan` `FPR = 15.15%`).
3. **Tầng 2 ML/DL (`PP #2a`, `PP #6`, `PP #2b` — Task 45 phần Khánh):**
   - `PP #2a Hybrid CalibSVC` 5-seed đạt **`0.8679`** (`v1_opspam`, Recall Giả `92.50%`, `FPR 18.87%`) và **`0.8328`** (`v1_deception`, Recall `89.60%`, `FPR 23.85%`); riêng `neg|ngan` của `v1_deception` là điểm mù nặng nhất (`36.36%` sai, `FPR = 50.0%`), và khách sạn `sofitel` đạt `FPR 27.5%` trên OpSpam.
   - `PP #6 Inductive Attr-Attn` (5-seed) tuy Macro-F1 thấp hơn `#2a` (`0.8213` / `0.7883`) nhưng **tố oan thấp hơn `#2a` trên cả hai bộ** (`16.98%` / `20.92%`, riêng `restaurant FPR = 5.00%`), tự tăng trọng số nhánh tâm lý `w_psy` trên review ngắn (`22.09%` / `21.83%`) và cứu đúng thêm `10` ca OpSpam + `29` ca Deception mà `#2a` sai (hợp nhất đạt `89.97%` / `89.05%`).
   - **Native TreeSHAP (`PP #2b`) & trọng số SVC (`#2a`)** xác nhận tín hiệu định danh mạnh nhất là **đại từ ngôi 1 (`psy_pron_1sg_ratio`, `psy_pron_1pl_ratio`)** và **mật độ chữ số (`spl_digit_ratio`)** — lý giải vì sao review thật kể chuyện cá nhân thiếu số liệu cụ thể hay bị tố oan `Gia`, còn review giả cài mốc thời gian/số tiền lại lọt thành `That`.
4. **Tầng 2 Transformer/LLM & Full Hướng 2 (`DeBERTa-v3`, `Qwen3B M0`, `H2-M1`, `H2-M2` — Task 45 phần Hải):**
   - `H2-M2 (Gated Asym + OOF Cal + τ₂*)` kéo `FPR` xuống **`8.81%`** trên `v1_opspam` (`Macro-F1 = 0.9279`, `ECE = 0.0319`) và cắt mạnh `FPR` chéo miền từ `56.25%` (`DeBERTa`) / `28.75%` (`M0`) xuống **`17.50%`** (`restaurant FPR = 7.5%`, `doctor FPR = 27.5%`, `ECE = 0.0325`).
   - **Điểm mù mới phát hiện qua `writer_type` & 50 mẫu đọc thủ công không trùng lặp:** Nhóm **`employee`** (nhân viên khách sạn viết giả trong Li 2014, `N=56`) có tỷ lệ sót **`19.64%`** (`11 FN` ở `H2-M2`) — gấp **`4.5×`** nhóm `turker` (`4.38%`), do người viết nắm rõ biệt ngữ vận hành & địa danh nội bộ; đồng thời phát hiện nhiễu nhãn cực tính gốc (`S1_neg_t_monaco_6`, `S1b_1499`) và định kiến chữ hoa toàn bài (`S1b_2402`, `upper_word_rate = 100`).
   - **Permutation Importance (+ 2 cột nhiễu đối chứng ≈ 0) & Integrated Gradients (`DeBERTa-v3`):** Giải thích `73.2%–80.1%` phương sai OOF của cổng `g` (`rate_1st_sg`, `rate_extraneous`, `rate_digits`, `rate_contrast`; nhiễu `<= 0.0011`), khẳng định đồng thuận 100% với TreeSHAP của Khánh (`rate_digits` #1 kéo về `That`, `rate_1st_sg` kéo về `Gia`).
5. **Gợi ý hành động cho Demo & Vận hành:**
   - Bật **hàng đợi vùng xám (`A6`)** giảm ngay `FPR` ca tự động: trên `H2-M2` (`margin = 0.10`), chỉ cần `6.27%` hàng đợi (`v1_opspam`) / `4.77%` (`v1_deception`) đã chặn `39.13%` / `31.25%` lỗi và hạ `Auto FPR` xuống **`4.70%`** (`Auto F1 = 0.9532`) / **`8.33%`** (`Auto F1 = 0.9371`); trên chéo miền `margin = 0.15` (`13.09%` lô) chặn đúng **`50.00%` lỗi**.
   - Với phiên bản kế tiếp: cần kẹp trần `upper_word_rate` (tránh thiên lệch văn bản viết hoa toàn bộ), cắt `head+tail` cho review `> 512` token và bổ sung tín hiệu hành vi/xác thực giao dịch để đối phó nhóm `employee`.

---

## 3. Quy đổi Giá trị Nghiệp vụ (Task [47])

- **Báo cáo đầy đủ (đã cập nhật số `TEST` chính thức Bước 3 T6):** [ID_47_gia_tri_nghiep_vu_v1.md](ID_47_gia_tri_nghiep_vu_v1.md) (`id47_outputs/`).
- **Tóm tắt tại mốc `10%` xấu / `10.000` review (`C_FP:C_FN = 2:1`):** Hệ thống chính thức **`SYS-05: C5(M2_cal)`** đạt **`9,529.5 CU`** (bắt `95.8%` xấu, `FPR = 5.06%`) — **rẻ hơn cả Không kiểm duyệt (`10,000.0 CU`) ngay ở tỷ số `2:1`** và giảm `88.8%` so với quy tắc `T14`.

---

## 4. Kết quả Mở `TEST` Chính thức 1 Lần (Task [51]) & Hoàn thiện Demo A5/A1–A9 (Task [52])

- **Task [51] — Chấm `TEST` chính thức:** [ID_51_ket_qua_test_chot_v1.md](ID_51_ket_qua_test_chot_v1.md) (`id51_outputs/`), nguồn duy nhất [so_lieu_chot.json](../so_lieu_chot.json), nhật ký [TEST_ACCESS_LOG.csv](../TEST_ACCESS_LOG.csv) (`1` lần mở duy nhất). Primary **`SYS-05: C5(M2_cal)`** đạt **`Macro-F1 = 0.92651`**, **`Recall_Giả = 93.75%`**, **`FPR = 5.06%`**, **`F1_AI = 0.9937`**, **`ECE = 0.0046`** (đạt đủ `KPI-01..04`).
- **Task [52] — Demo A5 (khớp 100%) & A1–A9:** [ID_52_demo_a5_va_checklist_a1_a9_v1.md](ID_52_demo_a5_va_checklist_a1_a9_v1.md) — tái tính khớp `54/54` độ đo & `13/13` SHA-256 (`0.21s`), đạt trọn bộ `A1–A9` (`≤ 3 phút`) sẵn sàng cho Task `56` & Task `59`.
