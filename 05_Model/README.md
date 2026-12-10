# 05_Model — Kho checkpoint đã khóa & liên kết Google Drive

Mọi trọng số mô hình (`.joblib`, `.pt`) không commit vào Git mà lưu trên Google Drive nhóm tại `DoAnFinal/05_Model/` kèm mã băm SHA-256 trong các tệp khóa (`checkpoint_lock.json`, `tier2/checkpoint_lock.json`, `tier2/stability_5seed_lock_task40.json`, `tier2/huong2_m1_m2_lock_task40_1.json`).

- **Thư mục gốc trên Drive (`DoAnFinal/05_Model/`):** https://drive.google.com/drive/folders/1m9ECA8SDlKg3k7iKYhNvpmF2BXBO8dLS
- **Thư mục Tầng 1 (`DoAnFinal/05_Model/tier1/`):** https://drive.google.com/drive/folders/1IYvKyVFxAMXCCZgVwhOsCjkfCui7_gUm
- **Thư mục Tầng 2 (`DoAnFinal/05_Model/tier2/`):** https://drive.google.com/drive/folders/1Ee3ievr0wyHlh81p36laR0sXqbNziu2a

---

## 1. Bốn tệp `.joblib` bắt buộc để chạy Demo Streamlit & `pytest` Demo trên máy sạch (L56-06)

Tải 4 tệp dưới đây (tổng ~`144 MB`, chạy suy luận trực tiếp trên CPU dưới 3 phút cho trang `01_Du_doan.py` và bộ test `test_task42_demo_smoke.py` / `test_task52_demo_a5_a9.py`) và đặt đúng vị trí tương ứng trong thư mục `05_Model/`:

| Đường dẫn lưu trên máy | Dung lượng | SHA-256 | Link Google Drive |
|---|---:|---|---|
| `05_Model/pipeline_v1_baselines.joblib` | `4,48 MB` (`4.697.993 B`) | `82b0669dc9e74b9b4e4968440636e001dbf660f9c156e314b204f11de8e6b0de` | https://drive.google.com/file/d/1ou956KT-i5PodP90DPV6-KC6GTMzANso/view |
| `05_Model/tier1/t1_lightgbm_v1.joblib` | `128,86 MB` (`135.123.953 B`) | `f37d70a5bb3381f4ef10a33eefd143952906a2dd718bc14e7fba7b626fce3879` | https://drive.google.com/file/d/1YG8nySUwj0gTFJcKkkjHHYW9OoePVda7/view |
| `05_Model/tier1/t1_linear_svc_v1.joblib` | `5,87 MB` (`6.152.800 B`) | `3613f6c1b944102c6d23f52c78883ea42a1659ee92a3d35bfa52f28858277744` | https://drive.google.com/file/d/1lEynwStGqhoUnYOAtH6cK3IQ_2u_lKpF/view |
| `05_Model/tier1/t1_nbsvm_v1.joblib` | `4,90 MB` (`5.141.747 B`) | `efa7cb56ac13269f7cf465a17fe191fb48c71d5aa0a7ba8db89f6f285b118e1b` | https://drive.google.com/file/d/1Ex7-aLcX-Qrx4sXVfkxXDTqJzCCspFkv/view |

> **Xác thực nhanh sau khi tải:** Chạy `py -m pytest 03_SourceCode/tests/test_bi_dashboard_and_5seed.py 03_SourceCode/tests/test_task52_demo_a5_a9.py -q` — `serve_service.py` sẽ tự động kiểm tra SHA-256 trước khi nạp.

---

## 2. Checkpoint Tầng 1 chính thức (Task 41 — dùng trong Primary `SYS-05` ở Task 51)

| Đường dẫn lưu trên máy | Vai trò | Dung lượng | SHA-256 | Link Google Drive |
|---|---|---:|---|---|
| `05_Model/tier1/best_deberta_v3_ce_seed_2026.pt` | **Tầng 1 Primary (`SYS-05`, Task 41 & Task 51)** | `703,61 MB` | `043b82d305c49e3a1bca6c3854f8b96a77d840d93227552857690b248c48fce9` | https://drive.google.com/file/d/1BSa_QomriNO7WyyhyoL3NWa9RsxCj82p/view |
| `05_Model/tier1/best_deberta_cocodet_seed_2030.pt` | Tầng 1 đối chứng CoCoDet 5-seed rep (Task 41) | `703,61 MB` | `4c7be4b51c316c9ddc04e8b17329042e86d4bdf38111a07c2475b15f4c4d57ea` | https://drive.google.com/file/d/1vkJk5QvnV3vGZio6I9F8FKSagfkPlaV4/view |

---

## 3. Các checkpoint SOTA khác (Task 25, Task 33, Task 40, Task 40.1)

- **Task 25 (Tầng 1) & Task 33 (Tầng 2):** Toàn bộ 9 liên kết tải trực tiếp và mã băm SHA-256 đã được điền đầy đủ trong [`05_Model/checkpoint_lock.json`](checkpoint_lock.json).
- **Task 40 (5-seed DeBERTa-v3 & Qwen2.5-3B) và Task 40.1 (Hướng 2 `M1` & `M2` Qwen2.5-3B Gated PsyLing):** Lưu trọn bộ 40 tệp `.pt` trong thư mục Drive `DoAnFinal/05_Model/tier2/` (link ở đầu trang), đối chiếu SHA-256 với [`tier2/stability_5seed_lock_task40.json`](tier2/stability_5seed_lock_task40.json) và [`tier2/huong2_m1_m2_lock_task40_1.json`](tier2/huong2_m1_m2_lock_task40_1.json).
