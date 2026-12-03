# Pull Request — [Task XX] Tên task

## 1. Tóm tắt ngữ cảnh

- **Loại thay đổi:** Task / RULE / FIX / DOCS
- **Task ID:** `XX` (bắt buộc nếu loại là Task; đối chiếu bảng phân công)
- **Commit prefix:** `[Task XX]`, `[RULE: ...]`, `[FIX: ...]` hoặc `[DOCS: ...]`
- **Người được phân công task:**
- **Tiêu đề task:**
- **Người thực hiện:**
- **Người phụ trách liên quan:**
- **Tuần/mốc kế hoạch:**
- **Task phụ thuộc:**
- **PR giải quyết vấn đề gì?**
- **Vì sao thay đổi này cần thiết ở thời điểm hiện tại?**

## 2. Phạm vi thay đổi

### Đã làm

- [ ]

### Không làm trong PR này

- [ ]

### File/thư mục thay đổi

| File | Loại thay đổi | Mục đích |
|---|---|---|
| `path/to/file` | thêm/sửa/xóa | ... |

### File trùng tên (nếu có)

- [ ] Không có file trùng tên.
- [ ] Có file trùng tên; đã giữ file cũ và đặt tên file mới theo mẫu:
  `<ten-file-hien-co>__task-XX__commit-<shortsha>.<duoi>`
- **File cũ:**
- **File mới:**
- **Lý do tạo bản mới:**
- **Link Drive (nếu có):**
- **SHA-256 file mới (nếu có):**

## 3. Dữ liệu và tính tái lập

- **Dataset/split sử dụng:**
- **Đường dẫn đọc dữ liệu:**
- **Hash dataset:**
- **Seed:**
- **Notebook chứng minh:**
- **Artifact tạo ra:**
- **Dòng nhật ký thực nghiệm:**
- **Checkpoint/hash (nếu có):**

## 4. Leakage và quy tắc dự án

- [ ] Đọc dữ liệu qua `load_split(name)`.
- [ ] Không chia lại split đã khóa.
- [ ] Mọi bộ sinh đặc trưng fit trên train.
- [ ] Đặc trưng train dùng OOF khi cần.
- [ ] Tầng 1 chỉ dùng text.
- [ ] Không đọc test để chọn mô hình/ngưỡng.
- [ ] Seed lấy từ `configs/seeds.yaml`.
- [ ] Không dùng đường dẫn tuyệt đối.
- [ ] Không có secret/token/API key.

**Giải thích các điểm có thể gây leakage hoặc sai lệch:**

## 5. Kiểm thử và kết quả

### Lệnh đã chạy

```text
# ghi lệnh đầy đủ ở đây
```

### Kết quả

```text
# ghi output quan trọng ở đây
```

- [ ] `pytest 03_SourceCode/tests -q`
- [ ] `git diff --check`
- [ ] Notebook chạy từ đầu đến cuối (nếu áp dụng).
- [ ] Đã kiểm tra artifact mở được và khớp số liệu.

## 6. Ảnh hưởng đến báo cáo/demo

- **Báo cáo bị ảnh hưởng:**
- **Slide bị ảnh hưởng:**
- **Demo bị ảnh hưởng:**
- **Số liệu trung tâm `so_lieu_chot.json` có thay đổi không:** Có/Không
- **Có cần cập nhật nhật ký thay đổi không:** Có/Không

## 7. Reviewer cần kiểm tra

1.
2.
3.

## 8. Rủi ro, giới hạn và việc chưa hoàn thành

- **Rủi ro:**
- **Giới hạn:**
- **Chưa hoàn thành:**
- **Bước tiếp theo:**

## 9. Xác nhận của người tạo PR

- [ ] Tôi không push trực tiếp vào `main`.
- [ ] Mọi commit liên quan có mã `[Task XX]`.
- [ ] Tôi đã đọc `CONTRIBUTION.md`.
- [ ] PR này chỉ chứa thay đổi thuộc task nêu trên.
- [ ] Tôi không tự merge PR này.
