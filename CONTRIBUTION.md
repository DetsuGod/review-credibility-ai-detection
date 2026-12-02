# Quy định đóng góp — DS317 Nhóm 4

## Mục tiêu

Bảo vệ nhánh `main` và bảo đảm mọi thay đổi đều được Kiệt (nhóm trưởng) kiểm tra trước khi hợp nhất.

## Quy tắc bắt buộc

1. **Không được push trực tiếp vào `main`.**
2. Mỗi task phải làm trên một branch riêng từ `main` mới nhất.
3. Tên branch bắt buộc có mã task và mô tả ngắn:

```text
feature/task-28-enrichment-pipeline
fix/task-03-import-path
docs/task-19-enrichment-research
```

4. Commit đầu tiên và các commit liên quan phải ghi rõ task:

```text
[Task 28] Add OOF enrichment pipeline
[Task 19] Add enrichment literature survey
[Task 03] Fix source scaffold import
```

5. Không trộn nhiều task không liên quan trong một branch/PR.
6. Mở Pull Request vào `main`; không tự merge.
7. Chỉ Kiệt được merge sau khi đã kiểm tra code, dữ liệu, leakage, seed, notebook, test và artifact.
8. Không commit raw data, checkpoint lớn, secret, token, `.env`, cache hoặc file tạm.
9. Mọi số liệu phải có notebook đã chạy, artifact và dòng trong `06_Results/nhat_ky_thuc_nghiem.csv`.
10. Nếu thay đổi bài toán, dataset, phạm vi hoặc quy tắc đã chốt, phải ghi vào `08_QuanLyNhom/nhat_ky_thay_doi.md` và báo Kiệt trước.

## Quy trình làm việc

### 1. Cập nhật branch local

```powershell
git switch main
git pull origin main
```

### 2. Tạo branch task

```powershell
git switch -c feature/task-XX-mo-ta-ngan
```

### 3. Làm việc và kiểm tra

```powershell
git status
git diff --check
pytest 03_SourceCode/tests -q
```

Chạy thêm notebook/script liên quan và giữ nguyên output nếu task tạo số liệu.

### 4. Commit

Mỗi commit phải nêu task:

```powershell
git add <cac-file-lien-quan>
git commit -m "[Task XX] Mo ta thay doi"
```

Không dùng commit message mơ hồ như `update`, `fix`, `work`, `change`.

### 5. Push branch

```powershell
git push -u origin feature/task-XX-mo-ta-ngan
```

### 6. Mở PR

Tạo PR từ branch task vào `main`. Nội dung PR phải dùng mẫu ở `PR.md` và phải trả lời đầy đủ:

- Đang làm task nào và vì sao?
- Đã thay đổi file nào?
- Có thay đổi dữ liệu/model/số liệu không?
- Đã kiểm tra leakage, seed, hash và test thế nào?
- Reviewer cần chú ý điểm nào?
- Có việc gì chưa làm hoặc rủi ro nào không?

Gán reviewer là Kiệt. Thành viên không tự merge PR của mình.

## Checklist trước khi gửi PR

- [ ] Branch không phải `main`.
- [ ] Branch được tạo từ `main` mới nhất.
- [ ] Tên branch có `task-XX`.
- [ ] Mọi commit liên quan có `[Task XX]`.
- [ ] PR dùng mẫu `PR.md`.
- [ ] Chỉ thay đổi file thuộc task.
- [ ] Không có secret hoặc dữ liệu lớn bị commit.
- [ ] Không dùng đường dẫn tuyệt đối.
- [ ] Không đọc test trái quy định.
- [ ] Seed lấy từ `03_SourceCode/configs/seeds.yaml`.
- [ ] Notebook chạy từ đầu đến cuối nếu task có số liệu.
- [ ] Test đã chạy và ghi kết quả trong PR.
- [ ] Artifact và nhật ký đã được cập nhật.

## Quy trình review và merge của Kiệt

1. Kiểm tra task, dependency và phạm vi PR.
2. Đọc `PR.md` để hiểu ngữ cảnh.
3. Kiểm tra diff và commit message.
4. Chạy test/reproduction cần thiết.
5. Kiểm tra dataset path, hash, leakage, seed và artifact.
6. Yêu cầu sửa nếu chưa đạt.
7. Chỉ sau khi đạt mới merge vào `main`.
8. Sau khi merge, thành viên xóa branch hoặc cập nhật branch của mình từ `main`.
