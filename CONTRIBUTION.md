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

4. Commit phải dùng đúng mã thuộc loại thay đổi:

- **Task của thành viên:** mã `[Task XX]` phải tồn tại trong danh sách phân công/kế hoạch và phải đúng task thành viên được giao. Không dùng mã task của người khác.
- **Thay đổi quy định/quy trình:** dùng `[RULE: short-description]`, không giả mạo mã task.
- **Sửa lỗi kỹ thuật thuộc task:** dùng `[Task XX]` của task đang sửa; nếu không thuộc task nào, ghi `[FIX: short-description]` và nêu lý do trong PR.

Ví dụ:

```text
[Task 28] Add OOF enrichment pipeline
[Task 19] Add enrichment literature survey
[RULE: duplicate filename naming]
[FIX: import path in raw loader]
```

5. Với commit `[Task XX]`, người review phải đối chiếu `XX` với `08_QuanLyNhom/PhanCong/` và kế hoạch. Nếu task chưa được giao cho người commit hoặc sai mã, PR phải sửa trước khi review tiếp.
6. Với `[RULE: ...]` hoặc `[FIX: ...]`, PR phải ghi rõ phạm vi, lý do và người phê duyệt; các commit này không được dùng để né việc khai báo task.

### Quy tắc mã commit

| Loại thay đổi | Mẫu commit | Bắt buộc đối chiếu |
|---|---|---|
| Task được giao | `[Task XX] Mô tả` | Task ID + người phụ trách trong phân công |
| Quy định/quy trình | `[RULE: mô tả]` | PR và Kiệt duyệt |
| Sửa lỗi ngoài task | `[FIX: mô tả]` | PR nêu nguyên nhân/phạm vi |
| Tài liệu không thuộc task | `[DOCS: mô tả]` | PR nêu người yêu cầu |

Không dùng commit message mơ hồ như `update`, `fix`, `work`, `change`.

### Quy tắc branch

- Branch task: `feature/task-XX-mo-ta`, `fix/task-XX-mo-ta`, hoặc `docs/task-XX-mo-ta`.
- Branch quy định: `docs/rule-mo-ta`.
- Branch sửa lỗi ngoài task: `fix/issue-mo-ta`.

7. Không trộn nhiều task không liên quan trong một branch/PR.
8. Mở Pull Request vào `main`; không tự merge.
9. Chỉ Kiệt được merge sau khi đã kiểm tra code, dữ liệu, leakage, seed, notebook, test và artifact.
10. Không commit raw data, checkpoint lớn, secret, token, `.env`, cache hoặc file tạm.
11. Mọi số liệu phải có notebook đã chạy, artifact và dòng trong `06_Results/nhat_ky_thuc_nghiem.csv`.
12. Nếu thay đổi bài toán, dataset, phạm vi hoặc quy tắc đã chốt, phải ghi vào `08_QuanLyNhom/nhat_ky_thay_doi.md` và báo Kiệt trước. Đổi dataset làm theo mục "Quy tắc đổi bộ dữ liệu" bên dưới.
13. **Không ghi đè file đã tồn tại khi tải lên Drive hoặc thêm artifact vào Git.** Nếu file cùng tên đã có, giữ nguyên tên file cũ làm tiền tố và thêm mã task + commit ở cuối tên.

### Quy tắc đặt tên khi file bị trùng

Mẫu bắt buộc:

```text
<ten-file-hien-co>__task-XX__commit-<shortsha>.<duoi>
```

Ví dụ:

```text
results.csv
results__task-37__commit-a1b2c3d.csv
README.md
README__task-03__commit-d26ed08.md
```

- Áp dụng cho cả **Google Drive** và các artifact/file mới trong **GitHub**.
- Không dùng tên mơ hồ như `final_v2`, `new`, `latest`, `copy`.
- File mới phải ghi rõ tên file gốc, task, commit và lý do tạo bản mới trong PR.
- Nếu mục đích là cập nhật chính file đang dùng (ví dụ `README.md`, config hoặc source code), phải sửa qua branch/PR; không tạo bản trùng để né review.
- Nếu file là output/artifact hoặc dữ liệu kết quả, giữ bản cũ và tạo tên mới theo mẫu trên.
- Với file trên Drive, ghi thêm link file mới và SHA-256 (nếu là artifact) trong PR hoặc nhật ký task.


## Quy tắc đổi bộ dữ liệu

Áp dụng khi thay, thêm hoặc bỏ một nguồn dữ liệu sau khi đã có split (ví dụ đổi S1 sang OpSpam/Deception, xem `08_QuanLyNhom/KE_HOACH_DOI_DU_LIEU_T2.md`).

1. **Duyệt trước, làm sau.** Người đề xuất viết kế hoạch theo từng task (mức làm lại/sửa/giữ cho mọi task bị ảnh hưởng) và thêm một dòng vào `08_QuanLyNhom/nhat_ky_thay_doi.md` với trạng thái "Chờ Kiệt duyệt". Không ai làm lại task, xoá file hay chia lại tập trước khi Kiệt duyệt.
2. **Nguồn gốc.** Tải từ trang của tác giả hoặc bản lưu Internet Archive của chính trang đó. Ghi link, ngày tải, giấy phép, SHA-256 vào `04_Data/raw/NGUON.md`. Bản chép lại (Kaggle, HuggingFace của người khác) chỉ dùng để đối chiếu.
3. **Nhãn.** Nhãn phải ở mức từng review, khớp đơn vị dự đoán của bài toán, và có bài công bố mô tả cách tạo nhãn. Không dựng nhãn bằng luật suy ra từ mức sản phẩm.
4. **Không chồng nguồn.** Trước khi dùng, kiểm trùng văn bản giữa các bộ ứng viên (hash sau chuẩn hoá). Hai bộ chồng nhau (bộ này chứa bộ kia) chỉ được dùng làm **benchmark đo riêng**: mỗi bộ split, huấn luyện, số liệu riêng; không gộp để học; không train trên bộ này rồi chấm trên phần trùng của bộ kia. Phần trùng phải nằm cùng tập (train/val/test) ở cả hai bộ. Ví dụ: OpSpam và Deception.
5. **Giấy phép.** Dữ liệu phi thương mại (CC BY-NC-SA…) không đăng lại công khai; repo giữ riêng tư; dữ liệu thô không commit (mục 10).
6. **Giữ dấu vết bản cũ.** Gắn tag `v0-<mo-ta>` ở `main` trước khi dọn để lưu vĩnh viễn lịch sử Git (không xoá lịch sử commit). Trên thư mục hoạt động khi làm lại task, xóa file cũ hoặc chuyển vào `_v0_<mo-ta>/` theo mục 12 để tránh conflict và nạp nhầm số liệu. Trên Drive giữ riêng thư mục/tên bản cũ.
7. **Chia lại đúng một lần.** Đây là ngoại lệ duy nhất của quy tắc "không chia lại tập sau task 11". `HASHES.json` cũ đổi thành `HASHES__v0-<mo-ta>.json`. Phần test cũ của nguồn bị thay nghỉ hưu, không mở. Phần của nguồn giữ nguyên (ví dụ S2) được giữ split cũ theo `review_id`, với điều kiện test chưa từng mở (`06_Results/TEST_ACCESS_LOG.csv` không có lần mở nào) và việc lấy split cũ không đọc `test.parquet`. Test mới vẫn chỉ mở ở task 51.
8. **Hạn chót.** Sau khi split mới đã khoá hash thì không đổi bộ dữ liệu nữa, trừ khi cả nhóm họp và Kiệt ghi quyết định vào nhật ký thay đổi. Ngoại lệ: thêm một benchmark đo riêng đã có trong kế hoạch được duyệt (ví dụ Deception), với split riêng không chạm split đã khoá, trước khi các task mô hình chính bắt đầu.
9. **Ngưỡng đặt lại trước khi chạy.** Ngưỡng KPI trong `06_Results/PRE_REGISTRATION.md` đặt lại theo baseline trên dữ liệu mới, trước khi chạy mô hình chính. Không chỉnh ngưỡng sau khi thấy kết quả.
10. **Không trộn số.** Mỗi dòng `06_Results/nhat_ky_thuc_nghiem.csv` ghi rõ cột `phien_ban_du_lieu` (ví dụ `v0-s1-hollenbeck`, `v1-opspam` hoặc `v1-deception`). Báo cáo, slide, demo chỉ dùng số của phiên bản đang dùng; kết quả bản cũ chỉ được nhắc trong mục riêng kèm lý do đổi.
11. **Commit.** Quy định và kế hoạch dùng `[RULE: ...]` trên branch `docs/rule-...`. Phần làm lại của từng task dùng `[Task XX]` của chính task đó, mỗi task một branch.
12. **Dọn sạch file cũ & file sai quy trình khi làm lại task.** Sau khi bản cũ đã được khóa bằng Git tag (ví dụ `v0-s1-hollenbeck`), khi làm lại một task trên dữ liệu mới (`v1-opspam` / `v1-deception`), người phụ trách **phải xóa bỏ các file artifact, notebook, script cũ hoặc file sai quy trình thuộc bản cũ của chính task đó** (hoặc gom vào thư mục lưu trữ `_v0_<mo-ta>/` nếu cần đối chiếu) trong cùng PR làm lại. Không để tồn tại song song file cũ và file mới trong thư mục hoạt động để tránh conflict khi merge và tránh nạp nhầm kết quả cũ. Không xóa file thuộc task của người khác khi chưa thống nhất.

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
- [ ] Tên branch phù hợp loại thay đổi (`task-XX`, `rule-...`, `issue-...`).
- [ ] Commit prefix đúng loại (`[Task XX]`, `[RULE: ...]`, `[FIX: ...]`, `[DOCS: ...]`).
- [ ] Nếu là Task, ID tồn tại trong phân công và đúng người phụ trách.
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
