# C1 – Kiểm tra độ đồng thuận gán nhãn (50 ảnh)

## Gói gồm
- `images/` – 50 ảnh nhóm Việt Nam lấy từ val + test v6.1 (seed 42, mỗi nhóm cảnh tối đa 1 ảnh, đủ 20 thương hiệu VN, 2-5 ảnh/thương hiệu). Chỉ lấy nhóm VN vì nhãn FlickrLogos-47 là nhãn gốc của bộ dữ liệu, không phải nhóm tự gán.
- `nhan_A_v6_1.json` – nhãn hiện có (người A), 172 hộp, định dạng COCO. **Người B không được mở file này.**
- `label_studio_config_52_lop.xml` – cấu hình Label Studio 52 lớp (giống lúc gán RQ2).
- `tinh_dong_thuan.py` – tính đồng thuận.

## Việc của người B (≈ 45-60 phút)
1. Label Studio → Create project → Labeling Setup → Code → dán nội dung `label_studio_config_52_lop.xml`.
2. Import toàn bộ 50 ảnh trong `images/` (không đổi tên file).
3. Gán hộp **độc lập**, theo đúng quy tắc gán nhãn ở Mục 2.4 của báo cáo. Nhắc lại các điểm dễ lệch:
   - Hộp ôm sát phần logo nhìn thấy; logo bị che một phần vẫn gán nếu còn nhận ra thương hiệu.
   - Gán **mọi** lần xuất hiện, kể cả logo rất nhỏ, miễn là người nhìn nhận ra được thương hiệu.
   - Quy tắc tách hai hộp (biểu tượng và chữ đứng tách rời) áp dụng cho 11 lớp ở Bảng 2.7.
   - Không gán logo không thuộc 52 lớp.
4. Export → chọn **JSON** (không chọn JSON-MIN), lưu cạnh script, ví dụ `export_B.json`.

## Tính kết quả
```
python tinh_dong_thuan.py export_B.json
```
(chỉ cần Python 3, không cần thư viện ngoài). Script ghép 1-1 các hộp cùng lớp có IoU ≥ 0,5 và in:
- **Đồng thuận = 2M / (N_A + N_B)** (con số đưa vào báo cáo), đồng thuận chỉ vị trí, IoU trung bình;
- theo cỡ hộp small/medium/large, các cặp lệch lớp, các ảnh lệch nhiều nhất;
- lưu `ket_qua_dong_thuan.json`.

Script đã tự kiểm: B = A cho 1,000; dịch lệch 1/4 số hộp cho 0,750.

## Câu chữ gợi ý cho báo cáo (điền số sau khi chạy)
"Để ước lượng độ nhất quán của nhãn tự gán, một người thứ hai gán lại độc lập 50 ảnh nhóm Việt Nam chọn ngẫu nhiên theo nhóm cảnh (172 hộp ở bộ nhãn gốc). Ghép 1-1 các hộp cùng lớp có IoU ≥ 0,5, độ đồng thuận 2M/(N_A+N_B) đạt __; nếu bỏ qua lớp, chỉ xét vị trí, đạt __. Phần lệch chủ yếu nằm ở __ (thường là logo nhỏ hoặc quyết định tách/gộp hộp)."
