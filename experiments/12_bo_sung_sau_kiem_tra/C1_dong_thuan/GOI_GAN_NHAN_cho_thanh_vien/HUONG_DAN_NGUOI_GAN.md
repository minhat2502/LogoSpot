# Gán nhãn kiểm tra đồng thuận – LogoSpot (50 ảnh)

Bạn gán nhãn **độc lập** 50 ảnh trong thư mục `images/`. Không xem nhãn cũ, không hỏi người đã gán trước. Thời gian khoảng 45-60 phút.

## Cài đặt
1. Mở Label Studio → **Create Project** (tên: `LogoSpot_dong_thuan_B`).
2. **Labeling Setup → Code**: xóa hết, dán toàn bộ nội dung file `label_studio_config_52_lop.xml` → Save.
3. **Import**: kéo thả cả 50 ảnh trong `images/` (không đổi tên file).

## Quy tắc gán (Bảng 2.7 của báo cáo)
- Khung thẳng, **sát mép** logo. Logo nghiêng: khung chạm các điểm ngoài cùng.
- **Biểu tượng và chữ tách rời → 2 hộp cùng lớp** với: agribank, bidv, mbbank, owen, sabeco, techcombank, vietcombank, vietinbank, vinfast, vnpt, vpbank.
- **Logo chữ hoặc khối liền → 1 hộp**: acb, bitis, canifa, fpt, mobifone, viettel, vinamilk, yody, thtruemilk (gồm cả chữ "TH").
- Chỉ vẽ khi nhìn riêng vùng trong khung vẫn nhận ra thương hiệu; tên thương hiệu viết bằng chữ thường (không phải logo) thì **không** vẽ.
- Bị che/cắt: còn khoảng một nửa trở lên và đọc được thì vẽ, khung chỉ bao phần nhìn thấy.
- Logo lặp lại (băng rôn, kệ hàng…): **mỗi lần xuất hiện là một hộp**, kể cả logo rất nhỏ, miễn còn nhận ra.
- Logo quốc tế trong 32 lớp (pepsi, cocacola, heineken…) xuất hiện trong ảnh thì cũng vẽ.
- Ảnh không có logo nào thuộc 52 lớp: bấm Submit trống.

## Nộp kết quả
Gán xong cả 50 ảnh → **Export → JSON** (không chọn JSON-MIN) → gửi lại file `.json` cho Nhật.
