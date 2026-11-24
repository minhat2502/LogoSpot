# CHANGELOG — DATA_LOGOSPOT_52_20261102_v6_OFFLINE

Ngày 02/11/2026. Dựa trên DATA_LOGOSPOT_52_20261030_v5_OFFLINE (không sửa v5).

## Thay đổi
- Gán lại nhãn 820 ảnh VN20 thuộc gói 3 người (840 ảnh; agribank, bidv, mbbank, sabeco, techcombank, vietcombank, vietinbank, vinfast, vnpt, vpbank) theo quy tắc tách symbol/wordmark cùng class. Box trên các ảnh này: 2114 → 3825.
- Nguồn nhãn: Người 01 và Người 02 lấy từ database Label Studio mới nhất (Người 02 gồm bổ sung lúc 13:20–13:24 ngày 02/11); Người 03 từ NGUOI_03_ket_qua.json. Chỉ dùng annotation đã Submit, không dùng prediction.
- Box xoay: tính 4 góc theo rotation rồi lấy hộp ngang bao ngoài.
- Crop: áp lại đúng vùng crop của v5 (crop_log) cho ảnh đã crop; mọi box mới nằm trong vùng crop. Crop mới (tọa độ ảnh gốc): vn20_p18_t3715 [0,90,994,920], vn20_p18_t3856 [0,133,1992,1165] — bỏ chữ chèn còn sót; vn20_p13_t2342 [0,0,633,300] — bỏ watermark "NGÂN…".
- Xóa box được người dùng đồng ý: vn20_p13_t2380 (1 box lạc), vn20_p13_t2542 (6 wordmark cao 4 px), vn20_p17_t3361 (4 box mờ trên tờ rơi). vn20_p4_t24: box lạc đã được xóa trong Label Studio.
- Loại khỏi bộ: 19 ảnh người dùng xóa vì trùng; 1 ảnh chưa gán (vn20_p13_t2347, val) — tạm loại; 1 ảnh tăng cường có ảnh cha bị loại. Chi tiết: excluded.json.
- Ảnh tăng cường offline: giữ ảnh v5, tính lại nhãn con từ nhãn cha mới bằng (sx, sy, tx, ty) đã lưu. Không lập lại kế hoạch cân bằng.
- Phạm vi lớp: VCBR thuộc vietcombank; Bia Sài Gòn thuộc sabeco.

## Số liệu
| | v5 | v6 |
|---|---|---|
| Ảnh | 5142 | 5121 |
| Box | 13974 | 16052 |
| Train ảnh/box | 3975/10921 | 3961/12508 |
| Val ảnh/box | 584/1532 | 580/1780 |
| Test ảnh/box | 583/1521 | 580/1764 |
| Ảnh âm | 31 | 17 |

## Giới hạn
- Ảnh âm 31 → 17: 9 ảnh nhãn rỗng nằm trong số ảnh người dùng xóa; 5 ảnh rỗng (3 ở test: vn20_p13_t2506, t2528, t2550; 2 ở train) nay có logo sau khi gán lại. Test chỉ còn 2 ảnh âm, nên chỉ số báo động giả trên ảnh không logo không đủ tin cậy nếu chỉ dùng tập này.
- 10 thương hiệu VN còn lại (acb, fpt, mobifone, viettel, bitis, canifa, vinamilk, thtruemilk, yody, owen) chưa qua lượt tách symbol/text; trong bộ có thể còn hộp trọn logo của các lớp này.
- 7 ảnh VN có pixel khác nhẹ giữa ảnh gói sửa và ảnh v5 (cùng kích thước, do sửa JPEG/nền trong suốt ở v3); dùng ảnh v5, tọa độ không đổi.
- Chưa chạy parser Ultralytics chính thức; kiểm tra trực quan là lấy mẫu.


## DATA_LOGOSPOT_52_20261109_v6_1_OFFLINE (2026-11-08)
- Rà soát toàn bộ nhãn VN20 (1.147 ảnh train gốc, 244 val, 245 test): kéo khung khít logo (khung cũ từ khung xoay đổi sang khung thẳng thường rộng), thêm logo bị sót, tách khung gộp (vd mbbank), xóa khung không nhận ra thương hiệu.
- Nhãn ảnh tăng cường VN tính lại từ nhãn cha (sx, sy, tx, ty đã lưu). Ảnh không đổi. Bộ chia không đổi.
- Thay đổi thực chất (đối chiếu từng khung với v6): train gốc chỉnh 1.841 khung, thêm 296, xóa 54, đổi lớp 2; val/test chỉnh 706, thêm 128, xóa 17 (nhật ký: NHAT_KY_THAY_DOI_v6_1.csv). Các file nhãn khác chỉ khác do làm tròn số.
- Loại khỏi train (người dùng xóa khi rà soát): ['vn20_p17_t3419', 'vn20_p17_t3419_off01'].
