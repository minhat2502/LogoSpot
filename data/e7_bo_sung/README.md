# DATA_LOGOSPOT_E7_BOSUNG_20261108
Dữ liệu bổ sung vào **train** của v6 cho thí nghiệm E7 (val/test không đổi). Nhãn theo id 52 lớp của v6.
- Copy-paste thủ công KQ1: 101 ảnh (nền = ảnh train v6), KQ2: 13 ảnh (nền = ảnh phố ngoài không có logo VN). Logo nguồn đều cắt từ ảnh train. Tổng 243 logo dán: {'yody': 33, 'techcombank': 30, 'canifa': 38, 'vinfast': 39, 'mbbank': 71, 'vpbank': 32}.
- Ảnh thật nhóm thu thêm: 379 ảnh, 1650 khung. Đã loại 17 ảnh trùng val/test, 10 trùng train (dHash + ORB), 2 ảnh quá nhòe; nhãn đã soát và sửa (khung thẳng, quy ước v6).
- Loại 4 ảnh copy-paste (lý do trong E7_MANIFEST.json).
