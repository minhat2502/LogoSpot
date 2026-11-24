# C9 – Tỉ lệ bỏ sót theo kích thước logo (E7, validation v6.1)

Nguồn của câu trong bài báo, Mục IV.E: "tỉ lệ bỏ sót logo Việt Nam có cạnh ngắn từ 32 px trở lên chỉ 8–9%; CANIFA 4–6/12, OWEN 4/11, MobiFone 4–5/19, TH true MILK 7–11/41".

## Cách chạy
- Notebook: `logospot_bo_sot_32px.ipynb`, chạy trên Kaggle ngày 17/11/2026.
- Mô hình: YOLO26s E7 trên v6.1, hai checkpoint `YOLO26s_E7_v6.1_s42.pt` và `YOLO26s_E7_v6.1_s2026.pt` (lấy từ `C8_so_sanh_tren_test/_cache/`).
- Dữ liệu: validation v6.1, 580 ảnh, 1.837 hộp.
- Suy luận: một lượt, ảnh 1280 px, ngưỡng conf 0,25.
- Ghép dự đoán với nhãn: theo kiểu ma trận nhầm lẫn của Ultralytics, IoU > 0,45, cùng lớp thì tính là đúng.
- Kích thước hộp: cạnh ngắn của hộp nhãn, đo trên ảnh gốc.
- Trạng thái mỗi hộp nhãn: `tp` (phát hiện đúng), `missed` (bỏ sót), `confused` (nhầm thương hiệu).

## Tệp trong thư mục
- `bo_sot_E7_seed42.csv`, `bo_sot_E7_seed2026.csv`: mỗi dòng là một hộp nhãn, gồm các cột image, cls, vn, short, status.
- `tong_hop_bo_sot_theo_kich_thuoc.csv`: Bảng 1 bên dưới.
- `bo_sot_VN_tu_32px_theo_lop.csv`: Bảng 2 bên dưới.

## Bảng 1. Bỏ sót theo nhóm và kích thước (cạnh ngắn, px)
|   seed | nhóm     | cạnh ngắn (px)   |   số hộp |   bỏ sót |   nhầm thương hiệu |   không phát hiện đúng (%) |
|-------:|:---------|:-----------------|---------:|---------:|-------------------:|---------------------------:|
|     42 | Việt Nam | <10              |      153 |       82 |                  1 |                       54.2 |
|     42 | Việt Nam | 10–20            |      229 |       65 |                  0 |                       28.4 |
|     42 | Việt Nam | 20–32            |      179 |       36 |                  0 |                       20.1 |
|     42 | Việt Nam | ≥32              |      402 |       34 |                  0 |                        8.5 |
|     42 | Quốc tế  | <10              |       11 |        9 |                  0 |                       81.8 |
|     42 | Quốc tế  | 10–20            |       64 |       24 |                  0 |                       37.5 |
|     42 | Quốc tế  | 20–32            |       94 |       26 |                  0 |                       27.7 |
|     42 | Quốc tế  | ≥32              |      705 |       66 |                  1 |                        9.5 |
|   2026 | Việt Nam | <10              |      153 |       71 |                  1 |                       47.1 |
|   2026 | Việt Nam | 10–20            |      229 |       74 |                  1 |                       32.8 |
|   2026 | Việt Nam | 20–32            |      179 |       36 |                  0 |                       20.1 |
|   2026 | Việt Nam | ≥32              |      402 |       37 |                  0 |                        9.2 |
|   2026 | Quốc tế  | <10              |       11 |       10 |                  0 |                       90.9 |
|   2026 | Quốc tế  | 10–20            |       64 |       18 |                  0 |                       28.1 |
|   2026 | Quốc tế  | 20–32            |       94 |       26 |                  0 |                       27.7 |
|   2026 | Quốc tế  | ≥32              |      705 |       62 |                  0 |                        8.8 |
## Bảng 2. Logo Việt Nam có cạnh ngắn từ 32 px trở lên: số hộp không phát hiện đúng theo lớp

| lớp         |   số hộp ≥32 px |   không phát hiện đúng, seed 42 |   không phát hiện đúng, seed 2026 |
|:------------|----------------:|--------------------------------:|----------------------------------:|
| thtruemilk  |              41 |                              11 |                                 7 |
| mobifone    |              19 |                               4 |                                 5 |
| canifa      |              12 |                               4 |                                 6 |
| owen        |              11 |                               4 |                                 4 |
| vinfast     |              28 |                               3 |                                 3 |
| agribank    |              25 |                               3 |                                 3 |
| bidv        |              18 |                               1 |                                 0 |
| techcombank |              18 |                               1 |                                 1 |
| yody        |              14 |                               1 |                                 1 |
| mbbank      |              27 |                               1 |                                 1 |
| vpbank      |              23 |                               1 |                                 1 |
| acb         |              24 |                               0 |                                 1 |
| bitis       |               6 |                               0 |                                 0 |
| fpt         |              19 |                               0 |                                 1 |
| sabeco      |              19 |                               0 |                                 0 |
| vietcombank |              24 |                               0 |                                 1 |
| vinamilk    |              20 |                               0 |                                 1 |
| viettel     |              12 |                               0 |                                 0 |
| vietinbank  |              19 |                               0 |                                 0 |
| vnpt        |              23 |                               0 |                                 1 |

## Ghi chú
- Tỉ lệ "không phát hiện đúng" gồm cả bỏ sót và nhầm thương hiệu. Toàn tập chỉ có 2 hộp bị nhầm thương hiệu ở mỗi seed.
- Ở logo từ 32 px trở lên, tỉ lệ của nhóm Việt Nam (8,5% / 9,2%) ngang nhóm quốc tế (9,5% / 8,8%).
- Bốn lớp có tỉ lệ cao nhất ở cỡ này là CANIFA, OWEN, MobiFone và TH true MILK. Kết quả nhất quán ở cả hai seed.
