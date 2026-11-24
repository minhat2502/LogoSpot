# Nguồn số liệu Bảng IV (bài báo) và Bảng 3.5 (khóa luận) – AP theo nhóm và tốc độ

Validation v6 (580 ảnh, 1.780 hộp), seed 42. Đọc tự động từ `metrics_val.json` và `latency_params.json` trong từng tệp zip kết quả.
- Ult = bộ đánh giá Ultralytics (khóa `ultralytics.mAP50_95_quoc_te`, `ultralytics.mAP50_95_VN`).
- coco = pycocotools (khóa `coco.quoc_te.AP`, `coco.VN.AP`, `coco.all.AP_small`).
- Tốc độ: Tesla T4, FP32, batch 1, 50 lượt khởi động, 200 lượt đo, trung vị độ trễ toàn luồng (gồm tiền xử lý, suy luận, hậu xử lý; ảnh nạp sẵn trong RAM). FPS = 1000 / trung vị.

| Mô hình | Ảnh vào | mAP@0.5 (Ult) | AP (Ult) | AP-small (coco) | AP QT (Ult) | AP VN (Ult) | AP QT (coco) | AP VN (coco) | Độ trễ trung vị (ms) | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11s | 640 | 0.7989 | 0.6290 | 0.2806 | 0.7361 | 0.4578 | 0.7365 | 0.4500 | 12.1 | 82.8 |
| YOLO26s | 640 | 0.7923 | 0.6280 | 0.2970 | 0.7385 | 0.4512 | 0.7418 | 0.4558 | 13.3 | 75.1 |
| RT-DETR-L | 640 | 0.8477 | 0.6731 | 0.3467 | 0.7647 | 0.5265 | 0.7645 | 0.5265 | 68.0 | 14.7 |
| YOLO11s | 1024 | 0.8356 | 0.6643 | 0.3279 | 0.7473 | 0.5316 | 0.7435 | 0.5202 | 20.1 | 49.8 |
| YOLO11s | 1280 | 0.8478 | 0.6719 | 0.3739 | 0.7427 | 0.5586 | 0.7397 | 0.5574 | 30.3 | 33.0 |
| YOLO26s | 1024 | 0.8438 | 0.6755 | 0.3721 | 0.7612 | 0.5384 | 0.7580 | 0.5323 | 27.4 | 36.4 |
| YOLO26s | 1280 | 0.8546 | 0.6817 | 0.4151 | 0.7497 | 0.5729 | 0.7551 | 0.5674 | 40.9 | 24.5 |
| RT-DETR-L | 1024 | 0.8862 | 0.7124 | 0.4054 | 0.7889 | 0.5899 | 0.7887 | 0.5891 | 139.0 | 7.2 |

Nhận xét: với RT-DETR-L 640 px, AP nhóm theo hai bộ đánh giá lệch nhau dưới 0,0002 (0,7647 so với 0,7645; 0,5265 so với 0,5265), nên khi làm tròn 3 chữ số thì trùng với Bảng III. Số trong Bảng IV đúng là số của Ultralytics.

## Tệp nguồn
- YOLO11s 1024: `02_do_phan_giai/ket_qua/yolo11s_1024.zip` (chỉ có trong Bảng 3.5 khóa luận)
- YOLO11s 640: `01_baseline_640/ket_qua/yolov11s.zip → yolo11s_v6_default_seed42_full_20261102_182159`
- YOLO26s 640: `01_baseline_640/ket_qua/yolov26s.zip → yolo26s_v6_default_seed42_full_20261102_175624`
- RT-DETR-L 640: `01_baseline_640/ket_qua/rtdetr-l.zip → rtdetr-l_v6_default_seed42_full_20261103_031218`
- YOLO11s 1280: `02_do_phan_giai/ket_qua/yolo11s_1280.zip → yolo11s_v6_default_seed42_full_20261103_074312`
- YOLO26s 1024: `02_do_phan_giai/ket_qua/yolo26s_1024.zip → yolo26s_v6_default_seed42_full_20261103_041134`
- YOLO26s 1280: `02_do_phan_giai/ket_qua/yolo26s_1280.zip → yolo26s_v6_default_seed42_full_20261103_074351`
- RT-DETR-L 1024: `02_do_phan_giai/ket_qua/rtdetr-l_1024.zip → rtdetr-l_v6_img1024_b8_sc0.5_seed42_full_20261109_212802`
