# SAHI-lọc cho YOLO26s E7 (v6.1) — 09-10/11/2026

- Chạy trên CPU (container), ultralytics 8.4.174, sahi 0.14.0 (chỉ dùng hàm cắt ô get_slice_bboxes).
- run_raw.py / run_raw2.py: suy luận ảnh đầy đủ 1280 + ô 640 (chồng 25%) phóng lên 1280 trên validation; run_test.py: như trên cho test.
- merge.py: gộp; cấu hình chọn = S1280_nms_f64 (từ ô chỉ giữ hộp cạnh dài ≤ 64 px, không chạm biên trong ô; NMS theo lớp IoU 0,6; top-100).
- SAHI_QUYET_DINH_TRUOC_TEST.json: quy tắc nhận ghi lúc 22:48 09/11, TRƯỚC khi chạy test.
- res_*.json: kết quả pycocotools (2f = val seed42, 026f = val seed2026, est42f/est2026f = test).
- boot.py / boot2.py: bootstrap theo group_id (1.000 lần); thr.py: chọn ngưỡng prototype trên val.
- hinh_3_3_E7_v6_1.png: Hình 3.3 trong báo cáo (fig32.py).
