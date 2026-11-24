# Train RIÊNG bộ Việt Nam (VN20 v6) — hướng dẫn cho thành viên

Cùng cách với đợt train riêng bộ quốc tế (FLICKR32) đã chạy: cấu hình mặc định, 50 epoch, seed 42, ảnh 640 (RF-DETR 512). **Không sửa ô nào.**

## Dữ liệu
- File: `DATA_TACH_NGUON_v6\VN20_v6_split_70_15_15_ONLY.zip` (1,3 GB). Bên trong là thư mục `VN20_v6_split_70_15_15`:
  train 1.147 ảnh / 4.320 hộp, val 244 / 906, test 245 / 898; 20 lớp; chỉ ảnh gốc, bộ chia giống hệt v6.
- Kaggle → Datasets → New Dataset → tải file zip lên (giữ nguyên, Kaggle tự giải nén) → đặt tên tùy ý, ví dụ `logovn20`.
- Nếu tài khoản đã có dataset `logoflickr32` tạo từ file `VN20_v6_split_70_15_15.zip` 3,4 GB (gồm cả hai thư mục FLICKR32 và VN20) thì **dùng luôn dataset đó**, không cần tải lại.

## Chạy
1. Kaggle → New Notebook → File → Import Notebook → chọn file `.ipynb` được giao.
2. Add Input → dataset ở trên.
3. Settings: Accelerator **GPU T4 x2**, Internet **On**.
4. **Save Version → Save & Run All (Commit)**. Có thể tắt máy.
5. Xong: Version → Output → tải `..._artifacts.zip` → gửi lại nhóm trưởng (giữ nguyên tên).

Nếu RF-DETR dừng ở ô đầu với thông báo "Restart & Run All": chạy lại Save & Run All một lần. Lỗi khác: chụp màn hình ô lỗi gửi nhóm trưởng.

| # | Notebook | Ghi chú |
|---|---|---|
| 1 | LogoSpot_vn20v6_yolov8s_640_baseline | |
| 2 | LogoSpot_vn20v6_yolov9s_640_baseline | |
| 3 | LogoSpot_vn20v6_yolov10s_640_baseline | |
| 4 | LogoSpot_vn20v6_yolo11s_640_baseline | |
| 5 | LogoSpot_vn20v6_yolo26s_640_baseline | |
| 6 | LogoSpot_vn20v6_rtdetr-l_640_baseline | lâu nhất trong nhóm Ultralytics |
| 7 | LogoSpot_vn20v6_rfdetr-s_512_baseline | dùng 1 GPU, lâu nhất (~1,5–2 giờ) |

Thời gian: khoảng 1/2 thời gian baseline cùng mô hình trên bộ gộp (YOLO ~20–35 phút/lượt). Mỗi tài khoản chạy được 2 phiên cùng lúc.
Không bật EVAL_TEST (đã để False).
