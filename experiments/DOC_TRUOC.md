# training\logospot_v6 — sơ đồ thư mục (sắp xếp lại 11/11/2026)

Thứ tự theo các bước thí nghiệm trong báo cáo. Mỗi thư mục: `notebook\` (file chạy trên Kaggle + script tạo notebook) và `ket_qua\` (file `*_artifacts.zip` tải về).

| Thư mục | Nội dung | Mục báo cáo |
|---|---|---|
| `01_baseline_640` | 7 mô hình ở cấu hình mặc định, 640 px (RF-DETR 512), v6; `_tong_hop` = bảng/biểu đồ so sánh | 3.2 |
| `02_do_phan_giai` | YOLO11s/YOLO26s @1024, @1280; RT-DETR-L @1024; `notebook_chua_chay` = tinh chỉnh RT-DETR (R1, R2) không chạy | 3.3 |
| `03_tinh_chinh_E0-E5` | Tinh chỉnh YOLO26s @1280 (E1–E5, seed 2026 cho E0/E5); `_phan_tich` = phân tích lỗi, AP theo lớp | 3.4.1–3.4.2, 3.5, 3.6 |
| `04_kien_truc_K1_K2` | Đầu dò P2 (K1), Coordinate Attention (K2) | 3.4.3 |
| `05_E6_NWD` | E6 = E5 + loss NWD, 2 seed, trên v6 | 3.4.3 |
| `06_RQ4_giam_chat_luong` | A0/A1 (augmentation giảm chất lượng ảnh) | 3.7.3 |
| `07_E7_bo_sung_du_lieu` | `cong_cu_copy_paste` (công cụ + KQ1, KQ2), `thu_so_bo_copy_paste` (lượt thử chỉ copy-paste), `E7_tren_v6` (E7 chính thức trên v6) | 3.4.4 |
| `08_v6_1_E6_E7_test_SAHI` | `du_lieu_v6_1` (overlay + notebook tạo data), `notebook`, `ket_qua_val` (E6/E7 × 2 seed), `ket_qua_test`, `SAHI` | 3.4.4, 3.7.1, 3.7.4 |
| `09_gop_vs_train_rieng` | `QT_flickr32`, `VN20`, `VN20_doi_chung_lr`, `so_sanh` (file dự đoán + CSV + script chấm); `notebook_cu_loc_tu_bo_gop` = bản notebook cũ, không dùng | (chưa đưa vào báo cáo) |
| `10_YOLO11s_chuoi` | YOLO11s @1280: E5 (v6), E6/E7 (v6.1), 2 seed | (đang chạy) |
| `99_khong_dung_trong_bao_cao` | Notebook train trên ô 640 + SAHI (hướng không theo) | – |

Việc di chuyển ghi trong `_sap_xep_20261111.py` (cột trái = đường dẫn cũ). Không file nào bị xóa.
Lưu ý: một số script cũ (`build_*.py`, `dong_goi_*.py`, `sosanh_*.py`) còn ghi đường dẫn cũ bên trong; cần sửa đường dẫn nếu chạy lại.
