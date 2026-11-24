# LogoSpot: nhận diện logo thương hiệu trong ảnh tự nhiên

Mã nguồn, notebook, cấu hình và số liệu của đồ án môn học *Thị giác máy tính và ứng dụng* (Nhóm 02, Trường Đại học Công nghiệp TP. Hồ Chí Minh, 2026). Đề tài phát hiện logo của 52 thương hiệu: 32 thương hiệu quốc tế từ FlickrLogos-47 và 20 thương hiệu Việt Nam do nhóm tự thu thập và gán nhãn.

Repo **không chứa ảnh**. Ảnh FlickrLogos-47, ảnh web của thương hiệu Việt Nam và ảnh Google Maps dùng cho RQ2 không được phân phối lại; repo chỉ gồm manifest, nhãn do nhóm gán, mã và kết quả.

## Kết quả chính

Cấu hình cuối: YOLO26s, ảnh 1280px, tinh chỉnh E7 (SGD, scale 0,7, hàm mất mát hộp có NWD, thêm dữ liệu cho lớp Việt Nam yếu), suy luận kèm SAHI-lọc. Tập test LogoSpot v6.1 (580 ảnh, 1.818 hộp), pycocotools, trung bình hai seed:

| Cấu hình | mAP@0.5:0.95 | mAP@0.5 | AP-small | Độ trễ T4 (trung vị) |
|---|---|---|---|---|
| E7, suy luận một lượt | 0,734 | 0,892 | 0,460 | 37,8 ms |
| E7 + SAHI-lọc | 0,751 | 0,910 | 0,527 | 272,7 ms |

Chi tiết ở Chương 3 của báo cáo.

## Cấu trúc

```
data/
  v6/              metadata LogoSpot v6: manifest.csv, classes.txt, data.yaml, ánh xạ lớp,
                   groups.json (group_id), DATASET_LOCK_V6.json, SHA256SUMS.txt, script dựng dữ liệu
  v6_1_overlay/    phần khác của v6.1 so với v6: nhãn Việt Nam đã rà soát, manifest, tệp khóa,
                   CHANGELOG, script tạo v6.1
  e7_bo_sung/      manifest và nhãn 379 ảnh thật bổ sung cho E7 (chỉ vào train)
  e7_copy_paste/   manifest và nhãn ảnh copy-paste của E7
experiments/       notebook Kaggle, script và kết quả, xếp theo thứ tự thí nghiệm
prototype/         ứng dụng web FastAPI + HTML, kiểm thử, đo độ trễ
```

| Thư mục `experiments/` | Nội dung | Mục báo cáo |
|---|---|---|
| `01_baseline_640` | 7 detector ở cấu hình mặc định, 640px (RF-DETR-S 512px) | 3.2 |
| `02_do_phan_giai` | YOLO11s, YOLO26s ở 1024/1280px; RT-DETR-L 1024px | 3.3 |
| `03_tinh_chinh_E0-E5` | Tinh chỉnh YOLO26s 1280px E0-E5; phân tích lỗi, AP theo lớp | 3.4.1-3.4.2, 3.5, 3.6 |
| `04_kien_truc_K1_K2` | Đầu dò P2 (K1), Coordinate Attention (K2) | 3.4.3 |
| `05_E6_NWD` | E6 = E5 + hàm mất mát NWD | 3.4.4 |
| `06_RQ4_giam_chat_luong` | Augmentation giảm chất lượng ảnh A0/A1 | 3.7.3 |
| `07_E7_bo_sung_du_lieu` | Công cụ copy-paste và E7 trên v6 | 3.4.4 |
| `08_v6_1_E6_E7_test_SAHI` | E6/E7 trên v6.1, chấm test, SAHI-lọc, đo độ trễ | 3.4.4, 3.7.1, 3.7.4, 3.8 |
| `09_gop_vs_train_rieng` | Một mô hình chung 52 lớp so với mô hình riêng từng nhóm | 3.2 (Bảng 3.4) |
| `10_YOLO11s_chuoi` | YOLO11s qua cùng chuỗi tinh chỉnh | 3.4.4 (Bảng 3.10) |
| `11_RQ2_ngoai_nguon` | Ảnh thực tế tại Việt Nam (RQ2): metadata, script chấm | 3.7.2 |
| `12_bo_sung_sau_kiem_tra` | Đồng thuận gán nhãn, làm mờ có kiểm soát, so sánh trên test, bỏ sót theo kích thước | 2.4, 3.6, 3.7 |
| `13_cai_tien_mo_hinh` | Thử nghiệm cải tiến sau E7 (K3-K7, E8a-E8c), quy tắc nhận ghi trước | 3.4.5 |

Một số script cũ còn ghi đường dẫn tuyệt đối trên máy của nhóm (`D:\IUH\TGMT\Đồ án\...`); cần sửa đường dẫn trước khi chạy lại.

## Tái lập

1. **Môi trường.** Python 3.13, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.174, rfdetr 1.11.2, pycocotools. Huấn luyện trên Kaggle Notebook (2×Tesla T4), đo tốc độ trên 1×T4.
2. **Dữ liệu.** Tải FlickrLogos-47 từ nguồn chính thức và ảnh Việt Nam theo `source_path`/nguồn trong manifest. Dựng LogoSpot v6 bằng `data/v6/provenance/build_v6.py`, áp phần `data/v6_1_overlay/` để có v6.1, rồi kiểm tra bằng `SHA256SUMS.txt` và tệp `DATASET_LOCK_*.json`. Bộ chia train/validation/test theo `group_id` (seed 42) được giữ nguyên.
3. **Huấn luyện E7.** Notebook `experiments/08_v6_1_E6_E7_test_SAHI/notebook/LogoSpot_v6_1_yolo26s_1280_e7_seed{42,2026}.ipynb`: YOLO26s khởi tạo từ trọng số COCO, 1280px, 50 epoch, batch 16, SGD lr0 0,01, scale 0,7, NWD; chọn checkpoint có mAP@0.5:0.95 validation cao nhất.
4. **Đánh giá và SAHI-lọc.** `experiments/08_v6_1_E6_E7_test_SAHI/SAHI/` (`run_raw2.py`, `merge.py`, `ev.py`, `boot.py`). SAHI-lọc: ô 640×640px chồng 25%, mỗi ô phóng lên 1280px, từ các ô chỉ giữ hộp có cạnh dài không quá 64px và không chạm biên trong của ô, gộp với ảnh đầy đủ bằng NMS (IoU 0,6). Quyết định được ghi trước khi mở test trong `SAHI_QUYET_DINH_TRUOC_TEST.json`.
5. **Prototype.** Xem `prototype/README.md`. Tóm tắt (PowerShell):

```powershell
cd prototype
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
$env:LOGOSPOT_WEIGHTS = "<đường dẫn>\e7_seed2026_best.pt"
$env:LOGOSPOT_SHA256  = "98ab54dc3de2800f97aef354b54209bdca8df72b671d9c5027466e49d7e0cdf4"
$env:LOGOSPOT_DEVICE  = "0"   # "cpu" nếu không có GPU
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

Mở http://127.0.0.1:8000. Ngưỡng hiển thị đã khóa: 0,445 (một lượt), 0,60 (SAHI-lọc). Khi chạy trên GPU cần tắt TF32 để kết quả khớp với luồng đánh giá.

## Trọng số và tệp lớn

Checkpoint `e7_seed2026_best.pt` (20 MB, SHA-256 `98ab54dc…cdf4`) và gói dự đoán COCO trên validation/test (các tệp trên 1 MB) được đính kèm ở mục **Releases** của repo.

## Giấy phép

Mã nguồn theo giấy phép MIT (`LICENSE`). Nhãn của 20 thương hiệu Việt Nam do nhóm gán, dùng cho mục đích nghiên cứu và học tập. Logo và tên thương hiệu thuộc về chủ sở hữu tương ứng. FlickrLogos-47 tuân theo điều khoản của bộ dữ liệu gốc.

## Nhóm thực hiện

Nhóm 02, GVHD TS. Lê Thị Vĩnh Thanh: Khưu Minh Nhật (nhóm trưởng), Phan Trần Thảo Vy, Ngô Thành Long, Trần Đăng Khoa, Nguyễn Phú Sang, Lê Thanh Phong.
