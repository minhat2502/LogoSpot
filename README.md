<div align="center">

# 🔎 LogoSpot

**Nhận diện logo 52 thương hiệu (32 quốc tế + 20 Việt Nam) trong ảnh tự nhiên**
YOLO26s ở 1280 px + suy luận cắt ô **SAHI-lọc** · web demo FastAPI chạy bằng một lệnh Docker

<p>
  <img src="https://img.shields.io/badge/Detector-YOLO26s%20%40%201280px-007ACC?style=for-the-badge" alt="YOLO26s" />
  <img src="https://img.shields.io/badge/Test%20AP-0.751%20(SAHI--l%E1%BB%8Dc)-brightgreen?style=for-the-badge" alt="AP" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Run-Docker%20Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge" alt="MIT" />
</p>

Đồ án môn *Thị giác máy tính và ứng dụng* · Nhóm 02 · Trường ĐH Công nghiệp TP. Hồ Chí Minh · 2026

</div>

---

Dự án phát hiện logo thương hiệu trong ảnh đời thực: biển hiệu, bao bì, đồng phục, mặt tiền cửa hàng. Điểm khó là logo **nhỏ** và **thương hiệu Việt Nam** (ít dữ liệu hơn bộ quốc tế). Repo gồm mã, notebook, nhãn do nhóm gán, kết quả và một web demo.

<p align="center"><img src="docs/figures/nhan_dien.png" width="900" alt="Giao diện LogoSpot" /></p>

> **Điểm riêng của dự án**
> 1. **Ghi trước, chấm sau.** Mọi quy tắc nhận/loại cải tiến được ghi vào tệp JSON *trước khi* mở tập test; số lần dùng test được khai báo.
> 2. **Báo cả kết quả không giữ.** Các thay đổi không giúp ích được liệt kê cùng lý do (mục 3), không chỉ kể thành công.
> 3. **Demo đo được độ chính xác, không chỉ độ trễ.** Trang Theo dõi chấm đúng/sai/bỏ sót trên ảnh mẫu có nhãn và luôn ghi *"điểm tin cậy không phải độ chính xác"*.

```mermaid
flowchart LR
    A[Ảnh tải lên] --> B[Giải mã + chuẩn hóa EXIF]
    B --> C{Chế độ}
    C -->|Một lượt| D[YOLO26s 1280 px]
    C -->|SAHI-lọc| E[Ảnh đầy đủ + ô 640 px<br/>chỉ giữ logo nhỏ từ ô]
    D --> F[NMS theo lớp]
    E --> F
    F --> G[Ngưỡng 0,445 / 0,60]
    G --> H[Hộp + thương hiệu<br/>+ điểm tin cậy + độ trễ]
```

## 📑 Mục lục
1. [Kết quả](#1--kết-quả)
2. [Dữ liệu](#2--dữ-liệu)
3. [Hành trình cải tiến](#3--hành-trình-cải-tiến)
4. [Kỷ luật thí nghiệm](#4--kỷ-luật-thí-nghiệm)
5. [SAHI-lọc và đánh đổi độ trễ](#5--sahi-lọc-và-đánh-đổi-độ-trễ)
6. [Chạy prototype](#6--chạy-prototype)
7. [Cấu trúc repo](#7--cấu-trúc-repo)
8. [Tái lập](#8--tái-lập)
9. [Trọng số, giấy phép, nhóm](#9--trọng-số-giấy-phép-nhóm)

## 1. 📊 Kết quả

Tập test LogoSpot v6.1 (580 ảnh, 1.818 hộp), pycocotools, trung bình hai seed:

| | Một lượt | **SAHI-lọc** |
|---|:---:|:---:|
| mAP@0.5:0.95 | 0,734 | **0,751** |
| mAP@0.5 | 0,892 | **0,910** |
| AP-small | 0,460 | **0,527** |
| Thương hiệu Việt Nam | 0,644 | **0,686** |
| Thương hiệu quốc tế | 0,790 | 0,791 |
| Độ trễ trung vị (T4) | 37,8 ms | 272,7 ms |

![So sánh một lượt và SAHI-lọc](docs/figures/so_sanh_sahi.png)

SAHI-lọc giúp nhiều nhất ở **logo nhỏ** (+0,067) và **thương hiệu Việt Nam** (+0,042); thương hiệu quốc tế gần như không đổi. Khoảng cách quốc tế – Việt Nam vẫn còn khoảng 0,10 AP.

## 2. 🗂️ Dữ liệu

![Các phiên bản dữ liệu](docs/figures/phien_ban_du_lieu.png)

- **32 lớp quốc tế:** từ FlickrLogos-47.
- **20 lớp Việt Nam** do nhóm thu thập và gán nhãn: ACB, Agribank, BIDV, MB Bank, Techcombank, Vietcombank, VietinBank, VPBank, FPT, MobiFone, Viettel, VNPT, Bitis, Canifa, Owen, Yody, Sabeco, VinFast, Vinamilk, TH true MILK.
- Chia train/val/test **theo `group_id`** (seed 42) để ảnh gần giống nhau không rò rỉ giữa các tập.
- v6.1 là bản dùng cho cấu hình cuối: rà soát lại toàn bộ nhãn Việt Nam (khung sát mép, thêm logo sót, tách biểu tượng và chữ).

> Repo **không chứa ảnh**. Ảnh FlickrLogos-47 và ảnh web của thương hiệu không được phân phối lại; chỉ có manifest, nhãn do nhóm gán, mã và kết quả.

### Gộp 52 lớp hay huấn luyện riêng hai bộ?

Để kiểm tra việc gộp hai bộ dữ liệu có làm giảm kết quả không, mỗi detector được huấn luyện thêm hai lần, mỗi lần **chỉ trên một bộ**: 32 lớp quốc tế (FlickrLogos-47) và 20 lớp Việt Nam. Sau đó chấm trên đúng phần validation tương ứng và so với mô hình gộp 52 lớp. Cấu hình mặc định, 640 px (RF-DETR-S 512 px), seed 42, pycocotools, validation v6.

**Nhóm quốc tế** (336 ảnh val, lớp 1–32), mAP@0.5:0.95:

| Mô hình | Gộp 52 lớp | Riêng 32 lớp | Chênh (riêng − gộp) |
|---|:---:|:---:|:---:|
| YOLO11s | 0,737 | 0,730 | −0,007 |
| YOLO26s | 0,742 | 0,743 | +0,001 |
| RT-DETR-L | 0,765 | 0,763 | −0,002 |
| RF-DETR-S | 0,724 | 0,731 | +0,007 |

**Nhóm Việt Nam** (244 ảnh val, 20 lớp), mAP@0.5:0.95:

| Mô hình | Gộp 52 lớp | Riêng 20 lớp (lr tự động) | Riêng 20 lớp (cùng lr với gộp) |
|---|:---:|:---:|:---:|
| YOLOv8s | 0,429 | 0,456 (+0,026) | 0,437 (+0,008) |
| YOLOv9s | 0,445 | 0,469 (+0,025) | 0,436 (−0,008) |
| YOLOv10s | 0,455 | 0,470 (+0,016) | 0,452 (−0,003) |
| YOLO11s | 0,450 | 0,475 (+0,024) | 0,458 (+0,007) |
| YOLO26s | 0,456 | 0,480 (+0,024) | – |
| RT-DETR-L | 0,527 | 0,529 (+0,002) | – |
| RF-DETR-S | 0,430 | 0,458 (+0,028) | – |

**Kết luận:**
- Nhóm quốc tế: gộp hay riêng gần như bằng nhau (chênh trong khoảng ±0,007).
- Nhóm Việt Nam: mô hình riêng cao hơn khoảng 0,02 ở cấu hình mặc định, nhưng phần lớn là do **learning rate**, không phải do gộp. Ultralytics tự chọn lr theo số lớp (AdamW 0,01/(4 + số lớp)): mô hình gộp nhận 1,79·10⁻⁴, mô hình riêng Việt Nam nhận 4,17·10⁻⁴. Khi huấn luyện mô hình riêng với **cùng lr của mô hình gộp** (thí nghiệm đối chứng, 4 mô hình YOLO), chênh lệch chỉ còn −0,008 đến +0,008. RT-DETR-L cũng chỉ chênh +0,002. Ngoại lệ là RF-DETR-S (+0,028): mô hình này dùng lr cố định, và số liệu gộp lấy từ bảng sàng lọc chứ không ghép cặp từng ảnh, nên chưa giải thích được bằng lr.
- Vì vậy nhóm dùng **một mô hình chung 52 lớp**: chỉ cần chạy một lần trên mỗi ảnh và không phải biết trước ảnh thuộc nhóm nào.

Mã và số liệu: `experiments/09_gop_vs_train_rieng/` (script chấm `so_sanh/sosanh_*.py`, bảng `so_sanh/so_sanh_gop_vs_rieng_*.csv`).

## 3. 🧭 Hành trình cải tiến

![mAP qua các bước cải tiến](docs/figures/chuoi_cai_tien.png)

| Bước | Thay đổi | mAP@0.5:0.95 (val) | Δ |
|---|---|:---:|:---:|
| Cơ sở | YOLO26s, 640 px, cấu hình mặc định | 0,628 | |
| E0 | Tăng lên 1280 px | 0,686 | +0,058 |
| E5 | SGD, scale 0,7 | 0,702 | +0,016 |
| E6 | Hàm mất mát hộp có NWD | 0,704 | +0,003 |
| E6 (v6.1) | Nhãn v6.1 (đổi nhãn, không so sánh trực tiếp với dòng trên) | 0,717 | |
| E7 | Thêm 493 ảnh cho lớp Việt Nam yếu | 0,723 | +0,006 |
| Suy luận | SAHI-lọc (trên test, mục 1) | 0,734 → 0,751 | +0,017 |

Phần lớn mức tăng đến từ **độ phân giải** và **cắt ô khi suy luận**: cả hai làm logo nhỏ to hơn trong ảnh đầu vào. Các kiến trúc/loss thêm vào chỉ cho mức tăng nhỏ.

**Đã thử nhưng không giữ:** E1, E2, E2b, E3, K1 (đầu dò P2), K2 (Coordinate Attention), A1 (augmentation giảm chất lượng), SAHI gộp NMM. Chẩn đoán và số liệu nằm trong `experiments/`.

## 4. 🔒 Kỷ luật thí nghiệm

- **Quy tắc ghi trước.** Ví dụ `SAHI_QUYET_DINH_TRUOC_TEST.json` (ghi lúc 22:48 ngày 09/11, trước khi chấm test) và `QUY_TAC_NHAN_CAI_TIEN.json` cho vòng cải tiến sau E7 (ngưỡng nhận: trung bình hai seed ≥ E7 + 0,005, thương hiệu Việt Nam không giảm, không seed nào thấp hơn E7).
- **Khai báo số lần dùng test.** Test đã được dùng hai lần cho E7; được ghi rõ trong báo cáo, không mở thêm.
- **Khóa dữ liệu.** `SHA256SUMS.txt` và `DATASET_LOCK_*.json` cho từng phiên bản.
- **Khóa checkpoint.** `e7_seed2026_best.pt` có SHA-256 `98ab54dc…cdf4`; server từ chối nạp nếu không khớp.
- **Ngoại lệ được ghi nhận.** Khi chọn E6/E7 ngoài quy tắc ghi trước (ví dụ E7: Việt Nam +0,022, mAP +0,006, AP-small −0,003) thì nêu rõ là ngoại lệ.

## 5. ⚖️ SAHI-lọc và đánh đổi độ trễ

SAHI-lọc: ô 640×640 px chồng 25%, mỗi ô phóng lên 1280 px; từ các ô **chỉ giữ hộp có cạnh dài ≤ 64 px và không chạm biên trong của ô**, rồi gộp với kết quả ảnh đầy đủ bằng NMS theo lớp (IoU 0,6). Cách lọc này tránh việc logo lớn bị cắt đôi giữa hai ô.

| Thiết bị | Một lượt (trung vị / P95) | SAHI-lọc (trung vị / P95) |
|---|:---:|:---:|
| Tesla T4 | 37,8 / 54,1 ms | 272,7 / 739,8 ms |
| RTX 3060 Laptop (TF32 tắt) | 40,8 / 85,3 ms | 199,0 / 838,3 ms |

![Độ trễ suy luận](docs/figures/do_tre.png)

Prototype có chế độ **Tự động**: dùng SAHI-lọc, nhưng chuyển về một lượt khi cạnh dài của ảnh vượt 2.048 px (GPU) hoặc 1.440 px (CPU) để giữ độ trễ.

## 6. 🐳 Chạy prototype

Prototype là một ứng dụng web: backend FastAPI phục vụ luôn giao diện HTML, nên **chỉ cần chạy một tiến trình rồi mở trình duyệt**.

### 6.1. Yêu cầu
- **Docker Desktop** (WSL2) cho cách chạy khuyên dùng. Dùng GPU thì cần driver NVIDIA mới; không có GPU thì chạy bản CPU.
- Checkpoint `e7_seed2026_best.pt` ở [Release v1.0](https://github.com/minhat2502/LogoSpot/releases/tag/v1.0) (SHA-256 `98ab54dc…cdf4`).
- Máy đã kiểm thử: RTX 3060 Laptop 6 GB, driver 576. Image build lần đầu mất vài chục phút do tải PyTorch.

### 6.2. Cách 1: Docker Compose (khuyên dùng)

```powershell
git clone https://github.com/minhat2502/LogoSpot.git
cd LogoSpot/prototype
# Tải e7_seed2026_best.pt từ Release v1.0, đặt vào thư mục prototype/weights/
docker compose up --build
```

Khi `docker compose ps` báo `healthy`, mở http://localhost:8000. Dừng bằng `Ctrl+C` hoặc `docker compose down`. Không có GPU thì dùng bản CPU:

```powershell
docker compose --profile cpu up --build logospot-cpu
```

Cổng 8000 bị chiếm: đặt cổng khác bằng biến môi trường (hoặc ghi `LOGOSPOT_PORT=8008` vào tệp `prototype/.env`), rồi mở đúng cổng đó.

```powershell
$env:LOGOSPOT_PORT = "8008"
docker compose up
```

Image chỉ gồm mã và thư viện. Checkpoint, ảnh mẫu (`prototype/anh_mau_demo/`, nếu có) và nhật ký (`prototype/ket_qua/nhat_ky_demo/`) được gắn từ máy thật.

### 6.3. Cách 2: không dùng Docker (PowerShell, Python 3.11)

```powershell
cd prototype
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

$env:LOGOSPOT_WEIGHTS = "<đường dẫn>\e7_seed2026_best.pt"
$env:LOGOSPOT_SHA256  = "98ab54dc3de2800f97aef354b54209bdca8df72b671d9c5027466e49d7e0cdf4"
$env:LOGOSPOT_DEVICE  = "0"      # "cpu" nếu không có GPU (không tự chuyển)
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

| Biến môi trường | Ý nghĩa |
|---|---|
| `LOGOSPOT_WEIGHTS` | Đường dẫn checkpoint |
| `LOGOSPOT_SHA256` | SHA-256 mong đợi; sai thì server từ chối nạp |
| `LOGOSPOT_DEVICE` | `0` (GPU) hoặc `cpu` |
| `LOGOSPOT_PORT` | Cổng trên máy thật khi chạy Docker (mặc định 8000) |

### 6.4. Cách dùng

| Địa chỉ | Trang |
|---|---|
| `/` | **Nhận diện**: tải ảnh hoặc chọn ảnh mẫu có nhãn, chọn chế độ Tự động, SAHI-lọc hoặc Một lượt |
| `/monitor` | **Theo dõi**: số liệu cả buổi, tự làm mới mỗi 2 giây |
| `/docs` | Tài liệu API (FastAPI), gọi thử trực tiếp |

1. Mở trang Nhận diện, chọn ảnh (JPEG/PNG/WebP, ≤ 10 MiB, cạnh dài ≤ 4.096 px) rồi bấm **Nhận diện logo**. Kết quả gồm hộp, thương hiệu, điểm tin cậy và độ trễ (giải mã, suy luận, toàn luồng).
![Trang Nhận diện](docs/figures/nhan_dien.png)

*Ảnh nhóm tự chụp (2.085 × 1.539 px), chế độ SAHI-lọc trên RTX 3060: 4 logo, 15 ô cắt, 567 ms phía máy chủ. Chế độ Tự động sẽ chạy một lượt cho ảnh này vì cạnh dài vượt 2.048 px (khoảng 60 ms).*

2. Muốn chấm độ chính xác, chọn một **ảnh mẫu có nhãn** trong danh sách (24 ảnh lấy ngẫu nhiên seed 2026 từ test v6.1, 12 Việt Nam và 12 quốc tế). Trang vẽ cả hộp nhãn đúng lẫn hộp dự đoán và tính số đúng, sai, bỏ sót (cùng lớp, IoU ≥ 0,5).
3. Sang trang Theo dõi để xem số liệu cộng dồn. Bấm **Đặt lại số liệu** trước khi bắt đầu buổi trình chiếu.

![Trang Theo dõi](docs/figures/theo_doi.png)

Trang Theo dõi tổng hợp: số ảnh, số lỗi, số logo theo thương hiệu, độ trễ trung vị/P95/lớn nhất kèm biểu đồ, chế độ thực dùng, P/R cộng dồn trên ảnh mẫu, và thông tin mô hình (checkpoint, SHA-256, thiết bị, VRAM). Số liệu giữ trong bộ nhớ và ghi nhật ký JSONL, **không cần Prometheus/Grafana hay cơ sở dữ liệu**; ảnh tải lên không được lưu.

> ⚠️ **Điểm tin cậy không phải độ chính xác.** Ảnh tải lên không có nhãn nên không tính được độ chính xác riêng; trang hiển thị AP đã đo trên test v6.1 làm tham chiếu.

### 6.5. API

| Endpoint | Chức năng |
|---|---|
| `GET /api/health` | Trạng thái mô hình, SHA-256, thiết bị, AP tham chiếu |
| `POST /api/predict` | Nhận ảnh (hoặc `sample_id`) và `mode`: `auto`, `sahi`, `single` |
| `GET /api/samples` | Danh sách ảnh mẫu có nhãn |
| `GET /api/metrics` | Số liệu cả buổi trình chiếu |
| `POST /api/metrics/reset` | Đặt lại số liệu |

Ví dụ (trên PowerShell dùng `curl.exe`): `curl -F "file=@anh.jpg" -F "mode=auto" http://localhost:8000/api/predict`. Ngưỡng hiển thị đã khóa: 0,445 (một lượt), 0,60 (SAHI-lọc). Ảnh vượt giới hạn bị từ chối, không bị thu nhỏ.

### 6.6. Kiểm thử và xử lý sự cố

Kiểm thử bằng mô hình giả (không cần checkpoint, không đo độ chính xác hay tốc độ), chạy trong môi trường `.venv` ở Cách 2:

```powershell
cd prototype
python -m pytest tests -q
```

| Hiện tượng | Cách xử lý |
|---|---|
| `port is already allocated` | Cổng đang bị chiếm: tắt tiến trình đó hoặc đặt `LOGOSPOT_PORT` (mục 6.2) |
| `/api/health` trả 503 | Xem trường lỗi: thiếu checkpoint, sai SHA-256, hoặc không có GPU. Kiểm tra tệp trong `prototype/weights/` |
| Chạy Docker nhưng không thấy GPU | Cập nhật driver NVIDIA, bật WSL2 trong Docker Desktop, hoặc dùng `--profile cpu` |
| Ảnh đầu tiên chậm bất thường | Lượt chạy đầu có khởi động lạnh. Chạy một ảnh bỏ đi rồi bấm **Đặt lại số liệu** |
| Danh sách ảnh mẫu trống | Thư mục `anh_mau_demo/` không được phân phối. Tạo bằng `tao_anh_mau_demo.py` nếu có dữ liệu; các chức năng khác vẫn chạy |

Chi tiết kỹ thuật và kiểm thử tích hợp: [`prototype/README.md`](prototype/README.md).

## 7. 🧱 Cấu trúc repo

```
data/
  v6/              manifest.csv, classes.txt, data.yaml, groups.json, DATASET_LOCK_V6.json,
                   SHA256SUMS.txt, script dựng dữ liệu
  v6_1_overlay/    phần khác của v6.1 so với v6 (nhãn Việt Nam đã rà soát, CHANGELOG, script)
  e7_bo_sung/      manifest và nhãn 379 ảnh thật bổ sung cho E7 (chỉ vào train)
  e7_copy_paste/   manifest và nhãn ảnh copy-paste của E7
experiments/       notebook Kaggle, script và kết quả theo thứ tự thí nghiệm
prototype/         web demo FastAPI + HTML, Dockerfile, docker-compose.yml, kiểm thử, đo độ trễ
docs/figures/      biểu đồ minh họa trong README
```

| `experiments/` | Nội dung |
|---|---|
| `01_baseline_640` | 7 detector ở cấu hình mặc định, 640 px (RF-DETR-S 512 px) |
| `02_do_phan_giai` | YOLO11s, YOLO26s ở 1024/1280 px; RT-DETR-L 1024 px |
| `03_tinh_chinh_E0-E5` | Tinh chỉnh YOLO26s 1280 px, phân tích lỗi, AP theo lớp |
| `04_kien_truc_K1_K2` | Đầu dò P2 (K1), Coordinate Attention (K2) |
| `05_E6_NWD` | E6 = E5 + hàm mất mát NWD |
| `06_RQ4_giam_chat_luong` | Augmentation giảm chất lượng ảnh A0/A1 |
| `07_E7_bo_sung_du_lieu` | Công cụ copy-paste và E7 trên v6 |
| `08_v6_1_E6_E7_test_SAHI` | E6/E7 trên v6.1, chấm test, SAHI-lọc, đo độ trễ |
| `09_gop_vs_train_rieng` | Một mô hình 52 lớp so với mô hình riêng từng nhóm |
| `10_YOLO11s_chuoi` | YOLO11s qua cùng chuỗi tinh chỉnh |
| `11_RQ2_ngoai_nguon` | Ảnh thực tế tại Việt Nam (RQ2): metadata, script chấm |
| `12_bo_sung_sau_kiem_tra` | Đồng thuận gán nhãn, làm mờ có kiểm soát, bỏ sót theo kích thước |
| `13_cai_tien_mo_hinh` | Thử nghiệm sau E7 (K3-K7, E8a-E8c), quy tắc nhận ghi trước |

Một số script cũ còn đường dẫn tuyệt đối trên máy của nhóm (`D:\IUH\TGMT\Đồ án\...`); cần sửa trước khi chạy lại.

## 8. 🔁 Tái lập

1. **Môi trường.** Python 3.13, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.174, rfdetr 1.11.2, pycocotools. Huấn luyện trên Kaggle (2×Tesla T4), đo tốc độ trên 1×T4. Prototype dùng Python 3.11, PyTorch 2.14.1.
2. **Dữ liệu.** Tải FlickrLogos-47 từ nguồn chính thức và ảnh Việt Nam theo nguồn trong manifest. Dựng v6 bằng `data/v6/provenance/build_v6.py`, áp `data/v6_1_overlay/` để có v6.1, kiểm bằng `SHA256SUMS.txt` và `DATASET_LOCK_*.json`.
3. **Huấn luyện E7.** `experiments/08_v6_1_E6_E7_test_SAHI/notebook/LogoSpot_v6_1_yolo26s_1280_e7_seed{42,2026}.ipynb`: YOLO26s từ trọng số COCO, 1280 px, 50 epoch, batch 16, SGD lr0 0,01, scale 0,7, NWD; chọn checkpoint có mAP@0.5:0.95 validation cao nhất.
4. **Đánh giá và SAHI-lọc.** `experiments/08_v6_1_E6_E7_test_SAHI/SAHI/` (`run_raw2.py`, `merge.py`, `ev.py`, `boot.py`).
5. **Demo.** Mục 6. Khi chạy GPU không qua Docker cần tắt TF32 để khớp luồng đánh giá.

## 9. 📦 Trọng số, giấy phép, nhóm

- **Trọng số:** `e7_seed2026_best.pt` (20 MB, SHA-256 `98ab54dc3de2800f97aef354b54209bdca8df72b671d9c5027466e49d7e0cdf4`) và gói dự đoán COCO trên validation/test ở [**Release v1.0**](https://github.com/minhat2502/LogoSpot/releases/tag/v1.0).
- **Giấy phép:** mã nguồn MIT (`LICENSE`). Nhãn 20 thương hiệu Việt Nam do nhóm gán, dùng cho nghiên cứu và học tập. Logo và tên thương hiệu thuộc chủ sở hữu tương ứng. FlickrLogos-47 theo điều khoản của bộ dữ liệu gốc.
- **Nhóm 02:**

| STT | Họ tên | MSSV | Ghi chú |
|:---:|---|---|---|
| 1 | Khưu Minh Nhật | 23637321 | Nhóm trưởng |
| 2 | Phan Trần Thảo Vy | 23670631 | |
| 3 | Trần Đăng Khoa | 23697591 | |
| 4 | Nguyễn Phú Sang | 23679031 | |
| 5 | Lê Thanh Phong | 23688701 | |
| 6 | Ngô Thành Long | 23634611 | |

GVHD: TS. Lê Thị Vĩnh Thanh
