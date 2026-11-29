# LogoSpot prototype (FastAPI + HTML)

Ứng dụng demo cho Mục 2.9 / 3.8:
- Tải một ảnh, chọn chế độ suy luận:
  - **SAHI-lọc** (ngưỡng hiển thị 0,60);
  - **Một lượt** (ngưỡng 0,445).
- Xem ảnh đã chuẩn hóa EXIF kèm hộp, tên thương hiệu, điểm tin cậy và thời gian xử lý.

Mô hình dùng YOLO26s E7 v6.1 seed 2026, SHA-256 `98ab54dc…cdf4`. Thuật toán nằm trong `logospot_core.py` và khớp với luồng đã chấm AP (`run_raw2.py` + `merge.py`). Kiểm thử tích hợp trên 20 ảnh validation (428 cặp hộp; tiêu chí IoU ≥ 0,99 và chênh score ≤ 0,001): trên CPU IoU 1,0 và chênh score 0; trên GPU RTX 3060 khi tắt TF32, IoU ≥ 0,99996 và chênh score ≤ 3·10⁻⁶ (`ket_qua/tich_hop_*`).

Cùng thuật toán SAHI-lọc có ba bản mã: `logospot_core.py` (prototype), `training/logospot_v6/08_v6_1_E6_E7_test_SAHI/SAHI/merge.py` (chấm validation và test) và `training/logospot_v6/13_cai_tien_mo_hinh/logospot_cai_tien.py` (vòng cải tiến). Ba bản cho cùng kết quả trên cùng checkpoint E7 (AP validation 0,734 và 0,738, khớp Bảng 3.15). Nếu sửa thuật toán, phải sửa cả ba bản.

| Tệp | Vai trò |
|---|---|
| `logospot_core.py` | Giải mã + EXIF, suy luận một lượt, SAHI-lọc, NMS theo lớp, ngưỡng đã khóa |
| `app.py` | Backend: `GET /api/health`, `POST /api/predict`, `GET /api/samples`, `GET /api/metrics`, `POST /api/metrics/reset`; trang `/`, `/monitor`, `/docs` |
| `monitor.py` | Gom số liệu buổi trình diễn (số ảnh, số logo, thương hiệu, độ trễ, lỗi, P/R trên ảnh mẫu); ghi `ket_qua/nhat_ky_demo/<ngày>.jsonl` |
| `anh_mau.py` | Đọc ảnh mẫu có nhãn; ghép dự đoán với nhãn (cùng lớp, IoU ≥ 0,5, mỗi nhãn ghép một lần) |
| `tao_anh_mau_demo.py` | Tạo `anh_mau_demo/`: 24 ảnh test v6.1 (12 Việt Nam, 12 quốc tế), rút ngẫu nhiên seed 2026 |
| `static/monitor.html` | Trang Theo dõi, tự làm mới mỗi 2 giây |
| `static/index.html` | Trang Nhận diện (tải ảnh hoặc chọn ảnh mẫu có nhãn) |
| `bench.py` | Đo độ trễ GPU/CPU (Bảng 3.16, nhóm Hiệu năng của Bảng 3.17) |
| `integ_test.py` | Kiểm thử tích hợp với `det_val_SAHIloc_seed2026.json` |
| `kiem_thu_bang316.py` | Chạy đủ 8 nhóm của Bảng 2.9 (kế hoạch kiểm thử) với mô hình thật, xuất `bang_3_16.csv` (kết quả ở Bảng 3.17 của báo cáo; tên tệp giữ như cũ) |
| `tests/` | Kiểm thử bằng **mô hình giả** (không đo độ chính xác hay tốc độ): `test_api.py` (hợp đồng API), `test_api_theo_doi.py` (ảnh mẫu, số liệu), `test_monitor.py`, `test_anh_mau.py` |

Giới hạn upload:
- định dạng JPEG, PNG hoặc WebP (kiểm tra theo nội dung tệp, không theo đuôi);
- dung lượng ≤ 10 MiB;
- cạnh dài ≤ 4.096 px sau khi chuẩn hóa EXIF.

Ảnh vượt giới hạn bị từ chối, không bị thu nhỏ. Ảnh tải lên không được lưu lại.

## 0. Chạy bằng Docker (khuyên dùng khi trình chiếu)

Cần Docker Desktop (WSL2). Không cần cài Python hay `.venv`.

```powershell
cd "D:\IUH\TGMT\Đồ án\prototype"
docker compose up --build
```

Lần đầu build mất vài phút (tải PyTorch). Khi `docker compose ps` báo `healthy`, mở:
- http://localhost:8000: trang Nhận diện;
- http://localhost:8000/monitor: trang Theo dõi;
- http://localhost:8000/docs: tài liệu API.

Dừng: `Ctrl+C` hoặc `docker compose down`. Nhật ký buổi trình chiếu ghi vào `ket_qua/nhat_ky_demo/` trên máy thật.

Nếu Docker không thấy GPU, chạy bản CPU: `docker compose --profile cpu up --build logospot-cpu`.
Checkpoint E7 không nằm trong image: tải `e7_seed2026_best.pt` ở [Release v1.0](https://github.com/minhat2502/LogoSpot/releases/tag/v1.0), đặt vào `prototype/weights/`; app vẫn kiểm SHA-256 như cũ. Ảnh mẫu có nhãn (`anh_mau_demo/`) không được phân phối; tự tạo bằng `tao_anh_mau_demo.py` nếu có dữ liệu, thiếu thì trang Nhận diện vẫn chạy.

## 1. Cài đặt (PowerShell, một lần)

```powershell
cd "D:\IUH\TGMT\Đồ án\prototype"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# torch bản CUDA cho RTX 3060 (driver 576 hỗ trợ CUDA 12.x)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Dòng cuối phải in `True` và `NVIDIA GeForce RTX 3060 Laptop GPU`. Nếu PowerShell chặn `Activate.ps1`, chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần.

## 2. Chạy demo

```powershell
$env:LOGOSPOT_WEIGHTS = "D:\IUH\TGMT\Đồ án\training\logospot_v6\08_v6_1_E6_E7_test_SAHI\checkpoint_prototype\e7_seed2026_best.pt"
$env:LOGOSPOT_SHA256  = "98ab54dc3de2800f97aef354b54209bdca8df72b671d9c5027466e49d7e0cdf4"
$env:LOGOSPOT_DEVICE  = "0"      # GPU; muốn chạy CPU phải đặt "cpu" (không tự chuyển)
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

Sau đó mở http://127.0.0.1:8000. Nếu thiếu checkpoint, sai SHA-256 hoặc không có GPU, `/api/health` trả lỗi 503 kèm lý do.

### Trình chiếu

| Địa chỉ | Dùng để |
|---|---|
| http://127.0.0.1:8000 | **Nhận diện**: tải ảnh bất kỳ, hoặc chọn một trong 24 ảnh mẫu có nhãn để xem chấm Đúng / Sai / Bỏ sót, Precision, Recall ngay trên ảnh (nét đứt xám là nhãn, nét đứt đỏ là logo bị bỏ sót) |
| http://127.0.0.1:8000/monitor | **Theo dõi**: số ảnh, số logo, thương hiệu, lỗi, độ trễ trung vị/P95/lớn nhất, P/R cộng dồn trên ảnh mẫu, AP đã đo trên test, thông tin mô hình |
| http://127.0.0.1:8000/docs | **API**: tài liệu do FastAPI tạo, gọi thử `POST /api/predict` trực tiếp |

- Trước buổi trình chiếu, bấm **Đặt lại số liệu** trên trang Theo dõi (bấm hai lần để xác nhận) hoặc gọi `POST /api/metrics/reset`.
- Ảnh tải lên không có nhãn, nên trang chỉ hiện điểm tin cậy của mô hình và AP đã đo trên test (Tự động 0,743 trên GPU, 0,739 trên CPU; SAHI-lọc 0,751; một lượt 0,734). **Điểm tin cậy không phải độ chính xác.**
- Ảnh mẫu được rút ngẫu nhiên (không chọn tay) để kết quả chấm đúng/sai không bị thiên vị. Tạo lại bằng `python tao_anh_mau_demo.py` (mặc định đọc dữ liệu từ thư mục cha của `prototype`).
- Nhật ký mỗi request (không lưu ảnh) ở `ket_qua/nhat_ky_demo/<ngày>.jsonl`.

## 3. Đo độ trễ (Bảng 3.16)

Trước khi đo, chuẩn bị máy như sau:
- cắm sạc;
- Windows để chế độ *Best performance*;
- phần mềm của hãng laptop để chế độ Performance/Turbo;
- đóng các ứng dụng nặng.

```powershell
$VAL = "D:\IUH\TGMT\Đồ án\DATA_LOGOSPOT_52_20261102_v6_OFFLINE\images\val"
python bench.py --weights $env:LOGOSPOT_WEIGHTS --images $VAL --device 0                       # chính: GPU, 200 ảnh, 50 lượt khởi động
python bench.py --weights $env:LOGOSPOT_WEIGHTS --images $VAL --device cpu --threads 4 --n 50 --warmup 10 --label cpu50   # phụ
# (tùy chọn) đo qua HTTP khi server đang chạy ở cửa sổ khác:
python bench.py --images $VAL --http http://127.0.0.1:8000 --n 50 --warmup 10 --label http50
```

Kết quả nằm trong `ket_qua\do_tre\`:
- `do_tre_gpu.json`: cấu hình máy, SHA-256, trung vị, P95, max và số ảnh vượt mục tiêu, chia theo chế độ và theo nhóm cạnh dài (≤ 2048 px và 2048–4096 px);
- `do_tre_gpu_tung_anh.csv`: số liệu từng ảnh.

## 4. Kiểm thử (Bảng 3.17)

1. Đặt ảnh **nhóm tự chụp**:
   - ảnh có logo vào `anh_kiem_thu\chuc_nang\`, gồm ảnh một logo, nhiều logo, và nhiều thương hiệu quốc tế lẫn Việt Nam;
   - ảnh không có logo nào trong 52 lớp vào `anh_kiem_thu\am_tinh\`.
2. Chạy:

```powershell
python -m pytest -q tests                      # hợp đồng API, mô hình giả
python integ_test.py --weights $env:LOGOSPOT_WEIGHTS --images $VAL `
  --ref "..\training\logospot_v6\08_v6_1_E6_E7_test_SAHI\SAHI\det_val_SAHIloc_seed2026.json" --sel integ_sel.json --device 0
python kiem_thu_bang316.py --weights $env:LOGOSPOT_WEIGHTS --val $VAL `
  --ref "..\training\logospot_v6\08_v6_1_E6_E7_test_SAHI\SAHI\det_val_SAHIloc_seed2026.json" --device 0
```

`ket_qua\kiem_thu\bang_3_16.csv` ghi mỗi ca kiểm thử với một trong các trạng thái sau:

| Trạng thái | Ý nghĩa |
|---|---|
| **ĐẠT / KHÔNG ĐẠT** | Kết quả tự kiểm tra |
| **CẦN XEM** | Đã chạy; người kiểm tra mở `anh_ket_qua\` để xác nhận hộp và nhãn đúng |
| **BÁO ĐỘ LỆCH** | Có ảnh vượt mục tiêu thời gian |
| **CHƯA CHẠY** | Thiếu ảnh đầu vào hoặc chưa chạy `bench.py` |

## 5. Ảnh chụp Hình 3.8

Chạy demo trên GPU, rồi chụp màn hình ba trường hợp, dùng ảnh nhóm tự chụp:
1. ảnh có nhiều logo quốc tế và Việt Nam;
2. ảnh có logo nhỏ, ở chế độ SAHI-lọc;
3. ảnh không có logo.

Trong ảnh chụp phải thấy rõ hộp, nhãn, chế độ và thời gian.

## Ghi chú kỹ thuật

- Suy luận: FP32, batch 1. Một lượt dùng `imgsz` 1280, conf 0,001, NMS IoU 0,7, `max_det` 300, giữ 100 hộp. SAHI-lọc dùng ô 640 px chồng 25%, phóng lên 1280 px, chỉ giữ hộp từ ô có cạnh dài ≤ 64 px và cách biên trong của ô > 2 px, rồi NMS theo lớp với IoU 0,6. Ngưỡng hiển thị chỉ áp dụng sau cùng.
- So với `latency_core.py` trong notebook đo độ trễ, bản này áp NMS theo lớp cho mọi ảnh ở chế độ SAHI-lọc, kể cả ảnh ≤ 640 px, giống `merge.py`.
- TF32 bị tắt ngay trong `logospot_core.strict_fp32()` (cuDNN và matmul) để GPU tính đúng FP32. Trên RTX 3060, để TF32 mặc định thì chỉ 16/20 ảnh kiểm thử tích hợp khớp hoàn toàn. Đặt thêm `$env:NVIDIA_TF32_OVERRIDE = "0"` như trong `ket_qua\GHI_CHU_CHAY_RTX3060.md` vẫn được, không xung đột.
- Một worker, một khóa suy luận. Thời gian `pipeline` tính từ lúc giải mã đến khi tạo xong JSON và so được với notebook. `server_total` tính thêm phần đọc tệp từ request. Thời gian phía trình duyệt hiển thị riêng.
- `raw_output=true` trong `/api/predict` trả đủ 100 hộp trước khi lọc ngưỡng, chỉ dùng cho kiểm thử tích hợp.
