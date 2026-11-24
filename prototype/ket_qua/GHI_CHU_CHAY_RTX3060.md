# Lần chạy RTX 3060 — 14/11/2026

Dùng lại nguyên mã prototype. Môi trường riêng: `prototype/.venv`, Python 3.11.9, torch 2.14.1+cu126, CUDA runtime 12.6, driver 576.28, RTX 3060 Laptop 6 GB. Máy cắm sạc, power plan Performance; chưa xác minh chế độ Turbo của hãng. Danh sách thư viện nằm trong `requirements_may_trinh_dien.txt`.

## Cấu hình phải giữ khi tái lập

Trong PowerShell, trước khi chạy Python:

```powershell
cd "D:\IUH\TGMT\Đồ án\prototype"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:NVIDIA_TF32_OVERRIDE = "0"
```

UTF-8 tránh lỗi đọc JSON bằng codepage Windows. Tắt TF32 để phép tích chập dùng độ chính xác FP32 phù hợp đối chiếu. Lần chạy mặc định cuDNN cho phép TF32 chỉ đạt 16/20 ảnh và 57/58 hộp tại 0,60; tắt TF32 đạt 20/20 và 58/58. Giữ cả hai kết quả trong `tich_hop_gpu/` và `tich_hop_gpu_tf32_off/`. Benchmark mặc định TF32 giữ riêng ở `do_tre_tf32_default/`; dùng số cuối cùng trong `do_tre/` cho báo cáo.

Benchmark cuối: device 0, batch 1, 200 ảnh, 50 lượt warm-up mỗi chế độ. Đầu vào `ket_qua/val_hop_le/` là bản sao nguyên byte của 574 ảnh validation hợp giới hạn upload; loại 6 ảnh cạnh dài >4096, không resize hoặc giới hạn số ô. Manifest nằm trong `val_hop_le_manifest.json`. Mẫu chọn cố định có 188 ảnh ≤2048 và 12 ảnh >2048–4096 px. Đây là mẫu khác với benchmark chọn từ toàn bộ 580 ảnh; không coi hai mẫu là đồng nhất.

## Số liệu chính (toàn luồng giải mã đến JSON, ms)

| Chế độ / nhóm | n | Trung vị | P95 | Max | Vượt 1000 ms |
|---|---:|---:|---:|---:|---:|
| Một lượt / tất cả | 200 | 40,8 | 85,3 | 225,3 | 0 |
| SAHI-lọc / tất cả | 200 | 199,0 | 838,3 | 2286,9 | 5 |
| SAHI-lọc / ≤2048 | 188 | 197,5 | 524,2 | 602,9 | 0 |
| SAHI-lọc / >2048–4096 | 12 | 909,6 | 2092,4 | 2286,9 | 5 |

Một lượt đạt mục tiêu trên toàn bộ mẫu. SAHI-lọc đạt 195/200 (97,5%); không khẳng định mọi ảnh ≤4096 đáp ứng ≤1 giây. Trung vị số ô SAHI-lọc: 4 với nhóm ≤2048 và 20 với nhóm >2048–4096. JSON/CSV từng ảnh ghi đầy đủ số ô. Chưa đo HTTP/trình duyệt và CPU phụ trong lần này; số pipeline không bao gồm truyền nhận hay vẽ giao diện.

## Kiểm thử

- API mô hình giả: 21/21 đạt, bằng chứng `api_pytest_gpu_env.xml`.
- Bảng 3.16 checkpoint thật GPU: khởi động, đầu vào, giới hạn, tọa độ và tích hợp đạt. Tích hợp backend: 20/20 ảnh, 428 cặp, 58/58 hộp tại ngưỡng 0,60; không có cặp sát ngưỡng trong mẫu này.
- Hiệu năng: BÁO ĐỘ LỆCH với SAHI-lọc toàn mẫu và nhóm >2048; các nhóm còn lại đạt trên mẫu đo.
- Chức năng, Âm tính: CHƯA CHẠY do chưa có ảnh nhóm tự chụp. Không thay bằng ảnh web, ảnh huấn luyện hay validation.
- Hình 3.8: chưa chụp; chờ ảnh nhóm tự chụp tại Việt Nam, giữ EXIF.

Trên môi trường thực thi có sandbox, TestClient Windows bị treo tại `asyncio` → `socketpair` → `accept`; chạy ngoài sandbox hoàn tất. Không thay mã API để xử lý vấn đề môi trường này.

## Tệp dùng điền báo cáo

- Bảng 3.15: `do_tre/bang_3_15_gpu.csv`, `do_tre/do_tre_gpu.json`, `do_tre/do_tre_gpu_tung_anh.csv`.
- Bảng 3.16: `kiem_thu/bang_3_16.csv`, `kiem_thu/bang_3_16.json`.
- Cấu hình và mã băm mã nguồn: `cau_hinh_chay_gpu.json`; trạng thái nguồn điện: `may_trinh_dien.json`.

Không sửa Google Doc/Word. Sau khi nhóm bổ sung ảnh vào hai thư mục đã thống nhất, chạy lại `kiem_thu_bang316.py` theo README với các biến môi trường trên, rồi chạy demo cùng cấu hình để chụp Hình 3.8.
