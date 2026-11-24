# Chạy E7 chính thức trên Kaggle

E7 = E6 (YOLO26s @1280, siêu tham số E5 + loss NWD) + 493 ảnh bổ sung vào train (114 copy-paste + 379 ảnh thật). Val/test giữ nguyên v6.

## Bước 1 — Tải phần bổ sung lên Kaggle (một lần)
Kaggle → Datasets → New Dataset → tải `DATA_LOGOSPOT_E7_BOSUNG_20261108.zip` → tên `DATA_LOGOSPOT_E7_BOSUNG_20261108` → Create.
(v6 `DATA_LOGOSPOT_52_20261102_v6_OFFLINE` đã có sẵn trên Kaggle.)

## Bước 2 — Gộp thành 1 dataset (một lần, không cần GPU)
Import `0_GOP_DATA_E7_tren_kaggle.ipynb` → Add Input 2 dataset: `DATA_LOGOSPOT_52_20261102_v6_OFFLINE` + `DATA_LOGOSPOT_E7_BOSUNG_20261108`
→ Save Version (Save & Run All), ~5–10 phút. Ô cuối in `OK: ... file đúng hash`.
Mở bản đã chạy → tab **Output** → **New Dataset** → tên `DATA_LOGOSPOT_52_20261108_E7`.
(Dataset này = v6 nguyên vẹn + thư mục `bo_sung_E7/`.)

## Bước 3 — Train 2 seed (chạy song song được)
| Notebook | Seed |
|---|---|
| `LogoSpot_v6_yolo26s_1280_e7_final_seed42.ipynb` | 42 |
| `LogoSpot_v6_yolo26s_1280_e7_final_seed2026.ipynb` | 2026 |

Mỗi notebook: Import → **Add Input 1 dataset `DATA_LOGOSPOT_52_20261108_E7`** → GPU T4 ×2, Internet On → Save & Run All. Không sửa gì.
Dòng in ra phải có `VARIANT = ..._BS493` và `Dữ liệu bổ sung: {... 'images': 493 ...}`.

## Bước 4 — Nộp kết quả
Tải `*_artifacts.zip` của cả 2 lần chạy, bỏ vào thư mục này.

## Quy tắc nhận (đã ghi trong báo cáo, trung bình 2 seed so với E6)
AP-small ≥ +0,01 **và** nhóm VN ≥ +0,005 **và** mAP@0.5:0.95 không giảm. E6: seed 42 = 0,705 (AP-small 0,438, VN 0,594); seed 2026 = 0,703 (0,431; 0,601).
