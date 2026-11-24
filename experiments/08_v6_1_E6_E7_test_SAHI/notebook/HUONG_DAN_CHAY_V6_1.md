# Chạy thí nghiệm trên v6.1 (nhãn VN đã rà soát)

## Bước 1 — Tải overlay lên Kaggle (một lần, 3,8 MB)
New Dataset → tải `V6_1_OVERLAY.zip` → tên `DATA_LOGOSPOT_V6_1_OVERLAY` → Create.
(v6 `DATA_LOGOSPOT_52_20261102_v6_OFFLINE` và `DATA_LOGOSPOT_E7_BOSUNG_20261108` đã có sẵn trên Kaggle.)

## Bước 2 — Train 4 lượt (KHÔNG cần tạo dataset v6.1 riêng)
Mỗi notebook: Import → **Add Input 2 dataset**: `DATA_LOGOSPOT_52_20261108_E7` (đã chứa v6 + bo_sung_E7) và `DATA_LOGOSPOT_V6_1_OVERLAY`
→ GPU T4×2, Internet On → Save & Run All. Ô đầu tự ghép bộ v6.1 trong /kaggle/working bằng liên kết (vài giây) rồi kiểm hash như bình thường.
| Notebook | Vai trò |
|---|---|
| `LogoSpot_v6_1_yolo26s_1280_e6_seed42.ipynb` | E6 trên v6.1 — mốc so sánh |
| `LogoSpot_v6_1_yolo26s_1280_e6_seed2026.ipynb` | E6 trên v6.1 — mốc so sánh |
| `LogoSpot_v6_1_yolo26s_1280_e7_seed42.ipynb` | E7 trên v6.1 |
| `LogoSpot_v6_1_yolo26s_1280_e7_seed2026.ipynb` | E7 trên v6.1 |
Kiểm: dòng `→ DATA_ROOT_OVERRIDE = ... | ảnh train: 3959`, `train: 3959 ảnh, 12671 box — PASS`; notebook E7 in thêm `'images': 493`.
(`0_TAO_DATA_v6_1_tren_kaggle.ipynb` không còn bắt buộc — chỉ dùng nếu muốn lưu bộ v6.1 thành dataset riêng.)

## Bước 3 — Tải `*_artifacts.zip` (4 lượt) bỏ vào thư mục này.

Quy tắc nhận E7 giữ nguyên, so với E6 **cùng trên v6.1** (trung bình 2 seed): AP-small ≥ +0,01, VN ≥ +0,005, mAP@0.5:0.95 không giảm.
