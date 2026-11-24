# 13 — Cải tiến mô hình sau E7 (chạy song song trên Kaggle)

**Thư mục `notebook/`:** chỉ chứa notebook CẦN CHẠY NGAY. `notebook/_da_chay/`: đã chạy hoặc đang chạy. `notebook/_chua_can/`: dự phòng, chưa chạy (E7ref_b8, E8d, E8e). `notebook/_ban_goc_tu_builder/`: bản do `build_nb_cai_tien.py` sinh ra (không chạy trực tiếp từ đây). Thư mục rỗng `giai_doan_2/` không còn dùng.

Mỗi notebook = notebook E7 chính thức trên v6.1 + **đúng một thay đổi**. Phần dữ liệu, kiểm hash, huấn luyện, đánh giá giữ nguyên.
Quy tắc nhận đã ghi trước ở `QUY_TAC_NHAN_CAI_TIEN.json` (ghi lúc 21/11/2026 14:45, trước khi chạy). **Không mở test.**

| Thí nghiệm | Thay đổi so với E7 | Vì sao có thể tăng | Thời gian ước tính (2×T4) |
|---|---|---|---|
| `K3_p2side` | Đầu dò P2/4 dạng nhánh phụ | K1 làm AP-small VN tăng nhưng phá đầu P3–P5; K3 giữ nguyên P3–P5 (696/708 tensor COCO nạp được, K1 chỉ 540) | ~3–4 giờ |
| `K4_ca2` | CoordAtt, γ khởi tạo 0,1, không weight decay | K2 có γ = 0 nên gradient về nhánh chú ý bằng 0 (đã kiểm), cộng weight decay kéo γ về 0 | ~2,5 giờ |
| `E8a_nwdassign` | NWD trong gán nhãn TAL (0,5·CIoU + 0,5·NWD) | Logo nhỏ có IoU với ô ứng viên rất thấp nên ít mẫu dương; bài NWD dùng NWD cả khi gán nhãn, E6 mới dùng trong loss | ~2,5 giờ |
| `E7ref_b8` | Đối chứng: E7 nguyên bản, batch 8 | Không phải cải tiến; để biết K3 (buộc chạy batch 8) hơn/kém E7 do P2 hay do batch | ~2,5 giờ |
| `K5_p2ft` | Gắn nhánh P2 vào **E7 đã huấn luyện** rồi huấn luyện tiếp 30 epoch (lr0 0,002, batch 8) | Ở thời điểm bắt đầu, K5 cho đúng từng giá trị đầu ra P3–P5 như E7 (đã kiểm, chênh 0); chỉ nhánh P2 phải học | ~2–2,5 giờ |
| `E7ft_ref` | Đối chứng của K5: E7 huấn luyện tiếp đúng công thức đó, không P2 | Tách tác dụng của P2 khỏi tác dụng của việc huấn luyện thêm | ~1,5–2 giờ |
| `E8b_scale09` | scale 0,9 | scale 0,3 giảm 0,013; 0,7 tăng 0,004 → thử tiếp cùng chiều | ~2,5 giờ |
| `E8c_tile` | Thêm ô 640 px có logo nhỏ từ ảnh train | Huấn luyện thấy logo nhỏ ở cỡ ×2 giống lúc suy luận SAHI-lọc (slicing-aided fine-tuning) | ~3–4 giờ |
| `E8d_yolo26m` | YOLO26m (batch 8) | Mô hình lớn hơn; đổi lại chậm hơn | ~5–6 giờ |
| `E8e_kd` | Chưng cất tri thức từ YOLO26m (E8d) sang YOLO26s | Giữ tốc độ của YOLO26s mà học thêm từ mô hình lớn; tính năng `distill_model` có sẵn trong Ultralytics 8.4.174 | ~3–4 giờ, **chạy sau E8d** |
| `K6_dys` | DySample (Liu và cộng sự, ICCV 2023) thay 2 tầng phóng nearest ở neck (tầng 11, 14) | Phóng ảnh đặc trưng theo nội dung thay vì lặp điểm ảnh, giữ chi tiết khi trộn P5→P4→P3; mọi tầng khác nạp đủ COCO (696/708), thêm ~0,02 triệu tham số | ~2,5 giờ |
| `K7_spd` | SPD-P2→P3: space-to-depth đặc trưng P2/4 backbone, chiếu 1×1, cộng vào P3/8 neck (BN zero-init) | Lấy chi tiết P2 cho logo nhỏ mà không thêm đầu dò P2 (K3 thêm đầu P2 thì chậm 65 ms và hết bộ nhớ ở batch 16); lúc khởi tạo đầu ra đúng bằng mô hình gốc (đã kiểm, chênh 0) | ~2,5–3 giờ |

**Giai đoạn 1 (chạy ngay):** 10 notebook trong `notebook/` — K3, K4, E8a, E8b, E8c, mỗi thí nghiệm seed 42 và 2026.
**Giai đoạn 2 (hoãn, chờ kết quả giai đoạn 1):** `notebook/giai_doan_2/` — E8d (YOLO26m) và E8e (chưng cất). Kế hoạch: ghép các thay đổi ĐẠT quy tắc thành một cấu hình YOLO26s (2 seed, phải đạt quy tắc) → áp lên YOLO26m → nếu YOLO26m tốt hơn nhưng chậm thì chưng cất sang YOLO26s. Notebook giai đoạn 2 hiện chỉ có thay đổi đơn lẻ; sẽ sinh lại theo cấu hình ghép khi có kết quả. Sinh lại bằng `python build_nb_cai_tien.py`.

## Chuẩn bị (một lần)
1. Tạo Kaggle Dataset **`LOGOSPOT_E7_BEST`** từ thư mục `LOGOSPOT_E7_BEST/` ở đây (2 file `e7_seed42_best.pt`, `e7_seed2026_best.pt`).
   Không bắt buộc, nhưng có nó thì mỗi notebook đo luôn E7 cùng seed bằng cùng pipeline → so sánh SAHI-lọc công bằng.
2. Mỗi tài khoản Kaggle cần thấy 3 dataset: `DATA_LOGOSPOT_52_20261108_E7`, `DATA_LOGOSPOT_V6_1_OVERLAY`, `LOGOSPOT_E7_BEST`
   (để private thì chia sẻ cho các tài khoản kia, hoặc tải lên ở từng tài khoản).

## Chạy
Mỗi notebook: Import → Add Input 3 dataset trên → Accelerator **GPU T4×2** → Internet **On** → **Save Version (Save & Run All)**.
- Nên chạy trước 1 notebook với `MODE = 'smoke'` (ô Tham số) để chắc dữ liệu và bản vá chạy được (~10 phút), rồi mới chạy `full`.
- Kiểm trong log: `Vá TAL OK`; K3/K4 in dòng `{'variant': ..., 'loaded_from_coco': 696, ...}`; E8c in số ô đã thêm.
- K3 hết bộ nhớ ở batch 16 (đã xảy ra 21/11): notebook K3 nay mặc định batch 8; chạy kèm `E7ref_b8` (2 seed) làm đối chứng cùng batch.
- E8a_nwdassign: đã loại (phân kỳ cả hai seed, xem `ket_qua/E8a_KET_LUAN.md`).

## Riêng E8e_kd (sau khi E8d xong)
Lấy `fit/weights/best.pt` trong artifacts của E8d seed 42 và seed 2026, đổi tên thành `teacher_yolo26m_seed42.pt` và `teacher_yolo26m_seed2026.pt`, tạo Kaggle Dataset `LOGOSPOT_TEACHER_M` chứa 2 file đó, thêm làm Input cho 2 notebook E8e. Nếu hết bộ nhớ GPU: `CT_BATCH = 8`.

## Riêng K5_p2ft và E7ft_ref
Cả 4 notebook (2 seed × 2) BẮT BUỘC có Input `LOGOSPOT_E7_BEST`. K5 được so với E7ft_ref cùng seed (không so với E7 gốc); `tong_hop_ket_qua.py` in thêm dòng K5 − E7ft_ref.

## Sau khi chạy
1. Tải `*_artifacts.zip` của từng notebook vào `ket_qua/`.
2. `python tong_hop_ket_qua.py` → bảng so với E7 và kết luận theo quy tắc (`ket_qua/tong_hop.json`).
3. Thí nghiệm nào đạt: chạy thêm seed 7 (đổi `SEED = 7` trong notebook) trước khi dùng. Nếu nhiều thí nghiệm đạt: ghép lại, chạy 2 seed.
4. Thí nghiệm không đạt vẫn ghi vào báo cáo (Mục 3.4.3) như K1, K2.

## Đã kiểm tra trước khi giao (trên CPU, Ultralytics 8.4.174)
- K3: dựng được, stride [4, 8, 16, 32]; nạp 696/708 tensor COCO (12 tensor còn lại là lớp phân loại cuối 80 → 52 lớp, mô hình nào cũng phải học lại); đầu dò giữ độ rộng 32/128 kênh như gốc; STAL stride_val = 16.
- K4: γ nằm trong nhóm tham số không weight decay; gradient về nhánh chú ý khác 0 (với γ = 0 như K2 thì bằng 0).
- E8a: bật/tắt bằng biến môi trường, đổi được target score của TAL trên dữ liệu giả.
- E8c: cắt ô và nhãn đúng trên dữ liệu giả; bỏ ảnh tăng cường offline.
- Hàm SAHI-lọc trong `logospot_cai_tien.py` cho đúng từng hộp như `det_val_SAHIloc_seed2026.json` (6 ảnh validation, chênh 0).
- Huấn luyện thử 1–2 epoch trên dữ liệu giả cho K3, K4, E8a, E8c và chưng cất (E8e, giáo viên là E7 seed 2026 để thử cơ chế): chạy hết, không lỗi; best.pt sau chưng cất là mô hình học sinh bình thường. **Chưa chạy trên GPU/Kaggle thật.**

## Riêng K6_dys và K7_spd (thêm 22/11)
Cùng cách chạy như K4: Input dataset v6.1 đầy đủ `data-logospot-52-20261109-v6-1-offline` (ô ghép dữ liệu tự nhận bộ này, có sẵn 493 ảnh bổ sung; KHÔNG cần OVERLAY), nên thêm `LOGOSPOT_E7_BEST` → GPU T4×2 + Internet On → Save & Run All. Batch 16, 50 epoch, khởi tạo COCO, so với E7 cùng seed theo `quy_tac_K6_K7` trong `QUY_TAC_NHAN_CAI_TIEN.json`. Ô 5b in thêm `Nhánh mới:` (độ lệch DySample / γ của BN nhánh SPD) để biết nhánh mới có thực sự học.
