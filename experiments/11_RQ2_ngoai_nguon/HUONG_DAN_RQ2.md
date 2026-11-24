# RQ2 – Kiểm thử ngoài nguồn: hướng dẫn thực hiện

Mục tiêu: dùng ảnh chụp tại Việt Nam của chính các thương hiệu quốc tế trong LogoSpot để so với test FlickrLogos trên cùng danh sách thương hiệu. Kết quả điền vào Mục 3.7.2 và Bảng 3.12. Checkpoint là E7 seed 2026, đã khóa; ngưỡng cũng đã khóa trên validation.

## Bước 0 – Chuẩn bị (khoảng 10 phút)
1. **Mapillary** (nguồn chính, ảnh đường phố, giấy phép CC BY-SA):
   - Đăng ký tài khoản tại mapillary.com, vào Dashboard → Developers → *Register application*.
   - Tên ứng dụng tùy ý; chỉ cần quyền Read.
   - Sao chép **Client Token** (bắt đầu bằng `MLY|`).
2. **Flickr** (không bắt buộc):
   - Vào flickr.com/services/apps/create, chọn Non-commercial key.
   - Sao chép **Key**.
3. **Kaggle**: mở notebook rồi vào *Add-ons → Secrets*.
   - Thêm `MAPILLARY_TOKEN` (và `FLICKR_KEY` nếu có).
   - Bật *Attach* cho notebook.
   - Vào *Settings* và đặt Internet = On.

Không dùng Google Maps/Street View: điều khoản của Google không cho tải ảnh hàng loạt làm dữ liệu.

## Bước 1 – Thu ảnh ứng viên: `RQ2_01_thu_anh.ipynb` (CPU, Run All)
Notebook dò POI OpenStreetMap theo thương hiệu, gồm Starbucks, cây xăng Shell, DHL/FedEx/UPS, đại lý BMW/Ford, cửa hàng Adidas...
- Lấy ảnh Mapillary trong bán kính 40 m có hướng camera nhìn về POI.
- Tìm thêm ảnh CC có geotag Việt Nam trên Flickr và Wikimedia Commons.
- Tải về `rq2_raw.zip`, gồm: `images/<thương hiệu>/`, `metadata.csv`, `contact_sheets/` và `tong_hop.csv`. Tệp `tong_hop.csv` ghi số ảnh và số nhóm theo nguồn.

Nếu nhiều thương hiệu có ít POI hoặc ít ảnh, chạy lại và tăng `MAX_POI`, hoặc thêm từ khóa vào `terms`.

## Bước 2 – Duyệt tay (bản thu gọn, mức mô tả)
1. `python tao_trang_duyet.py` -> mở `rq2_raw\duyet\<thương hiệu>.html` (ảnh xếp NGẪU NHIÊN, seed 0).
2. Duyệt lần lượt từ trên xuống, tick **Giữ** khi nhìn thấy logo thương hiệu đó (kể cả nhỏ/mờ) và ảnh chụp tại Việt Nam.
   Dừng khi bộ đếm đạt **20 nhóm**, hoặc hết ảnh. Không chọn ảnh theo kiểu "logo rõ thì giữ" — chỉ hỏi "có thấy logo không".
3. Bấm **Lưu kết quả (CSV)**, chép `duyet_<thương hiệu>.csv` vào `rq2_raw\duyet\`.
4. `python tao_trang_duyet.py --gop` -> ảnh giữ lại nằm ở `rq2_raw\da_duyet\images\`, kèm `metadata.csv`.
Ưu tiên Starbucks trước, rồi các thương hiệu có nhiều ảnh nhất trong `tong_hop.csv`. Thương hiệu không đủ 20 nhóm vẫn
giữ để báo cáo mô tả. Không dùng mô hình để lọc ảnh.

## Bước 3 – Gán nhãn trong Label Studio
1. Tạo project mới.
   - Ở *Labeling Interface → Code*, dán nội dung `label_studio_config_52_lop.xml`. Tệp này có đủ 52 lớp, đúng thứ tự `classes.txt`.
   - Import các ảnh có `keep = 1`, giữ nguyên tên tệp.
2. Gán nhãn **mọi** logo trong 52 lớp theo Bảng 2.7, kể cả thương hiệu Việt Nam xuất hiện cùng ảnh.
   - Biểu tượng và chữ là hai hộp riêng nhưng cùng lớp (Mục 2.4.2).
   - Ảnh không có logo nào thì vẫn Submit (sẽ được xuất thành tệp .txt rỗng).
3. Export theo định dạng **YOLO**. Bản xuất gồm `images/`, `labels/` và `classes.txt`; notebook ánh xạ lớp theo tên nên thứ tự có thể khác.

## Bước 4 – Đánh giá: `RQ2_02_danh_gia.ipynb` (GPU T4, Run All)
Tạo một Kaggle dataset, ví dụ `LOGOSPOT_RQ2_EXT`, với cấu trúc:
```
ext/images/...      (= rq2_raw/da_duyet/images)
ext/labels/...      (nhãn YOLO)
ext/classes.txt     (từ bản xuất Label Studio)
ext/metadata.csv    (sau khi duyệt)
test_slice/         (3 tệp JSON trong thư mục này)
```
Sau đó Add Input dataset này cùng với `LOGOSPOT_E7_V6_1_KETQUA`.

Notebook tự chọn các thương hiệu đạt ≥ 20 nhóm, rồi chạy E7 ở hai chế độ: một lượt và SAHI-lọc. Các phép tính gồm:
- pycocotools trên giao các lớp, cho cả test FlickrLogos (cắt lại từ dự đoán đã có, không chạy lại test) và tập ngoài nguồn;
- Recall tại ngưỡng đã khóa;
- khoảng tin cậy 95% bằng bootstrap theo `group_id`;
- kết quả theo từng thương hiệu và theo kích thước.

Tải `ket_qua_RQ2.zip` về và gửi lại để điền Bảng 3.12 và Mục 3.7.2.

## Thương hiệu đánh giá (theo góp ý GVHD: chỉ thương hiệu thường gặp tại Việt Nam)
Coca-Cola, Pepsi, Heineken, Carlsberg, Starbucks, Shell, Adidas, Apple, HP, Ford. Bỏ UPS, FedEx, DHL, BMW, Google
(ảnh các thương hiệu này đã tải thì bỏ qua, không cần duyệt).

## Số đối chứng đã tính sẵn (test FlickrLogos, 10 thương hiệu trên, E7 seed 2026; bootstrap 1.000 lần)
| Chế độ | Ảnh | Hộp | AP@0.5 | AP | AP-small (n=38) | Recall |
|---|---|---|---|---|---|---|
| Một lượt (ngưỡng 0,445) | 111 | 255 | 0,911 (0,860-0,958) | 0,761 (0,719-0,816) | 0,530 | 0,884 (0,826-0,933) |
| SAHI-lọc (ngưỡng 0,60) | 111 | 255 | 0,925 (0,875-0,966) | 0,767 (0,726-0,817) | 0,542 | 0,880 (0,817-0,929) |

Notebook đánh giá tự tính lại trên đúng danh sách thương hiệu đạt tiêu chí.
