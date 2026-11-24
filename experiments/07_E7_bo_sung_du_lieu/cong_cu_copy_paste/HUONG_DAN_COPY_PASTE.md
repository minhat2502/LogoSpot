# Copy-paste logo nhỏ (thủ công) — hướng dẫn cho thành viên

Mục tiêu: tạo khoảng **300 ảnh train** có thêm logo Việt Nam **cỡ nhỏ** (cạnh ngắn 8–32 px khi ảnh đưa về 1280 px),
mỗi ảnh do người đặt logo và người khác duyệt lại. Chỉ dùng ảnh **train**; không đụng val/test.

## Chuẩn bị (5 phút)
1. Chép thư mục `VN20_v6_split_70_15_15` về máy (nhóm trưởng gửi).
2. Tạo một thư mục trống tên `CP_<tên>` (vd `CP_tv01`) — nơi công cụ ghi kết quả.
3. Mở `CONG_CU_COPY_PASTE.html` bằng **Google Chrome hoặc Microsoft Edge** (máy tính).
4. Điền **Tên người làm** (vd `tv01`) → bấm **1. Mở thư mục dữ liệu VN20** (chọn `VN20_v6_split_70_15_15`)
   → bấm **2. Mở thư mục kết quả** (chọn `CP_<tên>`) → cho phép trình duyệt đọc/ghi khi được hỏi.

## Bước 1 — Cắt logo nguồn (chỉ các thương hiệu được giao)
- Chọn thương hiệu, duyệt ảnh, **bấm vào khung xanh** để lưu logo (chỉ khung ≥ 40 px mới bấm được).
- Mỗi thương hiệu **5–10 logo**, đa dạng: logo chữ, biểu tượng, nền sáng/tối, góc chụp khác nhau.
- Không bắt buộc: muốn bỏ nền, mở file trong `CP_<tên>\crops\` bằng Photopea/remove.bg, xóa nền, **lưu đè đúng tên, dạng PNG**.

## Bước 2 — Dán logo (khoảng 15 ảnh mỗi thương hiệu được giao)
- **Ảnh ngẫu nhiên** → chọn logo ở cột phải → **kéo** tới chỗ hợp lý → chỉnh **cỡ** 8–32 px → **Lưu ảnh**.
- Quy tắc:
  - Đặt nơi logo có thể xuất hiện thật: biển hiệu, mặt tiền, áo, bao bì, xe, banner, tường. Không đặt giữa trời, mặt người, mặt đường.
  - Không đè logo có sẵn (khung đỏ) — công cụ tự chặn.
  - Ưu tiên cỡ 10–24 px (đúng nhóm đang bị bỏ sót nhiều nhất).
  - Mỗi ảnh 1–3 logo; ảnh nền không hợp thì bấm **Ảnh ngẫu nhiên** chọn ảnh khác, không cố dán.
  - Không dán một logo vào chính ảnh nó được cắt ra (công cụ tự khóa).

## Bước 3 — Duyệt chéo
- Gửi thư mục `CP_<tên>` cho người duyệt được phân công (hoặc nhóm trưởng gom lại).
- Người duyệt mở công cụ với **tên của mình**, mở thư mục `CP_<người làm>` ở nút 2, sang tab **Duyệt chéo**:
  **G** = giữ, **B** = bỏ (chọn lý do). Không tự duyệt ảnh của mình (công cụ chặn).

## Nộp
Nén cả thư mục `CP_<tên>` (gồm `crops`, `images`, `labels`, `log`, `review`) gửi nhóm trưởng.
Chỉ ảnh **Giữ** được đưa vào dữ liệu train mới (v7_cp); val/test giữ nguyên như v6.
