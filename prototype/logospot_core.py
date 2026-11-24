"""Thuật toán suy luận LogoSpot dùng chung cho backend, công cụ đo và kiểm thử.

Trích từ cell `latency_core.py` của notebook
training/logospot_v6/08_v6_1_E6_E7_test_SAHI/SAHI/do_tre_SAHI_loc_E7.ipynb và đối chiếu với
luồng đã dùng để tính AP (run_raw2.py + merge.py, cấu hình S1280_nms_f64):

* Một lượt: ảnh đầy đủ @1280, conf 0,001, NMS IoU 0,7, max_det 300, giữ 100 hộp điểm cao nhất.
* SAHI-lọc: ảnh đầy đủ @1280 + các ô 640 px chồng 25% (sahi.get_slice_bboxes) suy luận @1280;
  từ ô chỉ giữ hộp cạnh dài <= 64 px và không chạm biên trong của ô (lề 2 px);
  bỏ hộp dưới 0,001; NMS theo lớp IoU 0,6 rồi giữ 100 hộp.

Khác latency_core.py ở một điểm: merge.py áp NMS theo lớp cho MỌI ảnh ở chế độ SAHI-lọc,
kể cả ảnh <= 640 px (không có ô); bản này làm giống merge.py để khớp luồng đã chấm AP.
"""
import io
import numpy as np
from PIL import Image, ImageOps
from sahi.slicing import get_slice_bboxes

IMGSZ, CONF, IOU, MAX_DET = 1280, 0.001, 0.7, 300
TILE, OVERLAP = 640, 0.25
FILT, EDGE, NMS_IOU, TOPK = 64, 2, 0.6, 100
THRESHOLDS = {"sahi": 0.60, "single": 0.445}   # ngưỡng hiển thị khóa trên validation (Mục 3.8)
# Chế độ "auto": SAHI-lọc cho ảnh vừa, một lượt cho ảnh rất lớn, để giữ thời gian xử lý trong giới hạn
# của Mục 2.1.3 (GPU <= 1 s/ảnh, CPU <= 3 s/ảnh). Ngưỡng cạnh dài chọn theo phép đo độ trễ đã có:
# trên RTX 3060 mọi ảnh SAHI-lọc có cạnh dài <= 2.048 px đều dưới 1 s; trên CPU 4 luồng mọi ảnh
# <= 1.440 px đều dưới 3 s (ket_qua/do_tre). Không dùng tập test để chọn ngưỡng này.
AUTO_MAX_SIDE = {"gpu": 2048, "cpu": 1440}
MODES = ("auto", "sahi", "single")

# Giữ Image.open gốc của Pillow: ultralytics vá Image.open (thử thêm HEIF) khi được import,
# khiến tệp hỏng báo lỗi khó hiểu. Module này luôn được import trước ultralytics.
open_image = Image.open


def decode(raw_bytes):
    """Giải mã + chuẩn hóa hướng EXIF -> (mảng BGR, ảnh PIL RGB)."""
    im = ImageOps.exif_transpose(open_image(io.BytesIO(raw_bytes))).convert("RGB")
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1]), im


_FP32_SET = False


def strict_fp32():
    """Tắt TF32 (cuDNN/matmul) để GPU tính đúng FP32. Trên RTX 3060, để mặc định (TF32 bật)
    chỉ 16/20 ảnh khớp luồng đã chấm AP; tắt TF32 thì 20/20 (ket_qua/GHI_CHU_CHAY_RTX3060.md)."""
    global _FP32_SET
    if not _FP32_SET:
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        _FP32_SET = True


def pred(model, img, device):
    strict_fp32()
    r = model.predict(img, imgsz=IMGSZ, conf=CONF, iou=IOU, max_det=MAX_DET,
                      device=device, verbose=False)[0]   # FP32 (mặc định)
    b = r.boxes
    return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                           b.cls.cpu().numpy()[:, None]], 1)


def _iou(b, B):
    iw = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    inter = iw * ih
    a = (b[2] - b[0]) * (b[3] - b[1]); A = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (a + A - inter).clip(1e-9)


def nms_by_class(P, thr=NMS_IOU):
    out = []
    for c in np.unique(P[:, 5]):
        Q = P[P[:, 5] == c]; Q = Q[np.argsort(-Q[:, 4], kind="stable")]; alive = np.ones(len(Q), bool)
        for i in range(len(Q)):
            if not alive[i]:
                continue
            alive[i] = False; rest = np.where(alive)[0]
            if len(rest):
                alive[rest[_iou(Q[i, :4], Q[rest, :4]) > thr]] = False
            out.append(Q[i])
    return np.array(out).reshape(-1, 6)


def tile_filter(p, box, W, H):
    sx1, sy1, sx2, sy2 = box
    w = p[:, 2] - p[:, 0]; h = p[:, 3] - p[:, 1]
    keep = np.maximum(w, h) <= FILT
    if sx1 != 0: keep &= p[:, 0] > sx1 + EDGE
    if sy1 != 0: keep &= p[:, 1] > sy1 + EDGE
    keep &= (p[:, 2] < sx2 - EDGE) | (sx2 >= W)
    keep &= (p[:, 3] < sy2 - EDGE) | (sy2 >= H)
    return p[keep]


def topk(P):
    return P[np.argsort(-P[:, 4], kind="stable")][:TOPK]


def single_pass(model, img, device):
    """Trả (P[N,6] = x1,y1,x2,y2,score,cls; số ô)."""
    return topk(pred(model, img, device)), 0


def sahi_loc(model, img, device):
    H, W = img.shape[:2]
    parts = [pred(model, img, device)]
    tiles = get_slice_bboxes(H, W, TILE, TILE, False, OVERLAP, OVERLAP) if max(H, W) > TILE else []
    for (x1, y1, x2, y2) in tiles:
        p = pred(model, img[y1:y2, x1:x2], device)
        p[:, [0, 2]] += x1; p[:, [1, 3]] += y1
        parts.append(tile_filter(p, (x1, y1, x2, y2), W, H))
    P = np.concatenate(parts)
    P = P[P[:, 4] >= CONF]
    return topk(nms_by_class(P)), len(tiles)


RUNNERS = {"single": single_pass, "sahi": sahi_loc}


def effective_mode(mode, W, H, device):
    """Chế độ thực chạy: "auto" -> "single" nếu cạnh dài vượt AUTO_MAX_SIDE của thiết bị, ngược lại "sahi"."""
    if mode != "auto":
        return mode
    limit = AUTO_MAX_SIDE["cpu" if str(device) == "cpu" else "gpu"]
    return "single" if max(W, H) > limit else "sahi"


def run(model, img, mode, device):
    H, W = img.shape[:2]
    return RUNNERS[effective_mode(mode, W, H, device)](model, img, device)


def n_tiles(W, H):
    return len(get_slice_bboxes(H, W, TILE, TILE, False, OVERLAP, OVERLAP)) if max(W, H) > TILE else 0


def to_detections(P, names, thr=None):
    out = []
    for x1, y1, x2, y2, s, c in P:
        if thr is not None and s < thr:
            continue
        out.append({"brand_id": int(c), "brand_name": names[int(c)], "confidence": round(float(s), 6),
                    "bbox_xyxy": [round(float(v), 2) for v in (x1, y1, x2, y2)]})
    return out
