"""LogoSpot v6 — A1 (RQ4): augmentation giảm chất lượng ảnh cho YOLO26s, Ultralytics 8.4.174.

Thiết kế đăng ký trước (Mục 2.5.3): giữ nguyên recipe A0 (= E5: SGD lr0 0,01, scale 0,7, mosaic/flip/HSV mặc định),
chỉ THÊM hai phép giảm chất lượng, áp dụng cho ảnh TRAIN ngay sau khi nạp (trước mosaic/affine):
  1. Giảm độ phân giải, xác suất 0,20: hệ số f ~ U(0,5; 0,8), bilinear xuống rồi bilinear lên đúng kích thước cũ.
  2. Gaussian blur, xác suất 0,15: kernel chọn đều {3, 5}, sigma ~ U(0,3; 1,0).
Không thêm nhiễu. Kích thước ảnh không đổi → hộp nhãn giữ nguyên. Validation/test không bị ảnh hưởng (augment=False).

Vì train 2 GPU chạy DDP trong tiến trình con, phép biến đổi được cài vào chính file ultralytics/data/base.py
(bọc BaseDataset.load_image) và bật/tắt bằng biến môi trường LOGOSPOT_DEGRADE=1, biến này được tiến trình con kế thừa.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

P_DOWN, DOWN_RANGE = 0.20, (0.5, 0.8)
P_BLUR, BLUR_KERNELS, BLUR_SIGMA = 0.15, (3, 5), (0.3, 1.0)
MARK_BEGIN, MARK_END = '# >>> LOGOSPOT_DEGRADE A1', '# <<< LOGOSPOT_DEGRADE A1'

PATCH_SRC = f'''
{MARK_BEGIN} (tự động thêm bởi logospot_degrade.install; xem notebook LogoSpot_v6_yolo26s_1280_rq4_degrade)
import os as _ls_os
import random as _ls_random


def _ls_degrade(im, rng=_ls_random):
    """Trả về (ảnh, đã_giảm_độ_phân_giải, đã_blur). Không sửa mảng đầu vào."""
    h, w = im.shape[:2]
    out, down, blur = im, False, False
    if rng.random() < {P_DOWN}:
        f = rng.uniform({DOWN_RANGE[0]}, {DOWN_RANGE[1]})
        small = cv2.resize(out, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_LINEAR)
        out, down = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), True
    if rng.random() < {P_BLUR}:
        k = rng.choice({BLUR_KERNELS})
        out, blur = cv2.GaussianBlur(out, (k, k), rng.uniform({BLUR_SIGMA[0]}, {BLUR_SIGMA[1]})), True
    return out, down, blur


if not getattr(BaseDataset.load_image, "_logospot_degrade", False):
    _ls_orig_load_image = BaseDataset.load_image

    def _ls_load_image(self, i, rect_mode=True, resize_short=False):
        im, hw0, hw = _ls_orig_load_image(self, i, rect_mode, resize_short)
        if self.augment and _ls_os.environ.get("LOGOSPOT_DEGRADE") == "1":
            im = _ls_degrade(im)[0]  # mảng mới khi có biến đổi -> bộ đệm ảnh gốc self.ims không bị sửa
        return im, hw0, hw

    _ls_load_image._logospot_degrade = True
    BaseDataset.load_image = _ls_load_image
{MARK_END}
'''


def install() -> Path:
    """Ghi PATCH_SRC vào cuối ultralytics/data/base.py (một lần). Trả về đường dẫn file đã sửa."""
    import importlib.util
    # chỉ tìm gói gốc: find_spec('ultralytics.data.base') sẽ import ultralytics.data (kéo theo loss.py) trước khi kịp sửa file
    path = Path(importlib.util.find_spec('ultralytics').origin).parent/'data'/'base.py'
    src = path.read_text(encoding='utf8')
    if MARK_BEGIN in src:  # cài lại bản mới nhất nếu đã có
        src = src[:src.index(MARK_BEGIN)].rstrip() + '\n'
    path.write_text(src + PATCH_SRC, encoding='utf8')
    return path


def degrade(im: np.ndarray, rng: random.Random):
    """Cùng phép biến đổi với bản cài trong Ultralytics (dùng để kiểm tra và vẽ ảnh minh họa)."""
    ns = {'cv2': cv2, 'BaseDataset': type('X', (), {'load_image': lambda *a: None})}
    body = PATCH_SRC.split('if not getattr')[0]
    exec(body, ns)
    return ns['_ls_degrade'](im, rng)
