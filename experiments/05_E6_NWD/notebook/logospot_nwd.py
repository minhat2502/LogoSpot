"""LogoSpot v6 — E6 (thay đổi loss): trộn NWD vào loss hộp của YOLO26s, Ultralytics 8.4.174.

NWD (Normalized Gaussian Wasserstein Distance; Wang và cộng sự, arXiv 2110.13389): coi mỗi hộp là phân phối Gauss 2 chiều,
  W2² = ‖c_p − c_g‖² + (‖wh_p − wh_g‖²) / 4,   NWD = exp(−√W2² / C).
Với hộp vài điểm ảnh, IoU đổi rất mạnh khi lệch 1–2 px (và bằng 0 khi không chồng nhau) nên gradient kém;
NWD thay đổi trơn theo khoảng cách tâm và kích thước, kể cả khi hai hộp không giao nhau.

Thiết kế đăng ký trước:
  loss_box = (1 − w)·(1 − CIoU) + w·(1 − NWD),  w = 0,5,  C = 32 px (ngưỡng "small" của COCO; tính trên ảnh huấn luyện 1280).
  Lý do chọn C = 32 thay vì kích thước trung bình của bộ dữ liệu (111,6 px trên ảnh 1280, bị kéo lên bởi logo quốc tế lớn):
  mục tiêu là logo nhỏ; với C = 112, lệch 4 px chỉ phạt 0,035 nên NWD gần như không có tác dụng.
  Áp dụng cho cả hai nhánh O2M và O2O của YOLO26 (cùng dùng BboxLoss). Không đổi assigner, kiến trúc, siêu tham số E5.
  Cột "box_loss" trong results.csv khi đó là loss đã trộn (không so trực tiếp giá trị loss với E5).

Cài vào chính file ultralytics/utils/loss.py để tiến trình DDP 2 GPU dùng được; bật bằng LOGOSPOT_NWD=1.
"""
from __future__ import annotations
from pathlib import Path

NWD_W, NWD_C = 0.5, 32.0
MARK_BEGIN, MARK_END = '# >>> LOGOSPOT_NWD E6', '# <<< LOGOSPOT_NWD E6'

PATCH_SRC = f'''
{MARK_BEGIN} (tự động thêm bởi logospot_nwd.install; xem notebook LogoSpot_v6_yolo26s_1280_e6_nwd)
import os as _ls_os


def _ls_nwd(b1, b2, C):
    """NWD giữa hai tập hộp xyxy (cùng đơn vị điểm ảnh), trả về tensor (N,)."""
    c1, c2 = (b1[..., :2] + b1[..., 2:]) / 2, (b2[..., :2] + b2[..., 2:]) / 2
    wh1, wh2 = (b1[..., 2:] - b1[..., :2]).clamp(min=0), (b2[..., 2:] - b2[..., :2]).clamp(min=0)
    w2 = ((c1 - c2) ** 2).sum(-1) + ((wh1 - wh2) ** 2).sum(-1) / 4
    return torch.exp(-torch.sqrt(w2.clamp(min=1e-7)) / C)


if not getattr(BboxLoss.forward, "_logospot_nwd", False):
    _ls_orig_bbox_forward = BboxLoss.forward

    def _ls_bbox_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                         target_scores_sum, fg_mask, imgsz, stride):
        loss_iou, loss_dfl = _ls_orig_bbox_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                                                   target_scores, target_scores_sum, fg_mask, imgsz, stride)
        if _ls_os.environ.get("LOGOSPOT_NWD") != "1":
            return loss_iou, loss_dfl
        w = float(_ls_os.environ.get("LOGOSPOT_NWD_W", "{NWD_W}"))
        C = float(_ls_os.environ.get("LOGOSPOT_NWD_C", "{NWD_C}"))
        idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[idx].sum(-1, keepdim=True)
        s = stride.view(1, -1, 1).to(pred_bboxes.dtype)  # hộp đang ở đơn vị ô lưới -> nhân stride để ra điểm ảnh
        nwd = _ls_nwd((pred_bboxes * s)[idx], (target_bboxes * s)[idx], C).unsqueeze(-1)
        loss_nwd = ((1.0 - nwd) * weight).sum() / target_scores_sum
        return (1.0 - w) * loss_iou + w * loss_nwd, loss_dfl

    _ls_bbox_forward._logospot_nwd = True
    BboxLoss.forward = _ls_bbox_forward
{MARK_END}
'''


def install() -> Path:
    """Ghi PATCH_SRC vào cuối ultralytics/utils/loss.py (thay bản cũ nếu có). Trả về đường dẫn file."""
    import importlib.util
    path = Path(importlib.util.find_spec('ultralytics').origin).parent/'utils'/'loss.py'  # không import gói con
    src = path.read_text(encoding='utf8')
    if MARK_BEGIN in src:
        src = src[:src.index(MARK_BEGIN)].rstrip() + '\n'
    path.write_text(src + PATCH_SRC, encoding='utf8')
    return path


def nwd_example(C: float = NWD_C):
    """Bảng so sánh IoU và NWD khi lệch tâm 4 px cho hộp vuông cạnh s (dùng để minh họa trong báo cáo)."""
    import math
    rows = []
    for s in (8, 16, 32, 64, 200):
        iou = max(0, s - 4) * s / (2 * s * s - max(0, s - 4) * s)
        rows.append({'canh_px': s, 'IoU': round(iou, 3), 'NWD': round(math.exp(-4 / C), 3)})
    return rows
