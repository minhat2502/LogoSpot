"""LogoSpot v6 — biến thể kiến trúc YOLO26s cho logo nhỏ (Ultralytics 8.4.174).

Ba biến thể (so với YOLO26s gốc, mọi siêu tham số giữ như cấu hình đã chốt):
  A1  p2     : thêm đầu dò P2/4 (file yolo26-p2.yaml có sẵn trong Ultralytics).
  A2  ca     : Coordinate Attention (Hou, Zhou, Feng — CVPR 2021) trên 3 đầu ra neck P3/P4/P5, trước Detect.
  A3  p2ca   : P2 + Coordinate Attention trên 4 đầu ra P2/P3/P4/P5.

Hai vấn đề kỹ thuật được xử lý ở đây:
  1. Trọng số COCO được nạp theo tên tầng có chỉ số ("model.17...."). Thêm/chèn tầng làm dịch chỉ số → các tầng sau
     mất trọng số COCO. `build_init_checkpoint` ánh xạ lại chỉ số tầng (và nhánh Detect) rồi lưu một checkpoint khởi tạo,
     in rõ bao nhiêu tensor được nạp.
  2. Khi train 2 GPU, Ultralytics chạy DDP trong tiến trình con; module tự viết chỉ khai báo trong notebook sẽ không tồn
     tại ở đó. `install()` ghi file module vào thư mục ultralytics/nn đã cài và thêm một dòng import vào tasks.py.

CoordAtt dùng dạng phần dư có hệ số học được khởi tạo 0:  y = x + γ · (x · a_h · a_w),  γ = 0 lúc đầu
→ lúc bắt đầu train mô hình đúng bằng mô hình gốc đã nạp COCO; attention chỉ được dùng khi việc học thấy có ích.
(Khác bài gốc y = x · a_h · a_w; ghi rõ trong báo cáo. Lý do: bản gốc nhân đặc trưng với ~0,25 lúc khởi tạo, phá
đặc trưng COCO đã học ở neck/head.)
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn

MODULE_SRC = r'''
import torch
import torch.nn as nn


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021), dạng phần dư y = x + gamma * x * a_h * a_w, gamma khởi tạo 0.

    Args:
        c1 (int): số kênh vào (= số kênh ra).
        reduction (int): hệ số giảm kênh ở tầng 1x1 dùng chung (bài gốc: 32).
    """

    def __init__(self, c1, reduction=32):
        super().__init__()
        mip = max(8, c1 // reduction)
        self.conv1 = nn.Conv2d(c1, mip, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, c1, 1)
        self.conv_w = nn.Conv2d(mip, c1, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                       # N,C,H,1  (pool theo phương ngang)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)   # N,C,W,1  (pool theo phương dọc)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        a_h = self.conv_h(y_h).sigmoid()                        # N,C,H,1
        a_w = self.conv_w(y_w.permute(0, 1, 3, 2)).sigmoid()    # N,C,1,W
        return x + self.gamma * (x * a_h * a_w)
'''

MODULE_NAME = "logospot_coordatt"
IMPORT_LINE = f"from ultralytics.nn.{MODULE_NAME} import CoordAtt  # LogoSpot: module tự viết\n"


def install(verbose=True):
    """Ghi CoordAtt vào gói ultralytics đã cài (để DDP 2 GPU và việc nạp checkpoint đều thấy). Gọi TRƯỚC khi train."""
    import ultralytics.nn.tasks as tasks

    nn_dir = Path(tasks.__file__).parent
    (nn_dir / f"{MODULE_NAME}.py").write_text(MODULE_SRC, encoding="utf8")
    tasks_py = Path(tasks.__file__)
    src = tasks_py.read_text(encoding="utf8")
    if IMPORT_LINE not in src:
        tasks_py.write_text(src + "\n" + IMPORT_LINE, encoding="utf8")
    import importlib

    mod = importlib.import_module(f"ultralytics.nn.{MODULE_NAME}")
    tasks.CoordAtt = mod.CoordAtt  # tiến trình hiện tại (tasks đã import trước khi vá)
    if verbose:
        print("CoordAtt đã cài vào", nn_dir)
    return mod.CoordAtt


# ----------------------------------------------------------------------------------------------------------------------
# File cấu hình kiến trúc (thang 's': width 0.5 → số kênh thực = YAML × 0.5, tối đa 1024)
# ----------------------------------------------------------------------------------------------------------------------
_HEADER = """nc: 52
end2end: True
reg_max: 1
scales:
  s: [0.50, 0.50, 1024]
backbone:
  - [-1, 1, Conv, [64, 3, 2]] # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]] # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]] # 2
  - [-1, 1, Conv, [256, 3, 2]] # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]] # 4
  - [-1, 1, Conv, [512, 3, 2]] # 5-P4/16
  - [-1, 2, C3k2, [512, True]] # 6
  - [-1, 1, Conv, [1024, 3, 2]] # 7-P5/32
  - [-1, 2, C3k2, [1024, True]] # 8
  - [-1, 1, SPPF, [1024, 5, 3, True]] # 9
  - [-1, 2, C2PSA, [1024]] # 10
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11
  - [[-1, 6], 1, Concat, [1]] # 12
  - [-1, 2, C3k2, [512, True]] # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14
  - [[-1, 4], 1, Concat, [1]] # 15
  - [-1, 2, C3k2, [256, True]] # 16 (P3/8)
"""

_BASE_TAIL = """  - [-1, 1, Conv, [256, 3, 2]] # 17
  - [[-1, 13], 1, Concat, [1]] # 18
  - [-1, 2, C3k2, [512, True]] # 19 (P4/16)
  - [-1, 1, Conv, [512, 3, 2]] # 20
  - [[-1, 10], 1, Concat, [1]] # 21
  - [-1, 1, C3k2, [1024, True, 0.5, True]] # 22 (P5/32)
"""

_P2_TAIL = """  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 17
  - [[-1, 2], 1, Concat, [1]] # 18
  - [-1, 2, C3k2, [128, True]] # 19 (P2/4)
  - [-1, 1, Conv, [128, 3, 2]] # 20
  - [[-1, 16], 1, Concat, [1]] # 21
  - [-1, 2, C3k2, [256, True]] # 22 (P3/8)
  - [-1, 1, Conv, [256, 3, 2]] # 23
  - [[-1, 13], 1, Concat, [1]] # 24
  - [-1, 2, C3k2, [512, True]] # 25 (P4/16)
  - [-1, 1, Conv, [512, 3, 2]] # 26
  - [[-1, 10], 1, Concat, [1]] # 27
  - [-1, 1, C3k2, [1024, True, 0.5, True]] # 28 (P5/32)
"""

# CoordAtt nhận số kênh thực (đã nhân width 0.5) vì Ultralytics không tự suy số kênh cho module lạ.
YAMLS = {
    "base": _HEADER + _BASE_TAIL + "  - [[16, 19, 22], 1, Detect, [nc]] # 23\n",
    "p2": _HEADER + _P2_TAIL + "  - [[19, 22, 25, 28], 1, Detect, [nc]] # 29\n",
    "ca": _HEADER + _BASE_TAIL + """  - [16, 1, CoordAtt, [128]] # 23 (P3)
  - [19, 1, CoordAtt, [256]] # 24 (P4)
  - [22, 1, CoordAtt, [512]] # 25 (P5)
  - [[23, 24, 25], 1, Detect, [nc]] # 26
""",
    "p2ca": _HEADER + _P2_TAIL + """  - [19, 1, CoordAtt, [64]] # 29 (P2)
  - [22, 1, CoordAtt, [128]] # 30 (P3)
  - [25, 1, CoordAtt, [256]] # 31 (P4)
  - [28, 1, CoordAtt, [512]] # 32 (P5)
  - [[29, 30, 31, 32], 1, Detect, [nc]] # 33
""",
}

# Ánh xạ chỉ số tầng của YOLO26s gốc (COCO) → biến thể. Tầng 0–16 giữ nguyên ở mọi biến thể.
#   p2 : neck đi xuống P3→P5 (gốc 17–22) nằm ở 23–28; Detect 23→29 và nhánh i (P3,P4,P5) → i+1 (nhánh 0 là P2 mới).
#   ca : 0–22 giữ nguyên; Detect 23→26.
LAYER_MAP = {
    "base": {i: i for i in range(24)},
    "p2": {**{i: i for i in range(17)}, **{i: i + 6 for i in range(17, 24)}},
    "ca": {**{i: i for i in range(23)}, 23: 26},
    "p2ca": {**{i: i for i in range(17)}, **{i: i + 6 for i in range(17, 23)}, 23: 33},
}
DETECT_BRANCH_SHIFT = {"base": 0, "p2": 1, "ca": 0, "p2ca": 1}


def remap_key(k, variant):
    """Đổi tên một khóa trong state_dict COCO sang tên tương ứng ở biến thể; None nếu không có chỗ tương ứng."""
    m = re.match(r"model\.(\d+)\.(.*)", k)
    if not m:
        return None
    li, rest = int(m.group(1)), m.group(2)
    if li not in LAYER_MAP[variant]:
        return None
    new_li = LAYER_MAP[variant][li]
    if li == 23 and DETECT_BRANCH_SHIFT[variant]:
        b = re.match(r"((?:one2one_)?cv[23])\.(\d+)\.(.*)", rest)
        if b:
            rest = f"{b.group(1)}.{int(b.group(2)) + DETECT_BRANCH_SHIFT[variant]}.{b.group(3)}"
    return f"model.{new_li}.{rest}"


def build_init_checkpoint(variant, out_dir=".", coco_weights="yolo26s.pt", names=None, verbose=True):
    """Dựng mô hình biến thể, nạp trọng số COCO theo ánh xạ chỉ số, lưu checkpoint khởi tạo. Trả về (đường dẫn, báo cáo)."""
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / f"yolo26s-{variant}-logospot.yaml"
    yaml_path.write_text(YAMLS[variant], encoding="utf8")
    model = YOLO(str(yaml_path), task="detect")
    if names is not None:
        model.model.names = dict(names)
    coco = YOLO(coco_weights).model.float().state_dict()
    tgt = model.model.state_dict()
    loaded, shape_skip, no_target = {}, [], []
    for k, v in coco.items():
        nk = remap_key(k, variant)
        if nk is None or nk not in tgt:
            no_target.append(k)
        elif tgt[nk].shape != v.shape:
            shape_skip.append(k)
        else:
            loaded[nk] = v
    model.model.load_state_dict(loaded, strict=False)
    new_keys = [k for k in tgt if k not in loaded]
    report = {
        "variant": variant,
        "params_M": sum(p.numel() for p in model.model.parameters()) / 1e6,
        "target_tensors": len(tgt),
        "loaded_from_coco": len(loaded),
        "coco_tensors": len(coco),
        "coco_skipped_shape": len(shape_skip),
        "coco_no_target": len(no_target),
        "new_or_reinit_tensors": len(new_keys),
        "new_or_reinit_layers": sorted({int(k.split(".")[1]) for k in new_keys}),
        "coco_skipped_examples": (shape_skip + no_target)[:8],
    }
    ckpt = out_dir / f"yolo26s-{variant}-logospot-init.pt"
    model.save(str(ckpt))
    if verbose:
        print({k: v for k, v in report.items() if k != "coco_skipped_examples"})
    return ckpt, report


def naive_transfer_count(variant, out_dir=".", coco_weights="yolo26s.pt"):
    """Số tensor COCO nạp được nếu KHÔNG ánh xạ lại chỉ số (cách mặc định của Ultralytics) — để so sánh."""
    from ultralytics import YOLO

    yaml_path = Path(out_dir) / f"yolo26s-{variant}-logospot.yaml"
    yaml_path.write_text(YAMLS[variant], encoding="utf8")
    tgt = YOLO(str(yaml_path), task="detect").model.state_dict()
    coco = YOLO(coco_weights).model.float().state_dict()
    return sum(1 for k, v in coco.items() if k in tgt and tgt[k].shape == v.shape), len(tgt)
