"""LogoSpot — các thí nghiệm cải tiến mô hình sau E7 (Ultralytics 8.4.174).

Mọi thí nghiệm giữ nguyên công thức E7 trên v6.1 (YOLO26s, 1280 px, SGD lr0 0,01, scale 0,7, loss NWD w 0,5 C 32,
+493 ảnh bổ sung train, 50 epoch, batch 16) và chỉ thay MỘT yếu tố:

  K3_p2side    : thêm đầu dò P2/4 dạng NHÁNH PHỤ. Tầng 0–22 và ba đầu P3–P5 giữ nguyên như YOLO26s gốc nên nạp đủ trọng
                 số COCO; chỉ nhánh P2 (3 tầng) và nhánh P2 của Detect là mới. Nhánh P2 có 128 kênh thật để độ rộng
                 đầu dò (tính theo ch[0]) giữ như gốc (c2 = 32, c3 = 128). STAL giữ stride_val = 16 như mô hình gốc.
                 Khác K1: K1 chèn P2 vào giữa luồng neck (P3–P5 phải đi qua tầng mới) và làm hẹp đầu dò cả 4 mức.
  K4_ca2       : Coordinate Attention trên P3/P4/P5 (như K2) nhưng γ khởi tạo 0,1 (K2: 0, làm gradient về nhánh chú ý
                 bằng 0 lúc đầu) và γ không chịu weight decay (K2: có, kéo γ về 0).
  E8a_nwdassign: dùng NWD cả trong gán nhãn TAL: độ khớp = 0,5·CIoU + 0,5·NWD (C = 32 px), cho cả nhánh O2M và O2O.
                 E6/E7 mới chỉ dùng NWD trong loss hộp.
  E8b_scale09  : scale = 0,9 (E2 0,3 → giảm; E2b 0,7 → tăng; thử tiếp theo cùng chiều).
  E8c_tile     : thêm ô 640 px (chồng 25%, đúng lưới SAHI-lọc) cắt từ ảnh train gốc có logo nhỏ (cạnh dài ≤ 64 px);
                 khi train ở 1280 px ô được phóng ×2, khớp cách suy luận SAHI-lọc (slicing-aided fine-tuning).
  E8d_yolo26m  : YOLO26m thay YOLO26s (batch 8, nbs 64 giữ batch hiệu dụng 64).

Các bản vá ghi thẳng vào file của Ultralytics (giống logospot_nwd.py) để tiến trình DDP con cũng dùng được; bật/tắt bằng
biến môi trường. PHẢI gọi install_*() TRƯỚC khi import ultralytics.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

# ======================================================================================================================
# 1. Bản vá gán nhãn TAL: NWD trong độ khớp + tùy chọn cố định stride_val của STAL
# ======================================================================================================================
TAL_BEGIN, TAL_END = "# >>> LOGOSPOT_TAL", "# <<< LOGOSPOT_TAL"
TAL_PATCH = f'''
{TAL_BEGIN} (tự động thêm bởi logospot_cai_tien.install_tal_patch)
import os as _lc_os


def _lc_nwd(b1, b2, C):
    c1, c2 = (b1[..., :2] + b1[..., 2:]) / 2, (b2[..., :2] + b2[..., 2:]) / 2
    wh1, wh2 = (b1[..., 2:] - b1[..., :2]).clamp(min=0), (b2[..., 2:] - b2[..., :2]).clamp(min=0)
    w2 = ((c1 - c2) ** 2).sum(-1) + ((wh1 - wh2) ** 2).sum(-1) / 4
    return torch.exp(-torch.sqrt(w2.clamp(min=1e-7)) / C)


if not getattr(TaskAlignedAssigner.iou_calculation, "_logospot", False):
    _lc_orig_iou = TaskAlignedAssigner.iou_calculation
    _lc_orig_init = TaskAlignedAssigner.__init__

    def _lc_iou(self, gt_bboxes, pd_bboxes):
        o = _lc_orig_iou(self, gt_bboxes, pd_bboxes)
        if _lc_os.environ.get("LOGOSPOT_NWD_ASSIGN") != "1" or type(self) is not TaskAlignedAssigner:
            return o
        w = float(_lc_os.environ.get("LOGOSPOT_NWD_ASSIGN_W", "0.5"))
        C = float(_lc_os.environ.get("LOGOSPOT_NWD_ASSIGN_C", "32"))
        n = _lc_nwd(gt_bboxes.float(), pd_bboxes.float(), C).to(o.dtype)  # hộp ở đơn vị điểm ảnh (ảnh huấn luyện)
        return (1.0 - w) * o + w * n

    def _lc_init(self, *a, **k):
        _lc_orig_init(self, *a, **k)
        v = _lc_os.environ.get("LOGOSPOT_STAL_VAL")
        if v:
            self.stride_val = int(v)

    _lc_iou._logospot = True
    TaskAlignedAssigner.iou_calculation = _lc_iou
    TaskAlignedAssigner.__init__ = _lc_init
{TAL_END}
'''


def _pkg_file(*parts) -> Path:
    return Path(importlib.util.find_spec("ultralytics").origin).parent.joinpath(*parts)


def install_tal_patch() -> Path:
    path = _pkg_file("utils", "tal.py")
    src = path.read_text(encoding="utf8")
    if TAL_BEGIN in src:
        src = src[: src.index(TAL_BEGIN)].rstrip() + "\n"
    path.write_text(src + TAL_PATCH, encoding="utf8")
    return path


# ======================================================================================================================
# 2. CoordAtt v2 (γ khởi tạo khác 0, không weight decay)
# ======================================================================================================================
CA_MODULE = "logospot_coordatt2"
CA_SRC = r'''
import torch
import torch.nn as nn


class CoordAtt2(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021), dạng phần dư y = x + γ·x·a_h·a_w.

    So với K2: γ khởi tạo gamma0 (mặc định 0,1) thay vì 0 — với γ = 0 gradient về conv_h/conv_w bằng 0 nên nhánh chú ý
    không học được; tham số γ đặt tên chứa 'logit_scale' để Ultralytics xếp vào nhóm KHÔNG weight decay
    (engine/trainer.py, build_optimizer). Lúc khởi tạo a_h·a_w ≈ 0,25 nên đặc trưng chỉ bị nhân ~1,025: gần như giữ COCO.
    """

    def __init__(self, c1, reduction=32, gamma0=0.1):
        super().__init__()
        mip = max(8, c1 // reduction)
        self.conv1 = nn.Conv2d(c1, mip, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, c1, 1)
        self.conv_w = nn.Conv2d(mip, c1, 1)
        self.logit_scale_gamma = nn.Parameter(torch.full((1,), float(gamma0)))

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w.permute(0, 1, 3, 2)).sigmoid()
        return x + self.logit_scale_gamma * (x * a_h * a_w)
'''
CA_IMPORT = f"from ultralytics.nn.{CA_MODULE} import CoordAtt2  # LogoSpot K4\n"


def install_coordatt2() -> Path:
    tasks_py = _pkg_file("nn", "tasks.py")
    (tasks_py.parent / f"{CA_MODULE}.py").write_text(CA_SRC, encoding="utf8")
    src = tasks_py.read_text(encoding="utf8")
    if CA_IMPORT not in src:
        tasks_py.write_text(src + "\n" + CA_IMPORT, encoding="utf8")
    return tasks_py


# ======================================================================================================================
# 2b. Kiến trúc mới đợt 22/11: DySample (K6) và SPD-P2→P3 (K7)
# ======================================================================================================================
KT_MODULE = "logospot_kientruc2"
KT_SRC = r"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv


class DySample(nn.Module):
    '''DySample (Liu, Lu, Fu, Cao — 'Learning to Upsample by Learning to Sample', ICCV 2023), kiểu 'lp', phạm vi tĩnh 0,25.

    Chép theo mã chính thức (github.com/tiny-smart/dysample). Thay nn.Upsample 'nearest' trong neck: mỗi điểm đầu ra lấy mẫu
    song tuyến tại vị trí = lưới gốc + độ lệch học được (conv 1×1, khởi tạo N(0; 0,001)). Lúc khởi tạo ≈ phóng song tuyến.
    '''

    def __init__(self, in_channels, scale=2, groups=4):
        super().__init__()
        self.scale, self.groups = scale, groups
        assert in_channels >= groups and in_channels % groups == 0
        self.offset = nn.Conv2d(in_channels, 2 * groups * scale ** 2, 1)
        nn.init.normal_(self.offset.weight, 0, 0.001)
        nn.init.constant_(self.offset.bias, 0)
        self.register_buffer("init_pos", self._init_pos(), persistent=False)

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return torch.stack(torch.meshgrid([h, h], indexing="ij")).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def forward(self, x):
        offset = self.offset(x) * 0.25 + self.init_pos.to(x.dtype)
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H, device=x.device, dtype=x.dtype) + 0.5
        coords_w = torch.arange(W, device=x.device, dtype=x.dtype) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing="ij")).transpose(1, 2).unsqueeze(1).unsqueeze(0)
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.reshape(B, -1, H, W), self.scale).view(
            B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode="bilinear",
                             align_corners=False, padding_mode="border").view(B, -1, self.scale * H, self.scale * W)


class SPDInject(nn.Module):
    '''Đưa chi tiết P2/4 của backbone vào P3/8 của neck mà KHÔNG thêm đầu dò P2.

    Space-to-depth (SPD-Conv, Sunkara & Luo, ECML-PKDD 2022) biến P2 (C×H×W) thành 4C×H/2×W/2 không bỏ điểm ảnh nào,
    chiếu 1×1 về số kênh P3 rồi CỘNG vào P3 (ý tưởng SOEP/ASFP: lấy đặc trưng giàu vật nhỏ từ P2 qua SPD gộp vào P3,
    tránh chi phí đầu dò P2). BN cuối của nhánh chiếu khởi tạo γ = 0 (zero-init residual, Goyal và cộng sự 2017) nên lúc
    bắt đầu đầu ra đúng bằng P3 gốc (giữ trọng số COCO) mà gradient vẫn chảy vào γ của BN ngay bước đầu.
    from = [P2, P3]; số kênh đầu ra = kênh P3 (parse_model xử lý như CBFuse: c2 = ch[f[-1]]).
    '''
    _logospot_fuse_last = True

    def __init__(self, c_p2, c_out):
        super().__init__()
        self.proj = Conv(4 * c_p2, c_out, 1, 1)
        nn.init.zeros_(self.proj.bn.weight)

    def forward(self, x):
        p2, p3 = x
        spd = torch.cat([p2[..., ::2, ::2], p2[..., 1::2, ::2], p2[..., ::2, 1::2], p2[..., 1::2, 1::2]], 1)
        return p3 + self.proj(spd)
"""
KT_IMPORT = f"from ultralytics.nn.{KT_MODULE} import DySample, SPDInject  # LogoSpot K6/K7\n"
KT_FUSE_OLD = "        elif m is CBFuse:\n            c2 = ch[f[-1]]\n"
KT_FUSE_NEW = "        elif m is CBFuse or getattr(m, '_logospot_fuse_last', False):  # LogoSpot K7\n            c2 = ch[f[-1]]\n"


def install_kientruc2() -> Path:
    """Ghi module DySample/SPDInject vào ultralytics/nn và cho parse_model biết số kênh ra của SPDInject."""
    tasks_py = _pkg_file("nn", "tasks.py")
    (tasks_py.parent / f"{KT_MODULE}.py").write_text(KT_SRC, encoding="utf8")
    src = tasks_py.read_text(encoding="utf8")
    if KT_FUSE_NEW not in src:
        assert src.count(KT_FUSE_OLD) == 1, "Không tìm thấy đúng một nhánh CBFuse trong parse_model (khác phiên bản Ultralytics?)"
        src = src.replace(KT_FUSE_OLD, KT_FUSE_NEW)
    if KT_IMPORT not in src:
        src = src + "\n" + KT_IMPORT
    tasks_py.write_text(src, encoding="utf8")
    return tasks_py


# ======================================================================================================================
# 3. Kiến trúc: YAML + nạp trọng số COCO theo ánh xạ chỉ số tầng
# ======================================================================================================================
_HEAD_COMMON = """nc: 52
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
  - [-1, 1, Conv, [256, 3, 2]] # 17
  - [[-1, 13], 1, Concat, [1]] # 18
  - [-1, 2, C3k2, [512, True]] # 19 (P4/16)
  - [-1, 1, Conv, [512, 3, 2]] # 20
  - [[-1, 10], 1, Concat, [1]] # 21
  - [-1, 1, C3k2, [1024, True, 0.5, True]] # 22 (P5/32)
"""

YAMLS = {
    # Nhánh P2 lấy P3 của neck (tầng 16) phóng ×2, nối với đặc trưng backbone P2 (tầng 2). C3k2 [256] × width 0,5 = 128
    # kênh thật → ch[0] = 128 như gốc, nên mọi nhánh Detect giữ độ rộng và nạp được trọng số COCO.
    "p2side": _HEAD_COMMON + """  - [16, 1, nn.Upsample, [None, 2, "nearest"]] # 23
  - [[-1, 2], 1, Concat, [1]] # 24
  - [-1, 2, C3k2, [256, True]] # 25 (P2/4, 128 kênh thật)
  - [[25, 16, 19, 22], 1, Detect, [nc]] # 26
""",
    # CoordAtt2 nhận số kênh THẬT (đã nhân width 0,5); tham số: c1, reduction, gamma0
    "ca2": _HEAD_COMMON + """  - [16, 1, CoordAtt2, [128, 32, 0.1]] # 23 (P3)
  - [19, 1, CoordAtt2, [256, 32, 0.1]] # 24 (P4)
  - [22, 1, CoordAtt2, [512, 32, 0.1]] # 25 (P5)
  - [[23, 24, 25], 1, Detect, [nc]] # 26
""",
}
# K6: thay 2 tầng nn.Upsample (11, 14) bằng DySample; số kênh THẬT vào: tầng 10 = 512, tầng 13 = 256
_UP11 = '  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11\n'
_UP14 = '  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14\n'
assert _HEAD_COMMON.count(_UP11) == 1 and _HEAD_COMMON.count(_UP14) == 1
YAMLS["dys"] = (_HEAD_COMMON.replace(_UP11, "  - [-1, 1, DySample, [512, 2, 4]] # 11 (DySample thay nearest)\n")
                .replace(_UP14, "  - [-1, 1, DySample, [256, 2, 4]] # 14 (DySample thay nearest)\n")
                + "  - [[16, 19, 22], 1, Detect, [nc]] # 23\n")
# K7: chèn SPDInject ngay sau P3 của neck (tầng 17 mới) → nhánh P3 của Detect VÀ đường PAN đi xuống đều nhận chi tiết P2
_P3_LINE = "  - [-1, 2, C3k2, [256, True]] # 16 (P3/8)\n"
_cut = _HEAD_COMMON.index(_P3_LINE) + len(_P3_LINE)
YAMLS["spd"] = (_HEAD_COMMON[:_cut] + "  - [[2, 16], 1, SPDInject, [128, 128]] # 17 (SPD(P2/4) → cộng vào P3/8)\n" + """  - [-1, 1, Conv, [256, 3, 2]] # 18
  - [[-1, 13], 1, Concat, [1]] # 19
  - [-1, 2, C3k2, [512, True]] # 20 (P4/16)
  - [-1, 1, Conv, [512, 3, 2]] # 21
  - [[-1, 10], 1, Concat, [1]] # 22
  - [-1, 1, C3k2, [1024, True, 0.5, True]] # 23 (P5/32)
  - [[17, 20, 23], 1, Detect, [nc]] # 24
""")
assert _HEAD_COMMON[_cut:].count("\n") == 6, "phần sau tầng 16 của _HEAD_COMMON phải đúng 6 tầng (17–22)"
# tầng gốc → tầng mới; Detect gốc là tầng 23
LAYER_MAP = {"p2side": {**{i: i for i in range(23)}, 23: 26}, "ca2": {**{i: i for i in range(23)}, 23: 26},
             "dys": {i: i for i in range(24)},
             "spd": {**{i: i for i in range(17)}, **{i: i + 1 for i in range(17, 24)}}}
DETECT_BRANCH_SHIFT = {"p2side": 1, "ca2": 0, "dys": 0, "spd": 0}   # p2side: nhánh 0 của Detect là P2 mới; P3,P4,P5 → 1,2,3
NEW_LAYERS = {"p2side": {23, 24, 25}, "ca2": {23, 24, 25}, "dys": {11, 14}, "spd": {17}}


def _remap(k: str, variant: str):
    m = re.match(r"model\.(\d+)\.(.*)", k)
    if not m:
        return None
    li, rest = int(m.group(1)), m.group(2)
    if li not in LAYER_MAP[variant]:
        return None
    if li == 23 and DETECT_BRANCH_SHIFT[variant]:
        b = re.match(r"((?:one2one_)?cv[23])\.(\d+)\.(.*)", rest)
        if b:
            rest = f"{b.group(1)}.{int(b.group(2)) + DETECT_BRANCH_SHIFT[variant]}.{b.group(3)}"
    return f"model.{LAYER_MAP[variant][li]}.{rest}"


def build_init_checkpoint(variant: str, out_dir, names: dict, coco_weights: str = "yolo26s.pt"):
    """Dựng biến thể, nạp trọng số COCO theo ánh xạ tầng, kiểm tra, lưu checkpoint khởi tạo. Trả (đường dẫn, báo cáo)."""
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / f"yolo26s-{variant}-logospot.yaml"
    yaml_path.write_text(YAMLS[variant], encoding="utf8")
    model = YOLO(str(yaml_path), task="detect")
    model.model.names = dict(names)
    coco = YOLO(coco_weights).model.float().state_dict()   # COCO (yolo26s.pt) hoặc checkpoint E7 đã học logo (K5)
    tgt = model.model.state_dict()
    loaded, shape_skip, no_target = {}, [], []
    for k, v in coco.items():
        nk = _remap(k, variant)
        if nk is None or nk not in tgt:
            no_target.append(k)
        elif tgt[nk].shape != v.shape:
            shape_skip.append(k)
        else:
            loaded[nk] = v
    model.model.load_state_dict(loaded, strict=False)
    new = [k for k in tgt if k not in loaded]
    # Kiểm tra: chỉ được lệch ở lớp phân loại cuối (80 → 52 lớp) và đúng các tầng/nhánh mới
    assert not no_target, f"Có tensor COCO không có chỗ tương ứng: {no_target[:5]}"
    assert all(re.search(r"cv3\.\d+\.2\.(weight|bias)$", k) for k in shape_skip), f"Lệch shape ngoài lớp phân loại cuối: {shape_skip[:5]}"
    new_layers = sorted({int(k.split(".")[1]) for k in new})
    det = max(LAYER_MAP[variant].values())
    if variant == "p2side":
        assert set(new_layers) <= {23, 24, 25, det}, new_layers
        assert all(re.match(rf"model\.{det}\.(one2one_)?cv[23]\.(0\.|\d+\.2\.)", k) for k in new if k.startswith(f"model.{det}.")), \
            [k for k in new if k.startswith(f"model.{det}.")][:6]
    elif variant in ("dys", "spd"):
        assert set(new_layers) <= NEW_LAYERS[variant] | {det}, new_layers
        assert all(re.search(r"cv3\.\d+\.2\.(weight|bias)$", k) for k in new if k.startswith(f"model.{det}.")), \
            [k for k in new if k.startswith(f"model.{det}.")][:6]
    else:
        assert set(new_layers) <= {23, 24, 25, det}, new_layers
    report = {"variant": variant, "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
              "target_tensors": len(tgt), "loaded_from_coco": len(loaded), "coco_tensors": len(coco),
              "coco_skipped_shape(lop_phan_loai_cuoi)": len(shape_skip), "new_tensors": len(new), "new_layers": new_layers,
              "detect_channels": [int(m.weight.shape[0]) for m in (model.model.model[det].cv2[0][0].conv, model.model.model[det].cv3[0][0][0].conv)]}
    report["nguon_trong_so"] = str(coco_weights)
    ckpt = out_dir / f"yolo26s-{variant}-{Path(str(coco_weights)).stem}-init.pt"
    model.save(str(ckpt))
    return ckpt, report


# ======================================================================================================================
# 4. Ô 640 px có logo nhỏ cho E8c (slicing-aided fine-tuning)
# ======================================================================================================================
def slice_boxes(H, W, tile=640, overlap=0.25):
    """Chép nguyên logic sahi 0.14.0 slicing.get_slice_bboxes(auto_slice_resolution=False) để lưới ô khớp SAHI-lọc."""
    out = []
    y_max = y_min = 0
    yo, xo = int(overlap * tile), int(overlap * tile)
    while y_max < H:
        x_min = x_max = 0
        y_max = y_min + tile
        while x_max < W:
            x_max = x_min + tile
            if y_max > H or x_max > W:
                x_max = min(W, x_max); y_max = min(H, y_max)
                x_min = max(0, x_max - tile); y_min = max(0, y_max - tile)
            out.append([x_min, y_min, x_max, y_max])
            x_min = x_max - xo
        y_min = y_max - yo
    return out


def plan_tiles(W, H, boxes_xyxy, tile=640, overlap=0.25, small_px=64, keep_frac=0.6, amb_lo=0.25, max_tiles=4):
    """Chọn ô cho một ảnh. boxes_xyxy: list (cls, x1, y1, x2, y2) theo điểm ảnh gốc.

    Ô được chọn khi chứa trọn ít nhất một logo nhỏ (cạnh dài ≤ small_px) và không có logo nào bị cắt mơ hồ
    (phần còn lại từ amb_lo đến dưới keep_frac diện tích — không biết nên coi là logo hay nền). Trong ô, giữ hộp còn
    ≥ keep_frac diện tích (cắt theo biên ô). Ưu tiên ô có nhiều logo nhỏ nhất, tối đa max_tiles ô mỗi ảnh.
    """
    if max(W, H) <= tile:
        return []
    cand = []
    for (sx1, sy1, sx2, sy2) in slice_boxes(H, W, tile, overlap):
        kept, n_small, ambiguous = [], 0, False
        for c, x1, y1, x2, y2 in boxes_xyxy:
            a = max(x2 - x1, 1e-9) * max(y2 - y1, 1e-9)
            ix1, iy1, ix2, iy2 = max(x1, sx1), max(y1, sy1), min(x2, sx2), min(y2, sy2)
            inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
            f = inter / a
            if f >= keep_frac:
                kept.append((c, ix1 - sx1, iy1 - sy1, ix2 - sx1, iy2 - sy1))
                if f >= 0.999 and max(x2 - x1, y2 - y1) <= small_px:
                    n_small += 1
            elif f >= amb_lo:
                ambiguous = True
                break
        if not ambiguous and n_small:
            cand.append((n_small, (sx1, sy1, sx2, sy2), kept))
    cand.sort(key=lambda t: -t[0])
    return cand[:max_tiles]


def make_tiles(train_img_dir, train_lab_dir, skip_names, out_img_dir, out_lab_dir, **kw):
    """Cắt ô cho mọi ảnh trong train_img_dir (trừ skip_names: ảnh tăng cường offline). Ghi JPEG q95 + nhãn YOLO."""
    from PIL import Image, ImageOps

    out_img_dir, out_lab_dir = Path(out_img_dir), Path(out_lab_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True); out_lab_dir.mkdir(parents=True, exist_ok=True)
    stats = {"images_seen": 0, "images_tiled": 0, "tiles": 0, "boxes": 0, "small_boxes_full": 0}
    for p in sorted(Path(train_img_dir).iterdir()):
        if p.name in skip_names:
            continue
        lab = Path(train_lab_dir) / (p.stem + ".txt")
        if not lab.is_file():
            continue
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        stats["images_seen"] += 1
        im = Image.open(p)
        im = ImageOps.exif_transpose(im).convert("RGB")
        W, H = im.size
        bx = [(int(c), (float(x) - float(w) / 2) * W, (float(y) - float(h) / 2) * H, (float(x) + float(w) / 2) * W,
               (float(y) + float(h) / 2) * H) for c, x, y, w, h in rows]
        plan = plan_tiles(W, H, bx, **kw)
        if not plan:
            continue
        stats["images_tiled"] += 1
        for j, (n_small, (sx1, sy1, sx2, sy2), kept) in enumerate(plan):
            tw, th = sx2 - sx1, sy2 - sy1
            name = f"tile_{p.stem}_{j}"
            im.crop((sx1, sy1, sx2, sy2)).save(out_img_dir / f"{name}.jpg", quality=95, subsampling=0)
            lines = [f"{c} {(x1 + x2) / 2 / tw:.6f} {(y1 + y2) / 2 / th:.6f} {(x2 - x1) / tw:.6f} {(y2 - y1) / th:.6f}"
                     for c, x1, y1, x2, y2 in kept]
            (out_lab_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")
            stats["tiles"] += 1; stats["boxes"] += len(kept); stats["small_boxes_full"] += n_small
    return stats


# ======================================================================================================================
# 5. Đánh giá SAHI-lọc trên validation (giống prototype/logospot_core.py và merge.py, cấu hình S1280_nms_f64)
# ======================================================================================================================
IMGSZ, CONF, IOU, MAX_DET = 1280, 0.001, 0.7, 300
TILE, OVERLAP, FILT, EDGE, NMS_IOU, TOPK = 640, 0.25, 64, 2, 0.6, 100


def _pred(model, img, device):
    import numpy as np
    r = model.predict(img, imgsz=IMGSZ, conf=CONF, iou=IOU, max_det=MAX_DET, device=device, verbose=False)[0]
    b = r.boxes
    return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1)


def _iou(b, B):
    import numpy as np
    iw = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    inter = iw * ih
    a = (b[2] - b[0]) * (b[3] - b[1]); A = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (a + A - inter).clip(1e-9)


def _nms_by_class(P, thr=NMS_IOU):
    import numpy as np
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


def _tile_filter(p, box, W, H):
    import numpy as np
    sx1, sy1, sx2, sy2 = box
    w = p[:, 2] - p[:, 0]; h = p[:, 3] - p[:, 1]
    keep = np.maximum(w, h) <= FILT
    if sx1 != 0: keep &= p[:, 0] > sx1 + EDGE
    if sy1 != 0: keep &= p[:, 1] > sy1 + EDGE
    keep &= (p[:, 2] < sx2 - EDGE) | (sx2 >= W)
    keep &= (p[:, 3] < sy2 - EDGE) | (sy2 >= H)
    return p[keep]


def infer(model, img, device, mode):
    """mode 'full': một lượt; 'sahi': SAHI-lọc. Trả P[N,6] = x1,y1,x2,y2,score,cls (top-100)."""
    import numpy as np
    P = _pred(model, img, device)
    if mode == "sahi":
        H, W = img.shape[:2]
        parts = [P]
        for (x1, y1, x2, y2) in (slice_boxes(H, W, TILE, OVERLAP) if max(H, W) > TILE else []):
            p = _pred(model, img[y1:y2, x1:x2], device)
            p[:, [0, 2]] += x1; p[:, [1, 3]] += y1
            parts.append(_tile_filter(p, (x1, y1, x2, y2), W, H))
        P = np.concatenate(parts); P = P[P[:, 4] >= CONF]; P = _nms_by_class(P)
    return P[np.argsort(-P[:, 4], kind="stable")][:TOPK]


def coco_groups(gt_json, dets):
    """AP chung / quốc tế (cat ≤ 32) / Việt Nam (cat > 32) bằng pycocotools, như SAHI/ev.py."""
    import contextlib, copy, io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = json.loads(Path(gt_json).read_text(encoding="utf8")) if not isinstance(gt_json, dict) else gt_json
    present = sorted({a["category_id"] for a in gt["annotations"]})
    out = {}
    for g, cats in (("all", None), ("quoc_te", [c for c in present if c <= 32]), ("VN", [c for c in present if c > 32])):
        with contextlib.redirect_stdout(io.StringIO()):
            G = COCO(); G.dataset = copy.deepcopy(gt); G.createIndex()
            E = COCOeval(G, G.loadRes(dets), "bbox")
            if cats is not None:
                E.params.catIds = cats
            E.evaluate(); E.accumulate(); E.summarize()
        out[g] = dict(zip(["AP", "AP50", "AP75", "APs", "APm", "APl"], map(float, E.stats[:6])))
    return out


def eval_val(model, gt_json, img_dir, device, modes=("full", "sahi")):
    """Chạy một lượt và SAHI-lọc trên toàn bộ ảnh trong gt_json; trả {mode: {all/quoc_te/VN: AP...}, 'n_images': …}."""
    import numpy as np
    from PIL import Image, ImageOps
    gt = json.loads(Path(gt_json).read_text(encoding="utf8"))
    res, dets_all = {}, {}
    for mode in modes:
        dets = []
        for info in gt["images"]:
            im = ImageOps.exif_transpose(Image.open(Path(img_dir) / info["file_name"])).convert("RGB")
            img = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
            for x1, y1, x2, y2, s, c in infer(model, img, device, mode):
                dets.append({"image_id": info["id"], "category_id": int(c) + 1, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
        res[mode] = coco_groups(gt, dets); dets_all[mode] = dets
    res["n_images"] = len(gt["images"])
    return res, dets_all
