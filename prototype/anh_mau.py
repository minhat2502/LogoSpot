"""Ảnh mẫu có nhãn cho buổi trình diễn: đọc danh sách và chấm đúng/sai/bỏ sót trên từng ảnh.

Cách ghép giống cách đã dùng để chọn ngưỡng hiển thị (Mục 3.8.1): cùng lớp, IoU >= 0,5,
xét dự đoán theo điểm tin cậy giảm dần, mỗi hộp nhãn chỉ ghép một lần.
"""
import json
from pathlib import Path


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(dets, gts, iou_thr=0.5):
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["confidence"])   # sorted ổn định
    used, pairs, false = set(), [], []
    for i in order:
        best, best_iou = None, iou_thr - 1e-9
        for j, gt in enumerate(gts):
            if j in used or gt["brand_name"] != dets[i]["brand_name"]:
                continue
            v = iou(dets[i]["bbox_xyxy"], gt["bbox_xyxy"])
            if v >= best_iou:
                best, best_iou = j, v
        if best is None:
            false.append(i)
        else:
            used.add(best); pairs.append([i, best, round(best_iou, 4)])
    tp, fp = len(pairs), len(false); fn = len(gts) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "iou_thr": iou_thr,
            "precision": tp / (tp + fp) if dets else None,
            "recall": tp / len(gts) if gts else None,
            "pairs": pairs, "false": false, "missed": [j for j in range(len(gts)) if j not in used]}


def load_samples(path):
    """{id: mẫu}; mẫu = {id, file, group, width, height, gt, path}. Thiếu tệp danh sách hoặc ảnh thì bỏ qua."""
    path = Path(path)
    if not path.is_file():
        return {}
    meta = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for s in meta.get("samples", []):
        p = path.parent / s["file"]
        if p.is_file():
            out[s["id"]] = {**s, "path": p}
    return out
