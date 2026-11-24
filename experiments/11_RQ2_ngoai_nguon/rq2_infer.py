# Suy luận E7 trên tập ngoài nguồn (một lượt @1280 và SAHI-lọc), cùng tham số lúc chấm test:
# conf 0.001, IoU NMS 0.7, max_det 300, giữ 100 hộp điểm cao nhất mỗi ảnh.
import csv, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def yolo_to_coco(img_dir, lbl_dir, classes, meta_csv=None, label_classes=None):
    """Đọc ảnh + nhãn YOLO -> COCO dict theo thứ tự lớp của mô hình (classes).
    label_classes: thứ tự lớp trong tệp nhãn (vd. classes.txt do Label Studio xuất); ánh xạ theo TÊN.
    group_id lấy từ metadata.csv nếu có; dòng keep=0 bị bỏ."""
    label_classes = label_classes or classes
    unknown = [n for n in label_classes if n not in classes]
    assert not unknown, f"Tên lớp không có trong mô hình: {unknown}"
    remap = {i: classes.index(n) for i, n in enumerate(label_classes)}
    meta = {}
    if meta_csv and Path(meta_csv).exists():
        with open(meta_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                meta[Path(r["file"]).name] = r
    cats = [{"id": i + 1, "name": n, "supercategory": "brand"} for i, n in enumerate(classes)]
    images, anns, aid = [], [], 0
    files = sorted(p for p in Path(img_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    missing = []
    for k, p in enumerate(files, 1):
        m = meta.get(p.name, {})
        if m and str(m.get("keep", "1")).strip() in ("0", "x", "X", "no"):
            continue
        im = ImageOps.exif_transpose(Image.open(p)); W, H = im.size
        images.append({"id": k, "file_name": str(p), "width": W, "height": H,
                       "group_id": m.get("group_id") or f"img_{p.stem}", "source": m.get("source", ""),
                       "brand_query": m.get("brand_query", "")})
        lp = Path(lbl_dir) / (p.stem + ".txt")
        if not lp.exists():
            missing.append(p.name); continue
        for line in lp.read_text().split("\n"):
            v = line.split()
            if len(v) < 5:
                continue
            c, x, y, w, h = int(v[0]), *map(float, v[1:5])
            bw, bh = w * W, h * H
            aid += 1
            anns.append({"id": aid, "image_id": k, "category_id": remap[c] + 1,
                         "bbox": [(x - w / 2) * W, (y - h / 2) * H, bw, bh], "area": bw * bh, "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": cats}, missing


def run(model, gt, mode, L, device=0):
    """mode 'full' = một lượt; 'sahi' = SAHI-lọc (L = module latency_core)."""
    fn = L.single_pass if mode == "full" else L.sahi_loc
    dets = []
    for im in gt["images"]:
        img = L.decode(open(im["file_name"], "rb").read())
        P, _ = fn(model, img, 0.001, device, False)
        for x1, y1, x2, y2, s, c in P:
            dets.append({"image_id": im["id"], "category_id": int(c) + 1,
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return dets
