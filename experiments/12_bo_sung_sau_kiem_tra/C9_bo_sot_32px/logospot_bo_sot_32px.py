"""
Tính lại "các lớp Việt Nam bị bỏ sót cả logo từ 32 px trở lên" cho cấu hình cuối
(YOLO26s E7, nhãn v6.1, tập validation), theo đúng cách khóa luận Mục 3.6 đã làm với E6/v6:

- Suy luận một lượt, ảnh vào 1280 px, ngưỡng tin cậy 0,25.
- Ghép dự đoán với nhãn theo cách của ma trận nhầm lẫn Ultralytics:
  mọi cặp (nhãn, dự đoán) có IoU > 0,45, bất kể lớp; sắp IoU giảm dần; mỗi nhãn
  và mỗi dự đoán chỉ ghép một lần.
  + ghép được và cùng lớp  -> phát hiện đúng
  + ghép được nhưng khác lớp -> nhầm thương hiệu
  + không ghép được         -> bỏ sót
- Kích thước = cạnh ngắn của hộp trên ảnh gốc (đã xoay theo EXIF).

Chạy trên Kaggle (GPU):
    !pip install -q ultralytics
    !python logospot_bo_sot_32px.py \
        --weights /kaggle/input/<checkpoint-e7>/best.pt \
        --data /kaggle/input/<logospot-v61>/data.yaml \
        --split val --imgsz 1280 --out bo_sot_E7_seed2026.csv

Nếu có cả hai seed thì chạy hai lần với hai checkpoint (42 và 2026) rồi gửi lại hai file CSV
và phần in ra màn hình.
"""
import argparse, csv, os, sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

VN_CLASSES_DEFAULT = [
    "acb", "agribank", "bidv", "mbbank", "techcombank", "vietcombank", "vietinbank", "vpbank",
    "fpt", "mobifone", "viettel", "vnpt", "bitis", "canifa", "owen", "yody",
    "sabeco", "vinfast", "vinamilk", "thtruemilk",
]
BINS = [(0, 10, "<10 px"), (10, 20, "10-20 px"), (20, 32, "20-32 px"), (32, 1e9, ">=32 px")]
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def box_iou(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    ab = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match_like_ultralytics(gt_xyxy, gt_cls, pr_xyxy, pr_cls, iou_thr):
    """Trả về mảng trạng thái cho từng nhãn: 'tp', 'confused', 'missed'."""
    status = np.array(["missed"] * len(gt_xyxy), dtype=object)
    if len(gt_xyxy) == 0 or len(pr_xyxy) == 0:
        return status
    iou = box_iou(gt_xyxy, pr_xyxy)
    gi, pj = np.where(iou > iou_thr)
    if len(gi) == 0:
        return status
    m = np.stack([gi, pj, iou[gi, pj]], 1)
    m = m[m[:, 2].argsort()[::-1]]
    m = m[np.unique(m[:, 1], return_index=True)[1]]   # mỗi dự đoán một lần
    m = m[m[:, 2].argsort()[::-1]]
    m = m[np.unique(m[:, 0], return_index=True)[1]]   # mỗi nhãn một lần
    for g, p, _ in m:
        g, p = int(g), int(p)
        status[g] = "tp" if gt_cls[g] == pr_cls[p] else "confused"
    return status


def resolve_split(data, split):
    root = Path(data.get("path", "."))
    entry = data[split]
    entries = entry if isinstance(entry, list) else [entry]
    imgs = []
    for e in entries:
        p = Path(e)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            imgs += sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_EXT)
        else:  # tệp .txt liệt kê ảnh
            imgs += [Path(l.strip()) if Path(l.strip()).is_absolute() else root / l.strip()
                     for l in open(p) if l.strip()]
    return imgs


def label_path(img_path):
    s = str(img_path)
    i = s.rfind(f"{os.sep}images{os.sep}")
    if i < 0:
        sys.exit(f"Không suy ra được thư mục labels từ {img_path}")
    return Path(s[:i] + f"{os.sep}labels{os.sep}" + s[i + 8:]).with_suffix(".txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="data.yaml của LogoSpot v6.1")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-match", type=float, default=0.45)
    ap.add_argument("--device", default=0)
    ap.add_argument("--vn-classes", nargs="*", default=VN_CLASSES_DEFAULT)
    ap.add_argument("--out", default="bo_sot_32px.csv")
    a = ap.parse_args()

    from ultralytics import YOLO

    data = yaml.safe_load(open(a.data))
    names = data["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    vn_ids = {i for i, n in enumerate(names) if n.lower() in {c.lower() for c in a.vn_classes}}
    if len(vn_ids) != 20:
        print(f"CẢNH BÁO: tìm thấy {len(vn_ids)} lớp Việt Nam (mong đợi 20). Kiểm tra --vn-classes.")

    imgs = resolve_split(data, a.split)
    print(f"{len(imgs)} ảnh trong tập {a.split}")
    model = YOLO(a.weights)

    rows = []  # mỗi nhãn một dòng
    for k, ip in enumerate(imgs):
        with Image.open(ip) as im:
            W, H = ImageOps.exif_transpose(im).size
        gt = np.zeros((0, 5))
        lp = label_path(ip)
        if lp.exists() and lp.stat().st_size > 0:
            gt = np.loadtxt(lp, ndmin=2)[:, :5]
        gcls = gt[:, 0].astype(int)
        cx, cy, w, h = gt[:, 1] * W, gt[:, 2] * H, gt[:, 3] * W, gt[:, 4] * H
        gxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) if len(gt) else np.zeros((0, 4))

        r = model.predict(str(ip), imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
        pxy = r.boxes.xyxy.cpu().numpy()
        pcls = r.boxes.cls.cpu().numpy().astype(int)

        st = match_like_ultralytics(gxy, gcls, pxy, pcls, a.iou_match)
        for g in range(len(gt)):
            short = float(min(w[g], h[g]))
            rows.append({"image": ip.name, "class": names[gcls[g]], "vn": int(gcls[g] in vn_ids),
                         "short_side_px": round(short, 1), "status": st[g]})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(imgs)}")

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)

    vn = [r for r in rows if r["vn"]]
    print("\n=== Tỉ lệ bỏ sót logo Việt Nam theo cạnh ngắn (ảnh gốc) ===")
    for lo, hi, lab in BINS:
        sub = [r for r in vn if lo <= r["short_side_px"] < hi]
        miss = sum(r["status"] == "missed" for r in sub)
        print(f"  {lab:>9}: {miss}/{len(sub)} = {miss / max(len(sub), 1):.0%}")

    print("\n=== Lớp Việt Nam: bỏ sót logo cạnh ngắn >= 32 px ===")
    stat = {}
    for r in vn:
        if r["short_side_px"] >= 32:
            s = stat.setdefault(r["class"], [0, 0])
            s[1] += 1; s[0] += r["status"] == "missed"
    for c, (m, n) in sorted(stat.items(), key=lambda kv: -kv[1][0] / max(kv[1][1], 1)):
        print(f"  {c:<12} {m:>3}/{n:<3} = {m / max(n, 1):.0%}")
    big = [r for r in vn if r["short_side_px"] >= 32]
    tot = sum(r["status"] == "missed" for r in big)
    print(f"\nToàn nhóm Việt Nam, >= 32 px: {tot}/{len(big)} = {tot / max(len(big), 1):.0%}")
    conf = sum(r["status"] == "confused" for r in rows)
    print(f"Số hộp nhầm thương hiệu (mọi lớp): {conf}")
    print(f"\nĐã ghi {a.out}")


if __name__ == "__main__":
    main()
