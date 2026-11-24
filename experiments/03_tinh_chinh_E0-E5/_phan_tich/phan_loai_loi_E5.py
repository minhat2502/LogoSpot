"""Phân loại lỗi E5 (YOLO26s 1280, seed 42) trên validation tại ngưỡng F1 tốt nhất. Đơn vị: hộp."""
import json, zipfile, collections, csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
R = ROOT/"DATA_LOGOSPOT_52_20261102_v6_OFFLINE"
Z = ROOT/"training/logospot_v6/Base line/v26s_e5.zip"
CONF = float(sys.argv[1]) if len(sys.argv) > 1 else 0.387
gt = json.load(open(R/"annotations/instances_val.json", encoding="utf8"))
zf = zipfile.ZipFile(Z); dets = json.load(zf.open([x for x in zf.namelist() if x.endswith("coco_detections_val.json")][0]))
dets = [d for d in dets if d['score'] >= CONF]
def xyxy(b): return [b[0], b[1], b[0]+b[2], b[1]+b[3]]
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w*h; return i/((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
G = collections.defaultdict(list)
for a in gt['annotations']:
    area = a['bbox'][2]*a['bbox'][3]
    G[a['image_id']].append(dict(c=a['category_id'], b=xyxy(a['bbox']), grp='VN' if a['category_id'] > 32 else 'QT',
                                 size='small' if area < 32**2 else ('medium' if area < 96**2 else 'large'), m=False))
D = collections.defaultdict(list)
for d in sorted(dets, key=lambda d: -d['score']): D[d['image_id']].append(d)
gt_res = collections.Counter(); fp_res = collections.Counter()
for img, ds in D.items():
    gs = G[img]
    for d in ds:
        b = xyxy(d['bbox']); best, bj = 0, None
        for j, g in enumerate(gs):
            if g['c'] == d['category_id'] and not g['m']:
                v = iou(b, g['b'])
                if v > best: best, bj = v, j
        if best >= 0.5: gs[bj]['m'] = True; continue
        # FP: phân loại
        same = max([iou(b, g['b']) for g in gs if g['c'] == d['category_id']] or [0])
        other = max([iou(b, g['b']) for g in gs if g['c'] != d['category_id']] or [0])
        grp = 'VN' if d['category_id'] > 32 else 'QT'
        if same >= 0.5: fp_res[(grp, 'du_doan_du')] += 1
        elif other >= 0.5: fp_res[(grp, 'nham_thuong_hieu')] += 1
        elif same >= 0.1: fp_res[(grp, 'dinh_vi_kem')] += 1
        else: fp_res[(grp, 'nen_nham')] += 1
for img, gs in G.items():
    for g in gs:
        if g['m']: gt_res[(g['grp'], g['size'], 'dung')] += 1; continue
        ds = D.get(img, [])
        oth = max([iou(xyxy(d['bbox']), g['b']) for d in ds if d['category_id'] != g['c']] or [0])
        same = max([iou(xyxy(d['bbox']), g['b']) for d in ds if d['category_id'] == g['c']] or [0])
        kind = 'nham_thuong_hieu' if oth >= 0.5 else ('dinh_vi_kem' if same >= 0.1 else 'bo_sot')
        gt_res[(g['grp'], g['size'], kind)] += 1
rows = []
for grp in ['QT', 'VN']:
    for size in ['small', 'medium', 'large', 'all']:
        c = collections.Counter({k[2]: v for k, v in gt_res.items() if k[0] == grp and (size == 'all' or k[1] == size)}) if size != 'all' else collections.Counter()
        if size == 'all':
            for k, v in gt_res.items():
                if k[0] == grp: c[k[2]] += v
        n = sum(c.values())
        rows.append(dict(nhom=grp, kich_thuoc=size, so_hop=n, recall=round(c['dung']/n, 3) if n else None,
                         bo_sot=c['bo_sot'], dinh_vi_kem=c['dinh_vi_kem'], nham_thuong_hieu=c['nham_thuong_hieu']))
out = Path(__file__).with_name('phan_loai_loi_E5_val.csv')
with open(out, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
print('FP theo loại:', dict(fp_res), '| conf', CONF)
# nhầm thương hiệu: cặp lớp
names = {c['id']: c['name'] for c in gt['categories']}
