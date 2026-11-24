"""Chấm lại COCO AP trên val với 'vùng bỏ qua': GT có cạnh ngắn < T px (theo thang ảnh đầu vào 1280,
letterbox cạnh dài = 1280) được đặt iscrowd=1 → dự đoán trùng chúng không bị tính TP hay FP, và chúng không bị tính là bỏ sót."""
import json, zipfile, copy, contextlib, io, sys, csv
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
BASE = Path(__file__).resolve().parents[2]          # .../Base line
GT = json.load(open(BASE.parents[2]/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/annotations/instances_val.json', encoding='utf8'))
RUNS = {'E0_ref': 'yolo26s_1280.zip', 'E1_noflip': 'finetune/yolov26s_e1.zip', 'E2_scale03': 'finetune/yolov26s_e2.zip',
        'E2b_scale07': 'finetune/yolov26s_e2b.zip', 'E3_ep100': 'finetune/yolov26s_e3.zip', 'E4_sgd': 'finetune/yolov26s_e4.zip'}
WATCH = ['yody', 'canifa', 'thtruemilk', 'vinfast', 'owen', 'vnpt', 'mbbank']
INPUT = 1280
imgs = {i['id']: i for i in GT['images']}
cats = {c['id']: c['name'] for c in GT['categories']}
def short_side_at_input(a):
    im = imgs[a['image_id']]; s = INPUT / max(im['width'], im['height'])
    return min(a['bbox'][2], a['bbox'][3]) * s
def gt_with_ignore(T):
    g = copy.deepcopy(GT)
    for a in g['annotations']:
        a['iscrowd'] = int(T is not None and short_side_at_input(a) < T)
    return g
def evaluate(g, dets, cat_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = g; G.createIndex(); D = G.loadRes(dets)
        E = COCOeval(G, D, 'bbox')
        if cat_ids: E.params.catIds = cat_ids
        E.evaluate(); E.accumulate(); E.summarize()
    P = E.eval['precision']; per = {}
    for k, cid in enumerate(E.params.catIds):
        p = P[:, :, k, 0, 2]; per[cats[cid]] = float(p[p > -1].mean()) if (p > -1).any() else float('nan')
    return {'AP': E.stats[0], 'AP50': E.stats[1], 'AP_small': E.stats[3]}, per
dets = {}
for name, z in RUNS.items():
    zf = zipfile.ZipFile(BASE/z); n = [x for x in zf.namelist() if x.endswith('coco_detections_val.json')][0]
    dets[name] = json.load(zf.open(n))
rows = []
for T in [None, 10, 16]:
    g = gt_with_ignore(T)
    n_ign = sum(a['iscrowd'] for a in g['annotations'])
    vn_ids = [c for c in cats if c > 32]
    n_ign_cls = {cats[c]: sum(a['iscrowd'] for a in g['annotations'] if a['category_id'] == c) for c in cats}
    n_cls = {cats[c]: sum(1 for a in g['annotations'] if a['category_id'] == c) for c in cats}
    for name, d in dets.items():
        tot, per = evaluate(g, d)
        vn = float(np.nanmean([per[cats[c]] for c in vn_ids])); qt = float(np.nanmean([per[cats[c]] for c in cats if c <= 32]))
        row = {'T_px@1280': T or 0, 'boxes_ignored': n_ign, 'run': name, 'AP': tot['AP'], 'AP50': tot['AP50'], 'AP_small': tot['AP_small'], 'AP_quoc_te': qt, 'AP_VN': vn}
        row.update({f'AP_{w}': per[w] for w in WATCH})
        rows.append(row)
    print(f'T={T}: bỏ qua {n_ign}/{len(g["annotations"])} box; theo lớp:', {w: f'{n_ign_cls[w]}/{n_cls[w]}' for w in WATCH})
out = Path(__file__).with_name('cham_diem_vung_bo_qua.csv')
with open(out, 'w', newline='', encoding='utf8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['T_px@1280'], r['run'].ljust(12), ' '.join(f'{k}={v:.3f}' for k, v in r.items() if isinstance(v, float)))
