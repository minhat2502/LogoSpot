"""Kiem tra lai so lieu kieu confusion matrix cua E5 val: conf 0.25, IoU 0.45, ghep khong xet lop (nhu Ultralytics)."""
import json, zipfile, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
gt = json.load(open(ROOT/"DATA_LOGOSPOT_52_20261102_v6_OFFLINE/annotations/instances_val.json", encoding="utf8"))
zf = zipfile.ZipFile(ROOT/"training/logospot_v6/Base line/v26s_e5.zip")
dets = [d for d in json.load(zf.open([x for x in zf.namelist() if x.endswith("coco_detections_val.json")][0])) if d['score'] >= 0.25]
mv = json.load(zf.open([x for x in zf.namelist() if x.endswith("metrics_val.json")][0]))
name = {c['id']: c['name'] for c in gt['categories']}
def xy(b): return [b[0], b[1], b[0]+b[2], b[1]+b[3]]
def iou(a, b):
    w = min(a[2], b[2])-max(a[0], b[0]); h = min(a[3], b[3])-max(a[1], b[1])
    if w <= 0 or h <= 0: return 0
    i = w*h; return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
G = collections.defaultdict(list); D = collections.defaultdict(list)
for a in gt['annotations']: G[a['image_id']].append(dict(c=a['category_id'], b=xy(a['bbox']), s=min(a['bbox'][2], a['bbox'][3]), r=None))
for d in dets: D[d['image_id']].append(dict(c=d['category_id'], b=xy(d['bbox']), m=False))
for img, gs in G.items():  # ghep tham lam theo IoU giam dan, khong xet lop
    pairs = sorted(((iou(g['b'], d['b']), i, j) for i, g in enumerate(gs) for j, d in enumerate(D.get(img, []))), reverse=True)
    ug, ud = set(), set()
    for v, i, j in pairs:
        if v < 0.45: break
        if i in ug or j in ud: continue
        ug.add(i); ud.add(j); gs[i]['r'] = 'dung' if D[img][j]['c'] == gs[i]['c'] else 'nham:'+name[D[img][j]['c']]; D[img][j]['m'] = True
grp = lambda c: 'VN' if c > 32 else 'QT'
tot = collections.Counter(); res = collections.Counter(); nham = []
bins = collections.Counter(); binn = collections.Counter(); cls = collections.Counter()
for img, gs in G.items():
    for g in gs:
        k = grp(g['c']); tot[k] += 1; r = g['r'] or 'sot'
        res[(k, r[:4])] += 1
        if r.startswith('nham'): nham.append(f"{name[g['c']]}->{r[5:]}")
        if k == 'VN':
            bn = '<10' if g['s'] < 10 else '10-20' if g['s'] < 20 else '20-32' if g['s'] < 32 else '>=32'
            binn[bn] += 1; bins[bn] += r == 'sot'
        b2 = '>=32' if g['s'] >= 32 else '20-32' if g['s'] >= 20 else '<20'
        cls[(name[g['c']], b2, 'n')] += 1; cls[(name[g['c']], b2, 'sot')] += r == 'sot'
for k in ['QT', 'VN']:
    print(k, tot[k], {r: f"{res[(k,r)]/tot[k]:.1%}" for r in ['dung', 'nham', 'sot']})
print('nham lop:', len(nham), nham)
print('VN bo sot theo canh ngan:', {b: f"{bins[b]}/{binn[b]}={bins[b]/binn[b]:.0%}" for b in ['<10', '10-20', '20-32', '>=32']})
for c in ['mbbank', 'mobifone', 'thtruemilk', 'canifa', 'owen', 'yody']:
    print(c, {b: f"{cls[(c,b,'sot')]}/{cls[(c,b,'n')]}" for b in ['<20', '20-32', '>=32']})
fp = collections.Counter(name[d['c']] for ds in D.values() for d in ds if not d['m'])
print('du doan khong khop GT (top):', fp.most_common(8))
print('metrics_val keys:', [k for k in mv if 'vn' in k.lower() or 'VN' in k][:10])
for k, v in mv.items():
    if isinstance(v, (int, float)) and ('vn' in k.lower() or 'map' in k.lower()): print(' ', k, v)
