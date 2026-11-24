"""Chọn ngưỡng hiển thị trên validation từ coco_detections_val.json: F1 tốt nhất và P >= 0,95.
P, R tính kiểu Ultralytics: ghép cùng lớp, IoU >= 0,5, rồi lấy trung bình P, R theo lớp (macro)."""
import json, zipfile, collections, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
gt = json.load(open(ROOT/"DATA_LOGOSPOT_52_20261102_v6_OFFLINE/annotations/instances_val.json", encoding="utf8"))
zf = zipfile.ZipFile(sys.argv[1]); dets = json.load(zf.open([x for x in zf.namelist() if x.endswith("coco_detections_val.json")][0]))
def xy(b): return [b[0], b[1], b[0]+b[2], b[1]+b[3]]
def iou(a, b):
    w = min(a[2], b[2])-max(a[0], b[0]); h = min(a[3], b[3])-max(a[1], b[1])
    if w <= 0 or h <= 0: return 0
    i = w*h; return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
G = collections.defaultdict(list); npos = collections.Counter()
for a in gt['annotations']: G[(a['image_id'], a['category_id'])].append(xy(a['bbox'])); npos[a['category_id']] += 1
# ghép một lần theo điểm giảm dần (như COCO, IoU 0,5): mỗi dự đoán là TP hoặc FP
used = collections.defaultdict(set); rec = []
for d in sorted(dets, key=lambda d: -d['score']):
    k = (d['image_id'], d['category_id']); b = xy(d['bbox']); best, bj = 0.5, None
    for j, g in enumerate(G.get(k, [])):
        if j in used[k]: continue
        v = iou(b, g)
        if v >= best: best, bj = v, j
    if bj is not None: used[k].add(bj)
    rec.append((d['score'], d['category_id'], bj is not None))
cats = sorted(npos)
def pr(th):
    tp = collections.Counter(); n = collections.Counter()
    for s, c, t in rec:
        if s < th: break
        n[c] += 1; tp[c] += t
    P = [tp[c]/n[c] if n[c] else 0 for c in cats]; R = [tp[c]/npos[c] for c in cats]
    mp, mr = sum(P)/len(P), sum(R)/len(R); return mp, mr, 2*mp*mr/(mp+mr+1e-9)
grid = [i/1000 for i in range(50, 951, 1)]
res = [(th, *pr(th)) for th in grid]
best = max(res, key=lambda r: r[3])
p95 = next((r for r in res if r[1] >= 0.95), None)
print(f"F1 tốt nhất: conf {best[0]:.3f}  P {best[1]:.3f}  R {best[2]:.3f}  F1 {best[3]:.3f}")
print(f"P >= 0,95  : conf {p95[0]:.3f}  P {p95[1]:.3f}  R {p95[2]:.3f}" if p95 else "Không đạt P 0,95")
for th in (0.25, 0.387, 0.5, 0.562):
    r = pr(th); print(f"  conf {th}: P {r[0]:.3f} R {r[1]:.3f} F1 {r[2]:.3f}")
