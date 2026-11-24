# -*- coding: utf-8 -*-
"""C8 - Bảng so sánh các cấu hình đã huấn luyện trên tập TEST v6.1 (theo yêu cầu của GVHD).

Chạy (PowerShell, từ thư mục Đồ án):
    prototype\.venv\Scripts\python.exe training\logospot_v6\12_bo_sung_sau_kiem_tra\C8_so_sanh_tren_test\bang_so_sanh_test.py
Tùy chọn: --device 0|cpu   --only yolov8s,E7_s42 ...   --rfdetr (cần `pip install rfdetr` trong venv)

LƯU Ý PHƯƠNG PHÁP (ghi vào báo cáo):
- Đây là bảng BÁO CÁO sau khi đã chốt cấu hình cuối (E7). Không cấu hình nào được chọn lại theo kết quả này.
- Mọi mô hình suy luận một lượt, conf 0,001, iou 0,7, max_det 300, ở kích thước ảnh lúc huấn luyện; chấm bằng pycocotools
  trên nhãn test v6.1 (mô hình huấn luyện trên v6 vẫn chấm trên nhãn v6.1).
- P/R: ghép 1-1 tham lam theo điểm, cùng lớp, IoU >= 0,5; trung bình theo lớp; lấy tại ngưỡng cho F1 cao nhất trên chính tập test
  (giống cách báo cáo P/R của Bảng 3.11 bằng Ultralytics). Ngưỡng được in kèm.
"""
import argparse, json, sys, zipfile, time, contextlib, io
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
V6 = ROOT / 'training' / 'logospot_v6'
GT = ROOT / 'RA_SOAT_V6_1/v6_1_overlay_final/annotations/instances_test.json'
IMG = ROOT / 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/images/test'
R = V6
M = [  # khóa, nhóm, zip, imgsz
 ('YOLOv8s', 'Sàng lọc 640 px (v6)', R/'01_baseline_640/ket_qua/yolov8s.zip', 640),
 ('YOLOv9s', 'Sàng lọc 640 px (v6)', R/'01_baseline_640/ket_qua/yolov9s.zip', 640),
 ('YOLOv10s', 'Sàng lọc 640 px (v6)', R/'01_baseline_640/ket_qua/yolov10s.zip', 640),
 ('YOLO11s', 'Sàng lọc 640 px (v6)', R/'01_baseline_640/ket_qua/yolov11s.zip', 640),
 ('YOLO26s', 'Sàng lọc 640 px (v6)', R/'01_baseline_640/ket_qua/yolov26s.zip', 640),
 ('RT-DETR-L', 'Sàng lọc 640 px (v6)', R/'01_baseline_640/ket_qua/rtdetr-l.zip', 640),
 ('RF-DETR-S', 'Sàng lọc 512 px (v6)', R/'01_baseline_640/ket_qua/rf-detr-s.zip', 512),
 ('YOLO11s 1024', 'Độ phân giải (v6)', R/'02_do_phan_giai/ket_qua/yolo11s_1024.zip', 1024),
 ('YOLO11s 1280', 'Độ phân giải (v6)', R/'02_do_phan_giai/ket_qua/yolo11s_1280.zip', 1280),
 ('YOLO26s 1024', 'Độ phân giải (v6)', R/'02_do_phan_giai/ket_qua/yolo26s_1024.zip', 1024),
 ('YOLO26s 1280 (E0)', 'Độ phân giải (v6)', R/'02_do_phan_giai/ket_qua/yolo26s_1280.zip', 1280),
 ('RT-DETR-L 1024', 'Độ phân giải (v6)', R/'02_do_phan_giai/ket_qua/rtdetr-l_1024.zip', 1024),
 ('YOLO26s E5', 'Tinh chỉnh 1280 px, seed 42', R/'03_tinh_chinh_E0-E5/ket_qua/yolo26s_E5_seed42.zip', 1280),
 ('YOLO26s E6 (v6.1)', 'Tinh chỉnh 1280 px, seed 42', R/'08_v6_1_E6_E7_test_SAHI/ket_qua_val/yolo26s_1280_e6_seed42.zip', 1280),
 ('YOLO26s E7 (v6.1) s42', 'Cấu hình cuối', R/'08_v6_1_E6_E7_test_SAHI/ket_qua_val/yolo26s_1280_e7_seed42.zip', 1280),
 ('YOLO26s E7 (v6.1) s2026', 'Cấu hình cuối', R/'08_v6_1_E6_E7_test_SAHI/ket_qua_val/yolo26s_1280_e7_seed2026.zip', 1280),
]


# Mặc định chỉ chấm vài cấu hình đại diện cho từng bước (dùng --only all để chấm tất cả)
MAC_DINH = 'YOLO26s,RT-DETR-L,YOLO26s 1280 (E0),YOLO26s E5,YOLO26s E7 (v6.1) s42,YOLO26s E7 (v6.1) s2026'


def extract(key, zp, cache):
    with zipfile.ZipFile(zp) as z:
        mem = [m for m in z.namelist() if m.endswith('weights/best.pt') or m.endswith('checkpoint_best_total.pth')]
        assert mem, (zp, 'không thấy trọng số')
        m = sorted(mem)[-1]
        out = cache / (key.replace(' ', '_').replace('(', '').replace(')', '') + Path(m).suffix)
        if not out.exists():
            out.write_bytes(z.read(m))
    return out


def coco_eval(gt, dets):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(str(GT)); D = G.loadRes(dets)
        for g, ids in [('all', [i['id'] for i in gt['images']]),
                       ('QT', [i['id'] for i in gt['images'] if i.get('source') == 'FlickrLogos47']),
                       ('VN', [i['id'] for i in gt['images'] if i.get('source') != 'FlickrLogos47'])]:
            E = COCOeval(G, D, 'bbox'); E.params.imgIds = ids; E.evaluate(); E.accumulate(); E.summarize()
            out[g] = [float(x) for x in E.stats[:6]]
    return out


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0]+a[2], a[1]+a[3], b[0]+b[2], b[1]+b[3]
    iw = max(0, min(ax2, bx2)-max(a[0], b[0])); ih = max(0, min(ay2, by2)-max(a[1], b[1])); i = iw*ih
    return i/(a[2]*a[3]+b[2]*b[3]-i+1e-9)


def pr_maxf1(gt, dets):
    """Ghép tham lam theo điểm giảm dần (cùng ảnh, cùng lớp, IoU>=0,5, 1-1). Trả P, R, F1, ngưỡng tại F1 max (TB theo lớp)."""
    from collections import defaultdict
    G = defaultdict(list); ngt = defaultdict(int)
    for a in gt['annotations']:
        G[(a['image_id'], a['category_id'])].append(a['bbox']); ngt[a['category_id']] += 1
    Dd = defaultdict(list)
    for d in dets: Dd[(d['image_id'], d['category_id'])].append(d)
    rec = defaultdict(list)  # cat -> [(score, tp)]
    for k, ds in Dd.items():
        ds.sort(key=lambda d: -d['score']); used = set(); gts = G.get(k, [])
        for d in ds:
            best, bj = 0.5, -1
            for j, g in enumerate(gts):
                if j in used: continue
                v = iou(d['bbox'], g)
                if v >= best: best, bj = v, j
            if bj >= 0: used.add(bj)
            rec[k[1]].append((d['score'], bj >= 0))
    cats = [c for c in ngt]
    best = (0, 0, 0, 0)
    for t in np.arange(0.01, 0.96, 0.005):
        P, Rr = [], []
        for c in cats:
            r = rec.get(c, []); tp = sum(1 for s, f in r if s >= t and f); n = sum(1 for s, f in r if s >= t)
            P.append(tp/n if n else 0.0); Rr.append(tp/ngt[c])
        p, rr = float(np.mean(P)), float(np.mean(Rr)); f = 2*p*rr/(p+rr+1e-9)
        if f > best[2]: best = (p, rr, f, float(t))
    return best


def predict_ultra(pt, imgsz, gt, device):
    from ultralytics import YOLO, RTDETR
    m = RTDETR(str(pt)) if 'rtdetr' in str(pt).lower() or 'RT-DETR' in str(pt) else YOLO(str(pt))
    name2cid = {c['name']: c['id'] for c in gt['categories']}
    cmap = {k: name2cid.get(v, k+1) for k, v in m.names.items()}
    params = sum(p.numel() for p in m.model.parameters())/1e6
    fid = {i['file_name']: i['id'] for i in gt['images']}
    files = [str(IMG/i['file_name']) for i in gt['images']]; dets = []
    for s in range(0, len(files), 16):
        if s % 160 == 0:
            print(f'    {s}/{len(files)} ảnh', flush=True)
        for r in m.predict(files[s:s+16], imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, device=device, verbose=False, stream=True):
            b = r.boxes
            for (x1, y1, x2, y2), sc, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                dets.append({'image_id': fid[Path(r.path).name], 'category_id': cmap[int(c)],
                             'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)], 'score': float(sc)})
    return dets, params


def predict_rfdetr(pth, gt):
    from rfdetr import RFDETRSmall
    from PIL import Image
    m = RFDETRSmall(pretrain_weights=str(pth))
    fid = {i['file_name']: i['id'] for i in gt['images']}
    raw = []
    for i in gt['images']:
        det = m.predict(Image.open(IMG/i['file_name']).convert('RGB'), threshold=0.001)
        for (x1, y1, x2, y2), sc, c in zip(det.xyxy, det.confidence, det.class_id):
            raw.append((i['id'], int(c), [float(x1), float(y1), float(x2-x1), float(y2-y1)], float(sc)))
    params = sum(p.numel() for p in m.model.model.parameters())/1e6
    return raw, params


def rfdetr_offset(pth):
    from rfdetr import RFDETRSmall
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    vg = ROOT/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/annotations/instances_val.json'; vi = ROOT/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/images/val'
    v = json.load(open(vg, encoding='utf8')); ims = v['images'][::10][:60]
    m = RFDETRSmall(pretrain_weights=str(pth)); raw = []
    for i in ims:
        det = m.predict(Image.open(vi/i['file_name']).convert('RGB'), threshold=0.001)
        for (x1, y1, x2, y2), sc, c in zip(det.xyxy, det.confidence, det.class_id):
            raw.append((i['id'], int(c), [float(x1), float(y1), float(x2-x1), float(y2-y1)], float(sc)))
    best = None
    for off in (0, 1):
        d = [{'image_id': i, 'category_id': c+off, 'bbox': b, 'score': s} for i, c, b, s in raw if 1 <= c+off <= 52]
        with contextlib.redirect_stdout(io.StringIO()):
            G = COCO(str(vg)); E = COCOeval(G, G.loadRes(d), 'bbox'); E.params.imgIds = [i['id'] for i in ims]; E.evaluate(); E.accumulate(); E.summarize()
        print(f'  RF-DETR độ lệch {off}: AP50 trên 60 ảnh val = {E.stats[1]:.3f}')
        if best is None or E.stats[1] > best[1]: best = (off, E.stats[1])
    return best[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='0'); ap.add_argument('--only', default=MAC_DINH)
    ap.add_argument('--rfdetr', action='store_true'); a = ap.parse_args()
    cache = HERE/'_cache'; cache.mkdir(exist_ok=True)
    gt = json.load(open(GT, encoding='utf8'))
    print(f'test v6.1: {len(gt["images"])} ảnh, {len(gt["annotations"])} hộp')
    rp = HERE/'ket_qua_test.json'; res = json.load(open(rp, encoding='utf8')) if rp.exists() else {}
    only = set() if a.only == 'all' else set(x.strip() for x in a.only.split(',') if x.strip())
    for key, grp, zp, sz in M:
        if (only and key not in only) or key in res: continue
        if key == 'RF-DETR-S' and not a.rfdetr:
            print('Bỏ qua RF-DETR-S (thêm --rfdetr sau khi pip install rfdetr)'); continue
        print(f'{key} ({sz} px): đang suy luận...', flush=True)
        t = time.time(); w = extract(key, zp, cache)
        if key == 'RF-DETR-S':
            raw, params = predict_rfdetr(w, gt)
            off = rfdetr_offset(w)  # chọn độ lệch class_id -> category_id trên 60 ảnh VALIDATION (không dùng test)
            dets = [{'image_id': i, 'category_id': c + off, 'bbox': b, 'score': s} for i, c, b, s in raw if 1 <= c + off <= 52]
        else:
            dets, params = predict_ultra(w, sz, gt, a.device)
        ce = coco_eval(gt, dets); p, r, f, thr = pr_maxf1(gt, dets)
        res[key] = {'nhom': grp, 'imgsz': sz, 'params_M': round(params, 1), 'AP': ce['all'][0], 'AP50': ce['all'][1],
                    'APs': ce['all'][3], 'QT': ce['QT'][0], 'VN': ce['VN'][0], 'QT50': ce['QT'][1], 'VN50': ce['VN'][1],
                    'P': p, 'R': r, 'F1': f, 'nguong_F1max': thr, 'so_du_doan': len(dets)}
        json.dump(res, open(rp, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
        print(f'{key:24s} AP {ce["all"][0]:.3f} AP50 {ce["all"][1]:.3f} APs {ce["all"][3]:.3f} QT {ce["QT"][0]:.3f} VN {ce["VN"][0]:.3f} '
              f'P {p:.3f} R {r:.3f} @{thr:.3f}  {params:.1f}M  ({time.time()-t:.0f}s)', flush=True)
    L = ['| Nhóm | Cấu hình | Ảnh vào | mAP@0.5 | mAP@0.5:0.95 | P | R | AP-small | QT | VN | Tham số (M) |', '|'+'---|'*11]
    f = lambda x: f'{x:.3f}'.replace('.', ',')
    for key, grp, zp, sz in M:
        if key in res:
            v = res[key]
            L.append(f"| {v['nhom']} | {key} | {v['imgsz']} | {f(v['AP50'])} | {f(v['AP'])} | {f(v['P'])} | {f(v['R'])} | {f(v['APs'])} | {f(v['QT'])} | {f(v['VN'])} | {str(v['params_M']).replace('.', ',')} |")
    (HERE/'ket_qua_test.md').write_text('\n'.join(L)+'\n', encoding='utf8'); print('\n'.join(L))
    print('\nKiểm tra: hai dòng E7 phải khớp Bảng 3.11 (AP 0,7345 và 0,7326).')


if __name__ == '__main__':
    main()
