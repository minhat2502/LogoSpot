"""Sinh notebook RF-DETR-S baseline trên LogoSpot v6 (cấu hình mặc định rfdetr, cùng cách đánh giá COCO với các baseline YOLO).
Chạy: python create_v6_rfdetr.py --template LogoSpot_v6_yolo26s_default_baseline.ipynb --out .
(--template: notebook YOLO v6 để chép nguyên cell kiểm tra khóa dữ liệu.)"""
from pathlib import Path
import argparse
import nbformat
ap=argparse.ArgumentParser();ap.add_argument('--template',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('.'))
a=ap.parse_args()
tpl=nbformat.read(a.template,4)
LOCK_CELL=[c.source for c in tpl.cells if c.cell_type=='code' and 'EXPECTED_LOCK = json.loads' in c.source]
assert len(LOCK_CELL)==1,'Không tìm thấy cell khóa dữ liệu trong template'
LOCK_CELL=LOCK_CELL[0]
PIN='1.11.2'
cells=[]
md=lambda s:cells.append(nbformat.v4.new_markdown_cell(s.strip()))
code=lambda s:cells.append(nbformat.v4.new_code_cell(s.strip()))

md(f'''
# LogoSpot v6 — RF-DETR-S baseline (cấu hình mặc định rfdetr {PIN})

**Cách chạy trên Kaggle:** Add Input dataset **DATA_LOGOSPOT_52_20261102_v6_OFFLINE** → Settings: **GPU T4** (1 GPU là đủ) + **Internet On** → **Run All**. Nên chạy `MODE = 'smoke'` trước (vài phút) để chắc pipeline chạy, rồi đổi `MODE = 'full'`.

**Mô hình:** RF-DETR Small (Roboflow) — detector Transformer thời gian thực, backbone DINOv2, khởi tạo từ trọng số COCO chính thức.

**Cấu hình:** chỉ đặt **50 epoch** (giống các baseline YOLO, mặc định rfdetr là 100) và **seed 42**. Mọi tham số khác **để mặc định** của rfdetr {PIN}: ảnh **512 × 512** (độ phân giải gốc của bản Small; khác 640 của YOLO — ghi rõ khi so sánh), batch 4, lr 1e-4 / encoder 1,5e-4, EMA, augmentation mặc định (multi-scale, lật ngang…), 1 GPU. Không dò siêu tham số.

**Đánh giá:** giống hệt các baseline YOLO — pycocotools trên `annotations/instances_val.json`: AP, AP50, AP75, AP-small/medium/large, tách quốc tế (lớp 0–31) / Việt Nam (32–51), AP theo lớp, Precision/Recall theo ngưỡng tin cậy; lưu `coco_detections_val.json` cùng định dạng để gộp bảng. Test mặc định **không** mở (`EVAL_TEST = False`).

Kết quả tải về: `*_artifacts.zip` trong /kaggle/working.
''')
code(f'''
import sys, subprocess, importlib.metadata as metadata
PIN = '{PIN}'
def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None
if version('rfdetr') != PIN:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', f'rfdetr[train,loggers]=={{PIN}}'])
if version('pycocotools') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'pycocotools'])
print('rfdetr', version('rfdetr'), '| pycocotools', version('pycocotools'))
print('Nếu vừa cài mới: Run → Restart & Run All một lần để nạp đúng thư viện.')
''')
md('## 1. Tham số (chỉ sửa ở đây)')
code('''
SEED = 42                    # vòng xác nhận theo GVHD: chạy thêm SEED = 2026
EPOCHS = 50                  # giống các baseline YOLO (mặc định rfdetr: 100)
MODE = 'full'                # 'smoke': 1 epoch trên tập nhỏ để thử pipeline (không dùng để báo cáo)
EVAL_TEST = False            # chỉ bật sau khi đã chốt checkpoint/đánh giá cho mọi mô hình
DATA_ROOT_OVERRIDE = ''      # để trống: tự tìm dataset trong /kaggle/input
VERIFY_ALL_FILE_HASHES = True
assert MODE in ('full', 'smoke')
''')
code(f'''
from pathlib import Path
import json, hashlib, math, random, shutil, platform, datetime, time, zipfile, os
import numpy as np, torch
from PIL import Image
import rfdetr
from rfdetr import RFDETRSmall
assert metadata.version('rfdetr') == '{PIN}', 'Sai phiên bản rfdetr: Restart Session rồi Run All.'
N_GPU = torch.cuda.device_count()
DEVICE = 'cuda:0' if N_GPU else 'cpu'
if MODE == 'full':
    assert N_GPU >= 1, 'Bật GPU trong Kaggle Settings rồi Restart Session.'
print('torch', torch.__version__, '| GPU:', [torch.cuda.get_device_name(i) for i in range(N_GPU)], '| DEVICE =', DEVICE)
''')
md('## 2. Tìm và kiểm tra dữ liệu v6 đã khóa (giống hệt notebook YOLO)')
code(LOCK_CELL)
md('## 3. Chuẩn bị dữ liệu theo định dạng rfdetr (train/valid/test + _annotations.coco.json)')
code('''
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
RUN_ID = f'rfdetr-s_v6_default_seed{SEED}_{MODE}_{stamp}'
RUN_DIR = (Path('/kaggle/working/logospot_v6_baselines') if Path('/kaggle/working').is_dir() else Path('runs_logospot_v6'))/RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=False); RUN_DIR = RUN_DIR.resolve()
selected = {s: [m for m in manifest if m['split'] == s] for s in ['train', 'val', 'test']}
if MODE == 'smoke':
    rng = random.Random(SEED)
    selected = {s: rng.sample(v, min(len(v), 48 if s == 'train' else 24)) for s, v in selected.items()}
NAMES = {m['id']: m['name'] for m in mapping}
RFDATA = RUN_DIR/'rfdata'
for split, folder in [('train', 'train'), ('val', 'valid'), ('test', 'test')]:
    d = RFDATA/folder; d.mkdir(parents=True)
    keep = {Path(m['image']).name for m in selected[split]}
    gt = json.loads((DATA_ROOT/f'annotations/instances_{split}.json').read_text(encoding='utf8'))
    imgs = [i for i in gt['images'] if i['file_name'] in keep]; ids = {i['id'] for i in imgs}
    assert len(imgs) == len(keep), f'{split}: thiếu ảnh trong COCO json'
    out = {'info': gt.get('info', {}), 'licenses': [], 'categories': gt['categories'], 'images': imgs,
           'annotations': [a for a in gt['annotations'] if a['image_id'] in ids]}
    (d/'_annotations.coco.json').write_text(json.dumps(out), encoding='utf8')
    for m in selected[split]:
        src = DATA_ROOT/m['image']; dst = d/src.name
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    print(split, '→', folder, len(imgs), 'ảnh', len(out['annotations']), 'box')
cats = sorted(gt['categories'], key=lambda c: c['id'])
assert [c['id'] for c in cats] == list(range(1, 53)) and [c['name'] for c in cats] == [NAMES[i] for i in range(52)], 'category_id phải là 1–52 theo đúng thứ tự lớp'
(RUN_DIR/'DATASET_LOCK_V6.json').write_text(json.dumps(EXPECTED_LOCK, ensure_ascii=False, indent=2), encoding='utf8')
(RUN_DIR/'environment.json').write_text(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, 'rfdetr': metadata.version('rfdetr'),
    'gpu': [torch.cuda.get_device_name(i) for i in range(N_GPU)], 'cuda': torch.version.cuda, 'device': DEVICE, 'mode': MODE, 'dataset_root': str(DATA_ROOT)}, indent=2))
''')
md('## 4. Huấn luyện — chỉ khai báo dữ liệu, số epoch, seed; còn lại mặc định')
code('''
TRAIN_ARGS = dict(dataset_dir=str(RFDATA), output_dir=str(RUN_DIR/'fit'), epochs=EPOCHS if MODE == 'full' else 1, seed=SEED, device=DEVICE)
if MODE == 'smoke':
    TRAIN_ARGS.update(num_workers=0)
(RUN_DIR/'requested_train_args.json').write_text(json.dumps(TRAIN_ARGS, indent=2))
model = RFDETRSmall()
receipt = {'status': 'STARTED', 'model': 'rf-detr-small', 'seed': SEED, 'mode': MODE, 'requested': TRAIN_ARGS, 'test_evaluated': False,
           'resolution': int(model.model_config.resolution)}
t0 = time.perf_counter()
try:
    model.train(**TRAIN_ARGS)
    receipt['train_wall_seconds'] = time.perf_counter() - t0
finally:
    (RUN_DIR/'receipt.json').write_text(json.dumps(receipt, indent=2, default=str))
FIT = RUN_DIR/'fit'
BEST = FIT/'checkpoint_best_total.pth'
assert BEST.is_file(), f'Không thấy {BEST}; xem các file: {sorted(p.name for p in FIT.glob("*"))}'
n_ep = TRAIN_ARGS['epochs']
receipt.update(epochs_requested=n_ep, seconds_per_epoch_mean=receipt['train_wall_seconds'] / n_ep,
               train_seconds_total=receipt['train_wall_seconds'])
metrics_csv = FIT/'metrics.csv'
if metrics_csv.is_file():
    import pandas as pd
    hist = pd.read_csv(metrics_csv)
    receipt['metrics_csv_columns'] = list(hist.columns)
    if 'epoch' in hist.columns:
        receipt['epochs_completed'] = int(hist['epoch'].dropna().max()) + 1
(RUN_DIR/'receipt.json').write_text(json.dumps(receipt, indent=2, default=str))
print('Train xong:', round(receipt['train_wall_seconds'] / 60, 1), 'phút | trung bình/epoch (s):', round(receipt['seconds_per_epoch_mean'], 1))
''')
md('''## 5. Đánh giá trên validation (pycocotools — cùng cách với các baseline YOLO)
Dự đoán với ngưỡng 0,001, giữ tối đa 100 box/ảnh, chuyển về `category_id` 1–52 theo **tên lớp** (không giả định thứ tự).''')
code('''
best = RFDETRSmall.from_checkpoint(str(BEST))
name2id = {v: k for k, v in NAMES.items()}
cls_names = list(best.class_names)
assert sorted(cls_names) == sorted(NAMES.values()), f'Tên lớp của checkpoint không khớp 52 lớp: {cls_names[:5]}...'
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import contextlib, io, copy
def predict_split(split):
    gt_all = json.loads((DATA_ROOT/f'annotations/instances_{split}.json').read_text(encoding='utf8'))
    keep = {Path(m['image']).name for m in selected[split]}
    imgs = [i for i in gt_all['images'] if i['file_name'] in keep]; ids = {i['id'] for i in imgs}
    gt = {**gt_all, 'images': imgs, 'annotations': [a for a in gt_all['annotations'] if a['image_id'] in ids]}
    dets = []
    for k, info in enumerate(imgs):
        im = Image.open(DATA_ROOT/'images'/split/info['file_name']).convert('RGB')
        d = best.predict(im, threshold=0.001)
        order = np.argsort(-d.confidence)[:100]
        for j in order:
            x1, y1, x2, y2 = d.xyxy[j].tolist()
            dets.append({'image_id': info['id'], 'category_id': name2id[cls_names[int(d.class_id[j])]] + 1,
                         'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(d.confidence[j])})
        if k % 100 == 0: print(split, k, '/', len(imgs))
    (RUN_DIR/f'coco_detections_{split}.json').write_text(json.dumps(dets))
    return gt, dets
def coco_metrics(gt, dets):
    def run(cat_ids=None, per_class=False):
        with contextlib.redirect_stdout(io.StringIO()):
            G = COCO(); G.dataset = copy.deepcopy(gt); G.createIndex()
            if not dets: return None
            E = COCOeval(G, G.loadRes(dets), 'bbox')
            if cat_ids is not None: E.params.catIds = cat_ids
            E.evaluate(); E.accumulate(); E.summarize()
        k = ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large', 'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large']
        out = {kk: float(v) for kk, v in zip(k, E.stats)}
        if per_class:
            P = E.eval['precision']; rows = []
            for ki, cid in enumerate(E.params.catIds):
                cid = int(cid)
                p = P[:, :, ki, 0, 2]; p50 = P[0, :, ki, 0, 2]
                rows.append({'id': cid - 1, 'name': NAMES[cid - 1], 'group': 'VN' if cid > 32 else 'quoc_te',
                             'AP50': float(p50[p50 > -1].mean()) if (p50 > -1).any() else None,
                             'AP50_95': float(p[p > -1].mean()) if (p > -1).any() else None})
            out['per_class'] = rows
        return out
    present = sorted({a['category_id'] for a in gt['annotations']})
    res = {'images': len(gt['images']), 'boxes': len(gt['annotations']), 'all': run(present, per_class=True),
           'quoc_te': run([c for c in present if c <= 32]), 'VN': run([c for c in present if c > 32])}
    # Precision/Recall (IoU 0,5, ghép một-một theo score) tại các ngưỡng tin cậy
    def iou(a, b):
        w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0: return 0.0
        i = w * h; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
    G = {}
    for a in gt['annotations']:
        x, y, w, h = a['bbox']; G.setdefault(a['image_id'], []).append((a['category_id'], [x, y, x+w, y+h]))
    used, tp = set(), []
    D = sorted(dets, key=lambda d: -d['score'])
    for d in D:
        x, y, w, h = d['bbox']; b = [x, y, x+w, y+h]; bi, bj = 0, None
        for j, (c, g) in enumerate(G.get(d['image_id'], [])):
            if c == d['category_id'] and (d['image_id'], j) not in used:
                v = iou(b, g)
                if v > bi: bi, bj = v, j
        if bi >= 0.5: used.add((d['image_id'], bj)); tp.append(1)
        else: tp.append(0)
    s = np.array([d['score'] for d in D]); tp = np.array(tp); n = len(gt['annotations'])
    res['pr_by_threshold'] = {str(t): {'P': float(tp[s >= t].mean()) if (s >= t).any() else None, 'R': float(tp[s >= t].sum() / n)} for t in [0.25, 0.4, 0.5, 0.6, 0.7, 0.8]}
    cp = np.cumsum(tp) / np.arange(1, len(tp) + 1); ok = np.where(cp >= 0.95)[0]
    res['threshold_for_P95'] = {'conf': float(s[ok.max()]), 'R': float(tp[:ok.max()+1].sum() / n)} if len(ok) else None
    return res
gt_val, dets_val = predict_split('val')
results = {'val': coco_metrics(gt_val, dets_val)}
(RUN_DIR/'metrics_val.json').write_text(json.dumps(results['val'], ensure_ascii=False, indent=2), encoding='utf8')
v = results['val']; pc = v['all']['per_class']
mean = lambda rows, k: float(np.mean([r[k] for r in rows if r[k] is not None]))
print('VAL COCO:', {k: round(x, 4) for k, x in v['all'].items() if k in ('AP', 'AP50', 'AP_small', 'AP_medium', 'AP_large')})
print('VAL mAP50-95 quốc tế / VN (TB theo lớp):', round(mean([r for r in pc if r['group'] == 'quoc_te'], 'AP50_95'), 4), '/', round(mean([r for r in pc if r['group'] == 'VN'], 'AP50_95'), 4))
print('Ngưỡng cho Precision ≥ 0,95:', v['threshold_for_P95'])
''')
code('''
if EVAL_TEST:
    gt_test, dets_test = predict_split('test')
    results['test'] = coco_metrics(gt_test, dets_test)
    (RUN_DIR/'metrics_test.json').write_text(json.dumps(results['test'], ensure_ascii=False, indent=2), encoding='utf8')
    receipt['test_evaluated'] = True
    print('TEST COCO:', {k: round(x, 4) for k, x in results['test']['all'].items() if k in ('AP', 'AP50', 'AP_small')})
else:
    print('Bỏ qua test (EVAL_TEST = False).')
''')
md('## 6. Số tham số, GFLOPs và độ trễ (batch 1, FP32, một GPU, PyTorch — không TensorRT)')
code('''
net = best.model.model
n_params = sum(p.numel() for p in net.parameters())
res_px = int(best.model_config.resolution)
gflops = None
try:
    from torch.utils.flop_counter import FlopCounterMode
    dummy = torch.zeros(1, 3, res_px, res_px, device=next(net.parameters()).device)
    net.eval()
    with FlopCounterMode(display=False) as fc:  # FlopCounterMode lỗi khi đặt trong no_grad với LWDETR
        net(dummy)
    gflops = fc.get_total_flops() / 2 / 1e9  # FLOPs → MACs (G), cùng quy ước "GFLOPs" của Ultralytics
except Exception as e:
    print('Không đo được GFLOPs:', repr(e))
rng = random.Random(SEED)
probe = [Image.open(DATA_ROOT/m['image']).convert('RGB') for m in rng.sample(selected['val'], min(32, len(selected['val'])))]
n_warm, n_meas = (50, 200) if MODE == 'full' else (2, 5)
for i in range(n_warm):
    best.predict(probe[i % len(probe)], threshold=0.25)
times = []
for i in range(n_meas):
    if N_GPU: torch.cuda.synchronize()
    t = time.perf_counter(); best.predict(probe[i % len(probe)], threshold=0.25)
    if N_GPU: torch.cuda.synchronize()
    times.append((time.perf_counter() - t) * 1000)
latency = {'scope': 'batch 1, ảnh PIL đã nạp sẵn → Detections (gồm tiền xử lý, suy luận, hậu xử lý; không gồm đọc file)', 'precision': 'FP32',
           'runtime': 'PyTorch (rfdetr.predict, chưa optimize_for_inference/TensorRT)', 'device': torch.cuda.get_device_name(0) if N_GPU else 'cpu',
           'resolution': res_px, 'warmup': n_warm, 'measured': n_meas, 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
           'fps_from_median': 1000 / float(np.median(times)), 'params': int(n_params), 'GFLOPs': gflops, 'best_pth_MB': BEST.stat().st_size / 2**20}
(RUN_DIR/'latency_params.json').write_text(json.dumps(latency, ensure_ascii=False, indent=2), encoding='utf8')
print({k: (round(x, 2) if isinstance(x, float) else x) for k, x in latency.items() if k != 'scope'})
''')
md('## 7. Tổng hợp và đóng gói kết quả')
code('''
import pandas as pd
row = {'model': 'rf-detr-s', 'seed': SEED, 'mode': MODE, 'epochs': receipt.get('epochs_completed', receipt['epochs_requested']), 's_per_epoch': receipt['seconds_per_epoch_mean'],
       'resolution': res_px, 'val_AP50_coco': v['all']['AP50'], 'val_AP_coco': v['all']['AP'], 'val_AP_small': v['all']['AP_small'],
       'val_mAP50_95_quoc_te': mean([r for r in pc if r['group'] == 'quoc_te'], 'AP50_95'), 'val_mAP50_95_VN': mean([r for r in pc if r['group'] == 'VN'], 'AP50_95'),
       'val_mAP50_quoc_te': mean([r for r in pc if r['group'] == 'quoc_te'], 'AP50'), 'val_mAP50_VN': mean([r for r in pc if r['group'] == 'VN'], 'AP50'),
       'P95_conf': (v['threshold_for_P95'] or {}).get('conf'), 'R_at_P95': (v['threshold_for_P95'] or {}).get('R'),
       'params_M': latency['params'] / 1e6, 'GFLOPs': latency['GFLOPs'], 'latency_ms': latency['median_ms'], 'FPS': latency['fps_from_median']}
if 'test' in results:
    t = results['test']; row.update(test_AP50_coco=t['all']['AP50'], test_AP_coco=t['all']['AP'], test_AP_small=t['all']['AP_small'])
pd.DataFrame([row]).to_csv(RUN_DIR/'summary_row.csv', index=False)
receipt.update(status='COMPLETED' if MODE == 'full' else 'SMOKE_PASS', summary=row)
(RUN_DIR/'receipt.json').write_text(json.dumps(receipt, indent=2, default=str))
archive = Path(str(RUN_DIR) + '_artifacts.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in RUN_DIR.rglob('*'):
        rel = p.relative_to(RUN_DIR)
        if p.is_file() and not p.is_symlink() and rel.parts[0] != 'rfdata' and p.suffix != '.cache':
            if p.suffix == '.pth' and p.name != 'checkpoint_best_total.pth':
                continue  # chỉ giữ checkpoint tốt nhất để file zip gọn
            z.write(p, rel)
print('TẢI FILE:', archive)
try:
    from IPython.display import display
    display(pd.DataFrame([row]).T)
except Exception:
    print(row)
''')
md('''
## Ghi chú cho báo cáo
- RF-DETR-S dùng độ phân giải mặc định **512** (YOLO: 640). Đây là mặc định chính thức của mỗi framework; ghi rõ khác biệt trong bảng so sánh (Chương 2 cho phép khi mô hình có độ phân giải gốc khác).
- Batch mặc định của rfdetr là 4 (YOLO: 16), có EMA; mỗi framework dùng công thức huấn luyện mặc định của mình (định nghĩa A0).
- AP-small theo chuẩn COCO tính trên **ảnh gốc** nên so sánh được giữa các mô hình dù độ phân giải đầu vào khác nhau.
- Độ trễ đo bằng PyTorch FP32, cùng GPU với các baseline YOLO; không dùng số TensorRT FP16 do tác giả công bố để so sánh.
- Một seed chưa đủ kết luận. Vòng xác nhận theo GVHD: `SEED = 2026`.
''')
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
a.out.mkdir(parents=True,exist_ok=True)
p=a.out/'LogoSpot_v6_rfdetr-s_default_baseline.ipynb';nbformat.write(nb,p);print(p)
