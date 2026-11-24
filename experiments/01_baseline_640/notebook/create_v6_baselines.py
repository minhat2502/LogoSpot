"""Sinh 5 notebook baseline YOLO (v8s, v9s, v10s, 11s, 26s) trên LogoSpot v6 với cấu hình mặc định Ultralytics.
Chạy: python create_v6_baselines.py  (cần nbformat; đọc DATASET_LOCK_V6.json nằm cạnh hoặc qua --lock)."""
from pathlib import Path
import json,sys,argparse
import nbformat
ap=argparse.ArgumentParser();ap.add_argument('--lock',type=Path,default=Path(__file__).resolve().parent/'DATASET_LOCK_V6.json');ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
a=ap.parse_args();LOCK=json.loads(a.lock.read_text(encoding='utf8'))
MODELS=['yolov8s','yolov9s','yolov10s','yolo11s','yolo26s','rtdetr-l']
PIN='8.4.174'

def build(name):
    IS_RTDETR=name.startswith('rtdetr')
    CLS='RTDETR' if IS_RTDETR else 'YOLO'
    cells=[]
    md=lambda s:cells.append(nbformat.v4.new_markdown_cell(s.strip()))
    code=lambda s:cells.append(nbformat.v4.new_code_cell(s.strip()))
    RTNOTE=('> **RT-DETR-L (Transformer, Baidu) qua Ultralytics.** Ultralytics chỉ có bản L/X (không có bản S): RT-DETR-L ~32M tham số, lớn hơn các YOLO bản s — ghi rõ khi so sánh. Bắt buộc `deterministic=False` vì phép `grid_sample` của RT-DETR không có cài đặt tất định (yêu cầu kỹ thuật, không phải chỉnh siêu tham số). Nếu hết bộ nhớ GPU, đặt `BATCH = 8` ở ô tham số và ghi lại. Nếu loss NaN, chạy lại với `AMP = False` và ghi lại.' if IS_RTDETR else '')
    md(f'''
# LogoSpot v6 — {name} baseline (cấu hình mặc định Ultralytics)
{RTNOTE}

**Cách chạy trên Kaggle:** Add Input dataset **{LOCK['dataset_version']}** → Settings: **GPU T4 x2** (hoặc P100/T4 x1) + **Internet On** → **Run All**. Mỗi mô hình một notebook / một session.

**Cấu hình (giống nhau cho mọi mô hình Ultralytics, theo góp ý GVHD mục 2.6.3):** trọng số tiền huấn luyện COCO chính thức của Ultralytics, 52 lớp, ảnh 640 × 640, 50 epoch, seed 42. Mọi tham số khác **để mặc định** của Ultralytics {PIN}: optimizer `auto`, batch 16, lr và lịch lr mặc định, augmentation online mặc định (mosaic, lật ngang, HSV, scale, translate; tắt mosaic 10 epoch cuối), patience 100 (≥ 50 nên chạy đủ 50 epoch). Không dò siêu tham số.

**Dữ liệu:** train {LOCK['train_files']} ảnh (gồm {LOCK['offline_files']} ảnh tăng cường offline), val {LOCK['val_files']}, test {LOCK['test_files']}. Augmentation online chồng lên augmentation offline của v6 (định nghĩa A0 trong Chương 2).

**Test:** mặc định **không** mở test (`EVAL_TEST = False`). Chỉ bật sau khi nhóm đã chốt checkpoint và cách đánh giá cho mọi mô hình, rồi chạy lại riêng phần đánh giá.

Kết quả tải về: file `*_artifacts.zip` trong /kaggle/working (gồm best.pt, args.yaml, results.csv, metrics, thời gian/epoch, latency).
''')
    code(f'''
import sys, subprocess, importlib.metadata as metadata
PIN = '{PIN}'
def ensure(pkg, spec):
    try:
        v = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        v = None
    if v is None or (pkg == 'ultralytics' and v != PIN):
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', spec])
ensure('ultralytics', f'ultralytics=={{PIN}}')
ensure('pycocotools', 'pycocotools')
print('ultralytics', metadata.version('ultralytics'), '| pycocotools', metadata.version('pycocotools'))
''')
    md('## 1. Tham số (chỉ sửa ở đây)')
    code(f'''
MODEL_WEIGHT = '{name}.pt'   # trọng số COCO chính thức của Ultralytics
BATCH = 16                   # mặc định Ultralytics; hết VRAM (imgsz lớn, RT-DETR-L) thì đặt 8
AMP = True                   # mặc định Ultralytics
SCALE = 0.5                  # mặc định Ultralytics (augmentation scale); thí nghiệm logo nhỏ: 0.2–0.3
SEED = 42                    # vòng xác nhận theo GVHD: chạy thêm SEED = 2026
EPOCHS = 50
IMGSZ = 640
MODE = 'full'                # 'smoke': 1 epoch trên tập nhỏ để thử pipeline (không dùng để báo cáo)
EVAL_TEST = False            # chỉ bật sau khi đã chốt checkpoint/đánh giá cho mọi mô hình
DATA_ROOT_OVERRIDE = ''      # để trống: tự tìm dataset trong /kaggle/input
VERIFY_ALL_FILE_HASHES = True
assert MODE in ('full', 'smoke')
''')
    code(f'''
from pathlib import Path
import json, hashlib, math, random, shutil, platform, datetime, time, zipfile
import numpy as np, torch, yaml, ultralytics
from PIL import Image
from ultralytics import YOLO, RTDETR
assert ultralytics.__version__ == '{PIN}', 'Sai phiên bản ultralytics: Restart Session rồi Run All.'
N_GPU = torch.cuda.device_count()
DEVICE = [0, 1] if N_GPU >= 2 else (0 if N_GPU == 1 else 'cpu')
if MODE == 'full':
    assert N_GPU >= 1, 'Bật GPU trong Kaggle Settings rồi Restart Session.'
print('torch', torch.__version__, '| GPU:', [torch.cuda.get_device_name(i) for i in range(N_GPU)], '| DEVICE =', DEVICE)
''')
    md('## 2. Tìm và kiểm tra dữ liệu v6 đã khóa')
    code("EXPECTED_LOCK = json.loads(r'''"+json.dumps(LOCK,ensure_ascii=False)+"''')"+'''
EXPECTED_COUNTS = {'train': (%d, None), 'val': (%d, None), 'test': (%d, None)}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def discover_root(base, override=''):
    if override:
        root = Path(override); assert (root/'manifest.json').is_file(), f'Không có manifest tại {root}'; return root
    found = []
    for p in Path(base).rglob('summary.json'):
        root = p.parent
        try:
            if json.loads(p.read_text(encoding='utf8')).get('version') == EXPECTED_LOCK['dataset_version'] and (root/'images/train').is_dir():
                found.append(root)
        except Exception:
            pass
    assert len(found) == 1, f'Cần đúng một thư mục {EXPECTED_LOCK["dataset_version"]}, tìm thấy {found}. Kiểm tra Add Input hoặc DATA_ROOT_OVERRIDE.'
    return found[0]

DATA_ROOT = discover_root('/kaggle/input', DATA_ROOT_OVERRIDE)
DATA_TAG = 'v6'
print('DATA_ROOT =', DATA_ROOT)
for fname, digest in EXPECTED_LOCK['hashes'].items():
    assert sha(DATA_ROOT/fname) == digest, f'Sai hash {fname}: không phải bản v6 đã khóa.'
manifest = json.loads((DATA_ROOT/'manifest.json').read_text(encoding='utf8'))
mapping = json.loads((DATA_ROOT/'class_mapping.json').read_text(encoding='utf8'))
assert len(mapping) == 52 and [m['id'] for m in mapping] == list(range(52))
for split, (n_img, _) in EXPECTED_COUNTS.items():
    items = [m for m in manifest if m['split'] == split]
    assert len(items) == n_img, (split, len(items))
    digest = hashlib.sha256(json.dumps(sorted([m['key'], m['export_sha256'], m['label_sha256']] for m in items), separators=(',', ':'), ensure_ascii=False).encode('utf8')).hexdigest()
    assert digest == EXPECTED_LOCK['split_content_digests'][split], f'Sai digest tập {split}'
    for m in items:
        img, lab = DATA_ROOT/m['image'], DATA_ROOT/m['label']
        assert img.is_file() and lab.is_file(), m['key']
        lines = [l for l in lab.read_text().splitlines() if l.strip()]
        assert len(lines) == m['boxes'], m['key']
        for line in lines:
            c, x, y, w, h = line.split(); x, y, w, h = map(float, (x, y, w, h))
            assert 0 <= int(c) < 52 and w > 0 and h > 0 and x - w/2 >= -1e-7 and y - h/2 >= -1e-7 and x + w/2 <= 1 + 1e-7 and y + h/2 <= 1 + 1e-7, m['key']
        if VERIFY_ALL_FILE_HASHES:
            assert sha(img) == m['export_sha256'] and sha(lab) == m['label_sha256'], m['key']
    print(f'{split}: {n_img} ảnh, {sum(m["boxes"] for m in items)} box — PASS')
for s1, s2 in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    assert not ({m['group_id'] for m in manifest if m['split'] == s1} & {m['group_id'] for m in manifest if m['split'] == s2}), (s1, s2)
print('Khóa dữ liệu v6, hình học nhãn, không rò nhóm cảnh giữa các tập: PASS')
''' % (LOCK['train_files'],LOCK['val_files'],LOCK['test_files']))
    md('## 3. Chuẩn bị thư mục chạy')
    code('''
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
TAG = 'default' if (IMGSZ, BATCH, SCALE, AMP) == (640, 16, 0.5, True) else f'img{IMGSZ}_b{BATCH}_sc{SCALE}' + ('' if AMP else '_noamp')
RUN_ID = f'{Path(MODEL_WEIGHT).stem}_{DATA_TAG}_{TAG}_seed{SEED}_{MODE}_{stamp}'
RUN_DIR = Path('/kaggle/working/logospot_v6_baselines')/RUN_ID if Path('/kaggle/working').is_dir() else Path('runs_logospot_v6')/RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=False)
RUN_DIR = RUN_DIR.resolve()  # đường dẫn tuyệt đối để Ultralytics không chèn runs/detect
selected = {s: [m for m in manifest if m['split'] == s] for s in ['train', 'val', 'test']}
if MODE == 'smoke':
    rng = random.Random(SEED)
    selected = {s: rng.sample(v, min(len(v), 48 if s == 'train' else 24)) for s, v in selected.items()}
# Kaggle input chỉ đọc: tạo view bằng symlink trong working để Ultralytics ghi được labels.cache
VIEW = RUN_DIR/'data'
for split, items in selected.items():
    for kind in ['images', 'labels']:
        (VIEW/kind/split).mkdir(parents=True)
    for m in items:
        for field, kind in [('image', 'images'), ('label', 'labels')]:
            src = DATA_ROOT/m[field]; dst = VIEW/kind/split/src.name
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
NAMES = {m['id']: m['name'] for m in mapping}
YAML = RUN_DIR/'data.yaml'
YAML.write_text(yaml.safe_dump({'path': str(VIEW.resolve()), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'nc': 52, 'names': NAMES}, allow_unicode=True, sort_keys=False), encoding='utf8')
(RUN_DIR/'DATASET_LOCK_V6.json').write_text(json.dumps(EXPECTED_LOCK, ensure_ascii=False, indent=2), encoding='utf8')
(RUN_DIR/'environment.json').write_text(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
    'gpu': [torch.cuda.get_device_name(i) for i in range(N_GPU)], 'cuda': torch.version.cuda, 'device': DEVICE, 'mode': MODE, 'dataset_root': str(DATA_ROOT)}, indent=2))
print(RUN_DIR, {s: len(v) for s, v in selected.items()})
''')
    md('## 4. Huấn luyện — chỉ khai báo dữ liệu, epoch, kích thước ảnh, seed; còn lại mặc định')
    code('''
TRAIN_ARGS = dict(data=str(YAML), epochs=EPOCHS if MODE == 'full' else 1, imgsz=IMGSZ, seed=SEED, device=DEVICE,
                  project=str(RUN_DIR), name='fit', exist_ok=False)
if BATCH != 16: TRAIN_ARGS['batch'] = BATCH
if not AMP: TRAIN_ARGS['amp'] = False
if SCALE != 0.5: TRAIN_ARGS['scale'] = SCALE
MODEL_CLASS = MODEL_CLASS_NAME__EXTRA__
if MODE == 'smoke':
    TRAIN_ARGS.update(batch=8, workers=0)
(RUN_DIR/'requested_train_args.json').write_text(json.dumps(TRAIN_ARGS, indent=2, default=str))
model = MODEL_CLASS(MODEL_WEIGHT)
assert model.task == 'detect'
receipt = {'status': 'STARTED', 'model': MODEL_WEIGHT, 'seed': SEED, 'mode': MODE, 'requested': TRAIN_ARGS, 'test_evaluated': False}
t0 = time.perf_counter()
try:
    model.train(**TRAIN_ARGS)
    receipt['train_wall_seconds'] = time.perf_counter() - t0
finally:
    (RUN_DIR/'receipt.json').write_text(json.dumps(receipt, indent=2, default=str))
FIT = RUN_DIR/'fit'
BEST = FIT/'weights/best.pt'
assert BEST.is_file() and (FIT/'args.yaml').is_file(), 'Thiếu best.pt hoặc args.yaml'
import pandas as pd
hist = pd.read_csv(FIT/'results.csv'); hist.columns = hist.columns.str.strip()
loss_cols = [c for c in hist.columns if 'loss' in c]
assert np.isfinite(hist[loss_cols].to_numpy(float)).all(), 'Loss NaN/Inf'
hist['epoch_seconds'] = hist['time'].diff().fillna(hist['time'].iloc[0])
hist[['epoch', 'time', 'epoch_seconds']].to_csv(RUN_DIR/'epoch_time.csv', index=False)
resolved = yaml.safe_load((FIT/'args.yaml').read_text())
receipt.update(epochs_completed=int(len(hist)), seconds_per_epoch_median=float(hist['epoch_seconds'].median()),
               train_seconds_total=float(hist['time'].iloc[-1]),
               resolved_key_args={k: resolved.get(k) for k in ['epochs', 'batch', 'imgsz', 'optimizer', 'lr0', 'lrf', 'momentum', 'weight_decay', 'patience', 'seed', 'mosaic', 'close_mosaic', 'fliplr', 'hsv_h', 'hsv_s', 'hsv_v', 'scale', 'translate', 'amp', 'deterministic']})
(RUN_DIR/'receipt.json').write_text(json.dumps(receipt, indent=2, default=str))
print('Epoch hoàn tất:', len(hist), '| thời gian trung vị/epoch (s):', round(receipt['seconds_per_epoch_median'], 1))
''')
    md('''## 5. Đánh giá trên validation
Hai cách đo, đều trên checkpoint `best.pt` (chọn theo fitness của Ultralytics trên val):
- **Ultralytics val**: mAP@0.5, mAP@0.5:0.95, Precision, Recall, AP theo lớp.
- **COCO (pycocotools)** trên cùng ground truth `annotations/instances_*.json` của bộ dữ liệu: AP, AP50, AP75, **AP-small/medium/large**, AR; tách nhóm thương hiệu quốc tế (lớp 0–31) và Việt Nam (lớp 32–51).
''')
    code('''
best = MODEL_CLASS(str(BEST))
assert best.names == NAMES, 'Checkpoint sai mapping 52 lớp'
VAL_ARGS = dict(data=str(YAML), imgsz=IMGSZ, batch=16, device=0 if N_GPU else 'cpu', conf=0.001, iou=0.7, max_det=300, plots=True)
def ultra_eval(split):
    m = best.val(split=split, project=str(RUN_DIR), name=f'ultra_{split}', **VAL_ARGS)
    ap = np.asarray(m.box.all_ap)
    per_class = [{'id': int(c), 'name': NAMES[int(c)], 'group': 'VN' if int(c) >= 32 else 'quoc_te', 'AP50': float(ap[i, 0]), 'AP50_95': float(ap[i].mean())}
                 for i, c in enumerate(m.box.ap_class_index)]
    out = {'mAP50': float(m.box.map50), 'mAP50_95': float(m.box.map), 'precision': float(m.box.mp), 'recall': float(m.box.mr), 'speed_ms': m.speed, 'per_class': per_class}
    for g in ['quoc_te', 'VN']:
        rows = [r for r in per_class if r['group'] == g]
        out[f'mAP50_{g}'] = float(np.mean([r['AP50'] for r in rows])) if rows else None
        out[f'mAP50_95_{g}'] = float(np.mean([r['AP50_95'] for r in rows])) if rows else None
    return out

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import contextlib, io, copy
def coco_eval(split):
    gt_all = json.loads((DATA_ROOT/f'annotations/instances_{split}.json').read_text(encoding='utf8'))
    keep = {Path(m['image']).name for m in selected[split]}
    imgs = [i for i in gt_all['images'] if i['file_name'] in keep]
    ids = {i['id'] for i in imgs}
    gt = {**gt_all, 'images': imgs, 'annotations': [a for a in gt_all['annotations'] if a['image_id'] in ids]}
    by_name = {i['file_name']: i['id'] for i in imgs}
    dets = []
    for i in range(0, len(imgs), 16):
        batch = [str(VIEW/'images'/split/x['file_name']) for x in imgs[i:i+16]]
        for r in best.predict(batch, imgsz=IMGSZ, conf=0.001, iou=0.7, max_det=100, device=0 if N_GPU else 'cpu', verbose=False, stream=True):
            iid = by_name[Path(r.path).name]
            for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                dets.append({'image_id': iid, 'category_id': int(c) + 1, 'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(s)})
    (RUN_DIR/f'coco_detections_{split}.json').write_text(json.dumps(dets))
    def run(cat_ids=None):
        with contextlib.redirect_stdout(io.StringIO()):
            G = COCO(); G.dataset = copy.deepcopy(gt); G.createIndex()
            D = G.loadRes(dets) if dets else None
            if D is None:
                return None
            E = COCOeval(G, D, 'bbox')
            if cat_ids is not None:
                E.params.catIds = cat_ids
            E.evaluate(); E.accumulate(); E.summarize()
        k = ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large', 'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large']
        return {kk: float(v) for kk, v in zip(k, E.stats)}
    present = sorted({a['category_id'] for a in gt['annotations']})
    return {'images': len(imgs), 'boxes': len(gt['annotations']), 'all': run(),
            'quoc_te': run([c for c in present if c <= 32]), 'VN': run([c for c in present if c > 32])}

results = {'val': {'ultralytics': ultra_eval('val'), 'coco': coco_eval('val')}}
(RUN_DIR/'metrics_val.json').write_text(json.dumps(results['val'], ensure_ascii=False, indent=2), encoding='utf8')
v = results['val']
print(f"VAL  mAP50={v['ultralytics']['mAP50']:.4f}  mAP50-95={v['ultralytics']['mAP50_95']:.4f}  P={v['ultralytics']['precision']:.4f}  R={v['ultralytics']['recall']:.4f}")
print('VAL  COCO:', {k: round(x, 4) for k, x in (v['coco']['all'] or {}).items() if k in ('AP', 'AP50', 'AP_small', 'AP_medium', 'AP_large')})
''')
    code('''
# Test: chỉ chạy khi EVAL_TEST = True (sau khi đã chốt checkpoint và cách đánh giá cho mọi mô hình)
if EVAL_TEST:
    results['test'] = {'ultralytics': ultra_eval('test'), 'coco': coco_eval('test')}
    (RUN_DIR/'metrics_test.json').write_text(json.dumps(results['test'], ensure_ascii=False, indent=2), encoding='utf8')
    receipt['test_evaluated'] = True
    t = results['test']
    print(f"TEST mAP50={t['ultralytics']['mAP50']:.4f}  mAP50-95={t['ultralytics']['mAP50_95']:.4f}  AP_small={(t['coco']['all'] or {}).get('AP_small')}")
else:
    print('Bỏ qua test (EVAL_TEST = False).')
''')
    md('## 6. Số tham số, GFLOPs và độ trễ (batch 1, FP32, một GPU)')
    code('''
from ultralytics.utils.torch_utils import get_flops
n_params = sum(p.numel() for p in best.model.parameters())
gflops = get_flops(best.model, IMGSZ)  # GFLOPs tại 640 × 640 (trước khi fuse)
dev = 0 if N_GPU else 'cpu'
rng = random.Random(SEED)
probe = [np.asarray(Image.open(DATA_ROOT/m['image']).convert('RGB'))[:, :, ::-1].copy() for m in rng.sample(selected['val'], min(32, len(selected['val'])))]
kw = dict(imgsz=IMGSZ, device=dev, half=False, conf=0.25, iou=0.7, max_det=100, verbose=False, save=False)
n_warm, n_meas = (50, 200) if MODE == 'full' else (2, 5)
for i in range(n_warm):
    best.predict(probe[i % len(probe)], **kw)
times, stages = [], []
for i in range(n_meas):
    if N_GPU: torch.cuda.synchronize()
    t = time.perf_counter(); r = best.predict(probe[i % len(probe)], **kw)
    if N_GPU: torch.cuda.synchronize()
    times.append((time.perf_counter() - t) * 1000); stages.append(r[0].speed)
latency = {'scope': 'batch 1, ảnh đã nạp sẵn trong RAM → kết quả (gồm tiền xử lý, suy luận, hậu xử lý; không gồm đọc file)', 'precision': 'FP32', 'device': torch.cuda.get_device_name(0) if N_GPU else 'cpu',
           'warmup': n_warm, 'measured': n_meas, 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
           'fps_from_median': 1000 / float(np.median(times)), 'inference_only_median_ms': float(np.median([s['inference'] for s in stages])),
           'params': int(n_params), 'GFLOPs': float(gflops) if gflops else None, 'best_pt_MB': BEST.stat().st_size / 2**20}
(RUN_DIR/'latency_params.json').write_text(json.dumps(latency, ensure_ascii=False, indent=2), encoding='utf8')
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in latency.items() if k != 'scope'})
''')
    md('## 7. Tổng hợp và đóng gói kết quả')
    code('''
row = {'model': Path(MODEL_WEIGHT).stem, 'data': DATA_TAG, 'imgsz': IMGSZ, 'batch': BATCH, 'scale': SCALE, 'seed': SEED, 'mode': MODE, 'epochs': receipt['epochs_completed'], 's_per_epoch': receipt['seconds_per_epoch_median'],
       'val_mAP50': v['ultralytics']['mAP50'], 'val_mAP50_95': v['ultralytics']['mAP50_95'], 'val_P': v['ultralytics']['precision'], 'val_R': v['ultralytics']['recall'],
       'val_AP_small': (v['coco']['all'] or {}).get('AP_small'), 'val_mAP50_95_quoc_te': v['ultralytics']['mAP50_95_quoc_te'], 'val_mAP50_95_VN': v['ultralytics']['mAP50_95_VN'],
       'params_M': latency['params'] / 1e6, 'GFLOPs': latency['GFLOPs'], 'latency_ms': latency['median_ms'], 'FPS': latency['fps_from_median']}
if 'test' in results:
    t = results['test']
    row.update(test_mAP50=t['ultralytics']['mAP50'], test_mAP50_95=t['ultralytics']['mAP50_95'], test_P=t['ultralytics']['precision'], test_R=t['ultralytics']['recall'],
               test_AP_small=(t['coco']['all'] or {}).get('AP_small'), test_mAP50_95_quoc_te=t['ultralytics']['mAP50_95_quoc_te'], test_mAP50_95_VN=t['ultralytics']['mAP50_95_VN'])
pd.DataFrame([row]).to_csv(RUN_DIR/'summary_row.csv', index=False)
receipt.update(status='COMPLETED' if MODE == 'full' else 'SMOKE_PASS', summary=row)
(RUN_DIR/'receipt.json').write_text(json.dumps(receipt, indent=2, default=str))
archive = Path(str(RUN_DIR) + '_artifacts.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in RUN_DIR.rglob('*'):
        if p.is_file() and not p.is_symlink() and 'data' not in p.relative_to(RUN_DIR).parts[:1] and p.suffix != '.cache':
            z.write(p, p.relative_to(RUN_DIR))
print('TẢI FILE:', archive)
try:
    from IPython.display import display
    display(pd.DataFrame([row]).T)
except Exception:
    print(row)
''')
    md(f'''
## Ghi chú cho báo cáo
- Các notebook Ultralytics dùng **cùng một cấu hình**: chỉ khác `MODEL_WEIGHT` (RT-DETR thêm `deterministic=False`). Cấu hình thực tế đầy đủ nằm ở `fit/args.yaml`; optimizer do Ultralytics tự chọn (`auto`) — ghi đúng tên optimizer/lr từ log hoặc `receipt.json`.
- Augmentation online mặc định gồm lật ngang 50%: chữ trong logo có thể bị phản chiếu. Đây là mặc định chung cho 5 mô hình nên phép so sánh vẫn công bằng; nêu là giới hạn.
- Nếu môi trường có gói `albumentations`, Ultralytics tự thêm Blur/MedianBlur/ToGray/CLAHE với xác suất 1% — xem dòng `albumentations:` trong log và ghi vào định nghĩa A0.
- Một seed chưa đủ kết luận mô hình nào tốt hơn ổn định. Vòng xác nhận theo GVHD: chạy lại 2 mô hình được chọn với `SEED = 2026`.
- `seconds_per_epoch_median` gồm cả thời gian validate cuối mỗi epoch; dùng để ước lượng ngân sách GPU (góp ý GVHD mục 2.6.3).
- AP-small theo chuẩn COCO (diện tích < 32² pixel trên ảnh gốc).
''')
    extra = CLS + ("\nTRAIN_ARGS['deterministic'] = False  # RT-DETR: grid_sample không có cài đặt tất định (yêu cầu kỹ thuật)" if IS_RTDETR else '')
    for c in cells:
        c.source = c.source.replace('MODEL_CLASS_NAME__EXTRA__', extra)
    nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    return nb
a.out.mkdir(parents=True,exist_ok=True)
for n in MODELS:
    p=a.out/f'LogoSpot_v6_{n}_default_baseline.ipynb';nbformat.write(build(n),p);print(p)
