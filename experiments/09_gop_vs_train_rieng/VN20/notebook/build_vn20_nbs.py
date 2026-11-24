# Tạo 7 notebook train RIÊNG bộ VN20 (v6, chỉ ảnh gốc) — cùng cách với bộ FLICKR32 người 1/2 đã chạy.
import json, copy, re
from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parent
def src(c): return ''.join(c['source'])
def put(c, s): c['source'] = s.splitlines(keepends=True)
def clean(nb):
    for c in nb['cells']:
        if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
    return nb
DS = 'VN20_v6_split_70_15_15'
# ---------- 6 mô hình Ultralytics: từ template FLICKR32 ----------
T = json.load(open(S/'flickr32/LogoSpot_flickr32v6_yolov8s_640_baseline.ipynb', encoding='utf8'))
MODELS = [('yolov8s', 'YOLOv8s'), ('yolov9s', 'YOLOv9s'), ('yolov10s', 'YOLOv10s'), ('yolo11s', 'YOLO11s'), ('yolo26s', 'YOLO26s'), ('rtdetr-l', 'RT-DETR-L')]
for w, name in MODELS:
    nb = clean(copy.deepcopy(T)); c = nb['cells']
    put(c[0], f"""# LogoSpot v6 — {name}: train RIÊNG trên bộ Việt Nam VN20 v6 (20 lớp, chia 70/15/15)

Baseline 640 giữ **y hệt** cấu hình mặc định Ultralytics (50 epoch, seed 42, imgsz 640) và **y hệt** notebook train riêng bộ FLICKR32 —
chỉ khác nguồn dữ liệu: notebook đọc thẳng thư mục **`{DS}`** (đã tách sẵn train/val/test theo bộ chia v6, chỉ ảnh gốc, id lớp 0–19, có `data.yaml`).
{'RT-DETR-L: thêm `deterministic=False` (grid_sample không có cài đặt tất định), giống baseline gộp. ' if w == 'rtdetr-l' else ''}
**Cách chạy:** Add Input dataset chứa thư mục **`{DS}`** → Settings: **GPU T4×2** + **Internet On**
→ **Save Version (Save & Run All)** → chờ xong → tải file `*_artifacts.zip` trong Output và gửi lại nhóm trưởng.
(`EVAL_TEST = False` — không mở test.) Notebook tự tìm thư mục `{DS}` trong `/kaggle/input`; chỉ khi tự tìm thất bại mới cần điền `DATA_ROOT_OVERRIDE`.
""")
    p = src(c[3])
    p = p.replace("MODEL_WEIGHT = 'yolov8s.pt'", f"MODEL_WEIGHT = '{w}.pt'")
    p = re.sub(r"DATASET_DIR_NAME = '[^']*'", f"DATASET_DIR_NAME = '{DS}'", p)
    p = re.sub(r"NC_EXPECTED = 32 +# số lớp mong đợi của bộ FLICKR32", "NC_EXPECTED = 20             # số lớp mong đợi của bộ VN20", p)
    p = p.replace("'/kaggle/input/logoflickr32/FLICKR32_v6_split_70_15_15'", f"'/kaggle/input/<ten-dataset>/{DS}'")
    p = p.replace("'/kaggle/input/datasets/<user>/logoflickr32/FLICKR32_v6_split_70_15_15'", f"'/kaggle/input/datasets/<user>/<ten-dataset>/{DS}'")
    assert f"'{w}.pt'" in p and DS in p and 'NC_EXPECTED = 20' in p and 'FLICKR32' not in p, p
    put(c[3], p)
    put(c[5], src(c[5]).replace('FLICKR32 v6', 'VN20 v6'))
    s6 = src(c[6]).replace("DATA_TAG = 'flickr32v6'", "DATA_TAG = 'vn20v6'"); assert "'vn20v6'" in s6; put(c[6], s6)
    s11 = src(c[11])
    if w == 'rtdetr-l':
        s11 = s11.replace("MODEL_CLASS = YOLO\n", "MODEL_CLASS = RTDETR\nTRAIN_ARGS['deterministic'] = False  # RT-DETR: grid_sample không có cài đặt tất định (yêu cầu kỹ thuật)\n")
        assert 'RTDETR' in s11
    put(c[11], s11)
    put(c[13], src(c[13]).replace('bộ FLICKR32', 'bộ VN20'))
    put(c[19], src(c[19]).replace("bộ `FLICKR32_v6_split_70_15_15` (logoflickr32), 32 lớp", f"bộ `{DS}`, 20 lớp"))
    for i, cc in list(enumerate(c))[1:]:
        assert 'FLICKR32' not in src(cc) and 'flickr32' not in src(cc), (w, i)
    json.dump(nb, open(H/f'LogoSpot_vn20v6_{w}_640_baseline.ipynb', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
# ---------- RF-DETR-S: từ notebook v6VN, thay phần nạp dữ liệu bằng thư mục VN20 ----------
R = clean(json.load(open(S/'LogoSpot_v6VN_rfdetr-s_512_baseline.ipynb', encoding='utf8'))); c = R['cells']
put(c[0], f"""# LogoSpot v6 — RF-DETR-S: train RIÊNG trên bộ Việt Nam VN20 v6 (20 lớp, chia 70/15/15)

Cấu hình mặc định rfdetr 1.11.2 (ảnh 512 px, batch 4, 50 epoch, seed 42) giống baseline gộp; chỉ khác nguồn dữ liệu: đọc thẳng thư mục
**`{DS}`** (bộ chia v6, chỉ ảnh gốc, id lớp 0–19). Ô đánh giá dùng bản đã sửa lỗi ánh xạ class_id.

**Cách chạy:** Add Input dataset chứa thư mục **`{DS}`** → Settings: **GPU T4×2** (dùng 1 GPU) + **Internet On**
→ **Save Version (Save & Run All)** → tải `*_artifacts.zip` trong Output. Nếu dừng ở ô đầu với thông báo "Restart & Run All" (vừa cài rfdetr): chạy lại Save & Run All một lần.
""")
p = src(c[3]); p = p.replace("DATA_ROOT_OVERRIDE = ''      # để trống: tự tìm dataset trong /kaggle/input",
    f"DATASET_DIR_NAME = '{DS}'\nDATA_ROOT_OVERRIDE = ''      # để trống: tự tìm thư mục {DS} trong /kaggle/input"); assert DS in p; put(c[3], p)
put(c[5], f"## 2. Tìm và kiểm tra bộ {DS}")
put(c[6], '''EXPECTED_COUNTS = {'train': (1147, 4320), 'val': (244, 906), 'test': (245, 898)}   # ảnh, hộp (README của bộ)
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def discover_root(base, override=''):
    if override:
        root = Path(override); assert (root/'manifest.json').is_file(), f'Không có manifest tại {root}'; return root
    found = [p.parent for p in Path(base).rglob('manifest.json') if p.parent.name == DATASET_DIR_NAME and (p.parent/'images/train').is_dir()]
    assert len(found) == 1, f'Cần đúng một thư mục {DATASET_DIR_NAME}, tìm thấy {found}. Kiểm tra Add Input hoặc DATA_ROOT_OVERRIDE.'
    return found[0]

DATA_ROOT = discover_root('/kaggle/input', DATA_ROOT_OVERRIDE)
print('DATA_ROOT =', DATA_ROOT)
manifest = json.loads((DATA_ROOT/'manifest.json').read_text(encoding='utf8'))
names = [l.strip() for l in (DATA_ROOT/'classes.txt').read_text(encoding='utf8').splitlines() if l.strip()]
assert len(names) == 20, len(names)
mapping = [{'id': i, 'name': n} for i, n in enumerate(names)]
assert all(m['source'] == 'VN20' and not m['augmentation'] for m in manifest), 'Bộ phải chỉ gồm ảnh gốc VN20'
for split, (n_img, n_box) in EXPECTED_COUNTS.items():
    items = [m for m in manifest if m['split'] == split]
    assert len(items) == n_img and sum(m['boxes'] for m in items) == n_box, (split, len(items), sum(m['boxes'] for m in items))
    for m in items:
        img, lab = DATA_ROOT/m['image'], DATA_ROOT/m['label']
        assert img.is_file() and lab.is_file(), m['key']
        lines = [l for l in lab.read_text().splitlines() if l.strip()]
        assert len(lines) == m['boxes'], m['key']
        for line in lines:
            c, x, y, w, h = line.split(); x, y, w, h = map(float, (x, y, w, h))
            assert 0 <= int(c) < 20 and w > 0 and h > 0 and x - w/2 >= -1e-7 and y - h/2 >= -1e-7 and x + w/2 <= 1 + 1e-7 and y + h/2 <= 1 + 1e-7, m['key']
        if VERIFY_ALL_FILE_HASHES:
            assert sha(img) == m['export_sha256'], m['key']   # ảnh giống hệt v6 (nhãn đã đổi id nên không so hash nhãn)
    print(f'{split}: {n_img} ảnh, {n_box} box — PASS')
for s1, s2 in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    assert not ({m['group_id'] for m in manifest if m['split'] == s1} & {m['group_id'] for m in manifest if m['split'] == s2}), (s1, s2)
EXPECTED_LOCK = {'dataset': DATASET_DIR_NAME, 'source': 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE (chỉ VN20, ảnh gốc)', 'counts': EXPECTED_COUNTS}
print('Bộ VN20 v6: số ảnh/hộp, hình học nhãn, hash ảnh, không rò nhóm cảnh: PASS')
''')
put(c[7], '''# ---- Bộ VN20 đã tách sẵn (id lớp 0–19): chỉ chép COCO GT sang thư mục làm việc ----
SUBSET, GROUP, DATA_TAG = 'VN', 'VN', 'vn20v6'
SUB_NAMES = {i: n for i, n in enumerate(names)}
SUBDIR = (Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('.')).resolve()/'subset_VN'
shutil.rmtree(SUBDIR, ignore_errors=True); SUBDIR.mkdir(parents=True)
for split in ['train', 'val', 'test']:
    gt = json.loads((DATA_ROOT/f'annotations/instances_{split}.json').read_text(encoding='utf8'))
    items = [m for m in manifest if m['split'] == split]
    assert len(gt['images']) == len(items), (split, len(gt['images']), len(items))
    cats = sorted(gt['categories'], key=lambda c: c['id'])
    assert [c['id'] for c in cats] == list(range(1, 21)) and [c['name'] for c in cats] == names
    assert all(1 <= a['category_id'] <= 20 for a in gt['annotations'])
    (SUBDIR/f'instances_{split}.json').write_text(json.dumps(gt), encoding='utf8')
    print(f'VN {split}: {len(items)} ảnh, {len(gt["annotations"])} hộp, 20 lớp')
''')
s9 = src(c[9]).replace("RUN_ID = f'rfdetr-s_v6{SUBSET}_default", "RUN_ID = f'rfdetr-s_{DATA_TAG}_default").replace("'DATASET_LOCK_V6.json'", "'DATASET_INFO.json'")
assert 'DATA_TAG' in s9; put(c[9], s9)
json.dump(R, open(H/'LogoSpot_vn20v6_rfdetr-s_512_baseline.ipynb', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
print(sorted(p.name for p in H.glob('*.ipynb')))
