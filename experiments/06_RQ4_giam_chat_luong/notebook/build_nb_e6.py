"""Tạo LogoSpot_v6_yolo26s_1280_e6_rq4_degrade.ipynb từ notebook E6 (NWD) (chạy trên máy người dùng)."""
import json, re, sys, copy
from pathlib import Path
src_nb, mod_file, out_nb = map(Path, sys.argv[1:4])
nb = json.loads(src_nb.read_text(encoding='utf8'))
cells = nb['cells']
def code(s): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.splitlines(True)}
def md(s): return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(True)}
def get(i): return ''.join(cells[i]['source'])
def put(i, s): cells[i]['source'] = s.splitlines(True)

put(0, """# LogoSpot v6 — RQ4: augmentation giảm chất lượng ảnh (A0 vs A1) trên YOLO26s @1280, cấu hình E6

Gốc: `LogoSpot_v6_yolo26s_1280_e6_nwd.ipynb` — cấu hình cuối **E6** = siêu tham số E5 (SGD lr0 0,01, scale 0,7) + loss NWD (w 0,5, C 32 px).

| AUG | Augmentation | Trạng thái |
|---|---|---|
| A0 | recipe online mặc định của Ultralytics (mosaic, flip, HSV, scale 0,7 …) = **E6** | đã có seed 42 (0,705) và 2026 (0,703) → **không cần chạy lại** |
| A1 | A0 + giảm độ phân giải (p 0,20; hệ số 0,5–0,8; bilinear xuống rồi lên) + Gaussian blur (p 0,15; kernel 3/5; sigma 0,3–1,0) | chạy **SEED = 42** và **SEED = 2026** |

Phép giảm chất lượng chỉ áp cho ảnh train ngay sau khi nạp (trước mosaic/affine); kích thước ảnh không đổi nên nhãn giữ nguyên; validation/test không bị ảnh hưởng.
Kết quả RQ4 = hiệu số ghép cặp A1 − A0 theo từng seed (Bảng 3.10): mAP@0.5:0.95, AP-small, nhóm Việt Nam.

**Cách dùng:** chỉ đổi `SEED` (42 hoặc 2026); giữ `AUG = 'A1'` và `NWD_ON = True` → Add Input dataset v6 → GPU T4×2 → **Save Version (Save & Run All)** → tải `*_artifacts.zip`.
""")


# ô cài phép giảm chất lượng (chèn sau ô cài thư viện, TRƯỚC khi import ultralytics)
mod_src = mod_file.read_text(encoding='utf8')
cells[2:2] = [md("## 0. Cài phép giảm chất lượng ảnh vào Ultralytics (để DDP 2 GPU dùng được)\n"),
              code('%%writefile /kaggle/working/logospot_degrade.py\n' + mod_src),
              code("import sys\nsys.path.insert(0, '/kaggle/working')\nimport logospot_degrade as LD\nprint('Đã cài vào', LD.install())\n# Ultralytics phải được import SAU ô này. Nếu đã import trước đó: Restart Session rồi Run All.\n")]
# chỉ số sau khi chèn: tham số = 6, import = 7, chuẩn bị thư mục = 11, train = 13, tổng hợp = 20
i_par = next(i for i, c in enumerate(cells) if 'MODEL_WEIGHT =' in ''.join(c['source']))
s = get(i_par)
s, n = re.subn(r"(?m)^EXP = .*$", "EXP = 'E5_combo'    # RQ4 trên E6 = E5 + loss NWD (giữ NWD_ON = True)", s); assert n == 1
s += """
# ---- RQ4: A0 = E6 (đã có seed 42 và 2026) | A1 = E6 + giảm chất lượng ảnh ----
AUG = 'A1'          # 'A0' | 'A1'
assert AUG in ('A0', 'A1') and EXP == 'E5_combo' and NWD_ON, 'RQ4 cố định E6 (EXP = E5_combo, NWD_ON = True), chỉ đổi SEED'
import os
os.environ['LOGOSPOT_DEGRADE'] = '1' if AUG == 'A1' else '0'   # tiến trình DDP con kế thừa biến này
AUG_DESIGN = {'p_down': 0.20, 'down_factor': [0.5, 0.8], 'interp': 'bilinear', 'p_blur': 0.15, 'blur_kernel': [3, 5], 'blur_sigma': [0.3, 1.0],
              'where': 'train, sau load_image, trước mosaic/affine', 'noise': False} if AUG == 'A1' else {}
print('AUG =', AUG, '| LOGOSPOT_DEGRADE =', os.environ['LOGOSPOT_DEGRADE'])
"""
put(i_par, s)

i_imp = next(i for i, c in enumerate(cells) if "assert ultralytics.__version__ == '8.4.174'" in ''.join(c['source']))
put(i_imp, get(i_imp) + """
from ultralytics.data.base import BaseDataset
from ultralytics.data.dataset import YOLODataset
assert getattr(BaseDataset.load_image, '_logospot_degrade', False) and YOLODataset.load_image is BaseDataset.load_image, \\
    'Chưa cài phép giảm chất lượng: Restart Session rồi Run All (ô cài phải chạy trước khi import ultralytics)'
print('Phép giảm chất lượng đã cài; đang', 'BẬT' if os.environ.get('LOGOSPOT_DEGRADE') == '1' else 'TẮT')
""")

i_dir = next(i for i, c in enumerate(cells) if "TAG = f'{TAG}_{EXP}_{VARIANT}'" in ''.join(c['source']))
put(i_dir, get(i_dir).replace("TAG = f'{TAG}_{EXP}_{VARIANT}'", "TAG = f'{TAG}_{EXP}_{VARIANT}_{AUG}'"))
# ô minh họa + kiểm tra xác suất, ngay sau ô chuẩn bị thư mục
cells.insert(i_dir + 1, code("""# Kiểm tra A1 trước khi train: tỉ lệ biến đổi thực tế và ảnh minh họa (lưu vào RUN_DIR, có trong zip)
if AUG == 'A1':
    rng = random.Random(SEED)
    sample = rng.sample(selected['train'], 6)
    stats = {'down': 0, 'blur': 0, 'any': 0}
    im0 = np.asarray(Image.open(DATA_ROOT/sample[0]['image']).convert('RGB'))
    for _ in range(2000):
        _, d, b = LD.degrade(im0, rng)
        stats['down'] += d; stats['blur'] += b; stats['any'] += d or b
    stats = {k: v / 2000 for k, v in stats.items()}
    print('Tỉ lệ (kỳ vọng down 0,20 | blur 0,15 | any 0,32):', stats)
    assert abs(stats['down'] - 0.20) < 0.03 and abs(stats['blur'] - 0.15) < 0.03
    tiles = []
    for m in sample[:3]:
        im = np.asarray(Image.open(DATA_ROOT/m['image']).convert('RGB'))
        s = 640 / max(im.shape[:2]); im = np.asarray(Image.fromarray(im).resize((round(im.shape[1]*s), round(im.shape[0]*s))))
        r2 = random.Random(1)
        while True:  # lấy một mẫu có biến đổi để minh họa
            out, d, b = LD.degrade(im, r2)
            if d or b: break
        pad = lambda a: np.pad(a, ((0, 640 - a.shape[0]), (0, 640 - a.shape[1]), (0, 0)), constant_values=114)
        tiles.append(np.concatenate([pad(im), pad(out)], 1))
    Image.fromarray(np.concatenate(tiles, 0)).save(RUN_DIR/'a1_preview.jpg', quality=90)
    (RUN_DIR/'a1_check.json').write_text(json.dumps({'design': AUG_DESIGN, 'observed_rates': stats}, indent=2))
    print('Đã lưu ảnh minh họa (trái: gốc, phải: A1):', RUN_DIR/'a1_preview.jpg')
"""))

i_tr = next(i for i, c in enumerate(cells) if "receipt = {'status': 'STARTED'" in ''.join(c['source']))
put(i_tr, get(i_tr).replace("receipt = {'status': 'STARTED', 'exp': EXP, 'variant': VARIANT,", "receipt = {'status': 'STARTED', 'exp': EXP, 'variant': VARIANT, 'aug': AUG, 'aug_design': AUG_DESIGN,"))
assert "'aug': AUG" in get(i_tr)
i_sum = next(i for i, c in enumerate(cells) if "row = {'exp': EXP," in ''.join(c['source']))
put(i_sum, get(i_sum).replace("row = {'exp': EXP, 'variant': VARIANT,", "row = {'exp': EXP, 'variant': VARIANT, 'aug': AUG,"))

# kiểm tra cú pháp các ô code (bỏ dòng magic)
for i, c in enumerate(cells):
    if c['cell_type'] == 'code':
        s = ''.join(c['source'])
        if s.startswith('%%writefile'): s = s.split('\n', 1)[1]
        compile('\n'.join(l for l in s.splitlines() if not l.lstrip().startswith(('%', '!'))), f'cell{i}', 'exec')
        c['outputs'] = []; c['execution_count'] = None
out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf8')
print('OK', out_nb, len(cells), 'ô')
