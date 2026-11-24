"""Tạo LogoSpot_v6_yolo26s_1280_e7_cp.ipynb từ notebook E6 (NWD): E7 = E6 + ảnh copy-paste thủ công trong train."""
import json, sys
from pathlib import Path
src_nb, out_nb, cp_sha = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
nb = json.loads(src_nb.read_text(encoding='utf8')); cells = nb['cells']
def code(s): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n').splitlines(True)}
def md(s): return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(True)}
def find(t): return next(i for i, c in enumerate(cells) if t in ''.join(c['source']))
def get(i): return ''.join(cells[i]['source'])
def put(i, s): cells[i]['source'] = s.splitlines(True)

cells[0] = md("""
# LogoSpot v6 — E7: E6 + copy-paste logo nhỏ thủ công (YOLO26s @1280)

**E7 = E6 (siêu tham số E5 + loss NWD) + 101 ảnh train có dán thêm logo Việt Nam cỡ nhỏ** (204 khung, 6 lớp yếu vì logo nhỏ:
mbbank, techcombank, vpbank, canifa, yody, vinfast). Mỗi ảnh do người đặt logo bằng tay (công cụ `CONG_CU_COPY_PASTE.html`), cỡ 8–32 px
(√rộng×cao ở thang 1280), chỉ dùng ảnh **train**. Val/test giữ nguyên v6 → so sánh trực tiếp với E6 cùng seed.

**Quy tắc nhận (ghi trước khi chạy), trung bình hai seed so với E6:** AP-small ≥ +0,01 **và** nhóm VN ≥ +0,005 **và** mAP@0.5:0.95 không giảm.
E6: seed 42 = 0,705 (AP-small 0,438, VN 0,594); seed 2026 = 0,703 (0,431; 0,601).

**Cách dùng:** Add Input **2 dataset**: `DATA_LOGOSPOT_52_20261102_v6_OFFLINE` **và** dataset copy-paste (`DATA_LOGOSPOT_CP_E7_20261107`)
→ GPU T4×2 + Internet On → chỉ đổi `SEED` (42 hoặc 2026) → **Save Version (Save & Run All)** → tải `*_artifacts.zip`.
""")

i = find('MODEL_WEIGHT =')
put(i, get(i) + """
# ---- E7: copy-paste thủ công ----
CP_ON = True        # False = đúng E6
CP_MANIFEST_SHA256 = '%s'   # khóa bộ ảnh copy-paste
VARIANT = VARIANT + ('_CP101' if CP_ON else '')
print('VARIANT =', VARIANT)
""" % cp_sha)

i = find("VIEW = RUN_DIR/'data'")
cells.insert(i + 1, code("""
# ---- E7: thêm ảnh copy-paste thủ công vào TRAIN (val/test giữ nguyên v6) ----
CP_INFO = {'on': CP_ON}
if CP_ON:
    found = [p.parent for p in Path('/kaggle/input').rglob('CP_MANIFEST.json')] if Path('/kaggle/input').is_dir() else []
    assert len(found) == 1, f'Cần đúng 1 dataset copy-paste (có CP_MANIFEST.json) trong Input, tìm thấy {found}'
    CP_ROOT = found[0]
    got = hashlib.sha256((CP_ROOT/'CP_MANIFEST.json').read_bytes()).hexdigest()
    assert got == CP_MANIFEST_SHA256, f'CP_MANIFEST.json khác bản đã khóa ({got[:12]}…)'
    CPM = json.loads((CP_ROOT/'CP_MANIFEST.json').read_text(encoding='utf8'))
    assert CPM['base'] == 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
    v6_train = {Path(m['image']).name for m in manifest if m['split'] == 'train'}
    v6_holdout = {Path(m['image']).stem for m in manifest if m['split'] in ('val', 'test')}
    items = CPM['items'] if MODE == 'full' else CPM['items'][:8]
    n_box = 0
    for it in items:
        assert it['background'] in v6_train, f"Ảnh nền không thuộc train v6: {it['background']}"
        assert all(p['crop_source_image'] not in v6_holdout for p in it['pasted']), 'Logo nguồn lấy từ val/test'
        assert all(32 <= p['class_id'] <= 51 for p in it['pasted'])
        for field, kind in [('image', 'images'), ('label', 'labels')]:
            src = CP_ROOT/it[field]
            assert hashlib.sha256(src.read_bytes()).hexdigest() == it[f'{field}_sha256'], f'Hash sai: {src.name}'
            dst = VIEW/kind/'train'/src.name
            assert not dst.exists(), f'Trùng tên với ảnh train v6: {src.name}'
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
        n_box += len(it['pasted'])
    CP_INFO.update(dataset=CP_ROOT.name, manifest_sha256=got, images=len(items), pasted_boxes=n_box, pasted_per_class=CPM['pasted_per_class'], dropped=len(CPM['dropped']))
    (RUN_DIR/'CP_MANIFEST.json').write_bytes((CP_ROOT/'CP_MANIFEST.json').read_bytes())
n_train = len(list((VIEW/'images'/'train').iterdir()))
print('Copy-paste:', CP_INFO, '| ảnh train sau khi thêm:', n_train)
"""))

i = find("receipt = {'status': 'STARTED'")
s = get(i); a = "'test_evaluated': False}"; assert s.count(a) == 1
put(i, s.replace(a, "'test_evaluated': False, 'copy_paste': CP_INFO}"))
i = find("row = {'exp': EXP,")
s = get(i); a = "row = {'exp': EXP, 'variant': VARIANT,"; assert a in s
put(i, s.replace(a, "row = {'exp': EXP, 'variant': VARIANT, 'cp_images': CP_INFO.get('images', 0),"))

for k, c in enumerate(cells):
    if c['cell_type'] == 'code':
        s = ''.join(c['source'])
        if s.startswith('%%writefile'): s = s.split('\n', 1)[1]
        compile('\n'.join(l for l in s.splitlines() if not l.lstrip().startswith(('%', '!'))), f'cell{k}', 'exec')
        c['outputs'] = []; c['execution_count'] = None
out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf8')
print('OK', out_nb, len(cells), 'ô')
