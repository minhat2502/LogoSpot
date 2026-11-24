"""Tạo notebook E7 chính thức từ notebook E6 (NWD): E7 = E6 + dữ liệu bổ sung train (copy-paste KQ1+KQ2 + ảnh thật thu thêm)."""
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
# LogoSpot v6 — E7: E6 + dữ liệu bổ sung (copy-paste thủ công + ảnh thật) (YOLO26s @1280)

**E7 = E6 (siêu tham số E5 + loss NWD) + 493 ảnh thêm vào train** (thư mục `bo_sung_E7/` trong dataset `DATA_LOGOSPOT_52_20261108_E7`):
- 114 ảnh copy-paste thủ công logo VN cỡ nhỏ (KQ1 101 ảnh nền train v6; KQ2 13 ảnh nền phố ngoài; 243 logo dán, 6 lớp yếu);
- 379 ảnh thật nhóm thu thêm (1.650 khung; đã loại ảnh trùng val/test/train, nhãn đã soát và sửa).
Val/test giữ nguyên v6 → so trực tiếp với E6 cùng seed. Không tách được tác dụng riêng của copy-paste và ảnh thật.

**Quy tắc nhận (ghi trước khi chạy), trung bình hai seed so với E6:** AP-small ≥ +0,01 **và** nhóm VN ≥ +0,005 **và** mAP@0.5:0.95 không giảm.
E6: seed 42 = 0,705 (AP-small 0,438, VN 0,594); seed 2026 = 0,703 (0,431; 0,601).

**Cách dùng:** Add Input **1 dataset** `DATA_LOGOSPOT_52_20261108_E7` (= v6 nguyên vẹn + thư mục `bo_sung_E7/`)
→ GPU T4×2 + Internet On → **Save Version (Save & Run All)** → tải `*_artifacts.zip`. Seed đã đặt sẵn theo tên notebook.
""")


i = find('MODEL_WEIGHT =')
put(i, get(i) + """
# ---- E7: dữ liệu bổ sung train ----
CP_ON = True        # False = đúng E6
CP_MANIFEST_SHA256 = '%s'   # khóa bộ dữ liệu bổ sung (E7_MANIFEST.json)
VARIANT = VARIANT + ('_BS493' if CP_ON else '')
print('VARIANT =', VARIANT)
""" % cp_sha)

i = find("VIEW = RUN_DIR/'data'")
cells.insert(i + 1, code("""
# ---- E7: thêm dữ liệu bổ sung vào TRAIN (val/test giữ nguyên v6) ----
CP_INFO = {'on': CP_ON}
if CP_ON:
    found = [p.parent for p in Path(DATA_ROOT).rglob('E7_MANIFEST.json')]
    assert len(found) == 1, f'Cần đúng 1 thư mục bo_sung_E7 (có E7_MANIFEST.json) trong dataset DATA_LOGOSPOT_52_20261108_E7, tìm thấy {found}'
    CP_ROOT = found[0]
    got = hashlib.sha256((CP_ROOT/'E7_MANIFEST.json').read_bytes()).hexdigest()
    assert got == CP_MANIFEST_SHA256, f'E7_MANIFEST.json khác bản đã khóa ({got[:12]}…)'
    CPM = json.loads((CP_ROOT/'E7_MANIFEST.json').read_text(encoding='utf8'))
    assert CPM['base'] == 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
    v6_train = {Path(m['image']).name for m in manifest if m['split'] == 'train'}
    v6_holdout = {Path(m['image']).stem for m in manifest if m['split'] in ('val', 'test')}
    items = CPM['items'] if MODE == 'full' else CPM['items'][:8] + [it for it in CPM['items'] if it['type'] == 'real_collected'][:4]
    n_box = 0
    for it in items:
        if it['type'].startswith('copy_paste'):
            if not it['background_external']:
                assert it['background'] in v6_train, f"Ảnh nền không thuộc train v6: {it['background']}"
            assert all(p['crop_source_image'] not in v6_holdout for p in it['pasted']), 'Logo nguồn lấy từ val/test'
        for field, kind in [('image', 'images'), ('label', 'labels')]:
            src = CP_ROOT/it[field]
            assert hashlib.sha256(src.read_bytes()).hexdigest() == it[f'{field}_sha256'], f'Hash sai: {src.name}'
            dst = VIEW/kind/'train'/src.name
            assert not dst.exists(), f'Trùng tên với ảnh train v6: {src.name}'
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
        n_box += it['n_boxes']
    from collections import Counter as _C
    CP_INFO.update(dataset=CP_ROOT.name, manifest_sha256=got, images=len(items), boxes=n_box, images_per_type=dict(_C(it['type'] for it in items)),
                   pasted_boxes=CPM['pasted_boxes'], dropped=len(CPM['dropped']))
    (RUN_DIR/'E7_MANIFEST.json').write_bytes((CP_ROOT/'E7_MANIFEST.json').read_bytes())
n_train = len(list((VIEW/'images'/'train').iterdir()))
print('Dữ liệu bổ sung:', CP_INFO, '| ảnh train sau khi thêm:', n_train)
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
