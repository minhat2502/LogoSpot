"""Đóng gói dữ liệu BỔ SUNG cho E7 (chỉ thêm vào TRAIN; val/test giữ nguyên v6):
  1) copy-paste KQ1 — nền là ảnh train v6;  2) copy-paste KQ2 — nền là ảnh phố ngoài (nen_ghep, không có logo VN);
  3) ảnh thật nhóm thu thêm (DATA_THU_THEM_E8/E7_20261107_yolo_final, đã lọc trùng val/test/train và sửa nhãn).
Nhãn theo id 52 lớp của v6. Kết quả: ROOT/DATA_LOGOSPOT_E7_BOSUNG_20261108 + E7_MANIFEST.json (sha256 từng file)."""
import json, hashlib, shutil, sys, datetime, csv, cv2, numpy as np
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[3]
CP = ROOT/'training/logospot_v6/copypaste'; TT = ROOT/'DATA_THU_THEM_E8'
VN = ROOT/'DATA_TACH_NGUON_v6/VN20_v6_split_70_15_15'; V6 = ROOT/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
OUT = ROOT/'DATA_LOGOSPOT_E7_BOSUNG_20261108'; OFF = 32
LOAI = {'cp_nhat_vn20_p18_t3715_1.png': 'chỉ dán owen — lớp không thuộc nhóm tăng cường',
        'cp_nhat_vn20_p18_t3680_1.png': 'dán bằng bản công cụ cũ (logo cỡ vừa) và sai ngữ cảnh',
        'cp_abc_anhGhep_1.jpg': 'biển quảng cáo Techcombank có sẵn trong ảnh nền chưa được gán nhãn',
        'cp_abc_anhGhep8_2.jpg': 'gần như trùng cp_abc_anhGhep8_1.jpg (cùng ảnh nền, cùng vị trí dán)'}
v6names = {m['id']: m['name'] for m in json.load(open(V6/'class_mapping.json', encoding='utf8'))}
vnnames = [l.strip() for l in open(VN/'classes.txt', encoding='utf8') if l.strip()]
assert all(v6names[i + OFF] == n for i, n in enumerate(vnnames)), 'thứ tự lớp VN20 khác v6'
vnsplit = {Path(m['image']).stem: m['split'] for m in json.load(open(VN/'manifest.json', encoding='utf8'))}
v6man = [m for m in json.load(open(V6/'manifest.json', encoding='utf8'))]
v6train = {Path(m['image']).name for m in v6man if m['split'] == 'train'}
v6names_all = {Path(m['image']).name for m in v6man}
if OUT.exists(): sys.exit(f'{OUT} đã tồn tại — xóa/đổi tên trước khi đóng gói lại')
(OUT/'images').mkdir(parents=True); (OUT/'labels').mkdir()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# dHash ảnh nền ngoài so với val/test v6 (cache đã có nhiều vùng cắt của val/test)
c = np.load(TT/'_cache_hash_v6.npz', allow_pickle=True); keys = [str(k) for k in c['keys']]; RI = np.repeat(np.arange(len(keys)), c['N'])
info = {m['key']: m for m in v6man if not m.get('augmentation')}
hold = np.array([info[keys[i]]['split'] in ('val', 'test') for i in RI]); HH, HI = c['H'][hold], RI[hold]
LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
def dmin(path):
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        from PIL import Image; g = np.array(Image.open(path).convert('L'))
    H, W = g.shape; best = (999, '')
    for s in (1.0, 0.8, 0.6):
        h, w = int(H*s), int(W*s)
        for y, x in [((H-h)//2, (W-w)//2), (0, 0), (0, W-w), (H-h, 0), (H-h, W-w)]:
            r = cv2.resize(g[y:y+h, x:x+w], (17, 16), interpolation=cv2.INTER_AREA); hsh = np.packbits((r[:, 1:] > r[:, :-1]).flatten())
            d = LUT[hsh[None] ^ HH].sum(1); j = int(d.argmin())
            if d[j] < best[0]: best = (int(d[j]), info[keys[HI[j]]]['image'])
    return best
items, dropped = [], []
def add(kind, src_img, lines, extra):
    name = src_img.name if src_img.suffix.lower() in ('.jpg', '.jpeg', '.png') else src_img.stem + '.jpg'
    assert name not in v6names_all, f'trùng tên với ảnh v6: {name}'
    assert not (OUT/'images'/name).exists(), f'trùng tên: {name}'
    if name == src_img.name: shutil.copy2(src_img, OUT/'images'/name)
    else: cv2.imwrite(str(OUT/'images'/name), cv2.imread(str(src_img)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    lp = OUT/'labels'/(Path(name).stem + '.txt'); lp.write_text('\n'.join(lines) + '\n')
    for l in lines:
        x = l.split(); assert len(x) == 5 and 32 <= int(x[0]) <= 51 and all(0 <= float(v) <= 1 for v in x[1:]), (name, l)
    items.append({'type': kind, 'image': f'images/{name}', 'label': f'labels/{lp.name}', 'image_sha256': sha(OUT/'images'/name),
                  'label_sha256': sha(lp), 'n_boxes': len(lines), **extra})
# 1–2) copy-paste
for kq in ('KQ1', 'KQ2'):
    S = CP/kq
    for f in sorted((S/'log').glob('*.json')):
        L = json.load(open(f, encoding='utf8')); img = L['image']
        if img in LOAI: dropped.append({'source': kq, 'image': img, 'reason': LOAI[img]}); continue
        if not (S/'images'/img).is_file(): dropped.append({'source': kq, 'image': img, 'reason': 'người làm đã xóa ảnh khi tự duyệt'}); continue
        ext = bool(L.get('background_external'))
        if ext:
            assert L.get('background_no_vn_logo_confirmed'), img
            d, ref = dmin(TT/L.get('background_dir', 'nen_ghep')/L['background'])
            assert d > 40, f'ảnh nền {L["background"]} gần ảnh val/test {ref} (kc {d})'
        else:
            assert vnsplit[Path(L['background']).stem] == 'train' and L['background'] in v6train, L['background']
            d, ref = None, None
        for p in L['pasted']: assert vnsplit[p['crop_source_image']] == 'train', p
        raw = [l.split() for l in (S/'labels'/(Path(img).stem + '.txt')).read_text().splitlines() if l.strip()]
        assert len(raw) == L['n_existing'] + len(L['pasted'])
        lines = [' '.join([str(int(x[0]) + OFF)] + x[1:]) for x in raw]
        rv = S/'review'/(Path(img).stem + '.json')
        review = json.load(open(rv, encoding='utf8')) if rv.exists() else None
        add(f'copy_paste_{kq}', S/'images'/img, lines, {
            'background': L['background'], 'background_external': ext, 'background_min_dhash_to_valtest': d, 'background_nearest_valtest': ref,
            'creator': L['creator'], 'review': ({'decision': review['decision'], 'reviewer': review['reviewer']} if review else 'tự duyệt bởi người làm'),
            'n_existing': L['n_existing'],
            'pasted': [{'class_id': p['class_id'] + OFF, 'class_name': p['class_name'], 'crop': p['crop'], 'crop_source_image': p['crop_source_image'],
                        'size_sqrt_area_at_1280': p.get('size_sqrt_area_at_train_px')} for p in L['pasted']]})
# 3) ảnh thật
R = TT/'E7_20261107_yolo_final'
ann = {Path(t['data']['image'].split('d=')[-1]).stem: t['data'] for t in json.load(open(TT/'E7_20261107/annotations_final_20261108.json', encoding='utf8'))}
kt = {Path(r['anh']).stem: r for r in csv.DictReader(open(TT/'bao_cao_kiem_tra_E7.csv', encoding='utf-8-sig'))}
for img in sorted((R/'images').iterdir()):
    lines = [l for l in (R/'labels'/(img.stem + '.txt')).read_text().splitlines() if l.strip()]
    a = ann[img.stem]
    assert kt[img.stem]['ket_qua'] == 'GIỮ', img.name
    add('real_collected', img, lines, {'brand_folder': a['brand'], 'source_page_url': a.get('source_page_url'), 'source_image_url': a.get('source_image_url'),
        'original_sha256': a.get('sha256'), 'labeler_group': a.get('assigned_group'), 'min_dhash_to_v6': int(kt[img.stem]['kc_v6'])})
boxes = Counter(); per_type = Counter(); bt = Counter()
for it in items:
    per_type[it['type']] += 1; bt[it['type']] += it['n_boxes']
    for l in (OUT/it['label']).read_text().split('\n'):
        if l: boxes[v6names[int(l.split()[0])]] += 1
pasted = Counter(p['class_name'] for it in items for p in it.get('pasted', []))
man = {'dataset': OUT.name, 'base': 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE', 'split': 'train (chỉ bổ sung)',
       'created': datetime.datetime.now().isoformat(timespec='seconds'), 'images': len(items), 'images_per_type': dict(per_type),
       'boxes_per_type': dict(bt), 'boxes_per_class': dict(boxes.most_common()), 'pasted_boxes': sum(pasted.values()), 'pasted_per_class': dict(pasted),
       'real_images_excluded': {'duplicate_val_test': 17, 'duplicate_train': 10, 'too_blurry': 2},
       'dropped': dropped, 'items': items}
(OUT/'E7_MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf8')
(OUT/'README.md').write_text(f"""# {OUT.name}
Dữ liệu bổ sung vào **train** của v6 cho thí nghiệm E7 (val/test không đổi). Nhãn theo id 52 lớp của v6.
- Copy-paste thủ công KQ1: {per_type['copy_paste_KQ1']} ảnh (nền = ảnh train v6), KQ2: {per_type['copy_paste_KQ2']} ảnh (nền = ảnh phố ngoài không có logo VN). Logo nguồn đều cắt từ ảnh train. Tổng {sum(pasted.values())} logo dán: {dict(pasted)}.
- Ảnh thật nhóm thu thêm: {per_type['real_collected']} ảnh, {bt['real_collected']} khung. Đã loại 17 ảnh trùng val/test, 10 trùng train (dHash + ORB), 2 ảnh quá nhòe; nhãn đã soát và sửa (khung thẳng, quy ước v6).
- Loại {len(dropped)} ảnh copy-paste (lý do trong E7_MANIFEST.json).
""", encoding='utf8')
print(dict(per_type), '| khung', dict(bt), '| logo dán', dict(pasted), '| loại', len(dropped))
print('khung theo lớp', dict(boxes.most_common()))
print('E7_MANIFEST sha256', sha(OUT/'E7_MANIFEST.json'))
