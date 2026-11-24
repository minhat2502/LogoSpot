"""Đóng gói ảnh copy-paste (KQ1) thành dataset bổ sung cho E7. Chỉ thêm vào TRAIN; val/test giữ nguyên v6.
Nhãn VN20 (0–19) đổi sang id bộ 52 lớp (+32). Ảnh loại: danh sách LOAI bên dưới (ghi lý do)."""
import json, hashlib, shutil, sys, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT/'training/logospot_v6/copypaste/KQ1'
VN = ROOT/'DATA_TACH_NGUON_v6/VN20_v6_split_70_15_15'
V6 = ROOT/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
OUT = ROOT/'DATA_LOGOSPOT_CP_E7_20261107'
LOAI = {'cp_nhat_vn20_p18_t3715_1.png': 'chỉ dán owen — lớp không thuộc nhóm tăng cường', 'cp_nhat_vn20_p18_t3680_1.png': 'dán bằng bản công cụ cũ (cỡ theo cạnh ngắn 32 px → logo cỡ vừa) và sai ngữ cảnh (logo Techcombank trên tòa nhà ACB)'}
OFF = 32
v6names = {m['id']: m['name'] for m in json.load(open(V6/'class_mapping.json', encoding='utf8'))}
vnnames = [l.strip() for l in open(VN/'classes.txt', encoding='utf8') if l.strip()]
assert all(v6names[i + OFF] == n for i, n in enumerate(vnnames)), 'thứ tự lớp VN20 khác v6'
split = {Path(m['image']).stem: m['split'] for m in json.load(open(VN/'manifest.json', encoding='utf8'))}
v6train = {Path(m['image']).name for m in json.load(open(V6/'manifest.json', encoding='utf8')) if m['split'] == 'train'}
if OUT.exists(): sys.exit(f'{OUT} đã tồn tại — đổi tên/xóa trước khi đóng gói lại')
(OUT/'images').mkdir(parents=True); (OUT/'labels').mkdir()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
items, dropped = [], []
for f in sorted((SRC/'log').glob('*.json')):
    L = json.load(open(f, encoding='utf8')); img = L['image']
    if img in LOAI: dropped.append({'image': img, 'reason': LOAI[img]}); continue
    if not (SRC/'images'/img).is_file(): dropped.append({'image': img, 'reason': 'người làm đã xóa ảnh khi tự duyệt'}); continue
    assert split[Path(L['background']).stem] == 'train' and L['background'] in v6train, L['background']
    for p in L['pasted']: assert split[p['crop_source_image']] == 'train', p
    lines = [l.split() for l in (SRC/'labels'/(Path(img).stem + '.txt')).read_text().splitlines() if l.strip()]
    assert len(lines) == L['n_existing'] + len(L['pasted'])
    out_lines = []
    for x in lines:
        c = int(x[0]); assert 0 <= c < 20; out_lines.append(' '.join([str(c + OFF)] + x[1:]))
    shutil.copy2(SRC/'images'/img, OUT/'images'/img)
    (OUT/'labels'/(Path(img).stem + '.txt')).write_text('\n'.join(out_lines) + '\n')
    items.append({'image': f'images/{img}', 'label': f'labels/{Path(img).stem}.txt', 'image_sha256': sha(OUT/'images'/img),
                  'label_sha256': sha(OUT/'labels'/(Path(img).stem + '.txt')), 'background': L['background'], 'creator': L['creator'],
                  'review': 'tự duyệt bởi người làm (không duyệt chéo bằng công cụ)', 'n_existing': L['n_existing'],
                  'pasted': [{'class_id': p['class_id'] + OFF, 'class_name': p['class_name'], 'crop': p['crop'], 'crop_source_image': p['crop_source_image'],
                              'size_sqrt_area_at_1280': p.get('size_sqrt_area_at_train_px')} for p in L['pasted']]})
from collections import Counter
cnt = Counter(p['class_name'] for it in items for p in it['pasted'])
man = {'dataset': OUT.name, 'base': 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE', 'split': 'train (chỉ bổ sung)', 'created': datetime.datetime.now().isoformat(timespec='seconds'),
       'images': len(items), 'pasted_boxes': sum(cnt.values()), 'pasted_per_class': dict(cnt), 'crops_used': len({p['crop'] for it in items for p in it['pasted']}),
       'dropped': dropped, 'items': items}
(OUT/'CP_MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf8')
(OUT/'README.md').write_text(f"""# {OUT.name}
Ảnh copy-paste thủ công (logo VN nhỏ) bổ sung vào **train** của v6 cho thí nghiệm E7. Val/test không đổi.
{len(items)} ảnh, {sum(cnt.values())} khung dán: {dict(cnt)}. Nhãn theo id 52 lớp của v6. Loại {len(dropped)} ảnh (xem CP_MANIFEST.json).
Mỗi ảnh = một ảnh train v6 (background) + 1–3 logo cắt từ ảnh train khác; không dùng ảnh val/test.
""", encoding='utf8')
print(len(items), 'ảnh', sum(cnt.values()), 'khung', dict(cnt), '| loại', len(dropped), '| crop dùng', man['crops_used'])
print('CP_MANIFEST sha256', sha(OUT/'CP_MANIFEST.json'))
