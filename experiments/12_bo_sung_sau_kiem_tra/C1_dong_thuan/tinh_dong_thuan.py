# -*- coding: utf-8 -*-
"""C1 - Độ đồng thuận gán nhãn giữa người A (nhãn v6.1 hiện có) và người B (gán độc lập lại 50 ảnh).

Chạy:  python tinh_dong_thuan.py <export_cua_B.json>
  - export_cua_B.json: file Label Studio "JSON" (không phải JSON-MIN) HOẶC file COCO.
Chỉ số:
  khớp M   : ghép 1-1 tham lam theo IoU giảm dần, CÙNG lớp, IoU >= 0,5
  đồng thuận = 2M / (N_A + N_B)   (tương đương F1 khi coi A là chuẩn)
Báo thêm: đồng thuận bỏ qua lớp (chỉ vị trí), số cặp lệch lớp, IoU trung bình các cặp khớp, theo cỡ hộp (COCO small/medium/large),
và danh sách ảnh lệch nhiều nhất để xem lại.
"""
import json, re, sys, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = json.load(open(HERE / 'nhan_A_v6_1.json', encoding='utf8'))
name2cid = {c['name']: c['id'] for c in A['categories']}
cid2name = {v: k for k, v in name2cid.items()}
fname2id = {im['file_name']: im['id'] for im in A['images']}


def base(p):
    n = Path(str(p).split('?')[0]).name
    n = re.sub(r'^[0-9a-f]{8}-', '', n)  # Label Studio thêm tiền tố 8 ký tự hex khi upload
    return n


def load_B(path):
    d = json.load(open(path, encoding='utf8'))
    out = collections.defaultdict(list); unk = collections.Counter(); seen = set()
    if isinstance(d, dict) and 'annotations' in d:  # COCO
        bid = {im['id']: base(im['file_name']) for im in d['images']}
        bname = {c['id']: c['name'] for c in d['categories']}
        seen = set(bid.values())
        for a in d['annotations']:
            out[bid[a['image_id']]].append((name2cid.get(bname[a['category_id']]), a['bbox']))
        return out, seen, unk
    for t in d:  # Label Studio JSON
        f = base(next(iter(t['data'].values())))
        seen.add(f)
        anns = [a for a in t.get('annotations', []) if not a.get('was_cancelled')]
        if not anns:
            continue
        for r in anns[-1]['result']:
            if r.get('type') != 'rectanglelabels':
                continue
            v = r['value']; W, H = r['original_width'], r['original_height']
            lab = v['rectanglelabels'][0]
            if lab not in name2cid:
                unk[lab] += 1
            out[f].append((name2cid.get(lab), [v['x'] * W / 100, v['y'] * H / 100, v['width'] * W / 100, v['height'] * H / 100]))
    return out, seen, unk


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def match(ga, gb, same_class):
    pairs = sorted(((iou(a[1], b[1]), i, j) for i, a in enumerate(ga) for j, b in enumerate(gb)
                    if (not same_class or a[0] == b[0])), reverse=True)
    ua, ub, m = set(), set(), []
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); m.append((i, j, v))
    return m


def size(b):
    a = b[2] * b[3]
    return 'small' if a < 32 ** 2 else 'medium' if a < 96 ** 2 else 'large'


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    Bd, seen, unk = load_B(sys.argv[1])
    if unk:
        print('CẢNH BÁO nhãn không thuộc 52 lớp:', dict(unk))
    miss = [f for f in fname2id if f not in seen]
    if miss:
        print(f'CẢNH BÁO {len(miss)} ảnh của gói không có trong export của B (tính như B không gán hộp nào):', miss[:5])
    Aimg = collections.defaultdict(list)
    for a in A['annotations']:
        Aimg[a['image_id']].append((a['category_id'], a['bbox']))
    NA = NB = M = Mloc = 0; ious = []; per = []
    sz = collections.defaultdict(lambda: [0, 0, 0])  # [N_A, N_B, M] theo cỡ hộp
    conf = collections.Counter()
    for f, iid in fname2id.items():
        ga, gb = Aimg[iid], Bd.get(f, [])
        m = match(ga, gb, True); ml = match(ga, gb, False)
        NA += len(ga); NB += len(gb); M += len(m); Mloc += len(ml)
        ious += [v for _, _, v in m]
        # hộp B đã khớp được xếp theo cỡ của hộp A tương ứng, hộp B không khớp theo cỡ của chính nó
        mb = {j: i for i, j, _ in m}
        for _, b in ga: sz[size(b)][0] += 1
        for j, (_, b) in enumerate(gb): sz[size(ga[mb[j]][1] if j in mb else b)][1] += 1
        for i, _, _ in m: sz[size(ga[i][1])][2] += 1
        for i, j, _ in ml:
            if ga[i][0] != gb[j][0]:
                conf[(cid2name.get(ga[i][0]), cid2name.get(gb[j][0]))] += 1
        per.append((len(ga) + len(gb) - 2 * len(m), f, len(ga), len(gb), len(m)))
    ag = 2 * M / max(1, NA + NB)
    print(f'\n50 ảnh | N_A {NA} hộp | N_B {NB} hộp | khớp M {M}')
    print(f'Đồng thuận (cùng lớp, IoU>=0,5) = 2M/(N_A+N_B) = {ag:.3f}')
    print(f'Đồng thuận chỉ vị trí (bỏ qua lớp)            = {2 * Mloc / max(1, NA + NB):.3f}')
    if ious:
        print(f'IoU trung bình các cặp khớp = {sum(ious) / len(ious):.3f} (trung vị {sorted(ious)[len(ious) // 2]:.3f})')
    for k in ('small', 'medium', 'large'):
        a, b, m = sz[k]
        if a + b:
            print(f'  {k:6s}: N_A {a:3d}  N_B {b:3d}  M {m:3d}  ->  {2 * m / (a + b):.3f}')
    if conf:
        print('Cặp lệch lớp (A -> B):', dict(conf))
    print('\nẢnh lệch nhiều nhất (số hộp không khớp, file, N_A, N_B, M):')
    for p in sorted(per, reverse=True)[:8]:
        if p[0]:
            print('  ', p)
    json.dump({'N_A': NA, 'N_B': NB, 'M': M, 'dong_thuan': ag, 'dong_thuan_vi_tri': 2 * Mloc / max(1, NA + NB),
               'iou_tb': sum(ious) / len(ious) if ious else None, 'theo_co': {k: v for k, v in sz.items()},
               'lech_lop': {f'{a}->{b}': n for (a, b), n in conf.items()}},
              open(HERE / 'ket_qua_dong_thuan.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    print('\nĐã lưu ket_qua_dong_thuan.json')


if __name__ == '__main__':
    main()
