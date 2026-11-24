# -*- coding: utf-8 -*-
"""C5 - RQ4: đo độ bền của A0 (E6 NWD) và A1 (E6 NWD + giảm chất lượng) trên ảnh val v6 bị làm mờ / giảm phân giải.

Chạy (PowerShell, từ thư mục Đồ án):
    prototype\.venv\Scripts\python.exe training\logospot_v6\12_bo_sung_sau_kiem_tra\C5_rq4_lam_mo\rq4_lam_mo.py
Tùy chọn: --device 0 | cpu   --conds sach,down05,blur_k5s1,blur_k9s2,down05_blur   --imgsz 1280

- Chỉ dùng tập VAL v6 (580 ảnh, 1780 hộp). KHÔNG đụng tập test.
- Các phép biến đổi là CỐ ĐỊNH (áp cho mọi ảnh, không ngẫu nhiên) nên chạy lại cho kết quả y hệt.
  down05      : bilinear xuống 0,5 rồi lên lại kích thước gốc (biên dưới của khoảng huấn luyện A1 0,5-0,8)
  blur_k5s1   : Gaussian kernel 5, sigma 1,0 (biên trên của khoảng huấn luyện A1)
  blur_k9s2   : Gaussian kernel 9, sigma 2,0 (NẶNG HƠN mọi mức A1 thấy khi huấn luyện)
  down05_blur : down05 rồi blur_k5s1
- Dự đoán conf 0,001, iou 0,7, max_det 300, imgsz 1280 (cùng cấu hình đánh giá Chương 3), chấm bằng pycocotools.
- Bước kiểm tra: điều kiện 'sach' phải khớp mAP val đã báo cáo của từng checkpoint (sai lệch nhỏ do GPU/phiên bản là bình thường).
"""
import argparse, json, sys, zipfile, hashlib, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                      # ...\Đồ án
V6 = ROOT / 'training' / 'logospot_v6'
DATA = ROOT / 'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
CKPTS = {
    'A0_seed42':   V6 / '05_E6_NWD/ket_qua/yolo26s_1280_e6_nwd_42.zip',
    'A0_seed2026': V6 / '05_E6_NWD/ket_qua/yolo26s_1280_e6_nwd_2026.zip',
    'A1_seed42':   V6 / '06_RQ4_giam_chat_luong/ket_qua/yolo26s_1280_e6_rq4_seed42.zip',
    'A1_seed2026': V6 / '06_RQ4_giam_chat_luong/ket_qua/yolo26s_1280_e6_rq4_seed2026_final.zip',
}


def down(im, f=0.5):
    h, w = im.shape[:2]
    s = cv2.resize(im, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


CONDS = {
    'sach': lambda im: im,
    'down05': down,
    'blur_k5s1': lambda im: cv2.GaussianBlur(im, (5, 5), 1.0),
    'blur_k9s2': lambda im: cv2.GaussianBlur(im, (9, 9), 2.0),
    'down05_blur': lambda im: cv2.GaussianBlur(down(im), (5, 5), 1.0),
}


def extract(name, zp, cache):
    out = cache / f'{name}.pt'
    with zipfile.ZipFile(zp) as z:
        mem = [m for m in z.namelist() if m.endswith('weights/best.pt')]
        assert len(mem) == 1, (zp, mem)
        for m in z.namelist():           # module phụ (nếu checkpoint cần khi nạp)
            if m.endswith('.py') and '/' not in m:
                (cache / m).write_bytes(z.read(m))
        if not out.exists():
            out.write_bytes(z.read(mem[0]))
    return out


def saved_val_ap(zp):
    with zipfile.ZipFile(zp) as z:
        m = [n for n in z.namelist() if n.endswith('metrics_val.json')]
        return json.loads(z.read(m[0]))['coco']['all']['AP'] if m else None


def make_images(cond, gt, cache):
    if cond == 'sach':
        return DATA / 'images/val'
    d = cache / 'anh' / cond
    d.mkdir(parents=True, exist_ok=True)
    for im in gt['images']:
        dst = d / im['file_name']
        if dst.exists():
            continue
        src = cv2.imread(str(DATA / 'images/val' / im['file_name']), cv2.IMREAD_COLOR)
        assert src is not None, im['file_name']
        prm = [cv2.IMWRITE_PNG_COMPRESSION, 1] if dst.suffix.lower() == '.png' else [cv2.IMWRITE_JPEG_QUALITY, 100]
        cv2.imwrite(str(dst), CONDS[cond](src), prm)
    return d


def predict(model, img_dir, gt, args, name2cid):
    names = model.names
    cmap = {k: name2cid.get(v, k + 1) for k, v in names.items()}
    fid = {im['file_name']: im['id'] for im in gt['images']}
    dets = []
    files = [str(img_dir / im['file_name']) for im in gt['images']]
    for i in range(0, len(files), 16):
        if i % 160 == 0:
            print(f'    {i}/{len(files)} ảnh', flush=True)
        for r in model.predict(files[i:i + 16], imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=300,
                               device=args.device, verbose=False, stream=True):
            iid = fid[Path(r.path).name]
            b = r.boxes
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                dets.append({'image_id': iid, 'category_id': cmap[int(c)],
                             'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], 'score': float(s)})
    return dets


def score(gt_path, gt, dets):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    G = COCO(str(gt_path))
    out = {}
    groups = {'all': [im['id'] for im in gt['images']],
              'QT': [im['id'] for im in gt['images'] if im.get('source') == 'FlickrLogos47'],
              'VN': [im['id'] for im in gt['images'] if im.get('source') != 'FlickrLogos47']}
    with contextlib.redirect_stdout(io.StringIO()):
        D = G.loadRes(dets) if dets else None
        for g, ids in groups.items():
            E = COCOeval(G, D, 'bbox'); E.params.imgIds = ids
            E.evaluate(); E.accumulate(); E.summarize()
            out[g] = {'AP': E.stats[0], 'AP50': E.stats[1], 'APs': E.stats[3]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='0')
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conds', default=','.join(CONDS))
    args = ap.parse_args()
    cache = HERE / '_cache'; cache.mkdir(exist_ok=True)
    sys.path.insert(0, str(cache))
    from ultralytics import YOLO
    import ultralytics
    gt_path = DATA / 'annotations/instances_val.json'
    gt = json.load(open(gt_path, encoding='utf8'))
    name2cid = {c['name']: c['id'] for c in gt['categories']}
    print(f'ultralytics {ultralytics.__version__} | val {len(gt["images"])} ảnh, {len(gt["annotations"])} hộp')
    res_path = HERE / 'ket_qua_lam_mo.json'
    res = json.load(open(res_path, encoding='utf8')) if res_path.exists() else {}
    conds = args.conds.split(',')
    for name, zp in CKPTS.items():
        pt = extract(name, zp, cache)
        sha = hashlib.sha256(pt.read_bytes()).hexdigest()[:12]
        model = YOLO(str(pt))
        for cond in conds:
            key = f'{name}|{cond}'
            if key in res:
                continue
            t = time.time()
            print(f'{name} | {cond}: chuẩn bị ảnh...', flush=True)
            d = make_images(cond, gt, cache)
            m = score(gt_path, gt, predict(model, d, gt, args, name2cid))
            res[key] = {'ckpt': name, 'sha12': sha, 'cond': cond, **m}
            if cond == 'sach':
                ref = saved_val_ap(zp)
                ok = ref is not None and abs(ref - m['all']['AP']) <= 0.005
                res[key]['AP_val_da_luu'] = ref
                print(f'  [kiểm tra] AP sạch {m["all"]["AP"]:.4f} vs đã lưu {ref} -> {"KHỚP" if ok else "LỆCH > 0,005, xem lại trước khi dùng số"}')
            json.dump(res, open(res_path, 'w', encoding='utf8'), indent=1, ensure_ascii=False)
            print(f'{name:12s} {cond:12s} AP {m["all"]["AP"]:.3f} AP50 {m["all"]["AP50"]:.3f} APs {m["all"]["APs"]:.3f} '
                  f'VN {m["VN"]["AP"]:.3f} QT {m["QT"]["AP"]:.3f}  ({time.time() - t:.0f}s)')
    # bảng tóm tắt
    L = ['| Điều kiện | Chỉ số | A0 s42 | A1 s42 | A0 s2026 | A1 s2026 | A1−A0 (TB 2 seed) |', '|' + '---|' * 7]
    for cond in conds:
        for g, k in [('all', 'AP'), ('all', 'AP50'), ('all', 'APs'), ('QT', 'AP'), ('VN', 'AP')]:
            v = {n: res.get(f'{n}|{cond}', {}).get(g, {}).get(k) for n in CKPTS}
            if None in v.values():
                continue
            dlt = ((v['A1_seed42'] - v['A0_seed42']) + (v['A1_seed2026'] - v['A0_seed2026'])) / 2
            L.append(f'| {cond} | {g} {k} | {v["A0_seed42"]:.3f} | {v["A1_seed42"]:.3f} | {v["A0_seed2026"]:.3f} | '
                     f'{v["A1_seed2026"]:.3f} | {dlt:+.3f} |')
    (HERE / 'ket_qua_lam_mo.md').write_text('\n'.join(L) + '\n', encoding='utf8')
    print('\n'.join(L))
    print(f'\nĐã lưu {res_path} và ket_qua_lam_mo.md. Xóa thư mục _cache sau khi xong nếu cần chỗ.')


if __name__ == '__main__':
    main()
