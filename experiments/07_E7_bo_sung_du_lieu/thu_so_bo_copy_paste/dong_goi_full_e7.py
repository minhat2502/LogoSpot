"""Gộp v6 (giữ nguyên từng file, để notebook kiểm hash v6 vẫn qua) + dữ liệu bổ sung E7 (thư mục con bo_sung_E7/) thành MỘT zip để tải Kaggle."""
import zipfile, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
V6 = ROOT/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'; BS = ROOT/'DATA_LOGOSPOT_E7_BOSUNG_20261108'
NAME = 'DATA_LOGOSPOT_52_20261108_E7'; OUT = ROOT/'training/logospot_v6/E7_chinh_thuc'/(NAME + '.zip')
tmp = OUT.with_suffix('.zip.part')
readme = f"""# {NAME}
Bộ dữ liệu train E7 = **v6 nguyên vẹn** (DATA_LOGOSPOT_52_20261102_v6_OFFLINE: train 3.961 / val 580 / test 580, 52 lớp)
+ **bo_sung_E7/**: 493 ảnh chỉ thêm vào TRAIN (114 ảnh copy-paste thủ công + 379 ảnh thật nhóm thu thêm; 2.265 khung).
Val/test giữ nguyên v6. Danh sách và sha256 từng file bổ sung: bo_sung_E7/E7_MANIFEST.json.
Notebook E7 nối bo_sung_E7 vào train khi chạy → train = 3.961 + 493 = 4.454 ảnh.
"""
import time, sys
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9   # chạy theo lượt (giây), chạy lại để làm tiếp
files = [(p, f'{NAME}/{p.relative_to(V6).as_posix()}') for p in sorted(V6.rglob('*')) if p.is_file()] + \
        [(p, f'{NAME}/bo_sung_E7/{p.relative_to(BS).as_posix()}') for p in sorted(BS.rglob('*')) if p.is_file()]
t0 = time.time()
with zipfile.ZipFile(tmp, 'a' if tmp.exists() else 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
    have = set(z.namelist())
    for p, arc in files:
        if arc in have: continue
        z.write(p, arc)
        if time.time() - t0 > BUDGET: break
    done = len(set(z.namelist()) & {a for _, a in files})
    if done == len(files) and f'{NAME}/README_E7.md' not in z.namelist(): z.writestr(f'{NAME}/README_E7.md', readme)
if done < len(files): sys.exit(f'CHƯA XONG {done}/{len(files)} file — chạy lại để làm tiếp')
tmp.rename(OUT)
with zipfile.ZipFile(OUT) as z: n = len(z.namelist()); bad = z.testzip() if False else None
print('XONG', OUT.name, OUT.stat().st_size // 2**20, 'MB', n, 'file')
