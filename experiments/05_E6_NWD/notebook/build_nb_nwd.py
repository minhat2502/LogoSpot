"""Tạo LogoSpot_v6_yolo26s_1280_e6_nwd.ipynb từ notebook finetune (chạy trên máy người dùng)."""
import json, re, sys
from pathlib import Path
src_nb, mod_file, out_nb = map(Path, sys.argv[1:4])
nb = json.loads(src_nb.read_text(encoding='utf8')); cells = nb['cells']
def code(s): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.splitlines(True)}
def md(s): return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(True)}
def get(i): return ''.join(cells[i]['source'])
def put(i, s): cells[i]['source'] = s.splitlines(True)
def find(t): return next(i for i, c in enumerate(cells) if t in ''.join(c['source']))

put(0, """# LogoSpot v6 — E6: trộn NWD vào loss hộp của YOLO26s @1280

Nền: **E5_combo** (SGD lr0 0,01, scale 0,7; xác nhận 2 seed: 0,698 / 0,705). E6 chỉ đổi **hàm loss hộp**, giữ nguyên kiến trúc
(toàn bộ trọng số COCO được nạp như E5), assigner và mọi siêu tham số:

  loss_box = 0,5·(1 − CIoU) + 0,5·(1 − NWD),  NWD = exp(−W2/C),  C = 32 px  (Wang và cộng sự, arXiv 2110.13389)

Lý do: với logo vài điểm ảnh, IoU đổi rất mạnh khi lệch 1–2 px; NWD đổi trơn theo khoảng cách tâm/kích thước.
Lệch tâm 4 px: IoU = 0,33 (hộp 8 px), 0,60 (16 px), 0,96 (200 px); NWD = 0,88 với mọi kích thước.

**Quy tắc nhận (như E1–E5):** mAP@0.5:0.95 val ≥ E5 seed 42 + 0,005 (≥ 0,703) **và** nhóm VN không giảm (≥ 0,591).
Qua ngưỡng → chạy thêm `SEED = 2026` (so với E5 seed 2026 = 0,705). Không qua → ghi kết quả âm tính, giữ E5.

**Cách dùng:** giữ `NWD_ON = True`, chọn `SEED` → Add Input dataset v6 → GPU T4×2 → **Save Version (Save & Run All)** → tải `*_artifacts.zip`.
""")

cells[2:2] = [md("## 0. Cài loss NWD vào Ultralytics (để DDP 2 GPU dùng được)\n"),
              code('%%writefile /kaggle/working/logospot_nwd.py\n' + mod_file.read_text(encoding='utf8')),
              code("import sys\nsys.path.insert(0, '/kaggle/working')\nimport logospot_nwd as LN\nprint('Đã cài vào', LN.install())\nprint('IoU so với NWD khi lệch tâm 4 px:', LN.nwd_example())\n# Ultralytics phải được import SAU ô này. Nếu đã import trước đó: Restart Session rồi Run All.\n")]

i = find('MODEL_WEIGHT =')
s = get(i)
s, n = re.subn(r"(?m)^EXP = .*$", "EXP = 'E5_combo'    # E6 = E5 + loss NWD; siêu tham số giữ nguyên E5", s); assert n == 1
s += """
# ---- E6: loss NWD ----
NWD_ON = True       # False = đúng E5 (kiểm tra)
NWD_W, NWD_C = LN.NWD_W, LN.NWD_C   # 0,5 và 32 px — đăng ký trước, không dò
import os
os.environ.update(LOGOSPOT_NWD='1' if NWD_ON else '0', LOGOSPOT_NWD_W=str(NWD_W), LOGOSPOT_NWD_C=str(NWD_C))  # DDP con kế thừa
VARIANT = f'E6nwd_w{NWD_W}_C{int(NWD_C)}' if NWD_ON else 'E5ref'
print(VARIANT, {k: os.environ[k] for k in ('LOGOSPOT_NWD', 'LOGOSPOT_NWD_W', 'LOGOSPOT_NWD_C')})
"""
put(i, s)

i = find("assert ultralytics.__version__ == '8.4.174'")
put(i, get(i) + """
from ultralytics.utils.loss import BboxLoss
assert getattr(BboxLoss.forward, '_logospot_nwd', False), 'Chưa cài loss NWD: Restart Session rồi Run All (ô cài phải chạy trước khi import ultralytics)'
print('Loss NWD đã cài; đang', 'BẬT' if os.environ.get('LOGOSPOT_NWD') == '1' else 'TẮT')
""")

i = find("TAG = f'{TAG}_{EXP}'")
put(i, get(i).replace("TAG = f'{TAG}_{EXP}'", "TAG = f'{TAG}_{EXP}_{VARIANT}'"))
i = find("receipt = {'status': 'STARTED'")
put(i, get(i).replace("receipt = {'status': 'STARTED', 'exp': EXP,", "receipt = {'status': 'STARTED', 'exp': EXP, 'variant': VARIANT, 'nwd': {'on': NWD_ON, 'w': NWD_W, 'C_px': NWD_C, 'ref': 'arXiv 2110.13389'},"))
assert "'variant': VARIANT" in get(i)
i = find("row = {'exp': EXP,")
put(i, get(i).replace("row = {'exp': EXP,", "row = {'exp': EXP, 'variant': VARIANT,"))

for i, c in enumerate(cells):
    if c['cell_type'] == 'code':
        s = ''.join(c['source'])
        if s.startswith('%%writefile'): s = s.split('\n', 1)[1]
        compile('\n'.join(l for l in s.splitlines() if not l.lstrip().startswith(('%', '!'))), f'cell{i}', 'exec')
        c['outputs'] = []; c['execution_count'] = None
out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf8')
print('OK', out_nb, len(cells), 'ô')
