"""Cập nhật dữ liệu bổ sung E7 cho v6.1: ảnh copy-paste KQ1 có nền là ảnh train v6 → thay các khung có sẵn bằng nhãn v6.1 của ảnh nền (giữ nguyên khung dán).
Ghi vào v6_1_overlay/bo_sung_E7/ (labels đổi + E7_MANIFEST.json mới)."""
import json, hashlib
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
BS=ROOT/'DATA_LOGOSPOT_E7_BOSUNG_20261108'; V6=ROOT/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'; OV=HERE/'v6_1_overlay_final'; OB=OV/'bo_sung_E7'
sha=lambda b: hashlib.sha256(b).hexdigest()
E=json.load(open(BS/'E7_MANIFEST.json',encoding='utf8'))
man={Path(m['image']).name:m for m in json.load(open(OV/'manifest.json',encoding='utf8'))}
names={m['id']:m['name'] for m in json.load(open(V6/'class_mapping.json',encoding='utf8'))}
def box(l):
    c,x,y,w,h=l.split(); x,y,w,h=map(float,(x,y,w,h)); return int(c),x-w/2,y-h/2,x+w/2,y+h/2
def iou(a,b):
    iw=max(0,min(a[3],b[3])-max(a[1],b[1])); ih=max(0,min(a[4],b[4])-max(a[2],b[2])); return iw*ih
(OB/'labels').mkdir(parents=True,exist_ok=True); S=Counter(); overlap=[]
for it in E['items']:
    if it['type']!='copy_paste_KQ1': continue
    bg=man[it['background']]; L=[l for l in (BS/it['label']).read_text().split('\n') if l]
    pasted=L[it['n_existing']:]; assert len(pasted)==len(it['pasted'])
    src=(OV/bg['label']) if (OV/bg['label']).exists() else (V6/bg['label'])
    exist=[l for l in src.read_text().split('\n') if l]
    for p in pasted:
        for e in exist:
            if iou(box(p),box(e))>0: overlap.append((it['image'],p.split()[0],e.split()[0]))
    txt=('\n'.join(exist+pasted)+'\n').encode()
    if txt!=(BS/it['label']).read_bytes():
        (OB/it['label']).parent.mkdir(parents=True,exist_ok=True); (OB/it['label']).write_bytes(txt); S['nhãn KQ1 đổi']+=1
    it['n_existing']=len(exist); it['n_boxes']=len(exist)+len(pasted); it['label_sha256']=sha(txt)
E['base']='DATA_LOGOSPOT_52_20261109_v6_1_OFFLINE'; E['dataset']='DATA_LOGOSPOT_E7_BOSUNG_20261109_v6_1'
bt=Counter(); bc=Counter()
for it in E['items']:
    bt[it['type']]+=it['n_boxes']
    p=(OB/it['label']) if (OB/it['label']).exists() else (BS/it['label'])
    for l in p.read_text().split('\n'):
        if l: bc[names[int(l.split()[0])]]+=1
E['boxes_per_type']=dict(bt); E['boxes_per_class']=dict(bc.most_common())
E['note_v6_1']='Khung có sẵn trong ảnh copy-paste KQ1 lấy theo nhãn v6.1 của ảnh nền; khung dán giữ nguyên.'
(OB/'E7_MANIFEST.json').write_text(json.dumps(E,ensure_ascii=False,indent=1),encoding='utf8')
print(dict(S),'| khung dán chạm khung có sẵn (mới):',len(overlap),overlap[:5]); print('khung theo loại',dict(bt))
print('E7_MANIFEST sha256',sha((OB/'E7_MANIFEST.json').read_bytes()))
