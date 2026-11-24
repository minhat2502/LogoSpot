"""Đối chiếu nhãn val/test VN sau rà soát (Label Studio) với nhãn v6 → nhật ký thay đổi + nhãn YOLO v6.1."""
import json, math, csv
from pathlib import Path
from collections import Counter, defaultdict
HERE=Path(__file__).resolve().parent; V6=HERE.parent/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
names={m['id']:m['name'] for m in json.load(open(V6/'class_mapping.json',encoding='utf8'))}; ids={v:k for k,v in names.items()}
man={m['key']:m for m in json.load(open(V6/'manifest.json',encoding='utf8'))}
def yolo_boxes(txt,W,H):
    out=[]
    for l in txt.split('\n'):
        if not l.strip(): continue
        c,x,y,w,h=l.split(); c=int(c); x,y,w,h=float(x)*W,float(y)*H,float(w)*W,float(h)*H
        out.append((names[c],x-w/2,y-h/2,x+w/2,y+h/2))
    return out
def iou(a,b):
    iw=max(0,min(a[3],b[3])-max(a[1],b[1])); ih=max(0,min(a[4],b[4])-max(a[2],b[2])); I=iw*ih
    return I/((a[3]-a[1])*(a[4]-a[2])+(b[3]-b[1])*(b[4]-b[2])-I+1e-9)
OUT=HERE/'labels_v6_1'; rows=[]; S=Counter(); per_cls=defaultdict(Counter); loi=[]; new_labels={}
for sp in ('val','test'):
    (OUT/sp).mkdir(parents=True,exist_ok=True)
    for t in json.load(open(HERE/f'RA_SOAT_{sp}_fix.json',encoding='utf8')):
        k=t['data']['key']; m=man[k]; W,H=m['width'],m['height']
        old=yolo_boxes((V6/m['label']).read_text(),W,H)
        anns=[a for a in t['annotations'] if not a.get('was_cancelled')]
        if not anns: loi.append((k,'không có annotation')); continue
        new=[]
        for r in anns[-1]['result']:
            if r.get('type')!='rectanglelabels': continue
            v=r['value']; lab=v['rectanglelabels'][0]
            if abs(v.get('rotation',0) or 0)>0.01: loi.append((k,f'khung xoay {lab}'))
            if lab not in ids or ids[lab]<32: loi.append((k,f'lớp lạ {lab}'))
            assert (r['original_width'],r['original_height'])==(W,H),(k,r['original_width'],W)
            x0,y0=max(0,v['x']*W/100),max(0,v['y']*H/100); x1,y1=min(W,(v['x']+v['width'])*W/100),min(H,(v['y']+v['height'])*H/100)
            if x1-x0<1 or y1-y0<1: loi.append((k,f'khung rỗng {lab}')); continue
            new.append((lab,x0,y0,x1,y1))
        # ghép cặp
        used=set(); ch=[]
        for o in old:
            best=(0,None)
            for j,n in enumerate(new):
                if j in used: continue
                u=iou(o,n)
                if u>best[0]: best=(u,j)
            if best[1] is not None and best[0]>=0.95 and new[best[1]][0]==o[0]: used.add(best[1]); S['giữ nguyên']+=1; continue
            if best[1] is not None and best[0]>=0.3:
                n=new[best[1]]; used.add(best[1])
                if n[0]!=o[0]: ch.append(('đổi lớp',o,n)); S['đổi lớp']+=1; per_cls[o[0]]['đổi lớp đi']+=1
                else: ch.append(('chỉnh khung',o,n)); S['chỉnh khung']+=1; per_cls[o[0]]['chỉnh khung']+=1
            else: ch.append(('xóa',o,None)); S['xóa']+=1; per_cls[o[0]]['xóa']+=1
        for j,n in enumerate(new):
            if j not in used: ch.append(('thêm',None,n)); S['thêm']+=1; per_cls[n[0]]['thêm']+=1
        S['ảnh']+=1; S['khung cũ']+=len(old); S['khung mới']+=len(new)
        if ch: S['ảnh có sửa']+=1
        for kind,o,n in ch:
            f=lambda b: '' if b is None else f'{b[0]} [{b[1]:.0f},{b[2]:.0f},{b[3]:.0f},{b[4]:.0f}]'
            rows.append([sp,k,kind,f(o),f(n),f'{iou(o,n):.2f}' if o and n else ''])
        lines=[f"{ids[n[0]]} {(n[1]+n[3])/2/W:.10f} {(n[2]+n[4])/2/H:.10f} {(n[3]-n[1])/W:.10f} {(n[4]-n[2])/H:.10f}" for n in new]
        (OUT/sp/Path(m['label']).name).write_text('\n'.join(lines)+('\n' if lines else ''))
        if not new: S['ảnh âm tính sau rà soát']+=1
with open(HERE/'NHAT_KY_THAY_DOI_v6_1.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['tap','anh','thay_doi','khung_v6 [x0,y0,x1,y1 px]','khung_v6_1','IoU']); w.writerows(rows)
print(dict(S)); print('LỖI', loi[:20], len(loi))
for sp in ('val','test'): print(sp, Counter((r[2]) for r in rows if r[0]==sp))
print({k:dict(v) for k,v in sorted(per_cls.items(), key=lambda kv:-sum(kv[1].values()))})
