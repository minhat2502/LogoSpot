"""Tạo bản v6.1: nhãn VN (train gốc + val/test) đã rà soát khít khung; nhãn ảnh tăng cường VN tính lại từ nhãn cha bằng (sx,sy,tx,ty) đã lưu.
Ảnh KHÔNG đổi. Kết quả: v6_1_overlay/ = các file khác v6 (labels đổi, manifest, annotations, summary, SHA256SUMS, CHANGELOG, DATASET_LOCK_V6_1.json).
Trên Kaggle: chép v6 → ghi đè overlay → được DATA_LOGOSPOT_52_20261109_v6_1_OFFLINE."""
import json, csv, hashlib, shutil, datetime
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent; V6=HERE.parent/'DATA_LOGOSPOT_52_20261102_v6_OFFLINE'; O=HERE/'v6_1_overlay_final'
VER='DATA_LOGOSPOT_52_20261109_v6_1_OFFLINE'
if O.exists(): raise SystemExit('xóa v6_1_overlay trước')
names={m['id']:m['name'] for m in json.load(open(V6/'class_mapping.json',encoding='utf8'))}; ids={v:k for k,v in names.items()}
man=json.load(open(V6/'manifest.json',encoding='utf8'))
LOAI_GOC={'vn20_p17_t3419'}   # người dùng xóa khi rà soát (09/11) → loại khỏi train cùng ảnh tăng cường con
LOAI={m['key'] for m in man if m['key'] in LOAI_GOC or m.get('parent_key') in LOAI_GOC}
removed_files=[f for m in man if m['key'] in LOAI for f in (m['image'],m['label'])]
man=[m for m in man if m['key'] not in LOAI]; M={m['key']:m for m in man}
sha=lambda b: hashlib.sha256(b).hexdigest()
def from_ls(t,m):
    W,H=m['width'],m['height']; out=[]
    for r in t['annotations'][-1]['result']:
        if r.get('type')!='rectanglelabels': continue
        v=r['value']; lab=v['rectanglelabels'][0]; assert abs(v.get('rotation',0) or 0)<0.01 and ids[lab]>=32
        x0,y0=max(0,v['x']*W/100),max(0,v['y']*H/100); x1,y1=min(W,(v['x']+v['width'])*W/100),min(H,(v['y']+v['height'])*H/100)
        if x1-x0<1 or y1-y0<1: continue
        out.append((ids[lab],(x0+x1)/2/W,(y0+y1)/2/H,(x1-x0)/W,(y1-y0)/H))
    return out
fmt=lambda bx: ''.join(f'{c} {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n' for c,x,y,w,h in bx)
new={}  # key -> list boxes (normalized)
src=[f'RA_SOAT_{s}_fix.json' for s in ('val','test')]+[f'train_fix_{p}_final.json' for p in (1,2,3,4)]
for f in src:
    for t in json.load(open(HERE/f,encoding='utf8')): new[t['data']['key']]=from_ls(t,M[t['data']['key']])
vn_orig=[m for m in man if m['source']=='VN20' and not m.get('augmentation')]
thieu=[m['key'] for m in vn_orig if m['key'] not in new]
print('ảnh VN gốc không có trong bản rà soát (giữ nhãn v6):',thieu)
# ảnh tăng cường VN
TL=[t for t in json.load(open(V6/'augmentation_transforms.json',encoding='utf8')) if t['key'] not in LOAI]; T={t['key']:t for t in TL}
for m in man:
    if not m.get('augmentation') or m['source']!='VN20': continue
    t=T[m['key']]; p=M[t['parent_key']]; tr=t['transform']; sx,sy,tx,ty=tr['sx'],tr['sy'],tr['tx'],tr['ty']
    if p['key'] not in new: continue
    W,H=p['width'],p['height']; assert (m['width'],m['height'])==(W,H)
    bx=[]
    for c,x,y,w,h in new[p['key']]:
        X,Y,Wd,Hd=x*W*sx+tx,y*H*sy+ty,w*W*sx,h*H*sy
        assert X-Wd/2>=-0.5 and Y-Hd/2>=-0.5 and X+Wd/2<=W+0.5 and Y+Hd/2<=H+0.5, (m['key'])
        bx.append((c,X/W,Y/H,Wd/W,Hd/H))
    new[m['key']]=bx
# ghi nhãn đổi + cập nhật manifest
O.mkdir(); changed=[]; S=Counter()
for m in man:
    if m['key'] not in new: continue
    txt=fmt(new[m['key']]); b=txt.encode()
    if (V6/m['label']).read_bytes()==b: continue
    p=O/m['label']; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
    S[(m['split'],'aug' if m.get('augmentation') else 'gốc')]+=1
    m['label_sha256']=sha(b); m['boxes']=len(new[m['key']]); m['class_ids']=sorted({c for c,*_ in new[m['key']]}); m['negative']=len(new[m['key']])==0
    m['annotation_stage']=m['annotation_stage']+'+REVIEW_V6_1'; changed.append(m['key'])
print('file nhãn đổi:',dict(S))
(O/'manifest.json').write_text(json.dumps(man,ensure_ascii=False,indent=1),encoding='utf8')
cols=open(V6/'manifest.csv',encoding='utf-8-sig').readline().strip().split(',')
with open(O/'manifest.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader()
    for m in man: w.writerow({k:(json.dumps(m[k]) if isinstance(m.get(k),list) else m.get(k)) for k in cols})
O.joinpath('augmentation_transforms.json').write_text(json.dumps(TL,ensure_ascii=False,indent=2),encoding='utf8')
G=json.load(open(V6/'groups.json',encoding='utf8')); G2=[]
for g in G:
    g=dict(g); g['members']=[k for k in g['members'] if k not in LOAI]
    if g['members']: G2.append(g)
O.joinpath('groups.json').write_text(json.dumps(G2,ensure_ascii=False,indent=2),encoding='utf8')
X=json.load(open(V6/'excluded.json',encoding='utf8'))
item={'key':sorted(LOAI),'reason':'USER_DELETED_IN_REVIEW_V6_1','note':'người dùng xóa ảnh khi rà soát nhãn train (09/11/2026); loại cả ảnh tăng cường con'}
if isinstance(X,list): X.append(item)
elif isinstance(X,dict): X.setdefault('review_v6_1',[]).append(item)
O.joinpath('excluded.json').write_text(json.dumps(X,ensure_ascii=False,indent=2),encoding='utf8')
O.joinpath('REMOVED_FILES.txt').write_text('\n'.join(removed_files)+'\n',encoding='utf8')
# COCO
(O/'annotations').mkdir()
counts={}
for sp in ('train','val','test'):
    g=json.load(open(V6/f'annotations/instances_{sp}.json',encoding='utf8')); g['info']['version']=VER; g['info']['base_version']='DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
    keys={m['image_id']:m for m in man if m['split']==sp}
    g['images']=[i for i in g['images'] if i['id'] in keys]; g['annotations']=[a for a in g['annotations'] if a['image_id'] in keys]
    redo={iid for iid,m in keys.items() if m['key'] in new}
    anns=[a for a in g['annotations'] if a['image_id'] not in redo]; nid=200000+{'train':0,'val':50000,'test':100000}[sp]
    for iid in sorted(redo):
        m=keys[iid]; W,H=m['width'],m['height']
        for c,x,y,w,h in new[m['key']]:
            nid+=1; anns.append({'id':nid,'image_id':iid,'category_id':c+1,'bbox':[(x-w/2)*W,(y-h/2)*H,w*W,h*H],'area':w*W*h*H,'iscrowd':0})
    g['annotations']=sorted(anns,key=lambda a:(a['image_id'],a['id'])); counts[sp]=len(anns)
    (O/f'annotations/instances_{sp}.json').write_text(json.dumps(g,ensure_ascii=False),encoding='utf8')
# summary
s=json.load(open(V6/'summary.json',encoding='utf8')); s['version']=VER; s['base_version']='DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
for sp in counts: s['splits'][sp]['boxes']=counts[sp]; s['splits'][sp]['images']=sum(m['split']==sp for m in man); s['splits'][sp]['offline_images']=sum(m['split']==sp and bool(m.get('augmentation')) for m in man)
s['images']=len(man); s['original_images']=sum(not m.get('augmentation') for m in man); s['offline_images']=sum(bool(m.get('augmentation')) for m in man); s['groups']=len(G2)
s['boxes']=sum(counts.values()); s['negative_images']=sum(m['negative'] for m in man)
s['review_v6_1']={'date':'2026-11-09','scope':'toàn bộ nhãn VN20 (train gốc, val, test) rà soát trên Label Studio theo tiêu chí cố định, không dùng dự đoán mô hình; nhãn ảnh tăng cường VN tính lại từ nhãn cha',
  'changed_label_files':len(changed),'unchanged_kept_v6':thieu,'removed':sorted(LOAI),'log':'RA_SOAT_V6_1/NHAT_KY_THAY_DOI_*.csv'}
(O/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf8')
(O/'CHANGELOG.md').write_text((V6/'CHANGELOG.md').read_text(encoding='utf8')+f"\n\n## {VER} ({datetime.date.today()})\n- Rà soát toàn bộ nhãn VN20 (1.147 ảnh train gốc, 244 val, 245 test): kéo khung khít logo (khung cũ từ khung xoay đổi sang khung thẳng thường rộng), thêm logo bị sót, tách khung gộp (vd mbbank), xóa khung không nhận ra thương hiệu.\n- Nhãn ảnh tăng cường VN tính lại từ nhãn cha (sx, sy, tx, ty đã lưu). Ảnh không đổi. Bộ chia không đổi.\n- Thay đổi thực chất (đối chiếu từng khung với v6): train gốc chỉnh 1.841 khung, thêm 296, xóa 54, đổi lớp 2; val/test chỉnh 706, thêm 128, xóa 17 (nhật ký: NHAT_KY_THAY_DOI_v6_1.csv). Các file nhãn khác chỉ khác do làm tròn số.\n- Loại khỏi train (người dùng xóa khi rà soát): {sorted(LOAI)}.\n",encoding='utf8')
# SHA256SUMS
lines=[]; 
for l in (V6/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
    if not l.strip(): continue
    d,f=l.split(maxsplit=1); f2=f.lstrip('*')
    if f2 in removed_files: continue
    if (O/f2).exists(): d=sha((O/f2).read_bytes())
    lines.append(f'{d}  {f2}')
(O/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
# khóa cho notebook
lock=json.load(open(V6/'DATASET_LOCK_V6.json',encoding='utf8')) if (V6/'DATASET_LOCK_V6.json').exists() else {}
H={f:sha(((O/f) if (O/f).exists() else (V6/f)).read_bytes()) for f in ('manifest.json','groups.json','class_mapping.json','augmentation_config.json','augmentation_transforms.json','SHA256SUMS.txt')}
dig={sp: sha(json.dumps(sorted([m['key'],m['export_sha256'],m['label_sha256']] for m in man if m['split']==sp),separators=(',',':'),ensure_ascii=False).encode('utf8')) for sp in ('train','val','test')}
L={'protocol':'LogoSpot_protocol_v2','dataset_version':VER,'supersedes':'DATA_LOGOSPOT_52_20261102_v6_OFFLINE','train_files':sum(m['split']=='train' for m in man),'offline_files':sum(bool(m.get('augmentation')) for m in man),
   'val_files':sum(m['split']=='val' for m in man),'test_files':sum(m['split']=='test' for m in man),'classes':52,'hashes':H,'split_content_digests':dig,
   'digest_convention':'SHA256 of UTF-8 compact JSON sorted tuples [key,image_sha256,label_sha256]','note':'v6 + rà soát nhãn VN (v6.1); ảnh và bộ chia giữ nguyên v6'}
(O/'DATASET_LOCK_V6_1.json').write_text(json.dumps(L,ensure_ascii=False,indent=2),encoding='utf8')
print('boxes theo split',counts,'| âm tính',s['negative_images']); print(json.dumps(L,ensure_ascii=False)[:600])
