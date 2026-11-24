"""Independent checks for DATA_LOGOSPOT_52_20261102_v6_OFFLINE (reads files on disk, not build state)."""
import json,os,sys,hashlib,collections,csv
import numpy as np
from PIL import Image
ROOT=os.environ.get('LOGOSPOT_ROOT',os.path.expanduser('~/mnt/Đồ án'))
V5=ROOT+'/DATA_LOGOSPOT_52_20261030_v5_OFFLINE';OUT=ROOT+'/DATA_LOGOSPOT_52_20261102_v6_OFFLINE'
def rj(p): return json.load(open(p,encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()
man=rj(OUT+'/manifest.json');I={r['key']:r for r in rj(OUT+'/intermediate.json')};v5m={m['key']:m for m in rj(V5+'/manifest.json')}
excl={e['key'] for e in rj(OUT+'/excluded.json')}
err=collections.defaultdict(list);res={}
# 1 files present / orphan files
listed={m['image'] for m in man}|{m['label'] for m in man}
ondisk=set()
for d in ['images','labels']:
    for s in ['train','val','test']:
        for f in os.listdir(f'{OUT}/{d}/{s}'): ondisk.add(f'{d}/{s}/{f}')
res['orphan_files']=sorted(ondisk-listed)[:20];res['orphan_count']=len(ondisk-listed);res['missing_files']=sorted(listed-ondisk)[:20]
# 2 YOLO parse + bounds + counts + dims
coco={s:rj(f'{OUT}/annotations/instances_{s}.json') for s in ['train','val','test']}
cimg={};cann=collections.defaultdict(list)
for s,c in coco.items():
    for im in c['images']: cimg[(s,im['id'])]=im
    for a in c['annotations']: cann[(s,a['image_id'])].append(a)
maxerr=0;nbox=0;cls_ok=True;dimchk=0
for m in man:
    L=[l.split() for l in open(OUT+'/'+m['label'],encoding='utf8').read().splitlines() if l.strip()]
    W,H=int(m['width']),int(m['height'])
    if m['key'] in I and (I[m['key']].get('relabel') or I[m['key']].get('relabel_parent')) or dimchk<300:
        with Image.open(OUT+'/'+m['image']) as z:
            if z.size!=(W,H): err['dims'].append(m['key'])
        dimchk+=1
    if len(L)!=m['boxes']: err['yolo_count'].append(m['key'])
    ca=sorted(cann[(m['split'],m['image_id'])],key=lambda a:a['id'])
    if len(ca)!=len(L): err['coco_count'].append(m['key'])
    for l,a in zip(L,ca):
        c=int(l[0]);xc,yc,w,h=map(float,l[1:])
        if not (0<w<=1 and 0<h<=1 and 0<=xc-w/2+1e-9 and xc+w/2<=1+1e-9 and 0<=yc-h/2+1e-9 and yc+h/2<=1+1e-9): err['yolo_bounds'].append(m['key'])
        if c+1!=a['category_id'] or not 0<=c<52: cls_ok=False;err['class'].append(m['key'])
        bx=[(xc-w/2)*W,(yc-h/2)*H,w*W,h*H];maxerr=max(maxerr,max(abs(p-q) for p,q in zip(bx,a['bbox'])));nbox+=1
    if sha(OUT+'/'+m['label'])!=m['label_sha256']: err['label_sha'].append(m['key'])
res['boxes_checked']=nbox;res['max_yolo_coco_error_px']=maxerr;res['images_dims_checked']=dimchk
# 3 unaffected rows byte-identical to v5
changed=0;same=0
for m in man:
    k=m['key'];r=I[k]
    if r.get('relabel') or r.get('relabel_parent'): changed+=1;continue
    v=v5m[k]
    if m['label_sha256']!=v['label_sha256'] or sha(OUT+'/'+m['image'])!=v['export_sha256']: err['unaffected_changed'].append(k)
    else: same+=1
res['unaffected_identical_to_v5']=same;res['relabeled_or_child']=changed
# 4 augmentation children = parent transform
T={t['key']:t['transform'] for t in rj(OUT+'/augmentation_transforms.json')};aerr=0;nchild=0
for k,tr in T.items():
    c=I[k];p=I[c['parent_key']];nchild+=1
    if len(c['boxes'])!=len(p['boxes']): err['aug_count'].append(k);continue
    for a,b in zip(p['boxes'],c['boxes']):
        x,y,x2,y2=a['xyxy'];pred=[tr['sx']*x+tr['tx'],tr['sy']*y+tr['ty'],tr['sx']*x2+tr['tx'],tr['sy']*y2+tr['ty']]
        aerr=max(aerr,max(abs(u-v) for u,v in zip(pred,b['xyxy'])))
    if c['parent_key'] in excl: err['aug_parent_excluded'].append(k)
res['aug_children']=nchild;res['aug_max_error_px']=aerr
# 5 split / group leakage
g=collections.defaultdict(set)
for m in man: g[m['group_id']].add(m['split'])
res['groups_cross_split']=[k for k,v in g.items() if len(v)>1]
# 6 split preserved vs v5
res['split_changed']=[m['key'] for m in man if m['split']!=v5m[m['key']]['split']]
# 7 excluded not present
res['excluded_present']=[m['key'] for m in man if m['key'] in excl]
# 8 drops outside crop
res['dropped_outside_crop']=[(k,d['id']) for k,r in I.items() if r.get('relabel') for d in r['relabel']['dropped_boxes'] if d['reason']!='USER_APPROVED_DROP_TINY_OR_STRAY']
res['errors']={k:v[:20] for k,v in err.items()};res['error_counts']={k:len(v) for k,v in err.items()}
res['status']='PASS' if not err and not res['orphan_count'] and not res['missing_files'] and not res['groups_cross_split'] and not res['split_changed'] and not res['excluded_present'] and maxerr<1e-3 and aerr<1e-6 else 'FAIL'
print(json.dumps(res,ensure_ascii=False,indent=1))
if len(sys.argv)>1 and sys.argv[1]=='save': json.dump(res,open(OUT+'/validation_checks.json','w',encoding='utf8'),ensure_ascii=False,indent=2)
