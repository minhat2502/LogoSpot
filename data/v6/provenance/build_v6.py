"""Build DATA_LOGOSPOT_52_20261102_v6_OFFLINE from v5 + VN20 symbol/text relabel (3 annotators, 02/11/2026).
Usage: python build_v6.py copy   (resumable image/label copy)
       python build_v6.py build  (labels, COCO, manifests, reports)"""
import json,csv,os,sys,math,hashlib,shutil,copy,collections,platform,sqlite3
import numpy as np
from PIL import Image
ROOT=os.environ.get('LOGOSPOT_ROOT',os.path.expanduser('~/mnt/Đồ án'))
V5=ROOT+'/DATA_LOGOSPOT_52_20261030_v5_OFFLINE';NAME='DATA_LOGOSPOT_52_20261102_v6_OFFLINE';OUT=ROOT+'/'+NAME
PKG=ROOT+'/VN20_CHIA_3_NGUOI_20261101';V3=ROOT+'/crawler/BO_ANH_GAN_NHAN_VN20_20261020/LOGOSPOT_VN20_YOLO_COCO_20261030_FINAL_v3'
SOURCES={'01':('db',PKG+'/NGUOI_01/label_studio_data/label_studio.sqlite3'),
         '02':('db',PKG+'/NGUOI_02/label_studio_data/label_studio.sqlite3'),
         '03':('json',ROOT+'/NGUOI03_KET_QUA_20261102/NGUOI_03_ket_qua.json')}
# Quyết định người dùng xác nhận ngày 02/11/2026
DROP_BOXES={'vn20_p13_t2380':['9vCovUzCpn'],
 'vn20_p13_t2542':['rFLYQgoX0l','cCUaoZJo2N','G5Qx2HfjDf','TgcD4ywn9F','_KKxwHbqtb','nC_Ku-sg3W'],
 'vn20_p17_t3361':['oMvVhZ78XW','lbw-gG-KbJ','miAmeIR6PP','J77Vi8d_78']}
NEW_CROPS={'vn20_p18_t3715':[0,90,994,920],'vn20_p18_t3856':[0,133,1992,1165],'vn20_p13_t2342':[0,0,633,300]}  # xyxy pixel trên ảnh gốc Label Studio

def rj(p): return json.load(open(p,encoding='utf8'))
def wj(p,x):
    os.makedirs(os.path.dirname(p),exist_ok=True);json.dump(x,open(p,'w',encoding='utf8'),ensure_ascii=False,indent=2)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()
def latest(anns):
    act=[a for a in anns if not a.get('was_cancelled')]
    return max(act,key=lambda a:(str(a.get('updated_at')).replace('T',' ').rstrip('Z'),a.get('id') or 0)) if act else None
def load_source(kind,f):
    out={}
    if kind=='json':
        for t in rj(f): out[t['data']['source_v5_key']]={'task_id':t['id'],'ann':latest(t['annotations']),'file':f}
    else:
        c=sqlite3.connect(f'file:{f}?mode=ro',uri=True);anns=collections.defaultdict(list)
        for tid,res,canc,upd,aid in c.execute('select task_id,result,was_cancelled,updated_at,id from task_completion'):
            anns[tid].append({'result':json.loads(res),'was_cancelled':bool(canc),'updated_at':upd,'id':aid})
        for tid,data in c.execute('select id,data from task'):
            d=json.loads(data);out[d['source_v5_key']]={'task_id':tid,'ann':latest(anns[tid]),'file':f}
    return out

V5ROWS=rj(V5+'/intermediate.json');V5M={m['key']:m for m in rj(V5+'/manifest.json')}
PKGKEYS={}
for p in ['01','02','03']:
    for r in csv.DictReader(open(f'{PKG}/NGUOI_{p}/manifest.csv',encoding='utf-8-sig')): PKGKEYS[r['key']]=(p,r)
PARENT={r['key']:r.get('parent_key') for r in V5ROWS}
def affected(key): return key in PKGKEYS or PARENT.get(key) in PKGKEYS

if sys.argv[1]=='copy':
    os.makedirs(OUT,exist_ok=True);n=0;skip=0
    for m in V5M.values():
        if m['key'] in NEW_CROPS: continue
        for fld in ['image']+([] if affected(m['key']) else ['label']):
            s=V5+'/'+m[fld];d=OUT+'/'+m[fld]
            if os.path.exists(d) and os.path.getsize(d)==os.path.getsize(s): skip+=1;continue
            os.makedirs(os.path.dirname(d),exist_ok=True);shutil.copy2(s,d);n+=1
    print('copied',n,'skipped',skip);sys.exit()

# ---------------- build ----------------
mapping=rj(V5+'/class_mapping.json');NAME2ID={m['name']:m['id'] for m in mapping}
vnmap=rj(V3+'/class_mapping.json');VN2SRC={}
for i,e in enumerate(vnmap if isinstance(vnmap,list) else vnmap.get('classes',[])):
    if isinstance(e,dict) and 'name' in e: VN2SRC[e['name']]=e.get('id',i)
crop_log={'vn20_'+c['key']:c for c in rj(V3+'/crop_log.json')}
src={p:load_source(*v) for p,v in SOURCES.items()}
lineage=[];excluded=[]
rows={r['key']:copy.deepcopy(r) for r in V5ROWS}
newbox={}
for key,(p,mrow) in sorted(PKGKEYS.items()):
    s=src[p].get(key)
    if s is None:
        excluded.append({'key':key,'annotator':'Người '+p,'reason':'USER_DELETED_DUPLICATE','note':'Người dùng xác nhận ảnh trùng (02/11); pHash không phát hiện trùng pixel trong VN20'});continue
    if s['ann'] is None:
        excluded.append({'key':key,'annotator':'Người '+p,'reason':'PENDING_UNLABELED','note':'Task còn trong Label Studio nhưng chưa có annotation; tạm loại, bổ sung ở bản sau'});continue
    r=rows[key];boxes=[];dropped=[]
    base=crop_log.get(key);bx0,by0=(base['crop_xyxy'][0],base['crop_xyxy'][1]) if base else (0,0)
    if key in NEW_CROPS: cx0,cy0,cx1,cy1=NEW_CROPS[key]
    else: cx0,cy0=bx0,by0;cx1,cy1=cx0+int(V5M[key]['width']),cy0+int(V5M[key]['height'])
    for res in s['ann']['result']:
        if res.get('type')!='rectanglelabels': continue
        if res['id'] in DROP_BOXES.get(key,[]):
            dropped.append({'id':res['id'],'reason':'USER_APPROVED_DROP_TINY_OR_STRAY'});continue
        v=res['value'];ow,oh=res['original_width'],res['original_height']
        x=v['x']/100*ow;y=v['y']/100*oh;w=v['width']/100*ow;h=v['height']/100*oh;th=math.radians(v.get('rotation') or 0)
        corners=[[x+dx*math.cos(th)-dy*math.sin(th),y+dx*math.sin(th)+dy*math.cos(th)] for dx,dy in [(0,0),(w,0),(w,h),(0,h)]]
        xs=[c[0] for c in corners];ys=[c[1] for c in corners];a=[min(xs),min(ys),max(xs),max(ys)];area0=(a[2]-a[0])*(a[3]-a[1])
        q=[max(a[0],0,cx0),max(a[1],0,cy0),min(a[2],ow,cx1),min(a[3],oh,cy1)]
        if q[2]<=q[0] or q[3]<=q[1] or (q[2]-q[0])*(q[3]-q[1])<0.5*area0:
            dropped.append({'id':res['id'],'reason':'OUTSIDE_CROP_OR_MOSTLY_CUT','aabb':a});continue
        lab=v['rectanglelabels'][0]
        boxes.append({'source_result_id':res['id'],'class_id':NAME2ID[lab],'class_name':lab,'xyxy':[q[0]-cx0,q[1]-cy0,q[2]-cx0,q[3]-cy0],
            'source_corners':corners,'source_rotation':v.get('rotation') or 0,'clipped_to_image':q!=a,'crop_offset':[cx0,cy0],
            'source_result':res,'source_class_name':lab,**({'source_class_id':VN2SRC[lab]} if lab in VN2SRC else {})})
    old=len(r['boxes']);r['boxes']=boxes;r['negative']=not boxes;r['annotation_stage']='RELABEL_SYMBOL_TEXT_20261102'
    r['relabel']={'annotator':'Người '+p,'task_id':s['task_id'],'annotation_id':s['ann'].get('id'),'updated_at':str(s['ann'].get('updated_at')),
                  'source':os.path.relpath(s['file'],ROOT),'dropped_boxes':dropped,
                  'crop_xyxy_original':[cx0,cy0,cx1,cy1] if (base or key in NEW_CROPS) else None,'new_crop':key in NEW_CROPS}
    newbox[key]=boxes
    lineage.append({'key':key,'split':r['split'],'annotator':'Người '+p,'task_id':s['task_id'],'boxes_v5':old,'boxes_v6':len(boxes),'dropped':len(dropped),
                    'crop':'NEW' if key in NEW_CROPS else ('V5_CROP_REAPPLIED' if base else 'NONE')})
    if key in NEW_CROPS:
        im=Image.open(V5+'/'+V5M[key]['image']);ox,oy=cx0-bx0,cy0-by0
        assert ox>=0 and oy>=0 and ox+(cx1-cx0)<=im.size[0] and oy+(cy1-cy0)<=im.size[1]
        im=im.crop((ox,oy,ox+cx1-cx0,oy+cy1-cy0));d=OUT+'/'+V5M[key]['image'];os.makedirs(os.path.dirname(d),exist_ok=True)
        if d.lower().endswith(('.jpg','.jpeg')): im.convert('RGB').save(d,quality=95,subsampling=0)
        else: im.save(d)
        r['width'],r['height']=im.size;r['export_sha256']=sha(d)
        with Image.open(d) as z: r['pixel_sha256']=hashlib.sha256(z.convert('RGB').tobytes()+str(z.size).encode()).hexdigest()

exk={e['key'] for e in excluded}
T={t['key']:t for t in rj(V5+'/augmentation_transforms.json')}
for k,r in list(rows.items()):
    pk=r.get('parent_key')
    if not pk or pk not in PKGKEYS: continue
    if pk in exk:
        excluded.append({'key':k,'annotator':'','reason':'PARENT_EXCLUDED','note':'Ảnh tăng cường của ảnh cha bị loại'});continue
    assert pk not in NEW_CROPS
    tr=T[k]['transform'];bs=[]
    for b in newbox[pk]:
        nb=copy.deepcopy(b);x,y,x2,y2=b['xyxy'];nb['xyxy']=[tr['sx']*x+tr['tx'],tr['sy']*y+tr['ty'],tr['sx']*x2+tr['tx'],tr['sy']*y2+tr['ty']];bs.append(nb)
    if not bs:
        excluded.append({'key':k,'annotator':'','reason':'PARENT_NOW_NEGATIVE','note':'Không giữ ảnh âm tổng hợp'});continue
    r['boxes']=bs;r['negative']=False;r['relabel_parent']=pk
    lineage.append({'key':k,'split':r['split'],'annotator':'(augmentation)','task_id':'','boxes_v5':int(V5M[k]['boxes']),'boxes_v6':len(bs),'dropped':0,'crop':'TRANSFORM_FROM_PARENT'})

exk={e['key'] for e in excluded}
final=[rows[r['key']] for r in V5ROWS if r['key'] not in exk]
names=['train','val','test']
coco={s:{'info':{'version':NAME,'seed':42,'base_version':'DATA_LOGOSPOT_52_20261030_v5_OFFLINE'},'licenses':[],'images':[],'annotations':[],
         'categories':[{'id':m['id']+1,'name':m['name'],'supercategory':'brand'} for m in mapping]} for s in names}
man=[];annid=0
for r in final:
    s=r['split'];m=V5M[r['key']];lab=OUT+'/'+m['label'];W,H=int(r['width']),int(r['height'])
    if r['key'] in PKGKEYS or r.get('relabel_parent'):
        lines=[]
        for b in r['boxes']:
            x,y,x2,y2=b['xyxy'];assert 0<=x<x2<=W+1e-6 and 0<=y<y2<=H+1e-6,(r['key'],b['xyxy'],W,H)
            lines.append(f'{b["class_id"]} {(x+x2)/2/W:.10f} {(y+y2)/2/H:.10f} {(x2-x)/W:.10f} {(y2-y)/H:.10f}')
        os.makedirs(os.path.dirname(lab),exist_ok=True);open(lab,'w',encoding='utf8').write('\n'.join(lines)+('\n' if lines else ''))
    for b in r['boxes']:
        x,y,x2,y2=b['xyxy'];annid+=1
        coco[s]['annotations'].append({'id':annid,'image_id':r['image_id'],'category_id':b['class_id']+1,'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),'iscrowd':0,
            **({'attributes':{k:b[k] for k in ['source_class_id','source_class_name','source_line','difficult','truncated','mask']}} if r['source']=='FlickrLogos47' else {})})
    coco[s]['images'].append({'id':r['image_id'],'file_name':os.path.basename(m['image']),'width':W,'height':H,'group_id':r['group_id'],'source':r['source'],'augmentation':bool(r.get('augmentation'))})
    man.append({k:r.get(k) for k in ['key','source','source_image_id','source_path','source_sha256','width','height','pixel_sha256','export_sha256','group_id','split','annotation_stage','source_project_id','source_task_id']}
               |{'image_id':r['image_id'],'image':m['image'],'label':m['label'],'label_sha256':sha(lab),'boxes':len(r['boxes']),'negative':not r['boxes'],
                 'class_ids':sorted({b['class_id'] for b in r['boxes']}),'seed':42,'augmentation':bool(r.get('augmentation')),'parent_key':r.get('parent_key')})
for s in names: wj(f'{OUT}/annotations/instances_{s}.json',coco[s])
wj(OUT+'/intermediate.json',final);wj(OUT+'/manifest.json',man);wj(OUT+'/excluded.json',excluded)
groups=rj(V5+'/groups.json');keep={r['key'] for r in final};g2=[]
for g in groups:
    g=dict(g);g['members']=[k for k in g['members'] if k in keep]
    if g['members']: g2.append(g)
wj(OUT+'/groups.json',g2)
wj(OUT+'/augmentation_transforms.json',[t for t in rj(V5+'/augmentation_transforms.json') if t['key'] in keep])
wj(OUT+'/augmentation_plan.json',[t for t in rj(V5+'/augmentation_plan.json') if t['parent_key'] in keep])
cfg=rj(V5+'/augmentation_config.json')
cfg['v6_note']='v6 không lập lại kế hoạch cân bằng; giữ biến thể v5, tính lại nhãn con từ nhãn cha mới bằng đúng (sx,sy,tx,ty) đã lưu; bỏ con của ảnh cha bị loại.'
wj(OUT+'/augmentation_config.json',cfg)
for n in ['class_mapping.json','classes.txt','configure_dataset.py','source_class_mapping.json']: shutil.copy2(V5+'/'+n,OUT+'/'+n)
open(OUT+'/data.yaml','w',encoding='utf8').write('path: '+json.dumps(OUT.replace('\\','/'),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 52\nnames:\n'+''.join(f'  {m["id"]}: {m["name"]}\n' for m in mapping))
v5stats={x['class_id']:x for x in rj(V5+'/class_statistics.json')};stats=[]
for m in mapping:
    c=m['id'];e={'class_id':c,'name':m['name'],'source':m['source']}
    for s in names:
        rr=[r for r in final if r['split']==s];e[s+'_images']=sum(any(b['class_id']==c for b in r['boxes']) for r in rr);e[s+'_boxes']=sum(b['class_id']==c for r in rr for b in r['boxes'])
    for s in names: e[s+'_boxes_v5']=v5stats[c][s+'_boxes']
    stats.append(e)
def wcsv(n,v):
    with open(f'{OUT}/{n}.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows({k:json.dumps(x,ensure_ascii=False) if isinstance(x,(list,dict)) else x for k,x in row.items()} for row in v)
wj(OUT+'/class_statistics.json',stats);wcsv('class_statistics',stats);wcsv('manifest',man);wj(OUT+'/lineage_vn20_relabel.json',lineage);wcsv('lineage_vn20_relabel',lineage)
summ={'version':NAME,'base_version':'DATA_LOGOSPOT_52_20261030_v5_OFFLINE','seed':42,'classes':52,'images':len(final),'boxes':annid,
 'original_images':sum(not r.get('augmentation') for r in final),'offline_images':sum(bool(r.get('augmentation')) for r in final),
 'negative_images':sum(not r['boxes'] for r in final),'groups':len(g2),
 'splits':{s:{'images':len(coco[s]['images']),'boxes':len(coco[s]['annotations']),'offline_images':sum(r['split']==s and bool(r.get('augmentation')) for r in final)} for s in names},
 'vn20_relabel':{'package_images':len(PKGKEYS),'relabeled_images':len(newbox),'excluded':dict(collections.Counter(e['reason'] for e in excluded)),
   'boxes_v5_on_relabeled':sum(int(V5M[k]['boxes']) for k in newbox),'boxes_v6_on_relabeled':sum(len(b) for b in newbox.values()),
   'new_crops':NEW_CROPS,'dropped_box_ids':DROP_BOXES},
 'box_policy':'10 thương hiệu VN trong gói sửa (agribank, bidv, mbbank, sabeco, techcombank, vietcombank, vietinbank, vinfast, vnpt, vpbank): symbol và wordmark tách rời là hai box cùng class. VCBR tính vào vietcombank; Bia Sài Gòn tính vào sabeco. FlickrLogos giữ hộp thành phần như v5.',
 'limitations':['10 thương hiệu VN còn lại (acb, fpt, mobifone, viettel, bitis, canifa, vinamilk, thtruemilk, yody, owen) chưa qua lượt tách symbol/text','Ảnh tăng cường không phải cảnh độc lập; kế hoạch cân bằng v5 không lập lại','Kiểm tra trực quan là lấy mẫu, không phải toàn bộ']}
wj(OUT+'/summary.json',summ);wj(OUT+'/build_environment.json',{'python':platform.python_version(),'numpy':np.__version__,'pillow':Image.__version__})
os.makedirs(OUT+'/provenance/v5_snapshot',exist_ok=True);shutil.copy2(os.path.abspath(__file__),OUT+'/provenance/build_v6.py')
for n in ['summary.json','README.md','validation.json']: shutil.copy2(V5+'/'+n,OUT+'/provenance/v5_snapshot/'+n)
print(json.dumps(summ,ensure_ascii=False,default=str))
