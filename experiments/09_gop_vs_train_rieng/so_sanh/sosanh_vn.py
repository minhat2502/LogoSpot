import json, copy, contextlib, io, os
from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval
U='/mnt/user-data/uploads/Đồ án/'; S=U+'training/logospot_v6/subset/_so_sanh/'
V=json.load(open(U+'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/annotations/instances_val.json',encoding='utf8'))
man=json.load(open(U+'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/manifest.json',encoding='utf8'))
vn_files={m['image'].split('/')[-1] for m in man if m['split']=='val' and m['source']=='VN20'}
imgs=[i for i in V['images'] if i['file_name'] in vn_files]; ids={i['id'] for i in imgs}
GT={**V,'images':imgs,'annotations':[a for a in V['annotations'] if a['image_id'] in ids and a['category_id']>32],'categories':[c for c in V['categories'] if c['id']>32]}
fn2id={i['file_name']:i['id'] for i in imgs}
print('VN val',len(imgs),'ảnh',len(GT['annotations']),'hộp')
def ev(d,gt=GT):
    with contextlib.redirect_stdout(io.StringIO()):
        G=COCO();G.dataset=copy.deepcopy(gt);G.createIndex();E=COCOeval(G,G.loadRes(d),'bbox');E.evaluate();E.accumulate();E.summarize()
    return dict(AP=E.stats[0],AP50=E.stats[1],APs=E.stats[3],APm=E.stats[4],APl=E.stats[5])
rows=[]
for m,name in [('yolov8s','YOLOv8s'),('yolov9s','YOLOv9s'),('yolov10s','YOLOv10s'),('yolo11s','YOLO11s'),('yolo26s','YOLO26s'),('rtdetr-l','RT-DETR-L'),('rfdetr-s','RF-DETR-S')]:
    if not os.path.exists(S+f'vn_{m}__coco_detections_val.json'): continue
    d=json.load(open(S+f'gop_{m}__coco_detections_val.json')); d=[x for x in d if x['image_id'] in ids and x['category_id']>32]; g=ev(d)
    sub=json.load(open(S+f'vn_{m}__coco_gt_val.json') if os.path.exists(S+f'vn_{m}__coco_gt_val.json') else open(S+'vn_yolov8s__coco_gt_val.json'))
    sid2fn={i['id']:i['file_name'] for i in sub['images']}
    dv=json.load(open(S+f'vn_{m}__coco_detections_val.json')); own=ev(dv,sub)
    d2=[{**x,'image_id':fn2id[sid2fn[x['image_id']]],'category_id':x['category_id']+32} for x in dv]; q=ev(d2)
    mv=json.load(open(S+f'vn_{m}__metrics_val.json')); rep=(mv.get('coco') or mv)['all']['AP']
    rows.append({'model':name,'gop':g,'rieng':q})
    print(f"{name:9} gop AP {g['AP']:.3f} AP50 {g['AP50']:.3f} APs {g['APs']:.3f} | rieng AP {q['AP']:.3f} AP50 {q['AP50']:.3f} APs {q['APs']:.3f} | d {q['AP']-g['AP']:+.3f} | check rep {rep:.4f} own {own['AP']:.4f} v6 {q['AP']:.4f}")
json.dump(rows,open('vn_rows.json','w'),indent=1)
