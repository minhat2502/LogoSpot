import json, copy, contextlib, io
from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval
U='/mnt/user-data/uploads/Đồ án/'; S=U+'training/logospot_v6/subset/_so_sanh/'
V=json.load(open(U+'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/annotations/instances_val.json',encoding='utf8'))
man=json.load(open(U+'DATA_LOGOSPOT_52_20261102_v6_OFFLINE/manifest.json',encoding='utf8'))
qt_files={m['image'].split('/')[-1] for m in man if m['split']=='val' and m['source']=='FlickrLogos47'}
imgs=[i for i in V['images'] if i['file_name'] in qt_files]; ids={i['id'] for i in imgs}
GT={**V,'images':imgs,'annotations':[a for a in V['annotations'] if a['image_id'] in ids and a['category_id']<=32],'categories':[c for c in V['categories'] if c['id']<=32]}
fn2id={i['file_name']:i['id'] for i in imgs}
print('QT val',len(imgs),'ảnh',len(GT['annotations']),'hộp')
def ev(d,gt=GT):
    with contextlib.redirect_stdout(io.StringIO()):
        G=COCO();G.dataset=copy.deepcopy(gt);G.createIndex();E=COCOeval(G,G.loadRes(d),'bbox');E.evaluate();E.accumulate();E.summarize()
    return dict(AP=E.stats[0],AP50=E.stats[1],APs=E.stats[3],APm=E.stats[4],APl=E.stats[5])
sub=json.load(open(S+'qt_yolo26s__coco_gt_val.json')); sid2fn={i['id']:i['file_name'] for i in sub['images']}
sub8=json.load(open(S+'qt_yolov8s__coco_gt_val.json')); assert sub8==sub
rows=[]
for m,name in [('yolov8s','YOLOv8s'),('yolov9s','YOLOv9s'),('yolov10s','YOLOv10s'),('yolo11s','YOLO11s'),('yolo26s','YOLO26s'),('rtdetr-l','RT-DETR-L'),('rfdetr-s','RF-DETR-S')]:
    r={'model':name}
    try:
        d=json.load(open(S+f'gop_{m}__coco_detections_val.json')); d=[x for x in d if x['image_id'] in ids and x['category_id']<=32]; r['gop']=ev(d)
    except FileNotFoundError: r['gop']=None
    d=json.load(open(S+f'qt_{m}__coco_detections_val.json')); own=ev(d,sub)
    d2=[{**x,'image_id':fn2id[sid2fn[x['image_id']]]} for x in d]; r['rieng']=ev(d2)
    mv=json.load(open(S+f'qt_{m}__metrics_val.json')); rep=(mv.get('coco') or mv)['all']['AP']
    r['check']=(round(rep,4),round(own['AP'],4),round(r['rieng']['AP'],4)); rows.append(r)
    g=r['gop']; q=r['rieng']
    print(f"{name:10} gop {g and round(g['AP'],3)} {g and round(g['AP50'],3)} {g and round(g['APs'],3)} | rieng {q['AP']:.3f} {q['AP50']:.3f} {q['APs']:.3f} | d {g and round(q['AP']-g['AP'],3)} | check {r['check']}")
json.dump(rows,open('qt_rows.json','w'),indent=1)
