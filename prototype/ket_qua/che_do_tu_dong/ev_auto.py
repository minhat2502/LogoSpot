import json,io,contextlib,csv
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
def ev(gt,dets,cats=None):
    with contextlib.redirect_stdout(io.StringIO()):
        E=COCOeval(gt,gt.loadRes(dets),'bbox')
        if cats: E.params.catIds=cats
        E.evaluate();E.accumulate();E.summarize()
    return E.stats
for split,full in (('test','det_test_full_cpu_seed{}.json'),('val','det_val_full_gpu_seed{}.json')):
    with contextlib.redirect_stdout(io.StringIO()): gt=COCO(f'instances_{split}.json')
    size={i['id']:max(i['width'],i['height']) for i in gt.dataset['images']}
    qt=[c['id'] for c in gt.dataset['categories'] if c['id']<=32]; vn=[c['id'] for c in gt.dataset['categories'] if c['id']>32]
    for sd in ('42','2026'):
        F=json.load(open(full.format(sd))); S=json.load(open(f'det_{split}_SAHIloc_seed{sd}.json'))
        for name,cut in (('mot_luot',None),('SAHI',None),('tu_dong_2048',2048),('tu_dong_1440',1440)):
            if name=='mot_luot': D=F
            elif name=='SAHI': D=S
            else: D=[d for d in S if size[d['image_id']]<=cut]+[d for d in F if size[d['image_id']]>cut]
            a=ev(gt,D); q=ev(gt,D,qt); v=ev(gt,D,vn)
            print(f'{split},{sd},{name},AP={a[0]:.4f},AP50={a[1]:.4f},APs={a[3]:.4f},QT={q[0]:.4f},VN={v[0]:.4f}')
