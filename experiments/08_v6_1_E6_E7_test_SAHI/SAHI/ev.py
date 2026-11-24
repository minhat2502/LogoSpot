import json,sys,io,contextlib,numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
def evaluate(gt_path,dets,img_ids=None,cat_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(gt_path) if isinstance(gt_path,str) else gt_path
        if not dets: return None
        dt=gt.loadRes(dets)
        E=COCOeval(gt,dt,'bbox')
        if img_ids is not None: E.params.imgIds=img_ids
        if cat_ids is not None: E.params.catIds=cat_ids
        E.evaluate();E.accumulate();E.summarize()
    return dict(AP=E.stats[0],AP50=E.stats[1],APs=E.stats[3],APm=E.stats[4],APl=E.stats[5],ARs=E.stats[9])
def groups(gt_path,dets):
    g=json.load(open(gt_path)); qt=[c['id'] for c in g['categories'] if c['id']<=32]; vn=[c['id'] for c in g['categories'] if c['id']>32]
    return {'all':evaluate(gt_path,dets),'QT':evaluate(gt_path,dets,cat_ids=qt),'VN':evaluate(gt_path,dets,cat_ids=vn)}
if __name__=='__main__':
    r=groups(sys.argv[1],json.load(open(sys.argv[2])))
    for k,v in r.items(): print(k,{a:round(b,4) for a,b in v.items()})
