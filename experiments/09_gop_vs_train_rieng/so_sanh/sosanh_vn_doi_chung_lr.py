exec(open('ss_vn.py').read().split("rows=[]")[0])
import json
sub=json.load(open(S+'vnlr_yolov8s__coco_gt_val.json')); sid2fn={i['id']:i['file_name'] for i in sub['images']}
prev={r['model']:r for r in json.load(open('vn_rows.json'))}
out=[]
for m,name in [('yolov8s','YOLOv8s'),('yolov9s','YOLOv9s'),('yolov10s','YOLOv10s'),('yolo11s','YOLO11s')]:
    dv=json.load(open(S+f'vnlr_{m}__coco_detections_val.json')); own=ev(dv,sub)
    q=ev([{**x,'image_id':fn2id[sid2fn[x['image_id']]],'category_id':x['category_id']+32} for x in dv])
    rep=json.load(open(S+f'vnlr_{m}__metrics_val.json')); rep=(rep.get('coco') or rep)['all']['AP']
    g=prev[name]['gop']; r=prev[name]['rieng']
    out.append({'model':name,'gop':g,'rieng_auto':r,'rieng_lrgop':q})
    print(f"{name:9} gop {g['AP']:.3f} | rieng(lr auto 4e-4) {r['AP']:.3f} ({r['AP']-g['AP']:+.3f}) | rieng(lr 1,79e-4) {q['AP']:.3f} ({q['AP']-g['AP']:+.3f}) | APs gop {g['APs']:.3f} auto {r['APs']:.3f} lrgop {q['APs']:.3f} | AP50 {g['AP50']:.3f}/{r['AP50']:.3f}/{q['AP50']:.3f} | check {rep:.4f}/{own['AP']:.4f}")
import numpy as np
for k in ('AP','APs','AP50'):
    print(k,'mean d auto',round(np.mean([o['rieng_auto'][k]-o['gop'][k] for o in out]),4),'mean d lrgop',round(np.mean([o['rieng_lrgop'][k]-o['gop'][k] for o in out]),4))
json.dump(out,open('vn_lr_rows.json','w'),indent=1)
