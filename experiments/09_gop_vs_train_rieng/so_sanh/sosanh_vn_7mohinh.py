exec(open('ss_vn.py').read().split("rows=[]")[0])
import json,os
out=json.load(open('vn_rows.json'))
for m,name in [('yolo26s','YOLO26s'),('rtdetr-l','RT-DETR-L')]:
    d=json.load(open(S+f'gop_{m}__coco_detections_val.json')); g=ev([x for x in d if x['image_id'] in ids and x['category_id']>32])
    sub=json.load(open(S+f'vn_{m}__coco_gt_val.json')); sid2fn={i['id']:i['file_name'] for i in sub['images']}
    dv=json.load(open(S+f'vn_{m}__coco_detections_val.json')); own=ev(dv,sub)
    q=ev([{**x,'image_id':fn2id[sid2fn[x['image_id']]],'category_id':x['category_id']+32} for x in dv])
    rep=json.load(open(S+f'vn_{m}__metrics_val.json')); rep=(rep.get('coco') or rep)['all']['AP']
    out.append({'model':name,'gop':g,'rieng':q}); print(name,'gop',{k:round(v,3) for k,v in g.items()},'rieng',{k:round(v,3) for k,v in q.items()},'d',round(q['AP']-g['AP'],3),'check',round(rep,4),round(own['AP'],4))
# RF-DETR: image_id = id của instances_val VN20 (kiểm tra trùng id v6)
sub=json.load(open(U+'DATA_TACH_NGUON_v6/VN20_v6_split_70_15_15/annotations/instances_val.json'))
same=all(fn2id.get(i['file_name'])==i['id'] for i in sub['images']); print('rfdetr ids same as v6:',same,len(sub['images']))
dv=json.load(open(S+'vn_rfdetr-s__coco_detections_val.json')); print(len(dv),dv[0], sorted({x['category_id'] for x in dv})[:3], max(x['category_id'] for x in dv))
sid2fn={i['id']:i['file_name'] for i in sub['images']}
own=ev(dv,sub); q=ev([{**x,'image_id':fn2id[sid2fn[x['image_id']]],'category_id':x['category_id']+32} for x in dv])
mv=json.load(open(S+'vn_rfdetr-s__metrics_val.json')); print('rfdetr rieng',{k:round(v,3) for k,v in q.items()},'own',round(own['AP'],4),'rep',mv['all']['AP'] if 'all' in mv else list(mv)[:5])
out.append({'model':'RF-DETR-S','gop':None,'rieng':q})
json.dump(out,open('vn_rows7.json','w'),indent=1)
