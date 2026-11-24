import json,numpy as np,sys
from collections import defaultdict
def iou(a,b):
    ax2,ay2=a[0]+a[2],a[1]+a[3]; bx2,by2=b[:,0]+b[:,2],b[:,1]+b[:,3]
    iw=np.clip(np.minimum(ax2,bx2)-np.maximum(a[0],b[:,0]),0,None); ih=np.clip(np.minimum(ay2,by2)-np.maximum(a[1],b[:,1]),0,None)
    inter=iw*ih; return inter/(a[2]*a[3]+b[:,2]*b[:,3]-inter)
def curve(gt_path,dets,ths):
    g=json.load(open(gt_path)); cats=[c['id'] for c in g['categories']]
    G=defaultdict(list)
    for a in g['annotations']: G[(a['image_id'],a['category_id'])].append(a['bbox'])
    ngt=defaultdict(int)
    for a in g['annotations']: ngt[a['category_id']]+=1
    D=defaultdict(list)
    for d in dets: D[(d['image_id'],d['category_id'])].append((d['score'],d['bbox']))
    # match greedily by score at IoU>=0.5 once (score-ordered matching is threshold independent)
    rec=defaultdict(list)  # cat -> list of (score, tp)
    for key,lst in D.items():
        lst.sort(key=lambda x:-x[0]); gts=np.array(G.get(key,[]),float).reshape(-1,4); used=np.zeros(len(gts),bool)
        for s,b in lst:
            tp=0
            if len(gts):
                o=iou(np.array(b,float),gts); o[used]=-1; j=o.argmax()
                if o[j]>=0.5: used[j]=True; tp=1
            rec[key[1]].append((s,tp))
    out=[]
    for t in ths:
        P=[];R=[]
        for c in cats:
            if ngt[c]==0: continue
            arr=[tp for s,tp in rec[c] if s>=t]; tp=sum(arr)
            P.append(tp/len(arr) if arr else 0.0); R.append(tp/ngt[c])
        p,r=np.mean(P),np.mean(R); out.append((t,p,r,2*p*r/(p+r+1e-12)))
    return out
if __name__=='__main__':
    ths=np.round(np.arange(0.05,0.951,0.005),3)
    for s in ('42','2026'):
        cv=curve('instances_val.json',json.load(open(f'e7_{s}_coco_detections_val.json')),ths)
        best=max(cv,key=lambda x:x[3]); p95=[x for x in cv if x[1]>=0.95]
        print(s,'bestF1',[round(v,3) for v in best],'P>=0.95',[round(v,3) for v in p95[0]] if p95 else None)
        f=[x for x in cv if 0.25<=x[0]<=0.5]; print('  F1 range 0.25-0.50',round(min(x[3] for x in f),3),round(max(x[3] for x in f),3))
        json.dump(cv,open(f'thr_curve_{s}.json','w'))
