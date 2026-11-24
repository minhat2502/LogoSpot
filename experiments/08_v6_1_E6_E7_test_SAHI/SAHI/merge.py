import json,pickle,sys,os,numpy as np
from ev import groups
def ios_iou(b,B):
    iw=np.clip(np.minimum(b[2],B[:,2])-np.maximum(b[0],B[:,0]),0,None); ih=np.clip(np.minimum(b[3],B[:,3])-np.maximum(b[1],B[:,1]),0,None)
    inter=iw*ih; a=(b[2]-b[0])*(b[3]-b[1]); A=(B[:,2]-B[:,0])*(B[:,3]-B[:,1])
    return inter/np.minimum(a,A).clip(1e-9), inter/(a+A-inter).clip(1e-9)
def combine(P,mode,thr):
    out=[]
    for c in np.unique(P[:,5]):
        Q=P[P[:,5]==c]; Q=Q[np.argsort(-Q[:,4])]; alive=np.ones(len(Q),bool)
        for i in range(len(Q)):
            if not alive[i]: continue
            alive[i]=False; rest=np.where(alive)[0]; b=Q[i,:4].copy()
            if len(rest):
                ios,iou=ios_iou(b,Q[rest,:4]); m=rest[(ios if mode=='nmm' else iou)>thr]
                if mode=='nmm' and len(m):
                    b=np.array([min(b[0],Q[m,0].min()),min(b[1],Q[m,1].min()),max(b[2],Q[m,2].max()),max(b[3],Q[m,3].max())])
                alive[m]=False
            out.append([*b,Q[i,4],c])
    return np.array(out).reshape(-1,6)
FILT=0
def build(R,key,mode,thr,minconf=0.001,imgs=None):
    global FILT
    dets=[]
    for iid,rec in R.items():
        if imgs is not None and iid not in imgs: continue
        P=rec['full']
        if key:
            parts=[]
            for (sx1,sy1,sx2,sy2),p in rec[key]:
                if FILT:
                    w=p[:,2]-p[:,0]; h=p[:,3]-p[:,1]; keep=np.maximum(w,h)<=FILT
                    W=rec.get('W',1e9)
                    for edge,col,isimg in ((sx1,0,sx1==0),(sy1,1,sy1==0)):
                        if not isimg: keep&=p[:,col]>edge+2
                    keep&=(p[:,2]<sx2-2)|(sx2>=rec['W'])
                    keep&=(p[:,3]<sy2-2)|(sy2>=rec['H'])
                    p=p[keep]
                parts.append(p)
            if parts: P=np.concatenate([P]+parts)
            P=P[P[:,4]>=minconf]; P=combine(P,mode,thr)
        P=P[np.argsort(-P[:,4])][:100]
        for x1,y1,x2,y2,s,c in P: dets.append({'image_id':int(iid),'category_id':int(c)+1,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(s)})
    return dets
if __name__=='__main__':
    R=pickle.load(open(sys.argv[1],'rb')); ids=list(R)
    GTP=os.environ.get('GT','instances_val.json'); g=json.load(open(GTP)); 
    sub={'images':[i for i in g['images'] if i['id'] in R],'annotations':[a for a in g['annotations'] if a['image_id'] in R],'categories':g['categories']}
    json.dump(sub,open('gt_sub.json','w'))
    FILTS={'S1280_nms_f64':64,'S640_nms_f64':64,'S1280_nmm_f64':64,'S640_nmm_f64':64}
    cfgs=[('full',None,None,None),('S1280_nmm',"s1280",'nmm',0.5),('S640_nmm','s640','nmm',0.5),('S1280_nms','s1280','nms',0.6),('S640_nms','s640','nms',0.6),('S1280_nms_f64','s1280','nms',0.6),('S640_nms_f64','s640','nms',0.6),('S1280_nmm_f64','s1280','nmm',0.5),('S640_nmm_f64','s640','nmm',0.5)]
    if len(sys.argv)>2: cfgs=[c for c in cfgs if c[0] in sys.argv[2].split(',')]
    res={}
    import merge as M
    for name,key,mode,thr in cfgs:
        M.FILT=FILTS.get(name,0); d=M.build(R,key,mode,thr); r=groups('gt_sub.json' if len(R)<580 else GTP,d); res[name]=r
        print(len(R),name,' | '.join(f"{k} AP {v['AP']:.4f} AP50 {v['AP50']:.4f} APs {v['APs']:.4f} APm {v['APm']:.4f} APl {v['APl']:.4f}" for k,v in r.items()),flush=True)
        json.dump(d,open(f'det_{name}_{sys.argv[1][4:-4]}.json','w'))
    json.dump({k:{g:{m:float(x) for m,x in v.items()} for g,v in r.items()} for k,r in res.items()},open(f'res_{sys.argv[1][4:-4]}.json','w'),indent=1)
