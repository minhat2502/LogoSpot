import json,io,contextlib,numpy as np,sys
from collections import defaultdict
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
gtp=sys.argv[1]; detps=sys.argv[2].split(','); B=int(sys.argv[3])
g=json.load(open(gtp))
img_ids=[i['id'] for i in g['images']]; grp={i['id']:i['group_id'] for i in g['images']}
groups=defaultdict(list)
for i in img_ids: groups[grp[i]].append(i)
gl=list(groups)
cats=[c['id'] for c in g['categories']]; QT=[c for c in cats if c<=32]; VN=[c for c in cats if c>32]
def per_image(detp):
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(gtp); dt=gt.loadRes(json.load(open(detp))); E=COCOeval(gt,dt,'bbox'); E.evaluate()
    # evalImgs ordered: cat, area, img ; maxDet=100
    nA=len(E.params.areaRng); nI=len(E.params.imgIds); store={}
    for ci,c in enumerate(E.params.catIds):
        for ai in range(nA):
            for ii,iid in enumerate(E.params.imgIds):
                e=E.evalImgs[ci*nA*nI+ai*nI+ii]
                if e is None: continue
                store[(c,ai,iid)]=(np.array(e['dtScores'][:100]),e['dtMatches'][:,:100],e['dtIgnore'][:,:100],int(np.sum(e['gtIgnore']==0)))
    return store
recT=np.linspace(0,1,101)
def ap_cat(items):
    if not items: return None
    npig=sum(x[3] for x in items)
    if npig==0: return None
    sc=np.concatenate([x[0] for x in items]); o=np.argsort(-sc,kind='mergesort')
    dm=np.concatenate([x[1] for x in items],1)[:,o]; di=np.concatenate([x[2] for x in items],1)[:,o]
    tps=np.logical_and(dm,np.logical_not(di)); fps=np.logical_and(np.logical_not(dm),np.logical_not(di))
    tp=np.cumsum(tps,1).astype(float); fp=np.cumsum(fps,1).astype(float); aps=[]
    for t in range(tp.shape[0]):
        rc=tp[t]/npig; pr=tp[t]/(tp[t]+fp[t]+np.spacing(1)); pr=np.maximum.accumulate(pr[::-1])[::-1]
        q=np.zeros(101); idx=np.searchsorted(rc,recT,side='left'); ok=idx<len(pr); q[ok]=pr[idx[ok]]; aps.append(q.mean())
    return np.array(aps)
def metrics(store,sample):
    out={}
    for name,cs,ai in (('AP',cats,0),('APs',cats,1),('QT',QT,0),('VN',VN,0)):
        vals=[]
        for c in cs:
            items=[store[(c,ai,i)] for i in sample if (c,ai,i) in store]
            a=ap_cat(items)
            if a is not None: vals.append(a)
        V=np.array(vals); out[name]=V.mean()
        if name=='AP': out['AP50']=V[:,0].mean()
    return out
stores=[per_image(p) for p in detps]
point=[metrics(s,img_ids) for s in stores]; print('point',point)
rng=np.random.default_rng(2026); res=[]
for b in range(B):
    gs=rng.choice(len(gl),len(gl),replace=True); sample=[i for k in gs for i in groups[gl[k]]]
    ms=[metrics(s,sample) for s in stores]; res.append({k:np.mean([m[k] for m in ms]) for k in ms[0]})
    if b%50==0: print(b,flush=True)
keys=res[0].keys(); summ={}
for k in keys:
    v=np.array([r[k] for r in res]); pm=np.mean([p[k] for p in point]); summ[k]=(pm,np.percentile(v,2.5),np.percentile(v,97.5))
    print(k,[round(x,4) for x in summ[k]])
gap=np.array([r['QT']-r['VN'] for r in res]); print('QT-VN',np.mean([p['QT']-p['VN'] for p in point]),np.percentile(gap,[2.5,97.5]))
print('ngroups',len(gl))
json.dump({k:list(map(float,v)) for k,v in summ.items()},open('boot_'+gtp.split('_')[-1],'w'))
