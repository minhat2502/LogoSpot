import sys,json,numpy as np
sys.argv=['x','instances_test.json','det_full_est42f.json','1']
exec(open('boot.py').read().split("stores=[per_image")[0])
F=[per_image(p) for p in ('det_full_est42f.json','det_full_est2026f.json')]
S=[per_image(p) for p in ('det_S1280_nms_f64_est42f.json','det_S1280_nms_f64_est2026f.json')]
pt={k:np.mean([metrics(s,img_ids)[k] for s in S]) for k in ('AP','AP50','APs','QT','VN')}
pf={k:np.mean([metrics(s,img_ids)[k] for s in F]) for k in ('AP','AP50','APs','QT','VN')}
print('point SAHI',pt); print('point full',pf)
rng=np.random.default_rng(2026); D=[];A=[]
for b in range(1000):
    gs=rng.choice(len(gl),len(gl),replace=True); sm=[i for k in gs for i in groups[gl[k]]]
    ms=[metrics(s,sm) for s in S]; mf=[metrics(s,sm) for s in F]
    a={k:np.mean([m[k] for m in ms]) for k in ms[0]}; f={k:np.mean([m[k] for m in mf]) for k in mf[0]}
    A.append(a); D.append({k:a[k]-f[k] for k in a})
for k in ('AP','AP50','APs','QT','VN'):
    print(k,'SAHI',round(pt[k],4),np.round(np.percentile([x[k] for x in A],[2.5,97.5]),4),'diff',round(pt[k]-pf[k],4),np.round(np.percentile([x[k] for x in D],[2.5,97.5]),4))
