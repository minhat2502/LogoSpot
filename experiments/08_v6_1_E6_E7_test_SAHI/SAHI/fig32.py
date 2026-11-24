import json,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import pearsonr
g=json.load(open('instances_val.json'))
pc={}
for s in ('42','2026'):
    for c in json.load(open(f'e7_{s}_metrics_val.json'))['ultralytics']['per_class']:
        pc.setdefault(c['name'],[]).append(c['AP50_95'])
names=[c['name'] for c in g['categories']]; cid={c['name']:c['id'] for c in g['categories']}
n=dict.fromkeys(names,0); sm=dict.fromkeys(names,0)
idn={c['id']:c['name'] for c in g['categories']}
for a in g['annotations']:
    k=idn[a['category_id']]; n[k]+=1; sm[k]+= a['area']<32*32
ap={k:np.mean(v) for k,v in pc.items()}; sr={k:sm[k]/n[k] for k in names}
order=sorted(names,key=lambda k:ap[k])
vn=lambda k: cid[k]>32
C_QT,C_VN='#2a78d6','#eb6834'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,(a1,a2)=plt.subplots(1,2,figsize=(10,11),sharey=True,gridspec_kw={'width_ratios':[3,2],'wspace':0.12})
y=np.arange(len(order))
cols=[C_VN if vn(k) else C_QT for k in order]
a1.barh(y,[ap[k] for k in order],color=cols,height=0.72,edgecolor='white',linewidth=1)
a2.barh(y,[sr[k] for k in order],color=cols,height=0.72,edgecolor='white',linewidth=1,alpha=0.55)
for i,k in enumerate(order):
    a1.text(ap[k]+0.008,i,f'{ap[k]:.2f}'.replace('.',','),va='center',fontsize=7,color='#333')
a1.set_yticks(y); a1.set_yticklabels(order,fontsize=8)
a1.set_xlim(0,1); a2.set_xlim(0,1)
from matplotlib.ticker import FuncFormatter
for a in (a1,a2): a.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.1f}'.replace('.',',')))
a1.set_xlabel('mAP@0.5:0.95 (trung bình seed 42 và 2026)'); a2.set_xlabel('Tỉ lệ hộp small trong validation')
for a in (a1,a2):
    a.grid(axis='x',color='#ddd',lw=0.6); a.set_axisbelow(True)
    for s in ('top','right'): a.spines[s].set_visible(False)
    a.set_ylim(-0.7,len(order)-0.3)
from matplotlib.patches import Patch
a1.legend(handles=[Patch(color=C_QT,label='Quốc tế (32 lớp)'),Patch(color=C_VN,label='Việt Nam (20 lớp)')],loc='lower right',frameon=False)
r_all=pearsonr([sr[k] for k in names],[ap[k] for k in names])[0]
vnn=[k for k in names if vn(k)]; r_vn=pearsonr([sr[k] for k in vnn],[ap[k] for k in vnn])[0]
fig.savefig('hinh_3_2_E7_v6_1.png',dpi=200,bbox_inches='tight')
qt=[ap[k] for k in names if not vn(k)]; v=[ap[k] for k in vnn]
print('r_all',round(r_all,3),'r_vn',round(r_vn,3),'QT',round(np.mean(qt),4),'VN',round(np.mean(v),4),'gap',round(np.mean(qt)-np.mean(v),4))
print('bottom10',[(k,round(ap[k],3)) for k in order[:10]])
print('VN sorted',[(k,round(ap[k],3),round(sr[k],2)) for k in sorted(vnn,key=lambda k:ap[k])])
