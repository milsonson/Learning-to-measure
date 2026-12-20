from pathlib import Path
import sys,os,json,hashlib
O=Path(__file__).resolve().parent
R=O.parents[1]
os.chdir(R)
B=R/'experiments/steel_dataset_search'
sys.path.insert(0,str(B))
import plan7_log as p
import numpy as np,pandas as pd
I=O/'input'
panel=pd.read_csv('data/manifests/panel.csv',dtype=str).set_index('id')
panel[['shape','target','training','recording_id']].to_csv(I/'panel.csv')
a=p.data7()
alpha=p.power if False else pd.read_csv(B/'plan7/log/幂指数.csv')
for m in ['L8','F8']:
 for s,h in p.FOLDS:
    x,r,w,t,err,off=p.physical(a,m,s,h)
    ids=p.ids(h);n=len(ids)
    k=alpha[(alpha.band=='gaussian')&(alpha.seed==s)&(alpha['shape']==h)].alpha.item()
    k=p.read(p.source(p.ALL[6],s,h))['frontend_learned']['alpha'][0]
    sd=np.stack([p.measure(x[n:],r[n:],w,t,j,k)[0].std(0) for j in p.EXPRS])
    np.savez_compressed(I/f'{m}_{s}_{h}.npz',x=x[:n].astype('f'),ref=r[:n].astype('f'),w=w,t=t,sd=sd,alpha=k,ids=np.array(ids),rec=np.array([str(a.groups[i]) for i in ids]))
 print(m,flush=True)
