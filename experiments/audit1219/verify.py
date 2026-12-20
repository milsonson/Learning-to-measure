from pathlib import Path
import numpy as np,pandas as pd,torch,json,gzip,os,sys
from torch import nn
os.chdir(Path(__file__).resolve().parent)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
I=Path('input')
P=pd.read_csv(I/'panel.csv').set_index('id')
G=['100sq','110x70','150sq','150x100','180x120','200x80','210sq','210x140','280x130']
idx=np.random.default_rng(42).integers(9,size=(20000,9))
assert len(P)==2072 and P.training.sum()==1965 and P.index.is_unique
M=['L8','L8_refit_mlp','L8_refit_lin','route_1','route_9','F8']
def raw():
 out=[]
 for path in sorted(I.glob('*.npz')):
    m,s,h=path.stem.split('_')
    with np.load(path) as d:
        x=d['x'].astype(float);r=d['ref'].astype(float);w=d['w'];t=d['t']
        dt=t-(w*t).sum(-1,keepdims=True);vt=(w*dt**2).sum(-1)
        for i,k in enumerate(['log','sqrt','power','identity']):
            def calc(g):
                def f(a):
                    b=a*g+1e-10
                    return np.log(b) if i==0 else b**.5 if i==1 else b**d['alpha'] if i==2 else a*g
                y=f(x);mean=(w*y).sum(-1);dy=y-mean[...,None]
                cov=(w*dt*dy).sum(-1)
                return np.stack([cov/vt,mean-f(r[:,None])],1),cov**2/(vt*(w*dy**2).sum(-1))
            v,q=calc(1);b,_=calc(10**1.2)
            assert np.isfinite(q).all()
            D,E=(abs(b-v)/d['sd'][i]).mean(-1).T
            out.append(pd.DataFrame(dict(id=d['ids'],recording=d['rec'],layout=m,seed=int(s),expr=k,R2=q.mean(1),D=D,E=E)))
 return pd.concat(out).join(P,on='id')
def heads():
 out=[];err=0
 for m in ['L8','F8']:
    a=pd.read_csv(I/(m+'.csv'));a['model']=m;out.append(a)
 for line in gzip.open(I/'heads.gz','rt'):
    m,s,h,state,mu,rows=json.loads(line)
    ids,x,z=zip(*rows);x=np.array(x);z=np.array(z)
    if m.endswith('lin'):head=nn.Sequential(nn.BatchNorm1d(8,affine=False),nn.Linear(8,4))
    else:
        head=nn.Module();head.norm=nn.BatchNorm1d(8,affine=False)
        head.mlp=nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,4))
    head.load_state_dict({k:torch.tensor(v) for k,v in state.items()});head.eval()
    def run(y):
        t=torch.tensor(y,dtype=torch.float32)
        return (head(t) if m.endswith('lin') else head.mlp(head.norm(t))).numpy()
    raw=run(x);err=max(err,abs(raw-z).max())
    np.testing.assert_allclose(raw,z,atol=1e-5,rtol=1e-5)
    assert (raw.argmax(1)==z.argmax(1)).all()
    a=pd.DataFrame(dict(id=ids,seed=s,model=m,base=z.argmax(1)))
    for col,inds in [('D_3_50',[2]),('DE_2_50',[1,5])]:
        y=x.copy()
        for j in inds:
            delta=(x[:,j+1]-x[:,j]-mu[j+1]+mu[j])/4
            y[:,j]+=delta;y[:,j+1]-=delta
        a[col]=run(y).argmax(1)
    out.append(a)
 print('max logits error',err)
 return pd.concat(out).join(P,on='id')
def evaluate(n):
 folder=Path(str(n));folder.mkdir(exist_ok=True)
 a=A if n==2072 else A[A.training==1]
 b=B if n==2072 else B[B.training==1]
 assert len(a)==n*24 and len(b)==n*18
 assert not a.duplicated(['layout','seed','id','expr']).any() and not b.duplicated(['model','seed','id']).any()
 keys=['layout','seed','shape','target','expr']
 fit=a.groupby(keys+['recording'])[['R2','D','E']].mean().groupby(keys).mean()
 q=a.pivot(index=['layout','seed','shape','target','id'],columns='expr',values='R2')
 gap=q.log-q.power
 count=(gap<0).groupby(level=[0,1,2,3]).sum()
 print('power better',count.groupby(level=0).sum().to_dict(),'ties',sum(gap==0))
 summary=fit.groupby(['layout','expr']).mean();print(summary.to_string(float_format=lambda x:f'{x:.10g}'))
 fit.to_csv(folder/'cells.csv');summary.to_csv(folder/'fit.csv');gap.to_csv(folder/'gap.csv')
 rows=[]
 for test,c,k in [('H1',.8,'D_3_50'),('H2',1.,'DE_2_50')]:
    u=b[b.target==c].copy();u['net']=(u[k]==2).astype(int)-(u.base==2).astype(int)
    y=u.groupby(['model','seed','shape']).net.agg(['sum','size','mean']);y['pp']=100*y['mean']
    y.to_csv(folder/(test+'.csv'))
    for m in M:
        v=y.loc[m].groupby('shape').pp.mean().loc[G].to_numpy()
        rows.append([m,test,v.mean(),*np.quantile(v[idx].mean(1),[.025,.975]),*v])
    if n==2072:
        t=pd.read_csv(I/'干预.csv');t=t[t.task==test]
        l=pd.read_csv(I/'干预逐格.csv');l=l[(l.test==k)&(l.target==c)]
        for (m,s,h),r in y.iterrows():
            if m.startswith('route') or m in ('L8','F8'):
                name={'L8':'route_0/learned','F8':'route_0/frozen'}.get(m,m+'/learned')
                ref=l[(l.candidate==name)&(l.seed==s)&(l['shape']==h)]['to1.0'].item()
            else:ref=t[(t.model==m)&(t.seed==s)&(t['shape']==h)]['swap' if test=='H1' else 'delta'].item()
            assert abs(r.pp-ref)<1e-7,(m,s,h,r.pp,ref)
 df=pd.DataFrame(rows,columns=['model','test','mean','lo','hi']+G)
 print(df.iloc[:,:5].round(5).to_string(index=False));df.to_csv(folder/'effects.csv',index=False)
 if n==2072:
    for file,cols in [('钢板拟合',['R2']),('增益检查',['D','E'])]:
        t=pd.read_csv(I/(file+'.csv'))
        if 'db' in t:t=t[t.db==12]
        ref=t.set_index(keys).loc[fit.index,cols]
        print(file,'max diff',abs(fit[cols]-ref).max())
        np.testing.assert_allclose(fit[cols],ref,rtol=1e-7,atol=1e-10)
    t=pd.read_csv(I/'反例.csv');t=t[t.other=='power'].set_index(keys[:-1])
    assert (count==t.loc[count.index,'lower']).all()
    print('OLD PASS',flush=True)
A=raw();B=heads()
evaluate(2072)
evaluate(1965)
print('NEW PASS')
