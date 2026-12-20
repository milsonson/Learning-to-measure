"""L8 paired physical-unit interventions and common-window diagnostics."""
from plan5_base import *
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

def contrasts(x,mu,idx,mode,l):
    out=x.copy()
    for i in idx:
        a,b=x[:,i],x[:,i+1]
        mean=(a+b)/2
        delta=b-a
        if mode=='contrast':delta=l*delta+(1-l)*(mu[i+1]-mu[i])
        if mode=='level':mean=l*mean+(1-l)*(mu[i]+mu[i+1])/2
        if mode=='equal':delta=0.
        if mode=='swap':delta=-delta
        out[:,i],out[:,i+1]=mean-delta/2,mean+delta/2
    return out
def donor(train,x,idx,groups):
    keep=[i for i in range(8) if i not in idx and i-1 not in idx]
    def design(y):return np.column_stack([y[:,keep],*[(y[:,i]+y[:,i+1])/2 for i in idx]])
    bank=design(train)
    sd=bank.std(0).clip(1e-6)
    rng=np.random.default_rng(42)
    perm=rng.permutation(len(train))
    dist=cdist(design(x)/sd,bank[perm]/sd)
    selected=[]
    for _ in range(5):
        if not np.isfinite(dist.min(1)).all():break
        ix=perm[dist.argmin(1)]
        selected.append(ix)
        dist[groups[perm][None,:]==groups[ix,None]]=np.inf
    for ix in selected:
        out=x.copy()
        for i in idx:
            mean=x[:,i:i+2].mean(1)
            delta=train[ix,i+1]-train[ix,i]
            out[:,i],out[:,i+1]=mean-delta/2,mean+delta/2
        yield out

def variants(train,x,groups,sd):
    mu=train.mean(0)
    yield 'original',0,'DE','identity',1,[x]
    for kind,bases in [('DE',[0,4]),('D',[0]),('E',[4])]:
        for k in range(3):
            idx=[b+k for b in bases]
            for mode in ['contrast','level','equal','swap']:
                for l in ([.75,.5,.25,0] if mode in ['contrast','level'] else [0]):
                    u=contrasts(x,mu,idx,mode,l)
                    yield 'physical',k+1,kind,mode,l,[u]
                    v=contrasts(x,mu,[b+2 for b in bases],mode,l)
                    size=lambda y:np.linalg.norm((y-x)/sd,axis=1,keepdims=True)
                    scale=size(v)/size(u).clip(1e-12)
                    yield 'matched',k+1,kind,mode,l,[x+(u-x)*scale]
            yield 'donor',k+1,kind,'contrast',0,list(donor(train,x,idx,groups))

@torch.no_grad()
def fold(a,s,h):
    t=perf_counter()
    j=paired('L8',s,h)
    net=f.restore(a,j)
    tr,te=f.indices(a,h)
    def readings(ii):
        return net.frontend(a.data['x'][ii].float(),a.data['fit_mask'][ii].float())
    train=torch.cat([readings(q) for q in np.array_split(tr,20)]).cpu().numpy().astype(float)
    x=np.array([r['readings'] for r in j['predictions']])
    ids=[r['id'] for r in j['predictions']]
    records=np.array([PANEL[i]['recording'] for i in ids])
    groups=pd.factorize(np.array([PANEL[a.data['ids'][i]]['recording'] for i in tr]))[0]
    df=frame(j)[['seed','shape','target','device','recording','cohort']]
    y=np.array([C.index(k) for k in df.target])
    base=np.array([r['logits'] for r in j['predictions']])
    before=base.argmax(1)
    sd=train.std(0).clip(1e-6)
    z=(train-train.mean(0))/sd
    dist=cdist(z,z)
    dist[groups[:,None]==groups]=np.inf
    threshold=np.quantile(dist.min(1),.95)
    tree=cKDTree(z)
    def true_margin(v):
        return v[np.arange(len(y)),y]-np.where(np.eye(4)[y],-np.inf,v).max(1)
    def pair(v):return (v[:,2]-v[:,1])*np.where(y==2,1.,np.where(y==1,-1.,np.nan))
    choices=list(variants(train,x,groups,sd))
    inputs=np.concatenate([q for *_,arr in choices for q in arr])
    outputs=torch.cat([net.head(u) for u in torch.tensor(inputs,dtype=torch.float32,device='cuda').split(2048)]).cpu().numpy()
    assert np.isfinite(outputs).all()
    np.testing.assert_allclose(outputs[:len(y)],base,rtol=1e-5,atol=1e-5)
    assert (outputs[:len(y)].argmax(1)==before).all()
    base=outputs[:len(y)]
    distances=tree.query((inputs-train.mean(0))/sd)[0]
    values=[]; labels=[]; offset=0
    for typ,k,kind,mode,l,arr in choices:
        block=[]
        for inp in arr:
            sl=slice(offset,offset+len(y));offset+=len(y)
            pred=outputs[sl].argmax(1)
            block.append(np.column_stack([pred==y,(pred==y)&(before!=y),(pred!=y)&(before==y),
                pair(base)-pair(outputs[sl]),true_margin(base)-true_margin(outputs[sl]),
                distances[sl]>threshold,distances[sl],np.linalg.norm((inp-x)/sd,axis=1),
                *[pred==i for i in range(4)]]))
        assert len(block)>0
        values.append(np.mean(block,axis=0))
        labels.append([typ,k,kind,mode,l,len(block)])
    keys=['type','pair','kind','mode','lambda','replicates']
    cols=['ok','rescued','broken','margin_loss','strongest_loss','outlier','distance','norm',*['to'+c for c in C]]
    rows=[]
    for rec in sorted(set(records)):
        ix=records==rec
        part=pd.DataFrame(labels,columns=keys)
        part[cols]=np.stack(values)[:,ix,:].sum(1)
        part['n']=int(ix.sum())
        for col,val in df[ix].iloc[0].items():part[col]=val
        part['threshold']=threshold
        rows.append(part)
    front=net.frontend
    common=run.ops.SoftWindowFit(4,**{key:j['config'][key] for key in ['start_bounds','length_bounds','start_init','length_init','edge_s']}).cuda()
    spec=a.data['x'][te].float();mask=a.data['fit_mask'][te].float()
    curve,ref=front.band_energy(spec)
    d,e=common(curve,front.t,mask)
    raw=df.copy()
    for prefix,data in [('original',x),('common',torch.cat([d,e-ref[:,None]],1).cpu().numpy())]:
        for n,name in enumerate(f.SLOTS):raw[prefix+name]=data[:,n]
        for i,ch in [(2,'D'),(6,'E')]:raw[prefix+ch]=data[:,i+1]-data[:,i]
    raw=raw.groupby(list(df.columns)).mean().reset_index()
    return pd.concat(rows),raw,perf_counter()-t

def aggregate(allrows):
    keys=['type','pair','kind','mode','lambda']
    cols=['n','ok','rescued','broken','margin_loss','strongest_loss','outlier','distance','norm',*['to'+c for c in C]]
    def stats(level):
        t=allrows.groupby(keys+level)[cols].sum(min_count=1).reset_index()
        t['recall']=100*t.ok/t.n
        t['loss']=t.margin_loss/t.n
        t['strongest']=t.strongest_loss/t.n
        t['ood']=100*t.outlier/t.n
        t['change_norm']=t.norm/t.n
        return t
    cells=stats(['shape','target'])
    ref=cells[cells.type=='original'].set_index(['shape','target'])
    cells=cells.join(ref[['ok','recall']].add_prefix('base_'),on=['shape','target'])
    cells['delta_pp']=cells.recall-cells.base_recall
    cells['net']=cells.ok-cells.base_ok
    table('判别/逐格',cells)
    table('判别/逐种子',stats(['seed','target']))
    table('判别/逐设备',stats(['device','target']))
    t=stats(['target'])
    table('判别/逐类',t)
    totals=allrows.groupby(keys)[cols].sum().reset_index().set_index(keys)
    assert (totals.n==6216).all()
    totals['macro36']=cells.groupby(keys).recall.mean()
    totals['delta_pp']=cells.groupby(keys).delta_pp.mean()
    totals['primary']=t.groupby(keys).loss.mean()
    totals['outlier_pct']=totals.outlier/totals.n*100
    totals['strongest_mean']=totals.strongest_loss/totals.n
    totals['norm_mean']=totals.norm/totals.n
    for c,b in [('0.8','1.0'),('1.0','0.8'),('1.0','1.5'),('1.5','1.0')]:
        totals[c+'>'+b]=t[t.target==c].set_index(keys)['to'+b]
    shape=cells.groupby(keys+['shape']).loss.mean().unstack()
    totals['positive_shapes']=(shape>0).sum(1)
    table('判别/逐板形方向',shape.reset_index())
    table('判别/总表',totals.reset_index())
    # Resample whole shapes and recompute each class's pooled signed margin.
    boot=np.random.default_rng(42).multinomial(9,[1/9]*9,10000)
    tests={}
    for pair,mode in [(3,'contrast'),(2,'contrast'),(1,'contrast'),(3,'level')]:
        q=cells[(cells.type=='physical')&(cells.kind=='DE')&(cells['lambda']==.5)&(cells['mode']==mode)&(cells.pair==pair)]
        res=[]
        for c in ['0.8','1.0']:
            v=q[q.target==c].set_index('shape').loc[SHAPES]
            res.append((boot@v.margin_loss)/(boot@v.n))
        tests[str(pair)+mode]=np.mean(res,axis=0)
    rows=[]
    for k,v in tests.items():
        x=tests['3contrast']-v if k!='3contrast' else v
        rows.append(dict(test=k,quantity='3contrast minus control' if k!='3contrast' else '3contrast',
                    lo=np.quantile(x,.025),hi=np.quantile(x,.975)))
    table('判别/整板形区间',rows)

def main():
    a=s4.session()
    parts=[];raw=[];times=[]
    for s,h in FOLDS:
        u,v,t=fold(a,s,h)
        parts.append(u);raw.append(v);times.append(t)
        if len(parts)==1:print('first fold seconds',t,flush=True)
    rec=pd.concat(raw,ignore_index=True)
    assert len(rec)==339
    table('判别/录音读数',rec)
    by=rec.groupby(['seed','shape','target']).mean(numeric_only=True).reset_index()
    table('判别/逐种子读数',by)
    mean=by.groupby(['shape','target']).mean(numeric_only=True)
    table('判别/板形读数',mean.drop(columns='seed').reset_index())
    for col in ['originalD','originalE','commonD','commonE']:
        z=mean[col].unstack()
        print(col,((z['1.0']<z['0.8'])&(z['1.0']<z['1.5'])).sum())
    r=pd.concat(parts,ignore_index=True)
    table('判别/折阈值',r[['seed','shape','threshold']].drop_duplicates())
    assert r[r.type=='donor'].replicates.min()==5
    aggregate(r)
    write(OUT/'判别/验收.json',dict(seconds=times,folds=27,donors=5,coverage=1.,complete=True,code=digest(Path(__file__))))
if __name__=='__main__':main()

