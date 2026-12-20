"""Half-contrast intervention on saved pre-BN measurements, after the outer lock."""
from steel4_base import *
from steel4_scores import fold_record,traits
import steel4_choice as choice
from steel4_fit import restore_head
from plan5_mechanism import contrasts
import gzip
TESTS={'D_3_50':[2],'E_3_50':[6],'DE_2_50':[1,5],'D_2_50':[1],'E_2_50':[5]}
def targets():
    t=csv('普通/总表')
    return list(dict.fromkeys([L8,F8,*ALL[2:4],*ALL[18:20],*t[((t['rank']==1)|(t.core_rank==1))&(t.compression!='log')].candidate]))

@torch.no_grad()
def geometry(a,m,s,h,j,weights):
    snap=j['frontend_learned']
    net=run.build('steel',model(m),a.data,ex.OVERRIDES).cuda().eval()
    front=net.frontend
    for param,k in [(front.band.centre,'centre_hz'),(front.band.width,'width_oct'),(front.fit.start,'start_s'),(front.fit.length,'length_s')]:
        param.log.copy_(torch.tensor(snap[k],device='cuda').log())
    w,half=layout(front)
    centres=snap['centre_hz']
    np.testing.assert_allclose(front.band.centre().cpu(),centres,rtol=1e-6)
    for i in range(4):
        code=sha256(w[i].tobytes()).hexdigest()
        weights[code]=w[i].tolist()
        k=i+1
        start=snap['start_s'][i]
        end=start+snap['length_s'][i]
        r=dict(**traits(m),seed=s,shape=h,channel=k,hz=centres[i],width_oct=snap['width_oct'][i],
            start_ms=1000*start,end_ms=1000*end,alpha=snap.get('alpha',[None])[0],weights=code,
            low_half=half[i][0],high_half=half[i][1],fwhm_hz=half[i][2],
            low_edge=snap.get('lower_hz',[None]*4)[i],high_edge=snap.get('upper_hz',[None]*4)[i],
            ordered=bool(np.all(np.diff(centres)>0)),fc_1mm=FC['1.0'],between34=min(centres[2:])<=FC['1.0']<=max(centres[2:]))
        if k<4:
            r.update(next_hz=centres[k],overlap=np.minimum(w[i],w[k]).sum(dtype=float),
                half_gap_hz=max(0,max(half[i][0],half[k][0])-min(half[i][1],half[k][1])),
                common5=bool(((w[i]>=w[i].max()*.05)&(w[k]>=w[k].max()*.05)).any()))
        yield r
@torch.no_grad()
def replay(j):
    head=restore_head(j)
    x=np.array([r['readings'] for r in j['predictions']],float)
    stored=np.array([r['logits'] for r in j['predictions']],float)
    mu,sd=map(np.asarray,[j['mean'],j['sd']])
    assert (sd>0).all() and np.isfinite([mu,sd]).all()
    def run_head(z):
        y=torch.cat([head(t) for t in torch.tensor(z,device='cuda',dtype=torch.float32).split(32)]).cpu().numpy()
        assert np.isfinite(y).all()
        return y
    y=run_head(x)
    np.testing.assert_allclose(y,stored,atol=1e-5,rtol=1e-5)
    assert (y.argmax(1)==stored.argmax(1)).all()
    outputs={'base':y.argmax(1)};norm={}
    for name,idx in TESTS.items():
        original=contrasts(x,mu,idx,'contrast',1.)
        np.testing.assert_allclose(x,original,atol=1e-10,rtol=1e-10)
        np.testing.assert_array_equal(run_head(original),y)
        z=contrasts(x,mu,idx,'contrast',.5)
        for i in idx:
            np.testing.assert_allclose(z[:,i]+z[:,i+1],x[:,i]+x[:,i+1],atol=1e-10)
            np.testing.assert_allclose(z[:,i+1]-z[:,i],.5*(mu[i+1]-mu[i]+x[:,i+1]-x[:,i]),atol=1e-10)
        norm[name]=np.quantile(np.linalg.norm((z-x)/sd,axis=1),[.25,.5,.75])
        outputs[name]=run_head(z).argmax(1)
    return outputs,norm,float(abs(y-stored).max())
def summarize(rows):
    results=[];subsets=[]
    for (m,test,c),v in pd.DataFrame(rows).groupby(['candidate','test','target']):
        assert len(v)==27
        vals={k:[Fraction(int(x),int(n)) for x,n in zip(v['net'+k],v.n)] for k in C}
        assert sum(map(average,vals.values()))==0
        part={}
        for field in ['shape','seed']:
            part[field]=[]
            for key in (G if field=='shape' else SEEDS):
                ii=np.flatnonzero(v[field].to_numpy()==key)
                change={k:average(vals[k][i] for i in ii) for k in C}
                part[field].append(change)
                subsets.append(dict(candidate=m,test=test,target=c,group=field,value=key,
                    delta=100*float(change[c]),**{'to'+k:100*float(t) for k,t in change.items()},
                    expected=change[c]<0 and (test!='D_3_50' or c!='0.8' or change['1.0']>0)))
        h1=test=='D_3_50' and c=='0.8'
        h2=test=='DE_2_50' and c=='1.0'
        avg={k:average(z) for k,z in vals.items()}
        direction=lambda t,x:'-' if t[x]<0 else '+' if t[x]>0 else '0'
        results.append(dict(**traits(m),test=test,target=c,source='archive' if m in (L8,F8) else 'new',
            delta=float(avg[c])*100,**{'to'+k:float(t)*100 for k,t in avg.items()},
            neg=sum(t[c]<0 for t in part['shape']),zero=sum(t[c]==0 for t in part['shape']),pos=sum(t[c]>0 for t in part['shape']),
            seeds=''.join(direction(t,c) for t in part['seed']),seeds_to1=''.join(direction(t,'1.0') for t in part['seed']),
            consistent=sum(t[c]<0 and (not h1 or t['1.0']>0) for t in part['shape']),
            exceptions=','.join(h for h,t in zip(G,part['shape']) if t[c]>=0 or (h1 and t['1.0']<=0)),
            hypothesis='H1' if h1 else 'H2' if h2 else '',expected=(avg[c]<0 and (not h1 or avg['1.0']>0)) if h1 or h2 else None))
    return results,subsets

def mechanisms():
    choice.validate()
    assert read(AUD/'外折验收.json')['choice']==digest(choice.LOCK)
    a=session()
    weights={};geom=[];rows=[];checks=[];common=[];saved={}
    for m in targets():
        old=m in (L8,F8)
        if old:archive=pd.read_csv(REF/('F8.csv.gz' if m==F8 else 'L8.csv.gz'))
        for s,h in FOLDS:
            j=fold_record(m,s,h,a.key)
            geom.extend(geometry(a,m,s,h,j,weights))
            truth=np.array([C.index(r['target']) for r in j['predictions']])
            if old:
                v=archive[(archive.seed==s)&(archive.shape_id==h)]
                assert list(v.id)==ids(h) and (truth==v.truth.to_numpy()).all()
                pred={k:v[k].to_numpy() for k in ['base',*TESTS]}
                norm={k:[None]*3 for k in TESTS}
                err=v.max_error.max()
            else:pred,norm,err=replay(j)
            base=pred['base']
            assert [C[i] for i in base]==[r['prediction'] for r in j['predictions']]
            saved[m,s,h]=pred
            for name in TESTS:
                z=pred[name]
                assert np.isin(z,range(4)).all()
                checks.append(dict(candidate=m,seed=s,shape=h,test=name,replay=err,q25=norm[name][0],median=norm[name][1],q75=norm[name][2],
                    source='archive' if old else 'new'))
                for k,c in enumerate(C):
                    mask=truth==k
                    n=int(mask.sum())
                    x,y=base[mask],z[mask]
                    broken=int(((x==k)&(y!=k)).sum())
                    rescued=int(((x!=k)&(y==k)).sum())
                    rerouted=int(((x!=k)&(y!=k)&(x!=y)).sum())
                    net=np.bincount(y,minlength=4)-np.bincount(x,minlength=4)
                    assert sum(net)==0 and net[k]==rescued-broken and n==denom(h)[c]
                    rows.append(dict(candidate=m,seed=s,shape=h,target=c,test=name,n=n,before=int((x==k).sum()),after=int((y==k).sum()),
                        broken=broken,rescued=rescued,rerouted=rerouted,delta=100*net[k]/n,
                        **{'net'+c0:int(net[i]) for i,c0 in enumerate(C)},**{'to'+c0:100*net[i]/n for i,c0 in enumerate(C)}))
            if frozen(m) and (ALL[2*index(m)],s,h) in saved and not old:
                learnt=saved[ALL[2*index(m)],s,h]
                for k,c in enumerate(C):
                    mask=(truth==k)&(base==k)&(learnt['base']==k)
                    for name in TESTS:
                        common.append(dict(route=index(m),seed=s,shape=h,target=c,test=name,n=int(mask.sum()),
                           **{label:(100*float((value[name][mask]!=k).mean()) if mask.any() else 'NA') for label,value in [('frozen',pred),('learned',learnt)]}))
    results,subsets=summarize(rows)
    for name,values in [('布局',geom),('干预逐格',rows),('回放与范数',checks),('复核',results),('方向',subsets),('共同判对',common)]:
        table('机制/'+name,values)
    dest=O/'机制/归一权重.csv.gz'
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(weights,index=b.FREQ).rename_axis('Hz').to_csv(tmp,compression='gzip',float_format='%.10g')
    tmp.replace(dest)
    write(AUD/'机制验收.json',dict(when=now(),targets=targets(),folds=len(geom)//4,archive=54,new=len(geom)//4-54,
        code=digest(Path(__file__)),max_error=max(q['replay'] for q in checks if q['source']=='new')))
if __name__=='__main__':mechanisms()
