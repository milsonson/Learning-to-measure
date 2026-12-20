from plan8_base import *
from scipy.signal import find_peaks
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings
hz=np.arange(513)*44100/1024
centres=1000*2**(np.arange(7,14)/3)
def peak(v):
    i,z=find_peaks(10*np.log10(v+1e-10),prominence=(0,None))
    items=[]
    for k,prom in sorted(zip(i,z['prominences']),key=lambda x:(-x[1],x[0])):
        if 100<=hz[k]<=21000 and all(abs(k-r)>=3 for r,_ in items):items.append((k,prom))
        if len(items)==8:break
    return np.array([[np.log2(hz[k]/1000),v,1] for k,v in sorted(items)]+[[0]*3]*(8-len(items))).flatten()
def third(a):
    q=original('steel','route_0',a.data,ex.OVERRIDES).frontend
    q.band=run.ops.GaussianLogBand(7,(100,22000),(.01,1),centres,[1/3]*7)
    q.fit=run.ops.SoftWindowFit(7,(.001,.1),(.01,.3),.01,.2,.005)
    return q.cuda().eval().requires_grad_(False)
def independent(q,x,stats=False):
    def val(p):return p().detach().cpu().numpy().astype(float)[:,None]
    w=np.exp(-.5*((np.log2(hz.clip(20))-np.log2(val(q.band.centre)))*2.3548/val(q.band.width))**2)
    w/=w.sum(1,keepdims=True)
    t=np.arange(52)*128/44100
    u=t-val(q.fit.start)
    v=expit(u/q.fit.edge_s)*expit((val(q.fit.length)-u)/q.fit.edge_s)
    v/=v.sum(1,keepdims=True)
    a=x[:,16:].double()
    y=(a@a.new_tensor(w.T)+1e-10).log().transpose(1,2).cpu().numpy()
    mean=(v*y).sum(2)
    dy=y-mean[:,:,None]
    if stats:return np.c_[np.sqrt((v*dy**2).sum(2)+1e-8),mean]
    dt=t-(t*v).sum(1,keepdims=True)
    return np.c_[(dy*dt*v).sum(2)/(dt**2*v).sum(1),mean-np.log(a[:,0].sum(1).cpu().numpy()[:,None]+1e-10)]
@torch.no_grad()
def cpu_tests(a):
    for ks,expect in [([],[]),([23],[23]),([23,46],[23,46]),([1,2,3,5,487,488,490],[3,487]),([10,12,15],[10,15])]:
        v=np.ones(513)*.001;v[ks]=1
        if len(ks)>3:v[[1,2,488]]=.001
        r=peak(v).reshape(-1,3)
        np.testing.assert_allclose(2**r[r[:,2]>0,0]*1000,hz[expect])
        np.testing.assert_allclose(peak(v),peak(v*100),atol=1e-6)
    q=third(a)
    torch.testing.assert_close(q.band.weights(q.freqs).sum(1),torch.ones(7,device='cuda'))
    x=torch.exp(-torch.tensor([0.,30.],device='cuda')[:,None,None]*q.t[None,:,None]).expand(-1,-1,513).clone()
    mask=a.data['fit_mask'][:2].float()
    z=q(x,mask)
    np.testing.assert_allclose(z.cpu(),independent(q,x),rtol=2e-5,atol=.0003)
    torch.testing.assert_close(z[:,:7],z.new_tensor([[0.]*7,[-30.]*7]),atol=.0003,rtol=2e-5)
    x[:,:16]=333
    torch.testing.assert_close(q(x*7,mask),z,atol=.0003,rtol=2e-5)
    return dict(peaks=True,third=z.tolist())
@torch.no_grad()
def restore(a,m,s,h):
    j=archive(m,s,h)
    if m=='L8':net=f.restore(a,j)
    else:
        net=original('steel','route_0_frozen',a.data,ex.OVERRIDES).cuda().eval()
        q=net.frontend
        if m=='band_stats':q.__class__=Stats
        if m!='F8':
            for p,k in zip([q.band.centre,q.band.width,q.fit.start,q.fit.length],['centre_hz','width_oct','start_s','length_s']):
                p.log.copy_(torch.tensor(j['frontend_learned'][k]).log())
        for k,v in run.snapshot(net).items():np.testing.assert_allclose(v,j['frontend_learned'][k],rtol=1e-6)
    return net.eval(),j
@torch.no_grad()
def clean(a,q,ls):
    return torch.cat([q(a.data['x'][idx].float(),a.data['fit_mask'][idx].float()) for idx in np.array_split(ix(a,ls),max(1,(len(ls)+31)//32))])
@torch.no_grad()
def readings(a,m,s,h):
    ls=train_ids([h])+ids(h)
    errs=[]
    for seed in ([s] if s else SEEDS):
        net,j=restore(a,m,seed,h)
        r=clean(a,net.frontend,ls)
        te=r[-len(ids(h)):]
        if not s and seed!=42:torch.testing.assert_close(r,first,rtol=0,atol=0)
        first=r
        pred=j['predictions']
        if 'readings' in pred[0]:
            refx=te.new_tensor([v['readings'] for v in pred])
            torch.testing.assert_close(te,refx,rtol=1e-5,atol=1e-5)
            errs.append(float((te-refx).abs().max()))
        if m=='L8':
            z=net.head(te)
            torch.testing.assert_close(z,z.new_tensor([v['logits'] for v in pred]),rtol=1e-5,atol=1e-5)
            assert [C[i] for i in z.argmax(1)]==[v['prediction'] for v in pred]
        if m=='band_stats':
            check=np.concatenate([independent(net.frontend,a.data['x'][idx],True) for idx in np.array_split(ix(a,ls),16)])
            np.testing.assert_allclose(r.cpu(),check,rtol=2e-5,atol=.0003)
            errs.append(float(abs(check-r.cpu().numpy()).max()))
    vals=r.cpu().numpy().astype(float)
    cols=[k+str(i) for k in ('SM' if m=='band_stats' else 'DE') for i in range(1,5)]
    d=O/'读数'/m/str(s or 0)/h
    d.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(vals,columns=cols)
    df['id']=ls;df['target']=list(map(label,ls));df['source']=list(map(rec,ls));df['shape']=[PANEL[i]['shape'] for i in ls]
    df['train']=df['shape']!=h
    df['param_hash']=hashed(j['frontend_learned'])
    df.to_csv(d/'clean.csv.gz',index=False,encoding='utf-8-sig')
    save(d/'audit.json',dict(source=m,seed=s,errors=errs,physical=j['frontend_learned'],mean=vals[df.train].mean(0),std=vals[df.train].std(0)))
    return dict(zip(ls,vals))
def candidates(d):return [('logit',c,None) for c in (.1,1,10)]+[('svm',c,g/d) for c in (1,10,100) for g in (1,.1)]
def fit(x,tr,te,cfg,final=False):
    k,c,g=cfg
    scale=StandardScaler()
    u=scale.fit_transform([x[i] for i in tr]);v=scale.transform([x[i] for i in te])
    y=labels(tr)
    info=dict(mean=scale.mean_,scale=scale.scale_,zero=np.where(scale.var_==0)[0],config=cfg,convergence='ok')
    if k=='centroid':
        means=np.stack([u[y==i].mean(0) for i in range(4)])
        z=-np.linalg.norm(v[:,None]-means,axis=2)
        return z.argmax(1),z,'negative_distance',dict(info,centres=means)
    for lim in [5000,20000]:
        clf=LogisticRegression(C=c,tol=1e-8,max_iter=lim) if k=='logit' else SVC(C=c,gamma=g) if k=='svm' else DecisionTreeClassifier(max_depth=3,min_samples_leaf=.05,random_state=42)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                clf.fit(u,y)
            break
        except ConvergenceWarning:
            info['convergence']='retry'
            if lim==20000:raise
    assert list(clf.classes_)==list(range(4))
    if k=='tree':
        t=clf.tree_
        info['rules']=[dict(feature=int(i),threshold=t.threshold[n]*scale.scale_[i]+scale.mean_[i] if i>=0 else None,left=t.children_left[n],right=t.children_right[n],value=t.value[n]) for n,i in enumerate(t.feature)]
        return clf.predict(v),clf.predict_proba(v),'probability',info
    if final and k=='logit':info.update(weights=clf.coef_,bias=clf.intercept_)
    return clf.predict(v),clf.decision_function(v),'ovr_decision' if k=='svm' else 'logits',info
def outer(m,s,h,x,cfg,start,**extra):
    p,z,k,info=fit(x,train_ids([h]),ids(h),cfg,True)
    rows=[dict(id=i,target=label(i),prediction=C[t],logits=w) for i,t,w in zip(ids(h),p,z)]
    finish(dict(predictions=rows,n_correct=int(sum(p==labels(ids(h)))),score_type=k,classifier=info,**extra),m,s,h,start)
    save(O/'分类头'/m/str(s or 0)/(h+'.json'),info)
def classical(a,shapes):
    q=third(a)
    for m in A:
        todo=[h for h in shapes if not skip(m,None,h)]
        if not todo:continue
        if m==A[0]:
            vals=np.stack([peak(v) for v in a.data['x'][:,20:].double().mean(1).cpu().numpy()])
            peaks=vals[:,2::3]
            tab('经典/峰诊断',[dict(id=i,missing=8-int(v.sum()),bins=np.rint(2**w[::3][v>0]*1000*1024/44100).astype(int).tolist()) for i,v,w in zip(PANEL,peaks,vals)])
        else:
            vals=clean(a,q,list(PANEL)).cpu().numpy().astype(float)
            check=np.concatenate([independent(q,t) for t in a.data['x'].chunk(16)])
            np.testing.assert_allclose(vals,check,rtol=2e-5,atol=.0003)
            save(O/'经典/七带.json',dict(centres=centres,error=abs(vals-check).max()))
        x=dict(zip(PANEL,vals))
        for h in todo:
            start=perf_counter();rows=[];scores=[]
            opts=candidates(vals.shape[1])
            for n,cfg in enumerate(opts):
                score=Q()
                for g in G:
                    if g==h:continue
                    tr=train_ids([h,g]);te=[i for i in train_ids([h]) if PANEL[i]['shape']==g]
                    check_train(tr,te)
                    p,_,_,info=fit(x,tr,te,cfg)
                    y=labels(te)
                    for i,c in enumerate(C):
                        num=int(sum(p[y==i]==i));den=int(sum(y==i))
                        score+=Q(num,den)
                        rows.append(dict(model=m,outer=h,inner=g,candidate=n,config=cfg,target=c,correct=num,n=den,train=f.hash_ids(tr),validation=f.hash_ids(te),status=info['convergence']))
                scores.append(score/32)
            winner=int(np.argmax(scores))
            rank=sorted(range(9),key=lambda n:-scores[n])
            for r in rows:r.update(rank=1+rank.index(r['candidate']),selected=r['candidate']==winner,exact=str(scores[r['candidate']]))
            tab('经典/'+m+'/'+h,rows)
            outer(m,None,h,x,opts[winner],start,winner=winner,inner=rows)
def heads(a,folds):
    for s,h in folds:
        for m in FR:
            seed=s if m in ('L8','band_stats') else None
            todo=[k for k in HEADS if not skip(m+'__'+k,seed,h)]
            if not todo:continue
            x=readings(a,m,seed,h)
            for k in todo:outer(m+'__'+k,seed,h,x,(k,10 if k=='svm' else 1,.125),perf_counter())
