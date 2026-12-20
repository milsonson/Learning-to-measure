"""Steel4, exploratory adjunct. No fitting of new front ends."""
import plan8_cpu as b
from plan8_base import D,ROOT,FR,G,C,ORDER,H,SEEDS,read,save,digest,rel,ids,train_ids,np,pd,torch
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import sys,platform,time,os
from scipy.special import expit
O=D/'plan8_extra'
LOCK=O/'执行锁.json'
MAN=b.O/'文件哈希.json'
PLAN=next(ROOT.glob('第八批补做_*.md'))
ALG=['rf','hgb']
JOBS=[(m,s if m in ('L8','band_stats') else None,h) for s,h in ORDER for m in FR if s==42 or m in ('L8','band_stats')]
def estimator(k):
    if k=='rf':return RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=1)
    return HistGradientBoostingClassifier(loss='log_loss',learning_rate=.05,max_iter=150,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1,early_stopping=False,random_state=42)
def data(m,s,h):
    d=b.O/'读数'/m/str(s or 0)/h
    return d/'clean.csv.gz',d/'audit.json'
def dest(m,s,h,k):
    return O/'results_mix_c/common_window'/(m+'__'+k)/f'seed_{s or 0}'/h/'result.json'
def integrity():
    a=read(b.O/'验收.json')
    assert digest(MAN)==a['manifest']
    for f,v in read(MAN)['files'].items():assert digest(ROOT/f)==v,f
    return {rel(p):digest(p) for p in [PLAN,MAN,b.O/'验收.json',b.PROTOCOL,D/'supplement8.py',D/'plan8_cpu.py',D/'plan8_base.py',*[q for j in JOBS for q in data(*j)]]}
def validate(z,j,m,s,h):
    tr=train_ids([h]);te=ids(h)
    b.check_train(tr,te)
    assert list(z.id)==tr+te and z.id.is_unique
    assert z.train.tolist()==[True]*len(tr)+[False]*len(te)
    assert list(z.target)==[b.label(i) for i in z.id] and list(z.source)==[b.rec(i) for i in z.id]
    assert list(z['shape'])==[b.PANEL[i]['shape'] for i in z.id]
    assert j['source']==m and j['seed']==s and z.param_hash.eq(b.hashed(j['physical'])).all()
    assert b.archive(m,s or 42,h)['frontend_learned']==j['physical']
def matrix(m,s,h):
    p,q=data(m,s,h)
    z=pd.read_csv(p,dtype={'target':str});j=read(q)
    validate(z,j,m,s,h)
    cols=[a+str(i) for a in ('SM' if m=='band_stats' else 'DE') for i in range(1,5)]
    x=z[cols].to_numpy(float)
    assert np.isfinite(x).all()
    return z,x,j
def moments(y,v,t):
    u=v/v.sum(-1,keepdims=True)
    mu=(y*u).sum(-1);dy=y-mu[...,None];dt=t-(u*t).sum(-1,keepdims=True)
    vt=(u*dt**2).sum(-1);vy=(u*dy**2).sum(-1)
    slope=(u*dt*dy).sum(-1)/vt
    vr=(u*(dy-slope[...,None]*dt)**2).sum(-1)
    assert np.all(abs(vy-slope**2*vt-vr)<=1e-10*np.maximum(1,vy))
    return mu,slope,vt+np.zeros_like(vy),vy,vr
def preflight():
    assert len(JOBS)==72
    t=np.arange(52)*128/44100;v=np.linspace(.3,1,52)
    for y in [t*0+1,2-40*t,2+40*t,np.log(np.exp(-40*t)+.02*np.exp(-2*t)),2-40*t+np.random.default_rng(42).normal(size=52)]:
        a=moments(y,v,t);c=moments(y[::-1],v[::-1],t)
        np.testing.assert_allclose([a[1],a[3]],[-c[1],c[3]],atol=1e-11)
        if abs(abs(a[1])-40)<1e-8:assert a[-1]<1e-16
        r=moments(np.log(np.exp(y)*4+1e-10),v,t)
        np.testing.assert_allclose([a[0],a[1],a[3]],[r[0]-np.log(4),r[1],r[3]],atol=1e-6)
    for job in JOBS:
        z,x,j=matrix(*job)
        if job==JOBS[0]:
            for col in ['param_hash','train','id']:
                bad=z.copy();bad.loc[0,col]=False if col=='train' else z.id[1]
                try:validate(bad,j,*job)
                except AssertionError:continue
                raise ValueError(col)
    old=pd.read_csv(b.O/'统计/逐格.csv')
    scores=(100*old.correct/old.n).groupby(old.model).mean()
    main=pd.read_csv(b.O/'统计/主结果.csv').set_index('model')
    np.testing.assert_allclose(scores,main.loc[scores.index,'score'])
    obj=dict(inputs=integrity(),seen=True,models={k:estimator(k).get_params() for k in ALG},env=[platform.python_version(),b.sklearn.__version__,np.__version__,pd.__version__,b.scipy.__version__,str(torch.__version__)],tests='passed',contrasts=['L8 vs F8/P8/stats/SVM','original minus L8 trees'],errors='reject mismatches, no tuning')
    if LOCK.exists():assert read(LOCK)==obj
    else:save(LOCK,obj)
    print('preflight',len(JOBS),flush=True)
def check(j,m,s,h,k):
    assert j['key']==digest(LOCK) and j['model']==m+'__'+k and j['seed']==s and j['fold']==h
    assert j['input']==digest(data(m,s,h)[0]) and j['params']==estimator(k).get_params()
    b.check_pred(j,h)
    p=np.array([r['prob'] for r in j['predictions']])
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    np.testing.assert_allclose(p.sum(1),1)
    assert [C[i] for i in p.argmax(1)]==[r['prediction'] for r in j['predictions']]
def fit(m,s,h,k):
    path=dest(m,s,h,k)
    if path.exists():check(read(path),m,s,h,k);return
    z,x,_=matrix(m,s,h);n=int(z.train.sum())
    if h==H:assert n==1741 and len(z)-n==331
    y=np.array([C.index(i) for i in z.target])
    start=time.perf_counter()
    g=estimator(k).fit(x[:n],y[:n])
    np.testing.assert_array_equal(g.classes_,range(4))
    p=g.predict_proba(x[n:]);out=g.predict(x[n:])
    it=len(g.estimators_) if k=='rf' else g.n_iter_
    assert it==(300 if k=='rf' else 150)
    j=dict(key=digest(LOCK),model=m+'__'+k,seed=s,tree_seed=42,fold=h,input=digest(data(m,s,h)[0]),params=g.get_params(),iterations=it,train_n=n,train_accuracy=g.score(x[:n],y[:n]),seconds=time.perf_counter()-start,source_lr=.001 if s else 0,frontend_lr=0,n=len(out),n_correct=int(sum(out==y[n:])),predictions=[dict(id=i,target=b.label(i),prediction=C[o],prob=a) for i,o,a in zip(z.id[n:],out,p,strict=True)])
    check(j,m,s,h,k);save(path,j)
def decay():
    a=b.data7()
    raw=pd.read_csv(b.O/'审计/身份.csv')
    assert list(raw.id)==list(b.PANEL) and [b.ex.file_hash(a.rows[i]['path']) for i in raw.id]==list(raw.raw)
    t=np.arange(52)*128/44100
    for m,s,h in JOBS:
        if not s:continue
        z,x,j=matrix(m,s,h);p=j['physical']
        fc,bw,start,length=[np.array(p[key])[:,None] for key in ['centre_hz','width_oct','start_s','length_s']]
        w=np.exp(-.5*((np.log2(b.hz.clip(20))-np.log2(fc))*2.3548/bw)**2);w/=w.sum(1,keepdims=True)
        v=expit((t-start)/.005)*expit((start+length-t)/.005)
        power=a.data['x'][b.ix(a,list(z.id)),16:].double()
        y=(power@power.new_tensor(w.T)+1e-10).log().transpose(1,2).cpu().numpy()
        ref=(power[:,0].sum(1)+1e-10).log().cpu().numpy()
        mu,d,vt,vy,vr=moments(y,v,t);e=mu-ref[:,None];sd=np.sqrt(vy+1e-8)
        replay=np.c_[d,e] if m=='L8' else np.c_[sd,mu]
        np.testing.assert_allclose(x,replay,rtol=2e-5,atol=.0003)
        sel=~z.train.to_numpy()
        denom=v.sum(1)*vt
        assert v.sum(1).min()>1e-6 and denom.min()>1e-8
        frame=z.loc[sel,['id','target','source','shape']].loc[lambda q:q.index.repeat(4)].reset_index(drop=True)
        frame['band']=np.tile(range(1,5),len(ids(h)))
        for key,arr in dict(mu=mu,D=d,Vt=vt,Vy=vy,Vr=vr,E=e,S=sd,ref=mu-e).items():frame[key]=arr[sel].flatten()
        frame['center']=np.tile(fc.ravel(),len(ids(h)))
        frame['model']=m;frame['seed']=s
        path=O/'衰减'/m/str(s)/(h+'.csv.gz');path.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(path,index=False)
        if m=='band_stats' and s==42:
            curves=pd.DataFrame(y[sel,1],index=ids(h));curves.index.name='id'
            curves.to_csv(path.parent/(h+'-curve.csv.gz'))
    print('decay done')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for op in sys.argv[1:]:
            if op=='--resume':continue
            if op=='preflight':preflight();continue
            assert read(LOCK)['inputs']==integrity()
            if op in ('first','trees'):
                for i,job in enumerate(JOBS[:4] if op=='first' else JOBS):
                    for k in ALG:fit(*job,k)
                    if i in (3,23,47,71):print(op,(i+1)*2,flush=True)
            elif op=='decay':decay()
            else:
                import supplement8_report as rep
                getattr(rep,op)()
