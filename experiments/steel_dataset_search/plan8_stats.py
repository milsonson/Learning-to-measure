from plan8_net import *
from plan5_mechanism import contrasts
ST=O/'统计'
def out(name,rows):tab('统计/'+name,rows)
def df(name):return pd.read_csv(ST/(name+'.csv'),dtype={'target':str,'class':str})
def seeds(m):return [None] if m in A or m.startswith(('F8__','P8__')) else SEEDS
def allmodels():return list(OLD)+checked()['models']
def status(m):
    if m in OLD:return '归档冻结 lr 0' if m in ('F8','P8') else '归档学习 lr 1e-3'
    if m in A:return '固定特征 lr 0'
    if m in (W,J):return '联合学习 lr 1e-3'
    return ('学习 1e-3 后冻结 lr 0' if m.startswith(('L8','band_stats')) else '初始冻结 lr 0')
def get(m,s,h):return archive(m,s,h) if m in OLD else valid(m,s,h)
def counts():
    rows=[];pred={};train=[];params=[];sincs=[]
    for m in allmodels():
        refs=[]
        for s,h in product(seeds(m),G):
            j=get(m,s,h)
            p=ref(m,s,h) if m in OLD else location(m,s,h)
            refs.append(dict(seed=s,fold=h,n=j['n'],n_correct=j['n_correct'],source=rel(p),sha256=digest(p)))
            pred[m,s,h]={v['id']:v['prediction'] for v in j['predictions']}
            for c in C:
                items=[i for i in ids(h) if label(i)==c]
                cnt=Counter(pred[m,s,h][i] for i in items)
                groups={}
                for i in items:groups.setdefault(rec(i),[]).append(pred[m,s,h][i]==c)
                rows.append(dict(model=m,seed=s or 0,shape=h,target=c,correct=cnt[c],n=len(items),recordings=len(groups),
                    recording_mean=100*np.mean([np.mean(t) for t in groups.values()]),**{'to'+k:cnt[k] for k in C},source=rel(p)))
            if m in NN or m in OLD:
                train.append(dict(model=m,seed=s,shape=h,seconds=j['seconds'],train=100*j['train_accuracy'],test=100*j['n_correct']/j['n'],
                    **{f'loss_{i+1}':v['train_loss'] for i,v in enumerate(j['history'])}))
            if m in ('L8',J,W):
                for k,v in j['frontend_learned'].items():
                    for i,(init,end) in enumerate(zip(j['frontend_init'][k],v)):
                        params.append(dict(model=m,seed=s,shape=h,key=k,channel=i+1,init=init,end=end,delta=end-init))
            if m==W:
                l,u=[np.array(j['frontend_learned'][k]) for k in ['low','high']]
                top=0
                for i in np.argsort(l):
                    response=np.array(j['response'][i])
                    band=np.flatnonzero(response>=response.max()/np.sqrt(2))*5
                    sincs.append(dict(seed=s,shape=h,channel=i+1,low=l[i],high=u[i],bw=u[i]-l[i],peak_hz=5*response.argmax(),peak=response.max(),
                        measured_low=band.min(),measured_high=band.max(),gap=max(0,l[i]-top) if top else 0,overlap=max(0,min(top,u[i])-l[i]),
                        boundary=min(l[i]-20,21900-u[i],u[i]-l[i]-30)<.01))
                    top=max(top,u[i])
        if m not in OLD:save(R/m/'summary.json',dict(model=m,n=sum(v['n'] for v in refs),n_correct=sum(v['n_correct'] for v in refs),folds=refs))
    for name,v in [('逐格',rows),('训练',train),('参数移动',params),('实测频响',sincs)]:out(name,v)
    return pd.DataFrame(rows),pred
def adjust(p):
    vals=np.array(p);ix=np.argsort(vals)
    return np.minimum(1,np.maximum.accumulate(vals[ix]*np.arange(len(p),0,-1)))[np.argsort(ix)]
def describe(x,test=False):
    return dict(**prev.steel.calc(x,test),wins=sum(v>0 for v in x),ties=x.count(0),losses=sum(v<0 for v in x),**dict(zip(G,map(float,x))))
def scores(z):
    z['recall']=100*z.correct/z.n
    keys=['model','shape','target']
    cells=z.groupby(keys)[['recall','recording_mean']].mean().reset_index()
    out('录音等权',cells)
    for k,name in [('shape','逐板形'),('target','逐类'),('seed','种子')]:
        out(name,z.groupby(['model',k])[['recall','recording_mean']].mean().reset_index())
    mat=z.copy()
    for c in C:mat['to'+c]=100*mat['to'+c]/mat.n
    conf=mat.groupby(['model','target'])[['to'+c for c in C]].mean()
    out('混淆',conf.reset_index())
    score={};main=[]
    for m in allmodels():
        g=z[z.model==m]
        assert len(g)==36*len(seeds(m)) and g.n.sum()==2072*len(seeds(m))
        score[m]=[sum(Q(100*r.correct,r.n) for r in g[g['shape']==h].itertuples())/(4*len(seeds(m))) for h in G]
        a=cells[cells.model==m].sort_values('recall')
        v=float(sum(score[m])/9)
        assert abs(np.trace(conf.loc[m].values)/4-v)<1e-9 and len(a)==36
        main.append(dict(model=m,status=status(m),seeds=len(seeds(m)),score=v,recording=a.recording_mean.mean(),worst=a.iloc[0]['shape']+'/'+a.iloc[0].target,
            minimum=a.recall.min(),bottom3=a.recall.iloc[:3].mean(),**dict(a.groupby('target').recall.mean()),**describe(score[m])))
    out('主结果',main)
    return score,pd.DataFrame(main).set_index('model')
def compare(score,main,pred):
    rows=[];trans=[];limits=[];extra=[]
    def diff(a,b):return [u-v for u,v in zip(score[a],score[b])]
    for fam,pairs in FAM.items():
        for a,bm in pairs:
            x=diff(a,bm)
            row=dict(family=fam,left=a,right=bm,**describe(x,True))
            rows.append(row)
            for h,d in zip(G,x):
                check=Q()
                for c in C:
                    items=[i for i in ids(h) if label(i)==c]
                    for s in SEEDS:
                        left=pred[a,s,h];right=pred[bm,s if s in seeds(bm) else None,h]
                        cross=Counter((left[i]==c,right[i]==c) for i in items)
                        u,v=cross[True,False],cross[False,True]
                        check+=Q(100*(u-v),12*len(items))
                        other={'0.8':'1.0','1.0':'0.8'}.get(c)
                        trans.append(dict(left=a,right=bm,shape=h,target=c,seed=s,n=len(items),both=cross[True,True],neither=cross[False,False],
                            left_only=u,right_only=v,delta=100*(u-v)/len(items),left_swap=sum(left[i]==other for i in items),right_swap=sum(right[i]==other for i in items)))
                assert check==d
            if a=='L8' and bm in (L,J):
                costs={c:main.loc[a,c]-main.loc[bm,c] for c in C}
                for t in (1,2,3):
                    limits.append(dict(right=bm,line=t,estimate=row['estimate'],low=row['low'],high=row['high'],**costs,
                        passes=row['high']<=t and max(costs.values())<=5,worst_class=max(costs,key=costs.get),worst_shape=G[np.argmax(x)],max_loss=float(max(x))))
        for r,v in zip(rows[-len(pairs):],adjust([r['p'] for r in rows[-len(pairs):]])):r['holm']=v
    for r,v in zip(rows,adjust([r['p'] for r in rows])):r['holm7']=v
    assert all(a==b+c for a,b,c in zip(diff('L8',L),diff('L8',M),diff(M,L)))
    extra.append(dict(left='L8-F8',right=J+'-F8_lin',**describe([x-y for x,y in zip(diff('L8','F8'),diff(J,FIX))])))
    for a,bm in [('L8',A[0]),('leaf44',W),(L,J),*[(m,m+'__'+k) for m in FR for k in HEADS]]:
        extra.append(dict(left=a,right=bm,**describe(diff(a,bm))))
    out('配对',rows);out('转移',trans);out('参考线',limits);out('描述差',extra)
    t=pd.DataFrame(trans)
    for k in ['both','neither','left_only','right_only','left_swap','right_swap']:t[k]=100*t[k]/t.n
    out('转移等权',t.groupby(['left','right','target'])[['both','neither','left_only','right_only','left_swap','right_swap','delta']].mean().reset_index())
@torch.no_grad()
def formulas(folds):
    rows=[];terms=[];effects=[];errs=[]
    names=['D1','D2','D3','D4','E1','E2','E3','E4']
    for s,h in folds:
        for m in ['L8',M,L,J,FIX]:
            j=get(m,s,h)
            pred=j['predictions']
            x=np.array([v['readings'] for v in pred])
            z=np.array([v['logits'] for v in pred])
            y=labels(ids(h));base=z.argmax(1)
            meta0=dict(model=m,seed=s,shape=h)
            if m in ('L8',M,L):mu=np.array(read(O/'读数/L8'/str(s)/h/'audit.json')['mean'])
            head=run.ops.Head(8,4) if m in ('L8',M) else nn.Sequential(nn.BatchNorm1d(8,affine=False),nn.Linear(8,4))
            head.load_state_dict({k:torch.tensor(j['state']['head.'+k],dtype=t.dtype) for k,t in head.state_dict().items()})
            head.eval()
            def forward(v):return head(torch.tensor(v,dtype=torch.float32)).numpy().astype(float)
            raw=forward(x)
            np.testing.assert_allclose(raw,z,atol=1e-5,rtol=1e-5)
            if m in (L,J,FIX):
                scale=np.sqrt(np.array(j['bn']['running_var'])+j['eps'])
                coef=np.array(j['state']['head.1.weight'])/scale
                bias=np.array(j['state']['head.1.bias'])-coef@j['bn']['running_mean']
                check=x@coef.T+bias
                np.testing.assert_allclose(check,z,atol=1e-5,rtol=1e-5)
                assert np.array_equal(check.argmax(1),base)
                errs.append(dict(**meta0,error=abs(check-z).max()))
                for c,w,b0 in zip(C,coef,bias):
                    rows.append(dict(**meta0,target=c,**dict(zip(names,w)),bias=b0,scale=scale.tolist(),centres=j['frontend_learned']['centre_hz']))
                if m==L:
                    w=coef[1]-coef[2]
                    intercept=bias[1]-bias[2]+w@mu
                    vals=(x-mu)*w
                    np.testing.assert_allclose(vals.sum(1)+intercept,check[:,1]-check[:,2],atol=1e-10)
                    for i,v in zip(ids(h),vals):terms.append(dict(**meta0,id=i,target=label(i),intercept=intercept,**dict(zip(names,v))))
            if m in (J,FIX):continue
            for task,idx,c in [('H1',[2],1),('H2',[1,5],2)]:
                xx=contrasts(x,mu,idx,'contrast',.5)
                alt=forward(xx)
                gap=(alt[:,1]-alt[:,2])-(raw[:,1]-raw[:,2])
                if m==L:
                    np.testing.assert_allclose(gap,(xx-x)@w,atol=1e-5,rtol=1e-5)
                    errs[-1][task]=abs(gap-(xx-x)@w).max()
                mask=y==c
                new=alt.argmax(1)
                def delta(k):return int(sum(new[mask]==k)-sum(base[mask]==k))
                effects.append(dict(**meta0,task=task,target=C[c],n=sum(mask),original=sum(base[mask]==c),changed=sum(new[mask]==c),delta=100*delta(c)/sum(mask),
                    swap=100*delta(3-c)/sum(mask),margin=gap[mask].mean()))
    for name,r in [('线性公式',rows),('贡献',terms),('干预',effects),('公式误差',errs)]:tab('分类头/'+name,r)
    summary=[]
    for (m,k),g in pd.DataFrame(effects).groupby(['model','task']):
        for col in ('delta','swap','margin'):
            vals=g.groupby('shape')[col].mean().loc[G].tolist()
            summary.append(dict(model=m,task=k,metric=col,**describe(vals)))
    out('干预摘要',summary)
def stats():
    torch.set_num_threads(1)
    z,pred=counts()
    score,main=scores(z)
    compare(score,main,pred)
    formulas(ORDER)
    print(main[['score','minimum']])
def diagnostics():
    steps=[];limits=[];waves=[];readout=[];mov=[]
    cfg=run.config('steel','route_0',ex.OVERRIDES)
    for s,h in ORDER:
        paired(s,h)
        for m in NN:
            j=valid(m,s,h)
            steps.append(dict(model=m,seed=s,shape=h,n_train=j['n_train'],steps=j['steps'],head=j['head_initial'],order=j['order_sha'],draws=j['draw_sha'],
                clean_change=j.get('clean_change'),first_grad=j['first_grad'],optimizer=j['optimizer'],finite=j['grad_finite'],seconds=j['seconds'],ended=j['ended']))
            if m==W:
                for name,key in [('leaf44','leaf_quantiles'),(W,'quantiles')]:
                    for q,(snr,tilt,real) in zip([0,.25,.5,.75,1],j[key]):
                        waves.append(dict(model=name,seed=s,shape=h,quantile=q,snr=snr,tilt=tilt,actual=real))
        for m in FR:
            if s!=42 and m in ('F8','P8'):continue
            seed=s if m in ('L8','band_stats') else 0
            a=read(O/'读数'/m/str(seed)/h/'audit.json')
            readout.append(dict(model=m,seed=seed,shape=h,error=max(a['errors']),level={'L8':'features+logits+pred','band_stats':'independent formula'}.get(m,'features, three seeds')))
        x,y=[get(m,s,h) for m in ('L8',J)]
        for field,kind in zip(['centre_hz','width_oct','start_s','length_s'],['centre','width','start','length']):
            lo,hi=cfg[kind+'_bounds']
            for i,(t,u,v) in enumerate(zip(x['frontend_init'][field],x['frontend_learned'][field],y['frontend_learned'][field])):
                mov.append(dict(seed=s,shape=h,channel=i+1,field=field,initial=t,L8=u,joint=v,difference=v-u,lower=lo,upper=hi,
                    joint_boundary=bool(np.isclose(v,[lo,hi],rtol=1e-6).any()),L8_boundary=bool(np.isclose(u,[lo,hi],rtol=1e-6).any())))
    tab('审计/训练核验',steps);tab('审计/波形增广',waves);tab('审计/回放',readout);out('同通道与触界',mov)
    peaks=pd.read_csv(O/'经典/峰诊断.csv')
    hist=Counter()
    for v in peaks.bins:
        bins=json.loads(v)
        assert all(100<=hz[k]<=21000 for k in bins) and all(k>=3 for k in np.diff(bins))
        hist.update(bins)
    save(O/'审计/峰核验.json',dict(missing=int(peaks.missing.sum()),total=len(peaks)*8,duplicate=0,first_bin=min(hist),last_bin=max(hist),boundary_bins=[hist[3],hist[487]]))
    old=pd.read_csv(REF/'L8.csv.gz')
    e=pd.read_csv(O/'分类头/干预.csv',dtype={'target':str})
    for r in e[e.model=='L8'].itertuples():
        v=old[(old.seed==r.seed)&(old.shape_id==r.shape)&(old.truth==C.index(r.target))]
        k='D_3_50' if r.task=='H1' else 'DE_2_50'
        assert (v.base==v.truth).sum()==r.original and (v[k]==v.truth).sum()==r.changed
def report():
    from plan8_plot import figures
    from plan8_report import REPORT,text_report
    from plan8_verify import audit
    extra_checks()
    diagnostics()
    figures()
    content=text_report()
    tmp=REPORT.with_suffix('.tmp')
    tmp.write_text(content,encoding='utf8')
    tmp.replace(REPORT)
    checks=audit()
    assert REPORT.read_text(encoding='utf8')==text_report()
    files=[REPORT,*D.glob('plan8*.py'),*[p for p in O.rglob('*') if p.is_file() and p.name not in ('验收.json','文件哈希.json')]]
    save(O/'文件哈希.json',dict(files={rel(p):digest(p) for p in files}))
    save(O/'验收.json',dict(checked=now(),checks=checks,manifest=digest(O/'文件哈希.json'),count=len(files)))
    print(checks)
def verify():
    from plan8_verify import audit
    from plan8_report import REPORT,text_report
    acceptance=read(O/'验收.json')
    assert acceptance['manifest']==digest(O/'文件哈希.json')
    files=read(O/'文件哈希.json')['files']
    assert len(files)==acceptance['count']
    for k,v in files.items():assert digest(ROOT/k)==v,k
    assert audit()==acceptance['checks']
    assert REPORT.read_text(encoding='utf8')==text_report()
    assert upstream()==checked()['sources']
    print('verified',now(),acceptance)
def extra_checks():
    run.seed_everything(42)
    q=Sinc().double().cuda()
    x=torch.randn(2,7552,device='cuda',dtype=torch.double)
    def obj():return q(x).square().mean()
    grad=torch.autograd.grad(obj(),(q.a,q.b))
    audit=[]
    with torch.no_grad():
        for name,v,g in zip(['a','b'],[q.a,q.b],grad):
            for i in (0,10,20,30,39):
                initial=v[i].clone()
                eps=1e-7
                v[i]=initial+eps;u=float(obj())
                v[i]=initial-eps;l=float(obj())
                v[i]=initial
                fd=(u-l)/(2*eps)
                np.testing.assert_allclose(float(g[i]),fd,rtol=1e-4,atol=1e-4)
                audit.append(dict(parameter=name,channel=i+1,analytic=float(g[i]),numerical=fd))
    tab('审计/数值梯度',audit)
    x=np.ones(513)*1e-4
    x[np.arange(5,55,5)]=1
    np.testing.assert_allclose(2**peak(x)[::3]*1000,hz[5:45:5])
    j=archive('L8',42,H)
    wrong=archive('L8',42,G[0])
    def check(j):
        assert j['fold']==H and j['seed']==42 and j['fold_training_ids_sha256']==f.hash_ids(train_ids([H]))
        assert j['frontend_learned']==archive('L8',42,H)['frontend_learned']
    check(j)
    try:check(dict(j,frontend_learned=wrong['frontend_learned']))
    except AssertionError:pass
    else:raise AssertionError('wrong frontend accepted')
    save(O/'审计/附加测试.json',dict(ties='first eight of ten',wrong_frontend='rejected',date=now()))

