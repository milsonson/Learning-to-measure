"""Fixed held-out readings. No scores from mismatched heads."""
from plan7_stats import *
EXPRS=['log','sqrt','power','identity']
DB=[-12,-6,0,6,12]
def compress(x,k,a):
    if k=='identity':return x
    y=x+1e-10
    if k=='log':return np.log(y)
    return y**(.5 if k=='sqrt' else a)
def measure(x,ref,w,t,k,a,g=1):
    y=compress(g*x,k,a);mean=(w*y).sum(-1)
    dt=t-(w*t).sum(-1,keepdims=True)
    dy=y-mean[...,None]
    cov=(w*dy*dt).sum(-1)
    vt=(w*dt**2).sum(-1);vy=(w*dy**2).sum(-1)
    slope=cov/vt
    r2=cov**2/(vt*np.where(vy>1e-20,vy,np.nan))
    return np.stack([slope,mean-compress(g*ref[:,None],k,a)],1),r2
def power():
    z=csv('普通/参数边界')
    rows=[]
    for i,band in [(3,'gaussian'),(5,'rectangle'),(8,'cosine')]:
        m=ALL[2*i]
        for s,h in FOLDS:
            p=source(m,s,h);j=read(p)
            init=j['frontend_init']['alpha'][0];a=j['frontend_learned']['alpha'][0]
            c=z[(z.candidate==m)&(z.seed==s)&(z['shape']==h)]
            assert init==.5 and .1<=a<=1 and abs(c.alpha.item()-a)<1e-9 and len(j['loss'])==j['epochs']==40
            rows.append(dict(route=m,band=band,seed=s,shape=h,initial=init,alpha=a,outside=False,source=rel(p)))
    df=pd.DataFrame(rows);tab('log/幂指数',df)
    groups=[]
    for col in [['band'],['shape'],['seed'],['band','shape'],['band','seed']]:
        for values,v in df.groupby(col):
            groups.append(dict(**dict(zip(col,values)),n=len(v),**dict(zip(['minimum','q1','median','q3','maximum'],np.quantile(v.alpha,[0,.25,.5,.75,1])))))
    tab('log/指数汇总',groups)
    return {(r.seed,r.shape):r.alpha for r in df[df.band=='gaussian'].itertuples()}
def synthetic():
    t=np.arange(52)*128/44100
    w=np.ones((1,1,52))/52
    e=2*np.exp(-50*t)
    rows=[]
    for curve,x in [('single',e),('double',e+.5*np.exp(-10*t)),('floor',e+.02)]:
        for k in EXPRS:
            y,r=measure(x[None,None],np.array([3]),w,t,k,.25)
            gain,_=measure(x[None,None],np.array([3]),w,t,k,.25,10**1.2)
            if curve=='single' and k=='log':
                assert abs(y[0,0,0]+50)<1e-5 and abs(r.item()-1)<1e-12
            rows.append(dict(curve=curve,expr=k,slope=y[0,0,0],R2=r.item(),D_change=abs(gain-y)[0,0,0],E_change=abs(gain-y)[0,1,0]))
    tab('log/合成衰减',rows)
@torch.no_grad()
def physical(a,m,s,h):
    j=b.paired(m,s,h)
    net=f.restore(a,j) if m=='L8' else original('steel','route_0_frozen',a.data,ex.OVERRIDES).cuda().eval()
    assert run.snapshot(net)==j['frontend_learned']
    front=net.frontend
    tr=ix(a,train_ids([h]));te=ix(a,ids(h))
    data=a.data
    replay=[]
    for i in range(0,len(te),32):
        idx=te[i:i+32]
        replay.extend(front(data['x'][idx].float(),data['fit_mask'][idx].float()).tolist())
    if m=='L8':
        archived=np.array([v['readings'] for v in j['predictions']])
        err=abs(archived-replay).max()
        assert err<1e-5,err
    else:err=None
    w=front.fit.window(front.t)[None,:,16:].cpu().numpy().astype(float)
    w/=w.sum(-1,keepdims=True)
    t=front.t[16:].cpu().numpy().astype(float)
    bank=front.band.weights(front.freqs)
    curves=[];flash=[]
    for idx in np.array_split(np.r_[te,tr],16):
        x=data['x'][idx,16:].float()
        curves.append(torch.einsum('btf,kf->bkt',x,bank).cpu().numpy())
        flash.append(x[:,0].sum(-1).cpu().numpy())
    x=np.concatenate(curves).astype(float);ref=np.concatenate(flash).astype(float)
    check=measure(x[:len(te)],ref[:len(te)],w,t,'log',.5)[0].reshape(-1,8)
    np.testing.assert_allclose(check,replay,rtol=2e-5,atol=.0003)
    return x,ref,w,t,err,float(abs(check-replay).max())
def aggregate(frame,keys,cols):
    group=['layout','seed','shape','target',*keys]
    rec=frame.groupby([*group,'recording'])[cols].mean()
    df=rec.groupby(group).mean().reset_index()
    df['recordings']=rec.groupby(group).size().values
    return df
def steel_log(a,alphas):
    fit=[];gain=[];audit=[];counter=[]
    for m in ('L8','F8'):
        for s,h in FOLDS:
            x,ref,w,t,err,off=physical(a,m,s,h)
            held=ids(h);n=len(held);alpha=alphas[s,h]
            base=dict(layout=m,seed=s,shape=h)
            key=dict(**base,target=[PANEL[i]['thickness'] for i in held],recording=[a.groups[i] for i in held])
            res={k:measure(x,ref,w,t,k,alpha) for k in EXPRS}
            ok=np.logical_and.reduce([np.isfinite(r[:n]) for _,r in res.values()])
            for other in EXPRS[1:]:
                gap=np.nanmean(np.where(ok,res['log'][1][:n]-res[other][1][:n],np.nan),axis=1)
                for c in C:
                    idx=np.array([i for i,name in enumerate(held) if PANEL[name]['thickness']==c])
                    worst=idx[np.argmin(gap[idx])]
                    counter.append(dict(**base,target=c,other=other,n=len(idx),lower=int((gap[idx]<0).sum()),
                        min_diff=gap[worst],worst_id=held[worst],source=rel(b.path(m,s,h))))
            for k,(v,r) in res.items():
                sd=v[n:].std(0)
                audit.append(dict(**base,expr=k,alpha=alpha,archive_error=err,offline_error=off,missing=int((~np.isfinite(r[:n])).sum()),
                    paired_missing=int((~ok).sum()),zero_sd=int((sd==0).sum()),sd=sd.tolist(),source=rel(b.path(m,s,h))))
                fit.append(pd.DataFrame(dict(**key,expr=k,R2=np.nanmean(np.where(ok,r[:n],np.nan),1),
                    negative=np.nanmean(np.where(ok,v[:n,0]<0,np.nan),1))))
                for db in DB:
                    y,_=measure(x[:n],ref[:n],w,t,k,alpha,10**(db/10))
                    diff=abs(y-v[:n])
                    if db==0:assert diff.max()==0
                    normalized=diff/np.where(sd>0,sd,np.nan)
                    gain.append(pd.DataFrame(dict(**key,expr=k,db=db,D_abs=diff[:,0].mean(1),E_abs=diff[:,1].mean(1),
                        D=np.nanmean(normalized[:,0],1),E=np.nanmean(normalized[:,1],1))))
            if h==FOLDS[0][1]:print('log',m,s,err,off,flush=True)
    tab('log/回放',audit);tab('log/反例',counter)
    fits=aggregate(pd.concat(fit),['expr'],['R2','negative'])
    gains=aggregate(pd.concat(gain),['expr','db'],['D_abs','E_abs','D','E'])
    tab('log/钢板拟合',fits);tab('log/增益检查',gains)
    out=[]
    for db,df,cols in [('base',fits,['R2','negative']),*[(db,gains[gains.db==db],['D','E']) for db in DB]]:
        for m,z in df.groupby('layout'):
            for col in cols:
                values=z.groupby(['shape','expr'])[col].mean().unstack().loc[G]
                for k in EXPRS:
                    for sign in (['raw'] if k=='log' else ['raw','log-minus']):
                        v=values[k] if sign=='raw' else values.log-values[k]
                        out.append(dict(layout=m,db=db,metric=col,expr=k,direction=sign,**steel.calc(v),**v.to_dict()))
    tab('log/板形区间',out)
    comparisons=fits.groupby(['layout','shape','target','expr']).R2.mean().unstack()
    for expr in EXPRS[1:]:comparisons['log-minus-'+expr]=comparisons['log']-comparisons[expr]
    tab('log/分厚度',comparisons.reset_index())

@torch.no_grad()
def prism_log():
    run.seed_everything(42)
    cfg=run.config('prism','route_0');fs=441
    front=run.PrismFrontEnd(cfg,fs,False).double().eval()
    assert cfg['lock']=='marginal'
    rows=[];archive={}
    t=torch.arange(fs*14,dtype=torch.float64)/fs
    noise=torch.randn(2,len(t),dtype=torch.float64)
    for speed,case in [(.5,'clean'),(1.,'clean'),(2.,'clean'),(.32,'edge'),(1.,'noisy'),(1.,'even')]:
        phase=2*np.pi*speed*t
        amps={i:(.22 if i==6 else .035) for i in range(1,13)}
        if case=='even':amps={i:v for i,v in amps.items() if i%2==0}
        wave=1+sum(v*torch.cos(phase*i+.13*i) for i,v in amps.items())
        z=torch.stack([wave,torch.zeros_like(t)])
        if case=='noisy':z+=2*noise
        gains=torch.tensor([1.,.25,4.],dtype=t.dtype)
        x=z[None]*gains[:,None,None]
        env,two,comb=front.spectra(x)
        post=front.rotation.log_posterior(comb,front.modulation.sample).exp()
        point=front.rotation(comb,front.modulation.sample)
        correct=torch.full_like(gains,speed)
        er=front.envelope_orders(env,correct)
        sr=front.sidebands(two,correct,two[:,0])
        c=front.rotation.candidates
        for i,g in enumerate(gains):
            rows.append(dict(kind='synthetic',case=case,hz=speed,gain=float(g),fft_step=fs/cfg['n_fft'],duration=14,
                peak_hz=float(env[i].argmax())*fs/cfg['n_fft'],order=cfg['ratios'][int(er[i].argmax())],
                side_order=cfg['ratios'][int(sr[i,:48].argmax())],D_env=float(abs(er[i]-er[0]).max()),
                D_side=float(abs(sr[i]-sr[0]).max()),env6=float(er[i,11]),side6=float(sr[i,11]),point=float(point[i]),
                MAP=float(c[post[i].argmax()]),top_mass=float(post[i].max()),mass_near=float(post[i,(c/speed).log().abs()<.05].sum()),
                posterior_TV=float((post[i]-post[0]).abs().sum()/2)))
    for m in [L8,F8]:
        summary=read(RP/model(m)/'summary.json')
        for r in summary['folds']:
            s,h=r['seed'],r['group']
            p=RP/model(m)/f'seed_{s}'/h/'result.json';j=read(p)
            archive[rel(p)]=digest(p)
            assert j['n_correct']==r['n_correct'] and j['n']==r['n']
            diagnostic=j['order_diagnostics']
            ref=np.array([v['reference_hz'] for v in diagnostic])
            mode=np.array([v['map_hz'] for v in diagnostic])
            point=np.array(j['rotation_hz_test'])
            good=abs(np.log(point/ref))<.05
            assert abs(good.mean()-j['rotation_within_5pct']['test'])<1e-7
            rows.append(dict(kind='recordings',case=m,seed=s,gear=h,lr=lr(m),n=j['n'],point_correct=int(good.sum()),
                map_correct=int((abs(np.log(mode/ref))<.05).sum()),class_correct=r['n_correct'],source=rel(p)))
    tab('log/棱柱核验',rows)
    df=pd.DataFrame(rows)
    z=df[df.kind=='recordings']
    groups=[]
    for col in ('point_correct','map_correct','class_correct'):
        scores=z.groupby(['gear','case'])[col].sum().unstack().loc[GEAR].div(3*prism.w,axis=0)*100
        for k,v in [(L8,scores[L8]),(F8,scores[F8]),('learned-minus-frozen',scores[L8]-scores[F8])]:
            groups.append(dict(metric=col,method=k,**prism.calc(v),**v.to_dict()))
    tab('log/转频区间',groups)
    return archive
def log():
    locked();start=perf_counter()
    a=data7();t=perf_counter()
    synthetic();steel_log(a,power());t2=perf_counter()
    archive=prism_log()
    write(OUT/'log/核验记录.json',dict(ended=now(),rebuild=a.audit,wall_pre=t-start,steel_forward_analysis=t2-t,
        prism=perf_counter()-t2,archive=archive,code=digest(D/'plan7_log.py')))

