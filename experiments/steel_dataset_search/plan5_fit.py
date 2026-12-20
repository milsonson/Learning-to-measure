from plan5_base import *
from torch.optim.optimizer import register_optimizer_step_pre_hook
import sys,math
def config(m):
    lr,phase=settings(m)
    override=run.band_overrides(run.steel_band_plan('4n',phase))
    cfg=run.config('steel','route_0',override)
    base=run.config('steel','route_0',ex.OVERRIDES)
    assert {k for k in base if cfg[k]!=base[k]}==({'centre_init'} if phase!=.5 else set())
    np.testing.assert_allclose(cfg['centre_init'],override['centre_init'])
    return override,json.loads(json.dumps(cfg))
def check(a,m,s,h):
    lr,phase=settings(m)
    rec=read(OUT/'预检.json')
    assert rec['complete'] and rec['env']==a.identity and rec['settings']==digest(PARAM)
    return dict(model=m,scene='steel',seed=s,fold=h,epochs=40,route='route_0',head_lr=.003,frontend_lr=lr,
        frontend_mode='learned',phase=phase,training_snapshot='mix_c',fixed_panel=rec['data'],training_fingerprint=rec['pool'],
        fold_training_ids_sha256=f.hash_ids(f.ids(h)),test_ids_sha256=f.hash_ids([i for i in PANEL if PANEL[i]['shape']==h]),
        environment_sha256=a.identity,source=[digest(Path(__file__)),digest(D/'plan5_base.py'),digest(PARAM)],
        config=config(m)[1],batch=32,keep_singleton_tail=True,track_test_history=False)
@torch.no_grad()
def primary(net,a,tr,te):
    def readout(ii):
        return net.frontend(a.data['x'][ii].float(),a.data['fit_mask'][ii].float())
    mu=torch.cat([readout(q) for q in np.array_split(tr,20)]).mean(0)
    res=[]
    for k in range(0,len(te),32):
        z=readout(te[k:k+32])
        for i in (2,6):
            d=z[:,i+1]-z[:,i]-(mu[i+1]-mu[i])
            z[:,i]+=d/4
            z[:,i+1]-=d/4
        res.extend(net.head(z).tolist())
    return res
def train(a,m,s,h):
    dest=path(m,s,h)
    meta=check(a,m,s,h)
    if dest.exists():
        j=paired(m,s,h)
        assert j['complete'] and all(j[k]==v for k,v in meta.items())
        return j
    tr,te=f.indices(a,h)
    override,cfg=config(m)
    t=perf_counter()
    run.seed_everything(s)
    initial=run.build('steel','route_0',a.data,override).cuda()
    rates=[]
    def observe(opt,args,kw):
        rates.append([g['lr'] for g in opt.param_groups])
    with register_optimizer_step_pre_hook(observe):
        j,net=run.train_fold('steel','route_0',a.data,tr,te,seed=s,epochs=40,frontend_lr=settings(m)[0],
                  device=f.p.DEVICE,overrides=override,track_test_history=False,keep_singleton_tail=True)
    assert len(rates)==40*math.ceil(len(tr)/32)
    peak=np.max(rates,0)
    np.testing.assert_allclose(peak,[.003,settings(m)[0]],rtol=1e-5)
    assert len(j['history'])==40 and j['frontend_trainable_parameters']==16
    assert j['frontend_init']==run.snapshot(initial)
    if settings(m)[1]==.5:assert j['frontend_init']==read(path('L8',s,h))['frontend_init']
    assert all(not torch.equal(x,y) for x,y in zip(net.head.parameters(),initial.head.parameters()))
    for epoch in j['history']:
        if not math.isfinite(epoch['train_loss']):raise FloatingPointError(str(epoch['epoch']))
        for k,u in zip(['centre_hz','width_oct','start_s','length_s'],['centre','width','start','length']):
            lo,hi=cfg[u+'_bounds']
            assert all(lo-1e-5<=x<=hi+1e-3 for x in epoch['frontend'][k])
    w=net.frontend.band.weights(net.frontend.freqs)
    assert (w>=0).all() and torch.allclose(w.sum(-1),torch.ones_like(w[:,0]))
    rows=f.trace(net,a.data,te)
    assert all(all(x[k]==v for k,v in y.items()) for x,y in zip(rows,j['predictions'],strict=True))
    if m in INIT:
        for v,z in zip(rows,primary(net,a,tr,te),strict=True):v['half34']=z
    sec=perf_counter()-t
    j.update(**meta,actual_peak_head_front=peak.tolist(),steps=len(rates),n_train=len(tr),predictions=rows,
        common_window_ms=a.data['common_window_ms'],seconds=sec,complete=True)
    write(dest,j)
    print('OK',m,s,h,round(sec,2),len(rates),peak,flush=True)
    return j
def work(index,total,first):
    pin()
    a=s4.session()
    if not first:
        for m in NEW:assert train_verify(a,m,*FOLDS[0])['complete']
    jobs=[(m,s,h) for m in NEW for s,h in (FOLDS[:1] if first else FOLDS[1:])]
    for m,s,h in jobs[index::total]:
        try:train(a,m,s,h)
        except FloatingPointError as exc:
            write(path(m,s,h).with_name('failure.json'),dict(**check(a,m,s,h),complete=False,error=str(exc)))
            print('NUMERICAL FAILURE',m,s,h,exc,flush=True)
def train_verify(a,m,s,h):
    j=paired(m,s,h)
    assert j['complete'] and all(j[k]==v for k,v in check(a,m,s,h).items())
    return j
if __name__=='__main__':work(int(sys.argv[1]),int(sys.argv[2]),'pilot' in sys.argv)
