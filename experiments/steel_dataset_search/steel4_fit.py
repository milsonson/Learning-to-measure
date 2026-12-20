"""One shared training adapter for ordinary and double-exclusion fits."""
from steel4_base import *
from torch.optim.optimizer import register_optimizer_step_pre_hook
from unittest.mock import patch
import steel_cached as dx
import math,traceback

def identity(a,m,s,held):
    tr=train_ids(held)
    return dict(candidate=m,model=model(m),seed=s,excluded=sorted(held),config=cfg(m),epochs=40,head_lr=.003,
        frontend_lr=lr(m),frontend_mode=m.split('/')[1],n_train=len(tr),train_hash=f.hash_ids(tr),env=a.identity,
        key=a.key,common_ms=a.data['common_window_ms'],training_fingerprint=P['training_fingerprint'],panel=P['fixed_panel'])
def brief(rows):
    return [{k:r[k] for k in ('id','target','prediction','readings','logits')} for r in rows]
def fit(a,m,s,held,eval_shape):
    meta=identity(a,m,s,held)
    tr=ix(a,train_ids(held));te=ix(a,ids(eval_shape))
    run.seed_everything(s)
    initial=run.build('steel',model(m),a.data,ex.OVERRIDES).cuda()
    rng=torch.cuda.get_rng_state()
    start=perf_counter()
    batches=[];rates=[]
    original=dx._nuisance
    def nuisance(*args):
        chosen=sys._getframe(1).f_locals['chosen']
        batches.append(chosen.numpy())
        return original(*args)
    def observe(opt,args,kw):
        gs=opt.param_groups
        if not rates:
            assert len(gs)==(1 if frozen(m) else 2)
            assert gs[0]['weight_decay']==.001
            if not frozen(m):assert gs[1]['weight_decay']==0
            assert all(t.grad is not None and torch.isfinite(t.grad).all() for g in gs for t in g['params'])
        rates.append([g['lr'] for g in gs])
    with patch.object(dx,'_nuisance',nuisance),register_optimizer_step_pre_hook(observe):
        j,net=run.train_fold('steel',model(m),a.data,tr,te,seed=s,epochs=40,frontend_lr=lr(m),
            device=f.p.DEVICE,overrides=ex.OVERRIDES,track_test_history=False,keep_singleton_tail=True)
    steps=math.ceil(len(tr)/32)
    assert len(batches)==len(rates)==40*steps and len(j['history'])==40
    seq=np.concatenate(batches).reshape(40,-1)
    assert np.all(np.sort(seq,axis=1)==np.sort(tr)[None,:])
    assert all(2<=len(x)<=32 for x in batches)
    peaks=np.max(rates,axis=0).tolist()
    np.testing.assert_allclose(peaks,[.003] if frozen(m) else [.003,.001],rtol=1e-5)
    assert j['frontend_trainable_parameters']==front_n(m)
    changes={}
    for k,t in net.named_parameters():
        if t.requires_grad:assert t.grad is not None and torch.isfinite(t.grad).all(),k
        else:assert t.grad is None
        changes[k]=float((t-dict(initial.named_parameters())[k]).detach().abs().max())
    assert all(v>0 for k,v in changes.items() if k.startswith('head.'))
    front=[v for k,v in changes.items() if k.startswith('frontend.')]
    assert (max(front)==0)==frozen(m)
    assert j['frontend_init']==run.snapshot(initial)
    if frozen(m):
        assert all(z['frontend']==j['frontend_init'] for z in j['history'])
        if index(m) in [3,5,8]:assert j['frontend_learned']['alpha']==[.5]
    net.eval()
    w,half=layout(net.frontend)
    loss=[q['train_loss'] for q in j['history']]
    assert np.isfinite(loss).all() and np.isfinite(list(changes.values())).all()
    edges={}
    for k,v in net.frontend.named_modules():
        if isinstance(v,run.ops.LogParam):
            lo,hi=v.bounds
            val=v().detach().cpu().numpy()
            assert (val>=lo-1e-6).all() and (val<=hi+1e-3).all()
            edges[k]=int((np.minimum(abs(val/lo-1),abs(val/hi-1))<1e-5).sum())
    rows=brief(f.trace(net,a.data,te))
    assert len(rows)==len(te) and all(all(r[k]==v for k,v in q.items()) for r,q in zip(rows,j['predictions'],strict=True))
    assert np.isfinite([r['logits']+r['readings'] for r in rows]).all()
    meta.update(steps=len(rates),actual_peaks=peaks,order_sha=sha256(seq.tobytes()).hexdigest(),
        rng_before=sha256(rng.numpy().tobytes()).hexdigest(),rng_after=sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(),
        train_seconds=perf_counter()-start,ended=now(),edges=edges)
    return meta,net,rows,dict(changes=changes,loss=loss,half=half,frontend_init=j['frontend_init'],frontend_learned=j['frontend_learned'])
@torch.no_grad()
def train_stats(a,net,tr):
    x=torch.cat([net.frontend(a.data['x'][q].float(),a.data['fit_mask'][q].float()) for q in np.array_split(tr,20)]).cpu().numpy().astype(float)
    assert np.isfinite(x).all()
    return x.mean(0).tolist(),x.std(0).tolist()
def state(mod):
    return {k:v.tolist() for k,v in mod.state_dict().items()}
def restore_head(j):
    head=run.ops.Head(8,4).cuda()
    head.load_state_dict({k:torch.tensor(j['head'][k],dtype=v.dtype) for k,v in head.state_dict().items()})
    return head.eval()
def valid(j,meta):
    if any(j.get(k)!=v for k,v in meta.items()):raise ValueError('incompatible fit identity')
    assert j['complete'] and j['steps']==40*math.ceil(j['n_train']/32)
def ordinary(a,m,s,h):
    dest=path(m,s,h)
    assert m in NEW
    if dest.exists():
        j=read(dest)
        valid(j,identity(a,m,s,[h]))
        assert j['n']==len(ids(h)) and j['test_hash']==f.hash_ids(ids(h))
        return False
    start=perf_counter()
    meta,net,rows,extras=fit(a,m,s,[h],h)
    mean,sd=train_stats(a,net,ix(a,train_ids([h])))
    j=dict(**meta,**extras,fold=h,scene='steel',n=len(rows),n_correct=sum(r['target']==r['prediction'] for r in rows),
        predictions=rows,test_hash=f.hash_ids(ids(h)),mean=mean,sd=sd,head=state(net.head),complete=True,
        seconds=perf_counter()-start)
    write(dest,j)
    print('OK',m,s,h,round(j['seconds'],2),now(),flush=True)
    return True
def worker(part,count,first):
    a=session()
    assert read(AUD/'预检.json')['key']==a.key
    if not first:
        for m in NEW:valid(read(path(m,*FOLDS[0])),identity(a,m,FOLDS[0][0],[FOLDS[0][1]]))
    jobs=[(m,s,h) for m in NEW for s,h in (FOLDS[:1] if first else FOLDS[1:])]
    for m,s,h in jobs[part::count]:
        try:ordinary(a,m,s,h)
        except Exception:
            write(AUD/'异常'/f'{model(m)}_{s}_{h}.json',dict(when=now(),error=traceback.format_exc()))
            raise
if __name__=='__main__':worker(int(sys.argv[1]),int(sys.argv[2]),'pilot' in sys.argv)
