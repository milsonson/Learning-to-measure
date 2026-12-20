import os
os.environ["OMP_NUM_THREADS"]="1"
from plan4_guard import D, ROOT, OUT, digest, read, write, verify
import plan3_fit as p
from plan3_fit import run, ex, torch, np, PANEL, SHAPES, M, hash_ids
from unittest.mock import patch
from time import perf_counter
import json

torch.set_num_threads(1)
BASE='L8'
MODELS=[BASE,*run.PANEL4]
SLOTS='D1 D2 D3 D4 E1 E2 E3 E4'.split()
C=ex.CLASSES
POOL=p.POOLS[M]
FOLDS=[(s,h) for s in ex.SEEDS for h in ['110x70',*sorted(set(SHAPES)-{'110x70'})]]
RESULT=D/'plan4/results_mix_c'/ex.ARM
def path(m,s,h):
    return RESULT/m/f'seed_{s}'/h/'result.json'
def mask(m):
    return [(run.PANEL4.get(m,255)>>i)&1 for i in range(8)]
def ids(h):
    return p.split(POOL,h)
def model(m):
    return 'route_0' if m==BASE else m
def session():
    verify()
    old=read(D/'diagnostics/plan3/训练池.json')
    assert POOL==old['ids'][M] and len(POOL)==1965 and len({PANEL[i]['recording'] for i in POOL})==108
    assert old['panel']==p.MAN['fingerprint']=='f84305ec5c3a838d02388341ba5e2c9859f64c2a482870d38edde053f8195180'
    with patch.object(p,'DIAG',OUT), patch.object(p.dx.paths,'spec_cache',return_value=OUT/'scratch/spec.pt'):
        a=p.Session()
    assert a.fps[M]==old['fingerprints'][M]=='2463ca7920ffeedc5c5dfde2e05e4603b917683b32147764701434ab65e5d42e'
    assert a.data['x'].shape[1:]==(68,513)
    env=a.env
    for f in ('plan4_fit.py','plan4_guard.py'):
        env['sha256'][(D/f).relative_to(ROOT).as_posix()]=digest(D/f)
    a.key=hash_ids(env)
    write(OUT/'运行环境'/f'{a.key}.json',dict(env=env,training={h:ids(h) for h in SHAPES}))
    return a

def compare(j,old):
    diffs={}
    def check(k,x,y):
        x,y=np.asarray(x),np.asarray(y)
        d=abs(x-y)
        diffs[k]=[float(d.max()),float((d/np.maximum(abs(y),1e-30)).max())]
        np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-5,err_msg=k)
    for key in ('frontend_learned','batchnorm'):
        for k,v in old[key].items():
            check(key+'.'+k,j[key][k],v)
    pairs=list(zip(j['predictions'],old['predictions'],strict=True))
    for x,y in pairs:
        assert all(x[k]==y[k] for k in ('id','target','prediction')), (x['id'],y['id'])
    for k in ('logits','readings','standardised'):
        subset=[(x[k],y[k]) for x,y in pairs if k in y]
        if subset:
            check(k,*zip(*subset))
    return dict(max_abs_rel=diffs,stored=sum('readings' in y for x,y in pairs))

def indices(a,h):
    tr=np.array([a.index[i] for i in ids(h)])
    te=np.array([a.index[i] for i in PANEL if PANEL[i]['shape']==h])
    assert not {a.groups[i] for i in ids(h)} & {a.groups[a.data['ids'][i]] for i in te}
    return tr,te

@torch.no_grad()
def trace(net,data,te):
    net.eval()
    rows=[]
    for start in range(0,len(te),32):
        ii=te[start:start+32]
        x=data['x'][ii].float()
        valid=data['mask' if net.frontend.reliable else 'fit_mask'][ii].float()
        r=net.frontend(x,valid)
        z=net.head.standardise(r)
        l=net.head.mlp(z)
        for i,y,b,u,v,w in zip(ii,l.argmax(1).tolist(),l.softmax(1).tolist(),l.tolist(),r.tolist(),z.tolist()):
            rows.append(dict(id=data['ids'][i],target=C[data['y'][i]],prediction=C[y],
                             probability=b,logits=u,readings=v,standardised=w))
    return rows

def restore(a,j):
    net=run.build('steel',model(j['model']),a.data,ex.OVERRIDES).cuda()
    if net.frontend.reliable:
        for k in ['template','ratio']:
            net.frontend.register_buffer(k,torch.tensor(j['state']['frontend.'+k],device='cuda'))
    net.load_state_dict({k:torch.tensor(v,dtype=t.dtype) for k,t in net.state_dict().items() for v in [j['state'][k]]})
    return net.eval()

def fit(a,m,s,h,resume=False,repro=False):
    out=path(m,s,h)
    tr,te=indices(a,h)
    cfg=json.loads(json.dumps(run.config('steel',model(m),ex.OVERRIDES)))
    meta=dict(model=m,seed=s,fold=h,environment_sha256=a.key,fold_training_ids_sha256=hash_ids(ids(h)),
              fixed_panel=p.MAN['fingerprint'],training_fingerprint=a.fps[M],training_snapshot=M,
              n_train=len(tr),epochs=40,frontend_lr=.001,head_lr=.003,frontend_mode='learned',config=cfg,
              mask=mask(m),dimensions=sum(mask(m)),common_window_ms=a.data['common_window_ms'],
              feature_order=[k.replace('D',('Gw' if m.startswith('Gw') else 'G') if m.startswith('G') else 'D') for k in SLOTS])
    if out.exists() and not repro:
        j=read(out)
        if not resume or any(j.get(k)!=v for k,v in meta.items()):
            raise ValueError(f'identity or resume: {out}')
        return j,restore(a,j)
    start=perf_counter()
    j,net=run.train_fold('steel',model(m),a.data,tr,te,seed=s,epochs=40,frontend_lr=.001,
                          device=p.DEVICE,overrides=ex.OVERRIDES,track_test_history=False,keep_singleton_tail=True)
    rows=trace(net,a.data,te)
    assert all(all(x[k]==v for k,v in y.items()) for x,y in zip(rows,j['predictions'],strict=True))
    bn=net.head.norm
    keep=mask(m)
    count=sum(t.numel() for t in net.parameters() if t.requires_grad)
    inactive=sum(not (keep[i] or keep[i+4]) for i in range(4))
    j.update(**meta,predictions=rows,batchnorm=dict(running_mean=bn.running_mean.tolist(),running_var=bn.running_var.tolist()),
             state={k:v.tolist() for k,v in net.state_dict().items()},linear_layout='out,in',bn_eps=bn.eps,
             band_order=(np.argsort(j['frontend_learned']['centre_hz'])+1).tolist(),
             effective_parameters=count-64*(8-sum(keep))-4*inactive,seconds=perf_counter()-start)
    if repro:
        return compare(j,read(out))
    if m==BASE:
        old=read(p.path_of(M,'route_0',s,h,D))
        if (s,h)==FOLDS[0]:
            assert (len(tr),len(te),old['n_correct'])==(1741,331,251)
        j['audit']=compare(j,old)
    write(out,j)
    print(m,s,h,j['n_correct'],j['n'],round(j['seconds'],2),flush=True)
    return j,net

def train(a,m,resume,callback=None):
    folds=[]
    for s,h in FOLDS:
        j,net=fit(a,m,s,h,resume)
        if callback:
            callback(a,j,net,*indices(a,h))
        folds.append({k:j[k] for k in ('seed','fold','n','n_correct','seconds')})
        if len(folds)==3:
            print('ETA remaining min',round(8*sum(f['seconds'] for f in folds)/60,1),flush=True)
    summary=dict(model=m,n=sum(f['n'] for f in folds),n_correct=sum(f['n_correct'] for f in folds),folds=folds)
    assert summary['n']==6216
    write(RESULT/m/'summary.json',summary)
    print('DONE',m,summary['n_correct'],flush=True)
