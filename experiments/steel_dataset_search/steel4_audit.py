"""Frozen operator equivalence and pre-nesting acceptance."""
from steel4_base import *
from steel4_scores import ordinary,fold_record
import steel4_fit as fit

def error(a,b):
    return float(np.max(abs(a-b))),bool(np.allclose(a,b,atol=1e-5,rtol=1e-5))
@torch.no_grad()
def frozen_pair(a,p,q,s,h):
    names=[ALL[2*i+1] for i in (p,q)]
    js=[fold_record(m,s,h,a.key) for m in names]
    heads=[fit.restore_head(j) for j in js]
    nets=[run.build('steel',model(m),a.data,ex.OVERRIDES).cuda().eval() for m in names]
    assert js[0]['order_sha']==js[1]['order_sha'] and js[0]['rng_after']==js[1]['rng_after']
    for j,n in zip(js,nets):
        assert j['frontend_init']==j['frontend_learned']==run.snapshot(n)
    assert js[0]['frontend_init']['alpha']==[.5]
    assert type(nets[0].frontend.band)==type(nets[1].frontend.band)
    vals=[[],[]]
    for idx in np.array_split(np.arange(len(ids(h))),mathceil(len(ids(h)))):
        ii=ix(a,ids(h))[idx]
        x=a.data['x'][ii].float()
        v=a.data['fit_mask'][ii].float()
        for i,net in enumerate(nets):
            u,y=net.frontend.band_energy(x)
            z=net.frontend.window_readings(u,y,v)
            vals[i].append(torch.cat([z,y[:,None],u.flatten(1)],1).cpu().numpy())
    x,y=map(np.concatenate,vals)
    energy,band_ok=error(x[:,8:],y[:,8:])
    feature,reading_ok=error(x[:,:8],y[:,:8])
    assert band_ok and reading_ok,(names,energy,feature)
    logits=[];cross=[]
    for k,(j,head) in enumerate(zip(js,heads)):
        stored=np.array([r['readings'] for r in j['predictions']])
        np.testing.assert_allclose([x,y][k][:,:8],stored,atol=1e-5,rtol=1e-5)
        scores=np.array([r['logits'] for r in j['predictions']])
        logits.append(scores)
        def replay(z):
            return torch.cat([head(t) for t in torch.tensor(z,dtype=torch.float32,device='cuda').split(32)]).cpu().numpy()
        own=replay(stored)
        np.testing.assert_allclose(own,scores,atol=1e-5,rtol=1e-5)
        assert (own.argmax(1)==scores.argmax(1)).all()
        other=replay(np.array([r['readings'] for r in js[1-k]['predictions']]))
        cross.append((error(own,other)[0],int((own.argmax(1)!=other.argmax(1)).sum())))
    delta,ok=error(*logits)
    yp,yq=[z.argmax(1) for z in logits]
    target=np.array([C.index(r['target']) for r in js[0]['predictions']])
    return dict(power=p,sqrt=q,seed=s,shape=h,band_max=energy,reading_max=feature,logits_max=delta,
        logits_close=ok,mismatches=int((yp!=yq).sum()),pow_head_max=cross[0][0],pow_head_flips=cross[0][1],
        sqrt_head_max=cross[1][0],sqrt_head_flips=cross[1][1],**{c:int(((yp==k)&(target==k)).sum()-((yq==k)&(target==k)).sum()) for k,c in enumerate(C)})
def mathceil(n):
    return (n+31)//32
def old_environment():
    legacy=read(D/'diagnostics/plan3/训练池.json')['environment']
    l8=read(b.path('L8',*FOLDS[0]))
    oldenv=read(f.OUT/'运行环境'/(l8['environment_sha256']+'.json'))['env']
    assert f.hash_ids(oldenv)==l8['environment_sha256']
    for nm in ['torch','cuda','gpu','numpy','threads','python']:
        assert oldenv[nm]==legacy[nm]==timestamps()[nm]
    assert all(digest(ROOT/k)==h for k,h in oldenv['sha256'].items())
    # F8 predates panel-four additions. Compare archived route-0 settings and replay, not script bytes.
    for s,h in FOLDS:
        j=b.paired('F8',s,h)
        assert j['train_batches_per_epoch']==mathceil(j['n_train'])
        assert j['train_samples_per_epoch']==j['n_train'] and j['sampling']=='uniform'
        assert j['environment_sha256']==sha256(json.dumps(legacy,sort_keys=True).encode()).hexdigest()
    return dict(stack_match=True,legacy_uses_plan3_source=True,archived_replay=rel(REF/'README.md'))
def audit():
    verify_lock(True)
    old=old_environment()
    stats,*_=ordinary()
    a=session()
    pairs=[frozen_pair(a,p,q,s,h) for p,q in P['nested']['check_frozen_pairs'] for s,h in FOLDS]
    table('审计/冻结配对',pairs)
    write(AUD/'普通验收.json',dict(complete=True,key=a.key,old=old,n=540,reused=54,new=486,
        done=now(),score_code=digest(D/'steel4_scores.py'),audit_code=digest(Path(__file__)),
        equivalent=all(k['logits_close'] and k['mismatches']==0 for k in pairs),
        frozen_representatives=P['nested']['frozen'],mismatches=sum(k['mismatches'] for k in pairs)))
    print('matrix audit',read(AUD/'普通验收.json'),flush=True)
if __name__=='__main__':audit()
