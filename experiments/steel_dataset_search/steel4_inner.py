"""Stage 25A: paired double-exclusion fits. This module does not rank candidates."""
from steel4_base import *
import steel4_fit as fit
import traceback
N=O/'嵌套'
PILOT=AUD/'共用拟合验证.json'
COUNTS=N/'内层计数.csv'
def check_matrix():
    j=read(AUD/'普通验收.json')
    assert j['complete'] and j['key']==verify_lock()
    assert j['score_code']==digest(D/'steel4_scores.py') and j['audit_code']==digest(D/'steel4_audit.py')
def compact(m,g,h,shared):
    key='__'.join(sorted([g,h]) if shared else [g,h])
    return N/('拟合' if shared else '有向拟合')/model(m)/(key+'.json')
def inspect_fit(key,m,g,h,shared):
    j=read(compact(m,g,h,shared))
    assert j['complete'] and j['shared']==shared and j['key']==key
    assert j['candidate']==m and j['seed']==42 and j['excluded']==sorted([g,h])
    assert j['source']==digest(Path(__file__)) and j['config_sha']==hashed(cfg(m))
    ll=train_ids([g,h])
    assert j['train_hash']==f.hash_ids(ll) and j['n_train']==len(ll) and 1482<=len(ll)<=1550
    assert j['steps']==40*((len(ll)+31)//32)
    assert set(j['scores'])==({h,g} if shared else {h})
    for k,r in j['scores'].items():
        assert r['ids']==f.hash_ids(ids(k)) and set(r['cells'])==set(C)
        for c,(x,n) in r['cells'].items():
            assert n==denom(k)[c]
            fraction(x,n)
    return j

def run_one(a,m,g,h,both=True):
    assert g!=h and m in MENU
    start=perf_counter()
    meta,net,primary,extra=fit.fit(a,m,42,[g,h],h)
    pred={h:primary}
    if both:pred[g]=fit.brief(f.trace(net,a.data,ix(a,ids(g))))
    cells={}
    for z,v in pred.items():
        assert [(r['id'],r['target']) for r in v]==[(i,PANEL[i]['thickness']) for i in ids(z)]
        assert all(r['prediction']==C[np.argmax(r['logits'])] for r in v)
        assert np.isfinite([q['readings']+q['logits'] for q in v]).all()
        cells[z]=dict(ids=f.hash_ids(ids(z)),cells={c:[sum(r['target']==r['prediction']==c for r in v),denom(z)[c]] for c in C})
    meta['config_sha']=hashed(meta.pop('config'))
    meta.update(scores=cells,source=digest(Path(__file__)),shared=both,complete=True,
        initial_sha=hashed(extra['frontend_init']),loss_sha=hashed(extra['loss']),seconds=perf_counter()-start)
    return meta,net,pred

def proof(a,m):
    g,h=PAIR
    j,net,x=run_one(a,m,g,h)
    other,net2,y=run_one(a,m,h,g)
    ss=fit.state(net);tt=fit.state(net2)
    report=dict(m=m,excluded=[g,h],when=now(),extra_seconds=other['seconds'],fit_seconds=j['seconds'],
                state_sha=hashed(ss),reverse_sha=hashed(tt),state_max=max(float(np.abs(np.array(ss[k])-np.array(tt[k])).max()) for k in ss),
                bn_max=max(float(np.abs(np.array(ss[k])-np.array(tt[k])).max()) for k in ss if k.startswith('head.norm.')))
    for k in ['train_hash','order_sha','initial_sha','rng_before','rng_after','loss_sha','config_sha','steps','scores']:
        report[k]=j[k]==other[k]
    ok=all(report[k] for k in ['train_hash','order_sha','initial_sha','rng_before','rng_after','loss_sha','config_sha','steps','scores'])
    for z in PAIR:
        report[z]={}
        for field in ['readings','logits']:
            v,w=[np.array([r[field] for r in t[z]]) for t in (x,y)]
            report[z][field]=float(abs(v-w).max())
            ok=ok and np.allclose(v,w,atol=1e-5,rtol=1e-5)
        report[z]['mismatches']=sum(q['prediction']!=r['prediction'] for q,r in zip(x[z],y[z],strict=True))
        ok=ok and not report[z]['mismatches']
    report['ok']=bool(ok and report['state_sha']==report['reverse_sha'])
    print('sharing trial',m,report['ok'],report['extra_seconds'],flush=True)
    return report,j,other
def compute(a,m,g,h,shared):
    dest=compact(m,g,h,shared)
    if dest.exists():
        inspect_fit(a.key,m,g,h,shared)
        return False
    try:
        j,_,_=run_one(a,m,g,h,shared)
        write(dest,j)
        print('inner',m,g,h,round(j['seconds'],2),now(),flush=True)
        return True
    except Exception:
        write(AUD/'异常'/('inner_'+model(m)+'_'+g+'_'+h+'.json'),dict(time=now(),error=traceback.format_exc()))
        raise
def pilot():
    check_matrix()
    a=session()
    if PILOT.exists():
        j=read(PILOT)
        assert j['key']==a.key and j['source']==digest(Path(__file__))
    else:
        data=[]
        for m in [F8,'route_3/learned']:
            trial=AUD/('试跑_'+model(m)+'.json')
            if not trial.exists():
                r,j,v=proof(a,m)
                write(trial,dict(trial=r,direct=j,reverse=v))
            q=read(trial)
            assert q['direct']['source']==digest(Path(__file__)) and q['direct']['key']==a.key
            data.append(q)
        shared=all(q['trial']['ok'] for q in data)
        for q in data:
            for (g,h),j in zip([PAIR,PAIR[::-1]],[q['direct'],q['reverse']]):
                if not shared:
                    j.update(shared=False,scores={h:j['scores'][h]})
                write(compact(j['candidate'],g,h,shared),j)
                if shared:break
        write(PILOT,dict(shared=shared,checks=[q['trial'] for q in data],key=a.key,source=digest(Path(__file__))))
        for q in data:(AUD/('试跑_'+model(q['trial']['m'])+'.json')).unlink()
    shared=read(PILOT)['shared']
    g=PAIR[0]
    for h in G:
        if h!=g:compute(a,F8,g,h,shared)
    scores=[fraction(x,n) for h in G if h!=g for x,n in inspect_fit(a.key,F8,g,h,shared)['scores'][h]['cells'].values()]
    assert len(scores)==32
    write(AUD/'内层首折.json',dict(complete=True,when=now(),shared=shared,candidate=F8,g=g,exact=str(average(scores)),
          tests=tests(P),proof=digest(PILOT)))
def jobs(shared):
    return [(m,g,h) for m in MENU for g,h in (combinations(G,2) if shared else product(G,G)) if g!=h]
def worker(i,n):
    check_matrix()
    p=read(AUD/'内层首折.json')
    assert p['complete'] and p['proof']==digest(PILOT)
    a=session()
    shared=p['shared']
    for m,g,h in jobs(shared)[i::n]:
        compute(a,m,g,h,shared)
def gather(save=True):
    check_matrix()
    p=read(AUD/'内层首折.json')
    assert p['proof']==digest(PILOT)
    shared=p['shared']
    key=verify_lock()
    cache={};rows=[];links=[]
    for g in G:
        for m in MENU:
            extra=0
            for h in G:
                if h==g:continue
                dest=compact(m,g,h,shared)
                if dest not in cache:cache[dest]=inspect_fit(key,m,g,h,shared)
                j=cache[dest]
                v=j['scores'][h]
                links.append(dict(g=g,h=h,candidate=m,ref=rel(dest),train_hash=j['train_hash'],test_hash=v['ids']))
                for c in C:
                    x,n=v['cells'][c]
                    rows.append(dict(g=g,h=h,candidate=m,truth=c,correct=x,n=n))
                extra+=len(set(ids(h))-set(T))
            assert extra==(0 if g=='110x70' else 107)
    assert len(rows)==4320 and len(cache)==(540 if shared else 1080)
    if save:
        table('嵌套/内层计数',rows)
        table('审计/内折引用',links)
        write(AUD/'内层验收.json',dict(shared=shared,logical=1080,unique_fits=len(cache),extra_trials=2 if shared else 0,
            seconds=sum(j['seconds'] for j in cache.values()),when=now(),counts_sha=digest(COUNTS)))
    else:
        assert s4.csvrows(COUNTS)==[{k:str(v) for k,v in r.items()} for r in rows]
    return rows
if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='gather':gather()
    else:worker(int(sys.argv[1]),int(sys.argv[2]))
