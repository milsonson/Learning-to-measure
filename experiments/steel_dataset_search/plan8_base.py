from plan7_audio import *
import plan7_stats as prev
import sklearn,scipy
from fractions import Fraction as Q
O=D/'plan8'
LOCK=O/'执行锁.json'
PLAN=next(ROOT.glob('钢板四分类_第八批*执行计划.md'))
R=O/'results_mix_c/common_window'
OLD={'L8':L8,'F8':F8,'P8':'P8','band_stats':'band_stats','leaf44':'leaf44'}
FR=list(OLD)[:4]
A=['peak8','third_DE']
HEADS=['centroid','logit','tree','svm']
M,L,J,FIX,W='L8_refit_mlp L8_refit_lin joint_lin F8_lin sinc44'.split()
NN=[M,L,J,FIX,W]
FAM=dict(B=[('L8',A[1]),('L8',W)],C=[('L8',L),(M,L),('L8',M)],D=[('L8',J),(J,FIX)])
H='110x70'
ORDER=[(s,h) for h in [H,*[g for g in G if g!=H]] for s in SEEDS]
def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist()),encoding='utf8')
    t.replace(p)
def tab(name,rows):
    p=O/(name+'.csv')
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(t,index=False,encoding='utf-8-sig')
    t.replace(p)
def ref(m,s,h):return prev.source(OLD[m],s,h)
def label(i):return PANEL[i]['thickness']
def rec(i):return PANEL[i]['recording_sha256']
def labels(ls):return np.array([C.index(label(i)) for i in ls])
def check_train(ls,te):
    assert set(ls)<=set(T) and not {rec(i) for i in ls}&{rec(i) for i in te}
def check_pred(j,h):
    z=j['predictions']
    assert [(v['id'],v['target']) for v in z]==[(i,label(i)) for i in ids(h)]
    assert all(v['prediction'] in C for v in z)
    assert j['n']==len(z) and sum(v['prediction']==v['target'] for v in z)==j['n_correct']
def archive(m,s,h):
    j=read(ref(m,s,h))
    assert (s,h)==(j['seed'],j['fold'])
    assert j.get('train_hash',j.get('fold_training_ids_sha256'))==f.hash_ids(train_ids([h]))
    assert j['fixed_panel']==P['fixed_panel'] and j['training_fingerprint']==P['training_fingerprint']
    check_pred(j,h)
    return j
def location(m,s,h):return R/m/f'seed_{s or 0}'/h/'result.json'
def meta(m,s,h):
    src='L8' if m in (M,L) else 'F8' if m==FIX else m.split('__')[0] if '__' in m else None
    ps=[ref(src,u,h) for u in ([s] if s else SEEDS)] if src else []
    return dict(model=m,seed=s,fold=h,key=digest(LOCK),train_hash=f.hash_ids(train_ids([h])),test_hash=f.hash_ids(ids(h)),
        n_train=len(train_ids([h])),n=len(ids(h)),classes=list(C),deterministic=s is None,classifier_deterministic=m not in NN,
        frontend_lr=.001 if m in (J,W) else 0,source_frontend=src or ('4n/p050' if m==J else m),
        source_lr=.001 if src in ('band_stats','L8') else 0,sources={rel(p):digest(p) for p in ps})
def valid(m,s,h):
    p=location(m,s,h)
    j=read(p)
    assert digest(p)==p.with_suffix('.sha256').read_text()
    assert all(j[k]==v for k,v in meta(m,s,h).items())
    check_pred(j,h)
    json.dumps(j,allow_nan=False)
    for r in j['predictions']:
        assert len(r['logits'])==4
        if j['score_type']!='ovr_decision':assert C[np.argmax(r['logits'])]==r['prediction']
    if m in NN:
        assert j['steps']==40*((j['n_train']+31)//32) and len(j['history'])==40
        assert j['grad_finite'] and j['frontend_trainable_parameters']==(80 if m==W else 16 if m==J else 0)
        np.testing.assert_allclose(j['peaks'],[.003,.001] if m in (J,W) else [.003],rtol=1e-5)
        if m not in (J,W):assert j['frontend_init']==j['frontend_learned']
    return j
def skip(m,s,h):
    p=location(m,s,h)
    if not p.exists():return False
    try:valid(m,s,h);return True
    except Exception as e:
        d=O/'审计/修订'/str(datetime.now().timestamp())/m/str(s)/h
        save(d/'reason.json',dict(error=repr(e),origin=rel(p)))
        for q in [p,p.with_suffix('.sha256')]:
            if q.exists():q.replace(d/q.name)
        return False
def finish(j,m,s,h,start):
    p=location(m,s,h)
    j.update(meta(m,s,h),seconds=perf_counter()-start,ended=now())
    save(p,j);p.with_suffix('.sha256').write_text(digest(p))
    valid(m,s,h)
    print('done',m,s,h,round(j['seconds'],2),now(),flush=True)
def upstream():
    assert prev.locked()=='08aaaabf6d1281f2b8731b061c6f531986a7c63ca46136ec289e6f5c7fb9e5d6'
    assert read(OUT/'验收.json')['checks']['folds']==54
    for k,v in read(OUT/'文件哈希.json')['files'].items():assert digest(ROOT/k)==v,k
    return {rel(p):digest(p) for p in [PLAN,PROTOCOL,prev.LOCK7,OUT/'验收.json',OUT/'文件哈希.json',OUT/'统计/钢板计数.csv',D/'plan7_stats.py',D/'plan7_audio.py',D/'plan7.py',D/'readout_replay.py',D/'plan7_log.py',*[ref(m,s,h) for m in OLD for s,h in ORDER]]}
def old_scores():
    z=prev.load('统计/钢板计数')
    scores={}
    for m,k in OLD.items():
        rows=prev.steelcells(k)[0]
        q=z[z.candidate==k].reset_index(drop=True)
        for col in ['source','seed','shape','target','correct','n',*['to'+c for c in C]]:
            assert list(q[col])==[r[col] for r in rows],(m,col)
        for s,h in ORDER:archive(m,s,h)
        scores[k]=[sum(Q(100*r['correct'],r['n']) for r in rows if r['shape']==h)/12 for h in G]
    checks=[]
    for r in prev.load('统计/配对').itertuples():
        if r.scope.startswith('steel') and r.left in scores and r.right in scores:
            x=[a-bb for a,bb in zip(scores[r.left],scores[r.right])]
            out=prev.steel.calc(x,True)
            for k,v in out.items():
                if k!='influence':assert abs(v-getattr(r,k))<1e-8
            checks.append([r.left,r.right,out])
    assert len(checks)>=4
    return dict(scores={k:float(sum(v)/9) for k,v in scores.items()},pairs=checks)
def fault_tests():
    j=archive('L8',42,H)
    z=j['predictions']
    z[0]['target'],z[-1]['target']=z[-1]['target'],z[0]['target']
    assert z[0]['target']!=z[-1]['target']
    for fn in [lambda:check_pred(j,H),lambda:check_train(list(set(PANEL)-set(T)),ids(G[0])),
               lambda:check_pred(j,G[0]),lambda:check_train(T,ids(H))]:
        try:fn()
        except AssertionError:continue
        raise AssertionError('fault accepted')
    return ['labels','extra','wrong fold','shared source']
def code():
    return {p.name:digest(p) for p in [D/f'plan8{n}.py' for n in ('','_base','_cpu','_net')]}
def checked():
    j=read(LOCK)
    assert j['code']==code() and j['train']==dependencies() and j['plan']==digest(PLAN)
    return j
def preflight(a,tests):
    if LOCK.exists():checked();return
    up=upstream()
    assert list(C)==P['classes'] and T==f.POOL and all(C[v]==label(i) for i,v in zip(PANEL,a.data['y']))
    rows=splits(a)
    for r in rows:
        if r['h']!='-':
            val=[i for i in ids(r['h']) if i in T]
            check_train(val,ids(r['g']))
            r.update(inner=len(val),inner_ids=f.hash_ids(val),inner_rec=len(set(map(rec,val))),extra_inner=0)
        check_train(train_ids([r['g'],r['h']]),ids(r['g']))
    tab('审计/划分',rows)
    tab('审计/身份',[dict(id=i,recording=rec(i),shape=PANEL[i]['shape'],target=label(i),training=i in T,raw=ex.file_hash(a.rows[i]['path'])) for i in PANEL])
    audit=dict(old=old_scores(),faults=fault_tests(),rebuild=a.audit,tests=tests)
    save(O/'审计/预检.json',audit)
    assert up==upstream()
    save(LOCK,dict(start=now(),seen=True,plan=digest(PLAN),code=code(),train=dependencies(),sources=up,env=timestamps(),
        scipy=scipy.__version__,sklearn=sklearn.__version__,order=ORDER,classes=C,splits=rows,models=[*A,*NN,*[m+'__'+k for m in FR for k in HEADS]],
        protocol=P,settings='执行计划全文与代码哈希固定，首折110x70/42。40 epochs last, batch32 AdamW OneCycle .15 head .003 wd .001 front .001/0 wd0. dedicated CUDA draws and CPU order seeded per fold',
        families=FAM,limits=[1,2,3,5],failure='stop affected branch, preserve conflicts, no score selection',tests=audit))
    print('locked',now())
