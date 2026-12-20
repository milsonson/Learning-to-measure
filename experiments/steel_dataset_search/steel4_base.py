"""Protocol, split identities and common four-class model checks."""
import plan5_base as b
from plan5_base import D,ROOT,f,s4,run,ex,torch,np,pd,PANEL,C,SHAPES,FOLDS,SEEDS,FC,Path,read,write,digest,rel,json,Counter,perf_counter
from itertools import combinations,product
from datetime import datetime
from hashlib import sha256
import sys,os
from steel4_select import average,fraction,menus,tests,Fraction
O=D/'plan6'
AUD=O/'审计'
LOCK=O/'协议锁.json'
PLAN=ROOT/'钢板四分类_第六批_十路线竞争与嵌套验证_执行计划.md'
PROTOCOL=D/'plan5/protocol.json'
REF=D/'readout_comparison'
P=read(PROTOCOL)
assert digest(PROTOCOL)=='8623d3a66e9743f1a09db7f1670e8e64842c00aca50a52fb9c022fc8b918fc97'
T=read(ROOT/P['train_ids'])['ids']['mix_c']
G=P['shapes']
ALL=[f'route_{i}/{k}' for i in range(10) for k in ('learned','frozen')]
L8,F8=ALL[:2]
NEW=ALL[2:]
MENU=menus(P)['joint']
PAIR=('110x70','150x100')
FOLDER=O/'results_mix_c'/ex.ARM
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def hashed(x):return sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def table(name,rows):
    p=O/(name+'.csv')
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp,index=False,encoding='utf-8-sig',float_format='%.12g')
    temp.replace(p)
def csv(name):
    return pd.read_csv(O/(name+'.csv'),dtype={'target':str,'truth':str,'class':str})
def index(m):return int(m.split('/')[0][6:])
def frozen(m):return m.endswith('/frozen')
def model(m):return m.split('/')[0]+('_frozen' if frozen(m) else '')
def lr(m):return 0. if frozen(m) else .001
def cfg(m):return json.loads(json.dumps(run.config('steel',model(m),ex.OVERRIDES)))
def front_n(m):return 0 if frozen(m) else 16+int(index(m) in (3,5,8))
def folder(m):return FOLDER/model(m)
def path(m,s,h):
    if m in (L8,F8):return b.path('F8' if frozen(m) else 'L8',s,h)
    return folder(m)/f'seed_{s}'/h/'result.json'
def ids(h):return [i for i,r in PANEL.items() if r['shape']==h]
def train_ids(excluded):return [i for i in T if PANEL[i]['shape'] not in excluded]
def ix(a,ls):return np.array([a.index[k] for k in ls],dtype=int)
def denom(h):return dict(Counter(PANEL[i]['thickness'] for i in ids(h)))
def timestamps():return dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(),numpy=np.__version__,threads=torch.get_num_threads(),
    deterministic=torch.are_deterministic_algorithms_enabled(),cudnn_deterministic=torch.backends.cudnn.deterministic,
    benchmark=torch.backends.cudnn.benchmark,tf32=torch.backends.cuda.matmul.allow_tf32)
def files():
    return [ROOT/P['train_ids'],ROOT/P['panel'],PROTOCOL,D/'plan5_base.py',D/'supplement4_fit.py',
      D/'plan4_fit.py',D/'plan3_fit.py',D/'execute.py',D/'steel4_base.py',D/'steel4_fit.py',
      *[ROOT/'diffphys/dpf'/k for k in ['run.py','ops.py','routes.py','steel_cached.py']],
      ROOT/'diffphys/scripts/diffphys_experiments.py',ROOT/'diffphys/paths.py',
      *[D.parent/f'route_comparison/configs/route_{i}.yaml' for i in range(10)]]
def dependencies():return {rel(k):digest(k) for k in files()}
def lock_data():
    refs=[PLAN,D/'steel4_select.py',D/'readout_replay.py',D/'plan5_mechanism.py',s4.INDEX,s4.LOCK,
        b.OUT/'文件哈希.json',REF/'README.md',REF/'L8.csv.gz',REF/'F8.csv.gz',REF/'逐格复核.csv',REF/'类别汇总.csv',
        *[path(m,s,h) for m in (L8,F8) for s,h in FOLDS]]
    return dict(stage24_started=True,train=dependencies(),environment=timestamps(),
        refs={rel(k):digest(k) for k in refs},menus=menus(P),seeds=SEEDS,order=G,classes=list(C),
        normal_tie='exact fraction shared rank; display minimum, worst three, fewer scalars, lower route number',
        inner_tie='first exact maximum in stated order; 32 equal cells',
        random='seed_everything then CPU generator for randperm, original CUDA nuisance and dropout',
        training='T minus all held shapes; P complete validation; 4n/p050 40 epochs last; no validation_idx or cached bands',
        hypotheses=dict(H1='34 D half contrast: 0.8 recall down AND 0.8 to 1.0 up; E control',
         H2='23 DE half contrast: 1.0 recall down; D,E controls',
         tests=['route_1/learned','route_9/learned'],frozen=[1,9],references=[L8,F8],
         extra='all non-log full/core exact leaders described separately',kernel_screen=.05))
def verify_lock(full=False):
    j=read(LOCK)
    assert j['train']==dependencies() and j['environment']==timestamps(),'training identity mismatch'
    if full:
        assert all(j[k]==v for k,v in lock_data().items())
        b.frozen()
        for k,v in read(b.OUT/'文件哈希.json')['files'].items():assert digest(ROOT/k)==v,k
    return hashed([j['train'],j['environment']])
def session():
    key=verify_lock()
    a=s4.session()
    assert T==f.POOL and P['shapes']==SHAPES and list(C)==P['classes'] and P['seeds']==SEEDS
    assert a.fps['mix_c']==P['training_fingerprint']=='2463ca7920ffeedc5c5dfde2e05e4603b917683b32147764701434ab65e5d42e'
    assert f.p.MAN['fingerprint']==P['fixed_panel']=='f84305ec5c3a838d02388341ba5e2c9859f64c2a482870d38edde053f8195180'
    assert a.data['ids']==list(PANEL) and a.data['x'].shape==(2072,68,513)
    assert a.data['fit_mask'][:,16:].all() and not a.data['fit_mask'][:,:16].any()
    assert all(C[a.data['y'][i]]==PANEL[k]['thickness'] for i,k in enumerate(a.data['ids']))
    a.key=key
    return a
def splits(a):
    assert len(set(T))==len(T)==1965 and set(T)<set(PANEL) and len(PANEL)==2072
    assert len({a.groups[i] for i in T})==108 and len(set(a.groups.values()))==113
    extra=set(PANEL)-set(T)
    assert Counter((PANEL[i]['shape'],PANEL[i]['thickness'],PANEL[i]['cohort']) for i in extra)=={
        ('110x70','0.8','new_only'):55,('110x70','1.0','old_only'):52}
    raw={i:r.get('sha256') or ex.file_hash(r['path']) for i,r in a.rows.items()}
    rec={}
    for i,r in PANEL.items():
        v=(r['shape'],r['thickness'])
        assert rec.setdefault(a.groups[i],v)==v
    expected=[(206,50,52,52,52),(224,50,108,119,54),(209,51,56,51,51),(259,51,52,103,53),
        (215,56,51,55,53),(215,55,52,52,56),(212,52,55,53,52),(211,56,50,53,52),(214,53,55,52,54)]
    rows=[]
    for g,ref in zip(G,expected):
        assert (1965-len(train_ids([g])),*[denom(g)[c] for c in C])==ref
        for h in [None,*[k for k in G if k!=g]]:
            parts=dict(train=train_ids([g,h]),outer=ids(g))
            if h:parts['inner']=ids(h)
            row=dict(g=g,h=h or '-',extra_outer=len(extra&set(ids(g))),extra_inner=len(extra&set(ids(h))) if h else 0)
            groups=[]
            for name,ls in parts.items():
                assert len(ls)==len(set(ls)) and {PANEL[i]['thickness'] for i in ls}==set(C)
                sets=[set(ls),{PANEL[i]['shape'] for i in ls},{raw[i] for i in ls},{a.groups[i] for i in ls}]
                assert len(sets[1])==((7 if h else 8) if name=='train' else 1)
                for prev in groups:assert all(not x&y for x,y in zip(prev,sets))
                groups.append(sets)
                row[name]=len(ls);row[name+'_ids']=f.hash_ids(ls);row[name+'_rec']=len(sets[-1])
            if h:assert 1482<=row['train']<=1550
            rows.append(row)
    assert len(rows)==81
    return rows

@torch.no_grad()
def layout(front):
    bank=front.band
    freq=front.freqs
    w=bank.weights(freq)
    assert torch.isfinite(w).all() and (w>=0).all() and torch.allclose(w.sum(1),torch.ones_like(w[:,0]))
    hz=freq.cpu().numpy()
    half=[]
    for r in w.cpu().numpy():
        band=hz[r>=r.max()/2]
        half.append([float(band[0]),float(band[-1]),float(band[-1]-band[0])])
    return w.cpu().numpy(),half
def preflight():
    if not LOCK.exists():write(LOCK,dict(started=now(),**lock_data()))
    verify_lock(True)
    a=session()
    assert P['overrides']==json.loads(json.dumps(run.band_overrides(run.steel_band_plan('4n',.5))))
    table('审计/划分',splits(a))
    x=a.data['x'][:32].float();mask=a.data['fit_mask'][:32].float()
    rows=[]
    for m in ALL:
        i=index(m);q=P['routes'][i]
        assert digest(D.parent/f'route_comparison/configs/route_{i}.yaml')==q['sha256']
        run.seed_everything(42)
        net=run.build('steel',model(m),a.data,ex.OVERRIDES).cuda()
        front=net.frontend
        assert type(front.band).__name__==dict(gaussian='GaussianLogBand',cosine='RaisedCosineFrequencyBand',rectangle='LinearFrequencyBand')[q['band']]
        assert type(front.compress).__name__==dict(log='NoneType',sqrt='SqrtCompression',power='LearnablePowerCompression',identity='Identity')[q['compression']]
        assert sum(v.numel() for v in front.parameters() if v.requires_grad)==front_n(m)
        snap=run.snapshot(net)
        for k,v in [('centre_hz','centre_init'),('width_oct','width_init')]:np.testing.assert_allclose(snap[k],P['overrides'][v],rtol=1e-5)
        if 'alpha' in snap:assert snap['alpha']==[.5] and front.compress.exponent.bounds==(.1,1.)
        if 'lower_hz' in snap:np.testing.assert_allclose(np.log2(np.array(snap['upper_hz'])/snap['lower_hz']),.25,atol=1e-5)
        w,half=layout(front)
        de=front(x,mask)
        assert de.shape==(32,8)
        raw=x[:,16].sum(-1)+1e-10
        target=raw.log() if q['compression']=='log' else raw if q['compression']=='identity' else raw.sqrt()
        torch.testing.assert_close(front.band_energy(x)[1],target)
        logits=net.head(de)
        assert logits.shape==(32,4) and torch.isfinite(logits).all()
        run.nn.functional.cross_entropy(logits,a.data['y'][:32].cuda()).backward()
        for name,v in net.named_parameters():
            if v.requires_grad:assert v.grad is not None and torch.isfinite(v.grad).all(),(m,name)
            else:assert v.grad is None
        rows.append(dict(candidate=m,band=q['band'],compression=q['compression'],trainable=front_n(m),half=half,init=snap,
          params={k:list(v.shape) for k,v in front.named_parameters() if v.requires_grad}))
    table('审计/装配',rows)
    references=[]
    for m,old in [(L8,'L8'),(F8,'F8')]:
        z=pd.read_csv(REF/(old+'.csv.gz'))
        for s,h in FOLDS:
            j=b.paired(old,s,h)
            assert j['config']==cfg(m) and j['frontend_trainable_parameters']==front_n(m)
            assert j['common_window_ms']==a.data['common_window_ms'] and j['n_train']==len(train_ids([h]))
            assert len(j['history'])==40 and j['head_lr']==.003 and j['frontend_init']==b.paired('L8',s,h)['frontend_init']
            if m==F8:assert j['frontend_init']==j['frontend_learned']
            u=z[(z.seed==s)&(z.shape_id==h)]
            assert list(zip(u.id,u.truth,u.base))==[(r['id'],C.index(r['target']),C.index(r['prediction'])) for r in j['predictions']]
            assert u.max_error.max()<1e-5
            references.append(dict(candidate=m,seed=s,shape=h,ref=rel(path(m,s,h)),sha=digest(path(m,s,h)),
                train=j['fold_training_ids_sha256'],test=f.hash_ids(ids(h)),env=j['environment_sha256'],
                steps=40*((j['n_train']+31)//32),replay_error=u.max_error.max()))
    table('审计/复用',references)
    write(AUD/'预检.json',dict(key=a.key,complete=True,tests=tests(P),splits=81,reuse=len(references)))
    print('Preflight complete',now(),flush=True)
