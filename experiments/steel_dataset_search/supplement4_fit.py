"""Immutable references and paired partial-front-end training."""
from pathlib import Path
import csv,json,sys,os
from unittest.mock import patch
from time import perf_counter
import plan4_fit as f
from plan4_guard import ROOT,D,read,write,digest,verify,PARENT
from plan4_fit import run,ex,torch,np,FOLDS,PANEL,BASE,C,SHAPES
OUT=D/'supplement4'
RESULT=OUT/'results_mix_c'/ex.ARM
OLD=f.OUT/'封存清单.json'
LOCK=OUT/'验证协议.json'
INDEX=D/'diagnostics/plan3/逐折索引.csv'
INVENTORY=D.parent/'recordings_inventory_steel.csv'
PIN='b361361d3f43d686415ccfeb053787842c6e3a29faed97294630df561da4fbc4'
TRAINABLE={'learn_bands':('band.centre.log','band.width.log'),
           'learn_windows':('fit.start.log','fit.length.log')}
MODELS=['F8',*TRAINABLE,'L8']
FIELDS='batch session plate shape thickness device recording event sample_id source source_sha256 transcode_of clip clip_sha256 purpose provenance provenance_sha256 onset_frame norm_peak'.split()
def rel(p):
    return p.relative_to(ROOT).as_posix()
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def frozen():
    assert digest(OLD)==PIN
    verify()
    for name,sha in read(OLD)['sha256'].items():
        assert digest(ROOT/name)==sha,name
def target(m,s,h):
    if m=='L8':
        return f.path(BASE,s,h)
    if m=='F8':
        return F8[s,h]
    return RESULT/m/f'seed_{s}'/h/'result.json'
F8={(int(r['seed']),r['shape']):ROOT/r['file'] for r in csvrows(INDEX) if r['config']=='mix_c/F8'}

def protocol():
    return dict(version=1,model='mix_c/L8',lr=.001,mode='learned',epochs=40,
        panel=f.p.MAN['fingerprint'],pool=read(D/'diagnostics/plan3/训练池.json')['fingerprints']['mix_c'],
        parent_sha256=PIN,models={rel(f.path(BASE,s,h)):digest(f.path(BASE,s,h)) for s,h in FOLDS},
        sources={rel(k):digest(k) for k in (INDEX,INVENTORY,D.parent/'recordings_inventory.md',
            ROOT/'钢板四分类_面板搜索第三批_执行计划.md',ROOT/'钢板四分类_面板搜索第四批追加_执行计划.md',
            D/'plan4_fit.py',ROOT/'diffphys/scripts/diffphys_experiments.py',ROOT/'diffphys/dpf/run.py',ROOT/'diffphys/dpf/ops.py')},
        seeds=list(ex.SEEDS),shapes=SHAPES,classes=C,devices=['A','B'],fields=FIELDS,
        inclusion='仅纳入事先登记的完整独立会话。须证明无开发、选录音、历史对照、诊断、训练或选型用途。锁定来源、实物板、场次、闪光、设备和文件哈希。双设备同一闪光同用途，转码只计原件。',
        exclusion='与历史来源、切片或事件重叠、缺证、未知板形、无效窗均整批暂停，禁止按预测筛选。缺格单独报告。每格目标两独立会话。',
        preprocessing=dict(sr=44100,n_fft=1024,hop=128,pre=16,post=52,window_ms=150,
            alignment='单声道均值，逐片峰值归一，Hann STFT 功率最大帧为闪光。扩展片仅用登记的原峰值和对齐帧。float16 谱转 float32，沿用训练 BN，无增强。'),
        metric='按板形调用对应留出模型。先固定全部预测，再计各种子正确数之和 / (3 × 有效切片数)。不集成。逐格、逐种子、最低三格、缺格、会话、设备、混淆和全错段单列。重复判定相关，同板新会话只解释跨场次。')
def check_lock():
    assert digest(OLD)==PIN and read(LOCK)==json.loads(json.dumps(protocol()))
    assert digest(LOCK)==(OUT/'协议.sha256').read_text().strip()
def lock():
    frozen()
    if not LOCK.exists():
        assert not RESULT.exists() and not (OUT/'协议.sha256').exists()
        write(LOCK,protocol())
        (OUT/'协议.sha256').write_text(digest(LOCK),encoding='ascii')
        with (OUT/'独立清单模板.csv').open('x',encoding='utf-8-sig',newline='') as fp:
            csv.writer(fp).writerow(FIELDS)
    check_lock()
    print('locked',digest(LOCK),flush=True)

def check_pair():
    check_lock()
    assert len(F8)==27
    totals=[0,0]
    for s,h in FOLDS:
        ad=[read(target(m,s,h)) for m in ('F8','L8')]
        assert ad[0]['config']==ad[1]['config'] and ad[0]['frontend_init']==ad[1]['frontend_init']
        assert ad[0]['frontend_init']==ad[0]['frontend_learned']
        for i,j in enumerate(ad):
            assert (j['seed'],j['fold'],j['model'],j['frontend_lr'],j['epochs'],j['head_lr'])==(s,h,('route_0_frozen','L8')[i],i*.001,40,.003)
            assert j['fixed_panel']==f.p.MAN['fingerprint'] and j['training_fingerprint']==read(LOCK)['pool']
            assert j['fold_training_ids_sha256']==f.hash_ids(f.ids(h))
            pred=j['predictions']
            assert [(r['id'],r['target']) for r in pred]==[(k,v['thickness']) for k,v in PANEL.items() if v['shape']==h]
            n=sum(r['prediction']==r['target'] for r in pred)
            assert n==j['n_correct']
            totals[i]+=n
    assert totals==[5016,5402]
    print('paired A,D',totals,flush=True)

def session():
    check_lock()
    source=f.OUT/'scratch/spec.pt'
    if source.exists():
        with patch.object(f.p,'write'),patch.object(f.p.dx.paths,'spec_cache',return_value=source),patch.object(torch,'save',side_effect=RuntimeError('stale cache')):
            a=f.p.Session()
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp,patch.object(f.p,'write'),patch.object(f.p.dx.paths,'spec_cache',return_value=Path(tmp)/'spec.pt'):
            a=f.p.Session()
    assert a.fps['mix_c']==read(LOCK)['pool'] and len(f.POOL)==1965 and len({a.groups[i] for i in f.POOL})==108
    assert f.POOL==read(f.OUT/'训练池.json')['ids']['mix_c']
    assert len(PANEL)==2072 and len(set(a.groups.values()))==113
    return a

def identity(a,m,s,h):
    return dict(model=m,route='route_0',seed=s,fold=h,frontend_parameters=list(TRAINABLE[m]),
        frontend_mode=m,frontend_lr=.001,head_lr=.003,epochs=40,training_snapshot='mix_c',
        training_fingerprint=a.fps['mix_c'],fixed_panel=f.p.MAN['fingerprint'],
        fold_training_ids_sha256=f.hash_ids(f.ids(h)),test_ids_sha256=f.hash_ids([i for i in PANEL if PANEL[i]['shape']==h]),
        references=[rel(target(k,s,h)) for k in ('F8','L8')],environment_sha256=a.identity,
        trainer_sha256=digest(Path(__file__)),protocol_sha256=digest(LOCK),
        config=read(target('L8',s,h))['config'],common_window_ms=a.data['common_window_ms'],
        keep_singleton_tail=True,track_test_history=False,batch=32)

def fit(a,m,s,h):
    out=target(m,s,h)
    meta=identity(a,m,s,h)
    if out.exists():
        j=read(out)
        assert j.get('complete') and all(j[k]==v for k,v in meta.items()),out
        return j
    tr,te=f.indices(a,h)
    ref=read(target('L8',s,h))
    assert len(tr)==ref['n_train'] and len(te)==ref['n']
    run.seed_everything(s)
    init=run.build('steel','route_0',a.data,ex.OVERRIDES).cuda()
    start=perf_counter()
    j,net=run.train_fold('steel','route_0',a.data,tr,te,seed=s,epochs=40,frontend_lr=.001,
        device=f.p.DEVICE,overrides=ex.OVERRIDES,frontend_parameters=TRAINABLE[m],
        keep_singleton_tail=True,track_test_history=False)
    rows=f.trace(net,a.data,te)
    assert len(rows)==len(te)==j['n']
    assert all(all(x[k]==v for k,v in y.items()) for x,y in zip(rows,j['predictions'],strict=True))
    assert [(r['id'],r['target']) for r in rows]==[(r['id'],r['target']) for r in ref['predictions']]
    assert all(np.isfinite([q[k] for q in rows]).all() for k in ['logits','probability','readings','standardised'])
    assert j['frontend_init']==ref['frontend_init']==run.snapshot(init)
    assert j['frontend_trainable_parameters']==8
    changes={}
    for k,v in net.named_parameters():
        change=float((v.detach()-dict(init.named_parameters())[k].detach()).abs().max())
        expected=k.startswith('head.') or k.removeprefix('frontend.') in TRAINABLE[m]
        assert v.requires_grad==expected and (change>0)==expected,k
        changes[k]=change
    assert sum(r['prediction']==r['target'] for r in rows)==j['n_correct']
    j.update(**meta,changes=changes,n_train=len(tr),predictions=rows,seconds=perf_counter()-start,complete=True)
    write(out,j)
    print(m,s,h,'verified',j['n_correct'],j['n'],round(j['seconds'],2),flush=True)
    return j

def worker(part,count,first=False):
    a=session()
    jobs=[(m,*k) for k in FOLDS for m in TRAINABLE]
    if first:
        jobs=jobs[:2]
    else:
        for m in TRAINABLE:
            assert read(target(m,*FOLDS[0]))['complete']
        jobs=jobs[2:]
    for m,s,h in jobs[part::count]:
        fit(a,m,s,h)

if __name__=='__main__':
    if sys.argv[1]=='lock':
        lock()
        check_pair()
    else:
        worker(int(sys.argv[1]),int(sys.argv[2]),'pilot' in sys.argv)
