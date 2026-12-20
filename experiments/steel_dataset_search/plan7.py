"""Batch seven entry point. Run in experiments/steel_dataset_search."""
from plan7_audio import *
from itertools import product
PLAN7=next(ROOT.glob('*第七批*执行计划.md'))
LOCK7=OUT/'执行锁.json'
PR=ROOT/'diffphys/dpf/results'
RP=D.parent/'route_comparison/results/prism'
HAND=ROOT/'diffphys/prism/results/fixed_features_ml'
CNN={(int(r['seed']),r['shape']):ROOT/r['file'] for r in s4.csvrows(s4.INDEX) if r['config']=='mix_c/CNN'}
def source(m,s,h):
    if m in MODELS:return dest(m,s,h)
    if m in ALL:return path(m,s,h)
    if m=='CNN':return CNN[s,h]
    if m in ('D4only','E4only'):return f.path(m,s,h)
    return b.path(m,s,h)
extra=['CNN','P8','learn_bands','learn_windows','D4only','E4only',*b.NEW]
families=dict(S1=[(L8,m) for m in [*MODELS,'CNN']],S2=[(L8,m) for m in [F8,*extra[1:6]]]+[('learn_bands',F8)],
    S3=list(zip(ALL[::2],ALL[1::2])),S4=[('joint',L8+'@42'),('joint',F8+'@42'),('same6','frozen')],
    S5=[(m,k) for m in (ALL[2],ALL[18]) for k in ['D_3_50:0.8:delta','D_3_50:0.8:net1.0','DE_2_50:1.0:delta']],
    P1=[(L8,m) for m in [F8,'order_aug','expert','cnn_aug']]+[('joint',m+'@42') for m in [L8,F8]])
def sources():
    return [PLAN7,Path(__file__).resolve(),D/'plan7_audio.py',LOCK,O/'验收.json',O/'文件哈希.json',s4.INDEX,
        O/'普通/逐格.csv',O/'嵌套/逐格.csv',O/'机制/干预逐格.csv',O/'普通/参数边界.csv',REF/'L8.csv.gz',REF/'F8.csv.gz',
        D/'diagnostics/plan4/scopes/逐格.csv',D/'supplement4/分层净变化.csv',REF/'README.md',
        *[source(m,s,h) for m in extra for s,h in FOLDS],*[RP/model(m)/'summary.json' for m in ALL],
        PR/'nested_routes/prism.json',PR/'classical/prism.json',PR/'blackbox/logfreq_dilation/summary.json',*HAND.rglob('result.json')]
def preflight(a):
    import steel4_verify
    if LOCK7.exists():return locked()
    assert steel4_verify.audit_results()==read(O/'验收.json')['checks']
    assert len(splits(a))==81
    for s,h in FOLDS:
        assert b.paired('L8',s,h)['fold_training_ids_sha256']==f.hash_ids(train_ids([h]))
    tests7=checks(a)
    lock=dict(start=now(),prior='previous results seen; both new baselines unseen',seeds=SEEDS,groups=G,classes=C,
        dependencies=dependencies(),environment=timestamps(),sources={rel(k):digest(k) for k in sources()},families=families,
        bootstrap='default_rng(42),20000 per scene, sign enumeration and Holm per family',checks=tests7,rebuild=a.audit,
        training='mix_c / P, 40 last, 32 tail repair, CE AdamW OneCycle pct .15, head .003 wd .001, front .001 wd 0',
        band_stats=cfg(L8),leaf44='44100 reflect STFT support [-512,7040), zeros outside; mel40 60-21000Hz power FWHM local spacing 30..6000 Hz, normalized Gabor 1103 FFT8820, Gaussian 1103 sigma150, centers 512+441k k0..14. PCEN M0=E0, .96 .04 2 .5 floor 1e-12; no preemphasis; 64x2 k3 BN GELU mean std dropout .2; train noise template frames 0..8, flash SNR25..70 tilt +/-3 dB/oct at 10kHz',
        training_fingerprint=P['training_fingerprint'],panel=P['fixed_panel'])
    write(LOCK7,lock);print('locked',digest(LOCK7),flush=True)
def locked():
    j=read(LOCK7)
    assert j['dependencies']==dependencies() and j['environment']==timestamps()
    assert all(digest(ROOT/k)==v for k,v in j['sources'].items())
    return digest(LOCK7)
if __name__=='__main__':
    op=sys.argv[1]
    if op in ('preflight','baselines'):
        a=data7()
        if op=='preflight':preflight(a)
        else:
            key=locked()
            for s,h in (FOLDS[:1] if '--first' in sys.argv else FOLDS):
                for m in MODELS:fit7(a,m,s,h,key)
    else:
        import importlib
        getattr(importlib.import_module('plan7_'+('report' if op=='verify' else op)),op)()
