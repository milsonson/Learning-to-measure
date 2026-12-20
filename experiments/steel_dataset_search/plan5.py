"""Fifth batch only. Stages 20–23. Run from repository root."""
from plan5_base import *
import sys,subprocess,argparse
import plan5_geometry as geom
import plan5_scoring as scoring
import plan5_acoustic as acoustic
import plan5_mechanism as mechanism
import plan5_checks as checks
import plan5_plots as plots
import plan5_report as report
INDEX=OUT/'文件哈希.json'
def hashes():
    files=[PLAN,D/'第五批报告.md',*D.glob('plan5*.py'),*[p for p in OUT.rglob('*') if p.is_file() and p!=INDEX and p.suffix!='.tmp']]
    return {rel(k):digest(k) for k in sorted(files)}
def verify():
    frozen()
    lock=read(INDEX)
    assert lock['complete'] and lock['files']==hashes()
    assert read(OUT/'protocol.json')==json.loads(json.dumps(scoring.build_protocol()))
    tot=0
    df=csv('评测/总表').set_index('model')
    conf=csv('评测/混淆')
    sub=csv('评测/分层')
    for m in OLD+list(NEW):
        t=panel(m)
        score=macro(t)
        cm=conf[conf.model==m].set_index('target').loc[list(C),list(C)]
        heat=sub[(sub.level=='shape+target')&(sub.model==m)]
        assert len(heat)==36 and heat.n.sum()==6216
        assert all(abs(score-v)<1e-9 for v in [np.diag(cm).mean(),heat.score.mean(),df.loc[m,'score']])
        if m in NEW:
            j=read(folder(m)/'summary.json')
            assert j['complete'] and len(j['folds'])==27 and abs(score-j['macro36'])<1e-10
            assert all(digest(path(m,r['seed'],r['fold']))==r['sha256'] for r in j['folds'])
            tot+=len(j['folds'])
    assert tot==162
    print('verified',len(lock['files']),'files;',tot,'new folds; 11 macro/matrix checks')
def trained():
    for m in NEW:
        bad=list(folder(m).glob('seed_*/*/failure.json'))
        if bad:raise RuntimeError(f'Numerical failure, results retained: {bad}')
    return all(path(m,*key).exists() for m in NEW for key in FOLDS)
def train():
    if not trained():
        for pilot in [True,False]:
            keys=FOLDS[:1] if pilot else FOLDS[1:]
            if all(path(m,*k).exists() for k in keys for m in NEW):continue
            workers=[subprocess.Popen([sys.executable,'-X','utf8','-u',str(D/'plan5_fit.py'),str(i),'3',
                         *(['pilot'] if pilot else [])]) for i in range(3)]
            if any([w.wait() for w in workers]):raise RuntimeError('Review failed worker; resume unchanged jobs')
    assert trained()
    a=s4.session()
    for m in NEW:scoring.finish(a,m)
def finalise():
    frozen()
    assert trained()
    train()
    for name,mod in [('声学',acoustic),('判别',mechanism)]:
        marker=read(OUT/name/'验收.json')
        assert marker['complete'] and marker['code']==digest(Path(mod.__file__))
    checks.historical();checks.devices();checks.directions()
    geom.geometry(OLD+list(NEW))
    if not (OUT/'几何/合成正功率.csv').exists():geom.synthetic(s4.session())
    print(scoring.metrics(OLD+list(NEW))[['model','mode','lr','score','delta_pp']])
    write(OUT/'protocol.json',scoring.build_protocol())
    plots.geometry();plots.intervention();plots.controls();plots.scan()
    for m in OLD+list(NEW):plots.heat(m)
    report.report()
    frozen()
    write(INDEX,dict(version=1,complete=True,parents=read(PARAM)['parents'],files=hashes()))
    verify()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    flags=p.add_mutually_exclusive_group()
    for name in ('preflight','resume','verify','train','acoustic','mechanism','report'):
        flags.add_argument('--'+name,action='store_true')
    args=p.parse_args()
    if args.verify or INDEX.exists():
        verify()
        return
    if args.preflight or not (OUT/'预检.json').exists():preflight()
    else:prereg()
    if args.preflight:return
    if args.acoustic:return acoustic.main()
    if args.mechanism:
        geom.synthetic(s4.session())
        return mechanism.main()
    if args.train:return train()
    if not args.report:
        for name,mod in [('声学',acoustic),('判别',mechanism)]:
            mark=OUT/name/'验收.json'
            if not mark.exists() or read(mark)['code']!=digest(Path(mod.__file__)):mod.main()
        train()
    finalise()
if __name__=='__main__':main()
