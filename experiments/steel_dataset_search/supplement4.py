"""Stage 18 training and stage 19 preflight. No automatic independent scoring."""
import argparse,subprocess
from supplement4_fit import *
import supplement4_validation as val
import supplement4_analysis as analysis
SEAL=OUT/'新增文件哈希.json'
def files():
    return [analysis.REPORT,*D.glob('supplement4*.py'),*[p for p in OUT.rglob('*') if p.is_file()
             and p!=SEAL and val.V not in p.parents and p.suffix in {'.csv','.json','.sha256'}]]
def hashes():
    return {rel(p):digest(p) for p in sorted(files())}
def verify_new():
    frozen()
    check_pair()
    seal=read(SEAL)
    assert seal['parent']==PIN and seal['sha256']==hashes()
    assert all(len(read(RESULT/m/'summary.json')['folds'])==27 for m in TRAINABLE)
    assert len(list(RESULT.glob('*/seed_*/*/result.json')))==54
    print('verified supplement',len(seal['sha256']),'files, 54/54 folds')
def launch(count,first=False):
    processes=[subprocess.Popen([sys.executable,'-X','utf8','-u',str(D/'supplement4_fit.py'),str(i),str(count),
                    *(['pilot'] if first else [])]) for i in range(count)]
    if any([p.wait() for p in processes]):
        raise RuntimeError('Training incomplete. Review worker failures before resuming.')
def resume():
    if SEAL.exists():
        verify_new()
        return
    lock()
    check_pair()
    if any(not target(m,*FOLDS[0]).exists() for m in TRAINABLE):
        launch(2,True)
    if any(not target(m,*k).exists() for k in FOLDS for m in TRAINABLE):
        launch(3)
    replay_file=OUT/'开发回放.json'
    if not replay_file.exists() or read(replay_file)['validation_code']!=digest(Path(val.__file__)):
        val.replay()
    a=session()
    write(OUT/'环境.json',dict(environment=a.env,environment_sha256=a.identity,
        train_reference=rel(f.OUT/'训练池.json'),order_reference=rel(D/'评测清单.json'),seeds=ex.SEEDS))
    analysis.report(a)
    frozen()
    write(SEAL,dict(parent=PIN,sha256=hashes()))
    verify_new()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    for key in ('preflight','resume','verify','replay'):
        group.add_argument('--'+key,action='store_true')
    for key in ('check-manifest','lock-independent','score-independent'):
        group.add_argument('--'+key,type=Path)
    args=parser.parse_args()
    if args.preflight:
        lock()
        check_pair()
    elif args.verify:
        verify_new()
    elif args.replay:
        val.replay()
    elif args.check_manifest:
        val.independent('check',args.check_manifest)
    elif args.lock_independent or args.score_independent:
        verify_new()
        val.independent('lock' if args.lock_independent else 'score',args.lock_independent or args.score_independent)
    else:
        resume()
if __name__=='__main__':
    main()
