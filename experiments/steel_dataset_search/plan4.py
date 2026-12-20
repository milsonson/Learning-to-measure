"""Run from project root with python -X utf8 experiments/steel_dataset_search/plan4.py --resume."""
import argparse
from pathlib import Path
from plan4_fit import *
from plan4_guard import PARENT
import plan4_channel as channel
import plan4_attribution as attr
import plan4_test

LOCK=OUT/'封存清单.json'
DOC=D/'逐频率衰减_原理与验证.md'
REPORT=D/'第四批报告.md'

def frozen():
    verify()
    lock=read(LOCK)
    for k,v in lock['sha256'].items():
        assert digest(ROOT/k)==v,k
    print('verified',len(lock['sha256']))
    return lock

def reproduce(a,selected):
    result={}
    for m in dict.fromkeys(selected):
        print('reproduce',m,flush=True)
        result[m]=fit(a,m,*FOLDS[0],repro=True)
    return result

def seal(selected,models):
    verify()
    paths=[PARENT,REPORT,DOC,*ROOT.glob('*第四批_执行计划.md'),*D.glob('plan4*.py')]
    paths+=[ROOT/k for k in read(PARENT)['sha256'] if k.endswith('.py')]
    paths+=[f for base in [OUT,RESULT] for f in base.rglob('*') if f.is_file() and
            f!=LOCK and f.suffix in ['.json','.csv','.py','.md','.png']]
    write(LOCK,dict(selected=selected,models=models,folds=len(models)*27,
        command='python -X utf8 experiments/steel_dataset_search/plan4.py --resume',
        sha256={f.relative_to(ROOT).as_posix():digest(f) for f in paths}))
    frozen()

def status(m):
    df=attr.pd.concat([attr.frame(read(path(m,*f))) for f in FOLDS],ignore_index=True)
    ref=attr.pd.concat([attr.frame(read(path(BASE,*f))) for f in FOLDS],ignore_index=True)
    assert df[['id','seed','target']].equals(ref[['id','seed','target']])
    cells=df.groupby('cell').ok.mean()
    todo=[k for k in MODELS[:-2] if not (RESULT/k/'summary.json').exists()]
    secs=sum(q['seconds'] for q in read(RESULT/m/'summary.json')['folds'])
    print(m,'27/27',df.ok.sum(),'/6216',cells.idxmin(),round(cells.min(),5),
          'rescued',(~ref.ok&df.ok).sum(),'broken',(ref.ok&~df.ok).sum(),
          'remaining main groups',len(todo),'est min',round(secs*len(todo)/60),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',type=int,nargs='+',choices=range(12,18),default=list(range(12,18)))
    for name in ('dry-run','resume','verify-frozen','reproduce-frozen'):
        parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.verify_frozen or args.reproduce_frozen:
        lock=frozen()
        if args.reproduce_frozen:
            assert reproduce(session(),lock['selected'])==read(OUT/'技术复现.json')
            frozen()
        return
    verify()
    stages=args.stage
    groups={13:[BASE],14:attr.ABL,15:MODELS[15:17],16:MODELS[-2:]}
    if args.dry_run:
        for stage,models in groups.items():
            if stage in stages:
                for m in models:
                    for s,h in FOLDS:
                        print(stage,'conditional' if stage==16 else 'main',m,mask(m),s,h,hash_ids(ids(h)),path(m,s,h))
                    print(RESULT/m/'summary.json')
        print(OUT,'channel, CSV, PNG, JSON',DOC,REPORT)
        return
    if not set(stages)-{12}:
        return
    a=session()
    for stage in sorted(set(stages)):
        if stage==12:
            continue
        print('STAGE',stage,flush=True)
        if stage==17:
            import plan4_analysis
            models=MODELS if read(OUT/'追加判据.json')['trigger'] else MODELS[:-2]
            for m in models:
                for f in FOLDS:
                    assert read(path(m,*f))['environment_sha256']==a.key
            selected=plan4_analysis.report(models)
            write(OUT/'技术复现.json',reproduce(a,selected))
            seal(selected,models)
            continue
        if stage==13:
            plan4_test.test()
        if stage==14:
            assert read(OUT/'复现核验.json')['margin_error']<=1e-6
        if stage==15:
            assert (OUT/'channel/L8/seed_42/110x70.json').exists()
            plan4_test.test()
        if stage==16:
            for m in channel.TEST[:-2]:
                for s,h in FOLDS:
                    j,net=fit(a,m,s,h,True)
                    channel.measure(a,j,net,*indices(a,h))
            if not channel.summarize(channel.TEST[:-2]):
                continue
        for m in groups[stage]:
            train(a,m,args.resume,channel.measure)
            status(m)
        if stage==13:
            attr.analyse(a)
        if stage==16:
            assert channel.summarize(channel.TEST)
if __name__=='__main__':
    main()
