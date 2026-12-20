"""Execute, resume, or validate stage 6–11 of the third steel panel search."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("OMP_NUM_THREADS","1")
from plan3_fit import (ex, DIAG, D, OUT, M, BASE, POOLS, SHAPES, STAGES, SPECTRAL, PANEL, MAN, Session,
                       digest, hash_ids, split, write, read, path_of, location, environment)
from plan3_score import LEGACY, MAIN, Score, scores_for, winner7, core, conditions, eligible, all_scores

LOCK=DIAG/"封存清单.json"
ROOT=ex.ROOT


def verify_old():
    freeze=read(D/"diagnostics/plan2/冠军冻结.json")
    for f,h in freeze["source_environment_for_reproduction"]["source_sha256"].items():
        assert digest(DIAG/"legacy"/f)==h,f
    for fit in freeze["member_fits"]:
        assert fit["training_snapshot_sha256"]==MAN["snapshots"][fit["snapshot"]]
        for f in fit["folds"]:
            assert digest(ROOT/f["path"])==f["sha256"]
    assert freeze["fixed_panel"]==MAN["fingerprint"]


def dry():
    verify_old()
    print("Reused",LEGACY,"plus 24 replace_b folds")
    for st,pairs in STAGES.items():
        print("Stage",st,pairs)
    print("9 + old/W, 10 conditional RD16, T/W, Klearn12 and mix_hist08")
    for pool,ids in POOLS.items():
        for s in SHAPES:
            tr=split(ids,s)
            print(pool,s,len(tr),hash_ids(tr),"repair" if len(tr)%32==1 else "normal")


def verify():
    verify_old()
    freeze=read(LOCK)
    for f,h in freeze["sha256"].items():
        assert digest(ROOT/f)==h,f
    scores=all_scores()
    best=eligible(scores.values())
    assert (best.name,best.n)==(freeze["winner"],freeze["n_correct"])
    print("Verified",best.name,best.n,len(freeze["sha256"]),"files")


def reproduce(a,resume):
    trial=Session(a.pool=="mix_hist08")
    trained=trial.fit(*a.key,42,"110x70",root=DIAG/"复现",resume=resume,force=True)
    src=path_of(*a.key,42,"110x70",a.root)
    ref=read(src)
    def preds(j):
        return {p["id"]:p["prediction"] for p in j["predictions"]}
    p,q=preds(ref),preds(trained)
    assert p.keys()==q.keys()
    diff=[i for i in p if p[i]!=q[i]]
    drift={k:max(abs(u-v) for u,v in zip(vals,trained["frontend_learned"][k]))
           for k,vals in ref["frontend_learned"].items()}
    out=dict(name=a.name,fold="110x70",seed=42,n=len(p),source_sha256=digest(src),differences=diff,
             reference=ref["n_correct"],reproduced=trained["n_correct"],max_abs_difference=drift)
    write(DIAG/"复现核查.json",out)
    print(out)
    if diff or any(drift.values()):
        raise RuntimeError("Review reproducibility drift before sealing")


def freeze(scores):
    verify_old()
    ranked=sorted(scores.values(),key=lambda a:a.rank,reverse=True)
    best=eligible(ranked)
    dpf=eligible([a for a in ranked if a.model!="panel_cnn"])
    names={ranked[0].name,best.name,dpf.name,scores[M,BASE].name}
    names.update(a.name for a in ranked if a.pool in (best.pool,dpf.pool) and a.model in
                 (BASE,"route_0_frozen","P8_frozen","panel_cnn"))
    env=read(DIAG/"训练池.json")["environment"]
    assert env==environment()
    sources={ROOT/p for p in env["sha256"]} | set(D.glob("plan3*.py"))
    sources.update([ROOT/"钢板四分类_面板搜索第三批_执行计划.md",D.parent/"recordings_inventory.py",
                    D.parent/"recordings_inventory_steel.csv"])
    for p in sources:
        target=DIAG/"source"/p.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(p,target)
    files=set(sources)|{D/"第三批报告.md"}
    for a in scores.values():
        files.update(a.paths)
        files.add(location(*a.key,a.root)/"summary.json")
    files.update(p for p in DIAG.rglob("*") if p.is_file() and p!=LOCK and
                 p.suffix in (".py",".json",".csv",".md",".png",".pdf",".svg"))
    write(LOCK,dict(winner=best.name,n_correct=best.n,n=6216,absolute=ranked[0].name,best_dpf=dpf.name,
          selected=sorted(names),panel=MAN["fingerprint"],seeds=ex.SEEDS,environment=env,
          command="python experiments/steel_dataset_search/plan3.py --verify-frozen",
          reproduce="python experiments/steel_dataset_search/plan3.py --reproduce-frozen",
          results=[dict(name=a.name,config=list(a.key),n_correct=a.n,minimum=float(a.floor),condition=a.protocol)
                   for a in ranked],sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}))
    verify()


def execute(stages,resume):
    verify_old()
    session=None
    def train(pair):
        nonlocal session
        if session is None:
            session=Session()
        session.train(*pair,resume)
        a=Score(*pair)
        print("Validated",a.name,a.n,a.worst[0],float(a.floor),flush=True)
    for st in stages:
        print("Stage",st,flush=True)
        if st==7:
            from plan3_test import test
            test()
        for pair in STAGES.get(st,[]):
            train(pair)
        if st==9:
            w=winner7(scores_for([(M,m) for m in SPECTRAL]))
            train(("old",w.model))
        if st==10:
            scores=core()
            decisions=conditions(scores)
            write(DIAG/"条件判定.json",decisions)
            for pair,go,why in decisions:
                print(pair,go,why,flush=True)
                if not go:
                    continue
                if pair[0]=="mix_hist08":
                    try:
                        session=Session(history=True)
                    except ValueError as e:
                        if "lack the common" not in str(e):
                            raise
                        write(DIAG/"历史池窗口不足.json",dict(reason=str(e)))
                        continue
                train(pair)
        if st==11:
            scores=all_scores()
            reproduce(eligible(scores.values()),resume)
            from plan3_analysis import report
            report(scores)
            freeze(scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",nargs="+",choices=range(6,12),type=int,default=list(range(6,12)))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--verify-frozen",action="store_true")
    parser.add_argument("--reproduce-frozen",action="store_true")
    args=parser.parse_args()
    if args.verify_frozen:
        verify()
    elif args.reproduce_frozen:
        verify()
        import tempfile
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            a=eligible(all_scores().values())
            replay=Session(a.pool=="mix_hist08").fit(*a.key,42,"110x70",root=Path(tmp),force=True)
            ref=read(path_of(*a.key,42,"110x70",a.root))
            assert replay["frontend_learned"]==ref["frontend_learned"]
            assert [p["prediction"] for p in replay["predictions"]]==[p["prediction"] for p in ref["predictions"]]
            print("Replay matched",a.name)
    elif args.dry_run:
        dry()
    elif LOCK.exists():
        verify()
    else:
        dry()
        execute(args.stage,args.resume)
