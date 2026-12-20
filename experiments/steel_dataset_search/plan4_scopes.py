"""Preserve all three scoring scopes from the sealed panel. No fitting or audio I/O."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = HERE / "diagnostics/plan3/封存清单.json"
OUT = HERE / "diagnostics/plan4/scopes"
SIZES = {"旧版": 1896, "新版": 1918, "并集": 2072}
LABELS = ("0.5", "0.8", "1.0", "1.5")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def persist(name, data):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different archived table: {path}")
    else:
        path.write_bytes(data)
    return digest(data)


def main():
    lock = json.loads(LOCK.read_bytes())

    def checked(path):
        data = path.read_bytes()
        if digest(data) != lock["sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Sealed input changed: {path}")
        return json.loads(data)

    meta = checked(HERE / "评测清单.json")
    assert meta["fingerprint"] == lock["panel"]
    panel = {r["sample_id"]:r for r in meta["rows"]}
    assert len(panel) == len(meta["rows"]) == 2072
    seeds = lock["seeds"]
    assert seeds == [42,7,123]
    scopes = {"旧版":{"shared","old_only"}, "新版":{"shared","new_only"},
              "并集":{"shared","old_only","new_only"}}
    ids = {s: [i for i,r in panel.items() if r["cohort"] in groups] for s,groups in scopes.items()}
    assert {s:len(v) for s,v in ids.items()} == SIZES
    assert set(ids["旧版"]) | set(ids["新版"]) == set(panel)
    assert len(set(ids["旧版"]) & set(ids["新版"])) == 1742
    tables = {name:[] for name in ("三口径总表","逐格","混淆矩阵","逐种子","样本归属")}
    for i,r in panel.items():
        tables["样本归属"].append(dict(**r,旧版=int(r["cohort"]!="new_only"),新版=int(r["cohort"]!="old_only"),并集=1))
    coverage = Counter()
    for a in lock["results"]:
        pool,model = a["config"]
        roots = [p / ("results_"+pool) / "common_window/4n/p050" / model for p in (HERE,HERE/"plan3")]
        folders = [p for p in roots if (p/"summary.json").relative_to(ROOT).as_posix() in lock["sha256"]]
        assert len(folders)==1, a
        folder=folders[0]
        summary=checked(folder/"summary.json")
        assert summary["n_correct"] == a["n_correct"] and summary["n"]==6216
        pred={}
        for seed in seeds:
            for shape in sorted({r["shape"] for r in panel.values()}):
                j=checked(folder/f"seed_{seed}"/shape/"result.json")
                assert (j["seed"],j["fold"],j["model"],j["fixed_panel"]) == (seed,shape,model,lock["panel"])
                assert j["n_correct"]==sum(q["target"]==q["prediction"] for q in j["predictions"])
                for q in j["predictions"]:
                    i=q["id"]
                    assert (seed,i) not in pred and panel[i]["shape"]==shape and panel[i]["thickness"]==q["target"]
                    assert q["prediction"] in LABELS
                    pred[seed,i]=q["prediction"]
                    if a["name"]==lock["winner"]:
                        coverage.update(k for k in ("logits","readings","standardised") if k in q)
        assert len(pred)==6216
        for scope,part in ids.items():
            head=dict(config=a["name"],condition=a["condition"],scope=scope)
            n,ok,cm,by_seed=Counter(),Counter(),Counter(),Counter()
            for i in part:
                r=panel[i]
                key=(r["shape"],r["thickness"])
                for s in seeds:
                    q=pred[s,i]
                    cm[key[1],q]+=1
                    n[key]+=1
                    ok[key]+=int(q==key[1])
                    by_seed[s]+=int(q==key[1])
            assert len(n)==36 and sum(by_seed.values())==sum(ok.values())==sum(cm[h,h] for h in LABELS)
            assert sum(n.values())==sum(cm.values())==len(part)*3
            if scope=="并集":
                assert sum(ok.values())==a["n_correct"]
            worst=min(sorted(n),key=lambda c:ok[c]/n[c])
            tables["三口径总表"].append(dict(**head,correct=sum(ok.values()),n=sum(n.values()),
                pct=100*sum(ok.values())/sum(n.values()),macro36_pct=mean(100*ok[k]/n[k] for k in n),
                min_cell="/".join(worst),min_correct=ok[worst],min_n=n[worst],min_pct=100*ok[worst]/n[worst],
                lt30=sum(ok[k]*10<3*n[k] for k in n),lt40=sum(ok[k]*10<4*n[k] for k in n)))
            for k in sorted(n):
                tables["逐格"].append(dict(**head,shape=k[0],mm=k[1],correct=ok[k],n=n[k],pct=100*ok[k]/n[k]))
            for h in LABELS:
                tables["混淆矩阵"].append(dict(**head,true_mm=h,**{"pred_"+q:cm[h,q] for q in LABELS}))
            for s in seeds:
                tables["逐种子"].append(dict(**head,seed=s,correct=by_seed[s],n=len(part),pct=100*by_seed[s]/len(part)))
    assert len(tables["三口径总表"])==114
    OUT.mkdir(parents=True,exist_ok=True)
    record=dict(parent_sha256=digest(LOCK.read_bytes()),panel=lock["panel"],seeds=seeds,
                source_sha256=digest(Path(__file__).read_bytes()),winner_field_counts=dict(coverage),files={})
    for name,rows in tables.items():
        buf=io.StringIO(newline="")
        writer=csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        record["files"][name]=dict(rows=len(rows),sha256=persist(name+".csv",buf.getvalue().encode("utf-8-sig")))
    persist("归档核对.json",json.dumps(record,ensure_ascii=False,indent=2).encode())
    for a in tables["三口径总表"]:
        if a["config"] in (lock["winner"],"old/L8"):
            print(a)
    print(record["winner_field_counts"])


if __name__=="__main__":
    main()
