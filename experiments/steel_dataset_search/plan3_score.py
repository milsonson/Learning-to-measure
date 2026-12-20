"""Paired scoring for all complete configurations. Selection never pools seed logits."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import log2
import json
from plan3_fit import (ex, run, D, DIAG, OUT, read, write, POOLS, PANEL, SHAPES, M, BASE,
                       SPECTRAL, CNN, F, STAGES, location, path_of, MAN, hash_ids, digest)

KEYS = [(s,i) for s in ex.SEEDS for i in PANEL]
CELLS = [(s,c) for s in SHAPES for c in ex.CLASSES]
TAGS = {"cell": lambda s,r:(r["shape"],r["thickness"]),
        "sub":lambda s,r:(r["shape"],r["thickness"],r["device"]),
        "recording":lambda s,r:r["recording"], "device":lambda s,r:r["device"],
        "shape":lambda s,r:r["shape"], "thickness":lambda s,r:r["thickness"],
        "cohort":lambda s,r:r["cohort"], "seed":lambda s,r:s}
GROUPS={t:defaultdict(set) for t in TAGS}
for j,(seed,i) in enumerate(KEYS):
    for t,fn in TAGS.items():
        GROUPS[t][fn(seed,PANEL[i])].add(j)
assert [len(GROUPS[t]) for t in TAGS]==[36,52,113,2,9,4,3,3]
LEGACY=[(s,BASE) for s in ("mix_c","old","new","replace_bc","mix_abc","replace_c","replace_bc_bal",
                            "mix_c_bal","mix_abc_bal","replace_bc_reduced_b","slow_front")]
LEGACY += [(s,F) for s in ("old","new")]
LEGACY += [(M,"route_0_"+a) for a in ("ordinal","dro","dro_eta010","tilt","tilt_edge")]
MAIN = [pair for stage in STAGES.values() for pair in stage]
LEGACY_POOLS=read(D/"训练候选设备清单.json")["candidates"]


def model_name(m):
    return {BASE:"L8", F:"F8", CNN:"CNN", "P8_frozen":"P8"}.get(m,m.removeprefix("route_0_"))


class Score:
    def __init__(self, pool, model):
        self.key=(pool,model)
        self.pool,self.model=pool,model
        self.name=pool+"/"+model_name(model)
        self.legacy=self.key in LEGACY
        self.root=D if self.legacy else OUT
        self.paths=[]
        self.fronts={}
        self.seconds=[]
        if self.legacy:
            fingerprint=LEGACY_POOLS[pool]["fingerprint"]
        else:
            table=read(DIAG/("历史池.json" if pool=="mix_hist08" else "训练池.json"))
            fingerprint=table["fingerprints"][pool]
            env=ex.sha256(json.dumps(table["environment"],sort_keys=True).encode()).hexdigest()
        predictions={}
        for seed in ex.SEEDS:
            for shape in SHAPES:
                path=path_of(pool,model,seed,shape,self.root)
                fit=read(path)
                self.paths.append(path)
                assert (fit["fold"],fit["seed"],fit["epochs"],fit["model"])==(shape,seed,40,model),path
                assert fit["fixed_panel"]==MAN["fingerprint"] and fit["training_fingerprint"]==fingerprint,path
                assert fit["common_window_ms"]==[0,148.02721088435374],path
                assert fit["steel_band_plan"]==ex.PLAN_JSON
                self.lr=fit["frontend_lr"]
                assert self.lr==(0 if model.endswith("frozen") or model==CNN else .0001 if pool=="slow_front" else .001)
                self.mode="无前端" if model==CNN else "冻结" if self.lr==0 else "学习"
                self.params=fit["parameters"]["head"]+fit["frontend_trainable_parameters"]
                self.fronts[seed,shape]=fit["frontend_learned"]
                if not self.legacy:
                    assert env==fit["environment_sha256"]
                    if pool in POOLS:
                        tr=[i for i in POOLS[pool] if PANEL[i]["shape"]!=shape]
                        assert hash_ids(tr)==fit["fold_training_ids_sha256"]
                        assert len(tr)==fit["n_train"]
                        assert fit["batchnorm_tail"]==([31,2] if len(tr)%32==1 else [])
                    if "reused_from" not in fit:
                        self.seconds.append(fit["seconds"])
                ps=fit["predictions"]
                assert len(ps)==fit["n"] and sum(p["prediction"]==p["target"] for p in ps)==fit["n_correct"]
                for p in ps:
                    i=p["id"]
                    assert (seed,i) not in predictions and PANEL[i]["shape"]==shape and PANEL[i]["thickness"]==p["target"]
                    assert p["prediction"] in ex.CLASSES
                    predictions[seed,i]=p["prediction"]
        assert len(predictions)==6216
        self.pred=[predictions[k] for k in KEYS]
        self.ok={j for j,(_,i) in enumerate(KEYS) if self.pred[j]==PANEL[i]["thickness"]}
        self.n=len(self.ok)
        summary=read(location(pool,model,self.root)/"summary.json")
        assert (summary["n"],summary["n_correct"])==(6216,self.n)
        self.metrics={k:{c:Fraction(len(idx & self.ok),len(idx)) for c,idx in g.items()} for k,g in GROUPS.items()}
        for g in GROUPS.values():
            assert sum(len(idx & self.ok) for idx in g.values())==self.n
        self.cells=self.metrics["cell"]
        self.worst=sorted(CELLS,key=self.cells.get)[:3]
        self.floor=self.cells[self.worst[0]]
        self.low=sum(v<Fraction(3,10) for v in self.cells.values())
        self.warn=sum(v<Fraction(4,10) for v in self.cells.values())
        self.w3=sum(self.cells[k] for k in self.worst)/3
        self.rank=(self.n,self.floor,-self.warn,self.w3,-self.params,self.legacy)
        self.protocol="CNN 无物理前端" if model==CNN else f"前端 {self.mode} lr {self.lr:g}"


def eligible(scores, threshold=30):
    return next((x for x in sorted(scores,key=lambda x:x.rank,reverse=True) if x.floor*100>=threshold),None)


def winner7(scores):
    arms=[scores[M,m] for m in SPECTRAL]
    return eligible(arms) or max(arms,key=lambda x:x.rank)


def conditions(scores):
    w=winner7(scores)
    b=scores[M,BASE]
    r,d=[scores[M,m] for m in ("R12","D12")]
    nr,nd=len(r.ok-b.ok-d.ok),len(d.ok-b.ok-r.ok)
    t=eligible([scores[s,BASE] for s in POOLS])
    k,g=[scores[M,m] for m in ("Kphys12","Kgrid12")]
    gain=sum(len(k.ok&GROUPS["thickness"][c])-len(b.ok&GROUPS["thickness"][c]) for c in ("0.8","1.0"))
    top=eligible(scores.values())
    focus=top.cells["110x70","0.8"]
    return [((M,"RD16"),not r.low and not d.low and min(nr,nd)>=32,
             f"R、D 各自独有救回 {nr}、{nd} 次，低于 30% 的格数为 {r.low}、{d.low}"),
            ((t.pool,w.model),t.pool not in ("old",M) and not w.low and (w.n>b.n or w.floor>b.floor),
             f"合格 L8 训练池首位 {t.pool}，最佳新增读数 {w.model}，相对基准净增 {w.n-b.n:+} 次"),
            ((M,"Klearn12"),k.n>max(b.n,g.n) and not k.low and 2*gain>k.n-b.n,
             f"7K 相比 7G 和 L8 分别净增 {k.n-g.n:+}、{k.n-b.n:+} 次，0.8 和 1.0 合计 {gain:+} 次，低于 30% 的格数为 {k.low}"),
            (("mix_hist08",BASE),focus<Fraction(1,2),
             f"主矩阵合格首位 {top.name} 的 110×70 / 0.8 为 {100*float(focus):.2f}%")]


def scores_for(pairs):
    return {k:Score(*k) for k in pairs}


def core():
    scores=scores_for(LEGACY+MAIN)
    w=winner7(scores)
    scores["old",w.model]=Score("old",w.model)
    return scores


def all_scores():
    scores=core()
    for pair,go,_ in conditions(scores):
        if go and not (pair[0]=="mix_hist08" and (DIAG/"历史池窗口不足.json").exists()):
            scores[pair]=Score(*pair)
    return scores


if __name__=="__main__":
    for pair in LEGACY+MAIN:
        if pair in LEGACY or (location(*pair)/"summary.json").exists():
            a=Score(*pair)
            print(a.name,a.n,a.worst[0],float(a.floor),a.params)
