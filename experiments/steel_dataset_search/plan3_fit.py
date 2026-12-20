"""Third panel batch. Shared fold execution and immutable data identities."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import platform
import sys
import numpy as np
import torch
import execute as ex
from plan3_preflight import pool_ids

D = ex.HERE
OUT = D / "plan3"
DIAG = D / "diagnostics/plan3"
read, write = ex.read_json, ex.write_json
run, dx = ex.run, ex.dx
MAN = read(D / "评测清单.json")
PANEL = {r["sample_id"]: r for r in MAN["rows"]}
SHAPES = sorted({r["shape"] for r in PANEL.values()})
POOLS = pool_ids(PANEL)
BASE = "route_0"
M = "mix_c"
CNN = "panel_cnn"
F = "route_0_frozen"
SPECTRAL = ("R12", "D12", "Z12", "Kphys12", "Kgrid12")
STAGES = {6: [("replace_b", BASE)], 7: [(M, m) for m in SPECTRAL],
          8: [(s, BASE) for s in ("old_plus_h", "mix_no_h", "shared_only", "mix_no_old", "mix_plus_b", "mix_plus_g")],
          9: [(M, F)] + [(s, m) for m in ("P8_frozen", CNN) for s in ("old", M)] + [(M, "Dup12")]}
DEVICE = torch.device("cuda")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hash_ids(ids):
    return sha256(json.dumps(ids).encode()).hexdigest()


def environment():
    legacy = read(D / "diagnostics/plan2/冠军冻结.json")["source_environment_for_reproduction"]["source_sha256"]
    files = [ex.ROOT / f for f in legacy] + [D/"plan3_fit.py", D/"plan3_preflight.py",
             ex.ROOT/"diffphys/dpf/scenarios.py", D/"device_data.py", *D.glob("*清单.json")]
    return dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), system=platform.platform(), threads=torch.get_num_threads(),
                sha256={p.relative_to(ex.ROOT).as_posix(): digest(p) for p in files})


def location(pool, model, root=OUT):
    return root / ("results_" + pool) / ex.ARM / model


def path_of(pool, model, seed, shape, root=OUT):
    return location(pool, model, root) / f"seed_{seed}" / shape / "result.json"


def split(ids, shape):
    return [i for i in ids if PANEL[i]["shape"] != shape]


def history_rows():
    wanted = {f"1207_{s}_0.8_{t}" for s in ("210sq", "280x130") for t in (1, 2)}
    extra = [r for r in dx.scan_steel("expanded_1207_08_half") if ex.recording_id(r) in wanted]
    assert len(extra) == 61 and len({r["sha256"] for r in extra}) == 61
    assert dx.steel_fingerprint(extra) == "e229191f24f3a1fd8babfec8e22cb3efd558782a70dc5e28ceb0fd0031cacf57"
    return extra


class Session:
    def __init__(self, history=False):
        env = environment()
        self.identity = sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
        self.env = env
        assert self.env["threads"] == 1
        rows = {r["sample_id"]: r for ds in (ex.OLD, ex.NEW) for r in dx.scan_steel(ds)}
        assert list(rows) == list(PANEL) and dx.steel_fingerprint(list(rows.values())) == MAN["fingerprint"]
        assert all(PANEL[i]["recording"] == ex.recording_id(r) and PANEL[i]["thickness"] == r["label"]
                   and PANEL[i]["shape"] == r["shape"] for i, r in rows.items())
        self.pools = dict(POOLS)
        self.groups = {i: r["recording_sha256"] for i,r in PANEL.items()}
        if history:
            import csv
            extra = history_rows()
            with (D.parent/"recordings_inventory_steel.csv").open(encoding="utf-8-sig") as fp:
                paths = {r["recording"]: Path(r["path"]) for r in csv.DictReader(fp)}
            assert not {r["sha256"] for r in extra} & {r.get("sha256") or digest(r["path"]) for r in rows.values()}
            self.pools["mix_hist08"] = POOLS[M] + [r["sample_id"] for r in extra]
            for r in extra:
                i = r["sample_id"]
                assert i not in rows
                rows[i] = r
                self.groups[i] = digest(paths[ex.recording_id(r)])
            assert len(set(self.groups.values())) == 117
        self.rows = rows
        self.index = {sid: n for n, sid in enumerate(rows)}
        rec = list(rows.values())
        cache = dx.load_spectrograms(DEVICE, "panel3_hist08" if history else "expanded_1211_fixed_panel", rec)
        assert cache["sample_ids"] == list(rows) and cache["fingerprint"] == dx.steel_fingerprint(rec)
        data = run.steel_common_window(dict(x=cache["spec"], mask=cache["mask"], ids=list(rows),
            group=[r["shape"] for r in rec], classes=ex.CLASSES, y=torch.tensor([ex.CLASSES.index(r["label"]) for r in rec]),
            geometry=dict(sr=dx.SR, n_fft=dx.N_FFT, hop=dx.HOP, n_frames=dx.N_FRAMES, pre_frames=dx.PRE_FRAMES)))
        for k in ("x", "mask", "fit_mask"):
            data[k] = data[k].to(DEVICE)
        assert data["fit_mask"][:, dx.PRE_FRAMES:].all() and torch.isfinite(data["x"]).all()
        self.data = data
        self.fps = {k: dx.steel_fingerprint([rows[i] for i in ids]) for k,ids in self.pools.items()}
        for k in self.pools.keys() & MAN["snapshots"].keys():
            assert self.fps[k] == MAN["snapshots"][k]
        write(DIAG / ("历史池.json" if history else "训练池.json"),
              dict(environment=env, ids=self.pools, fingerprints=self.fps, recordings=self.groups,
                   panel=MAN["fingerprint"], geometry=data["geometry"], common_window_ms=data["common_window_ms"]))

    def fit(self, pool, model, seed, shape, root=OUT, resume=False, force=False):
        ids = [i for i in self.pools[pool] if self.rows[i]["shape"] != shape]
        tr = np.array([self.index[i] for i in ids])
        test = np.array([self.index[i] for i in PANEL if PANEL[i]["shape"] == shape])
        assert len(set(tr)) == len(ids) and not set(tr) & set(test)
        assert not {self.groups[i] for i in ids} & {self.groups[self.data["ids"][i]] for i in test}
        assert len(set(self.data["y"][tr].tolist())) == 4
        path = path_of(pool, model, seed, shape, root)
        reuse = pool == "replace_b" and shape != "280x130" and not force
        if reuse:
            source = path_of(pool, model, seed, shape, D)
            j = read(source)
            assert j["n_train"] == len(ids) and len(ids)%32 != 1
            assert j["fixed_panel"] == MAN["fingerprint"] and j["training_fingerprint"] == self.fps[pool]
            assert (j["fold"],j["seed"],j["frontend_lr"],j["model"],j["epochs"]) == (shape,seed,.001,BASE,40)
            j.update(reused_from=source.relative_to(ex.ROOT).as_posix(), original_sha256=digest(source))
        lr = 0. if model.endswith("frozen") or model == CNN else .001
        info = dict(fold=shape, seed=seed, model=model, epochs=40, fixed_panel=MAN["fingerprint"],
                    n_train=len(ids), training_snapshot=pool, training_fingerprint=self.fps[pool],
                    fold_training_ids_sha256=hash_ids(ids), environment_sha256=self.identity,
                    batchnorm_tail=[31,2] if len(ids)%32==1 else [], train_samples_per_epoch=len(ids),
                    train_batches_per_epoch=(len(ids)+31)//32, head_lr=.003, frontend_lr=lr,
                    frontend_mode="none" if model==CNN else "learned" if lr else "frozen",
                    common_window_ms=self.data["common_window_ms"], sampling="uniform", steel_band_plan=ex.PLAN_JSON)
        if path.exists():
            existing = read(path)
            if not resume or any(existing.get(k) != v for k,v in info.items()):
                raise ValueError(f"Resume identity mismatch or missing --resume: {path}")
            return existing
        if not reuse:
            start = perf_counter()
            j, net = run.train_fold("steel",model,self.data,tr,test,seed=seed,epochs=40,frontend_lr=lr,
                device=DEVICE, overrides=ex.OVERRIDES, track_test_history=False, keep_singleton_tail=True)
            trace = inference(net,self.data,test)
            assert [(p["id"],p["prediction"]) for p in trace] == [(p["id"],p["prediction"]) for p in j["predictions"]]
            j.update(predictions=trace, seconds=round(perf_counter()-start,3),
                     frozen_parameters=[n for n,p in net.named_parameters() if not p.requires_grad],
                     trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                     config=run.config("steel",model,ex.OVERRIDES))
            if model!=CNN:
                bn=net.head.norm
                j["batchnorm"]=dict(running_mean=bn.running_mean.tolist(),running_var=bn.running_var.tolist())
            print(pool,model,seed,shape,j["n_correct"],"/",j["n"],j["seconds"],flush=True)
        j.update(info)
        write(path,j)
        return j

    def train(self, pool, model, resume):
        fits=[]
        for seed in ex.SEEDS:
            for shape in SHAPES:
                fits.append(self.fit(pool,model,seed,shape,resume=resume))
                if len(fits)==3:
                    print("ETA full config minutes",round(sum(f["seconds"] for f in fits)*9/60,1),flush=True)
        summary=dict(model=model, dataset=pool, fixed_panel=MAN["fingerprint"], n=sum(f["n"] for f in fits),
            n_correct=sum(f["n_correct"] for f in fits),folds=[{k:j[k] for k in ("seed","fold","n","n_correct","seconds")} for j in fits])
        assert summary["n"]==6216
        write(location(pool,model)/"summary.json",summary)
        print("DONE",pool,model,summary["n_correct"],flush=True)


@torch.inference_mode()
def inference(net, data, test):
    net.eval()
    rows=[]
    for start in range(0,len(test),32):
        idx=test[start:start+32]
        x,m=data["x"][idx].float(),data["fit_mask"][idx].float()
        cnn=isinstance(net,run.PanelCNN)
        if cnn:
            logits=net(x,m)
        else:
            z=net.frontend(x,m)
            norm=net.head.norm(z)
            logits=net.head.mlp(norm)
            z,norm=z.tolist(),norm.tolist()
        prob=logits.softmax(1).tolist()
        for b,(i,c,l) in enumerate(zip(idx,logits.argmax(1).tolist(),logits.tolist())):
            row=dict(id=data["ids"][i],target=ex.CLASSES[data["y"][i]],prediction=ex.CLASSES[c],probability=prob[b],logits=l)
            if not cnn:
                row.update(readings=z[b],standardised=norm[b])
            rows.append(row)
    return rows
