"""Stage 2: run the 120 new double-exclusion fits for validation shape 110x70.

The training set is exactly the old set T minus {g, 110x70}.  The old
``steel4_fit.fit`` is used unchanged for the 40-epoch training loop.  Its
evaluation is on the old full P[110x70] so that the old 331-row counts can be
checked; the official per-sample predictions on T[110x70] are produced by a
second, explicit trace of the trained model on the T indices.
"""
from __future__ import annotations

import argparse
import traceback
from pathlib import Path
from time import perf_counter

import common as C
import npaths as P
import steel4_base as base
import steel4_fit as old_fit

torch = base.torch
FIT_SOURCE = C.rel(Path(__file__))
FIT_SHA = C.sha(Path(__file__))
OLD_TARGET = C.TARGET


def _shaped(rows):
    return [
        {
            "id": r["id"],
            "shape": C.PANEL[r["id"]]["shape"],
            "target": r["target"],
            "prediction": r["prediction"],
            "logits": r["logits"],
            "readings": r["readings"],
        }
        for r in rows
    ]


def restore(a, model_name: str, state: dict):
    net = base.run.build("steel", model_name, a.data, base.ex.OVERRIDES).cuda()
    if getattr(net.frontend, "reliable", False):
        for k in ("template", "ratio"):
            key = "frontend." + k
            if key in state:
                net.frontend.register_buffer(k, torch.tensor(state[key], device="cuda"))
    sd = {
        k: torch.tensor(state[k], dtype=t.dtype)
        for k, t in net.state_dict().items()
    }
    net.load_state_dict(sd)
    return net.eval()


def _same(a, b):
    if (
        isinstance(a, (list, tuple))
        and isinstance(b, (list, tuple))
        and len(a) == len(b)
        and all(isinstance(x, (int, float)) for x in a)
        and all(isinstance(x, (int, float)) for x in b)
    ):
        return bool(base.np.allclose(base.np.asarray(a), base.np.asarray(b), atol=1e-12, rtol=0))
    return a == b


STABLE_FIELDS = (
    "candidate",
    "model",
    "seed",
    "excluded",
    "epochs",
    "head_lr",
    "frontend_lr",
    "frontend_mode",
    "n_train",
    "train_hash",
    "env",
    "key",
    "common_ms",
    "training_fingerprint",
    "panel",
    "steps",
    "actual_peaks",
    "order_sha",
    "rng_before",
    "rng_after",
    "config_sha",
    "initial_sha",
    "loss_sha",
    "edges",
)


def fit_one(a, task, strict=True):
    m = task["candidate"]
    g = task["outer_g"]
    h = task["validation_shape"]
    assert h == OLD_TARGET and g != h
    train = C.t_train_ids([g, h])
    val = C.t_ids(h)
    assert base.f.hash_ids(train) == task["train_ids_sha256"]
    assert base.f.hash_ids(val) == task["validation_ids_sha256"]
    assert len(train) == int(task["n_train"]) and len(val) == int(task["n_validation"])
    old = C.read_json(C.old_fit_ref(m, g, h))
    assert old["candidate"] == m and old["seed"] == 42
    assert old["excluded"] == sorted([g, h])
    assert old["train_hash"] == task["old_train_hash"]

    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    # The old adapter trains on T minus the two excluded shapes.  Its returned
    # rows are the diagnostic P[110x70] rows; the trace below is the official T
    # validation used by the new selection.
    meta, net, rows_p, extras = old_fit.fit(a, m, 42, [g, h], h)
    meta["config_sha"] = base.hashed(meta.pop("config"))
    meta["initial_sha"] = base.hashed(extras["frontend_init"])
    meta["loss_sha"] = base.hashed(extras["loss"])
    rows_t = _shaped(base.f.trace(net, a.data, base.ix(a, val)))
    rows_rev = base.f.trace(net, a.data, base.ix(a, base.ids(g)))

    count_t = C.count_cells(rows_t, h)
    count_p = C.panel_count_cells(rows_p, h)
    count_rev = C.panel_count_cells(rows_rev, g)
    old_p = {c: list(old["scores"][h]["cells"][c]) for c in C.C}
    old_rev = {c: list(old["scores"][g]["cells"][c]) for c in C.C}
    unchanged_cells = {c: count_t[c] == old_p[c] for c in ("0.5", "1.5")}
    field_matches = {k: _same(old.get(k), meta.get(k)) for k in STABLE_FIELDS}
    reproduction = {
        "ok": bool(
            all(field_matches.values())
            and count_p == old_p
            and count_rev == old_rev
            and all(unchanged_cells.values())
        ),
        "fields": field_matches,
        "old_p110x70_counts": old_p,
        "new_p110x70_counts": count_p,
        "old_reverse_counts": old_rev,
        "new_reverse_counts": count_rev,
        "new_T_unchanged_thickness_matches_old": unchanged_cells,
        "old_fit_sha256": C.sha(C.old_fit_ref(m, g, h)),
        "old_fit": C.rel(C.old_fit_ref(m, g, h)),
    }

    # Full restorable state (front-end, classifier and BN buffers) plus the
    # training-side readout statistics used for normalized parameters.
    state = old_fit.state(net)
    mean, sd = old_fit.train_stats(a, net, base.ix(a, train))
    _, half = base.layout(net.frontend)

    # Reload from the saved state and compare the official T predictions.
    net2 = restore(a, meta["model"], state)
    rows_t2 = _shaped(base.f.trace(net2, a.data, base.ix(a, val)))
    labels_ok = [(r["id"], r["target"]) for r in rows_t] == [
        (r["id"], r["target"]) for r in rows_t2
    ]
    pred_ok = [r["prediction"] for r in rows_t] == [r["prediction"] for r in rows_t2]
    readings_max = max(
        abs(x - y) for r, s in zip(rows_t, rows_t2, strict=True) for x, y in zip(r["readings"], s["readings"])
    )
    logits_max = max(
        abs(x - y) for r, s in zip(rows_t, rows_t2, strict=True) for x, y in zip(r["logits"], s["logits"])
    )
    reload_check = {
        "labels_match": labels_ok,
        "predictions_match": pred_ok,
        "readings_max_abs": float(readings_max),
        "logits_max_abs": float(logits_max),
        "ok": bool(labels_ok and pred_ok and readings_max <= 1e-5 and logits_max <= 1e-5),
    }

    result = {
        "candidate": m,
        "model": meta["model"],
        "seed": 42,
        "outer_g": g,
        "validation_shape": h,
        "excluded": sorted([g, h]),
        "validation_set": "T",
        "complete": True,
        "compatible": bool(reproduction["ok"] and reload_check["ok"]),
        "key": meta["key"],
        "env": meta["env"],
        "config": base.cfg(m),
        "config_sha": meta["config_sha"],
        "training_fingerprint": meta["training_fingerprint"],
        "panel": meta["panel"],
        "common_ms": meta["common_ms"],
        "n_train": meta["n_train"],
        "n_validation": len(rows_t),
        "train_ids": train,
        "validation_ids": val,
        "train_ids_sha256": base.f.hash_ids(train),
        "validation_ids_sha256": base.f.hash_ids(val),
        "train_hash": meta["train_hash"],
        "steps": meta["steps"],
        "actual_peaks": meta["actual_peaks"],
        "order_sha": meta["order_sha"],
        "rng_before": meta["rng_before"],
        "rng_after": meta["rng_after"],
        "initial_sha": meta["initial_sha"],
        "loss_sha": meta["loss_sha"],
        "edges": meta["edges"],
        "frontend_init": extras["frontend_init"],
        "frontend_learned": extras["frontend_learned"],
        "state": state,
        "train_mean": mean,
        "train_sd": sd,
        "half_bands_hz": half,
        "counts_T": {c: list(count_t[c]) for c in C.C},
        "predictions": rows_t,
        "diagnostic": {
            "p110x70_counts": {c: list(count_p[c]) for c in C.C},
            "p110x70_old_counts": old_p,
            "reverse_g_counts": {c: list(count_rev[c]) for c in C.C},
            "reverse_g_old_counts": old_rev,
            "new_T_counts": {c: list(count_t[c]) for c in C.C},
        },
        "reproduction": reproduction,
        "reload": reload_check,
        "old_fit": C.rel(C.old_fit_ref(m, g, h)),
        "old_fit_sha256": C.sha(C.old_fit_ref(m, g, h)),
        "source": FIT_SOURCE,
        "source_sha256": FIT_SHA,
        "gpu_memory_allocated": int(torch.cuda.memory_allocated()),
        "gpu_max_memory_allocated": int(torch.cuda.max_memory_allocated()),
        "gpu_memory_reserved": int(torch.cuda.memory_reserved()),
        "seconds": perf_counter() - start,
        "ended": C.now(),
    }
    C.write_json(C.fit_ref(m, g, h), result)
    print(
        "OK",
        m,
        g,
        round(result["seconds"], 2),
        "repro",
        reproduction["ok"],
        "reload",
        reload_check["ok"],
        "n_val",
        len(rows_t),
        C.now(),
        flush=True,
    )
    if strict and not result["compatible"]:
        raise RuntimeError(
            f"reproduction/reload mismatch for {m} {g}; see {C.fit_ref(m, g, h)}"
        )
    return result


def validate_result(path, task):
    j = C.read_json(path)
    m, g, h = task["candidate"], task["outer_g"], task["validation_shape"]
    assert j["complete"] and j["compatible"], path
    assert j["candidate"] == m and j["seed"] == 42 and j["validation_shape"] == h
    assert j["excluded"] == sorted([g, h])
    assert j["train_ids_sha256"] == task["train_ids_sha256"]
    assert j["validation_ids_sha256"] == task["validation_ids_sha256"]
    assert j["n_train"] == int(task["n_train"]) and j["n_validation"] == 224
    assert j["old_fit_sha256"] == task["old_fit_sha256"]
    assert j["reproduction"]["ok"] and j["reload"]["ok"]
    assert j["source_sha256"] == FIT_SHA
    assert len(j["predictions"]) == 224
    assert C.count_cells(j["predictions"], h) == {c: j["counts_T"][c] for c in C.C}
    return j


def rows():
    out = []
    for r in C.csv_rows(P.TASKS):
        r = dict(r)
        for k in ("seed", "n_train", "n_validation", "pilot", "old_steps"):
            r[k] = int(r[k])
        out.append(r)
    return out


def run_tasks(tasks, a, strict=True):
    done = 0
    for task in tasks:
        path = C.fit_ref(task["candidate"], task["outer_g"], task["validation_shape"])
        if path.exists():
            validate_result(path, task)
            print("SKIP", task["candidate"], task["outer_g"], C.now(), flush=True)
            continue
        try:
            fit_one(a, task, strict=strict)
            done += 1
        except Exception:
            out = P.AUD / "异常"
            out.mkdir(parents=True, exist_ok=True)
            name = base.model(task["candidate"]) + "__" + task["excluded"] + ".json"
            C.write_json(
                out / name,
                {
                    "when": C.now(),
                    "task": task,
                    "error": traceback.format_exc(),
                },
            )
            raise
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    assert args.count >= 1 and 0 <= args.part < args.count
    # Verify the locked inputs/code before opening the session.
    import preflight as pre

    pre.verify_existing_protocol()
    tasks = rows()
    if args.pilot:
        tasks = [t for t in tasks if t["pilot"] == 1]
        assert len(tasks) == 2
    tasks = [t for i, t in enumerate(tasks) if i % args.count == args.part]
    print(
        "worker",
        args.part,
        args.count,
        "tasks",
        len(tasks),
        "pilot",
        args.pilot,
        C.now(),
        flush=True,
    )
    worker_file = P.AUD / "工作进程" / f"{args.part}_{args.count}.json"
    start = C.perf_counter()
    started = C.now()
    C.write_json(
        worker_file,
        {
            "part": args.part,
            "count": args.count,
            "tasks": len(tasks),
            "pilot": args.pilot,
            "started": started,
        },
    )
    a = C.session()
    if args.part == 0:
        C.write_env(a)
    done = run_tasks(tasks, a, strict=True)
    C.write_json(
        worker_file,
        {
            "part": args.part,
            "count": args.count,
            "tasks": len(tasks),
            "pilot": args.pilot,
            "started": started,
            "ended": C.now(),
            "seconds": C.perf_counter() - start,
            "done": done,
            "gpu_memory_allocated": int(torch.cuda.memory_allocated()),
            "gpu_max_memory_allocated": int(torch.cuda.max_memory_allocated()),
            "gpu_memory_reserved": int(torch.cuda.memory_reserved()),
        },
    )
    print("DONE", args.part, done, C.now(), flush=True)


if __name__ == "__main__":
    main()
