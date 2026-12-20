"""Stage 1: zero-training audit, split construction and protocol snapshot."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from itertools import combinations, product

import npaths as P
from npaths import *
import common as C
import steel4_inner as old_inner
import steel4_choice as old_choice
import steel4_select as pure_select

import steel4_base as base

EXPECTED_SHAPES = {
    "100sq": 206,
    "110x70": 224,
    "150sq": 209,
    "150x100": 259,
    "180x120": 215,
    "200x80": 215,
    "210sq": 212,
    "210x140": 211,
    "280x130": 214,
}


def check_project():
    p = subprocess.run(
        [sys.executable, "-B", "project.py", "check"],
        cwd=P.ROOT,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0:
        raise RuntimeError("project.py check failed:\n" + out)
    return out.strip()


def check_inputs():
    old_protocol = C.read_json(P.OLD_PROTOCOL)
    old_lock = C.read_json(P.OLD_LOCK)
    pool = C.read_json(P.OLD_TRAIN_POOL)
    panel = C.read_json(P.OLD_PANEL)
    assert C.T == pool["ids"]["mix_c"]
    assert len(C.T) == len(set(C.T)) == 1965
    assert len(C.PANEL) == 2072 and set(C.T) < set(C.PANEL)
    assert len({C.PANEL[i]["recording"] for i in C.T}) == 108
    assert len({C.PANEL[i]["recording"] for i in C.PANEL}) == 113
    assert len({C.PANEL[i]["shape"] for i in C.T}) == 9
    assert C.G == old_protocol["shapes"]
    assert C.C == tuple(old_protocol["classes"])
    assert old_protocol["nested"]["seed"] == 42
    assert old_lock["environment"] == base.timestamps()
    old_key = base.verify_lock()
    # Cross-check the training set against the root CSV manifest.
    csv = C.csv_rows(P.PANEL_CSV)
    csv_train = {r["id"] for r in csv if str(r["training"]) == "1"}
    assert csv_train == set(C.T)
    assert len(csv) == 2072
    # Exact compositions stated in the rerun plan.
    shape_counts = Counter(C.PANEL[i]["shape"] for i in C.T)
    assert dict(shape_counts) == EXPECTED_SHAPES
    assert C.t_denom("110x70") == {"0.5": 50, "0.8": 53, "1.0": 67, "1.5": 54}
    extra = {
        i for i in C.PANEL if i not in set(C.T)
    }
    comp = Counter(
        (C.PANEL[i]["shape"], C.PANEL[i]["thickness"], C.PANEL[i]["cohort"])
        for i in extra
    )
    assert comp == {
        ("110x70", "0.8", "new_only"): 55,
        ("110x70", "1.0", "old_only"): 52,
    }
    assert len({C.PANEL[i]["recording"] for i in extra}) == 5
    assert not (extra & set(C.T))
    return {
        "old_key": old_key,
        "old_protocol": old_protocol,
        "old_lock": old_lock,
        "shape_counts": dict(shape_counts),
        "extra": sorted(extra),
        "extra_components": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in comp.items()},
        "n_extra_recordings": len({C.PANEL[i]["recording"] for i in extra}),
        "project_check": check_project(),
    }


def make_splits():
    rows = []
    for g in C.G:
        for h in [None, *[x for x in C.G if x != g]]:
            parts = {
                "train": C.t_train_ids([g]) if h is None else C.t_train_ids([g, h]),
                "outer": C.t_ids(g),
            }
            if h is not None:
                parts["inner"] = C.t_ids(h)
            row = {"g": g, "h": h or "-"}
            groups = {}
            for name, ids in parts.items():
                assert ids == list(dict.fromkeys(ids))
                assert len(ids) == len(set(ids))
                assert not (set(ids) & set(C.T) - set(C.T))  # T subset identity
                set_ids = set(ids)
                set_shapes = {C.PANEL[i]["shape"] for i in ids}
                set_recs = {C.PANEL[i]["recording_sha256"] for i in ids}
                assert len(set_shapes) == ((7 if h else 8) if name == "train" else 1)
                groups[name] = (set_ids, set_shapes, set_recs)
                row[name] = len(ids)
                row[name + "_ids"] = base.f.hash_ids(ids)
                row[name + "_rec"] = len(set_recs)
            names = list(parts)
            for a, b in combinations(names, 2):
                assert not (
                    groups[a][0] & groups[b][0]
                    or groups[a][1] & groups[b][1]
                    or groups[a][2] & groups[b][2]
                ), (g, h, a, b)
            if h is not None:
                rows.append(row)
            else:
                # outer fold plus its eight inner validation parts cover T exactly.
                allids = set(parts["outer"])
                for hh in C.G:
                    if hh != g:
                        allids |= set(C.t_ids(hh))
                assert allids == set(C.T)
                assert sum(
                    len(C.t_ids(hh)) for hh in C.G if hh != g
                ) + len(C.t_ids(g)) == len(C.T)
    assert len(rows) == 9 * 8
    # The 81-row form used by the old audit includes the outer-only row.
    allrows = []
    for g in C.G:
        for h in [None, *[x for x in C.G if x != g]]:
            allrows.append(
                {
                    "g": g,
                    "h": h or "-",
                    "train": len(C.t_train_ids([g]) if h is None else C.t_train_ids([g, h])),
                    "train_ids": base.f.hash_ids(
                        C.t_train_ids([g]) if h is None else C.t_train_ids([g, h])
                    ),
                    "outer": len(C.t_ids(g)),
                    "outer_ids": base.f.hash_ids(C.t_ids(g)),
                    **(
                        {
                            "inner": len(C.t_ids(h)),
                            "inner_ids": base.f.hash_ids(C.t_ids(h)),
                        }
                        if h is not None
                        else {}
                    ),
                }
            )
    return allrows


def check_exclusion_and_coverage(extra):
    extra = set(extra)
    for g in C.G:
        for ids in (C.t_ids(g), C.t_train_ids([g])):
            assert not (set(ids) & extra)
    # Each outer fold's eight inner validations cover T minus g exactly once.
    for g in C.G:
        parts = [C.t_ids(h) for h in C.G if h != g]
        flat = [i for p in parts for i in p]
        assert len(flat) == len(set(flat)) == len(C.T) - len(C.t_ids(g))
        assert set(flat) | set(C.t_ids(g)) == set(C.T)
    return True


def audit_old_fits():
    old_key = base.verify_lock()
    counts = {}
    for r in C.csv_rows(P.OLD_COUNTS):
        k = (r["g"], r["h"], r["candidate"], r["truth"])
        assert k not in counts
        counts[k] = (int(r["correct"]), int(r["n"]))
    expected = {
        (g, h, m, c)
        for g, h in product(C.G, C.G)
        if g != h
        for m in C.MENU
        for c in C.C
    }
    assert len(counts) == len(expected) == 4320
    assert set(counts) == expected
    for (g, h, m, c), (x, n) in counts.items():
        assert n == base.denom(h)[c] and 0 <= x <= n
    # Every old inner fit is an unordered-pair fit.
    rows = []
    fits = {}
    for a, b in combinations(C.G, 2):
        for m in C.MENU:
            j = old_inner.inspect_fit(old_key, m, a, b, True)
            assert j["shared"] is True and j["complete"] is True
            assert j["candidate"] == m and j["seed"] == 42
            assert j["excluded"] == sorted([a, b])
            assert j["source"] == C.sha(Path(old_inner.__file__))
            assert j["train_hash"] == base.f.hash_ids(C.t_train_ids([a, b]))
            assert j["n_train"] == len(C.t_train_ids([a, b]))
            assert set(j["scores"]) == {a, b}
            for z, other in ((a, b), (b, a)):
                v = j["scores"][z]
                assert v["ids"] == base.f.hash_ids(base.ids(z))
                for c in C.C:
                    assert tuple(v["cells"][c]) == counts[(other, z, m, c)]
            fits[(a, b, m)] = j
            rows.append(
                {
                    "candidate": m,
                    "excluded": "__".join(sorted([a, b])),
                    "n_train": j["n_train"],
                    "steps": j["steps"],
                    "train_hash": j["train_hash"],
                    "order_sha": j["order_sha"],
                    "rng_before": j["rng_before"],
                    "rng_after": j["rng_after"],
                    "initial_sha": j["initial_sha"],
                    "loss_sha": j["loss_sha"],
                    "config_sha": j["config_sha"],
                    "reference": C.rel(C.old_fit_ref(m, a, b)),
                    "sha256": C.sha(C.old_fit_ref(m, a, b)),
                    "complete": bool(j["complete"]),
                    "shared": bool(j["shared"]),
                    "scores_match_counts": True,
                }
            )
    assert len(rows) == 15 * 36 == 540
    # 1,080 directed references and the full count table agree with the 540 fits.
    refs = C.csv_rows(P.OLD_REFS)
    assert len(refs) == 1080
    seen = set()
    ref_rows = []
    for r in refs:
        g, h, m = r["g"], r["h"], r["candidate"]
        assert g != h and m in C.MENU and (g, h, m) not in seen
        seen.add((g, h, m))
        a, b = sorted([g, h])
        j = fits[(a, b, m)]
        ref_path = P.ROOT / r["ref"]
        assert ref_path.exists()
        assert C.sha(ref_path) == C.sha(C.old_fit_ref(m, a, b))
        assert j["train_hash"] == r["train_hash"] == base.f.hash_ids(C.t_train_ids([g, h]))
        assert j["scores"][h]["ids"] == r["test_hash"] == base.f.hash_ids(base.ids(h))
        ref_rows.append(
            {
                "g": g,
                "h": h,
                "candidate": m,
                "ref": r["ref"],
                "sha256": C.sha(ref_path),
                "train_hash": r["train_hash"],
                "test_hash": r["test_hash"],
            }
        )
    assert len(seen) == 9 * 8 * 15 == 1080
    return rows, ref_rows, counts


def check_old_selection():
    old_lock = C.read_json(P.OLD_SELECT_LOCK)
    calc = old_choice.calculate()
    lock_no_time = dict(old_lock)
    lock_no_time.pop("time")
    assert calc == lock_no_time
    # Independently call the pure selector on every outer fold.
    rows = []
    for r in C.csv_rows(P.OLD_COUNTS):
        rows.append(
            (
                r["g"],
                r["h"],
                r["candidate"],
                r["truth"],
                int(r["correct"]),
                int(r["n"]),
            )
        )
    protocol = C.read_json(P.OLD_PROTOCOL)
    by_g = {g: [] for g in C.G}
    for row in rows:
        by_g[row[0]].append(row)
    for g in C.G:
        assert pure_select.pick(g, protocol, by_g[g]) == calc["results"][g]
    return {
        "old_selection_lock": C.sha(P.OLD_SELECT_LOCK),
        "recomputed_results_sha": calc["sha"],
        "protocol": calc["protocol"],
        "counts": calc["counts"],
        "code": calc["code"],
        "scoring": calc["scoring"],
        "tests": calc["tests"],
        "results": calc["results"],
        "matches": True,
    }


def task_rows():
    rows = []
    for m in C.MENU:
        for g in C.NEW_OUTER:
            train = C.t_train_ids([g, C.TARGET])
            val = C.t_ids(C.TARGET)
            old = C.old_fit_ref(m, g, C.TARGET)
            assert old.exists(), old
            j = C.read_json(old)
            assert j["candidate"] == m and j["seed"] == 42
            assert j["excluded"] == sorted([g, C.TARGET])
            assert j["train_hash"] == base.f.hash_ids(train)
            rows.append(
                {
                    "candidate": m,
                    "model": base.model(m),
                    "seed": 42,
                    "outer_g": g,
                    "validation_shape": C.TARGET,
                    "excluded": "__".join(sorted([g, C.TARGET])),
                    "n_train": len(train),
                    "train_ids_sha256": base.f.hash_ids(train),
                    "n_validation": len(val),
                    "validation_ids_sha256": base.f.hash_ids(val),
                    "training_fingerprint": j["training_fingerprint"],
                    "fixed_panel": j["panel"],
                    "old_fit": C.rel(old),
                    "old_fit_sha256": C.sha(old),
                    "output": C.rel(C.fit_ref(m, g, C.TARGET)),
                    "pilot": int((g, m) in C.PILOT_TASKS),
                    "old_train_hash": j["train_hash"],
                    "old_steps": j["steps"],
                    "old_initial_sha": j["initial_sha"],
                    "old_loss_sha": j["loss_sha"],
                    "old_order_sha": j["order_sha"],
                    "old_rng_before": j["rng_before"],
                    "old_rng_after": j["rng_after"],
                    "old_config_sha": j["config_sha"],
                    "old_key": j["key"],
                }
            )
    assert len(rows) == 120
    assert sum(r["pilot"] for r in rows) == 2
    return rows


def build_protocol(meta, split_rows, task_rows, old_fit_rows, old_ref_rows, old_sel):
    old_protocol = meta["old_protocol"]
    old_lock = meta["old_lock"]
    now = C.now()
    source_names = [
        "npaths.py",
        "common.py",
        "preflight.py",
        "fit.py",
        "pilot.py",
    ]
    new_sources = {f"experiments/steel_dataset_search/nested1965/{n}": C.sha(P.O / n) for n in source_names}
    current_env = base.timestamps()
    return {
        "version": 1,
        "name": "nested1965",
        "output_version": "nested1965-v1",
        "created": now,
        "plan": C.sha(P.PLAN),
        "old_protocol": C.sha(P.OLD_PROTOCOL),
        "old_protocol_lock": C.sha(P.OLD_LOCK),
        "old_protocol_lock_key": meta["old_key"],
        "old_file_hashes": C.sha(P.OLD_FILE_HASH),
        "old_inner_acceptance": C.sha(P.OLD_INNER_ACCEPTANCE),
        "old_acceptance": C.sha(P.OLD_ACCEPTANCE),
        "old_inner_counts": C.sha(P.OLD_COUNTS),
        "old_inner_refs": C.sha(P.OLD_REFS),
        "old_candidate_refs": C.sha(P.OLD_CAND_REFS),
        "old_selection_lock": C.sha(P.OLD_SELECT_LOCK),
        "old_cache": C.sha(P.OLD_CACHE),
        "train_pool": C.sha(P.OLD_TRAIN_POOL),
        "panel": C.sha(P.OLD_PANEL),
        "panel_csv": C.sha(P.PANEL_CSV),
        "T": {
            "n": len(C.T),
            "n_recordings": len({C.PANEL[i]["recording"] for i in C.T}),
            "id_hash": base.f.hash_ids(C.T),
            "shape_counts": meta["shape_counts"],
        },
        "excluded": {
            "n": len(meta["extra"]),
            "components": meta["extra_components"],
            "n_recordings": meta["n_extra_recordings"],
            "id_hash": base.f.hash_ids(meta["extra"]),
        },
        "shapes": C.G,
        "classes": list(C.C),
        "seeds": [42],
        "nested": old_protocol["nested"],
        "menus": base.menus(old_protocol),
        "candidates": list(C.MENU),
        "overrides": old_protocol["overrides"],
        "training": {
            "epochs": old_protocol["epochs"],
            "head_peak": old_protocol["head_peak"],
            "batch": old_protocol["batch"],
            "optimizer": old_protocol["optimizer"],
            "schedule": old_protocol["schedule"],
            "keep_singleton_tail": old_protocol["keep_singleton_tail"],
            "track_test_history": old_protocol["track_test_history"],
            "window_ms": old_protocol["window_ms"],
            "grid": old_protocol["grid"],
            "phase": old_protocol["phase"],
            "state_lr": old_protocol["states"],
        },
        "scope": "inner validation and outer test restricted to T (1,965); old 420 fits and 135 outer candidate folds reused; only h=110x70 rows with 0.8/1.0 mm recomputed",
        "replace_rows": 240,
        "new_fits": 120,
        "reused_fits": 420,
        "outer_candidates": 135,
        "inner_cells": 32,
        "outer_cells": 36,
        "selection_tie": "first exact maximum in stated menu order; Fraction arithmetic; never display values or total correct counts",
        "bootstrap": "default_rng(42), 20,000 paired resamples over nine shapes; 512 sign flips; S4 Holm",
        "environment": current_env,
        "old_environment": old_lock["environment"],
        "environment_matches_old": current_env == old_lock["environment"],
        "threads": current_env["threads"],
        "deterministic": current_env["deterministic"],
        "cudnn_deterministic": current_env["cudnn_deterministic"],
        "benchmark": current_env["benchmark"],
        "tf32": current_env["tf32"],
        "old_key": meta["old_key"],
        "sources": new_sources,
        "old_code": old_lock["train"],
        "old_reference_code": old_lock["refs"],
        "audit": {
            "splits_sha256": C.sha(P.SPLITS),
            "tasks_sha256": C.sha(P.TASKS),
            "source_table_sha256": C.sha(P.SOURCE_TABLE),
            "exclusion_table_sha256": C.sha(P.EXCLUSION_TABLE),
            "old_fit_audit_sha256": C.sha(P.OLD_FIT_AUDIT),
            "old_refs_sha256": C.sha(P.AUD / "旧引用核对.csv"),
            "old_selection_reproduction_sha256": C.sha(P.OLD_SELECTION),
            "environment_sha256": C.sha(P.ENVIRONMENT),
        },
    }


def verify_existing_protocol():
    lock = C.read_json(P.PROTOCOL_LOCK)
    assert lock["version"] == 1 and lock["name"] == "nested1965"
    assert lock["plan"] == C.sha(P.PLAN)
    for key, path in [
        ("old_protocol", P.OLD_PROTOCOL),
        ("old_protocol_lock", P.OLD_LOCK),
        ("old_file_hashes", P.OLD_FILE_HASH),
        ("old_inner_acceptance", P.OLD_INNER_ACCEPTANCE),
        ("old_acceptance", P.OLD_ACCEPTANCE),
        ("old_inner_counts", P.OLD_COUNTS),
        ("old_inner_refs", P.OLD_REFS),
        ("old_candidate_refs", P.OLD_CAND_REFS),
        ("old_selection_lock", P.OLD_SELECT_LOCK),
        ("old_cache", P.OLD_CACHE),
        ("train_pool", P.OLD_TRAIN_POOL),
        ("panel", P.OLD_PANEL),
        ("panel_csv", P.PANEL_CSV),
    ]:
        assert lock[key] == C.sha(path), key
    assert lock["environment"] == base.timestamps()
    assert lock["environment_matches_old"] is True
    for relpath, h in lock["sources"].items():
        assert C.sha(P.ROOT / relpath) == h, relpath
    for key, path in [
        ("splits_sha256", P.SPLITS),
        ("tasks_sha256", P.TASKS),
        ("source_table_sha256", P.SOURCE_TABLE),
        ("exclusion_table_sha256", P.EXCLUSION_TABLE),
        ("old_fit_audit_sha256", P.OLD_FIT_AUDIT),
        ("old_refs_sha256", P.AUD / "旧引用核对.csv"),
        ("old_selection_reproduction_sha256", P.OLD_SELECTION),
        ("environment_sha256", P.ENVIRONMENT),
    ]:
        assert lock["audit"][key] == C.sha(path), key
    return lock


def preflight():
    if P.PROTOCOL_LOCK.exists():
        verify_existing_protocol()
        print("preflight already locked", C.sha(P.PROTOCOL_LOCK), flush=True)
        return
    # Do not silently adopt a half-built output directory.
    for target in (
        P.FITS,
        P.COUNTS,
        P.SELECT_LOCK,
        P.OUTER,
        P.REPORT,
        P.ACCEPTANCE,
    ):
        if target.exists():
            raise RuntimeError(f"unexpected existing new output before protocol lock: {target}")

    meta = check_inputs()
    split_rows = make_splits()
    check_exclusion_and_coverage(meta["extra"])
    old_fit_rows, old_ref_rows, old_counts = audit_old_fits()
    old_sel = check_old_selection()
    tasks = task_rows()

    source_rows = [
        {
            "group": "T",
            "shape": h,
            "n": EXPECTED_SHAPES[h],
            "id_hash": base.f.hash_ids(C.t_ids(h)),
            "recording_count": len({C.PANEL[i]["recording_sha256"] for i in C.t_ids(h)}),
            "classes": json.dumps(C.t_denom(h), ensure_ascii=False, sort_keys=True),
        }
        for h in C.G
    ]
    exclusion_rows = [
        {
            "id": i,
            "shape": C.PANEL[i]["shape"],
            "thickness": C.PANEL[i]["thickness"],
            "recording": C.PANEL[i]["recording"],
            "recording_sha256": C.PANEL[i]["recording_sha256"],
            "cohort": C.PANEL[i]["cohort"],
        }
        for i in meta["extra"]
    ]
    C.table(P.SOURCE_TABLE, source_rows)
    C.table(P.EXCLUSION_TABLE, exclusion_rows)
    C.table(P.SPLITS, split_rows)
    C.table(P.TASKS, tasks)
    C.table(P.OLD_FIT_AUDIT, old_fit_rows)
    C.table(P.AUD / "旧引用核对.csv", old_ref_rows)
    C.write_json(P.OLD_SELECTION, old_sel)
    C.write_json(
        P.ENVIRONMENT,
        {
            "when": C.now(),
            "current": base.timestamps(),
            "old_lock_environment": meta["old_lock"]["environment"],
            "matches_old": meta["old_lock"]["environment"] == base.timestamps(),
            "python": sys.version,
            "torch": str(base.torch.__version__),
            "cuda_available": base.torch.cuda.is_available(),
            "gpu": base.torch.cuda.get_device_name(),
        },
    )
    protocol = build_protocol(meta, split_rows, tasks, old_fit_rows, old_ref_rows, old_sel)
    # The selector uses these three protocol fields only.
    assert protocol["shapes"] == C.G and protocol["classes"] == list(C.C)
    assert protocol["nested"]["seed"] == 42
    C.write_json(P.PROTOCOL_LOCK, protocol)
    C.write_json(
        P.PREFLIGHT,
        {
            "when": C.now(),
            "protocol_lock": C.sha(P.PROTOCOL_LOCK),
            "checks": {
                "project_check": meta["project_check"],
                "T_n": len(C.T),
                "T_recording_count": 108,
                "T_shape_counts": meta["shape_counts"],
                "T_id_hash": base.f.hash_ids(C.T),
                "cross_check_panel_csv_training": True,
                "excluded_n": len(meta["extra"]),
                "excluded_components": meta["extra_components"],
                "excluded_recordings": meta["n_extra_recordings"],
                "exclusion_intersection_empty": True,
                "old_inner_fits_checked": len(old_fit_rows),
                "old_inner_refs_checked": len(old_ref_rows),
                "old_inner_counts_checked": len(old_counts),
                "old_selection_matches": old_sel["matches"],
                "old_selection_lock": old_sel["old_selection_lock"],
                "split_rows": len(split_rows),
                "task_rows": len(tasks),
                "pilot_rows": sum(r["pilot"] for r in tasks),
                "environment_matches_old": protocol["environment_matches_old"],
                "threads": base.torch.get_num_threads(),
                "old_key": meta["old_key"],
            },
            "outputs": {
                "splits_sha256": C.sha(P.SPLITS),
                "tasks_sha256": C.sha(P.TASKS),
                "source_table_sha256": C.sha(P.SOURCE_TABLE),
                "exclusion_table_sha256": C.sha(P.EXCLUSION_TABLE),
                "old_fit_audit_sha256": C.sha(P.OLD_FIT_AUDIT),
                "old_refs_sha256": C.sha(P.AUD / "旧引用核对.csv"),
                "old_selection_sha256": C.sha(P.OLD_SELECTION),
                "environment_sha256": C.sha(P.ENVIRONMENT),
            },
        },
    )
    print("preflight complete", C.sha(P.PROTOCOL_LOCK), flush=True)


if __name__ == "__main__":
    preflight()
