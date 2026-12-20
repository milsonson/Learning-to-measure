"""Fixed-panel steel audio experiments for the December 11 dataset comparison."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import os
import sys
from time import perf_counter, sleep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "diffphys" / "dpf"))
import run
import diffphys_experiments as dx

import numpy as np
import torch
from device_data import file_hash, inventory_fingerprint, recording_id, source_inventory

SEEDS = (42, 7, 123)
CLASSES = ("0.5", "0.8", "1.0", "1.5")
FOCUS = ("100sq", "110x70", "150x100")
OLD, NEW = dx.paths.STEEL_210SQ08_RETAKES["selected"], dx.paths.STEEL_1211_RETAKE
B, C = ("110x70", "1.0"), ("150x100", "1.0")
ARM = Path("common_window/4n/p050")
PLAN = run.steel_band_plan("4n", .50)
OVERRIDES = run.band_overrides(PLAN)
PLAN_JSON = json.loads(json.dumps(PLAN))
HISTORICAL = {
    "old": ROOT / "experiments" / "steel_band_study" / f"results_{OLD}" / ARM,
    "new": ROOT / "experiments" / "steel_1211_retake" / f"results_{NEW}" / ARM,
}
DIAG = HERE / "diagnostics" / "100sq"
CONFIGS = {
    "old": ("old", "route_0"), "new": ("new", "route_0"),
    "frozen_old": ("old", "route_0_frozen"), "frozen_new": ("new", "route_0_frozen"),
    "replace_bc": ("replace_bc", "route_0"), "replace_b": ("replace_b", "route_0"),
}
STAGE1 = tuple(CONFIGS)
CONFIGS.update({name: (name, "route_0") for name in
                ("replace_c", "replace_bc_bal", "mix_c", "mix_c_bal", "window_fixed",
                 "band_fixed", "slow_front", "replace_bc_reduced_b", "mix_abc", "mix_abc_bal")})
BALANCED = {"replace_bc_bal", "mix_c_bal", "mix_abc_bal"}
PLAN2_DATA = {"mix_abc", "mix_abc_bal", "replace_bc_reduced_b"}
PARTIAL = {"window_fixed": ("band.centre.log", "band.width.log"),
           "band_fixed": ("fit.start.log", "fit.length.log")}
DEVICE_TABLE = ROOT / "experiments" / "recordings_by_device.csv"


def new_snapshots(old, new):
    def mix(add, retain=()):
        return [r for r in old if group(r) not in add or group(r) in retain] + [r for r in new if group(r) in add]

    a = ("110x70", "0.8")
    c_mix = mix({B, C}, {C})
    bc = mix({B, C})
    a_mix = mix({a, B, C}, {a, B, C})
    # Fixed per-record quotas keep all four B sources and match the historical 52 clips.
    reduced = [r for r in bc if group(r) != B]
    b_sources = sorted({recording_id(r) for r in bc if group(r) == B})
    for source in b_sources:
        clips = [r for r in bc if group(r) == B and recording_id(r) == source]
        reduced.extend(clips[i] for i in np.linspace(0, len(clips) - 1, 13).round().astype(int))
    return {"replace_c": mix({C}), "replace_bc_bal": bc, "mix_c": c_mix, "mix_c_bal": c_mix,
            "window_fixed": bc, "band_fixed": bc, "slow_front": bc,
            "replace_bc_reduced_b": reduced, "mix_abc": a_mix, "mix_abc_bal": a_mix}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    try:
        for attempt in range(6):
            try:
                pending.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                sleep(.05 * (attempt + 1))
    finally:
        pending.unlink(missing_ok=True)


def group(row):
    return row["shape"], row["label"]


def recording(row):
    return row.get("recording", row["sample_id"].rsplit("_e", 1)[0])


def source_cohort(panel, i):
    sid = panel["ids"][i]
    if sid not in panel["old_ids"]:
        return "new_only"
    return "shared" if sid in panel["new_ids"] else "old_only"


def load_panel(device):
    old, new = dx.scan_steel(OLD), dx.scan_steel(NEW)
    old_rows, new_rows = ({r["sample_id"]: r for r in snapshot} for snapshot in (old, new))
    assert all(old_rows[sid] == new_rows[sid] for sid in old_rows.keys() & new_rows.keys())
    panel = list((old_rows | new_rows).values())
    audio_hashes = {}
    for record in panel:
        digest = record.get("sha256") or sha256(record["path"].read_bytes()).hexdigest()
        if digest in audio_hashes:
            raise ValueError(f"Fixed-panel duplicate: {record['sample_id']} and {audio_hashes[digest]}")
        audio_hashes[digest] = record["sample_id"]
    snapshots = {"old": old, "new": new}
    for name, groups in (("replace_bc", {B, C}), ("replace_b", {B})):
        snapshots[name] = [r for r in old if group(r) not in groups] + [r for r in new if group(r) in groups]
    snapshots.update(new_snapshots(old, new))
    assert (len(old), len(new), len(panel)) == (1896, 1918, 2072)
    pos = {r["sample_id"]: i for i, r in enumerate(panel)}
    cache = dx.load_spectrograms(device, "expanded_1211_fixed_panel", panel)
    assert cache["sample_ids"] == list(pos) and cache["fingerprint"] == dx.steel_fingerprint(panel)
    data = run.steel_common_window({
        "x": cache["spec"], "mask": cache["mask"], "ids": list(pos),
        "y": torch.tensor([CLASSES.index(r["label"]) for r in panel]),
        "group": [r["shape"] for r in panel], "classes": CLASSES,
        "geometry": {"sr": dx.SR, "n_fft": dx.N_FFT, "hop": dx.HOP,
                     "n_frames": dx.N_FRAMES, "pre_frames": dx.PRE_FRAMES},
    })
    data["x"] = data["x"].to(device)
    data["mask"] = data["mask"].to(device)
    data["fit_mask"] = data["fit_mask"].to(device)
    data.update(records=panel, old_ids=set(old_rows), new_ids=set(new_rows), fingerprint=cache["fingerprint"])
    inventory = source_inventory(DEVICE_TABLE, dx.paths.steel_dir(), panel)
    map_hash = inventory_fingerprint(DEVICE_TABLE)
    source_manifest = HERE / "录音设备清单.json"
    if source_manifest.exists():
        archive = read_json(source_manifest)
        if archive["inventory_fingerprint"] != map_hash or archive["fixed_panel"] != data["fingerprint"]:
            raise ValueError("The device inventory or fixed panel changed since the audit")
        for key, row in inventory.items():
            previous = archive["recordings"][key]
            stat = row["path"].stat()
            if (stat.st_size, stat.st_mtime_ns) != (previous["bytes"], previous["mtime_ns"]):
                raise ValueError(f"Source recording changed since audit: {key}")
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            digests = dict(zip(inventory, pool.map(file_hash, (r["path"] for r in inventory.values()))))
        archive = {"inventory_fingerprint": map_hash, "fixed_panel": data["fingerprint"], "recordings": {}}
        for key, row in inventory.items():
            stat = row["path"].stat()
            archive["recordings"][key] = {"device": row["device"], "source_format": row["format"],
                                         "source_path": str(row["path"]), "sha256": digests[key],
                                         "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        write_json(source_manifest, archive)
    data.update(device_inventory=archive, recording_ids=[recording_id(r) for r in panel])
    data["devices"] = [inventory[key]["device"] for key in data["recording_ids"]]
    by_snapshot = {name: np.array([pos[r["sample_id"]] for r in rows]) for name, rows in snapshots.items()}
    fingerprints = {name: dx.steel_fingerprint(rows) for name, rows in snapshots.items()}
    write_json(HERE / "评测清单.json", {"fingerprint": data["fingerprint"], "snapshots": fingerprints,
               "device_inventory_fingerprint": map_hash,
               "rows": [{"sample_id": r["sample_id"], "shape": r["shape"], "thickness": r["label"],
                         "recording": data["recording_ids"][i], "device": data["devices"][i],
                         "recording_sha256": archive["recordings"][data["recording_ids"][i]]["sha256"],
                         "cohort": source_cohort(data, i)} for i, r in enumerate(panel)]})
    candidates = {}
    old_set = set(by_snapshot["old"])
    for name, indices in by_snapshot.items():
        added, removed = set(indices) - old_set, old_set - set(indices)
        candidates[name] = {
            "fingerprint": fingerprints[name], "n": len(indices),
            "reason": {"replace_c": "replace C alone", "replace_bc_bal": "B+C with balanced joint strata",
                       "mix_c": "replace B and retain both C sources", "mix_c_bal": "balanced C mixture",
                       "window_fixed": "freeze windows on B+C", "band_fixed": "freeze bands on B+C",
                       "slow_front": "reduce frontend LR on B+C",
                       "replace_bc_reduced_b": "replace C and match historical B clip count",
                       "mix_abc": "retain both generations in A, B and C with uniform sampling",
                       "mix_abc_bal": "retain both generations in A, B and C with joint balancing"}.get(name, "stage 1"),
            "added_recordings": sorted({data["recording_ids"][i] for i in added}),
            "removed_recordings": sorted({data["recording_ids"][i] for i in removed}),
            "rows": [[data["ids"][i], data["recording_ids"][i], data["devices"][i],
                      archive["recordings"][data["recording_ids"][i]]["sha256"]] for i in indices],
        }
    write_json(HERE / "训练候选设备清单.json", {"row_fields": ["sample_id", "recording", "device", "recording_sha256"],
                                             "candidates": candidates})
    return data, by_snapshot, fingerprints


def held_out(data, shape):
    return np.flatnonzero(np.array(data["group"]) == shape)


def historical(version, shape, seed):
    return read_json(HISTORICAL[version] / "route_0" / f"seed_{seed}" / shape / "result.json")


def frozen_overrides(parameters):
    return {**OVERRIDES, **{option: parameters[field] for option, field in (
        ("centre_init", "centre_hz"), ("width_init", "width_oct"),
        ("start_init", "start_s"), ("length_init", "length_s"))}}


@torch.inference_mode()
def inference(net, data, test):
    net.eval()
    rows = []
    detail = data["group"][int(test[0])] in FOCUS
    for start in range(0, len(test), 32):
        indices = test[start:start + 32]
        x = data["x"][indices].float()
        mask = data["fit_mask"][indices].float()
        features = net.frontend(x, mask)
        standardised = net.head.norm(features)
        logits = net.head.mlp(standardised)
        ordinal = isinstance(net.head, run.ops.OrdinalHead)
        predicted = (net.head.predict(logits) if ordinal else logits.argmax(1)).cpu().tolist()
        probabilities = (net.head.probabilities(logits) if ordinal else logits.softmax(1)).cpu().tolist()
        saved_logits = (logits.flatten() if ordinal else logits).cpu().tolist()
        for j, index in enumerate(indices):
            row = {"id": data["ids"][index], "target": CLASSES[data["y"][index]],
                   "prediction": CLASSES[predicted[j]], "probability": probabilities[j], "logits": saved_logits[j]}
            if detail:
                row.update(readings=features[j].cpu().tolist(), standardised=standardised[j].cpu().tolist())
            rows.append(row)
    return rows


def spectrum_augmentation(data, seed, tilt_strength, edge_probability):
    generator = torch.Generator().manual_seed(seed)
    is_b = torch.tensor([device == "B" for device in data["devices"]])

    def augment(power, chosen, freqs):
        draws = torch.rand((2, len(chosen)), generator=generator)
        db_per_khz = (draws[0].to(power.device) * 2 - 1) * tilt_strength
        tilt_db = db_per_khz[:, None] * (freqs / 1000 - 9)
        apply_edge = ((draws[1] < edge_probability) & is_b[chosen]).to(power.device)
        edge_db = -20 * ((freqs - 17000) / 300).sigmoid()
        return power * 10 ** ((tilt_db + apply_edge[:, None] * edge_db)[:, None, :] / 10)

    return augment


def train(data, snapshots, fingerprints, device, arm, seed, shape, snapshot, model, learned_front=None, *,
          recipe=None, output_root=HERE):
    test = held_out(data, shape)
    train_idx = snapshots[snapshot][~np.isin(snapshots[snapshot], test)]
    if len(train_idx) + len(set(snapshots[snapshot]) & set(test)) != len(snapshots[snapshot]):
        raise ValueError("Split failed to account for all training snapshot clips")
    assert set(data["y"][train_idx].tolist()) == set(range(len(CLASSES)))
    if learned_front:
        parent = DIAG / "cross" / arm
        overrides = frozen_overrides(learned_front)
        # Equal full-batch counts from the two pools, with randomized order each epoch.
        budget = min(int(np.count_nonzero(~np.isin(snapshots[name], test))) // 32 for name in ("old", "new"))
    else:
        parent = output_root / f"results_{snapshot}" / ARM / model
        overrides = OVERRIDES
        budget = None
    output = parent / f"seed_{seed}" / shape / "result.json"
    lr = 0.0 if model.endswith("_frozen") else .0001 if arm == "slow_front" else .001
    weights = None
    dro = None
    augment = None
    sampling = (recipe or {}).get("sampling", "balanced" if arm in BALANCED else "uniform")
    if sampling in ("balanced", "weak", "dro"):
        strata = [(data["devices"][i], *group(data["records"][i])) for i in train_idx]
        counts = Counter(strata)
        if sampling == "dro":
            group_keys = sorted(counts)
            group_index = {key: i for i, key in enumerate(group_keys)}
            dro = np.array([group_index[key] for key in strata]), recipe["eta"], recipe["cap"]
        else:
            exponent = (recipe or {}).get("sampling_exponent", 1)
            weights = torch.tensor([1 / counts[s] ** exponent for s in strata], dtype=torch.float64)
    elif sampling == "invflash":
        recording_counts = Counter(data["recording_ids"][i] for i in train_idx)
        weights = torch.tensor([recording_counts[data["recording_ids"][i]] ** -recipe["sampling_exponent"]
                                for i in train_idx], dtype=torch.float64)
    if recipe and recipe.get("tilt_db_per_khz"):
        augment = spectrum_augmentation(data, seed, recipe["tilt_db_per_khz"], recipe.get("edge_probability", 0))
    parameters = PARTIAL.get(arm)
    repair_tail = (arm in PLAN2_DATA or recipe is not None) and len(train_idx) % 32 == 1
    metadata = {"fixed_panel": data["fingerprint"], "training_snapshot": snapshot,
                "training_fingerprint": fingerprints[snapshot], "n_train": len(train_idx),
                "max_train_batches": budget, "seed": seed, "fold": shape, "frontend_lr": lr,
                "frontend_mode": "frozen" if lr == 0 else "learned", "model": model, "epochs": 40,
                "steel_band_plan": PLAN_JSON, "common_window_ms": data["common_window_ms"],
                "fixed_frontend_parameters": learned_front, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "torch_num_threads": torch.get_num_threads()}
    if (arm in CONFIGS and arm not in STAGE1) or recipe is not None:
        metadata.update(sampling="equal_nonempty_device_shape_thickness" if sampling == "balanced" else sampling,
                        train_samples_per_epoch=len(train_idx), train_batches_per_epoch=(len(train_idx) + 31) // 32,
                        frontend_parameters=parameters and list(parameters),
                        device_inventory_fingerprint=data["device_inventory"]["inventory_fingerprint"])
        if sampling in ("balanced", "weak", "dro"):
            metadata["sampling_strata"] = {" / ".join(s): n for s, n in sorted(counts.items())}
    if recipe is not None:
        metadata["recipe"] = recipe
        metadata["fold_training_ids_sha256"] = sha256(json.dumps([data["ids"][i] for i in train_idx]).encode()).hexdigest()
        if dro is not None:
            metadata["dro_group_order"] = [" / ".join(key) for key in group_keys]
    if repair_tail:
        metadata["batchnorm_tail"] = [31, 2]
    if output.exists():
        result = read_json(output)
        if any(result.get(k) != v for k, v in metadata.items()):
            raise ValueError(f"Configuration differs from the existing result: {output}")
    else:
        source = HISTORICAL.get(snapshot, HERE) / model / f"seed_{seed}" / shape / "result.json"
        if recipe is None and source.is_file() and learned_front is None and (seed, shape) != (42, "100sq"):
            prior = read_json(source)
            fixed_ids = {data["ids"][i]: CLASSES[data["y"][i]] for i in test}
            if {p["id"]: p["target"] for p in prior["predictions"]} == fixed_ids:
                if (prior["data_fingerprint"] != fingerprints[snapshot] or prior["epochs"] != 40 or
                        prior["frontend_lr"] != lr or prior["model"] != model or prior["seed"] != seed or
                        prior["common_window_ms"] != data["common_window_ms"] or prior["steel_band_plan"] != PLAN_JSON):
                    raise ValueError(f"Archived predictions do not match the fixed-panel protocol: {source}")
                result = {**prior, **metadata, "native_n": prior["n"], "native_correct": prior["n_correct"],
                          "seconds": 0, "prediction_source": source.relative_to(ROOT).as_posix()}
                write_json(output, result)
                print(f"{arm} {seed} {shape}: fixed {result['n_correct']}/{result['n']} (verified archived predictions)", flush=True)
                return result
        started = perf_counter()
        result, net = run.train_fold("steel", model, data, train_idx, test, seed=seed, epochs=40, frontend_lr=lr,
                                     device=device, overrides=overrides, track_test_history=False,
                                     max_train_batches=budget, train_sample_weights=weights,
                                     frontend_parameters=parameters, keep_singleton_tail=repair_tail,
                                     group_dro=dro, steel_spectrum_augment=augment)
        traced = inference(net, data, test)
        assert [(r["id"], r["target"], r["prediction"]) for r in traced] == [
            (r["id"], r["target"], r["prediction"]) for r in result["predictions"]]
        if learned_front:
            for k, v in learned_front.items():
                np.testing.assert_allclose(result["frontend_learned"][k], v, rtol=2e-6, atol=1e-9)
        native = {data["ids"][i] for i in snapshots[snapshot] if data["group"][i] == shape}
        result.update(metadata, predictions=traced, seconds=round(perf_counter() - started, 2),
                      prediction_source="retrained",
                      batchnorm={"running_mean": net.head.norm.running_mean.cpu().tolist(),
                                 "running_var": net.head.norm.running_var.cpu().tolist()},
                      native_n=len(native), native_correct=sum(r["target"] == r["prediction"] for r in traced if r["id"] in native))
        write_json(output, result)
    print(f"{arm} {seed} {shape}: fixed {result['n_correct']}/{result['n']}, "
          f"native {result['native_correct']}/{result['native_n']} ({result['seconds']:.1f}s)", flush=True)
    return result


def run_cross(data, snapshots, fingerprints, device):
    for seed in SEEDS:
        for version in ("old", "new"):
            source = historical(version, "100sq", seed)
            assert source["data_fingerprint"] == fingerprints[version]
            for snapshot in ("old", "new"):
                train(data, snapshots, fingerprints, device, f"{version}_front_{snapshot}_head", seed, "100sq", snapshot,
                      "route_0_frozen", source["frontend_learned"])


def run_arms(data, snapshots, fingerprints, device, arms, shapes):
    summaries = {}
    for arm in arms:
        snapshot, model = CONFIGS[arm]
        folds = [train(data, snapshots, fingerprints, device, arm, seed, shape, snapshot, model)
                 for seed in SEEDS for shape in shapes]
        summaries[arm] = summarize(data, snapshot, model, folds)
        if set(shapes) == set(data["group"]) or arm in PARTIAL:
            write_json(HERE / f"results_{snapshot}" / ARM / model / "summary.json", summaries[arm])
    return summaries


def summarize(data, snapshot, model, folds):
    return {"scene": "steel", "model": model, "dataset": snapshot,
                          "n_correct": sum(f["n_correct"] for f in folds), "n": sum(f["n"] for f in folds),
                          "fixed_panel": data["fingerprint"], "folds": [{"group": f["fold"], "seed": f["seed"],
                          **{k: f[k] for k in ("n", "n_correct", "native_n", "native_correct", "seconds")}} for f in folds]}


def seed_agreement(data, version, fingerprints):
    cohort_ids = data[f"{version}_ids"]
    by_cell = {}
    for shape in sorted(set(data["group"])):
        runs = [historical(version, shape, seed) for seed in SEEDS]
        assert all(r["data_fingerprint"] == fingerprints[version] for r in runs)
        by_seed = [{r["id"]: r for r in fit["predictions"]} for fit in runs]
        assert all(p.keys() == by_seed[0].keys() and p.keys() <= cohort_ids for p in by_seed)
        for sid, item in by_seed[0].items():
            target = item["target"]
            predictions = {r[sid]["prediction"] for r in by_seed}
            count = by_cell.setdefault((shape, target), Counter())
            count["n"] += 1
            count["disagree"] += len(predictions) > 1
            count["agree_wrong"] += len(predictions) == 1 and target not in predictions
    return [{"version": version, "shape": s, "thickness": t, **dict(c)} for (s, t), c in sorted(by_cell.items())]


@torch.inference_mode()
def diagnose(data, fingerprints, device):
    DIAG.mkdir(parents=True, exist_ok=True)
    metadata = [seed_agreement(data, v, fingerprints) for v in ("old", "new")]
    write_json(DIAG / "seed_agreement.json", sum(metadata, []))
    curves, stats = [], []
    columns = [*(f"decay_{n}" for n in range(1, 5)), *(f"level_{n}" for n in range(1, 5))]
    counts = {}
    for shape in sorted(set(data["group"])):
        for seed in SEEDS:
            for version in ("old", "new"):
                history = historical(version, shape, seed)
                assert history["data_fingerprint"] == fingerprints[version]
                net = run.build("steel", "route_0_frozen", data, frozen_overrides(history["frontend_learned"])).to(device).eval()
                front = net.frontend
                for field, values in history["frontend_learned"].items():
                    np.testing.assert_allclose(run.snapshot(net)[field], values, rtol=2e-6, atol=1e-9)
                retained = list(range(len(data["records"])))
                counts[(shape, seed, version)] = len(retained)
                by_record = {}
                for start in range(0, len(retained), 128):
                    indices = retained[start:start + 128]
                    energy, reference = front.band_energy(data["x"][indices].float())
                    features = front.window_readings(energy, reference, data["fit_mask"][indices].float()).cpu().numpy()
                    for j, i in enumerate(indices):
                        row = data["records"][i]
                        split = ("test" if row["shape"] == shape else
                                 "train" if row["sample_id"] in data[f"{version}_ids"] else "alternate_train")
                        key = (split, *group(row), recording(row), source_cohort(data, i))
                        by_record.setdefault(key, []).append(features[j])
                        if shape in FOCUS and row["shape"] == shape:
                            curves.append({"version": version, "seed": seed, "id": row["sample_id"], "plate": shape,
                                           "target": row["label"], "recording": recording(row), "cohort": source_cohort(data, i),
                                           "features": features[j].tolist(), "log_energy": energy[j].cpu().tolist(),
                                           "reference": float(reference[j]), "fit_mask": data["fit_mask"][i].cpu().tolist()})
                if shape in FOCUS:
                    write_json(HERE / "diagnostics" / f"{shape}_seed_{seed}_{version}_bands.json", {
                        "time_ms": (front.t * 1000).cpu().tolist(), "freq_khz": (front.freqs / 1000).cpu().tolist(),
                        "band_weights": front.band.weights(front.freqs).cpu().tolist(),
                        "window_weights": front.fit.window(front.t).cpu().tolist(), "parameters": history["frontend_learned"]})
                for key, features in by_record.items():
                    stats.append([shape, seed, version, *key, len(features), *np.median(features, axis=0),
                                  *np.quantile(features, .25, axis=0), *np.quantile(features, .75, axis=0)])
    write_json(HERE / "diagnostics" / "focus_clip_readings.json", curves)
    out = HERE / "diagnostics" / "readings_by_recording.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["holdout", "seed", "version", "split", "shape", "thickness", "recording", "cohort", "n",
                         *(f"{metric}_{col}" for metric in ("median", "q25", "q75") for col in columns)])
        writer.writerows(stats)
    print(f"Exported {len(curves)} focus traces and {len(stats)} recording summaries across {len(counts)} fits", flush=True)


def environment(device, *extra_sources):
    paths = (Path(__file__), Path(run.__file__), Path(dx.__file__), Path(run.ops.__file__),
             Path(run.routes.__file__), *extra_sources)
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "torch_num_threads": torch.get_num_threads(),
            "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=("audit_devices", "diagnose", "cross", "freeze", "baseline", "trails", *CONFIGS))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_json(HERE / "运行环境.json", environment(device))
    data, snapshots, fingerprints = load_panel(device)
    shapes = [s for s in dx.be.SHAPE_ORDER if s in set(data["group"])]
    assert len(shapes) == 9
    tasks = {"freeze": ("frozen_new", "frozen_old"), "baseline": ("old", "new"), "trails": ("replace_bc", "replace_b")}
    for stage in args.stages:
        print(f"Starting {stage}: fixed panel {len(data['ids'])} clips, {device}", flush=True)
        if stage == "audit_devices":
            from device_audit import confirm_codec, run_audits
            run_audits(data, HERE)
            confirm_codec(HERE)
        elif stage == "diagnose":
            diagnose(data, fingerprints, device)
        elif stage == "cross":
            run_cross(data, snapshots, fingerprints, device)
        else:
            run_arms(data, snapshots, fingerprints, device, tasks.get(stage, (stage,)), FOCUS if stage in PARTIAL else shapes)


if __name__ == "__main__":
    main()
