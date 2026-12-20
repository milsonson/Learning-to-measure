#!/usr/bin/env python3
"""Classical two-stage baselines that already remove the scale by hand.

steel  hand-placed physical features: 1/3-octave bands whose centres lie in
       the coincidence range of 0.6-3 mm plates (5.0-20.2 kHz, 7 bands),
       energy decay rate and level in a fixed 10-210 ms window (the same
       operators as the DPF, nothing learned); also the DPF front-end frozen
       at its uninformed start. Decay-only variants of both.
prism  tacholess computed order tracking: rotation frequency by a harmonic
       product spectrum of the log envelope (5 harmonics, 0.3-3 Hz, global
       argmax), constant-speed angular resampling (64 samples per
       revolution), log order spectrum at orders 0.5, 1, ..., 24. Reference
       row: the same with the per-gear calibrated rotation frequency, which
       the DPF never sees. Also the DPF front-end frozen at its start
       (the 48 ratio-layer readings) under the same classifier selection, and
       order tracking trained with the dilation draws the DPF uses (four
       time-dilated crops per training recording).
       Equal-information controls for the order-layer front-end (dpf3): order
       tracking that also resamples the complex baseband and reads its
       two-sided order spectrum relative to the carrier (the Doppler
       sidebands), with the HPS rotation estimate or with the fixed comb
       estimate of the frozen dpf3 front-end, with and without the dilation
       draws; and the frozen dpf3 readings themselves under the same
       classifier selection.

Classifier: SVM (RBF), logistic regression or random forest with their
hyper-parameters, all chosen together by an inner leave-one-unit-out on the
training units only (pooled inner accuracy); the choice is refitted on all
training units and tested once on the held-out unit. Deterministic.
Output: results/classical/<scene>.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ops  # noqa: E402
import run  # noqa: E402

OUT = HERE / "results" / "classical"


def classifiers():
    for c in (0.1, 1.0, 10.0, 100.0):
        for g in (0.01, 0.1, 1.0, "scale"):
            yield f"svm_C{c}_g{g}", lambda c=c, g=g: make_pipeline(StandardScaler(), SVC(C=c, gamma=g))
    for c in (0.01, 0.1, 1.0, 10.0, 100.0):
        yield f"logreg_C{c}", lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    for d in (2, 4, None):
        yield f"rf_depth{d}", lambda d=d: RandomForestClassifier(n_estimators=300, max_depth=d, random_state=0)


def _fit_score(make, x, y, train, test, extra):
    xt, yt = (x[train], y[train]) if extra is None else (np.concatenate([x[train], extra[0]]), np.concatenate([y[train], extra[1]]))
    return int((make().fit(xt, yt).predict(x[test]) == y[test]).sum())


def nested_score(x: np.ndarray, y: np.ndarray, group: np.ndarray, extra: tuple | None = None,
                 *, jobs_count: int = 20, menu=None, ids=None, classes=None) -> dict:
    """extra = (rows, labels, source unit): training-only rows, used whenever their source unit is a training unit."""

    def rows_of(units):
        if extra is None:
            return None
        keep = np.isin(extra[2], units)
        return extra[0][keep], extra[1][keep]

    units = sorted(set(group))
    candidates = list(classifiers() if menu is None else menu)
    folds = []
    for outer in units:
        train_units = [u for u in units if u != outer]
        jobs = [(name, make, inner) for name, make in candidates for inner in train_units]
        scores = Parallel(n_jobs=jobs_count)(delayed(_fit_score)(make, x, y, np.isin(group, [u for u in train_units if u != inner]), group == inner, rows_of([u for u in train_units if u != inner])) for _, make, inner in jobs)
        total = {name: sum(k for (n, _, _), k in zip(jobs, scores) if n == name) for name, _ in candidates}
        name, make = max(candidates, key=lambda c: total[c[0]])
        tr, te = group != outer, group == outer
        xt, yt = x[tr], y[tr]
        more = rows_of(train_units)
        if more is not None:
            xt, yt = np.concatenate([xt, more[0]]), np.concatenate([yt, more[1]])
        pred = make().fit(xt, yt).predict(x[te])
        n_correct = int((pred == y[te]).sum())
        fold = {"group": str(outer), "chosen": name, "n_correct": n_correct, "n": int(te.sum())}
        if ids is not None:
            fold["predictions"] = [{"id": ids[i], "target": classes[y[i]], "prediction": classes[p]}
                                   for i, p in zip(np.flatnonzero(te), pred)]
        folds.append(fold)
        print(f"    hold out {outer}: {n_correct}/{int(te.sum())}  ({name})", flush=True)
    return {"folds": folds, "n_correct": sum(f["n_correct"] for f in folds), "n": sum(f["n"] for f in folds)}


# ============================================================================ steel


@torch.no_grad()
def steel_features(data: dict, centres_hz=None, k_frozen: int = 4) -> np.ndarray:
    cfg = run.CONFIG["steel"]
    geo = data["geometry"]
    fe = run.SteelFrontEnd({**cfg, "bands": k_frozen}, **geo).to(data["x"].device)
    if centres_hz is not None:
        n = len(centres_hz)
        fe.band = ops.GaussianLogBand(n, cfg["centre_bounds"], cfg["width_bounds"], centres_hz, [1.0 / 3.0] * n).to(data["x"].device)
        fe.fit = ops.SoftWindowFit(n, cfg["start_bounds"], cfg["length_bounds"], 0.01, 0.2, cfg["edge_s"]).to(data["x"].device)
    out = [fe(data["x"][i : i + 64].float(), data["mask"][i : i + 64].float()).cpu() for i in range(0, len(data["x"]), 64)]
    return torch.cat(out).numpy().astype(np.float64)


STEEL_SETS = ("third_octave_coincidence", "third_octave_coincidence_decay_only",
              "dpf_frontend_frozen_init", "dpf_frontend_frozen_init_decay_only", "fixed_waveform")


def steel(dataset="expanded", jobs_count=20, selected=STEEL_SETS[:-1]) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, _ = run.steel_data(dataset, device)
    y, group = data["y"].numpy(), np.array(data["group"])
    lo, hi = run.CONFIG["steel"]["centre_bounds"]
    third = [1000.0 * 2 ** (k / 3) for k in range(-12, 16) if lo <= 1000.0 * 2 ** (k / 3) <= hi]
    sets = {}
    hand = steel_features(data, centres_hz=third)
    frozen = steel_features(data)
    n = len(third)
    features = dict(zip(STEEL_SETS, (hand, hand[:, :n], frozen, frozen[:, :4])))
    menus = {}
    if "fixed_waveform" in selected:
        import diffphys_experiments as dx
        from sklearn.base import clone

        def waveform_features(path):
            samples, rate = dx.be._load_mono(path)
            return dx.be.extract_fixed_clip_features(dx.be.prepare_clip(samples, rate), dx.be.SAMPLE_RATE_HZ)

        features["fixed_waveform"] = np.stack([waveform_features(path) for path in data["paths"]])
        menus["fixed_waveform"] = [(name, lambda estimator=estimator: clone(estimator))
                                   for name, estimator in dx.be.fixed_candidates(42).items()]
    for name in selected:
        print(f"  steel {name}", flush=True)
        sets[name] = nested_score(features[name], y, group, jobs_count=jobs_count, menu=menus.get(name),
                                  ids=data["ids"], classes=data["classes"])
        print(f"  steel {name}: {sets[name]['n_correct']}/{sets[name]['n']}", flush=True)
    return {"dataset": dataset, "classes": data["classes"], "third_octave_centres_hz": third,
            "window_s": [0.01, 0.21], "sets": sets}


# ============================================================================ prism


def log_envelope(z: np.ndarray) -> np.ndarray:
    return np.log(z[0] ** 2 + z[1] ** 2 + 1e-8)


def hps_rotation(e: np.ndarray, fs: float, n_fft: int = 1 << 15, harmonics: int = 5) -> float:
    x = (e - e.mean()) * np.hanning(len(e))
    log_mag = np.log(np.abs(np.fft.rfft(x, n_fft)) + 1e-6)
    bins = np.arange(len(log_mag)) * fs / n_fft
    cand = np.geomspace(0.3, 3.0, 400)
    score = sum(np.interp(k * cand, bins, log_mag) for k in range(1, harmonics + 1))
    return float(cand[np.argmax(score)])


def order_spectrum(e: np.ndarray, fs: float, f_rot: float, per_rev: int = 64, pad_revs: int = 64) -> np.ndarray:
    revs = math.floor(len(e) / fs * f_rot)
    angle_t = np.arange(revs * per_rev) / (per_rev * f_rot)
    resampled = np.interp(angle_t, np.arange(len(e)) / fs, e)
    x = (resampled - resampled.mean()) * np.hanning(len(resampled))
    mag = np.log(np.abs(np.fft.rfft(x, pad_revs * per_rev)) + 1e-6)
    orders = np.arange(len(mag)) / pad_revs
    profile = np.interp(np.arange(1, 49) * 0.5, orders, mag)
    return profile - profile.mean()


def sideband_orders(z: np.ndarray, fs: float, f_rot: float, per_rev: int = 256, pad_revs: int = 64) -> np.ndarray:
    """Angular resampling of the complex baseband: log two-sided order spectrum at orders +-0.5 ... +-24, relative to the carrier line."""
    revs = math.floor(z.shape[-1] / fs * f_rot)
    angle_t = np.arange(revs * per_rev) / (per_rev * f_rot)
    t = np.arange(z.shape[-1]) / fs
    resampled = np.interp(angle_t, t, z[0]) + 1j * np.interp(angle_t, t, z[1])
    mag = np.log(np.abs(np.fft.fft(resampled * np.hanning(len(resampled)), pad_revs * per_rev)) + 1e-9)
    k = np.arange(1, 49) * (pad_revs // 2)
    return np.concatenate([mag[k], mag[-k]]) - mag[0]


def dilated_crops(z: np.ndarray, lengths: np.ndarray, crop: int) -> list[tuple[int, np.ndarray]]:
    """Four time-dilated crops per recording (the dilation draws the DPF trains on): (recording index, crop)."""
    rng = np.random.default_rng(0)
    out = []
    for i, n in enumerate(lengths):
        for _ in range(4):
            kappa = float(np.exp(rng.uniform(math.log(0.5), math.log(min(2.0, (n - 2) / crop)))))
            position = rng.uniform(0, n - 2 - kappa * (crop - 1)) + kappa * np.arange(crop)
            i0 = np.floor(position).astype(int)
            out.append((i, z[i][:, i0] * (1 - (position - i0)) + z[i][:, i0 + 1] * (position - i0)))
    return out


def dilated_order_rows(z: np.ndarray, lengths: np.ndarray, y: np.ndarray, group: np.ndarray, fs: float, crop: int) -> tuple:
    """Order tracking of the dilated crops: rows, labels, source unit."""
    more = dilated_crops(z, lengths, crop)
    envelopes = [log_envelope(d) for _, d in more]
    source = np.array([i for i, _ in more])
    return np.stack([order_spectrum(e, fs, hps_rotation(e, fs)) for e in envelopes]), y[source], group[source]


def prism_controls(data: dict, est: np.ndarray) -> tuple[dict, np.ndarray]:
    """Equal-information controls for the frozen dpf3 front-end: name -> (rows of the centre crops, rows of the dilated crops or None); source recording of each dilated row.

    The same crops, the sidebands, and (comb) the same rotation estimate as the frozen dpf3 front-end.
    """
    fs = float(data["fs"])
    crop = int(round(run.CONFIG["prism"]["crop_s"] * fs))
    lengths = data["lengths"].numpy()
    more = dilated_crops(data["x"].numpy(), lengths, crop)
    source = np.array([i for i, _ in more])
    more_z = np.stack([d for _, d in more]).astype(np.float64)
    centre = np.stack([data["x"][i, :, (n - crop) // 2 : (n - crop) // 2 + crop].numpy() for i, n in enumerate(lengths)]).astype(np.float64)
    with torch.no_grad():
        plus = run.PrismFrontEnd(run.config("prism", "dpf3"), fs, absolute=False)

        def read(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            parts = [plus(torch.as_tensor(batch[i : i + 32], dtype=torch.float32)) for i in range(0, len(batch), 32)]
            return torch.cat([p[0] for p in parts]).numpy().astype(np.float64), torch.cat([p[1] for p in parts]).numpy().astype(np.float64)

        plus_x, comb = read(centre)
        plus_more, comb_more = read(more_z)
    hps_more = np.array([hps_rotation(log_envelope(d), fs) for d in more_z])

    def tracked(batch: np.ndarray, rot: np.ndarray, sidebands: bool) -> np.ndarray:
        rows = [order_spectrum(log_envelope(c), fs, f) for c, f in zip(batch, rot)]
        return np.stack([np.concatenate([r, sideband_orders(c, fs, f)]) for r, c, f in zip(rows, batch, rot)] if sidebands else rows)

    return {
        "order_tracking_sidebands": (tracked(centre, est, True), None),
        "order_tracking_sidebands_dilation": (tracked(centre, est, True), tracked(more_z, hps_more, True)),
        "order_tracking_comb_dilation": (tracked(centre, comb, False), tracked(more_z, comb_more, False)),
        "order_tracking_sidebands_comb": (tracked(centre, comb, True), None),
        "order_tracking_sidebands_comb_dilation": (tracked(centre, comb, True), tracked(more_z, comb_more, True)),
        "dpf_plus_frontend_frozen": (plus_x, None),
        "dpf_plus_frontend_frozen_dilation": (plus_x, plus_more),
    }, source


def prism() -> dict:
    data, _ = run.prism_data(torch.device("cpu"))
    fs = float(data["fs"])
    crop = int(round(run.CONFIG["prism"]["crop_s"] * fs))
    lengths = data["lengths"].numpy()
    z = data["x"].numpy()
    envelopes = []
    for i, n in enumerate(lengths):
        start = max(n - crop, 0) // 2
        envelopes.append(log_envelope(z[i, :, start : start + min(crop, n)]))
    true_rot = data["rotation_hz"].numpy()
    est = np.array([hps_rotation(e, fs) for e in envelopes])
    y, group = data["y"].numpy(), np.array([str(g) for g in data["group"]])
    within = float(np.mean(np.abs(np.log(est / true_rot)) < 0.05))
    print(f"  prism HPS rotation within 5%: {within:.3f}", flush=True)
    sets = {}
    with torch.no_grad():
        frontend = run.PrismFrontEnd(run.CONFIG["prism"], fs, absolute=False)
        starts = torch.as_tensor((np.maximum(lengths - crop, 0) // 2)[:, None] + np.arange(crop)[None, :])
        crops = torch.gather(data["x"], 2, starts[:, None, :].expand(-1, 2, -1))
        ratio = torch.cat([frontend(crops[i : i + 32])[0] for i in range(0, len(crops), 32)]).numpy().astype(np.float64)
    print("  prism dpf_frontend_frozen_init", flush=True)
    sets["dpf_frontend_frozen_init"] = nested_score(ratio, y, group)
    print(f"  prism dpf_frontend_frozen_init: {sets['dpf_frontend_frozen_init']['n_correct']}/{sets['dpf_frontend_frozen_init']['n']}", flush=True)
    for name, rot in (("tacholess_order_tracking", est), ("order_tracking_per_gear_calibration", true_rot)):
        x = np.stack([order_spectrum(e, fs, f) for e, f in zip(envelopes, rot)])
        print(f"  prism {name}", flush=True)
        sets[name] = nested_score(x, y, group)
        print(f"  prism {name}: {sets[name]['n_correct']}/{sets[name]['n']}", flush=True)
    extra = dilated_order_rows(z, lengths, y, group, fs, crop)
    print("  prism tacholess_order_tracking_dilation", flush=True)
    x = np.stack([order_spectrum(e, fs, f) for e, f in zip(envelopes, est)])
    sets["tacholess_order_tracking_dilation"] = nested_score(x, y, group, extra)
    print(f"  prism tacholess_order_tracking_dilation: {sets['tacholess_order_tracking_dilation']['n_correct']}/{sets['tacholess_order_tracking_dilation']['n']}", flush=True)

    controls, source = prism_controls(data, est)
    for name, (x, rows) in controls.items():
        print(f"  prism {name}", flush=True)
        sets[name] = nested_score(x, y, group, None if rows is None else (rows, y[source], group[source]))
        print(f"  prism {name}: {sets[name]['n_correct']}/{sets[name]['n']}", flush=True)
    return {"hps_rotation_within_5pct": within, "hps_rotation_within_5pct_by_gear": {g: float(np.mean(np.abs(np.log(est / true_rot))[group == g] < 0.05)) for g in sorted(set(group), key=int)}, "sets": sets}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*", metavar="SCENE")
    parser.add_argument("--dataset", default="expanded")
    parser.add_argument("--sets", nargs="+", choices=STEEL_SETS)
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    scenes = args.scenes or ("steel", "prism")
    if any(s not in ("steel", "prism") for s in scenes):
        parser.error("SCENE must be steel or prism")
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        result = steel(args.dataset, args.jobs, args.sets or STEEL_SETS[:-1]) if scene == "steel" else prism()
        tag = f"steel_{args.dataset}" if scene == "steel" and args.dataset != "expanded" else scene
        (args.out / f"{tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
