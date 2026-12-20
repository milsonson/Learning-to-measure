#!/usr/bin/env python3
"""Pre-registered scenarios where a learned physical front-end should beat a
hand-placed one (README section 11). Every run writes one json; resumable.

  prior   steel: DPF and the classical 1/3-octave pipeline get the same
          frequency range -- tight (0.6-3 mm coincidence), medium (0.3-10 mm
          coincidence, 1.26-21 kHz) or none (40 Hz-21 kHz). Three seeds.
  few     both scenes: each outer fold trains on m in {2, 4, 6} randomly drawn
          training units (three draws per m, seed 42). DPF learned / frozen
          vs the classical pipeline (steel: tight 1/3 octave; prism: tacholess
          order tracking), classifier chosen by inner leave-one-unit-out.
  aug     prism: black-box 1D CNN on the whitened modulation spectrum (log-Hz
          grid), with and without random shifts along ln f during training
          (a shift in ln f is a change of rotation speed). Three seeds.

  start   prism, order-layer front-end (dpf3): five random starts of the 16
          front-end parameters, log-uniform inside their physical bounds (comb
          weights in 0.1-10); frozen there vs learned from there. Seed 42,
          120 epochs (README section 14).
  start-latent  the same test for the latent-rotation model (dpf4): five new
          draws (seeds 3000 + d), 300 epochs in both arms (README section 16).

  start-steel   steel: five random starts of the 16 front-end parameters (band
          centres and widths, window starts and lengths), log-uniform inside
          their physical bounds; frozen there vs learned from there. Seed 42,
          40 epochs (README section 17).

  band    steel: the band-count x bandwidth matrix of the 1209 band study on
          the selected 210sq snapshot (钢板四分类_窄带与频带数量执行计划,
          section 3.3). Six profiles -- 4/5/6 Gaussian bands, each at the wide
          start width log2(hi/lo)/4 in [1/3, 3] or the narrow start 0.25 in
          [1/6, 1/3] -- all on the equal-ratio centre grid
          centre[i] = lo (hi/lo)^((i+p)/K) with p = 0.50 for the main cells and
          p = 0.25 / 0.75 for the 6n initial-value check. Learned arms use
          front-end lr 1e-3; frozen arms pass 0. 4w and 6n always get a frozen
          arm, 4n gets one as the planned follow-up (4n won the first pass,
          section 3.3). Output layout is
          experiments/steel_band_study/results_<dataset>/common_window/
          <profile>/p<phase>/<model>/seed_<n>/<shape>/.

  band-3n steel, plan section 7: ``3n-high`` is not a fresh 3-band grid; it
          keeps the three upper bands of the 4n mother grid (centres
          7.703 / 11.519 / 17.225 kHz, start width 0.25, bounds [1/6, 1/3])
          and drops the lowest band, so the comparison isolates that removal.
          Learned (lr 1e-3) and same-initialisation frozen (lr 0) arms, seeds
          42 / 7 / 123, 40 epochs, common window. Output goes to
          experiments/steel_band_study/followup_3n/results_<dataset>/
          common_window/3n-high/p050/.

  scenarios.py prior | few-steel | few-prism | aug | start | start-latent | start-steel | band | band-3n
  scenarios.py --collect
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blackbox  # noqa: E402
import classical as cl  # noqa: E402
import ops  # noqa: E402
import run  # noqa: E402

OUT = HERE / "results" / "scenarios"
PANEL4_STEEL = {m: ("4n", .50, .001) for m in ("route_0", *run.PANEL4)}
PANEL3_STEEL = {m: ("4n", .50, 0. if m.endswith("frozen") or m == "panel_cnn" else .001)
                for m in ("route_0", "route_0_frozen", *run.PANEL_MODELS)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRIORS = {
    "tight": run.CONFIG["steel"]["centre_bounds"],
    "medium": (run.coincidence_hz(10e-3), run.coincidence_hz(0.6e-3)),
    "none": (40.0, run.coincidence_hz(0.6e-3)),
}


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def third_octave(lo: float, hi: float) -> list[float]:
    return [1000.0 * 2 ** (k / 3) for k in range(-30, 16) if lo <= 1000.0 * 2 ** (k / 3) <= hi]


@torch.no_grad()
def band_features(data: dict, centres: list[float], bounds) -> np.ndarray:
    cfg = run.CONFIG["steel"]
    fe = run.SteelFrontEnd({**cfg, "bands": len(centres)}, **data["geometry"]).to(DEVICE)
    fe.band = ops.GaussianLogBand(len(centres), bounds, cfg["width_bounds"], centres, [1.0 / 3.0] * len(centres)).to(DEVICE)
    out = [fe(data["x"][i : i + 64].float(), data["mask"][i : i + 64].float()).cpu() for i in range(0, len(data["x"]), 64)]
    return torch.cat(out).numpy().astype(np.float64)


def select_and_test(x, y, group, train_units, test_unit, extra=None) -> dict:
    """Classifier chosen by inner leave-one-unit-out over train_units only. extra: training-only rows (rows, labels, source unit)."""

    def rows_of(units):
        return None if extra is None else (extra[0][np.isin(extra[2], units)], extra[1][np.isin(extra[2], units)])

    candidates = list(cl.classifiers())
    jobs = [(name, make, [u for u in train_units if u != inner], inner) for name, make in candidates for inner in train_units]
    scores = cl.Parallel(n_jobs=20)(cl.delayed(cl._fit_score)(make, x, y, np.isin(group, rest), group == inner, rows_of(rest)) for _, make, rest, inner in jobs)
    total = {name: sum(k for (n, _, _, _), k in zip(jobs, scores) if n == name) for name, _ in candidates}
    name, make = max(candidates, key=lambda c: total[c[0]])
    return {"n_correct": cl._fit_score(make, x, y, np.isin(group, train_units), group == test_unit, rows_of(train_units)), "n": int((group == test_unit).sum()), "chosen": name}


# ============================================================================ prior


def prior(dataset="expanded", out=OUT, frontend_lr=1e-2) -> None:
    data, groups = run.steel_data(dataset, DEVICE)
    group_of = np.array([str(g) for g in data["group"]])
    y = data["y"].numpy()
    for level, bounds in PRIORS.items():
        x = band_features(data, third_octave(*bounds), bounds)
        for outer in groups:
            path = out / "prior" / level / "classical" / f"{outer}.json"
            if not path.is_file():
                save(path, {**select_and_test(x, y, group_of, [g for g in groups if g != outer], outer), "n_features": x.shape[1]})
        for model, seed, outer in product(("dpf", "dpf_frozen"), run_seeds(), groups):
            path = out / "prior" / level / model / f"seed_{seed}" / f"{outer}.json"
            if path.is_file():
                continue
            tr, te = np.where(group_of != outer)[0], np.where(group_of == outer)[0]
            r, _ = run.train_fold("steel", model, data, tr, te, seed=seed, epochs=40, frontend_lr=frontend_lr, device=DEVICE, overrides={"centre_bounds": bounds})
            save(path, {"n_correct": r["n_correct"], "n": r["n"], "centre_hz": r["frontend_learned"]["centre_hz"]})
            print(f"prior {level} {model} seed {seed} {outer}: {r['n_correct']}/{r['n']}", flush=True)


def run_seeds():
    return (42, 7, 123)


# ============================================================================ few


def draws(groups: list[str], outer: str, m: int) -> list[list[str]]:
    rest = [g for g in groups if g != outer]
    rng = np.random.default_rng(1000 * m + groups.index(outer))
    return [sorted(rng.choice(rest, size=m, replace=False).tolist()) for _ in range(3)]


def few(scene: str, dataset="expanded", out=OUT, frontend_lr=1e-2) -> None:
    if scene == "steel":
        data, groups = run.steel_data(dataset, DEVICE)
        bounds = PRIORS["tight"]
        x = band_features(data, third_octave(*bounds), bounds)
    else:
        data, groups = run.prism_data(DEVICE)
        x = prism_order_features(data)
    groups = [str(g) for g in groups]
    group_of = np.array([str(g) for g in data["group"]])
    y = data["y"].numpy()
    if scene == "steel" and any(len(set(y[group_of == group])) != len(data["classes"]) for group in groups):
        raise ValueError("The few-shape protocol requires all thicknesses on each shape for inner selection")
    models = {"dpf": 40, "dpf_frozen": 40}
    if scene == "prism":  # README section 12: the order-layer front-end, and order tracking with the same dilation draws
        models.update({"dpf3": 120, "dpf3_frozen": 120, "dpf4": 120, "dpf4_frozen": 120})  # dpf4: README section 16
        crop = int(round(run.CONFIG["prism"]["crop_s"] * float(data["fs"])))
        extra = cl.dilated_order_rows(data["x"].cpu().numpy(), data["lengths"].numpy(), y, group_of, float(data["fs"]), crop)
        # README section 14, addendum: the equal-information controls on the same draws
        controls, source = cl.prism_controls({**data, "x": data["x"].cpu()}, np.array([cl.hps_rotation(cl.log_envelope(c), float(data["fs"])) for c in centre_crops(data)]))
        equal_x, equal_rows = controls["order_tracking_sidebands_comb_dilation"]
    for m, outer in product((2, 4, 6), groups):
        for d, units in enumerate(draws(groups, outer, m)):
            path = out / f"few_{scene}" / f"m{m}" / "classical" / f"{outer}_d{d}.json"
            if not path.is_file():
                save(path, {**select_and_test(x, y, group_of, units, outer), "units": units})
            path = out / f"few_{scene}" / f"m{m}" / "classical_dilation" / f"{outer}_d{d}.json"
            if scene == "prism" and not path.is_file():
                save(path, {**select_and_test(x, y, group_of, units, outer, extra), "units": units})
            path = out / f"few_{scene}" / f"m{m}" / "classical_equal" / f"{outer}_d{d}.json"
            if scene == "prism" and not path.is_file():
                save(path, {**select_and_test(equal_x, y, group_of, units, outer, (equal_rows, y[source], group_of[source])), "units": units})
            path = out / f"few_{scene}" / f"m{m}" / "logfreq_dilation" / f"{outer}_d{d}.json"
            if scene == "prism" and not path.is_file():
                tr, te = np.where(np.isin(group_of, units))[0], np.where(group_of == outer)[0]
                save(path, {"n_correct": blackbox.train_fold("logfreq", True, data, tr, te, 42, DEVICE), "n": len(te), "units": units})
                print(f"few {scene} m{m} logfreq_dilation {outer} d{d}", flush=True)
            for model, epochs in models.items():
                path = out / f"few_{scene}" / f"m{m}" / model / f"{outer}_d{d}.json"
                if path.is_file():
                    continue
                tr, te = np.where(np.isin(group_of, units))[0], np.where(group_of == outer)[0]
                r, _ = run.train_fold(scene, model, data, tr, te, seed=42, epochs=epochs, frontend_lr=frontend_lr, device=DEVICE)
                save(path, {"n_correct": r["n_correct"], "n": r["n"], "units": units})
                print(f"few {scene} m{m} {model} {outer} d{d}: {r['n_correct']}/{r['n']}", flush=True)


def centre_crops(data: dict) -> list[np.ndarray]:
    crop = int(round(run.CONFIG["prism"]["crop_s"] * float(data["fs"])))
    z = data["x"].cpu().numpy()
    return [z[i, :, max(n - crop, 0) // 2 : max(n - crop, 0) // 2 + min(crop, n)] for i, n in enumerate(data["lengths"].numpy())]


def prism_order_features(data: dict) -> np.ndarray:
    fs = float(data["fs"])
    envelopes = [cl.log_envelope(c) for c in centre_crops(data)]
    return np.stack([cl.order_spectrum(e, fs, cl.hps_rotation(e, fs)) for e in envelopes])


# ============================================================================ aug


class SpectrumCNN(nn.Module):
    """1D CNN on the log-Hz modulation spectrum; global mean/std pooling."""

    def __init__(self, n_classes: int) -> None:
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv1d(cin, cout, 9, stride=2, padding=4, bias=False), nn.BatchNorm1d(cout), nn.GELU())

        self.body = nn.Sequential(block(1, 32), block(32, 64), block(64, 96), block(96, 128))
        self.head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        h = self.body(s[:, None])
        return self.head(torch.cat([h.mean(-1), h.std(-1)], 1))


def aug() -> None:
    data, groups = run.prism_data(DEVICE)
    groups = [str(g) for g in groups]
    group_of = np.array([str(g) for g in data["group"]])
    fe = run.PrismFrontEnd(run.CONFIG["prism"], data["fs"], absolute=False).to(DEVICE).requires_grad_(False)
    crop = int(round(run.CONFIG["prism"]["crop_s"] * data["fs"]))
    step = float(fe.modulation.log_grid[1] - fe.modulation.log_grid[0])
    max_shift = int(round(math.log(2.52 / 0.40) / step))  # the full span of training speeds

    def spectra(chosen, gen, train):
        lengths = data["lengths"][chosen]
        room = (lengths - crop).clamp_min(0)
        starts = (torch.rand(len(chosen), generator=gen) * (room + 1)).long() if train else room // 2
        idx = (starts[:, None] + torch.arange(crop)[None, :]).to(DEVICE)
        z = torch.gather(data["x"][chosen], 2, idx[:, None, :].expand(-1, 2, -1))
        return fe.modulation(fe.envelope(z))

    def shift(s, gen):
        k = torch.randint(-max_shift, max_shift + 1, (len(s),), generator=gen).to(DEVICE)
        pos = (torch.arange(s.shape[1], device=DEVICE)[None, :] - k[:, None]).clamp(0, s.shape[1] - 1)
        return torch.gather(s, 1, pos)

    for augment, seed, outer in product((False, True), run_seeds(), groups):
        path = OUT / "aug" / ("cnn_shift" if augment else "cnn") / f"seed_{seed}" / f"{outer}.json"
        if path.is_file():
            continue
        run.seed_everything(seed)
        gen = torch.Generator().manual_seed(seed)
        tr, te = np.where(group_of != outer)[0], np.where(group_of == outer)[0]
        net = SpectrumCNN(len(data["classes"])).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=40 * math.ceil(len(tr) / 32), pct_start=0.15)
        y = data["y"].to(DEVICE)
        for _ in range(40):
            net.train()
            order = torch.as_tensor(tr)[torch.randperm(len(tr), generator=gen)]
            for b in range(0, len(order), 32):
                chosen = order[b : b + 32]
                s = spectra(chosen, gen, True)
                s = shift(s, gen) if augment else s
                loss = F.cross_entropy(net(s), y[chosen])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(spectra(torch.as_tensor(te[b : b + 32]), gen, False)).argmax(1) for b in range(0, len(te), 32)])
        n_correct = int((pred == y[te]).sum())
        save(path, {"n_correct": n_correct, "n": len(te)})
        print(f"aug {'shift' if augment else 'none'} seed {seed} {outer}: {n_correct}/{len(te)}", flush=True)


# ============================================================================ start


def start(base: str = "dpf3", first_seed: int = 2000, epochs: int = 120) -> None:
    data, groups = run.prism_data(DEVICE)
    group_of = np.array([str(g) for g in data["group"]])
    cfg = run.config("prism", base)
    for d in range(5):
        rng = np.random.default_rng(first_seed + d)

        def draw(bounds, size=None):
            return np.exp(rng.uniform(math.log(bounds[0]), math.log(bounds[1]), size))

        overrides = {
            "carrier_init": float(draw(cfg["carrier_bounds"])), "carrier_width_init": float(draw(cfg["carrier_width_bounds"])),
            "tau_init": float(draw(cfg["tau_bounds"])), "whitening_init": float(draw(cfg["whitening_bounds"])),
            "comb_init": draw((0.1, 10.0), cfg["n_harmonics"]).tolist(),
        }
        for model, g in product((f"{base}_frozen", base), groups):
            path = OUT / "start" / model / f"draw_{d}" / f"{g}.json"
            if path.is_file():
                continue
            tr, te = np.where(group_of != str(g))[0], np.where(group_of == str(g))[0]
            r, _ = run.train_fold("prism", model, data, tr, te, seed=42, epochs=epochs, frontend_lr=1e-2, device=DEVICE, overrides=overrides)
            save(path, {"n_correct": r["n_correct"], "n": r["n"], "start": overrides, "learned": r["frontend_learned"], "rotation_within_5pct": r["rotation_within_5pct"]["test"]})
            print(f"start {model} draw {d} {g}: {r['n_correct']}/{r['n']}  f_rot within 5%: {r['rotation_within_5pct']['test']:.2f}", flush=True)


def start_steel(dataset="expanded", out=OUT, frontend_lr=1e-2) -> None:
    data, groups = run.steel_data(dataset, DEVICE)
    group_of = np.array(data["group"])
    cfg = run.CONFIG["steel"]
    for d in range(5):
        rng = np.random.default_rng(4000 + d)

        def draw(bounds):
            return np.exp(rng.uniform(math.log(bounds[0]), math.log(bounds[1]), cfg["bands"])).tolist()

        overrides = {"centre_init": draw(cfg["centre_bounds"]), "width_init": draw(cfg["width_bounds"]), "start_init": draw(cfg["start_bounds"]), "length_init": draw(cfg["length_bounds"])}
        for model, g in product(("dpf_frozen", "dpf"), groups):
            path = out / "start_steel" / model / f"draw_{d}" / f"{g}.json"
            if path.is_file():
                continue
            tr, te = np.where(group_of != g)[0], np.where(group_of == g)[0]
            r, _ = run.train_fold("steel", model, data, tr, te, seed=42, epochs=40, frontend_lr=frontend_lr, device=DEVICE, overrides=overrides)
            save(path, {"n_correct": r["n_correct"], "n": r["n"], "start": r["frontend_init"], "learned": r["frontend_learned"]})
            print(f"start_steel {model} draw {d} {g}: {r['n_correct']}/{r['n']}", flush=True)


# ============================================================================ band

#: (profile, grid phase, model, front-end lr). Main matrix = one cell per
#: profile at p=0.50; 4w and 6n also get frozen arms, 6n also gets p=0.25/0.75.
#: ``4n`` frozen is the planned follow-up, run because 4n was the best learned
#: group of the first pass (plan section 3.3).
BAND_CELLS = (
    ("4w", 0.50, "route_0", 1e-3),
    ("4w", 0.50, "route_0_frozen", 0.0),
    ("4n", 0.50, "route_0", 1e-3),
    ("4n", 0.50, "route_0_frozen", 0.0),
    ("5w", 0.50, "route_0", 1e-3),
    ("5n", 0.50, "route_0", 1e-3),
    ("6w", 0.50, "route_0", 1e-3),
    ("6n", 0.50, "route_0", 1e-3),
    ("6n", 0.50, "route_0_frozen", 0.0),
    ("6n", 0.25, "route_0", 1e-3),
    ("6n", 0.25, "route_0_frozen", 0.0),
    ("6n", 0.75, "route_0", 1e-3),
    ("6n", 0.75, "route_0_frozen", 0.0),
)
BAND_STUDY_ROOT = HERE.parents[1] / "experiments" / "steel_band_study"

#: Plan section 7: keep the three upper bands of the 4n mother grid and drop the
#: lowest one. Always p=0.50 because the mother grid is the p=0.50 four-band one.
THREE_BAND_CELLS = (
    ("3n-high", 0.50, "route_0", 1e-3),
    ("3n-high", 0.50, "route_0_frozen", 0.0),
)


def _run_cells(cells, root: Path, dataset, epochs, seeds, batch=None) -> None:
    """Run ``(profile, phase, model, front-end lr)`` cells through ``run.py`` (resumable)."""
    import subprocess

    root.mkdir(parents=True, exist_ok=True)
    chosen = tuple(cells)
    if batch is not None:
        index, count = (int(part) for part in batch.split("/"))
        if not 0 <= index < count:
            raise ValueError(f"Batch {batch!r} is not i/n with 0 <= i < n")
        chosen = tuple(cell for k, cell in enumerate(chosen) if k % count == index)
    for profile, phase, model, frontend_lr in chosen:
        run.steel_band_plan(profile, phase)  # raises on an unknown profile/phase
        cell = root / profile / f"p{round(phase * 100):03d}"
        command = [sys.executable, str(HERE / "run.py"), "--scene", "steel", "--dataset", dataset,
                   "--steel-common-window", "--steel-band-profile", profile,
                   "--steel-grid-phase", f"{phase:.2f}", "--models", model,
                   "--seeds", *map(str, seeds), "--epochs", str(epochs),
                   "--frontend-lr", f"{frontend_lr:g}", "--out", str(cell)]
        line = " ".join(command)
        print(line, flush=True)
        with (root / "commands.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        subprocess.run(command, check=True)


def band(dataset, out=None, epochs=40, seeds=(42, 7, 123), batch=None) -> None:
    """Run the steel band matrix cell by cell through ``run.py`` (resumable).

    ``batch="i/n"`` runs only the cells whose index modulo n is i, so several
    processes can cover disjoint cells; ``run.py`` still reuses completed folds.
    """
    root = Path(out) if out is not None else BAND_STUDY_ROOT / f"results_{dataset}" / "common_window"
    _run_cells(BAND_CELLS, root, dataset, epochs, seeds, batch)


def band_3n(dataset, out=None, epochs=40, seeds=(42, 7, 123)) -> None:
    """Plan section 7 follow-up: three upper narrow bands, learned and frozen."""
    root = (Path(out) if out is not None
            else BAND_STUDY_ROOT / "followup_3n" / f"results_{dataset}" / "common_window")
    _run_cells(THREE_BAND_CELLS, root, dataset, epochs, seeds)


#: Plan section 8: nominal observation limits (ms after the flash) on the
#: right-extended snapshot, with the 4n band profile held fixed.
WINDOW_TIMES = (100, 200, 250, 300)


def band_window(dataset, out=None, times=WINDOW_TIMES, seeds=(42, 7, 123), epochs=40, batch=None) -> None:
    """Run the 4n window sweep cell by cell through ``run.py`` (resumable)."""
    import subprocess

    root = Path(out) if out is not None else BAND_STUDY_ROOT / "followup_window" / f"results_{dataset}"
    root.mkdir(parents=True, exist_ok=True)
    chosen = tuple(times)
    if batch is not None:
        index, count = (int(part) for part in batch.split("/"))
        if not 0 <= index < count:
            raise ValueError(f"Batch {batch!r} is not i/n with 0 <= i < n")
        chosen = tuple(value for k, value in enumerate(chosen) if k % count == index)
    for window_ms in chosen:
        cell = root / f"window_{window_ms}ms" / "4n" / "p050"
        command = [sys.executable, str(HERE / "run.py"), "--scene", "steel", "--dataset", dataset,
                   "--steel-common-window", "--steel-common-window-ms", f"{window_ms:g}",
                   "--steel-band-profile", "4n", "--steel-grid-phase", "0.50", "--models", "route_0",
                   "--seeds", *map(str, seeds), "--epochs", str(epochs),
                   "--frontend-lr", "0.001", "--out", str(cell)]
        line = " ".join(command)
        print(line, flush=True)
        with (root / "commands.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        subprocess.run(command, check=True)


# ============================================================================ collect


def collect(out=OUT) -> None:
    def total(paths):
        rs = [json.loads(p.read_text()) for p in paths]
        return sum(r["n_correct"] for r in rs), sum(r["n"] for r in rs), len(rs)

    summary = {}
    for d in sorted(p for p in out.rglob("*") if p.is_dir() and any(p.glob("*.json"))):
        k, n, runs = total(sorted(d.glob("*.json")))
        key = d.relative_to(out).as_posix()
        summary[key] = {"n_correct": k, "n": n, "runs": runs, "accuracy": k / n}
    # seeds pooled per model
    pooled = {}
    for key, v in summary.items():
        parent = key.rsplit("/seed_", 1)[0]
        if "/seed_" in key:
            p = pooled.setdefault(parent, {"n_correct": 0, "n": 0, "runs": 0})
            for f in ("n_correct", "n", "runs"):
                p[f] += v[f]
    for key, p in pooled.items():
        summary[key] = {**p, "accuracy": p["n_correct"] / p["n"]}
    save(out / "summary.json", summary)
    for key in sorted(summary):
        if "/seed_" not in key:
            v = summary[key]
            print(f"{key:40s} {100 * v['accuracy']:5.1f}%  ({v['n_correct']}/{v['n']}, {v['runs']} runs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", choices=("prior", "few-steel", "few-prism", "aug", "start", "start-latent", "start-steel", "band", "band-3n", "band-window"))
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--dataset", default="expanded")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--frontend-lr", type=float)
    parser.add_argument("--batch", help="band only: run cells with index %% n == i, e.g. 1/3")
    args = parser.parse_args()
    out = args.out or (OUT if args.dataset == "expanded" else OUT.parent / f"scenarios_{args.dataset}")
    frontend_lr = args.frontend_lr if args.frontend_lr is not None else (1e-2 if args.dataset == "expanded" else 1e-3)
    steel = {"prior": prior, "few-steel": lambda *p: few("steel", *p), "start-steel": start_steel,
             "band": lambda d, _, lr: band(d, args.out, batch=args.batch),
             "band-3n": lambda d, _, lr: band_3n(d, args.out),
             "band-window": lambda d, _, lr: band_window(d, args.out, batch=args.batch)}
    other = {"few-prism": lambda: few("prism"), "aug": aug, "start": start,
             "start-latent": lambda: start("dpf4", 3000, 300)}
    if args.collect and args.job is None:
        collect(out)
    elif not args.collect and args.job in steel:
        steel[args.job](args.dataset, out, frontend_lr)
    elif not args.collect and args.job in other and args.dataset == "expanded" and args.out is None and args.frontend_lr is None:
        other[args.job]()
    else:
        parser.error("Choose one scenario or --collect. Dataset and output options are for steel.")
