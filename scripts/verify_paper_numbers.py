#!/usr/bin/env python3
"""Recompute the numbers reported in the paper from the lightweight tables in results/.

No GPU, audio or model weights are needed. Every check prints the value quoted in the
paper next to the recomputed value; the script exits with status 1 if any check fails.

    python scripts/verify_paper_numbers.py
"""
import csv
import gzip
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SHAPES = ["100sq", "110x70", "150sq", "150x100", "180x120", "200x80", "210sq", "210x140", "280x130"]
CLASSES = ["0.5", "0.8", "1.0", "1.5"]
SPEEDS = ["80", "100", "120", "140", "160", "180", "200", "220"]
failures = []


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def check(label, paper, value, tol=0.005):
    ok = abs(paper - value) <= tol
    print(f"{'ok ' if ok else 'FAIL'} {label:<72} paper {paper:>9g}   recomputed {value:.4f}")
    if not ok:
        failures.append(label)


# ------------------------------------------------------------------ steel: scoring on the 1,965 segments of the paper
segments = rows(ROOT / "data/manifests/steel_segments.csv")
seg = {r["id"]: r for r in segments}
assert len(seg) == 1965 and len({r["recording_id"] for r in seg.values()}) == 108
cell_of = {i: (SHAPES.index(r["shape"]), CLASSES.index(r["thickness_mm"])) for i, r in seg.items()}
pred = defaultdict(lambda: defaultdict(dict))  # model -> seed -> id -> predicted class
for r in rows(RES / "steel/predictions.csv.gz"):
    if r["id"] in seg:
        pred[r["model"]][int(r["seed"])][r["id"]] = r["prediction"]


def correct(model):
    """seed -> id -> bool."""
    return {s: {i: p == seg[i]["thickness_mm"] for i, p in ps.items()} for s, ps in pred[model].items()}


def cells(ok_by_seed):
    """Array seeds x 9 shapes x 4 thicknesses of recall (%)."""
    out = []
    for ok in ok_by_seed.values():
        hit, n = np.zeros((9, 4)), np.zeros((9, 4))
        for i, v in ok.items():
            hit[cell_of[i]] += v
            n[cell_of[i]] += 1
        assert (n > 0).all() and sum(n.flat) == 1965
        out.append(100 * hit / n)
    return np.array(out)


def recall(model_or_ok):
    c = cells(correct(model_or_ok) if isinstance(model_or_ok, str) else model_or_ok)
    return c.mean(), c.mean(0).mean(0)  # cell-balanced recall, per-thickness recall


def by_shape(model):
    return cells(correct(model)).mean(0).mean(1)  # 9 shapes, seeds averaged


SIGNS9 = np.array(list(itertools.product([-1, 1], repeat=9)))


def paired(x, weights=None):
    """Condition-level paired comparison: estimate, bootstrap 95% CI, wins, exact sign-flip p (Supplementary Note 1)."""
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    idx = np.random.default_rng(42).integers(len(x), size=(20000, len(x)))
    boot = (x[idx] * w[idx]).sum(1) / w[idx].sum(1)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    p = (np.abs(signs @ (w * x)) >= abs((w * x).sum()) - 1e-9).mean()
    return (w * x).sum() / w.sum(), *np.quantile(boot, [0.025, 0.975]), int((x > 1e-9).sum()), int((np.abs(x) < 1e-9).sum()), p


def holm(ps):
    order = np.argsort(ps)
    adj = np.minimum(1, np.maximum.accumulate(np.asarray(ps)[order] * np.arange(len(ps), 0, -1)))
    out = np.empty(len(ps))
    out[order] = adj
    return out


print("\n== Table 2: steel plates, unseen shapes (cell-balanced recall and per-thickness recall, %)")
T2 = {"resonance_peak_features": [55.17, 72.49, 51.28, 37.16, 59.74], "seven_fixed_bands": [84.88, 96.19, 86.01, 67.05, 90.27],
      "spectrogram_cnn": [51.65, 84.68, 44.03, 12.42, 65.45], "sincnet_style": [52.83, 65.17, 69.59, 26.97, 49.57],
      "leaf_style": [65.75, 81.76, 64.24, 34.44, 82.57], "dpf_frozen": [85.32, 98.16, 78.39, 77.62, 87.11],
      "dpf_learned": [89.95, 97.44, 84.44, 85.67, 92.26]}
for m, paper in T2.items():
    r, th = recall(m)
    for label, a, b in zip(["recall", *[k + " mm" for k in CLASSES]], paper, [r, *th]):
        check(f"{m} {label}", a, b)
c = cells(correct("dpf_learned")).mean(0)
check("hardest DPF cell, 1.0 mm on 150x100", 54.37, c[SHAPES.index("150x100"), 2])
d = by_shape("dpf_learned") - by_shape("seven_fixed_bands")
check("DPF minus seven fixed bands (pp)", 5.07, d.mean()); check("  shapes won", 7, (d > 0).sum(), 0)
d = by_shape("dpf_learned") - by_shape("spectrogram_cnn")
check("DPF minus spectrogram CNN (pp)", 38.30, d.mean()); check("  shapes won", 9, (d > 0).sum(), 0)

print("\n== Table 4 (steel columns): ten candidate structures, 40 epochs")
T4 = {0: (89.95, 85.32), 1: (89.20, 84.36), 9: (87.13, 82.97), 3: (79.25, 55.26), 8: (78.47, 53.99), 5: (73.30, 51.94),
      6: (67.94, 55.26), 7: (68.26, 53.99), 2: (65.25, 51.94), 4: (52.16, 47.83)}
for i, (lp, fp) in T4.items():
    ln, fn = ("dpf_learned", "dpf_frozen") if i == 0 else (f"route_{i}_learned", f"route_{i}_frozen")
    check(f"route {i} learned", lp, recall(ln)[0]); check(f"route {i} frozen", fp, recall(fn)[0])

print("\n== Table 5: learnable extraction parameters (seven-comparison Holm family)")
family = [("dpf_learned", "dpf_frozen"), ("dpf_learned", "dpf_frozen_theoretical_fc"), ("dpf_learned", "dpf_learn_windows"),
          ("dpf_learned", "dpf_learn_bands"), ("dpf_learned", "dpf_slope_only"), ("dpf_learned", "dpf_energy_only"),
          ("dpf_learn_bands", "dpf_frozen")]
res = [paired(by_shape(a) - by_shape(b)) for a, b in family]
ph = holm([r[-1] for r in res])
T5 = {"dpf_frozen": (85.32, 4.63, 1.96, 7.65, 7, 0.078), "dpf_frozen_theoretical_fc": (85.14, 4.81, 1.27, 8.93, 8, 0.105),
      "dpf_learn_windows": (85.71, 4.24, 1.93, 6.59, 7, 0.078), "dpf_learn_bands": (88.99, 0.96, -0.22, 2.11, 6, 0.195)}
for (a, b), r, p in zip(family, res, ph):
    if a == "dpf_learned" and b in T5:
        rp, est, lo, hi, wins, pp = T5[b]
        check(f"{b} recall", rp, recall(b)[0]); check("  all learned minus row", est, r[0]); check("  CI low", lo, r[1])
        check("  CI high", hi, r[2]); check("  shapes won", wins, r[3], 0); check("  Holm p", pp, p, 0.0005)

print("\n== Section 5.4: complementarity and equal-dimension substitution")
check("slope-only recall", 67.70, recall("dpf_slope_only")[0]); check("energy-only recall", 49.73, recall("dpf_energy_only")[0])
a, b = correct("dpf_slope_only"), correct("dpf_energy_only")
check("oracle union of the two single-group models", 79.25, recall({s: {i: a[s][i] or b[s][i] for i in a[s]} for s in a})[0])
check("std & mean substitute (MLP)", 86.63, recall("std_mean_learned")[0])
d = by_shape("dpf_learned") - by_shape("std_mean_learned")
check("slope & energy minus std & mean (pp)", 3.32, d.mean()); check("  shapes won", 8, (d > 1e-9).sum(), 0); check("  ties", 1, (abs(d) < 1e-9).sum(), 0)

print("\n== Table 8 and Section 6.4: classifier substitution")
for m, p in [("dpf_frozen__rbf_svm", 80.45), ("dpf_frozen_theoretical_fc__rbf_svm", 83.89), ("dpf_learned__rbf_svm", 87.66),
             ("std_mean_learned__rbf_svm", 87.60)]:
    check(m, p, recall(m)[0])
for m, paper in [("dpf_learned__rbf_svm", [87.66, 93.36, 83.12, 79.63, 94.55]), ("dpf_learned__random_forest", [79.39, 96.70, 84.75, 42.79, 93.32]),
                 ("dpf_learned__gradient_boosted_trees", [79.67, 91.00, 82.17, 53.91, 91.62])]:
    r, th = recall(m)
    for label, x, y in zip(["recall", *[k + " mm" for k in CLASSES]], paper, [r, *th]):
        check(f"{m} {label}", x, y)


def confusion(model, true, predicted):
    out = []
    for s, ps in pred[model].items():
        hit, n = np.zeros((9, 4)), np.zeros((9, 4))
        for i, p in ps.items():
            hit[cell_of[i]] += p == predicted
            n[cell_of[i]] += 1
        out.append((100 * hit / n)[:, CLASSES.index(true)].mean())
    return np.mean(out)


check("random forest: 1.0 mm read as 0.8 mm (%)", 36.4, confusion("dpf_learned__random_forest", "1.0", "0.8"), 0.05)
check("gradient-boosted trees: 1.0 mm read as 0.8 mm (%)", 26.7, confusion("dpf_learned__gradient_boosted_trees", "1.0", "0.8"), 0.05)
check("RBF-SVM, slope & energy: 1.0 mm read as 0.8 mm (%)", 4.5, confusion("dpf_learned__rbf_svm", "1.0", "0.8"), 0.05)
check("RBF-SVM, std & mean: 1.0 mm read as 0.8 mm (%)", 7.0, confusion("std_mean_learned__rbf_svm", "1.0", "0.8"), 0.05)


def cell_weighted(flag):
    """flag: seed -> id -> bool; equal weight over 36 cells and seeds."""
    return cells(flag).mean()


A, B = pred["dpf_learned__rbf_svm"], pred["std_mean_learned__rbf_svm"]
check("two RBF-SVMs agree (%)", 92.8, cell_weighted({s: {i: A[s][i] == B[s][i] for i in A[s]} for s in A}), 0.05)
ca, cb = correct("dpf_learned__rbf_svm"), correct("std_mean_learned__rbf_svm")
check("  only slope & energy correct (%)", 3.2, cell_weighted({s: {i: ca[s][i] and not cb[s][i] for i in ca[s]} for s in ca}), 0.05)
check("  only std & mean correct (%)", 3.1, cell_weighted({s: {i: cb[s][i] and not ca[s][i] for i in ca[s]} for s in ca}), 0.05)

print("\n== Section 5.3.1: nested structure selection, steel (seed 42)")
outer = defaultdict(dict)
for r in rows(RES / "steel/nested_outer_predictions.csv.gz"):
    if r["id"] in seg:
        outer[42][r["id"]] = r["prediction"] == seg[r["id"]]["thickness_mm"]
check("per-fold nested selection", 88.62, recall(dict(outer))[0])
check("fixed selected structure, seed 42", 90.81, recall({42: correct("dpf_learned")[42]})[0])
check("fixed frozen grid, seed 42", 85.85, recall({42: correct("dpf_frozen")[42]})[0])
sel = rows(RES / "steel/nested_selection_outer.csv")
check("outer folds selecting the log transform", 9, sum(r["compression"] == "log" for r in sel), 0)
check("outer folds selecting Gaussian + log", 5, sum((r["band"], r["compression"]) == ("gaussian", "log") for r in sel), 0)
check("outer folds selecting a learned configuration", 9, sum(r["state"] == "learned" for r in sel), 0)

print("\n== Table 7: contrast interventions (shift in pp, 95% CI over shapes)")
eff = {(r["model"], r["test"][:2]): r for r in rows(RES / "steel/interventions.csv")}
T7 = {"selected_original_mlp": (14.12, 6.64, 23.39, -14.93, -22.51, -7.84), "selected_retrained_mlp": (15.11, 7.09, 25.43, -15.58, -25.18, -7.16),
      "selected_retrained_linear": (-0.50, -20.88, 14.89, -14.06, -28.30, -3.49), "raised_cosine_learned": (7.44, 3.23, 11.97, -15.61, -25.69, -6.93),
      "rectangular_learned": (6.90, 2.87, 11.41, -15.88, -28.30, -3.67), "selected_frozen_grid": (5.80, 0.12, 11.04, -29.42, -44.36, -14.85)}
for m, v in T7.items():
    for k, test in enumerate(["H1", "H2"]):
        r = eff[(m, test)]
        for label, p, x in zip(["", " CI low", " CI high"], v[3 * k:3 * k + 3], [r["shift_pp"], r["ci95_low"], r["ci95_high"]]):
            check(f"{m} {test}{label}", p, float(x))
check("original MLP H1: shapes with 0.8 mm recall lowered", 7, sum(float(eff[("selected_original_mlp", "H1")][h]) > 0 for h in SHAPES), 0)

print("\n== Section 6.1: log linearisation and gain invariance (learned layout)")
fit = {r["expr"]: r for r in rows(RES / "steel/log_linearity.csv") if r["layout"] == "L8"}
for e, p in [("log", 0.854), ("power", 0.790), ("sqrt", 0.684), ("identity", 0.527)]:
    check(f"weighted R2, {e}", p, float(fit[e]["R2"]), 0.0005)
check("log minus learnable power", 0.064, float(fit["log"]["R2"]) - float(fit["power"]["R2"]), 0.0005)
gap = [float(r["0"]) for r in rows(RES / "steel/log_minus_power_r2_by_segment.csv.gz") if r["layout"] == "L8"]
check("segment-seed pairs", 5895, len(gap), 0); check("  log better", 5289, sum(g > 0 for g in gap), 0); check("  power better", 606, sum(g < 0 for g in gap), 0)
check("log drift, slope (< 1e-6 training SD)", 0, float(fit["log"]["D"]), 1e-6); check("log drift, energy", 0, float(fit["log"]["E"]), 1e-6)
check("learnable-power drift, slope (training SD)", 1.2, float(fit["power"]["D"]), 0.05); check("learnable-power drift, energy", 7.6, float(fit["power"]["E"]), 0.05)
check("identity drift, slope", 10, float(fit["identity"]["D"]), 0.5); check("identity drift, energy", 41, float(fit["identity"]["E"]), 0.5)

print("\n== Section 6.2: learned band layout over 27 fits")
lay = rows(RES / "steel/learned_band_layout.csv")
assert len(lay) == 108
med = lambda k, q: float(np.median([float(r[q]) for r in lay if r["band"] == str(k)]))
for k, p in zip(range(1, 5), [5.37, 8.195, 10.441, 14.618]):  # Section 6.3.2 quotes three decimals
    check(f"band {k} centre median (kHz)", p, med(k, "centre_hz") / 1000, 0.0005 if k > 1 else 0.005)
for k, p in zip(range(1, 5), [130, 213, 189, 108]):
    check(f"band {k} nominal window duration median (ms)", p, 1000 * med(k, "length_s"), 0.5)
widths = [med(k, "width_oct") for k in range(1, 5)]
check("narrowest band-width median (octave)", 0.18, min(widths), 0.005); check("widest band-width median (octave)", 0.24, max(widths), 0.005)
fits = defaultdict(dict)
for r in lay:
    fits[(r["seed"], r["held_out_shape"])][int(r["band"])] = float(r["centre_hz"]), float(r["width_oct"])
freq = np.fft.rfftfreq(1024, 1 / 44100)
x = np.log2(freq.clip(20))
fc = {h: 343.0**2 / (2 * np.pi * np.sqrt(1.93e11 / (12 * 8000.0 * (1 - 0.29**2))) * h * 1e-3) for h in (1.5, 1.0, 0.8)}
cross, ratio3, ratio4, near2 = [], [], [], 0
for f in fits.values():
    w = np.array([np.exp(-0.5 * ((x - np.log2(c)) / (b / 2.3548))**2) for c, b in (f[k] for k in range(1, 5))])
    w /= w.sum(1, keepdims=True)
    d = w[2] - w[3]
    i = int(np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0) & (freq[:-1] > f[3][0]) & (freq[:-1] < f[4][0]))[0])
    cross.append(freq[i] + (freq[i + 1] - freq[i]) * d[i] / (d[i] - d[i + 1]))
    near2 += abs(f[2][0] / fc[1.5] - 1) < 0.05
cross = np.array(cross)
check("weight crossover of bands 3 and 4, median (kHz)", 12.384, np.median(cross) / 1000, 0.002)
check("  fits with crossover within 5% of fc(1.0 mm)", 26, (abs(cross / fc[1.0] - 1) < 0.05).sum(), 0)
check("fits with band 2 within 5% of fc(1.5 mm)", 27, near2, 0)
check("fits with any band centre within 5% of fc(1.0 mm)", 0, sum(abs(f[k][0] / fc[1.0] - 1) < 0.05 for f in fits.values() for k in f), 0)

print("\n== Section 6.5 and Fig. 5: variance decomposition within the statistical front-end's bands and windows")
cur = rows(RES / "figures/fig5bc_band_curves.csv.gz")
check("band curves (1,965 segments x 4 bands x 3 seeds)", 23580, len(cur), 0)
r2 = np.array([float(r["r2_trend"]) for r in cur])
check("10th percentile of explained variance", 0.57, np.quantile(r2, 0.1))
summ = {r["model"] + r["范围"]: r for r in csv.DictReader(open(RES / "steel/variance_decomposition_summary.csv", encoding="utf-8-sig"))}
s = summ["band_stats1965"]
check("mean explained variance, hierarchical weights (%)", 85.8, 100 * float(s["R2"]), 0.05)
check("curves with negative slope, hierarchical weights (%)", 99.45, float(s["negative"]))
check("mean slope magnitude (1/s)", 43.7, float(s["absD"]), 0.05)
check("mean |slope from std - fitted slope| (1/s)", 2.0, float(s["err"]), 0.05)

# ------------------------------------------------------------------ prism
per = rows(RES / "prism/per_speed.csv")


def speed_units(model):
    acc, n = defaultdict(list), {}
    for r in per:
        if r["model"] == model:
            acc[r["held_out_speed"]].append(100 * int(r["correct"]) / int(r["n"]))
            n[r["held_out_speed"]] = int(r["n"])
    return np.array([np.mean(acc[g]) for g in SPEEDS]), np.array([n[g] for g in SPEEDS], float)


def interval(model):
    a, w = speed_units(model)
    idx = np.random.default_rng(42).integers(8, size=(20000, 8))
    return (a * w).sum() / w.sum(), *np.quantile((a[idx] * w[idx]).sum(1) / w[idx].sum(1), [0.025, 0.975])


print("\n== Table 3: rotating prism, unseen speeds (accuracy % and 95% interval over speeds)")
T3 = {"handcrafted_306": (66.41, 61.89, 71.29), "order_tracking": (88.51, 82.81, 93.70), "order_tracking_stretch": (92.43, 89.30, 95.56),
      "order_tracking_dpf_comb_sidebands": (96.87, 93.99, 98.95), "cnn_on_dpf_spectra": (96.26, 94.01, 98.08),
      "dpf_120ep_frozen": (97.04, 94.69, 99.04), "dpf_120ep_lr1e-3": (97.13, 93.73, 99.39)}
for m, v in T3.items():
    for label, p, x in zip(["", " CI low", " CI high"], v, interval(m)):
        check(f"{m}{label}", p, x)

print("\n== Table 4 (prism columns): ten candidate structures, 40 epochs")
T4p = {0: (95.04, 95.74), 1: (95.13, 95.74), 9: (95.04, 95.82), 3: (93.91, 93.12), 8: (93.65, 93.12), 5: (94.34, 93.04),
       6: (93.73, 93.12), 7: (93.73, 93.12), 2: (93.91, 93.04), 4: (86.60, 83.55)}
for i, (lp, fp) in T4p.items():
    check(f"route {i} learned", lp, interval(f"route_{i}_learned")[0]); check(f"route {i} frozen", fp, interval(f"route_{i}_frozen")[0])

print("\n== Supplementary Table S1: front-end learning-rate sweep, 120 epochs (vs frozen, Holm over five rates)")
S1 = {"1e-4": (96.69, -0.35, -1.30, 0.52, (2, 4, 2)), "3e-4": (97.21, 0.17, -1.04, 1.31, (4, 2, 2)), "1e-3": (97.13, 0.09, -1.65, 1.67, (4, 1, 3)),
      "3e-3": (96.95, -0.09, -1.39, 1.31, (2, 2, 4)), "1e-2": (97.30, 0.26, -0.78, 1.40, (3, 2, 3))}
fa, w = speed_units("dpf_120ep_frozen")
res = {lr: paired(speed_units(f"dpf_120ep_lr{lr}")[0] - fa, w) for lr in S1}
ph = holm([r[-1] for r in res.values()])
for (lr, v), p in zip(S1.items(), ph):
    est, lo, hi, wins, ties, _ = res[lr]
    d = speed_units(f"dpf_120ep_lr{lr}")[0] - fa
    check(f"LR {lr} accuracy", v[0], interval(f"dpf_120ep_lr{lr}")[0]); check("  minus frozen (pp)", v[1], est)
    check("  CI low", v[2], lo); check("  CI high", v[3], hi)
    check("  wins/ties/losses", 0, abs(np.array(v[4]) - [wins, ties, (d < -1e-9).sum()]).sum(), 0); check("  Holm p", 1.0, p, 0.0005)

print("\n== Table 6: rotation-frequency estimate and side count by held-out speed (120 epochs, LR 1e-3)")
rot = defaultdict(lambda: [0, 0])
for r in rows(RES / "prism/rotation_by_speed.csv"):
    if r["model"] in ("dpf_120ep_lr1e-3", "dpf_120ep_frozen"):
        for key in (r["held_out_speed"], "all"):
            rot[(r["model"], key)][0] += int(r["rotation_within_5pct"])
            rot[(r["model"], key)][1] += int(r["n"])
acc = defaultdict(lambda: [0, 0])
for r in per:
    if r["model"] == "dpf_120ep_lr1e-3":
        for key in (r["held_out_speed"], "all"):
            acc[key][0] += int(r["correct"]); acc[key][1] += int(r["n"])
for g, pr, pc in zip(SPEEDS + ["all"], [33.3, 64.6, 83.3, 83.3, 95.0, 91.7, 100.0, 83.3, 79.3], [86.1, 96.5, 97.9, 99.3, 100.0, 100.0, 97.2, 100.0, 97.1]):
    h, n = rot[("dpf_120ep_lr1e-3", g)]
    check(f"speed {g}: rotation estimate within 5%", pr, 100 * h / n, 0.05); check(f"speed {g}: side count correct", pc, 100 * acc[g][0] / acc[g][1], 0.05)
fold_rates = [int(r["rotation_within_5pct"]) / int(r["n"]) for r in rows(RES / "prism/rotation_by_speed.csv") if r["model"] == "dpf_120ep_frozen"]
check("frozen 120 epochs: rotation estimate within 5% (mean over 24 fits)", 77.6, 100 * np.mean(fold_rates), 0.05)

print("\n== Section 5.3.1: nested structure selection, prism (seed 42)")
nest = rows(RES / "prism/nested_selection.csv")
chosen = [r for r in nest if r["selected"] == "1"]
check("per-fold nested selection", 94.52, 100 * sum(int(r["outer_correct"]) for r in chosen) / 383)
r0 = [r for r in per if r["model"] == "route_0_learned" and r["seed"] == "42"]
check("fixed selected structure, seed 42", 95.30, 100 * sum(int(r["correct"]) for r in r0) / 383)
LOG = {0, 1, 9}
check("outer folds selecting the log transform", 7, sum(int(r["candidate"].split("_")[1]) in LOG for r in chosen), 0)
check("outer folds selecting Gaussian + log", 4, sum(r["candidate"].split("_")[1] == "0" for r in chosen), 0)
ties = 0
for g in SPEEDS:
    inner = [int(r["inner_correct"]) for r in nest if r["outer_held_out_speed"] == g]
    ties += inner.count(max(inner)) > 1
check("outer folds whose top inner score is tied", 3, ties, 0)

print(f"\n{'All checks passed.' if not failures else f'{len(failures)} check(s) failed: ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
