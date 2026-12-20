#!/usr/bin/env python3
"""Steel-plate thickness task: leave-one-shape-out training of the DPF and its ablations.

Builds the flash-aligned spectrograms from ``data/manifests/steel_segments.csv``
and calls the shared training loop ``diffphys/dpf/run.py::train_fold`` with the
protocol of the paper (AdamW, one-cycle schedule, 40 epochs, batch 32, classifier
peak LR 3e-3, front-end peak LR 1e-3 learned / 0 frozen, last epoch reported).

The manifest lists the 1,965 segments (108 recordings) analysed in the paper. Each fold
trains on the eight remaining shapes and predicts every segment of the held-out shape;
``scripts/score_steel.py`` turns the predictions into cell-balanced recall.

Examples
--------
    python scripts/train_steel.py --model route_0 --seeds 42 --shapes 110x70        # one fold, selected structure
    python scripts/train_steel.py --model route_0_frozen --frontend-lr 0            # frozen geometric grid, all folds
    python scripts/train_steel.py --model route_0 --trainable bands                 # learn bands, freeze windows
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diffphys" / "dpf"))
import run  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "steel_segments.csv"
CLASSES = ("0.5", "0.8", "1.0", "1.5")
SHAPES = ("100sq", "110x70", "150sq", "150x100", "180x120", "200x80", "210sq", "210x140", "280x130")
SR, N_FFT, HOP, PRE, POST = 44100, 1024, 128, 16, 52
# Selected structure: four narrow Gaussian bands on the geometric grid, 4.2-21.1 kHz.
OVERRIDES = run.band_overrides(run.steel_band_plan("4n", 0.50))
TRAINABLE = {"bands": ("band.centre.log", "band.width.log"), "windows": ("fit.start.log", "fit.length.log")}
# Model names understood by run.config(): route_0 ... route_9 (optionally _frozen) are the ten candidate
# structures (route_0 = Gaussian + log, the selected structure); P8_frozen fixes bands 2-4 at the theoretical
# coincidence frequencies; D4only / E4only keep only decay slopes / relative energies; panel_cnn is the
# same-input spectrogram CNN.
MODELS = [f"route_{i}{s}" for i in range(10) for s in ("", "_frozen")] + ["P8_frozen", "D4only", "E4only", "panel_cnn"]


def load_manifest(path=MANIFEST):
    with open(path, encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def spectrogram(path, device):
    """Peak-normalised mono clip -> 68 STFT power frames (16 before, 52 from the flash frame)."""
    v, sr = sf.read(str(path), always_2d=True)
    assert sr == SR, path
    x = torch.tensor(v.mean(1), dtype=torch.float32, device=device)
    x = x / x.abs().max()
    p = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT, device=device), return_complex=True).abs().square().T
    i = int(p.sum(1).argmax())  # flash frame = maximum broadband power
    assert i + POST <= len(p), path
    k = max(PRE - i, 0)
    return F.pad(p[max(0, i - PRE):i + POST], (0, 0, k, 0)).half(), torch.arange(PRE + POST) >= k


def steel_data(rows, device):
    specs, masks = zip(*(spectrogram(ROOT / "data" / r["clip"], device) for r in rows))
    data = run.steel_common_window(dict(
        x=torch.stack(specs), mask=torch.stack(masks), ids=[r["id"] for r in rows],
        group=[r["shape"] for r in rows], classes=CLASSES,
        y=torch.tensor([CLASSES.index(r["thickness_mm"]) for r in rows]),
        geometry=dict(sr=SR, n_fft=N_FFT, hop=HOP, n_frames=PRE + POST, pre_frames=PRE)))
    for k in ("x", "mask", "fit_mask"):
        data[k] = data[k].to(device)
    return data


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", default="route_0", choices=MODELS)
    a.add_argument("--frontend-lr", type=float, default=1e-3, help="front-end peak LR (use 0 for frozen models)")
    a.add_argument("--trainable", choices=tuple(TRAINABLE), help="learn only the band or only the window parameters")
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    a.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=SHAPES, help="held-out shapes (folds)")
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--out", type=Path, default=ROOT / "runs" / "steel")
    args = a.parse_args()
    if args.model.endswith("_frozen") and args.frontend_lr != 0:
        a.error("frozen models need --frontend-lr 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_manifest()
    data = steel_data(rows, device)
    shape = np.array([r["shape"] for r in rows])
    name = args.model + (f"_learn_{args.trainable}" if args.trainable else "")
    for seed in args.seeds:
        for h in args.shapes:
            train = np.flatnonzero(shape != h)
            test = np.flatnonzero(shape == h)
            result, _ = run.train_fold(
                "steel", args.model, data, train, test, seed=seed, epochs=args.epochs,
                frontend_lr=args.frontend_lr, device=device, overrides=OVERRIDES,
                frontend_parameters=TRAINABLE.get(args.trainable), track_test_history=False,
                keep_singleton_tail=True)
            result.update(model=name, fold=h, frontend_lr=args.frontend_lr)
            out = args.out / name / f"seed_{seed}" / h / "result.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
            print(f"{name} seed {seed} hold out {h}: {result['n_correct']}/{result['n']}", flush=True)


if __name__ == "__main__":
    main()
