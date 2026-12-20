#!/usr/bin/env python3
"""Cell-balanced recall of steel runs on the 1,965 segments of the paper.

For each seed, recall is computed in each of the 36 shape x thickness cells and averaged
with equal weight; the reported value is the mean over seeds.

    python scripts/score_steel.py runs/steel/route_0            # output of train_steel.py
    python scripts/score_steel.py --model dpf_learned           # archived predictions in results/steel
"""
import argparse
import warnings
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHAPES = ["100sq", "110x70", "150sq", "150x100", "180x120", "200x80", "210sq", "210x140", "280x130"]
CLASSES = ["0.5", "0.8", "1.0", "1.5"]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run_dir", nargs="?", type=Path, help="directory containing seed_<n>/<shape>/result.json")
    a.add_argument("--model", help="score a model from results/steel/predictions.csv.gz instead")
    args = a.parse_args()
    with open(ROOT / "data/manifests/steel_segments.csv", encoding="utf-8") as fp:
        seg = {r["id"]: r for r in csv.DictReader(fp)}
    pred = defaultdict(dict)
    if args.model:
        with gzip.open(ROOT / "results/steel/predictions.csv.gz", "rt", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if r["model"] == args.model and r["id"] in seg:
                    pred[int(r["seed"])][r["id"]] = r["prediction"]
    else:
        for f in sorted(args.run_dir.glob("seed_*/*/result.json")):
            for p in json.loads(f.read_text(encoding="utf-8"))["predictions"]:
                if p["id"] in seg:
                    pred[int(f.parts[-3][5:])][p["id"]] = p["prediction"]
    if not pred:
        a.error("no predictions found")
    scores = []
    for seed, ps in sorted(pred.items()):
        hit, n = np.zeros((9, 4)), np.zeros((9, 4))
        for i, p in ps.items():
            k = SHAPES.index(seg[i]["shape"]), CLASSES.index(seg[i]["thickness_mm"])
            hit[k] += p == seg[i]["thickness_mm"]
            n[k] += 1
        cells = np.where(n > 0, 100 * hit / np.maximum(n, 1), np.nan)
        scores.append(cells)
        held = sorted({seg[i]["shape"] for i in ps})
        print(f"seed {seed}: {len(ps)} segments from {len(held)} held-out shape(s); "
              f"cell-balanced recall {np.nanmean(cells):.2f}%")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells of shapes that were not held out
        c = np.nanmean(np.array(scores), axis=0)
    print(f"mean over seeds: {np.nanmean(c):.2f}%  |  per thickness " +
          "  ".join(f"{k} mm {v:.2f}" for k, v in zip(CLASSES, np.nanmean(c, axis=0))))


if __name__ == "__main__":
    main()
