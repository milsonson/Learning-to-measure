#!/usr/bin/env python3
"""Batch training script for route comparison experiment.

Runs 10 routes × 2 scenes × 2 modes (learned/frozen) × 3 seeds.
"""

import subprocess
import sys
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "diffphys"))
import paths

RUN_SCRIPT = ROOT / "diffphys" / "dpf" / "run.py"
OUT_ROOT = ROOT / "experiments" / "route_comparison" / "results"

ROUTES = list(range(10))
SCENES = ["steel", "prism"]
MODES = ["learned", "frozen"]
SEEDS = [42, 7, 123]

# Frontend learning rates
LR_LEARNED = 1e-3  # Slow learning based on existing results
LR_FROZEN = 0.0    # Will use frozen suffix instead

EPOCHS = 40

def run_experiment(scene, route, mode, seeds, dataset, out_root, dry_run=False):
    """Run one route × scene × mode combination for all seeds."""
    model_name = f"route_{route}" if mode == "learned" else f"route_{route}_frozen"

    cmd = [
        sys.executable,
        str(RUN_SCRIPT),
        "--scene", scene,
        "--models", model_name,
        "--seeds", *[str(s) for s in seeds],
        "--epochs", str(EPOCHS),
        "--frontend-lr", str(LR_LEARNED if mode == "learned" else LR_FROZEN),
        "--out", str(out_root / scene),
    ]

    if scene == "steel":
        cmd.extend(["--dataset", dataset])

    desc = f"{scene} route_{route} {mode} seeds={seeds}"
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Running: {desc}")
    print(f"Command: {' '.join(cmd)}")

    if dry_run:
        return True

    start = time.time()
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        elapsed = time.time() - start
        print(f"✓ Completed {desc} in {elapsed/60:.1f} minutes")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed {desc}: {e}")
        return False

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--routes", type=int, nargs="+", default=ROUTES, choices=ROUTES, help="Routes to run")
    parser.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES, help="Scenes to run")
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES, help="Modes to run")
    parser.add_argument("--steel-dataset", choices=tuple(paths.steel_datasets()), default="expanded")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quick", action="store_true", help="Quick test: 1 route, 1 scene, 1 mode, 1 seed")
    args = parser.parse_args()

    if args.quick:
        routes = [0]
        scenes = ["steel"]
        modes = ["learned"]
        seeds = [42]
        print("Quick mode: testing route_0 steel learned seed=42 only")
    else:
        routes = args.routes
        scenes = args.scenes
        modes = args.modes
        seeds = args.seeds
    out_root = args.out or (OUT_ROOT if args.steel_dataset == "expanded"
                            else OUT_ROOT.parent / f"results_{args.steel_dataset}")

    total = len(routes) * len(scenes) * len(modes)
    print(f"{'='*60}")
    print(f"Route Comparison Batch Training")
    print(f"{'='*60}")
    print(f"Routes: {routes}")
    print(f"Scenes: {scenes}")
    print(f"Modes: {modes}")
    print(f"Seeds: {seeds}")
    print(f"Total experiments: {total}")
    print(f"Output directory: {out_root}")
    print(f"{'='*60}\n")

    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

    results = []
    start_time = time.time()

    for i, (scene, route, mode) in enumerate(
        [(s, r, m) for s in scenes for r in routes for m in modes], 1
    ):
        print(f"\n[{i}/{total}] Starting: {scene} route_{route} {mode}")
        success = run_experiment(scene, route, mode, seeds, args.steel_dataset, out_root, dry_run=args.dry_run)
        results.append((scene, route, mode, success))

    # Summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Batch Training Summary")
    print(f"{'='*60}")
    print(f"Total time: {elapsed/3600:.2f} hours")
    print(f"Successful: {sum(1 for r in results if r[3])}/{total}")
    print(f"Failed: {sum(1 for r in results if not r[3])}/{total}")

    if any(not r[3] for r in results):
        print("\nFailed experiments:")
        for scene, route, mode, success in results:
            if not success:
                print(f"  - {scene} route_{route} {mode}")

    return 0 if all(r[3] for r in results) else 1

if __name__ == "__main__":
    raise SystemExit(main())
