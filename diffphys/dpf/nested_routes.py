#!/usr/bin/env python3
"""Nested leave-one-group-out selection within the prespecified route menu."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import run

OUT = Path(__file__).resolve().parent / "results" / "nested_routes"
SEED = 42
EPOCHS = 40
LEARNED_LR = 1e-3
FROZEN = ("route_0_frozen", "route_1_frozen", "route_2_frozen",
          "route_6_frozen", "route_7_frozen", "route_9_frozen")
LEARNED = ("route_0", "route_1", "route_2", "route_3", "route_5",
           "route_6", "route_7", "route_8", "route_9")
MENU = FROZEN + LEARNED


def runs(groups, candidates):
    for candidate in candidates:
        for outer in groups:
            yield candidate, outer, None
            for inner in groups:
                if inner != outer:
                    yield candidate, outer, inner


def path_of(root, scene, candidate, outer, inner):
    name = "test" if inner is None else f"inner_{inner}"
    return root / scene / candidate / f"outer_{outer}" / f"{name}.json"


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_score(path, expected_n, fingerprint=None):
    score = json.loads(path.read_text(encoding="utf-8"))
    correct, n = score["n_correct"], score["n"]
    if (type(correct) is not int or type(n) is not int or n != expected_n
            or not 0 <= correct <= n or score.get("data_fingerprint") != fingerprint):
        raise ValueError(f"Invalid split counts in {path}: {score}")
    return correct, n


def inner_scores(root, scene, candidate, outer, groups, sizes, fingerprint):
    return [read_score(path_of(root, scene, candidate, outer, inner), sizes[inner], fingerprint)
            for inner in groups if inner != outer]


def collect(root, scene, candidates, groups, sizes, fingerprint):
    folds = []
    for outer in groups:
        inner_units = [inner for inner in groups if inner != outer]
        results = [inner_scores(root, scene, name, outer, groups, sizes, fingerprint) for name in candidates]
        correct = [sum(c for c, _ in parts) for parts in results]
        n = sum(sizes[inner] for inner in inner_units)
        ranked = sorted(range(len(candidates)), key=lambda i: (-correct[i], i))
        best = ranked[0]
        tied = [candidates[i] for i in ranked if correct[i] == correct[best]]
        gap = 100 * (correct[best] - correct[ranked[1]]) / n if len(ranked) > 1 else None
        tests = [read_score(path_of(root, scene, name, outer, None), sizes[outer], fingerprint) for name in candidates]
        folds.append({
            "outer": outer, "inner_units": inner_units, "inner_accuracy": [c / n for c in correct],
            "inner_se": [float(np.std([c / size for c, size in parts], ddof=1) / math.sqrt(len(parts)))
                         for parts in results],
            "inner_correct": correct, "inner_n": n, "test": tests,
            "chosen": candidates[best], "chosen_test": tests[best], "gap_to_second": gap,
            "tied_candidates": tied if len(tied) > 1 else [],
        })

    def select(indices):
        if not indices:
            return None
        choices = [max(indices, key=lambda i: (fold["inner_correct"][i], -i)) for fold in folds]
        tested = [fold["test"][i] for fold, i in zip(folds, choices)]
        return {
            "chosen": [candidates[i] for i in choices],
            "n_correct": sum(c for c, _ in tested),
            "n": sum(n for _, n in tested),
        }

    everything = list(range(len(candidates)))
    selected = select(everything)
    counts = Counter(selected["chosen"])
    per_candidate = {
        name: [sum(fold["test"][i][0] for fold in folds), sum(fold["test"][i][1] for fold in folds)]
        for i, name in enumerate(candidates)
    }
    summary = {
        "scene": scene, "seed": SEED, "epochs": EPOCHS,
        "data_fingerprint": fingerprint,
        "frontend_lr_learned": LEARNED_LR, "frontend_lr_frozen": 0.0,
        "rule": "all remaining units; pooled inner accuracy; menu order breaks exact ties; alpha=0.5 duplicates removed",
        "subset_mode": tuple(candidates) != MENU, "candidates": candidates, "folds": folds,
        "selection": {
            "all": selected,
            "frozen_only": select([i for i in everything if candidates[i] in FROZEN]),
            "learned_only": select([i for i in everything if candidates[i] in LEARNED]),
            "nested_accuracy": {key: selected[key] for key in ("n_correct", "n")},
            "chosen_counts": {name: counts[name] for name in candidates},
            "learned_chosen_folds": sum(name in LEARNED for name in selected["chosen"]),
            "near_tie_folds": sum(f["gap_to_second"] is not None and f["gap_to_second"] < 0.5
                                  for f in folds),
        },
        "per_candidate_test": per_candidate,
        "per_candidate_outer_test": per_candidate,
    }
    save(root / f"{scene}.json", summary)
    for key in ("all", "frozen_only", "learned_only"):
        selection = summary["selection"][key]
        if selection is not None:
            print(f"{scene} nested [{key}]: {selection['n_correct']}/{selection['n']}  {selection['chosen']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("steel", "prism"), required=True)
    parser.add_argument("--dataset", default="expanded", help="Steel dataset")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    analysis = parser.add_mutually_exclusive_group()
    analysis.add_argument("--collect", action="store_true")
    analysis.add_argument("--inner", action="store_true")
    parser.add_argument("--only", default="", help="exact candidate name, or a prefix with no exact match")
    parser.add_argument("--subset", nargs="+", choices=MENU, default=[])
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("--worker must be in [0, --workers)")
    candidates = [name for name in MENU if not args.subset or name in args.subset]
    if args.subset and not {"route_2", "route_2_frozen", "route_5"}.intersection(candidates):
        parser.error("--subset must include route 2 or 5")
    if args.only:
        if args.collect:
            parser.error("--only is for training or --inner")
        candidates = [args.only] if args.only in candidates else [
            name for name in candidates if name.startswith(args.only)]
        if not candidates:
            parser.error(f"no candidates match --only {args.only}")
    device = torch.device("cpu" if args.collect or args.inner or not torch.cuda.is_available() else "cuda")
    data, raw_groups = run.steel_data(args.dataset, device) if args.scene == "steel" else run.prism_data(device)
    root = args.out or (OUT if args.scene != "steel" or args.dataset == "expanded"
                        else OUT.parent / f"nested_routes_{args.dataset}")
    fingerprint = data.get("fingerprint")
    groups = [str(g) for g in raw_groups]
    group_of = np.asarray([str(g) for g in data["group"]])
    sizes = Counter(group_of)
    if args.collect:
        collect(root, args.scene, candidates, groups, sizes, fingerprint)
        return
    if args.inner:
        for name in candidates:
            per_outer = []
            for outer in groups:
                try:
                    parts = inner_scores(root, args.scene, name, outer, groups, sizes, fingerprint)
                except FileNotFoundError:
                    continue
                per_outer.append(sum(c for c, _ in parts) / sum(n for _, n in parts))
            if per_outer:
                print(f"{name:16s} inner {np.mean(per_outer):.2%}  min {min(per_outer):.2%}"
                      f"  ({len(per_outer)}/{len(groups)} outer folds)")
        return

    todo = list(runs(groups, candidates))[args.worker::args.workers]
    for name, outer, inner in todo:
        out = path_of(root, args.scene, name, outer, inner)
        held = outer if inner is None else inner
        if out.is_file():
            read_score(out, sizes[held], fingerprint)
            continue
        train = np.flatnonzero((group_of != outer) & (group_of != held))
        test = np.flatnonzero(group_of == held)
        if args.scene == "steel" and len(data["y"][train].unique()) != len(data["classes"]):
            raise ValueError(f"Missing thickness in training for outer={outer}, inner={inner}")
        result, _ = run.train_fold(
            args.scene, name, data, train, test, seed=SEED, epochs=EPOCHS,
            frontend_lr=0.0 if name in FROZEN else LEARNED_LR, device=device,
            track_test_history=False,
        )
        score = {key: result[key] for key in ("n_correct", "n")}
        if fingerprint is not None:
            score["data_fingerprint"] = fingerprint
        save(out, score)
        label = "test" if inner is None else f"inner {inner}"
        print(f"{args.scene} {name} outer {outer} {label}: {score['n_correct']}/{score['n']}", flush=True)


if __name__ == "__main__":
    main()
