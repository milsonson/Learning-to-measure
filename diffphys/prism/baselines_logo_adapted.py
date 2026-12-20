#!/usr/bin/env python3
"""Prism side-count baselines under leave-one-speed-gear-out.

The two baselines of the prism repository (raw-waveform CNN, 306 fixed features +
classical model chosen by training-only CV), unchanged in architecture,
features, optimiser and epochs. Only the evaluation protocol changes:

- hold out every recording of one speed gear (8 folds, about 48 files each);
- seeds 42, 7, 123;
- the CNN reports its last epoch (50); no epoch is chosen on the test gear.

Dependency adaptation of baselines_logo.py. The original imported the packages
`audio_physics.training` and `experiments.baselines` from the prism repository,
which were not kept. The same functions live in the flat sources shipped with
the data, copied unchanged to diffphys/prism/legacy/ (differentiable_feature_training.py
and the prism baseline_experiments.py). `fit_recording_classifier`
did not exist there as a function; it is extracted unchanged from
`run_fixed_feature_baseline` (seven candidates, five-fold CV on training files).
The leave-one-gear-out protocol below is unchanged; the random train/validation
split of the flat sources is not used.

Output: <--out>/<model>/seed_<s>/gear_<g>/result.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

PRISM = paths.prism_dir()  # 见 diffphys/paths.py：环境变量 DPF_PRISM 优先
sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))  # flat sources of the prism repository
from differentiable_feature_training import RecordingBatchSampler, WavWindowDataset, _recording_layout, scan_wav_records  # noqa: E402
from baseline_experiments import (  # noqa: E402
    BlackBoxConvNet,
    RecordingAttentionPool,
    _augment_waveforms,
    aggregate_fixed_features_by_file,
    extract_fixed_window_features,
)

OUT: Path  # set from --out in main()


def fit_recording_classifier(train, validation, classes, output, *, seed: int = 42) -> dict:
    """Classifier selection and fit of run_fixed_feature_baseline, on given file-level splits."""
    from joblib import dump
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_x, train_y, _ = train
    validation_x, validation_y, validation_ids = validation
    candidates = {
        "rbf_svm_c3": make_pipeline(StandardScaler(), SVC(C=3.0)),
        "rbf_svm_c10": make_pipeline(StandardScaler(), SVC(C=10.0)),
        "rbf_svm_c30": make_pipeline(StandardScaler(), SVC(C=30.0)),
        "extra_trees_leaf1": ExtraTreesClassifier(n_estimators=1000, min_samples_leaf=1, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=seed),
        "extra_trees_leaf2": ExtraTreesClassifier(n_estimators=1000, min_samples_leaf=2, max_features=0.5, class_weight="balanced", n_jobs=-1, random_state=seed),
        "extra_trees_leaf4": ExtraTreesClassifier(n_estimators=1000, min_samples_leaf=4, max_features=0.75, class_weight="balanced", n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=300, l2_regularization=1.0, random_state=seed)),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    cv_results = {}
    for name, estimator in candidates.items():
        scores = cross_val_score(estimator, train_x, train_y, cv=folds, scoring="accuracy", n_jobs=1)
        cv_results[name] = dict(mean=float(scores.mean()), std=float(scores.std()), folds=scores.tolist())
    selected_name = max(cv_results, key=lambda name: cv_results[name]["mean"])
    selected = candidates[selected_name]
    selected.fit(train_x, train_y)
    train_predictions = selected.predict(train_x)
    validation_predictions = selected.predict(validation_x)
    result = dict(
        kind="fixed_feature_classical_ml",
        selected_model=selected_name,
        fixed_window_feature_dim=int(train_x.shape[1] // 2),
        aggregated_feature_dim=int(train_x.shape[1]),
        train_files=int(train_x.shape[0]),
        validation_files=int(validation_x.shape[0]),
        train_accuracy=float(accuracy_score(train_y, train_predictions)),
        validation_accuracy=float(accuracy_score(validation_y, validation_predictions)),
        confusion_matrix=confusion_matrix(validation_y, validation_predictions, labels=range(len(classes))).tolist(),
        classes=list(classes),
        cv_results=cv_results,
    )
    dump(selected, output / "best_model.joblib")
    np.savez_compressed(output / "features.npz", train_x=train_x, train_y=train_y, validation_x=validation_x, validation_y=validation_y)
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "target", "prediction"))
        for sid, target, prediction in zip(validation_ids, validation_y, validation_predictions):
            writer.writerow((sid, classes[int(target)], classes[int(prediction)]))
    return result
GEARS = (80, 100, 120, 140, 160, 180, 200, 220)
NAME = re.compile(r"^(?P<shape>\d+)_(?P<pos>[a-z0-9]+)_(?P<gear>\d+)_")
DATASET_ARGS = dict(task="classification", sequence_length=32768, windows_per_file=None, window_seconds=4.0, window_hop_seconds=2.0)


def gear_of(record) -> int:
    return int(NAME.match(Path(record.sample_id).name).group("gear"))


def load_records():
    records = scan_wav_records(str(PRISM / "Recordings"), "shape")
    classes = tuple(sorted({str(r.label) for r in records}, key=float))
    return records, classes


def run_cnn(records, classes, gear: int, seed: int, epochs: int, device: str) -> dict:
    out = OUT / "black_box_cnn" / f"seed_{seed}" / f"gear_{gear}"
    out.mkdir(parents=True, exist_ok=True)
    class_to_index = {c: i for i, c in enumerate(classes)}
    train = [r for r in records if gear_of(r) != gear]
    test = [r for r in records if gear_of(r) == gear]
    train_ds = WavWindowDataset(train, class_to_index=class_to_index, **DATASET_ARGS)
    test_ds = WavWindowDataset(test, class_to_index=class_to_index, **DATASET_ARGS)
    train_loader = DataLoader(train_ds, batch_sampler=RecordingBatchSampler(train_ds, 6, True, seed), generator=torch.Generator().manual_seed(seed + 1), num_workers=0)
    test_loader = DataLoader(test_ds, batch_sampler=RecordingBatchSampler(test_ds, 6, False, seed), num_workers=0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = torch.device(device)
    model = BlackBoxConvNet(len(classes)).to(dev)
    pool = RecordingAttentionPool(model.output_embedding_dim).to(dev)
    params = list(model.parameters()) + list(pool.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-3 * 0.02)

    def evaluate():
        model.eval()
        pool.eval()
        ids, targets_all, preds = [], [], []
        with torch.inference_mode():
            for waveforms, targets, sample_ids, *_ in test_loader:
                waveforms, targets = waveforms.to(dev), targets.to(dev)
                index, rec_targets = _recording_layout(sample_ids, targets)
                window_logits, emb = model.forward_with_embedding(waveforms)
                logits = pool(window_logits, emb, index, len(rec_targets))
                order = list(dict.fromkeys(sample_ids))
                ids += order
                targets_all += rec_targets.cpu().tolist()
                preds += logits.argmax(1).cpu().tolist()
        return ids, np.array(targets_all), np.array(preds)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        pool.train()
        running, files = 0.0, 0
        for waveforms, targets, sample_ids, *_ in train_loader:
            waveforms, targets = _augment_waveforms(waveforms.to(dev)), targets.to(dev)
            index, rec_targets = _recording_layout(sample_ids, targets)
            optimizer.zero_grad(set_to_none=True)
            window_logits, emb = model.forward_with_embedding(waveforms)
            logits = pool(window_logits, emb, index, len(rec_targets))
            loss = F.cross_entropy(logits, rec_targets) + 0.5 * F.cross_entropy(window_logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            running += float(loss.detach()) * len(rec_targets)
            files += len(rec_targets)
        scheduler.step()
        ids, y, p = evaluate()
        history.append({"epoch": epoch, "train_loss": running / files, "test_accuracy": float(np.mean(y == p))})
        if epoch % 10 == 0:
            print(f"  [cnn] seed {seed} gear {gear} epoch {epoch} loss {running / files:.3f} test {np.mean(y == p):.3f}", flush=True)
    result = {
        "model": "black_box_cnn", "seed": seed, "held_out_gear": gear, "epochs": epochs,
        "n": int(len(y)), "n_correct": int(np.sum(y == p)), "test_accuracy": float(np.mean(y == p)),
        "predictions": [{"sample_id": i, "target": classes[t], "prediction": classes[q]} for i, t, q in zip(ids, y, p)],
        "history": history, "parameters": sum(x.numel() for x in params),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def fixed_features(records, classes):
    """306-d file features of the prism repository, computed once for every recording."""

    cache = OUT / "fixed_features_cache.npz"
    if cache.is_file():
        data = np.load(cache, allow_pickle=True)
        return data["x"], data["y"], list(data["ids"])
    class_to_index = {c: i for i, c in enumerate(classes)}
    dataset = WavWindowDataset(records, class_to_index=class_to_index, **DATASET_ARGS)
    loader = DataLoader(dataset, batch_size=24, shuffle=False)
    vectors, labels, ids = [], [], []
    for waveforms, targets, sample_ids, *_ in loader:
        vectors.extend(extract_fixed_window_features(row[0].numpy(), 8192.0) for row in waveforms)
        labels.extend(targets.numpy().tolist())
        ids.extend(str(s) for s in sample_ids)
    x, y, file_ids = aggregate_fixed_features_by_file(np.asarray(vectors), np.asarray(labels), ids)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, y=y, ids=np.array(file_ids))
    return x, y, list(file_ids)


def run_fixed(records, classes, gear: int, seed: int) -> dict:
    x, y, ids = fixed_features(records, classes)
    gears = np.array([int(NAME.match(Path(i).name).group("gear")) for i in ids])
    train, test = gears != gear, gears == gear
    out = OUT / "fixed_features_ml" / f"seed_{seed}" / f"gear_{gear}"
    result = fit_recording_classifier((x[train], y[train], [i for i, t in zip(ids, train) if t]), (x[test], y[test], [i for i, t in zip(ids, test) if t]), classes, out, seed=seed)
    result.update({"model": "fixed_features_ml", "seed": seed, "held_out_gear": gear, "n": int(test.sum()), "n_correct": int(round(result["validation_accuracy"] * test.sum()))})
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("cnn", "fixed"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--gears", type=int, nargs="+", default=list(GEARS))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True, help="output directory (keep separate from the archived results)")
    args = parser.parse_args()
    global OUT
    OUT = args.out
    records, classes = load_records()
    print(f"{len(records)} recordings, classes {classes}", flush=True)
    for seed in args.seeds:
        total, n = 0, 0
        for gear in args.gears:
            result = run_cnn(records, classes, gear, seed, args.epochs, args.device) if args.mode == "cnn" else run_fixed(records, classes, gear, seed)
            total += result["n_correct"]
            n += result["n"]
            print(f"[{args.mode}] seed {seed} hold out gear {gear}: {result['n_correct']}/{result['n']}", flush=True)
        print(f"[{args.mode}] seed {seed} total {total}/{n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
