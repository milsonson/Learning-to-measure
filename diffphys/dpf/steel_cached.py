"""Load the archived steel data and apply the original training augmentations.

The spectrogram cache has no labels. Historical held-out fold files supply the
true label and board shape for each cached sample ID.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("0.5", "1.0")
SR = 44100
N_FFT = 1024
HOP = 128
PRE_FRAMES = 16
N_FRAMES = PRE_FRAMES + int(round(1.5 * SR / HOP))
NOISE_FLOOR_DB = (25.0, 70.0)
TILT_DB_PER_OCTAVE = 3.0


def _manifest(dataset: str) -> tuple[dict[str, tuple[str, str]], list[str], dict[str, list[str]]]:
    model_dir = ROOT / "dpf" / "results" / f"steel_{dataset}" / "dpf"
    with (model_dir / "summary.json").open(encoding="utf-8") as stream:
        summary = json.load(stream)
    folds = [fold for fold in summary["folds"] if fold["seed"] == 42]
    groups = [fold["group"] for fold in folds]
    if not groups or len(set(groups)) != len(groups):
        raise ValueError(f"Missing or repeated seed-42 folds in {model_dir}")

    manifest = {}
    ids_by_group = {}
    for fold in folds:
        group = fold["group"]
        path = model_dir / "seed_42" / group / "result.json"
        with path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        rows = result["predictions"]
        if len(rows) != fold["n"] or len(rows) != result["n"]:
            raise ValueError(f"Unexpected sample count in {path}")
        ids_by_group[group] = []
        for row in rows:
            sample_id, label = row["id"], row["target"]
            if sample_id in manifest:
                raise ValueError(f"Repeated steel sample ID {sample_id} in {path}")
            if label not in CLASSES:
                raise ValueError(f"Unexpected steel label {label} in {path}")
            manifest[sample_id] = (label, group)
            ids_by_group[group].append(sample_id)
    return manifest, groups, ids_by_group


def steel_data(dataset: str, device: torch.device | str) -> tuple[dict, list[str]]:
    """Return the cached data in the format expected by `run.steel_data`."""
    if dataset not in ("0927", "expanded"):
        raise ValueError(f"Unknown steel dataset: {dataset}")

    manifest, groups, ids_by_group = _manifest(dataset)
    cache = torch.load(ROOT / "cache" / "spec_44k.pt", map_location="cpu", weights_only=True, mmap=True)
    ids = cache["sample_ids"]
    id_set = set(ids)
    if len(id_set) != len(ids) or manifest.keys() - id_set:
        raise ValueError("Steel cache has repeated IDs or lacks archived fold IDs")
    if dataset == "expanded" and id_set != manifest.keys():
        raise ValueError("Some expanded steel cache IDs have no archived label")

    spec, mask = cache["spec"], cache["mask"]
    if spec.shape != (len(ids), N_FRAMES, N_FFT // 2 + 1) or mask.shape != (len(ids), N_FRAMES):
        raise ValueError("Steel cache shape does not match the archived STFT geometry")

    cached_by_group = {group: [] for group in groups}
    for sample_id in ids:
        if sample_id in manifest:
            cached_by_group[manifest[sample_id][1]].append(sample_id)
    if cached_by_group != ids_by_group:
        raise ValueError("Steel cache row order disagrees with the archived fold results")

    if dataset == "0927":
        indices = [index for index, sample_id in enumerate(ids) if sample_id in manifest]
        spec, mask = spec[indices], mask[indices]
        ids = [ids[index] for index in indices]
    return {
        "x": spec.to(device),
        "mask": mask.to(device),
        "y": torch.tensor([CLASSES.index(manifest[sample_id][0]) for sample_id in ids]),
        "group": [manifest[sample_id][1] for sample_id in ids],
        "ids": ids,
        "classes": CLASSES,
        "geometry": {"n_fft": N_FFT, "sr": SR, "hop": HOP, "n_frames": N_FRAMES, "pre_frames": PRE_FRAMES},
    }, groups


def _noise_shape(spec: torch.Tensor, mask: torch.Tensor, train_idx: np.ndarray) -> torch.Tensor:
    """Mean pre-flash spectrum of the training clips, summing to one."""
    quiet = spec[train_idx, : PRE_FRAMES - 7].float()
    valid = mask[train_idx, : PRE_FRAMES - 7].float()[..., None]
    shape = (quiet * valid).sum((0, 1)) / valid.sum()
    return (shape / shape.sum()).cpu()


def log2f_tilt(device: torch.device | str) -> torch.Tensor:
    """Octave offset from the original augmentation's 10 kHz pivot."""
    return (torch.log2(torch.fft.rfftfreq(N_FFT, 1.0 / SR).clamp_min(20.0)) - math.log2(1e4)).to(device)


def draw_nuisance(batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw the noise floor and microphone tilt in training order."""
    floor_db = torch.empty(batch, device=device).uniform_(*NOISE_FLOOR_DB)
    tilt = torch.empty(batch, device=device).uniform_(-TILT_DB_PER_OCTAVE, TILT_DB_PER_OCTAVE)
    return floor_db, tilt


def _nuisance(spec: torch.Tensor, noise_shape: torch.Tensor, log2f_tilt: torch.Tensor) -> torch.Tensor:
    flash = spec[:, PRE_FRAMES].sum(-1)
    floor_db, tilt = draw_nuisance(len(spec), spec.device)
    floor = (flash * 10 ** (-floor_db / 10))[:, None, None] * noise_shape
    gain = 10 ** (tilt[:, None, None] * log2f_tilt / 10)
    return (spec + floor) * gain
