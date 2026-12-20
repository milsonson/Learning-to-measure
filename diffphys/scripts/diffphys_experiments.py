#!/usr/bin/env python3
"""Differentiable physical front-end + ordinary network, thickness only.

Front-end. Every learnable number has a unit:

- band k: centre frequency f_k [Hz] and width b_k [octave], a Gaussian on
  log-frequency over the STFT power. With the "coincidence" prior f_k may
  only sit where a 0.6-3.0 mm 304 plate has its coincidence frequency, so
  f_k reads as a thickness h_k = c_air^2 / (2 pi c_bend f_k);
- band k: analysis window start t0_k [s] and length T_k [s] after the flash.

Inside the window the front-end fits log band energy against time by
weighted least squares. The slope is the energy decay rate [1/s]; the
window mean, relative to the flash frame, is the band level. Both are
closed-form, so the loss reaches f_k, b_k, t0_k, T_k through backward.

Back-end: BatchNorm + two-layer MLP.

Input is the checked clip at its own 44.1 kHz, mono, peak-normalised, the
same clips and the same splits as baselines/scripts/baseline_experiments.py.
Training draws two recording nuisances per clip (noise floor, microphone
tilt; see _nuisance) for every spectrogram model, black box included.
The test split is scored after training only; the last epoch is reported.

Models (``--models``), all with the same input:

- phys:             coincidence prior, front-end learned end to end
                    (front-end learning rate --frontend-lr, default 1e-2);
- phys_slow:        as phys, front-end learning rate 1e-3;
- phys_frozen:      as phys, front-end held at its uninformed start (rate 0);
- phys_decay:       as phys, decay rates only (no levels);
- phys_level:       as phys, levels only (no decay operator);
- phys_free:        as phys without the prior: f_k anywhere in 40 Hz-21 kHz;
- spec_cnn:         black-box 2D CNN on the same aligned spectrogram;
- wave_cnn_44k:     the baseline raw-waveform CNN, fed 44.1 kHz, unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

# 数据位置统一由 diffphys/paths.py 决定（那里有完整的目录表和环境变量说明）。
# 本文件不写死任何本机路径，换机器或打包给别人时只需要保证 <包根>/data/ 的布局。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

ROOT = paths.PACKAGE_ROOT  # 包根：<包根>/diffphys/ 与 <包根>/data/ 的父目录
sys.path.insert(0, str(paths.baselines_dir() / "scripts"))
import baseline_experiments as be  # noqa: E402

DATASETS = paths.steel_datasets()
CLASSES = ("0.5", "1.0")
SR = 44100
N_FFT = 1024
HOP = 128
PRE_FRAMES = 16
POST_FRAMES = int(round(1.5 * SR / HOP))
N_FRAMES = PRE_FRAMES + POST_FRAMES
CACHE = paths.spec_cache()  # 生成物，见 paths.py
THICKNESS = {**be.THICKNESS, "15": "1.5", "08": "0.8", "8": "0.8"}
THICKNESS_SUFFIX = re.compile(r"(?P<geom>.+?)(?P<thick>10|15|08|5|8)")

# 304 and air, as in 102design.md. Bending-wave constant sqrt(E / 12 rho (1 - nu^2)).
E_304, RHO_304, NU_304 = 1.93e11, 8000.0, 0.29
C_AIR = 343.0
C_BEND = math.sqrt(E_304 / (12 * RHO_304 * (1 - NU_304**2)))


def coincidence_hz(h_m):
    """Frequency where the bending wave of a plate of thickness h matches air."""
    return C_AIR**2 / (2 * math.pi * C_BEND * h_m)


# Bounds of each learnable quantity. "coincidence": band centres may only sit
# at the coincidence frequency of a 0.6-3.0 mm plate (4.2-21 kHz), the
# h-only channel of probable_story.md section 7. "free": anywhere 40 Hz-21 kHz.
CENTRE_BOUNDS = {"coincidence": (coincidence_hz(3.0e-3), coincidence_hz(0.6e-3)), "free": (40.0, 21000.0)}
WIDTH_BOUNDS = (1.0 / 3.0, 3.0)  # >= 1/3 octave: several modes per band on every plate
START_BOUNDS = (0.001, 0.3)
LENGTH_BOUNDS = (0.01, 1.0)
WINDOW_EDGE_S = 0.005
INIT_WINDOW_S = [0.01, 0.2]  # hand-set start and length; --init-length overrides the length


# --------------------------------------------------------------------------- data


def scan_steel(dataset: str) -> list[dict]:
    """Read steel snapshots using their declared treatment of copied WAVs."""
    historical = set(DATASETS["expanded"])
    excluded_recordings = set()
    retakes_1211 = dataset == paths.STEEL_1211_RETAKE
    replaces_210sq08 = retakes_1211 or dataset in paths.STEEL_210SQ08_RETAKES.values()
    uses_team_retake = dataset == paths.STEEL_TEAM_RETAKE or replaces_210sq08
    if uses_team_retake or dataset in (paths.STEEL_210SQ_RETAKE, paths.STEEL_08_HALF):
        excluded_recordings.update(("1206_210sq_1.5_1", "1206_210sq_1.5_2"))
    if uses_team_retake:
        excluded_recordings.update(f"1207_{shape}_0.8_{take}" for shape in ("210sq", "280x130") for take in (1, 2))
    if replaces_210sq08:
        excluded_recordings.add("1209_210sq_0.8_5")
    records = []
    hashes = {}
    for root in DATASETS[dataset]:
        if not root.is_dir():
            raise FileNotFoundError(root)
        if root in historical:
            rows, unparsed = be.scan_clips((root,))
        else:
            rows, unparsed = [], []
            for wav in sorted(root.rglob("*.wav")):
                clip = be.CLIP_NAME.fullmatch(wav.stem)
                thick = THICKNESS_SUFFIX.fullmatch(clip["body"]) if clip else None
                shape = be.canonicalize_shape(thick["geom"]) if thick else None
                if not shape:
                    unparsed.append(wav)
                    continue
                label = THICKNESS[thick["thick"]]
                recording = f"{clip['date']}_{shape}_{label}_{clip['batch']}"
                if recording in excluded_recordings:
                    continue
                content = hashlib.sha256(wav.read_bytes()).hexdigest()
                previous = hashes.get(content)
                if previous is not None and previous != recording:
                    raise ValueError(f"Identical WAVs in different recordings: {previous} / {wav}")
                if previous is not None and dataset != paths.STEEL_1206_ALL:
                    continue
                hashes[content] = recording
                rows.append({"path": wav, "sample_id": wav.stem, "label": label,
                             "shape": shape, "batch": clip["batch"], "recording": recording,
                             "sha256": content})
        if unparsed:
            raise ValueError(f"Unparsed steel WAVs in {root}: {unparsed[:8]}")
        if not rows:
            raise ValueError(f"No steel WAVs in {root}")
        if retakes_1211:
            if root == paths.steel_1211_retake_clips():
                groups = {(r["shape"], r["label"]) for r in rows}
                if groups != paths.STEEL_1211_REPLACEMENTS:
                    raise ValueError(f"Unexpected 1211 replacement groups: {groups}")
            else:
                rows = [r for r in rows if (r["shape"], r["label"]) not in paths.STEEL_1211_REPLACEMENTS]
        records.extend(rows)
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError(f"Duplicate sample IDs in {dataset}")
    manifests = {}
    orders = []
    for root in DATASETS[dataset]:
        manifest_path = Path(root) / "extended_manifest.json"
        if manifest_path.is_file():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            for clip in payload.get("clips", []):
                manifests[clip["sample_id"]] = clip
            if "order" in payload:
                orders.append(payload["order"])
    for record in records:
        clip = manifests.get(record["sample_id"])
        if clip is not None:
            record["onset_frame"] = int(clip["onset_frame"])
            record["norm_peak"] = float(clip["norm_peak"])
    for order in orders:
        position = {sid: index for index, sid in enumerate(order)}
        if len(position) == len(records) and all(record["sample_id"] in position for record in records):
            records.sort(key=lambda record: position[record["sample_id"]])
    return records


def steel_classes(records: list[dict]) -> tuple[str, ...]:
    return tuple(sorted({r["label"] for r in records}, key=float))


def steel_fingerprint(records: list[dict]) -> str:
    rows = []
    for record in records:
        stat = record["path"].stat()
        rows.append((record["sample_id"], record["label"], record["shape"],
                     stat.st_size, stat.st_mtime_ns, record.get("sha256")))
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def steel_preprocess_fingerprint(records: list[dict]) -> str | None:
    """Fingerprint of the locked alignment frame and peak amplitude, if the snapshot declares them.

    Right-extended snapshots keep the original clip's flash frame and amplitude
    reference so the shorter window's spectrogram is unchanged; this hash makes
    that preprocessing part of the cache and result identity.
    """
    if not records or not all("onset_frame" in r and "norm_peak" in r for r in records):
        return None
    rows = sorted((r["sample_id"], int(r["onset_frame"]), float(r["norm_peak"])) for r in records)
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def load_spectrograms(device: torch.device, dataset: str = "expanded",
                      records: list[dict] | None = None) -> dict:
    """Aligned power spectrograms of every clip, cached once.

    Frame PRE_FRAMES is the frame with the most broadband energy (the
    flash). Frames past the clip end are zero and masked out.
    """

    preprocess = None
    if dataset in ("0927", "expanded"):
        if CACHE.is_file():
            return torch.load(CACHE, map_location="cpu", weights_only=True)
        cache_file = CACHE
        records = records if records is not None and dataset == "expanded" else scan_steel("expanded")
        fingerprint = None
    else:
        cache_file = paths.spec_cache(dataset)
        records = records if records is not None else scan_steel(dataset)
        fingerprint = steel_fingerprint(records)
        preprocess = steel_preprocess_fingerprint(records)
        if cache_file.is_file():
            cached = torch.load(cache_file, map_location="cpu", weights_only=True)
            if cached.get("fingerprint") == fingerprint and cached.get("preprocess_fingerprint") == preprocess:
                return cached
    window = torch.hann_window(N_FFT, device=device)
    specs = torch.zeros(len(records), N_FRAMES, N_FFT // 2 + 1, dtype=torch.float16)
    mask = torch.zeros(len(records), N_FRAMES, dtype=torch.bool)
    for index, record in enumerate(records):
        audio, sample_rate = sf.read(str(record["path"]), always_2d=True)
        assert sample_rate == SR
        mono = torch.tensor(audio.mean(axis=1), dtype=torch.float32, device=device)
        peak = record.get("norm_peak")
        mono = mono / (float(peak) if peak else mono.abs().max())
        power = torch.stft(mono, N_FFT, HOP, window=window, return_complex=True).abs().square().T
        onset = int(record["onset_frame"]) if "onset_frame" in record else int(power.sum(1).argmax())
        lo = max(0, onset - PRE_FRAMES)
        hi = min(power.shape[0], onset + POST_FRAMES)
        dst = PRE_FRAMES - (onset - lo)
        specs[index, dst : dst + hi - lo] = power[lo:hi].cpu().half()
        mask[index, dst : dst + hi - lo] = True
    payload = {"sample_ids": [r["sample_id"] for r in records], "spec": specs, "mask": mask}
    if fingerprint is not None:
        payload["fingerprint"] = fingerprint
    if preprocess is not None:
        payload["preprocess_fingerprint"] = preprocess
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_file.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(cache_file)
    finally:
        temporary.unlink(missing_ok=True)
    return payload


# --------------------------------------------------------------------------- models


def _bounded(log_value: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    return torch.exp(log_value).clamp(*bounds)


class PhysicalFrontEnd(nn.Module):
    """Learnable bands and windows -> band decay rate [1/s] and level.

    Parameters are stored as logs of the physical quantity, so a step means
    the same relative change at every scale. Uninformed start: the K bands
    tile the allowed range in equal log steps (K = 1 is one band over all of
    it), and every band is fitted 10-210 ms after the flash.
    """

    def __init__(self, n_bands: int, prior: str) -> None:
        super().__init__()
        freqs = torch.fft.rfftfreq(N_FFT, 1.0 / SR).clamp_min(20.0)
        self.register_buffer("log2f", torch.log2(freqs))
        self.register_buffer("t", (torch.arange(N_FRAMES) - PRE_FRAMES) * HOP / SR)
        self.centre_bounds = CENTRE_BOUNDS[prior]
        lo, hi = self.centre_bounds
        step = math.log2(hi / lo) / n_bands
        centres = lo * 2.0 ** (step * (np.arange(n_bands) + 0.5))
        self.log_centre = nn.Parameter(torch.log(torch.tensor(centres, dtype=torch.float32)))
        self.log_width = nn.Parameter(torch.full((n_bands,), math.log(min(step, WIDTH_BOUNDS[1]))))
        self.log_start = nn.Parameter(torch.full((n_bands,), math.log(INIT_WINDOW_S[0])))
        self.log_length = nn.Parameter(torch.full((n_bands,), math.log(INIT_WINDOW_S[1])))

    def physical(self) -> dict:
        centre = _bounded(self.log_centre, self.centre_bounds)
        return {
            "centre_hz": centre,
            "coincidence_thickness_mm": 1e3 * C_AIR**2 / (2 * math.pi * C_BEND * centre),
            "width_oct": _bounded(self.log_width, WIDTH_BOUNDS),
            "start_s": _bounded(self.log_start, START_BOUNDS),
            "length_s": _bounded(self.log_length, LENGTH_BOUNDS),
        }

    def forward(self, spec: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.physical()
        sigma = p["width_oct"] / 2.3548
        weights = torch.exp(-0.5 * ((self.log2f[None, :] - torch.log2(p["centre_hz"])[:, None]) / sigma[:, None]) ** 2)
        weights = weights / weights.sum(1, keepdim=True)
        log_energy = torch.log(torch.einsum("btf,kf->bkt", spec, weights) + 1e-10)
        reference = torch.log(spec[:, PRE_FRAMES, :].sum(-1) + 1e-10)

        t = self.t
        start = p["start_s"][:, None]
        end = start + p["length_s"][:, None]
        window = torch.sigmoid((t - start) / WINDOW_EDGE_S) * torch.sigmoid((end - t) / WINDOW_EDGE_S)
        v = window[None] * mask[:, None, :]
        total = v.sum(-1).clamp_min(1e-6)
        t_mean = (v * t).sum(-1) / total
        y_mean = (v * log_energy).sum(-1) / total
        dt = t - t_mean[..., None]
        decay = (v * dt * (log_energy - y_mean[..., None])).sum(-1) / (v * dt.square()).sum(-1).clamp_min(1e-8)
        level = y_mean - reference[:, None]
        return decay, level


class PhysNet(nn.Module):
    def __init__(self, n_bands: int, prior: str, use_decay: bool = True, use_level: bool = True,
                 n_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.frontend = PhysicalFrontEnd(n_bands, prior)
        self.use_decay, self.use_level = use_decay, use_level
        n_features = n_bands * (int(use_decay) + int(use_level))
        self.norm = nn.BatchNorm1d(n_features, affine=False)
        self.head = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def features(self, spec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        decay, level = self.frontend(spec, mask)
        parts = ([decay] if self.use_decay else []) + ([level] if self.use_level else [])
        return torch.cat(parts, 1)

    def forward(self, spec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.features(spec, mask)))


class SpecCNN(nn.Module):
    """Black box on the same aligned spectrogram the front-end sees."""

    def __init__(self, n_classes: int = len(CLASSES)) -> None:
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU())

        self.input_norm = nn.BatchNorm2d(1)
        self.body = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96), block(96, 128))
        self.head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, spec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(torch.log(spec + 1e-10)[:, None]) * mask[:, None, :, None]
        x = self.body(x).flatten(2)
        return self.head(torch.cat([x.mean(-1), x.std(-1)], 1))


def build_model(name: str, n_bands: int, n_classes: int = len(CLASSES)) -> nn.Module:
    """phys[_free][_decay|_level][_frozen]; see the module docstring."""

    if name == "spec_cnn":
        return SpecCNN(n_classes)
    tags = set(name.split("_")[1:])
    prior = "free" if "free" in tags else "coincidence"
    model = PhysNet(n_bands, prior, use_decay="level" not in tags, use_level="decay" not in tags,
                    n_classes=n_classes)
    if "frozen" in tags:
        model.frontend.requires_grad_(False)
    return model


# --------------------------------------------------------------------------- training


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


NOISE_FLOOR_DB = (25.0, 70.0)
TILT_DB_PER_OCTAVE = 3.0


def _noise_shape(spec: torch.Tensor, mask: torch.Tensor, train_idx: np.ndarray) -> torch.Tensor:
    """Mean pre-flash spectrum of the training clips, summing to one.

    Frames 0..PRE_FRAMES-8 end a full STFT window before the flash frame.
    """

    quiet = spec[train_idx, : PRE_FRAMES - 7].float()
    valid = mask[train_idx, : PRE_FRAMES - 7].float()[..., None]
    shape = (quiet * valid).sum((0, 1)) / valid.sum()
    return (shape / shape.sum()).cpu()


def _nuisance(spec: torch.Tensor, noise_shape: torch.Tensor, log2f_tilt: torch.Tensor) -> torch.Tensor:
    """Training-only draw of the two recording nuisances.

    - noise floor: stationary noise 25-70 dB below the flash frame, the
      spread of session SNRs seen in the high bands;
    - microphone tilt: +-3 dB per octave around 10 kHz (distance, angle).
    Neither changes the plate, so neither may change the thickness.
    """

    batch = spec.shape[0]
    flash = spec[:, PRE_FRAMES].sum(-1)
    floor_db = torch.empty(batch, device=spec.device).uniform_(*NOISE_FLOOR_DB)
    floor = (flash * 10 ** (-floor_db / 10))[:, None, None] * noise_shape
    tilt = torch.empty(batch, device=spec.device).uniform_(-TILT_DB_PER_OCTAVE, TILT_DB_PER_OCTAVE)
    gain = 10 ** (tilt[:, None, None] * log2f_tilt / 10)
    return (spec + floor) * gain


def _frontend_snapshot(model: nn.Module) -> dict | None:
    if not isinstance(model, PhysNet):
        return None
    return {key: value.detach().cpu().tolist() for key, value in model.frontend.physical().items()}


def shape_accuracy(shapes, targets, predictions, classes):
    if tuple(classes) == CLASSES:
        return be._shape_accuracy(shapes, targets, predictions, classes)
    shapes = np.asarray(shapes)
    report = {}
    for shape in sorted(set(shapes)):
        chosen = shapes == shape
        n, correct = int(chosen.sum()), int(((targets == predictions) & chosen).sum())
        report[str(shape)] = {"n": n, "n_correct": correct, "accuracy": correct / n}
    return report


def train_and_score(
    model_name: str,
    data: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    out_dir: Path,
    *,
    seed: int,
    epochs: int,
    n_bands: int,
    frontend_lr: float,
    device: torch.device,
) -> dict:
    _seed_everything(seed)
    classes = data.get("classes", CLASSES)
    model = build_model(model_name, n_bands, len(classes)).to(device)
    if "slow" in model_name.split("_"):
        frontend_lr = 1e-3
    frontend_init = _frontend_snapshot(model)
    frontend_params = [p for n, p in model.named_parameters() if n.startswith("frontend.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("frontend.")]
    groups = [{"params": other_params, "lr": 3e-3}]
    if frontend_params:
        groups.append({"params": frontend_params, "lr": frontend_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], total_steps=epochs * math.ceil(len(train_idx) / 32), pct_start=0.15
    )
    spec, mask, labels = data["spec"], data["mask"], data["labels"]
    generator = torch.Generator().manual_seed(seed)
    noise_shape = _noise_shape(spec, mask, train_idx).to(device)
    log2f_tilt = (torch.log2(torch.fft.rfftfreq(N_FFT, 1.0 / SR).clamp_min(20.0)) - math.log2(1e4)).to(device)

    def batches(indices: np.ndarray, shuffle: bool):
        order = torch.as_tensor(indices)
        if shuffle:
            order = order[torch.randperm(len(order), generator=generator)]
        for start in range(0, len(order), 32):
            chosen = order[start : start + 32]
            if shuffle and len(chosen) == 1:
                continue
            yield spec[chosen].to(device).float(), mask[chosen].to(device).float(), labels[chosen].to(device)

    @torch.no_grad()
    def evaluate(indices: np.ndarray) -> np.ndarray:
        model.eval()
        return np.concatenate([model(s, m).argmax(1).cpu().numpy() for s, m, _ in batches(indices, False)])

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for s, m, y in batches(train_idx, True):
            loss = F.cross_entropy(model(_nuisance(s, noise_shape, log2f_tilt), m), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += float(loss.detach()) * len(y)
            seen += len(y)
        pred = evaluate(test_idx)
        accuracy = float(np.mean(pred == labels[test_idx].numpy()))
        history.append({"epoch": epoch, "train_loss": running / seen, "test_accuracy": accuracy, "frontend": _frontend_snapshot(model)})
        if epoch % 10 == 0 or epoch == epochs:
            print(f"  [{model_name}] epoch {epoch} train_loss {running / seen:.4f} test_acc {accuracy:.4f}", flush=True)

    y_true = labels[test_idx].numpy()
    y_pred = evaluate(test_idx)
    train_pred = evaluate(train_idx)
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for a, b in zip(y_true, y_pred):
        confusion[a, b] += 1
    shapes = [data["shapes"][i] for i in test_idx]
    result = {
        "model": model_name,
        "train_clips": int(len(train_idx)),
        "test_clips": int(len(test_idx)),
        "final_epoch": epochs,
        "train_accuracy": float(np.mean(train_pred == labels[train_idx].numpy())),
        "test_accuracy": float(np.mean(y_pred == y_true)),
        "n_correct": int(np.sum(y_pred == y_true)),
        "confusion_matrix": confusion.tolist(),
        "test_by_shape": shape_accuracy(shapes, y_true, y_pred, classes),
        "classes": classes,
        "frontend_lr": frontend_lr if frontend_params else None,
        "frontend_init": frontend_init,
        "frontend_learned": _frontend_snapshot(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
    }
    if "ids" in data:
        result["predictions"] = [{"id": data["ids"][i], "target": classes[t], "prediction": classes[p]}
                                 for i, t, p in zip(test_idx, y_true, y_pred)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "model.pt")
    if isinstance(model, PhysNet):
        model.eval()
        with torch.no_grad():
            feats = torch.cat([model.features(s, m).cpu() for s, m, _ in batches(np.arange(len(labels)), False)])
        np.savez(out_dir / "features.npz", features=feats.numpy(), labels=labels.numpy(), shapes=np.array(data["shapes"]))
    return result


def run_wave_cnn_44k(records: list, train_idx: np.ndarray, test_idx: np.ndarray, out_dir: Path, seed: int, epochs: int, device: str) -> dict:
    """The baseline CNN unchanged, except clips stay at 44.1 kHz."""

    be.SAMPLE_RATE_HZ = SR
    _seed_everything(seed)
    result = be.run_black_box_baseline(
        [records[i] for i in train_idx],
        [records[i] for i in test_idx],
        steel_classes(records),
        out_dir,
        epochs=epochs,
        learning_rate=1e-3,
        device=device,
        seed=seed,
    )
    return {
        "model": "wave_cnn_44k",
        "test_accuracy": result["validation_accuracy"],
        "n_correct": result["n_correct"],
        "test_clips": result["validation_clips"],
        "test_by_shape": result["validation_by_shape"],
        "confusion_matrix": result["confusion_matrix"],
    }


# --------------------------------------------------------------------------- protocols


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--protocol", choices=("random", "group"), required=True)
    parser.add_argument("--models", nargs="+", default=["phys", "phys_slow", "phys_frozen", "phys_decay", "phys_level", "phys_free", "spec_cnn"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--frontend-lr", type=float, default=1e-2)
    parser.add_argument("--init-length", type=float, default=INIT_WINDOW_S[1])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    INIT_WINDOW_S[1] = args.init_length

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = scan_steel(args.dataset)
    classes = steel_classes(records)
    cache = load_spectrograms(device, args.dataset, records)
    position = {sample_id: i for i, sample_id in enumerate(cache["sample_ids"])}
    rows = torch.tensor([position[r["sample_id"]] for r in records])
    data = {
        "spec": cache["spec"][rows],
        "mask": cache["mask"][rows],
        "labels": torch.tensor([classes.index(r["label"]) for r in records]),
        "shapes": [r["shape"] for r in records],
        "ids": [r["sample_id"] for r in records],
        "classes": classes,
    }
    if device.type == "cuda":
        data["spec"] = data["spec"].to(device)
        data["mask"] = data["mask"].to(device)
    out_root = Path(args.out or ROOT / "diffphys" / f"results_{args.dataset}")
    index_of = {r["sample_id"]: i for i, r in enumerate(records)}

    if args.protocol == "random":
        folds = []
        for seed in args.seeds:
            train, test = be.split_records(records, 0.2, seed)
            folds.append((f"seed_{seed}", seed, np.array([index_of[r["sample_id"]] for r in train]), np.array([index_of[r["sample_id"]] for r in test])))
        root = out_root / "random"
    else:
        shapes = [s for s in be.SHAPE_ORDER if s in set(data["shapes"])]
        folds = []
        for seed in args.seeds:
            for shape in shapes:
                test = np.array([i for i, s in enumerate(data["shapes"]) if s == shape])
                train = np.array([i for i, s in enumerate(data["shapes"]) if s != shape])
                folds.append((f"seed_{seed}/{shape}", seed, train, test))
        root = out_root / "leave_one_shape"

    for model_name in args.models:
        summary = []
        for fold_name, seed, train, test in folds:
            print(f"== {args.dataset} {args.protocol} {model_name} {fold_name} train={len(train)} test={len(test)}", flush=True)
            out_dir = root / model_name / fold_name
            if model_name == "wave_cnn_44k":
                result = run_wave_cnn_44k(records, train, test, out_dir, seed, args.epochs, device.type)
            else:
                result = train_and_score(model_name, data, train, test, out_dir, seed=seed, epochs=args.epochs, n_bands=args.bands, frontend_lr=args.frontend_lr, device=device)
            summary.append({"fold": fold_name, "n_correct": result["n_correct"], "n": result["test_clips"], "test_by_shape": result["test_by_shape"]})
            print(f"   -> {result['n_correct']}/{result['test_clips']}", flush=True)
        total = sum(f["n_correct"] for f in summary)
        n = sum(f["n"] for f in summary)
        (root / model_name).mkdir(parents=True, exist_ok=True)
        (root / model_name / "summary.json").write_text(
            json.dumps({"dataset": args.dataset, "protocol": args.protocol, "model": model_name, "epochs": args.epochs, "bands": args.bands, "folds": summary, "n_correct": total, "n": n}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        per_seed = {}
        for f in summary:
            key = f["fold"].split("/")[0]
            per_seed[key] = per_seed.get(key, 0) + f["n_correct"]
        print(f"[{model_name}] {args.dataset} {args.protocol}: {total}/{n}  per seed " + "  ".join(f"{k}={v}" for k, v in per_seed.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
