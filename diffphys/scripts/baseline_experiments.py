#!/usr/bin/env python3
"""Thickness baselines on the checked flash clips.

Two protocols:

- black-box CNN on the raw waveform
- fixed, label-free features plus a classical model chosen by train-only CV

The label is thickness only (0.5 mm vs 1.0 mm). Shape, side length, date and
recording batch are not labels and are not model inputs. Each checked clip
is already one flash, so the whole clip is one sample. Clips are resampled
to 16 kHz, peak-normalized, and are not cut into windows.

Default inputs are the four clip folders (recording_clips and
recordings_clips_1018/1020/1021). pretest_out is not read. Default output is
baselines/results_expanded, so the finished 0927 run in baselines/results
stays put.

Two evaluation protocols:

- random: pool every clip and split by thickness. Same-take flashes can sit
  on both sides. Three seeds are saved separately.
- group: leave one plate shape out. The held-out shape is scored once.

The test split is scored after training. It is not used to choose the epoch
or which classical model is kept. Classical candidates are still all scored
afterwards so their test accuracies can be drawn together.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy import signal as scipy_signal
from scipy.stats import kurtosis, skew
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
CLIP_ROOTS = (
    ROOT / "recording_clips",
    ROOT / "recordings_clips_1018",
    ROOT / "recordings_clips_1020",
    ROOT / "recordings_clips_1021",
)
# Date, then geometry+thickness, then batch, then one flash clip.
# Geometry spelling is not uniform (210-140rec, 210_140rec, 210_140_rec).
CLIP_NAME = re.compile(
    r"^(?P<date>\d{4})_(?P<body>.+)_(?P<batch>\d+)_e(?P<index>\d+)_(?P<flash>[0-9.]+)s$"
)
THICK_SUFFIX = re.compile(r"^(?P<geom>.+?)(?P<thick>10|5)$")

SAMPLE_RATE_HZ = 16000
THICKNESS = {"5": "0.5", "10": "1.0"}
SHAPE_ORDER = (
    "100sq",
    "150sq",
    "150x100",
    "210sq",
    "210x140",
    "280x130",
    "180x120",
    "200x80",
    "110x70",
)
SHAPE_LABEL = {
    "100sq": "100 方",
    "150sq": "150 方",
    "150x100": "150×100 矩形",
    "210sq": "210 方",
    "210x140": "210×140 矩形",
    "280x130": "280×130 矩形",
    "180x120": "180×120 矩形",
    "200x80": "200×80 矩形",
    "110x70": "110×70 矩形",
}
BANDS = ((40, 150), (150, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 8000))
MODEL_LABEL = {
    "rbf_svm_c3": "RBF-SVM C=3",
    "rbf_svm_c10": "RBF-SVM C=10",
    "rbf_svm_c30": "RBF-SVM C=30",
    "extra_trees_leaf1": "ExtraTrees 叶=1",
    "extra_trees_leaf2": "ExtraTrees 叶=2",
    "extra_trees_leaf4": "ExtraTrees 叶=4",
    "hist_gradient_boosting": "直方图提升树",
}


def feature_labels() -> List[str]:
    """Names in the same order as extract_fixed_clip_features."""

    def moments(prefix: str) -> List[str]:
        return [
            f"{prefix}均值",
            f"{prefix}标准差",
            f"{prefix}RMS",
            f"{prefix}平均绝对值",
            f"{prefix}峰值",
            f"{prefix}峰均比",
            f"{prefix}偏度",
            f"{prefix}峰度",
        ]

    labels = moments("波形") + moments("包络") + moments("包络差分")
    labels += ["过零率", "−25 dB 衰减时间"]
    labels += [f"{low}–{high} Hz 能量" for low, high in BANDS]
    labels += ["频谱质心", "频谱带宽", "频谱平坦度", "频谱熵", "85% 滚降频率"]
    for rank in range(1, 7):
        labels += [f"峰{rank}频率", f"峰{rank}幅度"]
    return labels


class SqueezeExcite1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.gate(values)


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(values))


class ResidualAudioBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.blur = nn.AvgPool1d(stride, stride) if stride > 1 else nn.Identity()
        self.value = nn.Sequential(
            DepthwiseSeparableConv1d(in_channels, out_channels, 9),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            DepthwiseSeparableConv1d(out_channels, out_channels, 7),
            nn.BatchNorm1d(out_channels),
            SqueezeExcite1d(out_channels),
        )
        self.skip = (
            nn.Conv1d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.blur(values)
        return F.gelu(self.value(values) + self.skip(values))


class BlackBoxConvNet(nn.Module):
    """Multi-scale anti-aliased raw-waveform network with stats pooling."""

    def __init__(self, out_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        if out_dim <= 1:
            raise ValueError("out_dim must exceed one")
        branches = []
        for kernel in (31, 63, 127):
            branches.append(
                nn.Sequential(
                    nn.Conv1d(1, 8, kernel, stride=16, padding=kernel // 2, bias=False),
                    nn.BatchNorm1d(8),
                    nn.GELU(),
                )
            )
        self.stem_branches = nn.ModuleList(branches)
        self.encoder = nn.Sequential(
            ResidualAudioBlock(24, 48, 2),
            ResidualAudioBlock(48, 72, 2),
            ResidualAudioBlock(72, 96, 2),
            ResidualAudioBlock(96, 128, 2),
            ResidualAudioBlock(128, 128, 1),
        )
        self.embedding_dim = 256
        self.output_embedding_dim = 192
        self.projector = nn.Sequential(
            nn.LayerNorm(self.embedding_dim),
            nn.Linear(self.embedding_dim, self.output_embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(self.output_embedding_dim, out_dim)

    @staticmethod
    def _encoded_length(length: int) -> int:
        """Time steps left after the stem and four stride-2 pools."""
        length = (int(length) - 1) // 16 + 1
        for _ in range(4):
            length = (length - 2) // 2 + 1
        return max(1, length)

    def forward(self, waveforms: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if waveforms.ndim != 3 or waveforms.shape[1] != 1:
            raise ValueError("waveforms must be shaped [batch, 1, time]")
        encoded = torch.cat([branch(waveforms) for branch in self.stem_branches], dim=1)
        encoded = self.encoder(encoded)
        time_steps = encoded.shape[-1]
        valid = torch.zeros(encoded.shape[0], time_steps, device=encoded.device, dtype=encoded.dtype)
        for index, length in enumerate(lengths.tolist()):
            valid[index, : min(time_steps, self._encoded_length(int(length)))] = 1.0
        denom = valid.sum(dim=-1).clamp_min(1.0).unsqueeze(1)
        mask = valid.unsqueeze(1)
        mean = (encoded * mask).sum(dim=-1) / denom
        centered = (encoded - mean.unsqueeze(-1)) * mask
        std = torch.sqrt((centered.square().sum(dim=-1) / denom).clamp_min(0.0))
        embedding = self.projector(torch.cat((mean, std), dim=1))
        return self.classifier(embedding)


def _safe_stats(values: np.ndarray) -> List[float]:
    values = np.asarray(values, dtype=np.float64)
    rms = math.sqrt(float(np.mean(values**2)) + 1e-12)
    absolute = np.abs(values)
    return [
        float(np.mean(values)),
        float(np.std(values)),
        rms,
        float(np.mean(absolute)),
        float(np.max(absolute)),
        float(np.max(absolute) / (rms + 1e-12)),
        float(np.nan_to_num(skew(values), nan=0.0)),
        float(np.nan_to_num(kurtosis(values), nan=0.0)),
    ]


def _band_average(frequencies: np.ndarray, power: np.ndarray, low: float, high: float) -> float:
    selected = (frequencies >= low) & (frequencies < high)
    return float(np.mean(power[selected])) if np.any(selected) else 0.0


def extract_fixed_clip_features(waveform: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """Label-free features of one flash clip.

    Same families as the reference baseline (moments, band energy, spectral
    shape, peak list). The reference's 3 kHz carrier and rotation-harmonic
    scores are for a spinning prism, so they are not used here. Bands cover
    the audible bending range of these plates.
    """

    values = np.asarray(waveform, dtype=np.float64).reshape(-1)
    values = values - np.mean(values)
    if values.size < 32:
        values = np.pad(values, (0, 32 - values.size))
    length = values.size
    hann = np.hanning(length)
    frequencies = np.fft.rfftfreq(length, d=1.0 / sample_rate_hz)
    spectrum = np.fft.rfft(values * hann)
    power = np.abs(spectrum) ** 2 + 1e-12

    envelope = np.abs(scipy_signal.hilbert(values))
    transient = np.diff(envelope, prepend=envelope[0])

    feature_values: List[float] = []
    for series in (values, envelope, transient):
        feature_values.extend(_safe_stats(series))
    feature_values.append(float(np.mean(np.diff(values > 0) != 0)))

    peak = int(np.argmax(envelope))
    thr = 0.0562 * float(envelope[peak])  # -25 dB
    after = np.where(envelope[peak:] < thr)[0]
    decay_s = float(after[0] / sample_rate_hz) if after.size else float((length - peak) / sample_rate_hz)
    feature_values.append(decay_s)

    total_power = float(np.sum(power)) + 1e-12
    for low, high in ((40, 150), (150, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 8000)):
        selected = (frequencies >= low) & (frequencies < high)
        feature_values.append(float(np.sum(power[selected]) / total_power) if np.any(selected) else 0.0)

    usable = frequencies >= 40.0
    freq = frequencies[usable]
    band_power = power[usable]
    normalized = band_power / (float(np.sum(band_power)) + 1e-12)
    centroid = float(np.sum(normalized * freq))
    bandwidth = math.sqrt(float(np.sum(normalized * (freq - centroid) ** 2)) + 1e-12)
    flatness = float(np.exp(np.mean(np.log(band_power))) / (np.mean(band_power) + 1e-12))
    entropy = float(-np.sum(normalized * np.log(normalized + 1e-12)))
    cdf = np.cumsum(normalized)
    rolloff = float(freq[min(int(np.searchsorted(cdf, 0.85)), freq.size - 1)])
    feature_values.extend([centroid, bandwidth, flatness, entropy, rolloff])

    log_power = np.log1p(band_power / (float(np.mean(band_power)) + 1e-12))
    peak_indices, _ = scipy_signal.find_peaks(log_power, distance=3)
    ranked = sorted(peak_indices, key=lambda index: log_power[index], reverse=True)[:6]
    for rank in range(6):
        if rank < len(ranked):
            index = ranked[rank]
            feature_values.extend([float(freq[index]), float(log_power[index])])
        else:
            feature_values.extend([0.0, 0.0])

    return np.nan_to_num(
        np.asarray(feature_values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )


def _augment_waveforms(waveforms: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Gain, a small shift, and noise on the real samples only."""
    augmented = waveforms.clone()
    batch = augmented.shape[0]
    gains = torch.empty(batch, 1, 1, device=augmented.device).uniform_(0.9, 1.1)
    for index, length in enumerate(lengths.tolist()):
        length = int(length)
        piece = augmented[index, :, :length] * gains[index]
        if torch.rand(()) < 0.7:
            shift = int(torch.randint(-max(1, length // 20), max(2, length // 20 + 1), ()).item())
            piece = torch.roll(piece, shift, dims=-1)
        scale = 0.002 * piece.std().clamp_min(1e-4)
        augmented[index, :, :length] = piece + torch.randn_like(piece) * scale
        if length < augmented.shape[-1]:
            augmented[index, :, length:] = 0
    return augmented


def canonicalize_shape(geom: str) -> str | None:
    """Map one filename geometry token onto a plate id.

    Dates and batch suffixes are removed by the caller. Hyphens and a spare
    underscore before ``rec`` are spelling only. Unknown sizes, including the
    70 mm square from the design note, are not invented here.
    """

    token = re.sub(r"_+", "_", geom.replace("-", "_")).strip("_")
    square = re.fullmatch(r"(\d+)sq", token)
    if square:
        shape = f"{int(square.group(1))}sq"
        return shape if shape in SHAPE_LABEL else None
    rectangle = re.fullmatch(r"(\d+)_(\d+)_?rec", token)
    if rectangle:
        shape = f"{int(rectangle.group(1))}x{int(rectangle.group(2))}"
        return shape if shape in SHAPE_LABEL else None
    return None


def _parse_clip(path: Path) -> dict | None:
    match = CLIP_NAME.match(path.stem)
    if match is None:
        return None
    thick_match = THICK_SUFFIX.fullmatch(match.group("body"))
    if thick_match is None:
        return None
    shape = canonicalize_shape(thick_match.group("geom"))
    thick = thick_match.group("thick")
    if shape is None or thick not in THICKNESS:
        return None
    batch = match.group("batch")
    return {
        "path": path,
        "sample_id": path.stem,
        "label": THICKNESS[thick],
        "shape": shape,
        "batch": batch,
        "recording": f"{shape}_{thick}_{batch}",
    }


def scan_clips(data_directories: Sequence[Path]) -> Tuple[List[dict], List[Path]]:
    """Read every wav under the clip roots. Unparsed wavs are returned, not dropped."""

    records = []
    unparsed: List[Path] = []
    for directory in data_directories:
        for path in sorted(directory.rglob("*.wav")):
            parsed = _parse_clip(path)
            if parsed is None:
                unparsed.append(path)
            else:
                records.append(parsed)
    return records, unparsed


def clip_inventory(records: Sequence[dict]) -> Dict[str, Dict[str, int]]:
    counts = {shape: {"0.5": 0, "1.0": 0} for shape in SHAPE_ORDER}
    for record in records:
        counts[record["shape"]][record["label"]] += 1
    return counts


def print_clip_inventory(records: Sequence[dict], unparsed: Sequence[Path]) -> List[str]:
    """Print one line per plate. Return reasons to refuse training."""

    counts = clip_inventory(records)
    print(f"切片 {len(records)} 条，未解析 wav {len(unparsed)} 条", flush=True)
    problems: List[str] = []
    for shape in SHAPE_ORDER:
        thin = counts[shape]["0.5"]
        thick = counts[shape]["1.0"]
        print(f"  {SHAPE_LABEL[shape]}: 0.5 mm {thin} 条，1.0 mm {thick} 条", flush=True)
        if thin == 0 and thick == 0:
            problems.append(f"{SHAPE_LABEL[shape]} 没有切片")
        elif thin == 0 or thick == 0:
            problems.append(
                f"{SHAPE_LABEL[shape]} 只有一种厚度（0.5 mm {thin} 条，1.0 mm {thick} 条）"
            )
    print("  70×70：这四份切片里没有，本次不补造", flush=True)
    if unparsed:
        problems.append(f"{len(unparsed)} 条 wav 没有解析成上面九种板")
        shown = list(unparsed[:40])
        for path in shown:
            print(f"  未解析 {path}", flush=True)
        if len(unparsed) > len(shown):
            print(f"  … 另有 {len(unparsed) - len(shown)} 条", flush=True)
    return problems


def split_records(records: Sequence[dict], validation_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    """Stratify by thickness only. Shape is not part of the label."""

    rng = random.Random(seed)
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for record in records:
        grouped[record["label"]].append(record)
    train: List[dict] = []
    validation: List[dict] = []
    for group in grouped.values():
        rng.shuffle(group)
        count = int(round(len(group) * validation_ratio))
        count = min(max(1, count), len(group) - 1)
        validation.extend(group[:count])
        train.extend(group[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def _load_mono(path: Path) -> Tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(path), always_2d=True)
    mono = np.mean(np.asarray(audio, dtype=np.float64), axis=1)
    return mono, int(sample_rate)


def _resample(values: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return values.astype(np.float32)
    divisor = math.gcd(source_rate, target_rate)
    converted = scipy_signal.resample_poly(values, target_rate // divisor, source_rate // divisor)
    return np.asarray(converted, dtype=np.float32)


def prepare_clip(values: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample the whole clip and remove level. Nothing is cropped."""
    values = _resample(values, sample_rate, SAMPLE_RATE_HZ)
    if values.size < 8:
        values = np.pad(values, (0, 8 - values.size))
    scale = float(np.max(np.abs(values))) + 1e-8
    return np.asarray(values / scale, dtype=np.float32)


def collate_clips(batch):
    waves, targets, sample_ids, shapes = zip(*batch)
    lengths = [int(wave.shape[-1]) for wave in waves]
    width = max(lengths)
    padded = torch.zeros(len(waves), 1, width)
    for index, wave in enumerate(waves):
        padded[index, 0, : wave.shape[-1]] = wave
    return (
        padded,
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        list(sample_ids),
        list(shapes),
    )


class ClipDataset(Dataset):
    def __init__(self, records: Sequence[dict], class_to_index: Dict[str, int]) -> None:
        self.records = list(records)
        self.class_to_index = class_to_index

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        values, sample_rate = _load_mono(record["path"])
        clip = prepare_clip(values, sample_rate)
        target = self.class_to_index[record["label"]]
        return torch.from_numpy(clip), target, record["sample_id"], record["shape"]


def _counts_by(records: Sequence[dict], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for record in records:
        counts[str(record[key])] += 1
    return dict(sorted(counts.items()))


def _shape_accuracy(
    shapes: Sequence[str],
    targets: np.ndarray,
    predictions: np.ndarray,
    classes: Sequence[str],
) -> Dict[str, dict]:
    """Per-plate test counts. Class order is the run's class list."""

    thin = list(classes).index("0.5")
    thick = list(classes).index("1.0")
    report = {}
    for shape in sorted(set(shapes)):
        chosen = [i for i, name in enumerate(shapes) if name == shape]
        if not chosen:
            continue
        y = targets[chosen]
        pred = predictions[chosen]
        report[shape] = {
            "n": int(len(chosen)),
            "accuracy": float(np.mean(pred == y)),
            "n_correct": int(np.sum(pred == y)),
            "thin_as_thick": int(np.sum((y == thin) & (pred == thick))),
            "thick_as_thin": int(np.sum((y == thick) & (pred == thin))),
        }
    return report


def run_black_box_baseline(
    records_train: Sequence[dict],
    records_validation: Sequence[dict],
    classes: Sequence[str],
    output_directory: Path,
    *,
    epochs: int,
    learning_rate: float,
    device: str,
    seed: int,
) -> dict:
    output_directory.mkdir(parents=True, exist_ok=True)
    class_to_index = {name: index for index, name in enumerate(classes)}
    train_dataset = ClipDataset(records_train, class_to_index)
    validation_dataset = ClipDataset(records_validation, class_to_index)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, generator=generator, collate_fn=collate_clips
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=32, shuffle=False, collate_fn=collate_clips
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device_object = torch.device(device)
    model = BlackBoxConvNet(len(classes)).to(device_object)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.02
    )
    history = []

    def evaluate():
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        predictions = []
        targets = []
        shapes = []
        with torch.inference_mode():
            for waveforms, target, lengths, _sample_ids, shape in validation_loader:
                waveforms = waveforms.to(device_object)
                target = target.to(device_object)
                lengths = lengths.to(device_object)
                logits = model(waveforms, lengths)
                loss = F.cross_entropy(logits, target)
                predicted = logits.argmax(1)
                total_loss += float(loss) * len(target)
                correct += int((predicted == target).sum())
                total += len(target)
                predictions.extend(predicted.cpu().numpy().tolist())
                targets.extend(target.cpu().numpy().tolist())
                shapes.extend(shape)
        return total_loss / max(1, total), correct / max(1, total), np.asarray(targets), np.asarray(predictions), shapes

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for waveforms, target, lengths, _sample_ids, _shape in train_loader:
            waveforms = waveforms.to(device_object)
            lengths = lengths.to(device_object)
            waveforms = _augment_waveforms(waveforms, lengths)
            target = target.to(device_object)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(waveforms, lengths), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach()) * len(target)
            seen += len(target)
        validation_loss, accuracy, y_true, y_pred, shapes = evaluate()
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": running / max(1, seen),
            "validation_loss": validation_loss,
            "accuracy": accuracy,
        }
        history.append(row)
        scheduler.step()
        print(
            f"[black-box] epoch={epoch} train={row['train_loss']:.4f} "
            f"test={validation_loss:.4f} acc={accuracy:.4f}",
            flush=True,
        )
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for target, prediction in zip(y_true, y_pred):
        confusion[int(target), int(prediction)] += 1
    torch.save(
        {"model": model.state_dict(), "epoch": epochs, "classes": list(classes)},
        output_directory / "best_model.pt",
    )
    (output_directory / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = {
        "kind": "black_box_raw_waveform",
        "classes": list(classes),
        "train_clips": len(records_train),
        "validation_clips": len(records_validation),
        "final_epoch": epochs,
        "validation_accuracy": float(history[-1]["accuracy"]),
        "n_correct": int((y_true == y_pred).sum()),
        "confusion_matrix": confusion.tolist(),
        "validation_by_shape": _shape_accuracy(shapes, y_true, y_pred, classes),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    (output_directory / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def fixed_candidates(seed: int) -> Dict[str, object]:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return {
        "rbf_svm_c3": make_pipeline(StandardScaler(), SVC(C=3.0)),
        "rbf_svm_c10": make_pipeline(StandardScaler(), SVC(C=10.0)),
        "rbf_svm_c30": make_pipeline(StandardScaler(), SVC(C=30.0)),
        "extra_trees_leaf1": ExtraTreesClassifier(
            n_estimators=1000, min_samples_leaf=1, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed,
        ),
        "extra_trees_leaf2": ExtraTreesClassifier(
            n_estimators=1000, min_samples_leaf=2, max_features=0.5,
            class_weight="balanced", n_jobs=-1, random_state=seed,
        ),
        "extra_trees_leaf4": ExtraTreesClassifier(
            n_estimators=1000, min_samples_leaf=4, max_features=0.75,
            class_weight="balanced", n_jobs=-1, random_state=seed,
        ),
        "hist_gradient_boosting": make_pipeline(
            StandardScaler(),
            HistGradientBoostingClassifier(max_iter=300, l2_regularization=1.0, random_state=seed),
        ),
    }


def run_fixed_feature_baseline(
    records_train: Sequence[dict],
    records_validation: Sequence[dict],
    classes: Sequence[str],
    output_directory: Path,
    *,
    seed: int,
) -> dict:
    from joblib import dump
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    output_directory.mkdir(parents=True, exist_ok=True)
    class_to_index = {name: index for index, name in enumerate(classes)}

    def pack(records: Sequence[dict]):
        vectors = []
        labels = []
        shapes = []
        sample_ids = []
        for record in records:
            values, sample_rate = _load_mono(record["path"])
            values = prepare_clip(values, sample_rate)
            vectors.append(extract_fixed_clip_features(values, SAMPLE_RATE_HZ))
            labels.append(class_to_index[record["label"]])
            shapes.append(record["shape"])
            sample_ids.append(record["sample_id"])
        return np.vstack(vectors), np.asarray(labels, dtype=np.int64), shapes, sample_ids

    train_x, train_y, _train_shapes, _train_ids = pack(records_train)
    validation_x, validation_y, validation_shapes, validation_ids = pack(records_validation)
    candidates = fixed_candidates(seed)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    cv_results = {}
    for name, estimator in candidates.items():
        scores = cross_val_score(estimator, train_x, train_y, cv=folds, scoring="accuracy", n_jobs=1)
        cv_results[name] = {"mean": float(scores.mean()), "std": float(scores.std()), "folds": scores.tolist()}
        print(f"[fixed-ml] {name} cv={scores.mean():.4f} +/- {scores.std():.4f}", flush=True)
    selected_name = max(cv_results, key=lambda name: cv_results[name]["mean"])
    selected = candidates[selected_name]
    selected.fit(train_x, train_y)
    train_predictions = selected.predict(train_x)
    validation_predictions = selected.predict(validation_x)
    result = {
        "kind": "fixed_feature_classical_ml",
        "selected_model": selected_name,
        "feature_dim": int(train_x.shape[1]),
        "train_clips": int(train_x.shape[0]),
        "validation_clips": int(validation_x.shape[0]),
        "train_accuracy": float(accuracy_score(train_y, train_predictions)),
        "validation_accuracy": float(accuracy_score(validation_y, validation_predictions)),
        "n_correct": int((validation_y == validation_predictions).sum()),
        "confusion_matrix": confusion_matrix(
            validation_y, validation_predictions, labels=list(range(len(classes)))
        ).tolist(),
        "classes": list(classes),
        "cv_results": cv_results,
        "validation_by_shape": _shape_accuracy(
            validation_shapes, validation_y, validation_predictions, classes
        ),
    }
    dump(selected, output_directory / "best_model.joblib")
    np.savez_compressed(
        output_directory / "features.npz",
        train_x=train_x,
        train_y=train_y,
        validation_x=validation_x,
        validation_y=validation_y,
    )
    with (output_directory / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "shape", "target", "prediction"))
        for sample_id, shape, target, prediction in zip(
            validation_ids, validation_shapes, validation_y, validation_predictions
        ):
            writer.writerow((sample_id, shape, classes[int(target)], classes[int(prediction)]))
    (output_directory / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[fixed-ml] selected={selected_name} train={result['train_accuracy']:.4f} "
        f"validation={result['validation_accuracy']:.4f}",
        flush=True,
    )
    return result


def _setup_plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for font_path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _waves_and_targets(records: Sequence[dict], classes: Sequence[str]):
    class_to_index = {name: index for index, name in enumerate(classes)}
    waves = []
    targets = []
    for record in records:
        values, sample_rate = _load_mono(record["path"])
        waves.append(prepare_clip(values, sample_rate))
        targets.append(class_to_index[record["label"]])
    return waves, np.asarray(targets, dtype=np.int64)


def _predict_proba(model: nn.Module, waves: Sequence[np.ndarray], device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(waves), 32):
            batch = list(waves[start:start + 32])
            lengths = [int(wave.shape[0]) for wave in batch]
            width = max(lengths)
            padded = torch.zeros(len(batch), 1, width, device=device)
            for index, wave in enumerate(batch):
                padded[index, 0, : wave.shape[0]] = torch.from_numpy(np.ascontiguousarray(wave))
            length_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
            logits = model(padded, length_tensor)
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(chunks)


def _occlude_band(wave: np.ndarray, low: float, high: float) -> np.ndarray:
    spectrum = np.fft.rfft(wave)
    frequencies = np.fft.rfftfreq(wave.size, d=1.0 / SAMPLE_RATE_HZ)
    spectrum[(frequencies >= low) & (frequencies < high)] = 0
    return np.fft.irfft(spectrum, n=wave.size).astype(np.float32)


def cnn_band_drops(
    model_path: Path,
    records: Sequence[dict],
    classes: Sequence[str],
    device: str,
) -> List[float]:
    """Mean drop in P(true class) after one frequency band is removed."""

    device_object = torch.device(device)
    checkpoint = torch.load(model_path, map_location=device_object, weights_only=False)
    model = BlackBoxConvNet(len(classes)).to(device_object)
    model.load_state_dict(checkpoint["model"])
    waves, targets = _waves_and_targets(records, classes)
    clean = _predict_proba(model, waves, device_object)
    clean_true = clean[np.arange(len(targets)), targets]
    drops = []
    for low, high in BANDS:
        occluded = [_occlude_band(wave, low, high) for wave in waves]
        probed = _predict_proba(model, occluded, device_object)
        drops.append(float(np.mean(clean_true - probed[np.arange(len(targets)), targets])))
    return drops


def _candidate_test_accuracy(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray, seed: int) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score

    scores = {}
    for name, estimator in fixed_candidates(seed).items():
        estimator.fit(train_x, train_y)
        scores[name] = float(accuracy_score(test_y, estimator.predict(test_x)))
    return scores


def _permutation_importance(model_path: Path, features_path: Path, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    import joblib
    from sklearn.inspection import permutation_importance

    model = joblib.load(model_path)
    stored = np.load(features_path)
    importance = permutation_importance(
        model,
        stored["validation_x"],
        stored["validation_y"],
        n_repeats=30,
        random_state=seed,
        scoring="accuracy",
        n_jobs=1,
    ).importances_mean.astype(np.float64)
    train_x = stored["train_x"]
    scale = train_x.std(axis=0) + 1e-8
    z = (stored["validation_x"] - train_x.mean(axis=0)) / scale
    labels = stored["validation_y"]
    gap = z[labels == 1].mean(axis=0) - z[labels == 0].mean(axis=0)
    return importance, gap.astype(np.float64)


def _annotate_heatmap(ax, matrix: np.ndarray, text_fn) -> None:
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                text_fn(matrix[row, column]),
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )


def plot_model_accuracy_heatmap(path: Path, row_names: Sequence[str], column_names: Sequence[str], matrix: np.ndarray, title: str, selected: Sequence[Tuple[int, int]]) -> None:
    plt = _setup_plots()
    column_width = 1.9 if len(column_names) >= 6 else 1.6
    fig, ax = plt.subplots(
        figsize=(column_width * len(column_names) + 3.6, 0.42 * len(row_names) + 1.8),
        facecolor="white",
    )
    shown = np.ma.masked_invalid(matrix)
    finite = matrix[np.isfinite(matrix)]
    low = float(finite.min()) if finite.size else 0.5
    high = float(finite.max()) if finite.size else 1.0
    # Near a ceiling, start the scale just under the lowest score so 97% and
    # 100% do not share one color. When scores spread, keep chance visible.
    vmin = max(0.0, low - 0.04) if high - low < 0.15 else min(0.5, low)
    image = ax.imshow(shown, cmap="YlGn", vmin=vmin, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(column_names)), column_names)
    ax.set_yticks(range(len(row_names)), row_names)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="测试准确率")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if not np.isfinite(value):
                continue
            mark = " ●" if (row, column) in selected else ""
            ax.text(
                column,
                row,
                f"{value:.0%}{mark}",
                ha="center",
                va="center",
                fontsize=7 if len(column_names) >= 6 else 8,
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_feature_heatmaps(
    figure_dir: Path,
    columns: Sequence[dict],
    title_prefix: str,
) -> None:
    """Importance of the kept classical model, and the test-set thickness gap.

    columns items: name, importance (49,), gap (49,). Rows are the features
    with the largest mean absolute importance.
    """

    plt = _setup_plots()
    labels = feature_labels()
    if any(len(column["importance"]) != len(labels) for column in columns):
        raise ValueError("feature importance length does not match feature_labels()")
    stacked = np.vstack([column["importance"] for column in columns])
    order = np.argsort(-np.mean(np.abs(stacked), axis=0))[:15]
    names = [labels[index] for index in order]
    importance = stacked[:, order].T
    gap = np.vstack([column["gap"] for column in columns])[:, order].T
    headers = [column["name"] for column in columns]

    column_width = 2.05 if len(columns) >= 6 else 1.7
    fig, ax = plt.subplots(figsize=(column_width * len(columns) + 3.4, 6.8), facecolor="white")
    peak = float(np.max(np.abs(importance))) if importance.size else 1.0
    peak = max(peak, 1e-6)
    image = ax.imshow(importance, cmap="RdBu_r", vmin=-peak, vmax=peak, aspect="auto")
    ax.set_xticks(range(len(headers)), headers)
    ax.set_yticks(range(len(names)), names)
    ax.set_title(f"{title_prefix}：入选模型的置换重要度")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="拿掉该特征后测试准确率的变化")
    _annotate_heatmap(ax, importance, lambda value: f"{value:.2f}")
    fig.tight_layout()
    fig.savefig(figure_dir / "key_features.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(column_width * len(columns) + 3.4, 6.8), facecolor="white")
    span = float(np.max(np.abs(gap))) if gap.size else 1.0
    image = ax.imshow(gap, cmap="RdBu_r", vmin=-max(span, 1e-6), vmax=max(span, 1e-6), aspect="auto")
    ax.set_xticks(range(len(headers)), headers)
    ax.set_yticks(range(len(names)), names)
    ax.set_title(f"{title_prefix}：这些特征在测试集上 1.0 mm 相对 0.5 mm 的差")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="训练集标准化后的类均值差")
    _annotate_heatmap(ax, gap, lambda value: f"{value:+.2f}")
    fig.tight_layout()
    fig.savefig(figure_dir / "feature_class_gap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_band_heatmap(path: Path, column_names: Sequence[str], drops: np.ndarray, title: str) -> None:
    plt = _setup_plots()
    column_width = 1.95 if len(column_names) >= 6 else 1.7
    fig, ax = plt.subplots(
        figsize=(column_width * len(column_names) + 3.2, 4.8),
        facecolor="white",
    )
    span = float(np.max(np.abs(drops))) if drops.size else 1.0
    image = ax.imshow(drops, cmap="RdBu_r", vmin=-max(span, 1e-6), vmax=max(span, 1e-6), aspect="auto")
    ax.set_xticks(range(len(column_names)), column_names)
    ax.set_yticks(range(len(BANDS)), [f"{low}–{high} Hz" for low, high in BANDS])
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="去掉该频段后 P(真实厚度) 的下降")
    _annotate_heatmap(ax, drops, lambda value: f"{value:+.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_blind_runs(root: Path, seeds: Sequence[int], classes: Sequence[str]) -> None:
    plt = _setup_plots()

    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    cnn_rows = []
    fixed_rows = []
    for seed in seeds:
        cnn_rows.append(json.loads((root / f"seed_{seed}" / "black_box_cnn" / "result.json").read_text(encoding="utf-8")))
        fixed_rows.append(json.loads((root / f"seed_{seed}" / "fixed_features_ml" / "result.json").read_text(encoding="utf-8")))

    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor="white")
    x = np.arange(len(seeds))
    width = 0.36
    cnn_acc = [row["validation_accuracy"] for row in cnn_rows]
    fixed_acc = [row["validation_accuracy"] for row in fixed_rows]
    bars_a = ax.bar(x - width / 2, cnn_acc, width, color="#1f4e79", label="原始波形网络")
    bars_b = ax.bar(x + width / 2, fixed_acc, width, color="#c47b2b", label="固定特征")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("测试准确率")
    ax.set_xticks(x, [f"seed {seed}" for seed in seeds])
    ax.set_title("三次随机划分的厚度二分类")
    ax.axhline(0.5, color="#999", lw=0.8, ls="--")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    for bars in (bars_a, bars_b):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.0%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(figure_dir / "accuracy_by_seed.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor="white")
    for seed in seeds:
        history = json.loads((root / f"seed_{seed}" / "black_box_cnn" / "history.json").read_text(encoding="utf-8"))
        ax.plot([row["epoch"] for row in history], [row["accuracy"] for row in history], lw=1.6, label=f"seed {seed}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("轮次")
    ax.set_ylabel("测试准确率")
    ax.set_title("原始波形网络在三次划分上的测试曲线")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_dir / "cnn_test_curves.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(seeds), figsize=(3.3 * len(seeds), 6.4), facecolor="white")
    for column, (seed, cnn_row, fixed_row) in enumerate(zip(seeds, cnn_rows, fixed_rows)):
        for row_index, (name, result) in enumerate((("原始波形网络", cnn_row), ("固定特征", fixed_row))):
            ax = axes[row_index][column]
            matrix = np.asarray(result["confusion_matrix"], dtype=float)
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
            ax.set_xticks([0, 1], [f"{name_} mm" for name_ in classes])
            ax.set_yticks([0, 1], [f"{name_} mm" for name_ in classes])
            ax.set_xlabel("预测")
            if column == 0:
                ax.set_ylabel(f"{name}\n真实")
            ax.set_title(f"seed {seed}")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", color="black")
    fig.suptitle("测试集混淆矩阵", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "confusion.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def plot_random_diagnostics(
    root: Path,
    seeds: Sequence[int],
    classes: Sequence[str],
    records: Sequence[dict],
    device: str,
    validation_ratio: float,
) -> None:
    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(MODEL_LABEL)
    matrix = np.full((1 + len(model_names), len(seeds)), np.nan)
    selected_marks: List[Tuple[int, int]] = []
    feature_columns = []
    band_rows = []
    band_headers = []
    for column, seed in enumerate(seeds):
        _train_records, test_records = split_records(records, validation_ratio, seed)
        fixed_dir = root / f"seed_{seed}" / "fixed_features_ml"
        cnn_dir = root / f"seed_{seed}" / "black_box_cnn"
        stored = np.load(fixed_dir / "features.npz")
        fixed = json.loads((fixed_dir / "result.json").read_text(encoding="utf-8"))
        cnn = json.loads((cnn_dir / "result.json").read_text(encoding="utf-8"))
        scores = _candidate_test_accuracy(
            stored["train_x"], stored["train_y"], stored["validation_x"], stored["validation_y"], seed
        )
        scores[fixed["selected_model"]] = float(fixed["validation_accuracy"])
        matrix[0, column] = float(cnn["validation_accuracy"])
        for row, name in enumerate(model_names, start=1):
            matrix[row, column] = scores[name]
            if name == fixed["selected_model"]:
                selected_marks.append((row, column))
        importance, gap = _permutation_importance(
            fixed_dir / "best_model.joblib", fixed_dir / "features.npz", seed
        )
        _write_json(
            fixed_dir / "importance.json",
            {
                "labels": feature_labels(),
                "permutation_importance": importance.tolist(),
                "class_gap_1mm_minus_0_5mm": gap.tolist(),
                "candidate_test_accuracy": scores,
            },
        )
        print(f"[random] seed {seed} permutation and candidate scores done", flush=True)
        drops = cnn_band_drops(cnn_dir / "best_model.pt", test_records, classes, device)
        _write_json(
            cnn_dir / "band_occlusion.json",
            {"bands_hz": [list(band) for band in BANDS], "mean_true_class_probability_drop": drops},
        )
        print(f"[random] seed {seed} band occlusion {['%.3f' % value for value in drops]}", flush=True)
        feature_columns.append(
            {
                "name": (
                    f"seed {seed}\n{MODEL_LABEL[fixed['selected_model']]}\n"
                    f"{fixed['n_correct']}/{fixed['validation_clips']}"
                ),
                "importance": importance,
                "gap": gap,
            }
        )
        band_rows.append(drops)
        band_headers.append(f"seed {seed}\n{cnn['n_correct']}/{cnn['validation_clips']}")
    row_names = ["原始波形网络"] + [MODEL_LABEL[name] for name in model_names]
    plot_model_accuracy_heatmap(
        figure_dir / "model_accuracy_heatmap.png",
        row_names,
        [f"seed {seed}" for seed in seeds],
        matrix,
        "三次随机划分：各模型测试准确率\n● 是只按训练集交叉验证入选的固定特征模型",
        selected_marks,
    )
    plot_feature_heatmaps(figure_dir, feature_columns, "三次随机划分")
    plot_band_heatmap(
        figure_dir / "cnn_band_heatmap.png",
        band_headers,
        np.vstack(band_rows).T,
        "三次随机划分：原始波形网络去掉一个频段后的变化",
    )


def plot_group_runs(
    root: Path,
    classes: Sequence[str],
    records: Sequence[dict],
    device: str,
    seed: int,
) -> None:
    plt = _setup_plots()
    shapes = [shape for shape in SHAPE_ORDER if any(record["shape"] == shape for record in records)]
    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    cnn_rows = []
    fixed_rows = []
    for shape in shapes:
        cnn_rows.append(json.loads((root / "black_box_cnn" / shape / "result.json").read_text(encoding="utf-8")))
        fixed_rows.append(json.loads((root / "fixed_features_ml" / shape / "result.json").read_text(encoding="utf-8")))

    fig, ax = plt.subplots(figsize=(max(7.2, 1.35 * len(shapes) + 1.2), 5.0), facecolor="white")
    x = np.arange(len(shapes))
    width = 0.36
    cnn_acc = [row["validation_accuracy"] for row in cnn_rows]
    fixed_acc = [row["validation_accuracy"] for row in fixed_rows]
    bars_a = ax.bar(x - width / 2, cnn_acc, width, color="#1f4e79", label="原始波形网络")
    bars_b = ax.bar(x + width / 2, fixed_acc, width, color="#c47b2b", label="固定特征")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("测试准确率")
    ax.set_xticks(x, [SHAPE_LABEL.get(shape, shape) for shape in shapes])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title("留出一种板形后的厚度二分类")
    ax.axhline(0.5, color="#999", lw=0.8, ls="--")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    for bars, rows in ((bars_a, cnn_rows), (bars_b, fixed_rows)):
        for bar, row in zip(bars, rows):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{row['n_correct']}/{row['validation_clips']}",
                ha="center",
                va="bottom",
                fontsize=7 if len(shapes) >= 6 else 8,
            )
    fig.tight_layout()
    fig.savefig(figure_dir / "accuracy_by_shape.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(7.2, 1.15 * len(shapes) + 2.0), 5.2), facecolor="white")
    for shape in shapes:
        history = json.loads((root / "black_box_cnn" / shape / "history.json").read_text(encoding="utf-8"))
        ax.plot(
            [row["epoch"] for row in history],
            [row["accuracy"] for row in history],
            lw=1.6,
            label=SHAPE_LABEL.get(shape, shape),
        )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("轮次")
    ax.set_ylabel("留出板形上的准确率")
    ax.set_title("原始波形网络在留出板形上的测试曲线")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(figure_dir / "cnn_test_curves.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, len(shapes), figsize=(2.85 * len(shapes), 6.6), facecolor="white")
    for column, (shape, cnn_row, fixed_row) in enumerate(zip(shapes, cnn_rows, fixed_rows)):
        for row_index, (name, result) in enumerate((("原始波形网络", cnn_row), ("固定特征", fixed_row))):
            ax = axes[row_index][column]
            matrix = np.asarray(result["confusion_matrix"], dtype=float)
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
            ax.set_xticks([0, 1], [f"{label} mm" for label in classes])
            ax.set_yticks([0, 1], [f"{label} mm" for label in classes])
            ax.set_xlabel("预测")
            if column == 0:
                ax.set_ylabel(f"{name}\n真实")
            ax.set_title(SHAPE_LABEL.get(shape, shape))
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", color="black")
    fig.suptitle("留出板形上的混淆矩阵", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "confusion.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    model_names = list(MODEL_LABEL)
    score_matrix = np.full((1 + len(model_names), len(shapes)), np.nan)
    selected_marks: List[Tuple[int, int]] = []
    feature_columns = []
    band_rows = []
    band_headers = []
    for column, shape in enumerate(shapes):
        test_records = [record for record in records if record["shape"] == shape]
        fixed_dir = root / "fixed_features_ml" / shape
        cnn_dir = root / "black_box_cnn" / shape
        stored = np.load(fixed_dir / "features.npz")
        fixed = fixed_rows[column]
        cnn = cnn_rows[column]
        scores = _candidate_test_accuracy(
            stored["train_x"], stored["train_y"], stored["validation_x"], stored["validation_y"], seed
        )
        scores[fixed["selected_model"]] = float(fixed["validation_accuracy"])
        score_matrix[0, column] = float(cnn["validation_accuracy"])
        for row, name in enumerate(model_names, start=1):
            score_matrix[row, column] = scores[name]
            if name == fixed["selected_model"]:
                selected_marks.append((row, column))
        importance, gap = _permutation_importance(
            fixed_dir / "best_model.joblib", fixed_dir / "features.npz", seed
        )
        _write_json(
            fixed_dir / "importance.json",
            {
                "labels": feature_labels(),
                "permutation_importance": importance.tolist(),
                "class_gap_1mm_minus_0_5mm": gap.tolist(),
                "candidate_test_accuracy": scores,
            },
        )
        print(f"[group] {shape} permutation and candidate scores done", flush=True)
        drops = cnn_band_drops(cnn_dir / "best_model.pt", test_records, classes, device)
        _write_json(
            cnn_dir / "band_occlusion.json",
            {"bands_hz": [list(band) for band in BANDS], "mean_true_class_probability_drop": drops},
        )
        print(f"[group] {shape} band occlusion {['%.3f' % value for value in drops]}", flush=True)
        feature_columns.append(
            {
                "name": (
                    f"{SHAPE_LABEL.get(shape, shape)}\n{MODEL_LABEL[fixed['selected_model']]}\n"
                    f"{fixed['n_correct']}/{fixed['validation_clips']}"
                ),
                "importance": importance,
                "gap": gap,
            }
        )
        band_rows.append(drops)
        band_headers.append(
            f"{SHAPE_LABEL.get(shape, shape)}\n{cnn['n_correct']}/{cnn['validation_clips']}"
        )
    plot_model_accuracy_heatmap(
        figure_dir / "model_accuracy_heatmap.png",
        ["原始波形网络"] + [MODEL_LABEL[name] for name in model_names],
        [SHAPE_LABEL.get(shape, shape) for shape in shapes],
        score_matrix,
        "留出一种板形：各模型测试准确率\n● 是只按训练集交叉验证入选的固定特征模型",
        selected_marks,
    )
    plot_feature_heatmaps(figure_dir, feature_columns, "留出一种板形")
    plot_band_heatmap(
        figure_dir / "cnn_band_heatmap.png",
        band_headers,
        np.vstack(band_rows).T,
        "留出一种板形：原始波形网络去掉一个频段后的变化",
    )


def _run_random(args, records: Sequence[dict], classes: Sequence[str], root: Path) -> None:
    summary_rows = []
    for seed in args.seeds:
        train_records, validation_records = split_records(records, args.validation_ratio, seed)
        print(
            f"\n== seed {seed}  train={len(train_records)} test={len(validation_records)} "
            f"test thickness {_counts_by(validation_records, 'label')}",
            flush=True,
        )
        seed_dir = root / f"seed_{seed}"
        row = {"seed": seed, "train_clips": len(train_records), "test_clips": len(validation_records)}
        if args.mode in ("blackbox", "both") and not args.plot_only:
            result = run_black_box_baseline(
                train_records,
                validation_records,
                classes,
                seed_dir / "black_box_cnn",
                epochs=args.epochs,
                learning_rate=1e-3,
                device=args.device,
                seed=seed,
            )
            row["black_box_accuracy"] = result["validation_accuracy"]
            row["black_box_correct"] = result["n_correct"]
        elif args.plot_only:
            result = json.loads((seed_dir / "black_box_cnn" / "result.json").read_text(encoding="utf-8"))
            row["black_box_accuracy"] = result["validation_accuracy"]
            row["black_box_correct"] = result["n_correct"]
        if args.mode in ("fixed", "both") and not args.plot_only:
            result = run_fixed_feature_baseline(
                train_records,
                validation_records,
                classes,
                seed_dir / "fixed_features_ml",
                seed=seed,
            )
            row["fixed_accuracy"] = result["validation_accuracy"]
            row["fixed_correct"] = result["n_correct"]
            row["fixed_model"] = result["selected_model"]
        elif args.plot_only:
            result = json.loads((seed_dir / "fixed_features_ml" / "result.json").read_text(encoding="utf-8"))
            row["fixed_accuracy"] = result["validation_accuracy"]
            row["fixed_correct"] = result["n_correct"]
            row["fixed_model"] = result["selected_model"]
        summary_rows.append(row)
    if not args.plot_only:
        summary = {
            "protocol": "random_split_by_thickness",
            "windows": False,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "validation_ratio": args.validation_ratio,
            "seeds": list(args.seeds),
            "runs": summary_rows,
        }
        _write_json(root / "summary.json", summary)
    if args.mode == "both":
        plot_blind_runs(root, args.seeds, classes)
        plot_random_diagnostics(root, args.seeds, classes, records, args.device, args.validation_ratio)
    print(json.dumps(summary_rows, indent=2), flush=True)


def _run_group(args, records: Sequence[dict], classes: Sequence[str], root: Path) -> None:
    seed = int(args.seeds[0])
    shapes = [shape for shape in SHAPE_ORDER if any(record["shape"] == shape for record in records)]
    print(f"leave-one-shape-out seed={seed} shapes={shapes}", flush=True)
    summaries = {"black_box_cnn": [], "fixed_features_ml": []}
    if not args.plot_only:
        for shape in shapes:
            train_records = [record for record in records if record["shape"] != shape]
            validation_records = [record for record in records if record["shape"] == shape]
            print(
                f"\n== hold out {shape}  train={len(train_records)} test={len(validation_records)} "
                f"test thickness {_counts_by(validation_records, 'label')}",
                flush=True,
            )
            if args.mode in ("blackbox", "both"):
                result = run_black_box_baseline(
                    train_records,
                    validation_records,
                    classes,
                    root / "black_box_cnn" / shape,
                    epochs=args.epochs,
                    learning_rate=1e-3,
                    device=args.device,
                    seed=seed,
                )
                summaries["black_box_cnn"].append(
                    {
                        "held_out_shape": shape,
                        "validation_accuracy": result["validation_accuracy"],
                        "n_correct": result["n_correct"],
                        "n": result["validation_clips"],
                    }
                )
            if args.mode in ("fixed", "both"):
                result = run_fixed_feature_baseline(
                    train_records,
                    validation_records,
                    classes,
                    root / "fixed_features_ml" / shape,
                    seed=seed,
                )
                summaries["fixed_features_ml"].append(
                    {
                        "held_out_shape": shape,
                        "selected_model": result["selected_model"],
                        "validation_accuracy": result["validation_accuracy"],
                        "n_correct": result["n_correct"],
                        "n": result["validation_clips"],
                    }
                )
        for name, folds in summaries.items():
            total_n = sum(fold["n"] for fold in folds)
            total_correct = sum(fold["n_correct"] for fold in folds)
            _write_json(
                root / name / "summary.json",
                {
                    "protocol": "leave_one_shape_out",
                    "seed": seed,
                    "sample_rate_hz": SAMPLE_RATE_HZ,
                    "windows": False,
                    "folds": folds,
                    "n_correct": total_correct,
                    "n": total_n,
                    "mean_accuracy": total_correct / total_n,
                },
            )
            print(f"[{name}] leave-one-shape-out {total_correct}/{total_n}", flush=True)
    if args.mode == "both":
        plot_group_runs(root, classes, records, args.device, seed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("random", "group"), default="random")
    parser.add_argument("--mode", choices=("blackbox", "fixed", "both"), default="both")
    parser.add_argument(
        "--data",
        nargs="*",
        default=None,
        help="Clip roots. Default: recording_clips and recordings_clips_1018/1020/1021.",
    )
    parser.add_argument("--out", default=str(ROOT / "baselines" / "results_expanded"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    roots = [Path(item) for item in args.data] if args.data else list(CLIP_ROOTS)
    missing = [path for path in roots if not path.is_dir()]
    if missing:
        print("找不到切片目录，不开训：", flush=True)
        for path in missing:
            print(f"  {path}", flush=True)
        return 1
    records, unparsed = scan_clips(roots)
    problems = print_clip_inventory(records, unparsed)
    if problems:
        print("停下来，不开训：", flush=True)
        for problem in problems:
            print(f"  - {problem}", flush=True)
        return 1
    classes = tuple(sorted({record["label"] for record in records}, key=float))
    print(f"clips={len(records)} classes={classes} protocol={args.protocol}", flush=True)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    counts = clip_inventory(records)
    _write_json(
        out_root / "inventory.json",
        {
            "roots": [str(path) for path in roots],
            "n_clips": len(records),
            "unparsed_wavs": [str(path) for path in unparsed],
            "shapes": {
                shape: {"label": SHAPE_LABEL[shape], **counts[shape]}
                for shape in SHAPE_ORDER
            },
            "omitted": "70×70 没有切片，未补造。pretest_out 未读入。",
        },
    )
    root = out_root / "leave_one_shape" if args.protocol == "group" else out_root
    root.mkdir(parents=True, exist_ok=True)
    if len(feature_labels()) != 49:
        raise RuntimeError(f"expected 49 features, got {len(feature_labels())}")
    if args.protocol == "random":
        _run_random(args, records, classes, root)
    else:
        _run_group(args, records, classes, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
