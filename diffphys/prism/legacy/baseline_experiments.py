#!/usr/bin/env python3
"""Strong black-box and fixed-feature baselines on the canonical WAV split."""

import argparse
import copy
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy import signal as scipy_signal
from scipy.stats import kurtosis, skew
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from differentiable_feature_training import (
    RecordingBatchSampler,
    WavWindowDataset,
    _recording_layout,
    scan_wav_records,
    split_records,
)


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

    def forward_with_embedding(
        self, waveforms: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if waveforms.ndim != 3 or waveforms.shape[1] != 1:
            raise ValueError("waveforms must be shaped [batch, 1, time]")
        encoded = torch.cat(
            [branch(waveforms) for branch in self.stem_branches], dim=1
        )
        encoded = self.encoder(encoded)
        mean = encoded.mean(dim=-1)
        std = encoded.std(dim=-1, unbiased=False)
        embedding = self.projector(torch.cat((mean, std), dim=1))
        return self.classifier(embedding), embedding

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_embedding(waveforms)
        return logits


class RecordingAttentionPool(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, 64), nn.Tanh(), nn.Linear(64, 1)
        )
        self.mix_logits = nn.Parameter(torch.tensor([1.5, 0.0]))

    def forward(
        self,
        window_logits: torch.Tensor,
        embeddings: torch.Tensor,
        recording_index: torch.Tensor,
        recording_count: int,
    ) -> torch.Tensor:
        mix = torch.softmax(self.mix_logits, dim=0)
        outputs = []
        for index in range(recording_count):
            selected = recording_index == index
            logits = window_logits[selected]
            weights = torch.softmax(
                self.attention(embeddings[selected]).squeeze(1), dim=0
            )
            outputs.append(
                mix[0] * logits.mean(0)
                + mix[1] * (weights.unsqueeze(1) * logits).sum(0)
            )
        return torch.stack(outputs)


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


def _band_average(
    frequencies: np.ndarray, power: np.ndarray, low: float, high: float
) -> float:
    selected = (frequencies >= low) & (frequencies < high)
    return float(np.mean(power[selected])) if np.any(selected) else 0.0


def extract_fixed_window_features(
    waveform: np.ndarray, sample_rate_hz: float
) -> np.ndarray:
    """Expert-designed, label-independent features for one four-second window."""

    values = np.asarray(waveform, dtype=np.float64).reshape(-1)
    values = values - np.mean(values)
    length = values.size
    hann = np.hanning(length)
    frequencies = np.fft.rfftfreq(length, d=1.0 / sample_rate_hz)
    spectrum = np.fft.rfft(values * hann)
    power = np.abs(spectrum) ** 2 + 1e-12

    carrier_mask = (frequencies >= 2400.0) & (frequencies <= 3600.0)
    carrier_spectrum = spectrum * carrier_mask
    carrier = np.fft.irfft(carrier_spectrum, n=length)
    envelope = np.abs(scipy_signal.hilbert(carrier))
    envelope = scipy_signal.detrend(envelope, type="linear")
    transient = np.diff(envelope, prepend=envelope[0]) * sample_rate_hz / (
        2.0 * math.pi * 10.0
    )

    feature_values: List[float] = []
    for series in (values, carrier, envelope, transient):
        feature_values.extend(_safe_stats(series))
    feature_values.append(float(np.mean(np.diff(values > 0) != 0)))

    total_power = float(np.mean(power)) + 1e-12
    for low, high in ((2200, 2600), (2600, 2900), (2900, 3100), (3100, 3400), (3400, 3800)):
        feature_values.append(_band_average(frequencies, power, low, high) / total_power)

    centered_envelope = envelope - np.mean(envelope)
    modulation_power = np.abs(np.fft.rfft(centered_envelope * hann)) ** 2 + 1e-12
    modulation_selected = (frequencies >= 0.25) & (frequencies <= 45.0)
    mod_freq = frequencies[modulation_selected]
    mod_power = modulation_power[modulation_selected]
    mod_reference = float(np.mean(mod_power)) + 1e-12
    log_relative = np.log1p(mod_power / mod_reference)
    interpolation_grid = np.linspace(0.25, 45.0, 64)
    feature_values.extend(np.interp(interpolation_grid, mod_freq, log_relative).tolist())

    normalized_power = mod_power / (float(np.sum(mod_power)) + 1e-12)
    centroid = float(np.sum(normalized_power * mod_freq))
    bandwidth = math.sqrt(float(np.sum(normalized_power * (mod_freq - centroid) ** 2)))
    flatness = float(np.exp(np.mean(np.log(mod_power))) / (np.mean(mod_power) + 1e-12))
    entropy = float(-np.sum(normalized_power * np.log(normalized_power + 1e-12)))
    cdf = np.cumsum(normalized_power)
    rolloff = float(mod_freq[min(np.searchsorted(cdf, 0.85), mod_freq.size - 1)])
    feature_values.extend([centroid, bandwidth, flatness, entropy, rolloff])

    band_edges = np.geomspace(0.25, 45.0, 19)
    for low, high in zip(band_edges[:-1], band_edges[1:]):
        feature_values.append(_band_average(mod_freq, mod_power, low, high) / mod_reference)

    peak_indices, _ = scipy_signal.find_peaks(log_relative, distance=2)
    ranked = sorted(peak_indices, key=lambda index: log_relative[index], reverse=True)[:6]
    for rank in range(6):
        if rank < len(ranked):
            index = ranked[rank]
            feature_values.extend([float(mod_freq[index]), float(log_relative[index])])
        else:
            feature_values.extend([0.0, 0.0])

    rotation_candidates = np.array(
        [1 / 2.522, 1 / 1.433, 1 / 0.983, 1 / 0.733, 1 / 0.600, 1 / 0.495, 1 / 0.4326, 1 / 0.397]
    )
    for rotation_hz in rotation_candidates:
        harmonic_score = 0.0
        for harmonic in range(1, 13):
            target = rotation_hz * harmonic
            if target > 45.0:
                break
            harmonic_score += float(np.interp(target, mod_freq, log_relative))
        feature_values.append(harmonic_score / 12.0)

    autocorrelation = scipy_signal.fftconvolve(
        centered_envelope, centered_envelope[::-1], mode="full"
    )[length - 1 :]
    autocorrelation /= abs(float(autocorrelation[0])) + 1e-12
    for rotation_hz in rotation_candidates:
        lag = int(round(sample_rate_hz / rotation_hz))
        radius = max(1, int(round(0.03 * lag)))
        low = max(1, lag - radius)
        high = min(autocorrelation.size, lag + radius + 1)
        feature_values.append(float(np.max(autocorrelation[low:high])) if low < high else 0.0)

    return np.nan_to_num(
        np.asarray(feature_values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )


def aggregate_fixed_features_by_file(
    window_features: np.ndarray,
    labels: np.ndarray,
    sample_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    groups: Dict[str, List[int]] = {}
    for index, sample_id in enumerate(sample_ids):
        groups.setdefault(str(sample_id), []).append(index)
    ordered_ids = list(groups)
    aggregated = []
    targets = []
    for sample_id in ordered_ids:
        indices = groups[sample_id]
        selected = window_features[indices]
        aggregated.append(np.concatenate((selected.mean(0), selected.std(0))))
        targets.append(labels[indices[0]])
    return (
        np.asarray(aggregated, dtype=np.float32),
        np.asarray(targets, dtype=np.int64),
        ordered_ids,
    )


def _augment_waveforms(waveforms: torch.Tensor) -> torch.Tensor:
    batch = waveforms.shape[0]
    gains = torch.empty(batch, 1, 1, device=waveforms.device).uniform_(0.9, 1.1)
    augmented = waveforms * gains
    if torch.rand(()) < 0.7:
        maximum_shift = max(1, waveforms.shape[-1] // 20)
        shifts = torch.randint(-maximum_shift, maximum_shift + 1, (batch,))
        augmented = torch.stack(
            [torch.roll(row, int(shift), dims=-1) for row, shift in zip(augmented, shifts)]
        )
    noise_scale = 0.002 * augmented.std(dim=-1, keepdim=True).clamp_min(1e-4)
    return augmented + torch.randn_like(augmented) * noise_scale


def _make_datasets(data_directory: str):
    records = scan_wav_records(data_directory, "shape")
    train_records, validation_records = split_records(
        records, 0.2, 42, "classification"
    )
    classes = tuple(sorted({str(record.label) for record in records}, key=float))
    class_to_index = {name: index for index, name in enumerate(classes)}
    arguments = dict(
        class_to_index=class_to_index,
        task="classification",
        sequence_length=32768,
        windows_per_file=None,
        window_seconds=4.0,
        window_hop_seconds=2.0,
    )
    return (
        WavWindowDataset(train_records, **arguments),
        WavWindowDataset(validation_records, **arguments),
        classes,
    )


def run_black_box_baseline(
    data_directory: str,
    output_directory: str,
    *,
    epochs: int = 50,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, object]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    train_dataset, validation_dataset, classes = _make_datasets(data_directory)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=RecordingBatchSampler(train_dataset, 6, True, seed),
        generator=torch.Generator().manual_seed(seed + 1),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=RecordingBatchSampler(validation_dataset, 6, False, seed),
        generator=torch.Generator().manual_seed(seed + 2),
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device_object = torch.device(device)
    model = BlackBoxConvNet(len(classes)).to(device_object)
    pool = RecordingAttentionPool(model.output_embedding_dim).to(device_object)
    trainable = list(model.parameters()) + list(pool.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.02
    )
    history = []
    best_objective = None
    best_state = None

    def evaluate():
        model.eval(); pool.eval()
        total_loss = 0.0; total_files = 0; file_correct = 0; window_correct = 0; windows = 0
        with torch.inference_mode():
            for waveforms, targets, sample_ids in validation_loader:
                waveforms = waveforms.to(device_object); targets = targets.to(device_object)
                recording_index, recording_targets = _recording_layout(sample_ids, targets)
                window_logits, embeddings = model.forward_with_embedding(waveforms)
                recording_logits = pool(window_logits, embeddings, recording_index, len(recording_targets))
                loss = F.cross_entropy(recording_logits, recording_targets)
                total_loss += float(loss) * len(recording_targets); total_files += len(recording_targets)
                file_correct += int((recording_logits.argmax(1) == recording_targets).sum())
                window_correct += int((window_logits.argmax(1) == targets).sum()); windows += len(targets)
        return total_loss / total_files, file_correct / total_files, window_correct / windows

    for epoch in range(1, epochs + 1):
        model.train(); pool.train(); running = 0.0; files = 0
        for waveforms, targets, sample_ids in train_loader:
            waveforms = _augment_waveforms(waveforms.to(device_object)); targets = targets.to(device_object)
            recording_index, recording_targets = _recording_layout(sample_ids, targets)
            optimizer.zero_grad(set_to_none=True)
            window_logits, embeddings = model.forward_with_embedding(waveforms)
            recording_logits = pool(window_logits, embeddings, recording_index, len(recording_targets))
            recording_loss = F.cross_entropy(recording_logits, recording_targets)
            window_loss = F.cross_entropy(window_logits, targets)
            loss = recording_loss + 0.5 * window_loss
            loss.backward(); nn.utils.clip_grad_norm_(trainable, 5.0); optimizer.step()
            running += float(loss.detach()) * len(recording_targets); files += len(recording_targets)
        validation_loss, file_accuracy, window_accuracy = evaluate()
        row = dict(epoch=epoch, learning_rate=optimizer.param_groups[0]["lr"], train_loss=running/files, validation_loss=validation_loss, file_accuracy=file_accuracy, window_accuracy=window_accuracy)
        history.append(row)
        objective = (file_accuracy, -validation_loss)
        if best_objective is None or objective > best_objective:
            best_objective = objective
            best_state = dict(model=copy.deepcopy(model.state_dict()), pool=copy.deepcopy(pool.state_dict()), epoch=epoch)
        scheduler.step()
        print(f"[black-box] epoch={epoch} train={row['train_loss']:.4f} val={validation_loss:.4f} window={window_accuracy:.4f} file={file_accuracy:.4f}", flush=True)
        (output / "history.json").write_text(json.dumps(history, indent=2))
    assert best_state is not None
    torch.save(dict(**best_state, classes=classes), output / "best_model.pt")
    result = dict(kind="black_box_raw_waveform", classes=classes, train_files=len(train_dataset.records), validation_files=len(validation_dataset.records), best=max(history, key=lambda row: (row["file_accuracy"], -row["validation_loss"])), parameters=sum(p.numel() for p in trainable))
    (output / "result.json").write_text(json.dumps(result, indent=2))
    return result


def _extract_dataset_features(dataset: WavWindowDataset):
    loader = DataLoader(dataset, batch_size=24, shuffle=False)
    vectors = []; labels = []; sample_ids = []
    for waveforms, targets, ids in loader:
        vectors.extend(
            extract_fixed_window_features(row[0].numpy(), 8192.0)
            for row in waveforms
        )
        labels.extend(targets.numpy().tolist()); sample_ids.extend(str(item) for item in ids)
    return aggregate_fixed_features_by_file(
        np.asarray(vectors), np.asarray(labels), sample_ids
    )


def run_fixed_feature_baseline(
    data_directory: str, output_directory: str, *, seed: int = 42
) -> Dict[str, object]:
    from joblib import dump
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    output = Path(output_directory); output.mkdir(parents=True, exist_ok=True)
    train_dataset, validation_dataset, classes = _make_datasets(data_directory)
    train_x, train_y, train_ids = _extract_dataset_features(train_dataset)
    validation_x, validation_y, validation_ids = _extract_dataset_features(validation_dataset)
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
        print(f"[fixed-ml] {name} cv={scores.mean():.4f} +/- {scores.std():.4f}", flush=True)
    selected_name = max(cv_results, key=lambda name: cv_results[name]["mean"])
    selected = candidates[selected_name]; selected.fit(train_x, train_y)
    train_predictions = selected.predict(train_x); validation_predictions = selected.predict(validation_x)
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
        classes=classes,
        cv_results=cv_results,
    )
    dump(selected, output / "best_model.joblib")
    np.savez_compressed(output / "features.npz", train_x=train_x, train_y=train_y, validation_x=validation_x, validation_y=validation_y)
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(("sample_id", "target", "prediction"))
        for sid, target, prediction in zip(validation_ids, validation_y, validation_predictions): writer.writerow((sid, classes[int(target)], classes[int(prediction)]))
    (output / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[fixed-ml] selected={selected_name} train={result['train_accuracy']:.4f} validation={result['validation_accuracy']:.4f}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("blackbox", "fixed", "both"), default="both")
    parser.add_argument("--data", default="Recordings")
    parser.add_argument("--out", default="baselines/results")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(args.out); root.mkdir(parents=True, exist_ok=True)
    if args.mode in ("blackbox", "both"):
        run_black_box_baseline(args.data, str(root / "black_box_cnn"), epochs=args.epochs, device=args.device, seed=args.seed)
    if args.mode in ("fixed", "both"):
        run_fixed_feature_baseline(args.data, str(root / "fixed_features_ml"), seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
