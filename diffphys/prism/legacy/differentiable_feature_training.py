"""WAV data and monitored three-stage training for the differentiable pipeline."""

import argparse
import copy
import json
import math
import random
import re
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from differentiable_feature_mlp import (
    ARCHITECTURE_VERSION,
    FEATURE_NAMES,
    DifferentiableFeatureMLP,
    TrainingStage,
    randomize_feature_layer_priors,
    set_training_phase,
)


TARGETS = ("shape", "speed", "material", "eccentricity", "defect")
TaskType = Literal["classification", "regression"]
SPEED_GEAR_TO_PERIOD_SECONDS = {
    80: 2.522,
    100: 1.433,
    120: 0.983,
    140: 0.733,
    160: 0.600,
    180: 0.495,
    200: 0.4326,
    220: 0.397,
    240: 0.3536,
}


@dataclass(frozen=True)
class WavRecord:
    path: str
    sample_id: str
    label: object


@dataclass
class TrainingConfig:
    data_directory: str
    target: str
    output_directory: str
    sequence_length: int = 32768
    windows_per_file: Optional[int] = None
    window_seconds: float = 4.0
    window_hop_seconds: float = 2.0
    validation_ratio: float = 0.2
    seed: int = 42
    recordings_per_batch: int = 8
    hidden_dims: Tuple[int, ...] = (64, 64, 64)
    dropout: float = 0.1
    physics_epochs: int = 5
    physics_batch_size: int = 24
    downstream_epochs: int = 100
    upstream_epochs: int = 30
    joint_epochs: int = 10
    upstream_learning_rate_scale: float = 1.0
    upstream_final_learning_rate_scale: float = 0.1
    joint_learning_rate_scale: float = 0.3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    architecture_regularization_weight: float = 1e-2
    physics_regularization_weight: float = 0.5
    window_loss_weight: float = 0.5
    grad_clip: float = 1.0
    device: str = "auto"
    max_files: Optional[int] = None
    initial_checkpoint: Optional[str] = None
    learnable_windows: bool = True
    randomize_upstream_priors: bool = False
    upstream_init_seed: int = 42


@dataclass
class TrainingResult:
    best_model_path: str
    last_model_path: str
    history_path: str
    config_path: str
    history: List[Dict[str, object]]
    class_names: Tuple[str, ...]
    train_file_count: int
    validation_file_count: int


def task_for_target(target: str) -> TaskType:
    if target not in TARGETS:
        raise ValueError(f"Unsupported target {target!r}; expected one of {TARGETS}")
    return "regression" if target == "speed" else "classification"


def parse_wav_label(path: str, target: str) -> object:
    """Parse a task label from the project's WAV naming convention."""

    task_for_target(target)
    stem = Path(path).stem.strip()
    stem = re.sub(r"\([^)]*\)$", "", stem)
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unrecognized WAV label format: {Path(path).name}")
    values = {
        "shape": parts[0],
        "speed": parts[2],
        "material": parts[3],
        "eccentricity": parts[4] if len(parts) >= 5 else "f",
        "defect": parts[5] if len(parts) >= 6 else "f",
    }
    if target != "speed":
        return values[target]
    gear = int(round(float(values["speed"])))
    if gear not in SPEED_GEAR_TO_PERIOD_SECONDS:
        raise ValueError(f"Unknown speed gear {values['speed']!r} in {Path(path).name}")
    return 2.0 * math.pi / SPEED_GEAR_TO_PERIOD_SECONDS[gear]


def parse_physical_targets(
    sample_ids: Sequence[str],
    *,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Return rotation Hz, impact Hz and side-count ratio encoded by filenames."""

    rows: List[Tuple[float, float, float]] = []
    for sample_id in sample_ids:
        stem = re.sub(r"\([^)]*\)$", "", Path(str(sample_id)).name.strip())
        parts = stem.split("_")
        if len(parts) < 3:
            return None
        try:
            side_count = float(parts[0])
            speed_gear = int(round(float(parts[2])))
        except ValueError:
            return None
        period = SPEED_GEAR_TO_PERIOD_SECONDS.get(speed_gear)
        if period is None or side_count <= 0:
            return None
        rotation_hz = 1.0 / period
        rows.append((rotation_hz, side_count * rotation_hz, side_count))
    if not rows:
        return None
    return torch.tensor(rows, dtype=dtype, device=device)


def physics_supervision_loss(
    features: torch.Tensor, sample_ids: Sequence[str]
) -> Optional[torch.Tensor]:
    """Dimensionless auxiliary loss for the three frequency-related features."""

    targets = parse_physical_targets(
        sample_ids, device=features.device, dtype=features.dtype
    )
    if targets is None or targets.shape[0] != features.shape[0]:
        return None
    predictions = features[:, 2:5]
    scales = features.new_tensor((3.0, 30.0, 12.0))
    return nn.functional.smooth_l1_loss(predictions / scales, targets / scales)


def physical_posterior_supervision_loss(
    evidence: torch.Tensor,
    sample_ids: Sequence[str],
    feature_layer,
) -> torch.Tensor:
    """Soft-label cross entropy on explicit Hz and ratio posterior grids."""

    targets = parse_physical_targets(
        sample_ids, device=evidence.device, dtype=evidence.dtype
    )
    if targets is None or targets.shape[0] != evidence.shape[0]:
        raise ValueError("sample IDs do not contain matching physical targets")
    losses = []
    for target_index, name, grid in (
        (0, "rotation", feature_layer.rotation_grid_hz),
        (1, "impact", feature_layer.impact_grid_hz),
        (2, "ratio", feature_layer.ratio_grid),
    ):
        grid = grid.to(device=evidence.device, dtype=evidence.dtype)
        spacing = (grid[1:] - grid[:-1]).median()
        target_distribution = torch.softmax(
            -0.5
            * (
                (grid.unsqueeze(0) - targets[:, target_index].unsqueeze(1))
                / (0.75 * spacing).clamp_min(1e-3)
            ).square(),
            dim=1,
        )
        posterior = evidence[:, feature_layer.posterior_slices[name]].clamp_min(1e-8)
        cross_entropy = -(target_distribution * torch.log(posterior)).sum(dim=1)
        losses.append(cross_entropy.mean() / math.log(float(grid.numel())))
    return torch.stack(losses).mean()


def scan_wav_records(data_directory: str, target: str) -> List[WavRecord]:
    root = Path(data_directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    records: List[WavRecord] = []
    errors: List[str] = []
    for path in sorted(root.rglob("*.wav")):
        try:
            label = parse_wav_label(str(path), target)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        sample_id = path.relative_to(root).with_suffix("").as_posix()
        records.append(WavRecord(str(path), sample_id, label))
    if not records:
        detail = f" First parse error: {errors[0]}" if errors else ""
        raise ValueError(f"No usable WAV files found under {root}.{detail}")
    return records


def _label_sort_key(value: object) -> Tuple[int, object]:
    text = str(value)
    try:
        return (0, float(text))
    except ValueError:
        return (1, text)


def _cosine_learning_rate(
    initial_learning_rate: float,
    final_learning_rate: float,
    epoch: int,
    *,
    total_epochs: int,
    plateau_epochs: int = 0,
) -> float:
    if initial_learning_rate <= 0 or final_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    if total_epochs <= 0 or not 1 <= epoch <= total_epochs:
        raise ValueError("epoch must be within the positive schedule length")
    if not 0 <= plateau_epochs < total_epochs:
        raise ValueError("plateau_epochs must be in [0, total_epochs)")
    if total_epochs == 1:
        return float(initial_learning_rate)
    if plateau_epochs > 0 and epoch <= plateau_epochs:
        return float(initial_learning_rate)
    if plateau_epochs > 0:
        progress = (int(epoch) - plateau_epochs) / float(
            total_epochs - plateau_epochs
        )
    else:
        progress = (int(epoch) - 1) / float(total_epochs - 1)
    return float(
        final_learning_rate
        + 0.5
        * (initial_learning_rate - final_learning_rate)
        * (1.0 + math.cos(math.pi * progress))
    )


def split_records(
    records: Sequence[WavRecord],
    validation_ratio: float,
    seed: int,
    task: TaskType,
) -> Tuple[List[WavRecord], List[WavRecord]]:
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")
    rng = random.Random(seed)
    if task == "regression":
        shuffled = list(records)
        rng.shuffle(shuffled)
        validation_count = max(1, int(round(len(shuffled) * validation_ratio)))
        validation_count = min(validation_count, max(1, len(shuffled) - 1))
        return shuffled[validation_count:], shuffled[:validation_count]

    grouped: Dict[str, List[WavRecord]] = {}
    for record in records:
        grouped.setdefault(str(record.label), []).append(record)
    train: List[WavRecord] = []
    validation: List[WavRecord] = []
    for group in grouped.values():
        rng.shuffle(group)
        count = int(round(len(group) * validation_ratio))
        if len(group) > 1:
            count = min(max(1, count), len(group) - 1)
        else:
            count = 0
        validation.extend(group[:count])
        train.extend(group[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    if not train or not validation:
        raise ValueError("Unable to create non-empty train and validation splits")
    return train, validation


def _read_pcm_wave(path: str) -> Tuple[int, np.ndarray]:
    with wave.open(path, "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        raw = handle.readframes(frame_count)
    if sample_width == 1:
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        values = (values - 128.0) / 128.0
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width {sample_width} bytes: {path}")
    if channels > 1:
        values = values.reshape(-1, channels)
        rms = np.sqrt(np.mean(values.astype(np.float64) ** 2, axis=0))
        values = values[:, int(np.argmax(rms))]
    return sample_rate, np.asarray(values, dtype=np.float32)


def _resample_channels(
    signal: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    if signal.ndim == 1:
        signal = signal.reshape(1, -1)
    source_rate = int(source_rate)
    target_rate = int(target_rate)
    if source_rate == target_rate:
        return np.asarray(signal, dtype=np.float32)
    divisor = math.gcd(source_rate, target_rate)
    rows = [
        resample_poly(
            row,
            up=target_rate // divisor,
            down=source_rate // divisor,
            window=("kaiser", 8.6),
        ).astype(np.float32)
        for row in signal
    ]
    return np.stack(rows, axis=0)


def collate_audio_batch(batch):
    waveforms, targets, sample_ids, lengths = zip(*batch)
    max_channels = max(int(item.shape[0]) for item in waveforms)
    max_time = max(int(item.shape[-1]) for item in waveforms)
    padded = []
    channel_masks = []
    for wave in waveforms:
        channels, time = int(wave.shape[0]), int(wave.shape[-1])
        canvas = wave.new_zeros(max_channels, max_time)
        canvas[:channels, :time] = wave
        padded.append(canvas)
        mask = torch.zeros(max_channels, dtype=torch.bool)
        mask[:channels] = True
        channel_masks.append(mask)
    return (
        torch.stack(padded),
        torch.stack(targets),
        list(sample_ids),
        torch.tensor(lengths, dtype=torch.long),
        torch.stack(channel_masks),
    )


class WavWindowDataset(Dataset):
    """Deterministic fixed windows that retain absolute waveform amplitude."""

    def __init__(
        self,
        records: Sequence[WavRecord],
        class_to_index: Optional[Dict[str, int]],
        task: TaskType,
        sequence_length: int,
        windows_per_file: Optional[int],
        window_seconds: float,
        window_hop_seconds: Optional[float] = None,
        full_recording: bool = False,
    ) -> None:
        if sequence_length < 8:
            raise ValueError("sequence_length must be at least 8")
        if windows_per_file is not None and windows_per_file <= 0:
            raise ValueError("windows_per_file must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if (
            not full_recording
            and windows_per_file is None
            and (window_hop_seconds is None or window_hop_seconds <= 0)
        ):
            raise ValueError("window_hop_seconds must be positive in automatic mode")
        self.records = list(records)
        self.class_to_index = class_to_index or {}
        self.task = task
        self.sequence_length = int(sequence_length)
        self.windows_per_file = (
            int(windows_per_file) if windows_per_file is not None else None
        )
        self.window_seconds = float(window_seconds)
        self.window_hop_seconds = (
            float(window_hop_seconds) if window_hop_seconds is not None else None
        )
        self.full_recording = bool(full_recording)
        self._recording_cache: Dict[int, Tuple[int, np.ndarray]] = {}
        self.entries: List[Tuple[int, int, Optional[float]]] = []
        for record_index, record in enumerate(self.records):
            if self.full_recording:
                self.entries.append((record_index, 0, 0.0))
            elif self.windows_per_file is not None:
                self.entries.extend(
                    (record_index, window_index, None)
                    for window_index in range(self.windows_per_file)
                )
            else:
                self.entries.extend(
                    (record_index, window_index, start_seconds)
                    for window_index, start_seconds in enumerate(
                        self._automatic_window_starts(record.path)
                    )
                )

    def _automatic_window_starts(self, path: str) -> List[float]:
        with wave.open(path, "rb") as handle:
            duration = handle.getnframes() / float(handle.getframerate())
        if duration <= self.window_seconds:
            return [0.0]
        margin = min(0.5, max(0.0, (duration - self.window_seconds) / 2.0))
        last_start = max(margin, duration - margin - self.window_seconds)
        starts: List[float] = []
        start = margin
        assert self.window_hop_seconds is not None
        while start <= last_start + 1e-9:
            starts.append(start)
            start += self.window_hop_seconds
        if not starts or last_start - starts[-1] > 1e-6:
            starts.append(last_start)
        return starts

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def cached_recording_count(self) -> int:
        return len(self._recording_cache)

    def _load_resampled_recording(
        self, record_index: int
    ) -> Tuple[int, np.ndarray]:
        cached = self._recording_cache.get(record_index)
        if cached is not None:
            return cached
        source_rate, signal = _read_pcm_wave(self.records[record_index].path)
        target_rate = max(1, int(round(self.sequence_length / self.window_seconds)))
        resampled = _resample_channels(signal, source_rate, target_rate)
        cached = (target_rate, resampled)
        self._recording_cache[record_index] = cached
        return cached

    def _extract_window(
        self,
        signal: np.ndarray,
        sample_rate: int,
        window_index: int,
        start_seconds: Optional[float],
    ) -> np.ndarray:
        target_samples = max(1, int(round(self.window_seconds * sample_rate)))
        if signal.ndim == 1:
            signal = signal.reshape(1, -1)
        if signal.shape[-1] <= target_samples:
            window_values = signal
        else:
            available = signal.shape[-1] - target_samples
            if start_seconds is not None:
                start = int(round(start_seconds * sample_rate))
            else:
                assert self.windows_per_file is not None
                # Fixed-count compatibility mode distributes windows through
                # the central 80 percent of each recording.
                fraction = (window_index + 0.5) / self.windows_per_file
                start = int(round(available * (0.1 + 0.8 * fraction)))
            start = min(max(0, start), available)
            window_values = signal[:, start : start + target_samples]
        if window_values.shape[-1] == 0:
            window_values = np.zeros((signal.shape[0], 1), dtype=np.float32)
        target_rate = max(1, int(round(self.sequence_length / self.window_seconds)))
        resampled = _resample_channels(window_values, sample_rate, target_rate)
        if resampled.shape[-1] != self.sequence_length:
            old_axis = np.linspace(0.0, 1.0, resampled.shape[-1], dtype=np.float32)
            new_axis = np.linspace(0.0, 1.0, self.sequence_length, dtype=np.float32)
            resampled = np.stack(
                [
                    np.interp(new_axis, old_axis, row).astype(np.float32)
                    for row in resampled
                ],
                axis=0,
            )
        return resampled

    def __getitem__(self, index: int):
        record_index, window_index, start_seconds = self.entries[index]
        record = self.records[record_index]
        sample_rate, signal = self._load_resampled_recording(record_index)
        if self.full_recording:
            values = np.asarray(signal, dtype=np.float32)
            if values.ndim == 1:
                values = values.reshape(1, -1)
        else:
            values = self._extract_window(
                signal, sample_rate, window_index, start_seconds
            )
        inputs = torch.from_numpy(np.asarray(values, dtype=np.float32))
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)
        if self.task == "classification":
            target = torch.tensor(
                self.class_to_index[str(record.label)], dtype=torch.long
            )
        else:
            target = torch.tensor(float(record.label), dtype=torch.float32)
        return inputs, target, record.sample_id, int(inputs.shape[-1])


class RecordingBatchSampler(Sampler[List[int]]):
    """Batch complete recordings so differentiable window pooling is valid."""

    def __init__(
        self,
        dataset: WavWindowDataset,
        recordings_per_batch: int,
        shuffle: bool,
        seed: int,
    ) -> None:
        if recordings_per_batch <= 0:
            raise ValueError("recordings_per_batch must be positive")
        self.dataset = dataset
        self.recordings_per_batch = int(recordings_per_batch)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.indices_by_recording: List[List[int]] = [
            [] for _ in dataset.records
        ]
        for entry_index, (record_index, _, _) in enumerate(dataset.entries):
            self.indices_by_recording[record_index].append(entry_index)

    def __iter__(self):
        recording_indices = list(range(len(self.indices_by_recording)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(recording_indices)
        self.epoch += 1
        for start in range(0, len(recording_indices), self.recordings_per_batch):
            batch_recordings = recording_indices[
                start : start + self.recordings_per_batch
            ]
            yield [
                entry_index
                for record_index in batch_recordings
                for entry_index in self.indices_by_recording[record_index]
            ]

    def __len__(self) -> int:
        return math.ceil(len(self.indices_by_recording) / self.recordings_per_batch)


def _expand_analysis_windows(
    model: DifferentiableFeatureMLP,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    sample_ids: Sequence[str],
    lengths: Optional[torch.Tensor],
    channel_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Optional[torch.Tensor]]:
    if lengths is None:
        lengths = torch.full(
            (inputs.shape[0],),
            inputs.shape[-1],
            device=inputs.device,
            dtype=torch.long,
        )
    frames, frame_mask = model.feature_layer.analysis_windows(inputs, lengths)
    batch, count, channels, time = frames.shape
    flat = frames.reshape(batch * count, channels, time)
    keep = frame_mask.reshape(batch * count)
    flat = flat[keep]
    expanded_ids: List[str] = []
    expanded_targets = []
    expanded_masks = []
    for index, sample_id in enumerate(sample_ids):
        kept = int(frame_mask[index].sum().item())
        expanded_ids.extend([str(sample_id)] * kept)
        expanded_targets.append(targets[index : index + 1].repeat(kept, *([1] * (targets.ndim - 1))))
        if channel_mask is not None:
            expanded_masks.append(channel_mask[index : index + 1].expand(kept, -1))
    expanded_mask = torch.cat(expanded_masks, dim=0) if expanded_masks else None
    return flat, torch.cat(expanded_targets, dim=0), expanded_ids, expanded_mask


def _prepare_waveform_batch(
    model: DifferentiableFeatureMLP,
    batch: Sequence[object],
    device: torch.device,
    task: TaskType,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Optional[torch.Tensor]]:
    inputs, targets = _move_batch(batch, device, task)
    sample_ids = list(batch[2]) if len(batch) >= 3 else []
    lengths = batch[3].to(device) if len(batch) >= 4 and torch.is_tensor(batch[3]) else None
    channel_mask = batch[4].to(device) if len(batch) >= 5 else None
    if getattr(model.feature_layer, "use_learnable_windows", False):
        inputs, targets, sample_ids, channel_mask = _expand_analysis_windows(
            model, inputs, targets, sample_ids, lengths, channel_mask
        )
    return inputs, targets, sample_ids, channel_mask


def _move_batch(
    batch: Sequence[object], device: torch.device, task: TaskType
) -> Tuple[torch.Tensor, torch.Tensor]:
    inputs = batch[0].to(device)
    targets = batch[1].to(device)
    if task == "regression" and targets.ndim == 1:
        targets = targets.unsqueeze(1)
    return inputs, targets


def aggregate_predictions_by_id(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    sample_ids: Sequence[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Average window predictions while retaining one target per recording."""

    if predictions.shape[0] != targets.shape[0] or len(sample_ids) != predictions.shape[0]:
        raise ValueError("predictions, targets and sample_ids must have equal length")
    grouped_indices: Dict[str, List[int]] = {}
    for index, sample_id in enumerate(sample_ids):
        grouped_indices.setdefault(str(sample_id), []).append(index)
    aggregated_predictions = torch.stack(
        [predictions[indices].mean(dim=0) for indices in grouped_indices.values()]
    )
    aggregated_targets = torch.stack(
        [targets[indices[0]] for indices in grouped_indices.values()]
    )
    return aggregated_predictions, aggregated_targets


def _recording_layout(
    sample_ids: Sequence[str], targets: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    id_to_index: Dict[str, int] = {}
    recording_index: List[int] = []
    first_target_indices: List[int] = []
    for window_index, sample_id in enumerate(sample_ids):
        key = str(sample_id)
        if key not in id_to_index:
            id_to_index[key] = len(id_to_index)
            first_target_indices.append(window_index)
        recording_index.append(id_to_index[key])
    return (
        torch.tensor(recording_index, dtype=torch.long, device=targets.device),
        targets[first_target_indices],
    )


def _evaluate_with_features(
    model: DifferentiableFeatureMLP,
    loader: DataLoader,
    criterion: nn.Module,
    task: TaskType,
    device: torch.device,
    recording_level: bool = False,
) -> Tuple[
    float,
    str,
    float,
    str,
    float,
    Dict[str, float],
    Dict[str, float],
]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_predictions: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    all_features: List[torch.Tensor] = []
    all_sample_ids: List[str] = []
    all_file_predictions: List[torch.Tensor] = []
    all_file_targets: List[torch.Tensor] = []
    generated_id = 0
    with torch.no_grad():
        for batch in loader:
            inputs, targets, sample_ids, channel_mask = _prepare_waveform_batch(
                model, batch, device, task
            )
            if recording_level:
                if not sample_ids:
                    raise ValueError("recording-level evaluation requires sample IDs")
                recording_index, recording_targets = _recording_layout(
                    sample_ids, targets
                )
                recording_predictions, predictions, features = (
                    model.forward_recordings(
                        inputs,
                        recording_index=recording_index,
                        recording_count=int(recording_targets.shape[0]),
                        return_features=True,
                        channel_mask=channel_mask,
                    )
                )
                loss = criterion(recording_predictions, recording_targets)
                count = int(recording_targets.shape[0])
                all_file_predictions.append(recording_predictions.cpu())
                all_file_targets.append(recording_targets.cpu())
            else:
                predictions, features = model(
                    inputs, return_features=True, channel_mask=channel_mask
                )
                loss = criterion(predictions, targets)
                count = int(inputs.shape[0])
            total_loss += float(loss.item()) * count
            total_examples += count
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            all_features.append(features.cpu())
            if sample_ids:
                all_sample_ids.extend(str(item) for item in sample_ids)
            else:
                all_sample_ids.extend(
                    f"window-{index}"
                    for index in range(generated_id, generated_id + count)
                )
                generated_id += count
    if total_examples == 0:
        raise ValueError("validation_loader produced no examples")
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    features = torch.cat(all_features)
    if recording_level:
        file_predictions = torch.cat(all_file_predictions)
        file_targets = torch.cat(all_file_targets)
    else:
        file_predictions, file_targets = aggregate_predictions_by_id(
            predictions, targets, all_sample_ids
        )
    if task == "classification":
        metric_name = "accuracy"
        metric = float((predictions.argmax(dim=1) == targets).float().mean().item())
        file_metric_name = "file_accuracy"
        file_metric = float(
            (file_predictions.argmax(dim=1) == file_targets).float().mean().item()
        )
    else:
        metric_name = "mae"
        metric = float((predictions - targets).abs().mean().item())
        file_metric_name = "file_mae"
        file_metric = float((file_predictions - file_targets).abs().mean().item())
    means = {
        name: float(features[:, index].mean().item())
        for index, name in enumerate(FEATURE_NAMES)
    }
    stds = {
        name: float(features[:, index].std(unbiased=False).item())
        for index, name in enumerate(FEATURE_NAMES)
    }
    return (
        total_loss / total_examples,
        metric_name,
        metric,
        file_metric_name,
        file_metric,
        means,
        stds,
    )


def _cache_feature_batches(
    model: DifferentiableFeatureMLP,
    loader: DataLoader,
    task: TaskType,
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]]:
    model.feature_layer.eval()
    cached: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]] = []
    with torch.no_grad():
        for batch in loader:
            inputs, targets, sample_ids, channel_mask = _prepare_waveform_batch(
                model, batch, device, task
            )
            features, evidence = model.feature_layer.forward_with_evidence(
                inputs, channel_mask=channel_mask
            )
            cached.append(
                (features.cpu(), evidence.cpu(), targets.cpu(), sample_ids)
            )
    return cached


def _evaluate_cached_features(
    model: DifferentiableFeatureMLP,
    cached_batches: Sequence[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]
    ],
    criterion: nn.Module,
    task: TaskType,
    device: torch.device,
    recording_level: bool,
):
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_predictions: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    all_features: List[torch.Tensor] = []
    all_sample_ids: List[str] = []
    all_file_predictions: List[torch.Tensor] = []
    all_file_targets: List[torch.Tensor] = []
    with torch.no_grad():
        for cached_features, cached_evidence, cached_targets, sample_ids in cached_batches:
            features = cached_features.to(device)
            evidence = cached_evidence.to(device)
            targets = cached_targets.to(device)
            if recording_level:
                recording_index, recording_targets = _recording_layout(
                    sample_ids, targets
                )
                recording_predictions, predictions = (
                    model.forward_feature_recordings(
                        features,
                        recording_index,
                        int(recording_targets.shape[0]),
                        evidence=evidence,
                        return_window_logits=True,
                    )
                )
                loss = criterion(recording_predictions, recording_targets)
                count = int(recording_targets.shape[0])
                all_file_predictions.append(recording_predictions.cpu())
                all_file_targets.append(recording_targets.cpu())
            else:
                predictions = model.forward_feature_vectors(features, evidence)
                loss = criterion(predictions, targets)
                count = int(targets.shape[0])
            total_loss += float(loss.item()) * count
            total_examples += count
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            all_features.append(cached_features)
            all_sample_ids.extend(sample_ids)
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    features = torch.cat(all_features)
    if recording_level:
        file_predictions = torch.cat(all_file_predictions)
        file_targets = torch.cat(all_file_targets)
    else:
        generated_ids = all_sample_ids or [
            f"window-{index}" for index in range(predictions.shape[0])
        ]
        file_predictions, file_targets = aggregate_predictions_by_id(
            predictions, targets, generated_ids
        )
    if task == "classification":
        metric_name = "accuracy"
        metric = float((predictions.argmax(1) == targets).float().mean())
        file_metric_name = "file_accuracy"
        file_metric = float(
            (file_predictions.argmax(1) == file_targets).float().mean()
        )
    else:
        metric_name = "mae"
        metric = float((predictions - targets).abs().mean())
        file_metric_name = "file_mae"
        file_metric = float((file_predictions - file_targets).abs().mean())
    means = {
        name: float(features[:, index].mean())
        for index, name in enumerate(FEATURE_NAMES)
    }
    stds = {
        name: float(features[:, index].std(unbiased=False))
        for index, name in enumerate(FEATURE_NAMES)
    }
    return (
        total_loss / total_examples,
        metric_name,
        metric,
        file_metric_name,
        file_metric,
        means,
        stds,
    )


def _model_config(model: DifferentiableFeatureMLP) -> Dict[str, object]:
    return {
        "architecture_version": ARCHITECTURE_VERSION,
        "out_dim": model.out_dim,
        "hidden_dims": list(model.hidden_dims),
        "dropout": model.dropout,
        "sample_rate_hz": model.feature_layer.sample_rate_hz,
        "feature_normalization": "physical_asinh_affine",
        "semantic_evidence_dim": model.feature_layer.semantic_evidence_dim,
        "semantic_evidence": "rotation_impact_ratio_posteriors",
    }


def _feature_normalization_state(
    model: DifferentiableFeatureMLP,
) -> Dict[str, object]:
    normalizer = model.feature_normalizer
    return {
        "kind": "physical_asinh_affine",
        "scales": {
            name: float(normalizer.scales[index].detach().cpu())
            for index, name in enumerate(FEATURE_NAMES)
        },
        "weight": {
            name: float(normalizer.weight[index].detach().cpu())
            for index, name in enumerate(FEATURE_NAMES)
        },
        "bias": {
            name: float(normalizer.bias[index].detach().cpu())
            for index, name in enumerate(FEATURE_NAMES)
        },
    }


RESIDUAL_PARAMETER_NAMES = frozenset(
    {
        "spectral_residual_weights",
        "spectral_residual_bias",
        "residual_strength_raw",
    }
)


def _parameter_groups(
    model: DifferentiableFeatureMLP,
) -> Dict[str, Dict[str, nn.Parameter]]:
    groups: Dict[str, Dict[str, nn.Parameter]] = {
        "pipeline": {},
        "spectral_residual": {},
        "reader": {},
    }
    for name, parameter in model.feature_layer.named_parameters():
        bucket = (
            "spectral_residual" if name in RESIDUAL_PARAMETER_NAMES else "pipeline"
        )
        groups[bucket][f"feature_layer.{name}"] = parameter
    for module_name in (
        "feature_normalizer",
        "evidence_normalizer",
        "mlp",
        "classifier",
        "evidence_pool",
    ):
        module = getattr(model, module_name)
        for name, parameter in module.named_parameters():
            groups["reader"][f"{module_name}.{name}"] = parameter
    return groups


def _clone_parameter_groups(
    model: DifferentiableFeatureMLP,
) -> Dict[str, Dict[str, torch.Tensor]]:
    return {
        group: {
            name: parameter.detach().cpu().clone()
            for name, parameter in parameters.items()
        }
        for group, parameters in _parameter_groups(model).items()
    }


def _module_parameter_stats(
    model: DifferentiableFeatureMLP,
    initial_groups: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, Dict[str, float | int]]:
    stats: Dict[str, Dict[str, float | int]] = {}
    for group, parameters in _parameter_groups(model).items():
        initial = initial_groups[group]
        current_sq = 0.0
        delta_sq = 0.0
        initial_sq = 0.0
        n_params = 0
        for name, parameter in parameters.items():
            current = parameter.detach().float().cpu()
            start = initial[name].float()
            current_sq += float(current.square().sum())
            delta_sq += float((current - start).square().sum())
            initial_sq += float(start.square().sum())
            n_params += int(current.numel())
        initial_l2 = math.sqrt(initial_sq)
        stats[group] = {
            "n_params": n_params,
            "l2_norm": math.sqrt(current_sq),
            "delta_l2_from_init": math.sqrt(delta_sq),
            "relative_l2_from_init": math.sqrt(delta_sq) / (initial_l2 + 1e-12),
        }
    return stats


def _probe_stats(grad: Optional[torch.Tensor], n_params: int, trainable: bool) -> Dict[str, object]:
    if grad is None or not trainable:
        return {
            "n_params": int(n_params),
            "trainable": bool(trainable),
            "has_grad": False,
            "grad_l2": 0.0,
            "mean_abs": 0.0,
            "frac_exact_zero": 1.0,
        }
    flat = grad.detach().float().reshape(-1)
    return {
        "n_params": int(flat.numel()),
        "trainable": True,
        "has_grad": True,
        "grad_l2": float(flat.square().sum().sqrt().item()),
        "mean_abs": float(flat.abs().mean().item()),
        "frac_exact_zero": float((flat == 0).float().mean().item()),
    }


def collect_gradient_probes(
    model: DifferentiableFeatureMLP,
) -> Dict[str, Dict[str, object]]:
    """Per-tensor and per-key-slice gradient norms. Frozen items stay at zero."""

    layer = model.feature_layer
    probes: Dict[str, Dict[str, object]] = {}

    def add(
        probe_id: str,
        meaning_zh: str,
        family: str,
        parameter: nn.Parameter,
        index: object = None,
    ) -> None:
        trainable = bool(parameter.requires_grad)
        grad = parameter.grad
        if index is not None and grad is not None:
            grad = grad[index]
            n_params = int(grad.numel())
        else:
            n_params = int(parameter.numel()) if index is None else int(parameter[index].numel())
        stats = _probe_stats(grad, n_params, trainable)
        stats["meaning_zh"] = meaning_zh
        stats["family"] = family
        probes[probe_id] = stats

    add("analysis_window", "分析窗长 d。决定一帧多长；只在 joint 阶段允许训练，upstream 里被冻住。", "关键旋钮", layer.analysis_windows.duration_raw)
    add("soft_threshold", "波形软阈值。压低很小的样本，避免噪声进包络和频谱。", "关键旋钮", layer.threshold_raw)
    add("threshold_sharpness", "软阈值的陡峭程度。越大越接近硬截断。", "其他前端", layer.threshold_sharpness_raw)
    add("peak_temperature", "时域峰值读出的温度。温度越低，峰值越集中在少数采样点。", "其他前端", layer.peak_temperature_raw)
    add("spectral_peak_temperature", "转频和冲击两条频谱峰值的温度，合在一起看。", "其他前端", layer.spectral_peak_temperature_raw)
    add("spectral_peak_temperature_rotation", "转频谱峰温度。只作用于转频那一段的软峰值。", "关键旋钮", layer.spectral_peak_temperature_raw, 0)
    add("spectral_peak_temperature_impact", "冲击谱峰温度。只作用于冲击频率那一段的软峰值。", "关键旋钮", layer.spectral_peak_temperature_raw, 1)
    carrier_names = ("窄带", "中带", "宽带")
    for index, label in enumerate(carrier_names):
        add(f"carrier_center_{index}", f"3 kHz 载波第 {index} 路（{label}）的中心频率。被限制在 2950–3050 Hz。", "关键旋钮", layer.filter_centers_raw, index)
        add(f"carrier_bandwidth_{index}", f"3 kHz 载波第 {index} 路（{label}）的带宽。", "关键旋钮", layer.filter_bandwidths_raw, index)
    add("carrier_transition", "三路载波滤波器之间的频率过渡宽度。", "关键旋钮", layer.filter_transition_raw)
    logit_names = (("narrow", "窄带"), ("medium", "中带"), ("wide", "宽带"))
    for index, (key, label) in enumerate(logit_names):
        add(f"carrier_logit_{key}", f"载波混合里「{label}」这一支的 logit。三支 softmax 后决定用哪一种带宽。设计初始化偏向中带。", "关键旋钮", layer.filterbank_logits, index)
    env_names = (("hilbert", "希尔伯特包络"), ("rectified", "整流低通"), ("local_rms", "局部均方根"))
    for index, (key, label) in enumerate(env_names):
        add(f"envelope_logit_{key}", f"包络算子里「{label}」的 logit。设计初始化偏向希尔伯特包络。", "关键旋钮", layer.envelope_logits, index)
    transient_names = (("difference", "一阶差分"), ("highpass", "包络高通"), ("difference_rms", "差分均方根"))
    for index, (key, label) in enumerate(transient_names):
        add(f"transient_logit_{key}", f"瞬态算子里「{label}」的 logit。", "关键旋钮", layer.transient_logits, index)
    for index, cutoff in enumerate(("希尔伯特支路", "整流支路", "局部均方根支路")):
        add(f"envelope_cutoff_{index}", f"包络低通截止频率，对应{cutoff}。", "关键旋钮", layer.envelope_cutoffs_raw, index)
    add("envelope_transition", "包络低通过渡带宽度。", "其他前端", layer.envelope_transition_raw)
    add("detrend_cutoff", "去趋势高通的截止频率。拿掉极慢的漂移。", "其他前端", layer.detrend_cutoff_raw)
    add("rotation_low", "转频搜索带的下沿。和转频上沿一起圈出转频该出现的赫兹范围。", "关键旋钮", layer.modulation_low_raw)
    add("rotation_high", "转频搜索带的上沿。", "关键旋钮", layer.rotation_high_raw)
    add("impact_low", "冲击频率搜索带的下沿。", "关键旋钮", layer.impact_low_raw)
    add("modulation_high", "冲击/调制搜索带的上沿，也是冲击频率的高频边界。", "关键旋钮", layer.modulation_high_raw)
    add("modulation_transition", "转频、冲击频带边缘的过渡宽度。", "其他前端", layer.modulation_transition_raw)
    add("modulation_gamma", "频谱加权的幂指数。改变高峰和低峰谁更被强调。", "关键旋钮", layer.modulation_gamma_raw)
    add("modulation_bias", "冲击频率读出的频率偏置。让估计系统性偏高或偏低。", "关键旋钮", layer.modulation_bias_raw)
    add("modulation_band_center", "调制深度用的带通中心。", "其他前端", layer.band_center_raw)
    add("modulation_band_width", "调制深度用的带通宽度。", "其他前端", layer.band_width_raw)
    add("frequency_readout_rotation", "转频在「软峰值」和「谱质心」之间的混合 logit。", "关键旋钮", layer.frequency_readout_logits, 0)
    add("frequency_readout_impact", "冲击频率在「软峰值」和「谱质心」之间的混合 logit。", "关键旋钮", layer.frequency_readout_logits, 1)
    feature_zh = {
        "rms_energy": "均方根能量",
        "crest_factor": "峰值因子",
        "rotation_frequency_hz": "转频",
        "impact_frequency_hz": "冲击频率",
        "impact_rotation_ratio": "冲击/转频比",
        "modulation_depth": "调制深度",
        "transient_strength": "瞬态强度",
        "modulation_flatness": "调制平坦度",
    }
    for index, feature in enumerate(FEATURE_NAMES):
        label = feature_zh[feature]
        add(
            f"route_{feature}",
            f"特征「{label}」在信号、包络、瞬态三条算子之间的路由 logit。决定这个标量主要听哪条路。",
            "路由",
            layer.semantic_route_logits,
            index,
        )
        add(
            f"residual_strength_{feature}",
            f"特征「{label}」上频谱残差的强度。强度乘上残差谱之后，才加到物理公式的输出上。",
            "残差",
            layer.residual_strength_raw,
            index,
        )
    add("spectral_band_centers", "16 个软频带的中心。给模板和残差提供频谱坐标，不是某一条物理边。", "其他前端", layer.spectral_band_centers_raw)
    add("spectral_band_widths", "16 个软频带的倍频程宽度。", "其他前端", layer.spectral_band_widths_raw)
    add("spectral_residual_weights", "频谱残差权重。对 8 个特征、3 个算子、16 个频带的可学习修正；初始化为 0。", "残差", layer.spectral_residual_weights)
    add("spectral_residual_bias", "频谱残差的每个特征一个偏置。", "残差", layer.spectral_residual_bias)
    add("rotation_posterior_operator", "转频后验在信号、包络、瞬态三种谱之间的混合 logit。", "后验", layer.rotation_posterior_operator_logits)
    add("impact_posterior_operator", "冲击后验在信号、包络、瞬态三种谱之间的混合 logit。", "后验", layer.impact_posterior_operator_logits)
    evidence_names = (("direct", "直接寻峰"), ("harmonic", "谐波梳"), ("template", "可学习模板"))
    for index, (key, label) in enumerate(evidence_names):
        add(f"rotation_evidence_{key}", f"转频后验里「{label}」这一支证据的 logit。三支加起来决定后验听谁。", "后验", layer.rotation_evidence_route_logits, index)
        add(f"impact_evidence_{key}", f"冲击后验里「{label}」这一支证据的 logit。", "后验", layer.impact_evidence_route_logits, index)
    add("harmonic_weight_logits", "转频谐波梳里各次谐波的权重 logit。", "后验", layer.harmonic_weight_logits)
    kernel_names = ("转频", "冲击", "比值")
    for index, label in enumerate(kernel_names):
        add(f"posterior_kernel_{index}", f"{label}后验把谱分数摊到频率网格上时用的核宽度。", "后验", layer.posterior_kernel_width_raw, index)
    add("posterior_temperature_rotation", "转频后验的温度。越低，概率越集中在一个赫兹附近。", "后验", layer.posterior_temperature_raw, 0)
    add("posterior_temperature_impact", "冲击后验的温度。", "后验", layer.posterior_temperature_raw, 1)
    add("rotation_template_weights", "转频可学习谱模板。和直接寻峰、谐波梳并列的第三条证据；初始化为全 0，参数量 1152。", "模板", layer.rotation_template_weights)
    add("impact_template_weights", "冲击可学习谱模板。初始化为全 0，参数量 2304。", "模板", layer.impact_template_weights)
    add("ratio_template_weights", "冲击/转频比的可学习谱模板。初始化为全 0，参数量 1536。", "模板", layer.ratio_template_weights)
    add("ratio_template_strength", "比值模板混进比值后验时的强度。", "模板", layer.ratio_template_strength_raw)
    add("ratio_kernel_width", "比值后验的核宽度。", "后验", layer.ratio_kernel_width_raw)
    reader_modules = (
        ("reader_feature_normalizer", "8 个物理标量的归一化仿射层。downstream 和 joint 才训练。", model.feature_normalizer),
        ("reader_evidence_normalizer", "104 维后验证据的归一化仿射层。", model.evidence_normalizer),
        ("reader_mlp", "下游 MLP 本体。读 8+104 维，不直接看波形。", model.mlp),
        ("reader_classifier", "MLP 后面的分类头。输出形状类别。", model.classifier),
        ("reader_pool", "把同一条录音里多个窗的证据收成一个文件级判断。", model.evidence_pool),
    )
    for probe_id, meaning, module in reader_modules:
        grads = []
        trainable_any = False
        n_params = 0
        missing = False
        for parameter in module.parameters():
            n_params += int(parameter.numel())
            trainable_any = trainable_any or bool(parameter.requires_grad)
            if parameter.requires_grad and parameter.grad is not None:
                grads.append(parameter.grad.detach().float().reshape(-1))
            elif parameter.requires_grad and parameter.grad is None:
                missing = True
        if not trainable_any or not grads or missing and not grads:
            stats = _probe_stats(None, n_params, trainable_any)
        else:
            stats = _probe_stats(torch.cat(grads), n_params, True)
        stats["meaning_zh"] = meaning
        stats["family"] = "读头"
        probes[probe_id] = stats
    return probes


def _accumulate_gradient_probes(
    totals: Dict[str, Dict[str, float]],
    batch: Dict[str, Dict[str, object]],
) -> None:
    for probe_id, stats in batch.items():
        slot = totals.setdefault(
            probe_id,
            {"grad_l2": 0.0, "mean_abs": 0.0, "frac_exact_zero": 0.0, "batches": 0.0},
        )
        slot["grad_l2"] += float(stats["grad_l2"])
        slot["mean_abs"] += float(stats["mean_abs"])
        slot["frac_exact_zero"] += float(stats["frac_exact_zero"])
        slot["batches"] += 1.0


def _finalize_gradient_probes(
    totals: Dict[str, Dict[str, float]],
    example: Dict[str, Dict[str, object]],
) -> Dict[str, Dict[str, object]]:
    finalized: Dict[str, Dict[str, object]] = {}
    for probe_id, stats in example.items():
        slot = totals.get(probe_id, {"grad_l2": 0.0, "mean_abs": 0.0, "frac_exact_zero": 0.0, "batches": 0.0})
        batches = max(float(slot["batches"]), 1.0)
        finalized[probe_id] = {
            "meaning_zh": stats["meaning_zh"],
            "family": stats["family"],
            "n_params": stats["n_params"],
            "trainable": stats["trainable"],
            "has_grad": stats["has_grad"],
            "grad_l2": slot["grad_l2"] / batches,
            "mean_abs": slot["mean_abs"] / batches,
            "frac_exact_zero": slot["frac_exact_zero"] / batches,
        }
    return finalized


def train_with_monitor(
    *,
    model: DifferentiableFeatureMLP,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    schedule: Sequence[TrainingStage],
    task: TaskType,
    class_names: Sequence[str],
    output_directory: str,
    learning_rate: float,
    weight_decay: float = 1e-4,
    architecture_regularization_weight: float = 1e-2,
    physics_regularization_weight: float = 0.5,
    window_loss_weight: float = 0.5,
    grad_clip: float = 1.0,
    device: str | torch.device = "cpu",
    callback: Optional[Callable[[Dict[str, object]], None]] = None,
    recording_level: bool = False,
    physics_train_loader: Optional[DataLoader] = None,
    phase_learning_rate_scales: Optional[Dict[str, float]] = None,
    phase_final_learning_rate_scales: Optional[Dict[str, float]] = None,
    phase_learning_rate_plateau_epochs: Optional[Dict[str, int]] = None,
) -> TrainingResult:
    """Train and emit one complete, JSON-ready convergence snapshot per epoch."""

    if (
        architecture_regularization_weight < 0
        or physics_regularization_weight < 0
        or window_loss_weight < 0
    ):
        raise ValueError("regularization weights must be non-negative")

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    best_model_path = output / "best_model.pt"
    last_model_path = output / "last_model.pt"
    history_path = output / "history.json"
    config_path = output / "model_config.json"
    device_object = torch.device(device)
    model.to(device_object)
    initial_parameter_groups = _clone_parameter_groups(model)
    history: List[Dict[str, object]] = []
    best_objective: Optional[Tuple[float, float]] = None
    global_epoch = 0

    for stage in schedule:
        set_training_phase(model, stage.phase)
        learning_rate_scale = float(
            (phase_learning_rate_scales or {}).get(stage.phase, 1.0)
        )
        if learning_rate_scale <= 0:
            raise ValueError("phase learning-rate scales must be positive")
        optimizer = _make_phase_optimizer(
            model,
            learning_rate=learning_rate * learning_rate_scale,
            weight_decay=weight_decay,
        )
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        cached_train_batches = None
        cached_validation_batches = None
        if stage.phase == "downstream":
            cached_train_batches = _cache_feature_batches(
                model, train_loader, task, device_object
            )
            cached_validation_batches = _cache_feature_batches(
                model, validation_loader, task, device_object
            )
        stage_best_objective: Optional[Tuple[float, float]] = None
        stage_best_state = None
        for phase_epoch in range(1, stage.epochs + 1):
            final_learning_rate_scale = float(
                (phase_final_learning_rate_scales or {}).get(
                    stage.phase, learning_rate_scale
                )
            )
            current_learning_rate = _cosine_learning_rate(
                learning_rate * learning_rate_scale,
                learning_rate * final_learning_rate_scale,
                phase_epoch,
                total_epochs=stage.epochs,
                plateau_epochs=int(
                    (phase_learning_rate_plateau_epochs or {}).get(stage.phase, 0)
                ),
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_learning_rate * float(
                    parameter_group.get("lr_multiplier", 1.0)
                )
            model.train()
            set_training_phase(model, stage.phase)
            gradient_probe_totals: Dict[str, Dict[str, float]] = {}
            gradient_probe_example: Optional[Dict[str, Dict[str, object]]] = None
            total_task_loss = 0.0
            total_recording_loss = 0.0
            total_window_loss = 0.0
            total_physics_loss = 0.0
            total_posterior_physics_loss = 0.0
            total_examples = 0
            if cached_train_batches is not None:
                epoch_batches = list(cached_train_batches)
                random.Random(global_epoch + phase_epoch).shuffle(epoch_batches)
            else:
                epoch_batches = (
                    physics_train_loader
                    if stage.phase == "physics" and physics_train_loader is not None
                    else train_loader
                )
            for batch in epoch_batches:
                if cached_train_batches is not None:
                    features = batch[0].to(device_object)
                    evidence = batch[1].to(device_object)
                    targets = batch[2].to(device_object)
                    sample_ids = batch[3]
                    inputs = None
                    batch_evidence = evidence
                    channel_mask = None
                else:
                    inputs, targets, sample_ids, channel_mask = _prepare_waveform_batch(
                        model, batch, device_object, task
                    )
                    features = None
                    evidence = None
                    batch_evidence = None
                optimizer.zero_grad(set_to_none=True)
                if stage.phase == "physics":
                    if inputs is None or not sample_ids:
                        raise ValueError("physics calibration requires waveforms and sample IDs")
                    batch_features, batch_evidence = (
                        model.feature_layer.forward_with_evidence(
                            inputs, channel_mask=channel_mask
                        )
                    )
                    mean_physics_loss = physics_supervision_loss(
                        batch_features, sample_ids
                    )
                    if mean_physics_loss is None:
                        raise ValueError("sample IDs do not contain physical targets")
                    posterior_physics_loss = physical_posterior_supervision_loss(
                        batch_evidence, sample_ids, model.feature_layer
                    )
                    batch_physics_loss = posterior_physics_loss + 0.25 * mean_physics_loss
                    task_loss = batch_physics_loss
                    recording_loss = batch_physics_loss
                    window_loss = batch_physics_loss
                    count = int(inputs.shape[0])
                elif recording_level:
                    if not sample_ids:
                        raise ValueError("recording-level training requires sample IDs")
                    recording_index, recording_targets = _recording_layout(
                        sample_ids, targets
                    )
                    if features is None:
                        batch_features, batch_evidence = (
                            model.feature_layer.forward_with_evidence(
                                inputs, channel_mask=channel_mask
                            )
                        )
                        predictions, window_predictions = (
                            model.forward_feature_recordings(
                                batch_features,
                                recording_index,
                                int(recording_targets.shape[0]),
                                evidence=batch_evidence,
                                return_window_logits=True,
                            )
                        )
                    else:
                        predictions, window_predictions = model.forward_feature_recordings(
                            features,
                            recording_index,
                            int(recording_targets.shape[0]),
                            evidence=evidence,
                            return_window_logits=True,
                        )
                        batch_features = features
                    recording_loss = criterion(predictions, recording_targets)
                    window_loss = criterion(window_predictions, targets)
                    task_loss = recording_loss + window_loss_weight * window_loss
                    count = int(recording_targets.shape[0])
                else:
                    if features is None:
                        batch_features, batch_evidence = (
                            model.feature_layer.forward_with_evidence(
                                inputs, channel_mask=channel_mask
                            )
                        )
                        predictions = model.forward_feature_vectors(
                            batch_features, batch_evidence
                        )
                    else:
                        predictions = model.forward_feature_vectors(features, evidence)
                        batch_features = features
                    task_loss = criterion(predictions, targets)
                    recording_loss = task_loss
                    window_loss = task_loss
                    count = int(targets.shape[0])
                architecture_regularization = (
                    model.feature_layer.architecture_regularization()
                )
                if stage.phase != "physics":
                    batch_physics_loss = task_loss.new_zeros(())
                    posterior_physics_loss = task_loss.new_zeros(())
                if (
                    stage.phase in ("upstream", "joint")
                    and physics_regularization_weight > 0
                    and sample_ids
                ):
                    parsed_physics_loss = physics_supervision_loss(
                        batch_features, sample_ids
                    )
                    if parsed_physics_loss is not None:
                        posterior_physics_loss = (
                            physical_posterior_supervision_loss(
                                batch_evidence,
                                sample_ids,
                                model.feature_layer,
                            )
                            if batch_evidence is not None
                            else task_loss.new_zeros(())
                        )
                        batch_physics_loss = (
                            posterior_physics_loss + 0.25 * parsed_physics_loss
                        )
                if stage.phase == "physics":
                    loss = batch_physics_loss + (
                        architecture_regularization_weight * architecture_regularization
                    )
                else:
                    loss = task_loss + (
                        architecture_regularization_weight * architecture_regularization
                    ) + physics_regularization_weight * batch_physics_loss
                loss.backward()
                gradient_probe_example = collect_gradient_probes(model)
                _accumulate_gradient_probes(gradient_probe_totals, gradient_probe_example)
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(trainable, grad_clip)
                optimizer.step()
                total_task_loss += float(task_loss.detach().item()) * count
                total_recording_loss += float(recording_loss.detach().item()) * count
                total_window_loss += float(window_loss.detach().item()) * count
                total_physics_loss += float(batch_physics_loss.detach().item()) * count
                total_posterior_physics_loss += (
                    float(posterior_physics_loss.detach().item()) * count
                )
                total_examples += count
            if total_examples == 0:
                raise ValueError("train_loader produced no examples")

            global_epoch += 1
            if cached_validation_batches is None:
                evaluation = _evaluate_with_features(
                    model,
                    validation_loader,
                    criterion,
                    task,
                    device_object,
                    recording_level=recording_level,
                )
            else:
                evaluation = _evaluate_cached_features(
                    model,
                    cached_validation_batches,
                    criterion,
                    task,
                    device_object,
                    recording_level,
                )
            (
                validation_loss,
                metric_name,
                metric,
                file_metric_name,
                file_metric,
                feature_means,
                feature_stds,
            ) = evaluation
            recipe = model.feature_layer.pipeline_state()
            snapshot: Dict[str, object] = {
                "epoch": global_epoch,
                "phase_epoch": phase_epoch,
                "phase": stage.phase,
                "learning_rate": current_learning_rate,
                "train_loss": total_task_loss / total_examples,
                "recording_loss": total_recording_loss / total_examples,
                "window_loss": total_window_loss / total_examples,
                "physics_loss": total_physics_loss / total_examples,
                "posterior_physics_loss": (
                    total_posterior_physics_loss / total_examples
                ),
                "validation_loss": validation_loss,
                "metric_name": metric_name,
                "metric": metric,
                "file_metric_name": file_metric_name,
                "file_metric": file_metric,
                "architecture_regularization": float(
                    model.feature_layer.architecture_regularization().detach().cpu().item()
                ),
                "continuous_parameters": recipe["continuous_parameters"],
                "operator_weights": recipe["operator_weights"],
                "feature_routes": recipe["feature_routes"],
                "feature_means": feature_means,
                "feature_stds": feature_stds,
                "feature_normalization": _feature_normalization_state(model),
                "recording_pool": model.evidence_pool.pooling_state(),
                "semantic_residual": recipe.get("semantic_residual", {}),
                "physical_posteriors": recipe.get("physical_posteriors", {}),
                "module_parameter_stats": _module_parameter_stats(
                    model, initial_parameter_groups
                ),
                "gradient_probes": _finalize_gradient_probes(
                    gradient_probe_totals, gradient_probe_example or {}
                ),
            }
            history.append(snapshot)
            if stage.phase == "physics":
                objective = (
                    -(total_physics_loss / total_examples),
                    -validation_loss,
                )
            else:
                selected_metric = file_metric if recording_level else metric
                primary_objective = (
                    selected_metric if task == "classification" else -selected_metric
                )
                objective = (primary_objective, -validation_loss)
            stage_best_updated = (
                stage_best_objective is None or objective > stage_best_objective
            )
            snapshot["stage_best_updated"] = stage_best_updated
            if stage_best_updated:
                stage_best_objective = objective
                stage_best_state = copy.deepcopy(model.state_dict())
            checkpoint = {
                "architecture_version": ARCHITECTURE_VERSION,
                "model_state": model.state_dict(),
                "model_config": _model_config(model),
                "task": task,
                "class_names": list(class_names),
                "epoch": global_epoch,
                "pipeline_state": recipe,
                "recording_pool": model.evidence_pool.pooling_state(),
                "recording_level": recording_level,
            }
            if best_objective is None or objective > best_objective:
                best_objective = objective
                torch.save(checkpoint, best_model_path)
            torch.save(checkpoint, last_model_path)
            history_path.write_text(
                json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if callback is not None:
                callback(snapshot)

        if stage_best_state is not None:
            model.load_state_dict(stage_best_state)

    config_path.write_text(
        json.dumps(
            {
                "model": _model_config(model),
                "task": task,
                "class_names": list(class_names),
                "schedule": [asdict(stage) for stage in schedule],
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "architecture_regularization_weight": architecture_regularization_weight,
                "physics_regularization_weight": physics_regularization_weight,
                "window_loss_weight": window_loss_weight,
                "phase_learning_rate_scales": phase_learning_rate_scales or {},
                "phase_final_learning_rate_scales": (
                    phase_final_learning_rate_scales or {}
                ),
                "phase_learning_rate_plateau_epochs": (
                    phase_learning_rate_plateau_epochs or {}
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return TrainingResult(
        str(best_model_path),
        str(last_model_path),
        str(history_path),
        str(config_path),
        history,
        tuple(class_names),
        0,
        0,
    )


def _make_phase_optimizer(
    model: DifferentiableFeatureMLP,
    *,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters in this stage")
    return torch.optim.AdamW(
        [
            {
                "params": trainable,
                "lr": learning_rate,
                "lr_multiplier": 1.0,
            }
        ],
        weight_decay=weight_decay,
    )


def _select_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_initial_checkpoint(
    model: DifferentiableFeatureMLP, checkpoint_path: str
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_version = checkpoint.get(
        "architecture_version",
        checkpoint.get("model_config", {}).get("architecture_version"),
    )
    if checkpoint_version != ARCHITECTURE_VERSION:
        raise ValueError(
            "Initial checkpoint architecture version is incompatible: "
            f"expected {ARCHITECTURE_VERSION}, received {checkpoint_version!r}. "
            "Start a fresh run instead of partially loading an older pipeline."
        )
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=False)
    invalid_missing = [
        name
        for name in incompatible.missing_keys
        if not name.startswith("evidence_pool.")
    ]
    if incompatible.unexpected_keys or invalid_missing:
        raise ValueError(
            "Initial checkpoint is not compatible with this pipeline: "
            f"missing={invalid_missing}, unexpected={incompatible.unexpected_keys}"
        )


def _build_training_schedule(config: TrainingConfig) -> List[TrainingStage]:
    schedule: List[TrainingStage] = []
    if config.physics_epochs > 0:
        schedule.append(TrainingStage("physics", int(config.physics_epochs)))
    if config.downstream_epochs > 0:
        schedule.append(TrainingStage("downstream", int(config.downstream_epochs)))
    if config.upstream_epochs > 0:
        schedule.append(TrainingStage("upstream", int(config.upstream_epochs)))
    if config.joint_epochs > 0:
        schedule.append(TrainingStage("joint", int(config.joint_epochs)))
    if not schedule:
        raise ValueError("at least one training stage must have a positive epoch count")
    return schedule


def run_wav_experiment(
    config: TrainingConfig,
    callback: Optional[Callable[[Dict[str, object]], None]] = None,
) -> TrainingResult:
    task = task_for_target(config.target)
    records = scan_wav_records(config.data_directory, config.target)
    if config.max_files is not None:
        records = records[: int(config.max_files)]
    train_records, validation_records = split_records(
        records, config.validation_ratio, config.seed, task
    )
    if task == "classification":
        class_names = tuple(
            sorted({str(record.label) for record in records}, key=_label_sort_key)
        )
        if len(class_names) < 2:
            raise ValueError("Classification requires at least two classes")
        class_to_index = {name: index for index, name in enumerate(class_names)}
        out_dim = len(class_names)
        criterion: nn.Module = nn.CrossEntropyLoss()
    else:
        class_names = ()
        class_to_index = None
        out_dim = 1
        criterion = nn.SmoothL1Loss()

    dataset_arguments = {
        "class_to_index": class_to_index,
        "task": task,
        "sequence_length": config.sequence_length,
        "windows_per_file": config.windows_per_file,
        "window_seconds": config.window_seconds,
        "window_hop_seconds": config.window_hop_seconds,
        "full_recording": bool(config.learnable_windows),
    }
    train_dataset = WavWindowDataset(train_records, **dataset_arguments)
    validation_dataset = WavWindowDataset(validation_records, **dataset_arguments)
    if config.learnable_windows:
        train_loader = DataLoader(
            train_dataset,
            batch_size=int(config.recordings_per_batch),
            shuffle=True,
            collate_fn=collate_audio_batch,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.seed + 1),
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=int(config.recordings_per_batch),
            shuffle=False,
            collate_fn=collate_audio_batch,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.seed + 2),
        )
        physics_train_loader = DataLoader(
            train_dataset,
            batch_size=int(config.recordings_per_batch),
            shuffle=True,
            collate_fn=collate_audio_batch,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.seed + 3),
        )
    else:
        train_batch_sampler = RecordingBatchSampler(
            train_dataset,
            recordings_per_batch=config.recordings_per_batch,
            shuffle=True,
            seed=config.seed,
        )
        validation_batch_sampler = RecordingBatchSampler(
            validation_dataset,
            recordings_per_batch=config.recordings_per_batch,
            shuffle=False,
            seed=config.seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            collate_fn=collate_audio_batch,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.seed + 1),
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_sampler=validation_batch_sampler,
            collate_fn=collate_audio_batch,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.seed + 2),
        )
        physics_train_loader = DataLoader(
            train_dataset,
            batch_size=int(config.physics_batch_size),
            shuffle=True,
            collate_fn=collate_audio_batch,
            num_workers=0,
            generator=torch.Generator().manual_seed(config.seed + 3),
        )
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    model = DifferentiableFeatureMLP(
        out_dim=out_dim,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        sample_rate_hz=config.sequence_length / config.window_seconds,
    )
    model.feature_layer.use_learnable_windows = bool(config.learnable_windows)
    if config.initial_checkpoint:
        _load_initial_checkpoint(model, config.initial_checkpoint)
    if config.randomize_upstream_priors:
        rewritten = randomize_feature_layer_priors(
            model.feature_layer,
            torch.Generator().manual_seed(int(config.upstream_init_seed)),
        )
        Path(config.output_directory).mkdir(parents=True, exist_ok=True)
        Path(config.output_directory, "upstream_priors.json").write_text(
            json.dumps(
                {
                    "upstream_init_seed": int(config.upstream_init_seed),
                    "rewritten_values": int(rewritten),
                    "pipeline_state": model.feature_layer.pipeline_state(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    schedule = _build_training_schedule(config)
    result = train_with_monitor(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        schedule=schedule,
        task=task,
        class_names=class_names,
        output_directory=config.output_directory,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        architecture_regularization_weight=config.architecture_regularization_weight,
        physics_regularization_weight=config.physics_regularization_weight,
        window_loss_weight=config.window_loss_weight,
        grad_clip=config.grad_clip,
        device=_select_device(config.device),
        callback=callback,
        recording_level=True,
        physics_train_loader=physics_train_loader,
        phase_learning_rate_scales={
            "upstream": config.upstream_learning_rate_scale,
            "joint": config.joint_learning_rate_scale,
        },
        phase_final_learning_rate_scales={
            "upstream": config.upstream_final_learning_rate_scale,
            "joint": config.joint_learning_rate_scale,
        },
    )
    result.train_file_count = len(train_records)
    result.validation_file_count = len(validation_records)
    Path(config.output_directory, "experiment_config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the differentiable feature MLP")
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", choices=TARGETS, default="shape")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sequence-length", type=int, default=32768)
    parser.add_argument("--windows-per-file", type=int, default=None)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--window-hop-seconds", type=float, default=2.0)
    parser.add_argument("--recordings-per-batch", type=int, default=8)
    parser.add_argument("--physics-epochs", type=int, default=5)
    parser.add_argument("--physics-batch-size", type=int, default=24)
    parser.add_argument("--downstream-epochs", type=int, default=100)
    parser.add_argument("--upstream-epochs", type=int, default=30)
    parser.add_argument("--joint-epochs", type=int, default=10)
    parser.add_argument("--upstream-lr-scale", type=float, default=1.0)
    parser.add_argument("--upstream-final-lr-scale", type=float, default=0.1)
    parser.add_argument("--joint-lr-scale", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--initial-checkpoint", default=None)
    parser.add_argument(
        "--learnable-windows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use one learnable analysis duration; frame count follows clip length.",
    )
    parser.add_argument(
        "--randomize-upstream-priors",
        action="store_true",
        help="Replace designed frontend priors; keep templates at zero and d=4s.",
    )
    parser.add_argument("--upstream-init-seed", type=int, default=42)
    args = parser.parse_args()
    config = TrainingConfig(
        data_directory=args.data,
        target=args.target,
        output_directory=args.out,
        sequence_length=args.sequence_length,
        windows_per_file=args.windows_per_file,
        window_seconds=args.window_seconds,
        window_hop_seconds=args.window_hop_seconds,
        recordings_per_batch=args.recordings_per_batch,
        physics_epochs=args.physics_epochs,
        physics_batch_size=args.physics_batch_size,
        downstream_epochs=args.downstream_epochs,
        upstream_epochs=args.upstream_epochs,
        joint_epochs=args.joint_epochs,
        upstream_learning_rate_scale=args.upstream_lr_scale,
        upstream_final_learning_rate_scale=args.upstream_final_lr_scale,
        joint_learning_rate_scale=args.joint_lr_scale,
        learning_rate=args.lr,
        device=args.device,
        max_files=args.max_files,
        initial_checkpoint=args.initial_checkpoint,
        learnable_windows=bool(args.learnable_windows),
        randomize_upstream_priors=bool(args.randomize_upstream_priors),
        upstream_init_seed=int(args.upstream_init_seed),
    )

    def print_progress(snapshot: Dict[str, object]) -> None:
        stats = snapshot.get("module_parameter_stats", {})
        short = {
            "pipeline": "pipe",
            "spectral_residual": "resid",
            "reader": "reader",
        }
        drift = " ".join(
            f"{short[name]}={stats[name]['relative_l2_from_init']:.4f}"
            for name in short
            if name in stats
        )
        print(
            f"epoch={snapshot['epoch']} phase={snapshot['phase']} "
            f"train={snapshot['train_loss']:.5f} "
            f"val={snapshot['validation_loss']:.5f} "
            f"{snapshot['metric_name']}={snapshot['metric']:.5f} "
            f"{snapshot['file_metric_name']}={snapshot['file_metric']:.5f}"
            + (f" {drift}" if drift else ""),
            flush=True,
        )

    result = run_wav_experiment(config, callback=print_progress)
    print(f"best_model={result.best_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
