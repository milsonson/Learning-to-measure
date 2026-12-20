"""Shared route assembly for the v2 comparison."""
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

import ops

ROOT = Path(__file__).resolve().parents[2] / "experiments" / "route_comparison"


def route_config(number):
    with (ROOT / "configs" / f"route_{number}.yaml").open(encoding="utf8") as stream:
        return yaml.safe_load(stream)


def band(cfg, count, bounds, widths, centres, initial_widths):
    cls = {"gaussian": ops.GaussianLogBand, "cosine": ops.RaisedCosineFrequencyBand,
           "rectangle": ops.LinearFrequencyBand}[cfg.get("band", "gaussian")]
    return cls(count, bounds, widths, centres, initial_widths)


def compression(cfg):
    return {"log": None, "sqrt": ops.SqrtCompression, "power": ops.LearnablePowerCompression,
            "identity": nn.Identity}[cfg.get("compression", "log")]


def intensity(module, energy, epsilon):
    if module is None:
        return torch.log(energy + epsilon)
    if isinstance(module, nn.Identity):
        return energy
    return module(energy + epsilon)


class WaveletFront(nn.Module):
    def __init__(self, scene, fs):
        super().__init__()
        self.scene = scene
        self.wave = ops.ContinuousWaveletTransform(fs, *( (400, 21000) if scene == "steel" else (0.3, 80)))
        self.out_size = 12 * 8

    def physical(self):
        return {"wavelet_hz": self.wave.centre()}

    def forward(self, x, mask=None):
        if self.scene == "prism":
            # Envelope of the complex baseband exposes the passage transients.
            x = x.square().sum(1).sqrt()
        power = self.wave(x)
        weight = torch.ones_like(x) if mask is None else mask
        features = F.adaptive_avg_pool1d(torch.log(power + 1e-10) * weight[:, None], 8)
        support = F.adaptive_avg_pool1d(weight[:, None], 8).clamp_min(1e-8)
        return (features / support).flatten(1)


class WaveletNet(nn.Module):
    def __init__(self, scene, fs, classes):
        super().__init__()
        self.frontend = WaveletFront(scene, fs)
        self.head = ops.Head(self.frontend.out_size, classes)

    def forward(self, *args):
        return self.head(self.frontend(*args))


def steel_waveforms(data, device):
    import diffphys_experiments as dx
    import soundfile as sf

    records, _ = dx.be.scan_clips(dx.DATASETS["expanded"])
    by_id = {r["sample_id"]: r["path"] for r in records}
    length = dx.N_FRAMES * dx.HOP
    waves = torch.zeros(len(data["ids"]), length)
    mask = torch.zeros_like(waves, dtype=torch.bool)
    window = torch.hann_window(dx.N_FFT)
    for i, sample in enumerate(data["ids"]):
        audio, sr = sf.read(by_id[sample], dtype="float32", always_2d=True)
        if sr != dx.SR:
            raise ValueError(f"Unexpected sample rate for {sample}")
        wave = torch.from_numpy(audio.mean(1))
        wave /= wave.abs().max().clamp_min(1e-10)
        onset = int(torch.stft(wave, dx.N_FFT, dx.HOP, window=window, return_complex=True).abs().square().sum(0).argmax())
        start = (onset - dx.PRE_FRAMES) * dx.HOP
        left, right = max(start, 0), min(start + length, len(wave))
        waves[i, left-start:right-start] = wave[left:right]
        mask[i, left-start:right-start] = True
    return {**data, "x": waves.to(device), "mask": mask.to(device)}

