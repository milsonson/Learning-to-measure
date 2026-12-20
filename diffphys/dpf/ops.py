"""Differentiable physical operators shared by every scenario.

Every learnable number is a physical quantity with a unit, stored as its
natural log and clamped to bounds that come from the scenario's physics.
Each operator is closed-form, so the loss reaches every parameter.

- LogParam             a bounded physical quantity
- GaussianLogBand      band weights on a frequency axis: centre [Hz], width [oct]
- SoftWindowFit        soft time window [s] + weighted least squares: slope, mean
- ModulationSpectrum   whitened log modulation spectrum of a time series, on a log-Hz grid
- HarmonicCombReadout  soft-argmax fundamental [Hz] of a harmonic comb within bounds
- RatioProfile         the spectrum sampled at fixed ratios of a read-out frequency
                       (log f = log f_hat + log r: the log-ratio layer)
- OrderProfile         an un-whitened log spectrum read at fixed orders of a read-out
                       frequency, minus a reference line (envelope orders, carrier sidebands)
- Head                 BatchNorm + two-layer MLP
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LogParam(nn.Module):
    """A vector of physical quantities, stored as logs, clamped to [lo, hi]."""

    def __init__(self, init: Sequence[float] | np.ndarray, bounds: tuple[float, float]) -> None:
        super().__init__()
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.log = nn.Parameter(torch.log(torch.as_tensor(np.asarray(init, dtype=np.float32))))
        self.projected = False

    @property
    def log_bounds(self) -> tuple[float, float]:
        lo, hi = self.bounds
        return math.log(lo), math.log(hi)

    @torch.no_grad()
    def project_(self) -> None:
        self.log.clamp_(*self.log_bounds)

    def forward(self) -> torch.Tensor:
        value = torch.exp(self.log)
        bounded = value.clamp(*self.bounds)
        if self.projected:
            # Projection keeps log in range between steps. Give the boundary
            # its interior derivative even when exp rounds slightly across it.
            return bounded.detach() + (value - value.detach())
        return bounded


class GaussianLogBand(nn.Module):
    """K Gaussian bands on log-frequency. FWHM = width octaves.

    Uninformed start: the K bands tile the centre bounds in equal log steps,
    width = one step (capped by the width bounds).
    """

    def __init__(self, n_bands: int, centre_bounds, width_bounds, centre_init=None, width_init=None) -> None:
        super().__init__()
        lo, hi = centre_bounds
        step = math.log2(hi / lo) / n_bands
        if centre_init is None:
            centre_init = lo * 2.0 ** (step * (np.arange(n_bands) + 0.5))
        if width_init is None:
            width_init = np.full(n_bands, min(max(step, width_bounds[0]), width_bounds[1]))
        self.centre = LogParam(centre_init, centre_bounds)
        self.width = LogParam(width_init, width_bounds)

    def weights(self, freqs_hz: torch.Tensor, normalise: bool = True) -> torch.Tensor:
        """(K, F) weights for a frequency axis given in Hz."""
        sigma = self.width() / 2.3548
        log2f = torch.log2(freqs_hz.clamp_min(20.0))
        w = torch.exp(-0.5 * ((log2f[None, :] - torch.log2(self.centre())[:, None]) / sigma[:, None]) ** 2)
        return w / w.sum(1, keepdim=True) if normalise else w


class BandShape(nn.Module):
    """Additional spectral shape traces, one per band and time frame."""

    def __init__(self, kind, centres):
        super().__init__()
        self.kind = kind
        self.register_buffer("anchors", torch.as_tensor(centres, dtype=torch.float32))
        self.register_buffer("offsets", torch.tensor([-.10, 0., .10]))
        if kind == "Klearn12":
            self.shift = nn.Parameter(torch.zeros(3))

    def centres(self):
        if self.kind != "Klearn12":
            return self.anchors
        return torch.cat((self.anchors[:1], self.anchors[1:] * torch.exp2(self.shift.clamp(-.08, .08))))

    def forward(self, spec, freqs, band):
        logf = torch.log2(freqs.clamp_min(20.))
        if self.kind.startswith("K"):
            loc = self.centres().log2()[:, None] + self.offsets
            weights = torch.exp(-.5 * ((logf - loc[..., None]) / (.08 / 2.3548)) ** 2)
            weights = weights / weights.sum(-1, keepdim=True)
            logp = (torch.einsum("btf,kif->bkit", spec, weights) + 1e-10).log()
            return logp[:, :, 1] - .5 * (logp[:, :, 0] + logp[:, :, 2])
        u = logf - band.centre().log2()[:, None]
        w = band.weights(freqs)
        if self.kind == "Z12":
            a, b = torch.einsum("btf,kf->bkt", spec, torch.cat((w*u, w))).chunk(2, 1)
            return a / (b + 1e-10)
        z = u / (band.width()[:, None] / 2.3548)
        sides = torch.cat((w * z.sigmoid(), w * (-z).sigmoid()))
        sides = sides / sides.sum(-1, keepdim=True)
        hi, lo = (torch.einsum("btf,kf->bkt", spec, sides) + 1e-10).log().chunk(2, 1)
        return hi - lo


class SoftWindowFit(nn.Module):
    """Per band: logistic-edged window [t0, t0 + T] and a weighted straight-line fit.

    slope = sum v (t - t_bar)(y - y_bar) / sum v (t - t_bar)^2   (units of y per second)
    mean  = y_bar
    """

    def __init__(self, n_bands: int, start_bounds, length_bounds, start_init: float, length_init: float, edge_s: float, *, shared_length: bool = False) -> None:
        super().__init__()
        self.start = LogParam(np.full(n_bands, start_init), start_bounds)
        self.length = LogParam(np.full(1 if shared_length else n_bands, length_init), length_bounds)
        self.edge_s = edge_s

    def window(self, t: torch.Tensor) -> torch.Tensor:
        start = self.start()[:, None]
        end = start + self.length()[:, None]
        return torch.sigmoid((t - start) / self.edge_s) * torch.sigmoid((end - t) / self.edge_s)

    def forward(self, y: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.window(t)[None] * mask[:, None, :]
        total = v.sum(-1).clamp_min(1e-6)
        t_mean = (v * t).sum(-1) / total
        y_mean = (v * y).sum(-1) / total
        dt = t - t_mean[..., None]
        slope = (v * dt * (y - y_mean[..., None])).sum(-1) / (v * dt.square()).sum(-1).clamp_min(1e-8)
        return slope, y_mean


class ModulationSpectrum(nn.Module):
    """|FFT| of a windowed, mean-removed time series, in log, on a log-Hz grid, whitened.

    Whitening subtracts a moving average over `smooth_oct` octaves, so what is
    left is how much each frequency stands out from its neighbourhood.
    """

    def __init__(self, fs: float, n_fft: int, grid_hz: tuple[float, float], n_grid: int, smooth_oct: float) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.bin_hz = fs / n_fft
        grid = torch.tensor(np.geomspace(grid_hz[0], grid_hz[1], n_grid), dtype=torch.float32)
        self.register_buffer("grid", grid)
        self.register_buffer("log_grid", torch.log(grid))
        step_oct = math.log2(grid_hz[1] / grid_hz[0]) / (n_grid - 1)
        self.smooth = int(round(smooth_oct / step_oct)) | 1

    def set_linear_grid(self):
        self.grid = torch.linspace(float(self.grid[0]), float(self.grid[-1]), len(self.grid))
        self.smooth = max(3, int(0.9 / float(self.grid[1]-self.grid[0])) | 1)
        self.linear = True

    def log_spectrum(self, x: torch.Tensor, compress=None) -> torch.Tensor:
        """Un-whitened log |FFT| on the uniform axis k * bin_hz."""
        x = x - x.mean(-1, keepdim=True)
        amplitude = torch.fft.rfft(x * torch.hann_window(x.shape[-1], device=x.device), self.n_fft).abs()
        if isinstance(compress, nn.Identity):
            return amplitude
        return torch.log(amplitude + 1e-6) if compress is None else compress(amplitude + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.whiten(self.log_spectrum(x))

    def whiten(self, log_spec: torch.Tensor, strength: torch.Tensor | float = 1.0) -> torch.Tensor:
        """On the log-Hz grid, minus `strength` times the moving average (1: fully whitened, 0: the raw tilt)."""
        position = self.grid / self.bin_hz
        i0 = position.floor().long().clamp(0, log_spec.shape[-1] - 2)
        w = position - i0
        on_grid = log_spec[:, i0] * (1 - w) + log_spec[:, i0 + 1] * w
        pad = self.smooth // 2
        trend = F.avg_pool1d(F.pad(on_grid[:, None], (pad, pad), mode="replicate"), self.smooth, stride=1)[:, 0]
        return on_grid - strength * trend

    def sample(self, spectrum: torch.Tensor, freqs_hz: torch.Tensor) -> torch.Tensor:
        """Linear interpolation of a grid spectrum (B, G) at per-sample frequencies (B, M)."""
        if getattr(self, "linear", False):
            position = (freqs_hz - self.grid[0]) / (self.grid[1] - self.grid[0])
        else:
            position = (torch.log(freqs_hz) - self.log_grid[0]) / (self.log_grid[1] - self.log_grid[0])
        i0 = position.floor().long().clamp(0, spectrum.shape[-1] - 2)
        w = (position - i0).clamp(0, 1)
        return torch.gather(spectrum, 1, i0) * (1 - w) + torch.gather(spectrum, 1, i0 + 1) * w


class HarmonicCombReadout(nn.Module):
    """Soft-argmax fundamental of a periodic train.

    H(f0) = sum_k a_k S(k f0) / sum_k a_k over candidates f0 in the bounds;
    log f_hat = sum softmax(H / tau) log f0, taken over the `local` candidates
    on each side of the best one (a global soft-argmax would average a
    fundamental with its octave). Learnable: a_k >= 0 (dimensionless), tau.
    Output: f_hat in Hz, one per sample.
    """

    def __init__(self, bounds_hz: tuple[float, float], n_candidates: int, n_harmonics: int, tau_init: float, tau_bounds, local: int) -> None:
        super().__init__()
        self.register_buffer("candidates", torch.tensor(np.geomspace(bounds_hz[0], bounds_hz[1], n_candidates), dtype=torch.float32))
        self.register_buffer("k", torch.arange(1, n_harmonics + 1, dtype=torch.float32))
        self.weights = LogParam(np.ones(n_harmonics), (1e-3, 1e3))
        self.tau = LogParam([tau_init], tau_bounds)
        self.local = local

    def comb(self, spectrum: torch.Tensor, sampler) -> torch.Tensor:
        a = self.weights()
        freqs = (self.candidates[:, None] * self.k[None, :]).reshape(-1)
        values = sampler(spectrum, freqs[None, :].expand(spectrum.shape[0], -1)).reshape(spectrum.shape[0], len(self.candidates), len(self.k))
        return (values * a).sum(-1) / a.sum()

    def forward(self, spectra: Sequence[torch.Tensor], sampler) -> torch.Tensor:
        """spectra: one or more grid spectra of the same signal (envelope, carrier sidebands); their comb scores add."""
        score = sum(self.comb(s, sampler) for s in spectra)
        if self.local is None:  # global soft-argmax, kept only for the nested-selection candidate
            return torch.exp((torch.softmax(score / self.tau(), dim=1) * torch.log(self.candidates)).sum(1))
        n = score.shape[1]
        best = score.detach().argmax(1, keepdim=True)
        index = (best + torch.arange(-self.local, self.local + 1, device=score.device)[None, :]).clamp(0, n - 1)
        p = torch.softmax(torch.gather(score, 1, index) / self.tau(), dim=1)
        return torch.exp((p * torch.log(self.candidates)[index]).sum(1))

    def log_posterior(self, spectra: Sequence[torch.Tensor], sampler) -> torch.Tensor:
        """log softmax(H / tau) over all candidates: the fundamental as a latent variable instead of a point estimate."""
        return torch.log_softmax(sum(self.comb(s, sampler) for s in spectra) / self.tau(), dim=1)


class RatioProfile(nn.Module):
    """The spectrum at fixed ratios r of a per-sample frequency: S(log f_hat + log r).

    The output is dimensionless and does not move when the unknown scale that
    multiplies every frequency changes: the log-ratio layer.
    """

    def __init__(self, ratios: Sequence[float]) -> None:
        super().__init__()
        self.register_buffer("ratios", torch.tensor(list(ratios), dtype=torch.float32))

    def forward(self, spectrum: torch.Tensor, f_hat: torch.Tensor, sampler) -> torch.Tensor:
        return sampler(spectrum, f_hat[:, None] * self.ratios[None, :])


class OrderProfile(nn.Module):
    """A log spectrum on a uniform frequency axis, read at fixed orders r of a per-sample frequency, minus a reference.

    value(r) = L(r f_hat) - reference. A change of the unknown scale moves every
    line of L to r f_hat again and shifts L by a constant, which the reference
    (the mean over r, or the carrier line) removes: dimensionless and
    scale-free without any whitening. Negative r reads the lower sideband of a
    two-sided spectrum.
    """

    def __init__(self, orders: Sequence[float], bin_hz: float) -> None:
        super().__init__()
        self.register_buffer("orders", torch.tensor(list(orders), dtype=torch.float32))
        self.bin_hz = bin_hz

    def forward(self, log_spec: torch.Tensor, f_hat: torch.Tensor, reference: torch.Tensor | None = None) -> torch.Tensor:
        position = f_hat[:, None] * self.orders[None, :] / self.bin_hz
        i0 = position.floor()
        w = position - i0
        n = log_spec.shape[-1]
        value = torch.gather(log_spec, 1, i0.long() % n) * (1 - w) + torch.gather(log_spec, 1, (i0.long() + 1) % n) * w
        return value - (value.mean(1, keepdim=True) if reference is None else reference[:, None])

    def at_each(self, log_spec: torch.Tensor, freqs: torch.Tensor, reference: torch.Tensor | None = None) -> torch.Tensor:
        """The same reading at every frequency of `freqs` (C,) in place of one f_hat per sample: (B, C, orders)."""
        position = freqs[:, None] * self.orders[None, :] / self.bin_hz
        i0 = position.floor().long()
        w = position - i0
        n = log_spec.shape[-1]
        value = log_spec[:, i0 % n] * (1 - w) + log_spec[:, (i0 + 1) % n] * w
        return value - (value.mean(2, keepdim=True) if reference is None else reference[:, None, None])


def scale_dependence(readings: torch.Tensor, label: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """How much the read-outs depend on the scale once the label is fixed: eta^2(reading; scale | label), mean over read-outs.

    Between-scale sum of squares of the class-conditional means over the total
    sum of squares; 0 for a front-end that is invariant across the training scales.
    """
    total = (readings - readings.mean(0)).square().sum(0)
    between = torch.zeros_like(total)
    for c in label.unique():
        of_class = readings[label == c]
        centre = of_class.mean(0)
        for u in scale[label == c].unique():
            cell = of_class[scale[label == c] == u]
            between = between + len(cell) * (cell.mean(0) - centre).square()
    return (between / total).mean()


def log_power_trace(power, weights, eps=1e-10):
    if power.dtype in (torch.float16, torch.bfloat16):
        power = power.float()
    return torch.einsum("btf,kf->bkt" if weights.ndim == 2 else "btf,bkf->bkt",
                        (power + eps).log(), weights)


def reliable_weights(power, valid, weights, template, ratio):
    quiet = power[:, :9].masked_fill(~valid[:, :9, None].bool(), float("nan"))
    fallback = template * ratio * power[:, 16].sum(-1, keepdim=True)
    noise = torch.where(valid[:, :9].sum(1, keepdim=True) >= 3,
                        quiet.nanmedian(1).values, fallback)
    signal = power[:, 16:26].median(1).values
    weighted = weights[None] * (signal / (signal + noise + 1e-10))[:, None]
    total = weighted.sum(-1, keepdim=True)
    return torch.where(total > 1e-10, weighted / total.clamp_min(1e-10), weights[None])


class Head(nn.Module):
    """BatchNorm (no affine) + MLP: the only part with no units."""

    def __init__(self, n_in: int, n_out: int, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(n_in, affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def standardise(self, features):
        z = self.norm(features)
        return z * self.keep if hasattr(self, "keep") else z

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.standardise(features))


class OrdinalHead(Head):
    """A shared score and strictly ordered thresholds for cumulative classification."""

    def __init__(self, n_in: int, n_classes: int) -> None:
        super().__init__(n_in, 1)
        self.first_threshold = nn.Parameter(torch.zeros(1))
        self.threshold_steps = nn.Parameter(torch.zeros(n_classes - 2))

    def thresholds(self):
        return torch.cat((self.first_threshold, self.first_threshold + F.softplus(self.threshold_steps).cumsum(0)))

    @torch.no_grad()
    def initialise_thresholds(self, features):
        standardised = F.batch_norm(features, None, None, training=True)
        scores = self.mlp(standardised).flatten()
        quantiles = torch.arange(1, self.threshold_steps.numel() + 2, device=scores.device)
        thresholds = torch.quantile(scores, quantiles / (len(quantiles) + 1))
        delta = thresholds.diff().clamp_min(1e-4)
        self.first_threshold.copy_(thresholds[:1])
        self.threshold_steps.copy_(delta + torch.log(-torch.expm1(-delta)))

    def loss(self, scores, targets, reduction="mean"):
        logits = scores - self.thresholds()
        above = targets[:, None] > torch.arange(logits.shape[1], device=logits.device)
        losses = F.binary_cross_entropy_with_logits(logits, above.to(logits.dtype), reduction="none").sum(1)
        return losses.mean() if reduction == "mean" else losses

    def predict(self, scores):
        return (scores > self.thresholds()).sum(1)

    def probabilities(self, scores):
        cumulative = (scores - self.thresholds()).sigmoid()
        bounds = torch.cat((torch.ones_like(scores), cumulative, torch.zeros_like(scores)), dim=1)
        return -bounds.diff(dim=1)


class RaisedCosineFrequencyBand(GaussianLogBand):
    """Compact cosine lobe, matching the Gaussian full width at half maximum."""
    def weights(self, freqs_hz, normalise=True):
        distance = torch.log2(freqs_hz.clamp_min(20) / self.centre()[:, None])
        phase = (distance / self.width()[:, None]).clamp(-1, 1)
        weights = (1 + torch.cos(math.pi * phase)) / 2
        return weights / weights.sum(1, keepdim=True).clamp_min(1e-12) if normalise else weights


class LinearFrequencyBand(GaussianLogBand):
    """Rectangular passband in Hz with differentiable logistic edges."""
    def edges(self):
        centre = self.centre()
        half = centre * torch.tanh(self.width() * (math.log(2) / 2))
        return centre - half, centre + half

    def weights(self, freqs_hz, normalise=True):
        lo, hi = self.edges()
        softness = ((hi - lo) * 0.04).clamp_min(0.1)[:, None]
        weights = torch.sigmoid((freqs_hz - lo[:, None]) / softness) * torch.sigmoid((hi[:, None] - freqs_hz) / softness)
        return weights / weights.sum(1, keepdim=True).clamp_min(1e-12) if normalise else weights


class SqrtCompression(nn.Module):
    def forward(self, energy):
        return energy.sqrt()


class LearnablePowerCompression(nn.Module):
    def __init__(self):
        super().__init__()
        self.exponent = LogParam([0.5], (0.1, 1.0))

    def forward(self, energy):
        return energy.pow(self.exponent())


class ContinuousWaveletTransform(nn.Module):
    """Analytic Morlet bank, on log-spaced trainable pseudo-frequencies."""
    def __init__(self, fs, low, high, scales=12):
        super().__init__()
        self.fs = fs
        self.centre = LogParam(np.geomspace(low, high, scales), (low, high))

    def forward(self, signal):
        # Zero-pad to reduce wraparound, then discard the padded region.
        n = signal.shape[-1]
        fft_size = 1 << (2 * n - 1).bit_length()
        frequency = torch.fft.fftfreq(fft_size, 1 / self.fs, device=signal.device)
        centre = self.centre()[:, None]
        wave = torch.exp(-0.5 * (6 * (frequency / centre - 1)).square())
        wave = wave * (frequency > 0)
        wave = wave / wave.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-10) * math.sqrt(fft_size)
        coefficients = torch.fft.ifft(torch.fft.fft(signal, fft_size)[:, None] * wave)
        return coefficients[..., :n].abs().square()

