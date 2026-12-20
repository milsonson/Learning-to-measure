"""Differentiable audio feature engineering followed by a shallow MLP.

The upstream layer deliberately ends at an eight-dimensional, named feature
interface.  It contains both learnable continuous operator parameters and
learnable soft mixtures over candidate operators.  The downstream MLP never
sees the waveform directly, so it cannot bypass the interpretable interface.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from differentiable_frontend import SoftAnalysisWindows


FEATURE_NAMES: Tuple[str, ...] = (
    "rms_energy",
    "crest_factor",
    "rotation_frequency_hz",
    "impact_frequency_hz",
    "impact_rotation_ratio",
    "modulation_depth",
    "transient_strength",
    "modulation_flatness",
)
OPERATOR_NAMES: Tuple[str, ...] = ("signal", "envelope", "transient")
ROUTE_SLOT_NAMES: Tuple[str, ...] = ("candidate_1", "candidate_2", "candidate_3")
DESCRIPTOR_NAMES: Tuple[str, ...] = (
    "rms",
    "crest",
    "rotation_peak",
    "impact_peak",
    "impact_rotation_ratio",
    "modulation_depth",
    "transient_strength",
    "spectral_centroid",
    "spectral_bandwidth",
    "learned_band_ratio",
    "spectral_flatness",
)
SEMANTIC_CANDIDATES: Dict[str, Tuple[str, str, str]] = {
    "rms_energy": ("signal_rms", "envelope_rms", "transient_rms"),
    "crest_factor": ("signal_crest", "envelope_crest", "transient_crest"),
    "rotation_frequency_hz": (
        "envelope_soft_peak_hz",
        "envelope_centroid_hz",
        "transient_rotation_readout_hz",
    ),
    "impact_frequency_hz": (
        "envelope_soft_peak_hz",
        "envelope_centroid_hz",
        "transient_impact_readout_hz",
    ),
    "impact_rotation_ratio": (
        "envelope_soft_peak_ratio",
        "envelope_centroid_ratio",
        "transient_readout_ratio",
    ),
    "modulation_depth": (
        "signal_modulation_depth",
        "envelope_modulation_depth",
        "transient_modulation_depth",
    ),
    "transient_strength": (
        "transient_to_signal_rms",
        "envelope_derivative_strength",
        "transient_to_envelope_rms",
    ),
    "modulation_flatness": (
        "signal_modulation_flatness",
        "envelope_modulation_flatness",
        "transient_modulation_flatness",
    ),
}
TrainingPhase = Literal["physics", "downstream", "upstream", "joint"]
ARCHITECTURE_VERSION = 9
PHYSICAL_FEATURE_SCALES: Tuple[float, ...] = (
    0.1,
    2.0,
    1.0,
    10.0,
    6.0,
    0.5,
    0.05,
    0.2,
)
PHYSICS_CALIBRATION_PARAMETER_NAMES = frozenset(
    {
        "modulation_low_raw",
        "modulation_high_raw",
        "modulation_transition_raw",
        "modulation_gamma_raw",
        "modulation_bias_raw",
        "rotation_high_raw",
        "impact_low_raw",
        "spectral_band_centers_raw",
        "spectral_band_widths_raw",
        "spectral_residual_weights",
        "spectral_residual_bias",
        "residual_strength_raw",
        "semantic_route_logits",
        "rotation_posterior_operator_logits",
        "impact_posterior_operator_logits",
        "rotation_evidence_route_logits",
        "impact_evidence_route_logits",
        "harmonic_weight_logits",
        "posterior_kernel_width_raw",
        "posterior_temperature_raw",
        "rotation_template_weights",
        "impact_template_weights",
        "ratio_template_weights",
        "ratio_template_strength_raw",
        "ratio_kernel_width_raw",
    }
)


def _inverse_sigmoid(value: float) -> float:
    value = min(max(value, 1e-6), 1.0 - 1e-6)
    return float(torch.logit(torch.tensor(value)).item())


def _inverse_softplus(value: float) -> float:
    return float(torch.log(torch.expm1(torch.tensor(float(value)))).item())


def _same_average(values: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return values
    padding = kernel_size // 2
    padded = F.pad(values.unsqueeze(1), (padding, padding), mode="replicate")
    return F.avg_pool1d(padded, kernel_size=kernel_size, stride=1).squeeze(1)


def _hilbert_envelope(values: torch.Tensor) -> torch.Tensor:
    """Return the analytic-signal magnitude using a differentiable FFT."""

    length = values.shape[-1]
    spectrum = torch.fft.fft(values, dim=-1)
    multiplier = values.new_zeros(length)
    multiplier[0] = 1.0
    if length % 2 == 0:
        multiplier[length // 2] = 1.0
        multiplier[1 : length // 2] = 2.0
    else:
        multiplier[1 : (length + 1) // 2] = 2.0
    analytic = torch.fft.ifft(spectrum * multiplier, dim=-1)
    return analytic.abs()


class DifferentiableFeatureLayer(nn.Module):
    """Recording-aligned differentiable demodulation and eight-feature readout.

    The project recordings contain a stable 3 kHz carrier whose low-frequency
    amplitude modulation carries the mechanical information.  Consequently the
    learnable pipeline first selects a carrier band, demodulates its envelope,
    and then measures a learnable 0--100 Hz modulation band in physical Hz.
    """

    feature_names = FEATURE_NAMES

    def __init__(
        self,
        sample_rate_hz: float = 8192.0,
        carrier_centers_hz: Sequence[float] = (2980.0, 3000.0, 3020.0),
        carrier_bandwidths_hz: Sequence[float] = (500.0, 900.0, 1400.0),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if sample_rate_hz < 1000:
            raise ValueError("sample_rate_hz must be at least 1000 Hz")
        if len(carrier_centers_hz) != 3 or len(carrier_bandwidths_hz) != 3:
            raise ValueError("exactly three carrier filter candidates are required")
        self.sample_rate_hz = float(sample_rate_hz)
        self.eps = float(eps)
        self.nyquist_hz = self.sample_rate_hz / 2.0
        if self.nyquist_hz <= 3100.0:
            raise ValueError("sample_rate_hz must preserve the measured 3 kHz carrier")
        self.analysis_windows = SoftAnalysisWindows(sample_rate_hz=self.sample_rate_hz)
        self.use_learnable_windows = False
        self._carrier_center_min = 2950.0
        self._carrier_center_max = 3050.0
        self._carrier_width_min = 300.0
        self._carrier_width_max = min(1600.0, self.nyquist_hz * 0.8)

        def constrained_raw(values, lower, upper):
            return torch.tensor(
                [_inverse_sigmoid((float(value) - lower) / (upper - lower)) for value in values],
                dtype=torch.float32,
            )

        centers = [min(max(float(v), self._carrier_center_min), self._carrier_center_max) for v in carrier_centers_hz]
        widths = [min(max(float(v), self._carrier_width_min), self._carrier_width_max) for v in carrier_bandwidths_hz]
        self.threshold_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.10)))
        self.threshold_sharpness_raw = nn.Parameter(torch.tensor(2.0))
        self.peak_temperature_raw = nn.Parameter(torch.tensor(-2.0))
        self.spectral_peak_temperature_raw = nn.Parameter(torch.zeros(2))
        self.filter_centers_raw = nn.Parameter(
            constrained_raw(centers, self._carrier_center_min, self._carrier_center_max)
        )
        self.filter_bandwidths_raw = nn.Parameter(
            constrained_raw(widths, self._carrier_width_min, self._carrier_width_max)
        )
        self.filter_transition_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.15)))
        self.envelope_cutoffs_raw = nn.Parameter(
            torch.tensor([_inverse_sigmoid(v / 200.0) for v in (80.0, 50.0, 50.0)])
        )
        self.envelope_transition_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.10)))
        self.detrend_cutoff_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.10)))
        self.modulation_low_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.10)))
        self.modulation_high_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.25)))
        self.modulation_transition_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.10)))
        self.modulation_gamma_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.50)))
        self.modulation_bias_raw = nn.Parameter(torch.tensor(0.0))
        self.rotation_high_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.60)))
        self.impact_low_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.16)))
        self.band_center_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.20)))
        self.band_width_raw = nn.Parameter(torch.tensor(_inverse_sigmoid(0.25)))

        # Encode the physically useful recipe as a preference, not a nearly
        # discrete decision.  Every branch therefore receives useful gradient
        # from the first upstream update.
        self.filterbank_logits = nn.Parameter(torch.tensor([0.0, 2.0, 0.0]))
        self.envelope_logits = nn.Parameter(torch.tensor([2.0, 0.0, 0.0]))
        self.transient_logits = nn.Parameter(torch.tensor([1.5, 0.0, 0.0]))
        self.frequency_readout_logits = nn.Parameter(
            torch.tensor([[1.5, 0.0], [1.5, 0.0]])
        )
        spectral_centers = torch.logspace(
            torch.log10(torch.tensor(0.5)),
            torch.log10(torch.tensor(48.0)),
            16,
        )
        self.spectral_band_centers_raw = nn.Parameter(
            torch.tensor(
                [
                    _inverse_sigmoid((float(value) - 0.25) / 49.75)
                    for value in spectral_centers
                ]
            )
        )
        self.spectral_band_widths_raw = nn.Parameter(
            torch.full((16,), _inverse_sigmoid((0.35 - 0.08) / 0.92))
        )
        self.spectral_residual_weights = nn.Parameter(
            torch.zeros(len(FEATURE_NAMES), len(OPERATOR_NAMES), 16)
        )
        self.spectral_residual_bias = nn.Parameter(torch.zeros(len(FEATURE_NAMES)))
        self.residual_strength_raw = nn.Parameter(
            torch.full((len(FEATURE_NAMES),), _inverse_softplus(0.25))
        )
        preferred_routes = (0, 0, 0, 0, 0, 1, 2, 1)
        route_prior = torch.zeros(len(FEATURE_NAMES), len(OPERATOR_NAMES))
        for feature_index, operator_index in enumerate(preferred_routes):
            route_prior[feature_index, operator_index] = 2.3
        self.semantic_route_logits = nn.Parameter(route_prior)
        self.register_buffer("rotation_grid_hz", torch.linspace(0.25, 3.0, 24))
        self.register_buffer("impact_grid_hz", torch.linspace(0.75, 45.0, 48))
        self.register_buffer("ratio_grid", torch.linspace(1.0, 16.0, 32))
        self.rotation_posterior_operator_logits = nn.Parameter(
            torch.tensor([0.0, 2.0, 0.0])
        )
        self.impact_posterior_operator_logits = nn.Parameter(
            torch.tensor([0.0, 2.0, 0.0])
        )
        self.rotation_evidence_route_logits = nn.Parameter(
            torch.tensor([1.5, 1.0, 0.0])
        )
        self.impact_evidence_route_logits = nn.Parameter(
            torch.tensor([2.0, 0.0, -1.0])
        )
        self.harmonic_weight_logits = nn.Parameter(torch.zeros(12))
        self.posterior_kernel_width_raw = nn.Parameter(
            torch.tensor(
                (
                    _inverse_softplus(0.12),
                    _inverse_softplus(0.35),
                    _inverse_softplus(0.90),
                )
            )
        )
        self.posterior_temperature_raw = nn.Parameter(
            torch.tensor((_inverse_softplus(0.35), _inverse_softplus(0.35)))
        )
        self.rotation_template_weights = nn.Parameter(
            torch.zeros(self.rotation_grid_hz.numel(), len(OPERATOR_NAMES), 16)
        )
        self.impact_template_weights = nn.Parameter(
            torch.zeros(self.impact_grid_hz.numel(), len(OPERATOR_NAMES), 16)
        )
        self.ratio_template_weights = nn.Parameter(
            torch.zeros(self.ratio_grid.numel(), len(OPERATOR_NAMES), 16)
        )
        self.ratio_template_strength_raw = nn.Parameter(
            torch.tensor(_inverse_softplus(0.10))
        )
        self.ratio_kernel_width_raw = nn.Parameter(
            torch.tensor(_inverse_softplus(0.30))
        )

    @property
    def posterior_slices(self) -> Dict[str, slice]:
        rotation_end = int(self.rotation_grid_hz.numel())
        impact_end = rotation_end + int(self.impact_grid_hz.numel())
        return {
            "rotation": slice(0, rotation_end),
            "impact": slice(rotation_end, impact_end),
            "ratio": slice(impact_end, impact_end + int(self.ratio_grid.numel())),
        }

    @property
    def semantic_evidence_dim(self) -> int:
        return sum(
            int(grid.numel())
            for grid in (self.rotation_grid_hz, self.impact_grid_hz, self.ratio_grid)
        )

    def _carrier_parameters(self):
        centers = self._carrier_center_min + (
            self._carrier_center_max - self._carrier_center_min
        ) * torch.sigmoid(self.filter_centers_raw)
        widths = self._carrier_width_min + (
            self._carrier_width_max - self._carrier_width_min
        ) * torch.sigmoid(self.filter_bandwidths_raw)
        transition = 10.0 + 490.0 * torch.sigmoid(self.filter_transition_raw)
        return centers, widths, transition

    def _frequency_axis(self, length: int, reference: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfftfreq(
            length,
            d=1.0 / self.sample_rate_hz,
            device=reference.device,
            dtype=reference.dtype,
        )

    def _soft_low_pass(
        self, values: torch.Tensor, cutoff_hz: torch.Tensor, transition_hz: torch.Tensor
    ) -> torch.Tensor:
        spectrum = torch.fft.rfft(values, dim=-1)
        frequencies = self._frequency_axis(values.shape[-1], values)
        mask = torch.sigmoid((cutoff_hz - frequencies) / transition_hz)
        return torch.fft.irfft(spectrum * mask, n=values.shape[-1], dim=-1)

    def _carrier_filterbank(self, signal: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.rfft(signal, dim=-1)
        frequencies = self._frequency_axis(signal.shape[-1], signal).view(1, -1)
        centers, widths, transition = self._carrier_parameters()
        lower = (centers - widths / 2.0).view(-1, 1)
        upper = (centers + widths / 2.0).view(-1, 1)
        masks = torch.sigmoid((frequencies - lower) / transition)
        masks = masks * torch.sigmoid((upper - frequencies) / transition)
        filtered = torch.fft.irfft(
            spectrum.unsqueeze(1) * masks.unsqueeze(0),
            n=signal.shape[-1],
            dim=-1,
        )
        weights = torch.softmax(self.filterbank_logits, dim=0).view(1, -1, 1)
        return (filtered * weights).sum(dim=1)

    def _preprocess(self, signal: torch.Tensor) -> torch.Tensor:
        threshold = 0.5 * torch.sigmoid(self.threshold_raw)
        sharpness = 1.0 + F.softplus(self.threshold_sharpness_raw)
        shrunk = signal * torch.sigmoid(sharpness * (signal.abs() - threshold))
        return self._carrier_filterbank(shrunk)

    def _operator_bank(self, carrier: torch.Tensor) -> torch.Tensor:
        cutoffs = 5.0 + 195.0 * torch.sigmoid(self.envelope_cutoffs_raw)
        transition = 0.25 + 19.75 * torch.sigmoid(self.envelope_transition_raw)
        hilbert = self._soft_low_pass(_hilbert_envelope(carrier), cutoffs[0], transition)
        rectified = self._soft_low_pass(carrier.abs(), cutoffs[1], transition)
        local_rms = torch.sqrt(
            self._soft_low_pass(carrier.square(), cutoffs[2], transition).clamp_min(0.0)
            + self.eps
        )
        envelope_candidates = torch.stack((hilbert, rectified, local_rms), dim=1)
        envelope_weights = torch.softmax(self.envelope_logits, dim=0).view(1, -1, 1)
        envelope = (envelope_candidates * envelope_weights).sum(dim=1)

        detrend_cutoff = 0.25 + 9.75 * torch.sigmoid(self.detrend_cutoff_raw)
        slow_trend = self._soft_low_pass(envelope, detrend_cutoff, transition)
        high_pass = (envelope - slow_trend).abs()
        derivative_scale = self.sample_rate_hz / (2.0 * torch.pi * 10.0)
        raw_difference = F.pad(envelope[:, 1:] - envelope[:, :-1], (1, 0))
        difference = raw_difference.abs() * derivative_scale
        difference_rms = torch.sqrt(
            self._soft_low_pass(raw_difference.square(), cutoffs[2], transition).clamp_min(0.0)
            + self.eps
        ) * derivative_scale
        transient_candidates = torch.stack((difference, high_pass, difference_rms), dim=1)
        transient_weights = torch.softmax(self.transient_logits, dim=0).view(1, -1, 1)
        transient = (transient_candidates * transient_weights).sum(dim=1)
        return torch.stack((carrier, envelope, transient), dim=1)

    def _modulation_statistics(self, operators: torch.Tensor):
        centered = operators - operators.mean(dim=-1, keepdim=True)
        window = torch.hann_window(
            operators.shape[-1], dtype=operators.dtype, device=operators.device
        ).view(1, 1, -1)
        power = torch.fft.rfft(centered * window, dim=-1).abs().square() + self.eps
        frequencies = self._frequency_axis(operators.shape[-1], operators).view(1, 1, -1)
        rotation_low = 0.20 + torch.sigmoid(self.modulation_low_raw)
        rotation_high = 2.0 + 1.5 * torch.sigmoid(self.rotation_high_raw)
        impact_low = 0.75 + 1.5 * torch.sigmoid(self.impact_low_raw)
        impact_high = 20.0 + 80.0 * torch.sigmoid(self.modulation_high_raw)
        transition = 0.05 + 0.45 * torch.sigmoid(self.modulation_transition_raw)
        gamma = 0.1 + 0.9 * torch.sigmoid(self.modulation_gamma_raw)
        impact_bias = 2.0 * torch.tanh(self.modulation_bias_raw)
        temperatures = 0.05 + F.softplus(self.spectral_peak_temperature_raw)

        def spectral_readout(low, high, temperature, frequency_bias, readout_index):
            mask = torch.sigmoid((frequencies - low) / transition)
            mask = mask * torch.sigmoid((high - frequencies) / transition)
            masked_power = power.pow(gamma)
            masked_power = masked_power * (frequencies + 0.1).pow(frequency_bias)
            masked_power = masked_power * mask
            logits = torch.log(
                masked_power.clamp_min(torch.finfo(masked_power.dtype).tiny)
            )
            weights = torch.softmax(logits / temperature, dim=-1)
            soft_peak = (weights * frequencies).sum(dim=-1)
            centroid_power = masked_power
            centroid = (centroid_power * frequencies).sum(dim=-1) / (
                centroid_power.sum(dim=-1) + self.eps
            )
            readout_weights = torch.softmax(
                self.frequency_readout_logits[readout_index], dim=-1
            )
            combined = readout_weights[0] * soft_peak + readout_weights[1] * centroid
            return combined, soft_peak, centroid, mask

        rotation_frequency, rotation_soft_peak, rotation_centroid, _ = spectral_readout(
            rotation_low, rotation_high, temperatures[0], 0.0, 0
        )
        impact_frequency, impact_soft_peak, impact_readout_centroid, impact_mask = spectral_readout(
            impact_low, impact_high, temperatures[1], impact_bias, 1
        )
        weighted_power = power.pow(gamma)
        weighted_power = weighted_power * (frequencies + 0.1).pow(impact_bias)
        weighted_power = weighted_power * impact_mask
        weight_sum = weighted_power.sum(dim=-1) + self.eps
        centroid = (weighted_power * frequencies).sum(dim=-1) / weight_sum
        bandwidth = torch.sqrt(
            (
                weighted_power
                * (frequencies - centroid.unsqueeze(-1)).square()
            ).sum(dim=-1)
            / weight_sum
            + self.eps
        )
        mask_sum = impact_mask.sum(dim=-1) + self.eps
        geometric = torch.exp(
            (torch.log(power) * impact_mask).sum(dim=-1) / mask_sum
        )
        arithmetic = (power * impact_mask).sum(dim=-1) / mask_sum
        flatness = geometric / (arithmetic + self.eps)

        band_center = 1.0 + 49.0 * torch.sigmoid(self.band_center_raw)
        band_width = 1.0 + 49.0 * torch.sigmoid(self.band_width_raw)
        band_low = band_center - band_width / 2.0
        band_high = band_center + band_width / 2.0
        learned_band = torch.sigmoid((frequencies - band_low) / transition)
        learned_band = learned_band * torch.sigmoid(
            (band_high - frequencies) / transition
        )
        band_ratio = (power * learned_band).sum(dim=-1) / (
            (power * impact_mask).sum(dim=-1) + self.eps
        )
        return (
            rotation_frequency,
            impact_frequency,
            centroid,
            bandwidth,
            flatness,
            band_ratio,
            rotation_soft_peak,
            rotation_centroid,
            impact_soft_peak,
            impact_readout_centroid,
        )

    def _candidate_features(self, operators: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(operators.square().mean(dim=-1) + self.eps)
        absolute = operators.abs()
        peak_temperature = 0.01 + F.softplus(self.peak_temperature_raw)
        peak_weights = torch.softmax(absolute / peak_temperature, dim=-1)
        crest = (peak_weights * absolute).sum(dim=-1) / (rms + self.eps)
        modulation_depth = operators.std(dim=-1, unbiased=False) / (
            absolute.mean(dim=-1) + self.eps
        )
        derivative_scale = self.sample_rate_hz / (2.0 * torch.pi * 10.0)
        difference = F.pad(operators[..., 1:] - operators[..., :-1], (1, 0))
        difference_rms = torch.sqrt(difference.square().mean(dim=-1) + self.eps) - self.eps ** 0.5
        transient_strength = derivative_scale * difference_rms / (rms + self.eps)
        (
            rotation_frequency,
            impact_frequency,
            spectral_centroid,
            spectral_bandwidth,
            mod_flatness,
            learned_band_ratio,
            rotation_soft_peak,
            rotation_centroid,
            impact_soft_peak,
            impact_readout_centroid,
        ) = self._modulation_statistics(operators)
        impact_rotation_ratio = impact_frequency / (rotation_frequency + self.eps)
        transient_candidates = torch.stack(
            (
                rms[:, 2] / (rms[:, 0] + self.eps),
                transient_strength[:, 1],
                rms[:, 2] / (rms[:, 1] + self.eps),
            ),
            dim=1,
        )
        rotation_candidates = torch.stack(
            (
                rotation_soft_peak[:, 1],
                rotation_centroid[:, 1],
                rotation_frequency[:, 2],
            ),
            dim=1,
        )
        impact_candidates = torch.stack(
            (
                impact_soft_peak[:, 1],
                impact_readout_centroid[:, 1],
                impact_frequency[:, 2],
            ),
            dim=1,
        )
        ratio_candidates = impact_candidates / (rotation_candidates + self.eps)
        semantic_candidates = torch.stack(
            (
                rms,
                crest,
                rotation_candidates,
                impact_candidates,
                ratio_candidates,
                modulation_depth,
                transient_candidates,
                mod_flatness,
            ),
            dim=1,
        )
        route_weights = torch.softmax(self.semantic_route_logits, dim=-1)
        return (semantic_candidates * route_weights.unsqueeze(0)).sum(dim=-1)

    def _spectral_residual_features(self, operators: torch.Tensor) -> torch.Tensor:
        centered = operators - operators.mean(dim=-1, keepdim=True)
        window = torch.hann_window(
            operators.shape[-1], dtype=operators.dtype, device=operators.device
        ).view(1, 1, -1)
        power = torch.fft.rfft(centered * window, dim=-1).abs().square() + self.eps
        frequencies = self._frequency_axis(operators.shape[-1], operators)
        centers = 0.25 + 49.75 * torch.sigmoid(self.spectral_band_centers_raw)
        widths = 0.08 + 0.92 * torch.sigmoid(self.spectral_band_widths_raw)
        log_frequencies = torch.log(frequencies + 0.25).view(1, -1)
        log_centers = torch.log(centers + 0.25).view(-1, 1)
        masks = torch.exp(
            -0.5
            * ((log_frequencies - log_centers) / widths.view(-1, 1)).square()
        )
        band_energy = torch.einsum("bof,kf->bok", power, masks)
        band_energy = band_energy / (masks.sum(dim=-1).view(1, 1, -1) + self.eps)
        reference = power.mean(dim=-1, keepdim=True)
        values = torch.log1p(band_energy / (reference + self.eps))
        return values - values.mean(dim=-1, keepdim=True)

    def _physical_posteriors(
        self, operators: torch.Tensor, spectral_values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        centered = operators - operators.mean(dim=-1, keepdim=True)
        window = torch.hann_window(
            operators.shape[-1], dtype=operators.dtype, device=operators.device
        ).view(1, 1, -1)
        power = torch.fft.rfft(centered * window, dim=-1).abs().square() + self.eps
        frequencies = self._frequency_axis(operators.shape[-1], operators)
        selected = frequencies <= 50.0
        frequencies = frequencies[selected]
        power = power[..., selected]
        gamma = 0.1 + 0.9 * torch.sigmoid(self.modulation_gamma_raw)
        impact_bias = 2.0 * torch.tanh(self.modulation_bias_raw)
        rotation_power = power.pow(gamma)
        impact_power = rotation_power * (frequencies.view(1, 1, -1) + 0.1).pow(
            impact_bias
        )
        rotation_reference = rotation_power.mean(dim=-1, keepdim=True)
        impact_reference = impact_power.mean(dim=-1, keepdim=True)
        rotation_log_power = torch.log1p(
            rotation_power / (rotation_reference + self.eps)
        )
        impact_log_power = torch.log1p(
            impact_power / (impact_reference + self.eps)
        )

        def mixed_spectrum(
            values: torch.Tensor, logits: torch.Tensor
        ) -> torch.Tensor:
            weights = torch.softmax(logits, dim=0).view(1, -1, 1)
            return (values * weights).sum(dim=1)

        def local_score(
            spectrum: torch.Tensor, grid: torch.Tensor, width: torch.Tensor
        ) -> torch.Tensor:
            kernels = torch.exp(
                -0.5
                * (
                    (frequencies.view(1, -1) - grid.view(-1, 1))
                    / width.clamp_min(0.02)
                ).square()
            )
            kernels = kernels / (kernels.sum(dim=-1, keepdim=True) + self.eps)
            return torch.einsum("bf,kf->bk", spectrum, kernels)

        def standardize(scores: torch.Tensor) -> torch.Tensor:
            centered_scores = scores - scores.mean(dim=-1, keepdim=True)
            return centered_scores / (
                centered_scores.std(dim=-1, keepdim=True, unbiased=False) + 1e-3
            )

        widths = 0.02 + F.softplus(self.posterior_kernel_width_raw)
        rotation_spectrum = mixed_spectrum(
            rotation_log_power, self.rotation_posterior_operator_logits
        )
        impact_spectrum = mixed_spectrum(
            impact_log_power, self.impact_posterior_operator_logits
        )
        rotation_direct = local_score(
            rotation_spectrum, self.rotation_grid_hz, widths[0]
        )

        harmonic_numbers = torch.arange(
            1,
            self.harmonic_weight_logits.numel() + 1,
            dtype=operators.dtype,
            device=operators.device,
        )
        harmonic_centers = self.rotation_grid_hz.view(-1, 1) * harmonic_numbers.view(1, -1)
        harmonic_kernels = torch.exp(
            -0.5
            * (
                (frequencies.view(1, 1, -1) - harmonic_centers.unsqueeze(-1))
                / widths[1].clamp_min(0.04)
            ).square()
        )
        valid_harmonics = (harmonic_centers <= 50.0).to(operators.dtype)
        harmonic_kernels = harmonic_kernels * valid_harmonics.unsqueeze(-1)
        harmonic_kernels = harmonic_kernels / (
            harmonic_kernels.sum(dim=-1, keepdim=True) + self.eps
        )
        harmonic_samples = torch.einsum(
            "bf,khf->bkh", rotation_spectrum, harmonic_kernels
        )
        harmonic_weights = torch.softmax(self.harmonic_weight_logits, dim=0)
        harmonic_weights = harmonic_weights.view(1, 1, -1) * valid_harmonics.unsqueeze(0)
        rotation_harmonic = (harmonic_samples * harmonic_weights).sum(dim=-1) / (
            harmonic_weights.sum(dim=-1) + self.eps
        )
        rotation_template = torch.einsum(
            "boc,goc->bg", spectral_values, self.rotation_template_weights
        ) / float((len(OPERATOR_NAMES) * spectral_values.shape[-1]) ** 0.5)
        rotation_components = torch.stack(
            tuple(
                standardize(component)
                for component in (
                    rotation_direct,
                    rotation_harmonic,
                    rotation_template,
                )
            ),
            dim=1,
        )
        rotation_route = torch.softmax(
            self.rotation_evidence_route_logits, dim=0
        ).view(1, -1, 1)
        rotation_scores = (rotation_components * rotation_route).sum(dim=1)
        transition = 0.05 + 0.45 * torch.sigmoid(self.modulation_transition_raw)
        rotation_low = 0.20 + torch.sigmoid(self.modulation_low_raw)
        rotation_high = 2.0 + 1.5 * torch.sigmoid(self.rotation_high_raw)
        rotation_mask = torch.sigmoid(
            (self.rotation_grid_hz - rotation_low) / transition
        ) * torch.sigmoid((rotation_high - self.rotation_grid_hz) / transition)
        rotation_scores = rotation_scores + torch.log(rotation_mask + self.eps)

        impact_narrow = local_score(impact_spectrum, self.impact_grid_hz, widths[1])
        impact_wide = local_score(impact_spectrum, self.impact_grid_hz, widths[2])
        impact_template = torch.einsum(
            "boc,goc->bg", spectral_values, self.impact_template_weights
        ) / float((len(OPERATOR_NAMES) * spectral_values.shape[-1]) ** 0.5)
        impact_components = torch.stack(
            tuple(
                standardize(component)
                for component in (impact_narrow, impact_wide, impact_template)
            ),
            dim=1,
        )
        impact_route = torch.softmax(self.impact_evidence_route_logits, dim=0).view(
            1, -1, 1
        )
        impact_scores = (impact_components * impact_route).sum(dim=1)
        impact_low = 0.75 + 1.5 * torch.sigmoid(self.impact_low_raw)
        impact_high = 20.0 + 80.0 * torch.sigmoid(self.modulation_high_raw)
        impact_mask = torch.sigmoid(
            (self.impact_grid_hz - impact_low) / transition
        ) * torch.sigmoid((impact_high - self.impact_grid_hz) / transition)
        impact_scores = impact_scores + torch.log(impact_mask + self.eps)

        temperatures = 0.05 + F.softplus(self.posterior_temperature_raw)
        rotation_posterior = torch.softmax(
            rotation_scores / temperatures[0], dim=-1
        )
        impact_posterior = torch.softmax(impact_scores / temperatures[1], dim=-1)

        pairwise_ratio = self.impact_grid_hz.view(1, -1) / self.rotation_grid_hz.view(-1, 1)
        ratio_width = 0.05 + F.softplus(self.ratio_kernel_width_raw)
        ratio_mapping = torch.softmax(
            -0.5
            * (
                (self.ratio_grid.view(-1, 1, 1) - pairwise_ratio.unsqueeze(0))
                / ratio_width
            ).square(),
            dim=0,
        )
        joint_posterior = torch.einsum(
            "br,bi->bri", rotation_posterior, impact_posterior
        )
        ratio_mass = torch.einsum("bri,kri->bk", joint_posterior, ratio_mapping)
        ratio_template = torch.einsum(
            "boc,goc->bg", spectral_values, self.ratio_template_weights
        ) / float((len(OPERATOR_NAMES) * spectral_values.shape[-1]) ** 0.5)
        ratio_strength = F.softplus(self.ratio_template_strength_raw)
        ratio_logits = torch.log(ratio_mass + self.eps) + ratio_strength * standardize(
            ratio_template
        )
        ratio_posterior = torch.softmax(ratio_logits, dim=-1)
        return rotation_posterior, impact_posterior, ratio_posterior

    def forward_with_evidence(
        self,
        x: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(
                f"Expected input shaped [batch, 1, time], received {tuple(x.shape)}"
            )
        if x.shape[-1] < 8:
            raise ValueError("The time dimension must contain at least 8 samples")
        carrier = self._preprocess(x[:, 0, :])
        operators = self._operator_bank(carrier)
        physical_anchors = self._candidate_features(operators)
        spectral_values = self._spectral_residual_features(operators)
        residual = torch.einsum(
            "bok,hok->bh", spectral_values, self.spectral_residual_weights
        ) / float((len(OPERATOR_NAMES) * spectral_values.shape[-1]) ** 0.5)
        residual = residual + self.spectral_residual_bias.unsqueeze(0)
        strength = F.softplus(self.residual_strength_raw).unsqueeze(0)
        scales = physical_anchors.new_tensor(PHYSICAL_FEATURE_SCALES).unsqueeze(0)
        calibrated = (
            physical_anchors + scales * strength * torch.tanh(residual)
        ).clamp_min(self.eps)
        rotation, impact, ratio = self._physical_posteriors(
            operators, spectral_values
        )
        rotation_mean = (rotation * self.rotation_grid_hz.unsqueeze(0)).sum(dim=-1)
        impact_mean = (impact * self.impact_grid_hz.unsqueeze(0)).sum(dim=-1)
        ratio_mean = (ratio * self.ratio_grid.unsqueeze(0)).sum(dim=-1)
        features = torch.stack(
            (
                calibrated[:, 0],
                calibrated[:, 1],
                rotation_mean,
                impact_mean,
                ratio_mean,
                calibrated[:, 5],
                calibrated[:, 6],
                calibrated[:, 7],
            ),
            dim=1,
        )
        evidence = torch.cat((rotation, impact, ratio), dim=1)
        return features, evidence

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features, _ = self.forward_with_evidence(x)
        return features

    def routing_weights(self) -> Dict[str, Dict[str, float]]:
        weights = torch.softmax(self.semantic_route_logits.detach(), dim=-1).cpu()
        return {
            feature: {
                slot: float(weights[feature_index, slot_index])
                for slot_index, slot in enumerate(ROUTE_SLOT_NAMES)
            }
            for feature_index, feature in enumerate(FEATURE_NAMES)
        }

    def semantic_routing_weights(self) -> Dict[str, Dict[str, float]]:
        weights = torch.softmax(self.semantic_route_logits.detach(), dim=-1).cpu()
        return {
            feature: {
                candidate: float(weights[feature_index, candidate_index])
                for candidate_index, candidate in enumerate(
                    SEMANTIC_CANDIDATES[feature]
                )
            }
            for feature_index, feature in enumerate(FEATURE_NAMES)
        }

    def architecture_regularization(self) -> torch.Tensor:
        def numerical_saturation_penalty(logits: torch.Tensor) -> torch.Tensor:
            return F.relu(logits.abs() - 12.0).square().mean()

        return torch.stack(
            (
                numerical_saturation_penalty(self.filterbank_logits),
                numerical_saturation_penalty(self.envelope_logits),
                numerical_saturation_penalty(self.transient_logits),
                numerical_saturation_penalty(self.frequency_readout_logits),
                numerical_saturation_penalty(self.semantic_route_logits),
                numerical_saturation_penalty(self.rotation_evidence_route_logits),
                numerical_saturation_penalty(self.impact_evidence_route_logits),
            )
        ).mean()

    def pipeline_state(self) -> Dict[str, object]:
        with torch.no_grad():
            centers, widths, transition = self._carrier_parameters()
            envelope_cutoffs = 5.0 + 195.0 * torch.sigmoid(self.envelope_cutoffs_raw)

            def named_weights(logits: torch.Tensor, names: Sequence[str]) -> Dict[str, float]:
                values = torch.softmax(logits, dim=-1).cpu()
                return {name: float(values[index]) for index, name in enumerate(names)}

            continuous = {
                "soft_threshold": float((0.5 * torch.sigmoid(self.threshold_raw)).cpu()),
                "threshold_sharpness": float((1.0 + F.softplus(self.threshold_sharpness_raw)).cpu()),
                "carrier_centers_hz": [float(v) for v in centers.cpu()],
                "carrier_bandwidths_hz": [float(v) for v in widths.cpu()],
                "carrier_transition_hz": float(transition.cpu()),
                "analysis_window_seconds": float(
                    self.analysis_windows.duration_seconds().cpu()
                ),
                "envelope_cutoffs_hz": [float(v) for v in envelope_cutoffs.cpu()],
                "detrend_cutoff_hz": float((0.25 + 9.75 * torch.sigmoid(self.detrend_cutoff_raw)).cpu()),
                "rotation_low_hz": float((0.20 + torch.sigmoid(self.modulation_low_raw)).cpu()),
                "rotation_high_hz": float((2.0 + 1.5 * torch.sigmoid(self.rotation_high_raw)).cpu()),
                "impact_low_hz": float((0.75 + 1.5 * torch.sigmoid(self.impact_low_raw)).cpu()),
                "modulation_high_hz": float((20.0 + 80.0 * torch.sigmoid(self.modulation_high_raw)).cpu()),
                "modulation_power_gamma": float((0.1 + 0.9 * torch.sigmoid(self.modulation_gamma_raw)).cpu()),
                "modulation_frequency_bias": float((2.0 * torch.tanh(self.modulation_bias_raw)).cpu()),
                "rotation_peak_temperature": float((0.05 + F.softplus(self.spectral_peak_temperature_raw[0])).cpu()),
                "impact_peak_temperature": float((0.05 + F.softplus(self.spectral_peak_temperature_raw[1])).cpu()),
                "modulation_band_center_hz": float((1.0 + 49.0 * torch.sigmoid(self.band_center_raw)).cpu()),
                "modulation_band_width_hz": float((1.0 + 49.0 * torch.sigmoid(self.band_width_raw)).cpu()),
                "spectral_band_centers_hz": [
                    float(value)
                    for value in (
                        0.25 + 49.75 * torch.sigmoid(self.spectral_band_centers_raw)
                    ).cpu()
                ],
                "spectral_band_width_octaves": [
                    float(value)
                    for value in (
                        0.08 + 0.92 * torch.sigmoid(self.spectral_band_widths_raw)
                    ).cpu()
                ],
            }
            residual_strength = F.softplus(self.residual_strength_raw).cpu()
            residual_weight_rms = self.spectral_residual_weights.square().mean(
                dim=(1, 2)
            ).sqrt().cpu()
            return {
                "continuous_parameters": continuous,
                "operator_weights": {
                    "carrier_filterbank": named_weights(
                        self.filterbank_logits, ("narrow_3khz", "medium_3khz", "wide_3khz")
                    ),
                    "normalization": {"identity": 1.0},
                    "envelope": named_weights(self.envelope_logits, ("hilbert", "rectified_low_pass", "local_rms")),
                    "transient": named_weights(self.transient_logits, ("first_difference", "envelope_high_pass", "difference_rms")),
                },
                "feature_routes": self.routing_weights(),
                "semantic_candidates": SEMANTIC_CANDIDATES,
                "semantic_routes": self.semantic_routing_weights(),
                "semantic_residual": {
                    feature: {
                        "strength": float(residual_strength[index]),
                        "spectral_weight_rms": float(residual_weight_rms[index]),
                    }
                    for index, feature in enumerate(FEATURE_NAMES)
                },
                "physical_posteriors": {
                    "rotation_grid_hz": [float(value) for value in self.rotation_grid_hz.cpu()],
                    "impact_grid_hz": [float(value) for value in self.impact_grid_hz.cpu()],
                    "ratio_grid": [float(value) for value in self.ratio_grid.cpu()],
                    "rotation_operator_weights": named_weights(
                        self.rotation_posterior_operator_logits, OPERATOR_NAMES
                    ),
                    "impact_operator_weights": named_weights(
                        self.impact_posterior_operator_logits, OPERATOR_NAMES
                    ),
                    "rotation_evidence_weights": named_weights(
                        self.rotation_evidence_route_logits,
                        ("direct_peak", "harmonic_comb", "learned_template"),
                    ),
                    "impact_evidence_weights": named_weights(
                        self.impact_evidence_route_logits,
                        ("narrow_band", "wide_band", "learned_template"),
                    ),
                    "posterior_temperatures": [
                        float(value)
                        for value in (
                            0.05 + F.softplus(self.posterior_temperature_raw)
                        ).cpu()
                    ],
                    "kernel_widths_hz": [
                        float(value)
                        for value in (
                            0.02 + F.softplus(self.posterior_kernel_width_raw)
                        ).cpu()
                    ],
                    "ratio_template_strength": float(
                        F.softplus(self.ratio_template_strength_raw).cpu()
                    ),
                },
            }


class PhysicalFeatureNormalizer(nn.Module):
    """Batch-independent scaling for the eight named physical quantities."""

    def __init__(
        self,
        scales: Sequence[float] = PHYSICAL_FEATURE_SCALES,
    ) -> None:
        super().__init__()
        if len(scales) != len(FEATURE_NAMES) or any(float(value) <= 0 for value in scales):
            raise ValueError("scales must provide eight positive physical reference values")
        self.register_buffer("scales", torch.tensor(tuple(scales), dtype=torch.float32))
        self.weight = nn.Parameter(torch.ones(len(FEATURE_NAMES)))
        self.bias = nn.Parameter(torch.zeros(len(FEATURE_NAMES)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
            raise ValueError("features must be shaped [batch, 8]")
        scales = self.scales.to(dtype=features.dtype, device=features.device)
        return torch.asinh(features / scales) * self.weight + self.bias


class PhysicalEvidenceNormalizer(nn.Module):
    """Stable log coordinates for probabilities on explicit physical grids."""

    def __init__(self, feature_layer: DifferentiableFeatureLayer) -> None:
        super().__init__()
        self.posterior_slices = feature_layer.posterior_slices
        self.evidence_dim = feature_layer.semantic_evidence_dim
        self.weight = nn.Parameter(torch.ones(self.evidence_dim))
        self.bias = nn.Parameter(torch.zeros(self.evidence_dim))

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        if evidence.ndim != 2 or evidence.shape[1] != self.evidence_dim:
            raise ValueError(
                f"semantic evidence must be shaped [batch, {self.evidence_dim}]"
            )
        segments = []
        for posterior_slice in self.posterior_slices.values():
            values = torch.log(evidence[:, posterior_slice].clamp_min(1e-8))
            values = values - values.mean(dim=-1, keepdim=True)
            segments.append(values / 4.0)
        normalized = torch.cat(segments, dim=1)
        return normalized * self.weight + self.bias


class GatedResidualBlock(nn.Module):
    """Stable feature interaction block with a learnable residual gate."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.normalization = nn.LayerNorm(width)
        self.value = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.gate = nn.Linear(width, width)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        normalized = self.normalization(values)
        return values + torch.sigmoid(self.gate(normalized)) * self.value(normalized)


class RecordingEvidencePool(nn.Module):
    """Combine window-level class evidence with mean and light attention pooling."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Tanh(),
            nn.Linear(feature_dim, 1),
        )
        self.pool_logits = nn.Parameter(torch.tensor([2.0, 0.0]))

    def forward(
        self,
        normalized_features: torch.Tensor,
        window_logits: torch.Tensor,
        recording_index: torch.Tensor,
        recording_count: int,
    ) -> torch.Tensor:
        if normalized_features.shape[0] != window_logits.shape[0]:
            raise ValueError("features and window logits must have equal length")
        if recording_index.ndim != 1 or recording_index.shape[0] != window_logits.shape[0]:
            raise ValueError("recording_index must provide one index per window")
        if recording_count <= 0:
            raise ValueError("recording_count must be positive")
        pool_weights = torch.softmax(self.pool_logits, dim=0)
        recording_logits: List[torch.Tensor] = []
        for index in range(recording_count):
            selected = recording_index == index
            if not bool(selected.any()):
                raise ValueError(f"recording_index contains no windows for recording {index}")
            features = normalized_features[selected]
            logits = window_logits[selected]
            mean_pool = logits.mean(dim=0)
            attention_weights = torch.softmax(
                self.attention(features).squeeze(-1), dim=0
            )
            attention_pool = (attention_weights.unsqueeze(-1) * logits).sum(dim=0)
            recording_logits.append(
                pool_weights[0] * mean_pool
                + pool_weights[1] * attention_pool
            )
        return torch.stack(recording_logits)

    def pooling_state(self) -> Dict[str, object]:
        with torch.no_grad():
            weights = torch.softmax(self.pool_logits, dim=0).cpu()
            return {
                "pool_weights": {
                    "mean": float(weights[0]),
                    "attention": float(weights[1]),
                },
            }


def _uniform_like(
    tensor: torch.Tensor, low: float, high: float, generator: torch.Generator
) -> torch.Tensor:
    draw = torch.rand(tensor.shape, dtype=tensor.dtype, generator=generator)
    return tensor.new_tensor(low) + (high - low) * draw.to(device=tensor.device)


def _assign_boxed(
    parameter: nn.Parameter,
    lower: float,
    upper: float,
    generator: torch.Generator,
    *,
    edge: float = 0.05,
) -> int:
    physical_low = lower + edge * (upper - lower)
    physical_high = upper - edge * (upper - lower)
    physical = _uniform_like(parameter.data, physical_low, physical_high, generator)
    fraction = ((physical - lower) / (upper - lower)).clamp(1e-6, 1.0 - 1e-6)
    parameter.data.copy_(torch.logit(fraction))
    return int(parameter.numel())


def _assign_offset_softplus(
    parameter: nn.Parameter,
    offset: float,
    low: float,
    high: float,
    generator: torch.Generator,
) -> int:
    physical = _uniform_like(parameter.data, low, high, generator)
    parameter.data.copy_(torch.log(torch.expm1((physical - offset).clamp(min=1e-6))))
    return int(parameter.numel())


def _assign_logits(
    parameter: nn.Parameter, generator: torch.Generator, low: float = -2.0, high: float = 2.0
) -> int:
    parameter.data.copy_(_uniform_like(parameter.data, low, high, generator))
    return int(parameter.numel())


def randomize_feature_layer_priors(
    layer: DifferentiableFeatureLayer, generator: torch.Generator
) -> int:
    """Replace designed priors. Keep analysis duration and zero templates."""

    rewritten = 0
    rewritten += _assign_boxed(layer.threshold_raw, 0.0, 0.5, generator)
    rewritten += _assign_offset_softplus(layer.threshold_sharpness_raw, 1.0, 1.2, 8.0, generator)
    rewritten += _assign_offset_softplus(layer.peak_temperature_raw, 0.01, 0.08, 2.0, generator)
    rewritten += _assign_offset_softplus(
        layer.spectral_peak_temperature_raw, 0.05, 0.08, 2.0, generator
    )
    rewritten += _assign_boxed(layer.filter_centers_raw, 2950.0, 3050.0, generator)
    rewritten += _assign_boxed(layer.filter_bandwidths_raw, 300.0, 1600.0, generator)
    rewritten += _assign_boxed(layer.filter_transition_raw, 10.0, 500.0, generator)
    rewritten += _assign_boxed(layer.envelope_cutoffs_raw, 5.0, 200.0, generator)
    rewritten += _assign_boxed(layer.envelope_transition_raw, 0.25, 20.0, generator)
    rewritten += _assign_boxed(layer.detrend_cutoff_raw, 0.25, 10.0, generator)
    rewritten += _assign_boxed(layer.modulation_low_raw, 0.20, 1.20, generator)
    rewritten += _assign_boxed(layer.modulation_high_raw, 20.0, 100.0, generator)
    rewritten += _assign_boxed(layer.modulation_transition_raw, 0.05, 0.50, generator)
    rewritten += _assign_boxed(layer.modulation_gamma_raw, 0.1, 1.0, generator)
    bias = _uniform_like(layer.modulation_bias_raw, -1.9, 1.9, generator)
    layer.modulation_bias_raw.data.copy_(torch.atanh((bias / 2.0).clamp(-0.999, 0.999)))
    rewritten += int(layer.modulation_bias_raw.numel())
    rewritten += _assign_boxed(layer.rotation_high_raw, 2.0, 3.5, generator)
    rewritten += _assign_boxed(layer.impact_low_raw, 0.75, 2.25, generator)
    rewritten += _assign_boxed(layer.band_center_raw, 1.0, 50.0, generator)
    rewritten += _assign_boxed(layer.band_width_raw, 1.0, 50.0, generator)
    rewritten += _assign_logits(layer.filterbank_logits, generator)
    rewritten += _assign_logits(layer.envelope_logits, generator)
    rewritten += _assign_logits(layer.transient_logits, generator)
    rewritten += _assign_logits(layer.frequency_readout_logits, generator)
    rewritten += _assign_boxed(layer.spectral_band_centers_raw, 0.25, 50.0, generator)
    rewritten += _assign_boxed(layer.spectral_band_widths_raw, 0.08, 1.0, generator)
    rewritten += _assign_offset_softplus(layer.residual_strength_raw, 0.0, 0.05, 1.0, generator)
    rewritten += _assign_logits(layer.semantic_route_logits, generator)
    rewritten += _assign_logits(layer.rotation_posterior_operator_logits, generator)
    rewritten += _assign_logits(layer.impact_posterior_operator_logits, generator)
    rewritten += _assign_logits(layer.rotation_evidence_route_logits, generator)
    rewritten += _assign_logits(layer.impact_evidence_route_logits, generator)
    rewritten += _assign_logits(layer.harmonic_weight_logits, generator)
    rewritten += _assign_offset_softplus(
        layer.posterior_kernel_width_raw, 0.02, 0.05, 2.0, generator
    )
    rewritten += _assign_offset_softplus(
        layer.posterior_temperature_raw, 0.05, 0.08, 1.5, generator
    )
    rewritten += _assign_offset_softplus(
        layer.ratio_template_strength_raw, 0.0, 0.02, 1.0, generator
    )
    rewritten += _assign_offset_softplus(layer.ratio_kernel_width_raw, 0.05, 0.08, 2.0, generator)
    return rewritten


class DifferentiableFeatureMLP(nn.Module):
    """Eight-dimensional differentiable feature interface plus a shallow MLP."""

    def __init__(
        self,
        out_dim: int,
        hidden_dims: Sequence[int] = (64, 64, 64),
        dropout: float = 0.1,
        sample_rate_hz: float = 8192.0,
        feature_layer: Optional[DifferentiableFeatureLayer] = None,
    ) -> None:
        super().__init__()
        if out_dim <= 0:
            raise ValueError("out_dim must be positive")
        if any(int(width) <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.feature_layer = feature_layer or DifferentiableFeatureLayer(
            sample_rate_hz=sample_rate_hz
        )
        self.out_dim = int(out_dim)
        self.hidden_dims = tuple(int(width) for width in hidden_dims)
        self.dropout = float(dropout)
        self.feature_normalizer = PhysicalFeatureNormalizer()
        self.evidence_normalizer = PhysicalEvidenceNormalizer(self.feature_layer)
        layers: List[nn.Module] = []
        in_dim = len(FEATURE_NAMES) + self.feature_layer.semantic_evidence_dim
        for width in self.hidden_dims:
            width = int(width)
            if width == in_dim:
                layers.append(GatedResidualBlock(width, dropout))
            else:
                layers.extend(
                    (
                        nn.Linear(in_dim, width),
                        nn.LayerNorm(width),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    )
                )
            in_dim = width
        self.mlp = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, int(out_dim))
        self.evidence_pool = RecordingEvidencePool(
            len(FEATURE_NAMES) + self.feature_layer.semantic_evidence_dim
        )

    def uniform_semantic_evidence(
        self, batch_size: int, reference: torch.Tensor
    ) -> torch.Tensor:
        segments = []
        for posterior_slice in self.feature_layer.posterior_slices.values():
            width = posterior_slice.stop - posterior_slice.start
            segments.append(reference.new_full((int(batch_size), width), 1.0 / width))
        return torch.cat(segments, dim=1)

    def _semantic_input(
        self, features: torch.Tensor, evidence: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if evidence is None:
            evidence = self.uniform_semantic_evidence(features.shape[0], features)
        return torch.cat(
            (
                self.feature_normalizer(features),
                self.evidence_normalizer(evidence),
            ),
            dim=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        channel_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        features, evidence = self.feature_layer.forward_with_evidence(
            x, channel_mask=channel_mask
        )
        predictions = self.forward_feature_vectors(features, evidence)
        if return_features:
            return predictions, features
        return predictions

    def forward_feature_vectors(
        self, features: torch.Tensor, evidence: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        semantic_input = self._semantic_input(features, evidence)
        embedding = self.mlp(semantic_input)
        return self.classifier(embedding)

    def forward_feature_recordings(
        self,
        features: torch.Tensor,
        recording_index: torch.Tensor,
        recording_count: int,
        evidence: Optional[torch.Tensor] = None,
        return_window_logits: bool = False,
    ):
        semantic_input = self._semantic_input(features, evidence)
        window_embeddings = self.mlp(semantic_input)
        window_logits = self.classifier(window_embeddings)
        recording_logits = self.evidence_pool(
            semantic_input,
            window_logits,
            recording_index,
            recording_count,
        )
        if return_window_logits:
            return recording_logits, window_logits
        return recording_logits

    def forward_recordings(
        self,
        x: torch.Tensor,
        recording_index: torch.Tensor,
        recording_count: int,
        return_features: bool = False,
        channel_mask: Optional[torch.Tensor] = None,
    ):
        features, evidence = self.feature_layer.forward_with_evidence(
            x, channel_mask=channel_mask
        )
        recording_logits, window_logits = self.forward_feature_recordings(
            features,
            recording_index,
            recording_count,
            evidence=evidence,
            return_window_logits=True,
        )
        if return_features:
            return recording_logits, window_logits, features
        return recording_logits


@dataclass(frozen=True)
class TrainingStage:
    phase: TrainingPhase
    epochs: int

    def __post_init__(self) -> None:
        if self.phase not in ("physics", "downstream", "upstream", "joint"):
            raise ValueError(f"Unknown training phase: {self.phase}")
        if self.epochs <= 0:
            raise ValueError("Each training stage must have a positive epoch count")


def build_three_stage_schedule(
    downstream_epochs: int,
    upstream_epochs: int,
    joint_epochs: int,
) -> List[TrainingStage]:
    """Build the required downstream -> upstream -> joint schedule."""

    return [
        TrainingStage("downstream", int(downstream_epochs)),
        TrainingStage("upstream", int(upstream_epochs)),
        TrainingStage("joint", int(joint_epochs)),
    ]


def build_joint_schedule(epochs: int) -> List[TrainingStage]:
    """Build a single end-to-end stage with every parameter trainable."""

    return [TrainingStage("joint", int(epochs))]


def build_warmup_joint_schedule(
    warmup_epochs: int, joint_epochs: int
) -> List[TrainingStage]:
    """Calibrate the downstream reader before end-to-end co-adaptation."""

    return [
        TrainingStage("downstream", int(warmup_epochs)),
        TrainingStage("joint", int(joint_epochs)),
    ]


def build_physics_downstream_schedule(
    physics_epochs: int, downstream_epochs: int
) -> List[TrainingStage]:
    """Calibrate frequency-specific physics before fitting the task reader."""

    return [
        TrainingStage("physics", int(physics_epochs)),
        TrainingStage("downstream", int(downstream_epochs)),
    ]


def set_training_phase(model: DifferentiableFeatureMLP, phase: TrainingPhase) -> None:
    """Set trainable parameters without cutting the upstream gradient path."""

    if phase not in ("physics", "downstream", "upstream", "joint"):
        raise ValueError(f"Unknown training phase: {phase}")
    train_upstream = phase in ("physics", "upstream", "joint")
    train_downstream = phase in ("downstream", "joint")
    for name, parameter in model.feature_layer.named_parameters():
        if phase == "physics":
            parameter.requires_grad_(name in PHYSICS_CALIBRATION_PARAMETER_NAMES)
        else:
            parameter.requires_grad_(train_upstream)
        if name == "analysis_windows.duration_raw" and phase != "joint":
            parameter.requires_grad_(False)
    for parameter in model.feature_normalizer.parameters():
        parameter.requires_grad_(train_downstream)
    for parameter in model.evidence_normalizer.parameters():
        parameter.requires_grad_(train_downstream)
    for parameter in model.mlp.parameters():
        parameter.requires_grad_(train_downstream)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(train_downstream)
    for parameter in model.evidence_pool.parameters():
        parameter.requires_grad_(train_downstream)
    model.feature_layer.train(train_upstream)
    model.feature_normalizer.train(train_downstream)
    model.evidence_normalizer.train(train_downstream)
    model.mlp.train(train_downstream)
    model.classifier.train(train_downstream)
    model.evidence_pool.train(train_downstream)


def fit_three_stage(
    model: DifferentiableFeatureMLP,
    train_loader: Iterable[Sequence[torch.Tensor]],
    criterion: nn.Module,
    schedule: Sequence[TrainingStage],
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    architecture_regularization_weight: float = 1e-3,
    grad_clip: Optional[float] = 1.0,
    device: Optional[torch.device | str] = None,
) -> List[Dict[str, float | int | str]]:
    """Fit classification or regression tasks with the three-stage protocol.

    The loader may yield additional values (for example sample IDs); only its
    first two elements are interpreted as input and target.  A new optimizer is
    created at every stage so frozen parameters cannot retain stale updates.
    A small anti-collapse term keeps soft choices trainable while the recipe is
    still being discovered; routes can be pruned after training if desired.
    """

    if not schedule:
        raise ValueError("schedule must contain at least one training stage")
    if architecture_regularization_weight < 0:
        raise ValueError("architecture_regularization_weight must be non-negative")
    device_object = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(device_object)
    history: List[Dict[str, float | int | str]] = []
    global_epoch = 0

    for stage in schedule:
        set_training_phase(model, stage.phase)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError(f"Training phase {stage.phase!r} has no trainable parameters")
        optimizer = torch.optim.AdamW(
            trainable, lr=float(lr), weight_decay=float(weight_decay)
        )

        for phase_epoch in range(1, stage.epochs + 1):
            model.train()
            set_training_phase(model, stage.phase)
            total_loss = 0.0
            total_task_loss = 0.0
            total_architecture_regularization = 0.0
            total_examples = 0
            for batch in train_loader:
                if len(batch) < 2:
                    raise ValueError("Each training batch must provide inputs and targets")
                inputs = batch[0].to(device_object)
                targets = batch[1].to(device_object)
                optimizer.zero_grad(set_to_none=True)
                predictions = model(inputs)
                task_loss = criterion(predictions, targets)
                architecture_regularization = (
                    model.feature_layer.architecture_regularization()
                )
                loss = task_loss + (
                    float(architecture_regularization_weight)
                    * architecture_regularization
                )
                loss.backward()
                if grad_clip is not None and grad_clip > 0:
                    nn.utils.clip_grad_norm_(trainable, float(grad_clip))
                optimizer.step()
                batch_size = int(inputs.shape[0])
                total_loss += float(loss.detach().item()) * batch_size
                total_task_loss += float(task_loss.detach().item()) * batch_size
                total_architecture_regularization += (
                    float(architecture_regularization.detach().item()) * batch_size
                )
                total_examples += batch_size

            if total_examples == 0:
                raise ValueError("train_loader produced no examples")
            global_epoch += 1
            history.append(
                {
                    "phase": stage.phase,
                    "phase_epoch": phase_epoch,
                    "global_epoch": global_epoch,
                    "loss": total_loss / total_examples,
                    "task_loss": total_task_loss / total_examples,
                    "architecture_regularization": (
                        total_architecture_regularization / total_examples
                    ),
                }
            )

    return history


__all__ = [
    "FEATURE_NAMES",
    "ARCHITECTURE_VERSION",
    "OPERATOR_NAMES",
    "ROUTE_SLOT_NAMES",
    "DifferentiableFeatureLayer",
    "DifferentiableFeatureMLP",
    "GatedResidualBlock",
    "PhysicalFeatureNormalizer",
    "PHYSICAL_FEATURE_SCALES",
    "RecordingEvidencePool",
    "TrainingStage",
    "build_three_stage_schedule",
    "build_joint_schedule",
    "build_warmup_joint_schedule",
    "build_physics_downstream_schedule",
    "fit_three_stage",
    "randomize_feature_layer_priors",
    "set_training_phase",
]
