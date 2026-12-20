#!/usr/bin/env python3
"""One operator library, one training procedure, one config per physical scene.

Scenes
------
steel  flash-excited 304 plates, label = thickness, nuisance = plate size.
       Held-out unit: one plate shape (leave-one-shape-out).
prism  rotating prism, label = number of sides N, nuisance = rotation speed.
       Held-out unit: one speed gear (leave-one-gear-out).

Both are multiplicative couplings: an observed frequency is the target times
an unknown scale. Each scene's config only chooses operators from dpf.ops and
gives the physical bounds of their parameters:

- steel: Gaussian bands bounded to the coincidence frequency of 0.6-3 mm
  plates (f_c = c0^2 / (2 pi c_b h), no L in it), each read out as a decay
  rate [1/s] and a level inside a soft window [s];
- prism: one band on the 3 kHz carrier, its log envelope, the whitened
  modulation spectrum, a harmonic-comb read-out of the rotation frequency
  f_rot [Hz] bounded to 0.3-3 Hz, and the spectrum sampled at fixed ratios
  r f_rot (log f = log f_rot + log r): dimensionless, so f_rot drops out.

Training is the same everywhere: cross-entropy on the target label only (no
auxiliary physical targets in either scene), AdamW, head lr 3e-3, front-end
lr --frontend-lr, OneCycle, batch 32, --epochs, last epoch reported, the test
split never used for any choice. Scene-specific training draws: steel adds a
noise floor and a microphone tilt (as before); prism draws a random crop.

Models (--models): dpf (learned), dpf_frozen (front-end lr 0); dpf3 (prism: the
order layer reads the un-whitened envelope spectrum and both carrier sidebands
at r f_rot, the comb reads envelope and sidebands with a learnable whitening
strength, and training draws time-dilated crops; dpf3_noaug / dpf3_nosb /
dpf2 (comb as before) / dpf2_* / dpf_aug remove or isolate its parts); dpf4 (dpf3
with the rotation frequency as a latent variable: the readings are taken at
every candidate frequency and the class likelihood is marginalised over the
comb's posterior, so the choice of peak has a gradient); and per scene
ablations: steel_free (no bound on band centres), steel_decay /
steel_decay_frozen (decay rates only, the part the theory covers), prism_absolute (same
operators but the modulation spectrum read at fixed absolute frequencies,
i.e. no ratio layer), prism_flank_frozen (front-end frozen, carrier band
placed by hand so 3 kHz sits about one sigma down its flank).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "diffphys" / "scripts"))
import routes
import ops  # noqa: E402

C_AIR = 343.0
C_BEND = math.sqrt(1.93e11 / (12 * 8000.0 * (1 - 0.29**2)))


def coincidence_hz(h_m: float) -> float:
    return C_AIR**2 / (2 * math.pi * C_BEND * h_m)


CONFIG = {
    "steel": {
        "bands": 4,
        "centre_bounds": (coincidence_hz(3.0e-3), coincidence_hz(0.6e-3)),
        "width_bounds": (1.0 / 3.0, 3.0),
        "start_bounds": (0.001, 0.3),
        "length_bounds": (0.01, 1.0),
        "start_init": 0.01,
        "length_init": 0.2,
        "edge_s": 0.005,
        "decay_only": False,
        "invariance": 0.0,
        "centre_init": None,
        "width_init": None,
    },
    "prism": {
        "carrier_bounds": (2950.0, 3050.0),
        "carrier_width_bounds": (0.03, 0.12),
        "carrier_init": 3000.0,
        "carrier_width_init": 0.06,
        "n_fft": 1 << 15,
        "grid_hz": (0.2, 100.0),
        "n_grid": 1200,
        "smooth_oct": 0.9,
        "rotation_bounds": (0.3, 3.0),
        "n_candidates": 400,
        "n_harmonics": 12,
        "tau_init": 0.1,
        "tau_bounds": (0.01, 1.0),
        "local": 6,
        "ratios": [0.5 * k for k in range(1, 49)],
        "crop_s": 14.0,
        "readout": "ratio",
        "sidebands": False,
        "dilation": None,
        "comb_sidebands": False,
        "whitening_init": None,
        "whitening_bounds": (0.25, 1.0),
        "comb_init": None,
        "lock": "argmax",
    },
}

# model name (before an optional _frozen) -> what it changes in its scene's config
VARIANTS = {
    "steel_free": {"centre_bounds": (40.0, 21000.0)},
    "steel_decay": {"decay_only": True},
    "prism_flank": {"carrier_init": 2950.0},  # 3 kHz sits ~1 sigma down the band's flank
    "dpf3": {"readout": "orders", "sidebands": True, "dilation": (0.5, 2.0), "comb_sidebands": True, "whitening_init": 0.5},
    "dpf4": {"readout": "orders", "sidebands": True, "dilation": (0.5, 2.0), "comb_sidebands": True, "whitening_init": 0.5, "lock": "marginal"},
    "dpf3_noaug": {"readout": "orders", "sidebands": True, "comb_sidebands": True, "whitening_init": 0.5},
    "dpf3_w1": {"readout": "orders", "sidebands": True, "dilation": (0.5, 2.0), "comb_sidebands": True, "whitening_init": 1.0},
    "dpf3_w025": {"readout": "orders", "sidebands": True, "dilation": (0.5, 2.0), "comb_sidebands": True, "whitening_init": 0.25},
    "dpf3_nosb": {"readout": "orders", "dilation": (0.5, 2.0), "whitening_init": 0.5},
    "dpf2": {"readout": "orders", "sidebands": True, "dilation": (0.5, 2.0)},
    "dpf2_noaug": {"readout": "orders", "sidebands": True},
    "dpf2_nosb": {"readout": "orders", "dilation": (0.5, 2.0)},
    "dpf2_am": {"readout": "orders"},
    "dpf_aug": {"dilation": (0.5, 2.0)},
}


#: Steel band-count / bandwidth menu (experiments/steel_band_study). Every
#: profile starts from the same equal-ratio grid on the shared centre bounds;
#: only the band count and the width group differ, and `p` shifts the whole grid.
#: ``3n-high`` is the follow-up of plan section 7: it keeps the three upper
#: bands of the 4-band narrow mother grid instead of building a 3-band grid.
STEEL_BAND_PROFILES = {f"{k}{group}": (k, "wide" if group == "w" else "narrow")
                       for k in (4, 5, 6) for group in ("w", "n")}
STEEL_BAND_PROFILES["3n-high"] = (3, "narrow")
STEEL_GRID_PHASES = (0.25, 0.50, 0.75)
NARROW_WIDTH_INIT = 0.25
NARROW_WIDTH_BOUNDS = (1.0 / 6.0, 1.0 / 3.0)
THREE_BAND_MOTHER = "4n"
THREE_BAND_INDICES = (1, 2, 3)


def steel_band_plan(profile: str, phase: float) -> dict:
    """Centre/width overrides for one (K, bandwidth group, grid phase) cell.

    ``centre[i] = lo (hi/lo)^((i + p) / K)`` on the shared coincidence bounds.
    The wide group keeps the four-band start width ``log2(hi/lo)/4`` for every
    K, so raising the band count does not silently narrow it; the narrow group
    starts at 0.25 octave. Width bounds follow the group.

    ``3n-high`` does not build its own grid: it keeps the last three bands of
    ``steel_band_plan("4n", 0.50)`` and records that mother grid and the kept
    indices, so the comparison isolates "drop the lowest band".
    """
    if profile not in STEEL_BAND_PROFILES:
        raise ValueError(f"Unknown steel band profile {profile!r}; choose from {sorted(STEEL_BAND_PROFILES)}")
    if float(phase) not in STEEL_GRID_PHASES:
        raise ValueError(f"Unknown steel grid phase {phase!r}; choose from {list(STEEL_GRID_PHASES)}")
    if profile == "3n-high":
        if float(phase) != 0.50:
            raise ValueError("3n-high is defined on the p=0.50 mother grid of 4n")
        mother = steel_band_plan(THREE_BAND_MOTHER, 0.50)
        return {
            "profile": profile,
            "bands": len(THREE_BAND_INDICES),
            "phase": 0.50,
            "width_group": "narrow",
            "centre_bounds": mother["centre_bounds"],
            "centre_init": [mother["centre_init"][index] for index in THREE_BAND_INDICES],
            "width_init": [mother["width_init"][index] for index in THREE_BAND_INDICES],
            "width_bounds": mother["width_bounds"],
            "mother_profile": THREE_BAND_MOTHER,
            "mother_centre_init": mother["centre_init"],
            "retained_indices": list(THREE_BAND_INDICES),
        }
    count, group = STEEL_BAND_PROFILES[profile]
    lo, hi = CONFIG["steel"]["centre_bounds"]
    ratio = hi / lo
    wide_start = math.log2(ratio) / 4
    return {
        "profile": profile,
        "bands": count,
        "phase": float(phase),
        "width_group": group,
        "centre_bounds": (lo, hi),
        "centre_init": [lo * ratio ** ((i + float(phase)) / count) for i in range(count)],
        "width_init": [wide_start if group == "wide" else NARROW_WIDTH_INIT] * count,
        "width_bounds": (1.0 / 3.0, 3.0) if group == "wide" else NARROW_WIDTH_BOUNDS,
    }


def band_overrides(plan: dict) -> dict:
    """The five keys the front-end reads, ready for ``config``/``build``/``train_fold``."""
    return {key: plan[key] for key in ("bands", "centre_bounds", "centre_init", "width_init", "width_bounds")}


PANEL_READOUTS = ("R12", "D12", "Z12", "Kphys12", "Kgrid12", "Dup12", "RD16", "Klearn12")
PANEL_MODELS = PANEL_READOUTS + ("P8_frozen", "panel_cnn")


PANEL4 = {"D4only": 15, "E4only": 240,
          **{f"drop_band_{i+1}": 255 ^ (17 << i) for i in range(4)},
          **{"drop_" + k: 255 ^ (1 << i) for i,k in enumerate("D1 D2 D3 D4 E1 E2 E3 E4".split())},
          "G4_E4": 255, "G4only": 15, "Gw4_E4": 255, "Gw4only": 15}


def config(scene: str, model: str, overrides: dict | None = None) -> dict:
    if scene == "steel" and model in PANEL4:
        cfg = config(scene, "route_0", {**band_overrides(steel_band_plan("4n", .50)), **(overrides or {})})
        assert cfg["bands"] == 4 and not cfg["decay_only"]
        return dict(cfg, keep=[(PANEL4[model] >> i) & 1 for i in range(8)],
                    geometric=model.startswith("G"), reliable=model.startswith("Gw"))
    if scene == "steel" and model in PANEL_MODELS:
        cfg = config(scene, "route_0", {**band_overrides(steel_band_plan("4n", .50)), **(overrides or {})})
        grid = cfg["centre_init"]
        physical = [grid[0]] + [coincidence_hz(h * 1e-3) for h in (1.5, 1., .8)]
        if model == "P8_frozen":
            cfg["centre_init"] = physical
        elif model in PANEL_READOUTS:
            cfg.update(readout=model, anchors=grid if model == "Kgrid12" else physical)
        return cfg
    base = model.removesuffix("_frozen")
    if base.startswith("route_"):
        route = routes.route_config(int(base.split("_")[1]))
        ordinal = {"ordinal": True} if scene == "steel" and "ordinal" in base.split("_")[2:] else {}
        return {**CONFIG[scene], **(VARIANTS["dpf4"] if scene == "prism" else {}), **route, **ordinal, **(overrides or {})}
    return {**CONFIG[scene], **VARIANTS.get(model.removesuffix("_frozen"), {}), **(overrides or {})}


# ============================================================================ steel


class SteelFrontEnd(nn.Module):
    def __init__(self, cfg: dict, n_fft: int, sr: int, hop: int, n_frames: int, pre_frames: int) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.fft.rfftfreq(n_fft, 1.0 / sr))
        self.register_buffer("t", (torch.arange(n_frames) - pre_frames) * hop / sr)
        self.pre_frames = pre_frames
        compress = routes.compression(cfg)
        self.compress = compress() if compress else None
        self.band = routes.band(cfg, cfg["bands"], cfg["centre_bounds"], cfg["width_bounds"], cfg["centre_init"], cfg["width_init"])
        self.fit = ops.SoftWindowFit(
            cfg["bands"], cfg["start_bounds"], cfg["length_bounds"], cfg["start_init"],
            cfg["length_init"], cfg["edge_s"], shared_length=cfg.get("shared_window_length", False),
        )
        self.decay_only = cfg["decay_only"]
        self.geometric = cfg.get("geometric", False)
        self.reliable = cfg.get("reliable", False)
        self.readout = cfg.get("readout")
        if self.readout and self.readout != "Dup12":
            self.shape_op = ops.BandShape(self.readout, cfg["anchors"])

    def physical(self) -> dict:
        centre = self.band.centre()
        return {
            **({"probe_hz": self.shape_op.centres()} if self.readout and self.readout.startswith("K") else {}),
            "centre_hz": centre,
            "coincidence_thickness_mm": 1e3 * C_AIR**2 / (2 * math.pi * C_BEND * centre),
            "width_oct": self.band.width(),
            "start_s": self.fit.start(),
            "length_s": self.fit.length(),
        }

    def band_energy(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_energy = routes.intensity(self.compress, torch.einsum("btf,kf->bkt", spec, self.band.weights(self.freqs)), 1e-10)
        reference = routes.intensity(self.compress, spec[:, self.pre_frames, :].sum(-1), 1e-10)
        return log_energy, reference

    def window_readings(self, log_energy: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        decay, mean = self.fit(log_energy, self.t, mask)
        return decay if self.decay_only else torch.cat([decay, mean - reference[:, None]], 1)

    def forward(self, spec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.reliable:
            validity = mask
            mask = mask.clone()
            mask[:, :self.pre_frames] = 0
        original = self.window_readings(*self.band_energy(spec), mask)
        if self.geometric:
            w = self.band.weights(self.freqs)
            if self.reliable:
                w = ops.reliable_weights(spec, validity, w, self.template, self.ratio)
            g = self.fit(ops.log_power_trace(spec, w), self.t, mask)[0]
            return torch.cat((g, original[:, 4:]), 1)
        if not self.readout:
            return original
        if self.readout == "Dup12":
            return torch.cat((original, original[:, 4:]), 1)
        trace = self.shape_op(spec, self.freqs, self.band)
        slope, mean = self.fit(trace, self.t, mask)
        extra = (mean, slope) if self.readout == "RD16" else (slope if self.readout == "D12" else mean,)
        return torch.cat((original, *extra), 1)


class SteelDPF(nn.Module):
    def __init__(self, cfg: dict, n_classes: int, **geometry) -> None:
        super().__init__()
        self.frontend = SteelFrontEnd(cfg, **geometry)
        head = ops.OrdinalHead if cfg.get("ordinal") else ops.Head
        extra = 8 if cfg.get("readout") == "RD16" else 4 if cfg.get("readout") else 0
        self.head = head(cfg["bands"] * (1 if cfg["decay_only"] else 2) + extra, n_classes)
        if "keep" in cfg:
            self.head.register_buffer("keep", torch.tensor(cfg["keep"], dtype=torch.float32))

    def forward(self, spec, mask):
        return self.head(self.frontend(spec, mask))


# ============================================================================ prism


class PrismFrontEnd(nn.Module):
    def __init__(self, cfg: dict, fs: float, absolute: bool) -> None:
        super().__init__()
        self.fs = fs
        compress = routes.compression(cfg)
        self.compress = compress() if compress else None
        self.carrier = routes.band(cfg, 1, cfg["carrier_bounds"], cfg["carrier_width_bounds"], [cfg["carrier_init"]], [cfg["carrier_width_init"]])
        self.modulation = ops.ModulationSpectrum(fs, cfg["n_fft"], cfg["grid_hz"], cfg["n_grid"], cfg["smooth_oct"])
        if cfg.get("frequency_axis") == "linear":
            self.modulation.set_linear_grid()
        self.rotation = ops.HarmonicCombReadout(cfg["rotation_bounds"], cfg["n_candidates"], cfg["n_harmonics"], cfg["tau_init"], cfg["tau_bounds"], cfg["local"])
        if cfg["comb_init"] is not None:
            self.rotation.weights = ops.LogParam(cfg["comb_init"], self.rotation.weights.bounds)
        self.profile = ops.RatioProfile(cfg["ratios"])
        self.orders = cfg["readout"] == "orders"
        if self.orders:
            self.envelope_orders = ops.OrderProfile(cfg["ratios"], fs / cfg["n_fft"])
            self.sidebands = ops.OrderProfile(cfg["ratios"] + [-r for r in cfg["ratios"]], fs / cfg["n_fft"]) if cfg["sidebands"] else None
        self.comb_sidebands = cfg["comb_sidebands"]
        self.whitening = ops.LogParam([cfg["whitening_init"]], cfg["whitening_bounds"]) if cfg["whitening_init"] else None
        self.absolute = absolute
        if absolute:
            self.register_buffer("absolute_hz", torch.tensor(np.geomspace(0.25, 60.0, len(cfg["ratios"])), dtype=torch.float32))

    def physical(self) -> dict:
        out = {
            "carrier_hz": self.carrier.centre(),
            "carrier_width_oct": self.carrier.width(),
            "comb_weights": self.rotation.weights() / self.rotation.weights().sum(),
            "tau": self.rotation.tau(),
        }
        if self.whitening is not None:
            out["whitening"] = self.whitening()
        return out

    def envelope(self, z: torch.Tensor) -> torch.Tensor:
        analytic = torch.complex(z[:, 0], z[:, 1])
        offset = torch.fft.fftfreq(analytic.shape[-1], 1.0 / self.fs, device=z.device)
        response = self.carrier.weights(self.modulation.grid.new_tensor(3000.0) + offset, normalise=False)[0]
        filtered = torch.fft.ifft(torch.fft.fft(analytic) * response)
        power = filtered.real.square() + filtered.imag.square()
        if isinstance(self.compress, nn.Identity):
            return power
        return torch.log(power + 1e-8)

    def spectra(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        """Un-whitened envelope spectrum; two-sided log spectrum around the carrier (if read); the grid spectra the comb reads."""
        log_spec = self.modulation.log_spectrum(self.envelope(z), self.compress)
        strength = 1.0 if self.whitening is None else self.whitening()[0]
        comb = [self.modulation.whiten(log_spec, strength)]
        two_sided = None
        if self.comb_sidebands or (self.orders and self.sidebands is not None):
            carrier = torch.complex(z[:, 0], z[:, 1]) * torch.hann_window(z.shape[-1], device=z.device)
            two_sided = routes.intensity(self.compress, torch.fft.fft(carrier, self.modulation.n_fft).abs(), 1e-9)
        if self.comb_sidebands:  # |Z(+f)| and |Z(-f)| on the envelope spectrum's axis
            half = self.modulation.n_fft // 2
            comb += [self.modulation.whiten(two_sided[:, : half + 1], strength), self.modulation.whiten(torch.cat([two_sided[:, :1], two_sided[:, half:].flip(1)], 1), strength)]
        return log_spec, two_sided, comb

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_spec, two_sided, comb = self.spectra(z)
        f_rot = self.rotation(comb, self.modulation.sample)
        if self.absolute:
            return self.modulation.sample(comb[0], self.absolute_hz[None, :].expand(len(z), -1)), f_rot
        if not self.orders:
            return self.profile(comb[0], f_rot, self.modulation.sample), f_rot
        readings = self.envelope_orders(log_spec, f_rot)
        if self.sidebands is not None:
            readings = torch.cat([readings, self.sidebands(two_sided, f_rot, two_sided[:, 0])], 1)
        return readings, f_rot

    def hypotheses(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The order-layer readings under every candidate rotation frequency (B, C, R), and the candidates' log posterior (B, C)."""
        log_spec, two_sided, comb = self.spectra(z)
        f = self.rotation.candidates
        readings = torch.cat([self.envelope_orders.at_each(log_spec, f), self.sidebands.at_each(two_sided, f, two_sided[:, 0])], 2)
        return readings, self.rotation.log_posterior(comb, self.modulation.sample)


class PrismDPF(nn.Module):
    def __init__(self, cfg: dict, n_classes: int, fs: float, absolute: bool = False) -> None:
        super().__init__()
        self.frontend = PrismFrontEnd(cfg, fs, absolute)
        self.head = ops.Head(len(cfg["ratios"]) * (3 if cfg["readout"] == "orders" and cfg["sidebands"] else 1), n_classes)
        self.marginal = cfg["lock"] == "marginal"

    def forward(self, z):
        if not self.marginal:
            return self.head(self.frontend(z)[0])
        # the rotation frequency is latent: log p(y | x) = log sum_c pi_c(x) p(y | readings at candidate c)
        readings, log_pi = self.frontend.hypotheses(z)
        log_p = torch.log_softmax(self.head(readings.flatten(0, 1)), 1).view(*readings.shape[:2], -1)
        return torch.logsumexp(log_pi[:, :, None] + log_p, 1)


# ============================================================================ data


def steel_data(dataset: str, device, *, exclude_shape: str | None = None):
    import diffphys_experiments as dx

    records = dx.scan_steel(dataset)
    classes = dx.steel_classes(records)
    selected = records
    if exclude_shape is not None:
        selected = [r for r in records if r["shape"] != exclude_shape]
        if len(selected) == len(records):
            raise ValueError(f"Steel dataset {dataset} does not contain {exclude_shape}")
        if dx.steel_classes(selected) != classes:
            raise ValueError(f"Removing {exclude_shape} would remove an entire thickness class")
    # The cache continues to index the entire named dataset.
    cache = dx.load_spectrograms(device, dataset, records)
    position = {sid: i for i, sid in enumerate(cache["sample_ids"])}
    rows = torch.tensor([position[r["sample_id"]] for r in selected])
    data = {
        "x": cache["spec"][rows].to(device),
        "mask": cache["mask"][rows].to(device),
        "y": torch.tensor([classes.index(r["label"]) for r in selected]),
        "group": [r["shape"] for r in selected],
        "ids": [r["sample_id"] for r in selected],
        "classes": classes,
        "paths": [r["path"] for r in selected],
        "geometry": {"n_fft": dx.N_FFT, "sr": dx.SR, "hop": dx.HOP, "n_frames": dx.N_FRAMES, "pre_frames": dx.PRE_FRAMES},
    }
    if "fingerprint" in cache:
        data["fingerprint"] = cache["fingerprint"]
    if "preprocess_fingerprint" in cache:
        data["preprocess_fingerprint"] = cache["preprocess_fingerprint"]
    groups = [s for s in dx.be.SHAPE_ORDER if s in set(data["group"])]
    return data, groups


def steel_common_window(data: dict, window_ms: float = 150.0) -> dict:
    """Fit only fully supported post-flash frames through ``window_ms``.

    The frame index is ``int(window_ms / frame_s)`` after the flash, so 150 ms
    keeps the historical 68 frames (last frame centre 148.03 ms). The window is
    only the observation limit handed to the same soft-window operator: the
    per-band start and length stay learnable from their usual initial values.
    """
    geometry = data["geometry"]
    pre = geometry["pre_frames"]
    frame_s = geometry["hop"] / geometry["sr"]
    frames = int(window_ms / 1000.0 / frame_s)
    stop = pre + frames + 1
    if stop > data["mask"].shape[1]:
        raise ValueError(f"Window {window_ms} ms needs {stop} frames, the cache has {data['mask'].shape[1]}")
    if not data["mask"][:, pre:stop].all().item():
        short = int((~data["mask"][:, pre:stop]).any(1).sum())
        raise ValueError(f"{short} clips lack the common 0-{window_ms} ms post-flash interval")
    mask = data["mask"][:, :stop].contiguous()
    fit_mask = mask.clone()
    fit_mask[:, :pre] = False
    last_ms = 1000 * (stop - pre - 1) * frame_s
    return {**data, "x": data["x"][:, :stop].contiguous(), "mask": mask,
            "fit_mask": fit_mask, "geometry": {**geometry, "n_frames": stop},
            "common_window_ms": [0, last_ms], "steel_common_window_ms": float(window_ms),
            "last_frame_centre_ms": last_ms, "n_frames_used": stop}


def prism_data(device):
    cache = torch.load(HERE.parent / "prism" / "cache" / "baseband.pt")
    rows = cache["rows"]
    classes = tuple(str(n) for n in sorted({r["shape"] for r in rows}))
    lengths = torch.tensor([r["z"].shape[-1] for r in rows])
    z = torch.zeros(len(rows), 2, int(lengths.max()))
    for i, r in enumerate(rows):
        z[i, :, : r["z"].shape[-1]] = r["z"]
    data = {
        "x": z.to(device),
        "lengths": lengths,
        "y": torch.tensor([classes.index(str(r["shape"])) for r in rows]),
        "group": [r["gear"] for r in rows],
        "position": [r["position"] for r in rows],
        "ids": [r["sample_id"] for r in rows],
        "rotation_hz": torch.tensor([r["rotation_hz"] for r in rows]),
        "classes": classes,
        "fs": cache["fs"],
    }
    return data, sorted(set(data["group"]))


# ============================================================================ training


def dilated_crop(x: torch.Tensor, lengths: torch.Tensor, crop: int, bounds: tuple[float, float], generator) -> torch.Tensor:
    """x(kappa t) on a random crop, kappa log-uniform in the bounds: the same recording at kappa times the scale.

    A change of the unknown scale is a time dilation (theorem on the ratio layer),
    so this draws training samples at scales that were never recorded.
    """
    top = ((lengths - 2).float() / crop).clamp(max=bounds[1])
    kappa = torch.exp(math.log(bounds[0]) + torch.rand(len(lengths), generator=generator) * (torch.log(top) - math.log(bounds[0])))
    start = torch.rand(len(lengths), generator=generator) * (lengths - 2 - kappa * (crop - 1))
    position = (start[:, None] + kappa[:, None] * torch.arange(crop)[None, :]).to(x.device)
    i0 = position.floor().long()
    w = (position - i0)[:, None, :]
    i0 = i0[:, None, :].expand(-1, 2, -1)
    return torch.gather(x, 2, i0) * (1 - w) + torch.gather(x, 2, i0 + 1) * w


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PanelCNN(nn.Module):
    def __init__(self, n, pre):
        super().__init__()
        import diffphys_experiments as dx
        self.frontend = nn.Identity()
        self.pre = pre
        self.network = dx.SpecCNN(n)

    def forward(self, spec, mask):
        return self.network(spec[:, self.pre:], mask[:, self.pre:])


def build(scene: str, model: str, data: dict, overrides: dict | None = None):
    n = len(data["classes"])
    cfg = config(scene, model, overrides)
    if scene == "steel" and model == "panel_cnn":
        return PanelCNN(n, data["geometry"]["pre_frames"])
    if cfg.get("band") == "morlet":
        net = routes.WaveletNet(scene, data["geometry"]["sr"] if scene == "steel" else data["fs"], n)
    elif scene == "steel":
        net = SteelDPF(cfg, n, **data["geometry"])
    else:
        net = PrismDPF(cfg, n, data["fs"], absolute=model == "prism_absolute")
    if model.endswith("frozen"):
        net.frontend.requires_grad_(False)
    return net


def snapshot(net) -> dict:
    if isinstance(net, PanelCNN):
        return {}
    values = net.frontend.physical()
    compress = getattr(net.frontend, "compress", None)
    if isinstance(compress, ops.LearnablePowerCompression):
        values["alpha"] = compress.exponent()
    bank = getattr(net.frontend, "band", getattr(net.frontend, "carrier", None))
    if isinstance(bank, ops.LinearFrequencyBand):
        values["lower_hz"], values["upper_hz"] = bank.edges()
    return {k: v.detach().cpu().reshape(-1).tolist() for k, v in values.items()}


def boundary_summary(parameters, proposals) -> dict:
    logs = torch.stack(proposals).cpu().numpy()
    start = 0
    records = {}
    for name, param in parameters:
        count = param.log.numel()
        lo, hi = (np.float32(v) for v in param.log_bounds)
        values = logs[:, start:start + count]
        # The tolerance treats round-off at the legal limit as a contact.
        contact = (values <= lo + 1e-6) | (values >= hi - 1e-6)
        inward = contact[:-1] & ~contact[1:]
        records[name] = {
            "parameters": count,
            "hit": int(contact.any(axis=0).sum()),
            "returned": int(inward.any(axis=0).sum()),
            "contact_steps": int(contact.sum()),
            "inward_steps": int(inward.sum()),
            "final_proposed_outside": int(((values[-1] < lo - 1e-6) | (values[-1] > hi + 1e-6)).sum()),
            "final_actual_outside": int(((param.log.detach() < float(lo) - 1e-6)
                                         | (param.log.detach() > float(hi) + 1e-6)).sum()),
        }
        start += count
    return {"steps": len(proposals), "by_parameter": records}


def capped_group_weights(log_weights, cap):
    """Cap group mass while preserving relative weights within uncapped groups."""
    limit = cap / len(log_weights)
    if limit >= 1:
        return log_weights.softmax(0)
    weights = torch.zeros_like(log_weights)
    active = torch.arange(len(weights), device=log_weights.device)
    remaining = 1.0
    while True:
        proposal = remaining * log_weights[active].softmax(0)
        overflow = proposal > limit
        if not overflow.any():
            weights[active] = proposal
            return weights
        weights[active[overflow]] = limit
        remaining -= limit * int(overflow.sum())
        active = active[~overflow]


def train_fold(
    scene: str, model: str, data: dict, train_idx, test_idx, *,
    seed: int, epochs: int, frontend_lr: float, device, overrides: dict | None = None,
    frontend_parameters: tuple[str, ...] | None = None, track_test_history: bool = True,
    steel_band_cache: dict | None = None,
    project_frontend: bool = False, track_frontend_bounds: bool = False,
    validation_idx=None, on_epoch=None, patience=10, max_train_batches: int | None = None,
    train_sample_weights: torch.Tensor | None = None,
    keep_singleton_tail: bool = False,
    group_dro: tuple[np.ndarray, float, float] | None = None,
    steel_spectrum_augment=None,
) -> tuple[dict, nn.Module]:
    seed_everything(seed)
    cfg = config(scene, model, overrides)
    net = build(scene, model, data, overrides).to(device)
    ordinal = isinstance(getattr(net, "head", None), ops.OrdinalHead)
    classification_loss = net.head.loss if ordinal else F.cross_entropy
    if steel_spectrum_augment is not None and (scene != "steel" or cfg.get("band") == "morlet" or steel_band_cache is not None):
        raise ValueError("Spectrum augmentation needs uncached steel STFT input")
    if frontend_parameters is not None:
        available = dict(net.frontend.named_parameters())
        unknown = set(frontend_parameters) - available.keys()
        if unknown:
            raise ValueError(f"Unknown front-end parameters: {sorted(unknown)}")
        for name, parameter in available.items():
            parameter.requires_grad_(name in frontend_parameters)
    bounded = [(name, module) for name, module in net.frontend.named_modules()
               if isinstance(module, ops.LogParam) and module.log.requires_grad]
    if project_frontend:
        for _, module in bounded:
            module.projected = True
            module.project_()
    init = snapshot(net)
    front = [p for n, p in net.named_parameters() if n.startswith("frontend.") and p.requires_grad]
    other = [p for n, p in net.named_parameters() if not n.startswith("frontend.")]
    groups = [{"params": other, "lr": 3e-3}]
    if front:
        groups.append({"params": front, "lr": frontend_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-3)
    batches_per_epoch = math.ceil(len(train_idx) / 32)
    if max_train_batches is not None:
        if not 1 <= max_train_batches <= batches_per_epoch:
            raise ValueError("max_train_batches must be within the available training batches")
        batches_per_epoch = max_train_batches
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[g["lr"] for g in groups], total_steps=epochs * batches_per_epoch, pct_start=0.15)
    if validation_idx is not None:
        groups[0]["lr"] = 1e-3
        for group in groups[1:]:
            group["lr"] = frontend_lr
        optimizer = torch.optim.Adam(groups)
        scheduler = None
    generator = torch.Generator().manual_seed(seed)
    if train_sample_weights is not None:
        train_sample_weights = torch.as_tensor(train_sample_weights, device="cpu", dtype=torch.float64)
        if (train_sample_weights.shape != (len(train_idx),) or
                not torch.isfinite(train_sample_weights).all() or (train_sample_weights <= 0).any()):
            raise ValueError("Training sample weights must be positive, finite, and match train_idx")
    y_all = data["y"]
    unit = torch.tensor(np.unique([str(g) for g in data["group"]], return_inverse=True)[1])
    if group_dro is not None:
        if train_sample_weights is not None or max_train_batches is not None:
            raise ValueError("Group DRO requires its own sampling weights and full epochs")
        group_ids, eta, cap = group_dro
        group_ids = torch.as_tensor(group_ids, dtype=torch.long)
        if group_ids.shape != (len(train_idx),) or eta <= 0 or cap <= 1:
            raise ValueError("Group DRO requires one group per training item, positive eta and cap > 1")
        _, group_ids = group_ids.unique(return_inverse=True)
        group_count = group_ids.bincount()
        groups_for_row = torch.full((len(y_all),), -1, dtype=torch.long)
        groups_for_row[train_idx] = group_ids
        q = torch.full((len(group_count),), 1 / len(group_count), dtype=torch.float64)
        previous_group_loss = None
        train_sample_weights = q[group_ids] / group_count[group_ids]

    if steel_band_cache is not None:
        if model in PANEL4:
            raise ValueError("Panel 4 requires full spectra")
        if scene != "steel" or cfg["invariance"] or any(p.requires_grad for p in net.frontend.band.parameters()):
            raise ValueError("Energy reuse requires frozen steel bands and the default label loss")
        signature = (id(data["x"]), id(data["mask"]), tuple(int(i) for i in train_idx),
                     seed, epochs, str(device), tuple(init["centre_hz"]), tuple(init["width_oct"]))
        if steel_band_cache.setdefault("signature", signature) != signature:
            raise ValueError("Cached band energy belongs to a different fold, schedule or frequency grid")

    if scene == "steel" and cfg.get("band") == "morlet":
        def inputs(chosen, train, cache_key=None):
            return data["x"][chosen], data["mask"][chosen].float()

        def call(x):
            return net(*x)

        def readout(x):
            return None
    elif scene == "steel":
        import steel_cached as dx

        noise_shape = dx._noise_shape(data["x"], data["mask"], train_idx).to(device)
        tilt = dx.log2f_tilt(device)
        fit_mask = data.get("fit_mask", data["mask"])
        if cfg.get("reliable"):
            fit_mask = data["mask"]
            valid = fit_mask[train_idx, :9]
            power = data["x"][train_idx].float()
            floor = power[:, :9].sum(-1).masked_fill(~valid.bool(), float("nan")).nanmedian(1).values
            ratio = (floor / power[:, 16].sum(-1).clamp_min(1e-10))[valid.sum(1) >= 3].median()
            assert torch.isfinite(ratio)
            net.frontend.register_buffer("template", noise_shape)
            net.frontend.register_buffer("ratio", ratio.to(device))

        def inputs(chosen, train, cache_key=None):
            if steel_band_cache is not None and cache_key is not None:
                if cache_key in steel_band_cache:
                    # Keep the same CUDA RNG stream before dropout on replay.
                    dx.draw_nuisance(len(chosen), device)
                else:
                    s = data["x"][chosen].to(device).float()
                    m = fit_mask[chosen].to(device).float()
                    steel_band_cache[cache_key] = (*net.frontend.band_energy(dx._nuisance(s, noise_shape, tilt)), m)
                return steel_band_cache[cache_key]
            s, m = data["x"][chosen].to(device).float(), fit_mask[chosen].to(device).float()
            if train:
                s = dx._nuisance(s, noise_shape, tilt)
                if steel_spectrum_augment is not None:
                    s = steel_spectrum_augment(s, chosen, net.frontend.freqs)
            return s, m

        def call(x):
            if len(x) == 3:
                return net.head(net.frontend.window_readings(*x))
            return net(*x)

        def readout(x):
            return None
    else:
        crop = int(round(cfg["crop_s"] * data["fs"]))

        def inputs(chosen, train, cache_key=None):
            lengths = data["lengths"][chosen]
            if train and cfg["dilation"]:
                return (dilated_crop(data["x"][chosen], lengths, crop, cfg["dilation"], generator),)
            room = (lengths - crop).clamp_min(0)
            starts = (torch.rand(len(chosen), generator=generator) * (room + 1)).long() if train else room // 2
            idx = starts[:, None] + torch.arange(crop)[None, :]
            return (torch.gather(data["x"][chosen], 2, idx[:, None, :].expand(-1, 2, -1).to(device)),)

        def call(x):
            return net(*x)

        def readout(x):
            return None if cfg.get("band") == "morlet" else net.frontend(*x)[1]

    if ordinal:
        net.eval()
        with torch.no_grad():
            features = torch.cat([net.frontend(*inputs(chunk, False)) for chunk in np.array_split(
                train_idx, math.ceil(len(train_idx) / 32))])
            net.head.initialise_thresholds(features)
            ordinal_thresholds_initial = net.head.thresholds().cpu().tolist()

    def batches(indices, shuffle, epoch=None):
        order = torch.as_tensor(indices)
        if shuffle:
            if train_sample_weights is None:
                order = order[torch.randperm(len(order), generator=generator)]
            else:
                order = order[torch.multinomial(train_sample_weights, len(order), replacement=True, generator=generator)]
        repair_tail = shuffle and keep_singleton_tail and len(order) % 32 == 1
        for start in range(0, len(order), 32):
            if shuffle and max_train_batches is not None and start // 32 >= max_train_batches:
                break
            chosen = order[start : start + 32]
            if repair_tail and start == len(order) - 33:
                chosen = chosen[:-1]
            elif shuffle and len(chosen) == 1:  # BatchNorm cannot train on one sample
                if not repair_tail:
                    continue
                chosen = order[start - 1 : start + 1]
            cache_key = (epoch, start) if steel_band_cache is not None and epoch is not None else None
            yield chosen, inputs(chosen, shuffle, cache_key), y_all[chosen].to(device)

    @torch.no_grad()
    def evaluate(indices):
        net.eval()
        preds, freqs = [], []
        for chosen, x, _ in batches(indices, False):
            scores = call(x)
            preds.append((net.head.predict(scores) if ordinal else scores.argmax(1)).cpu())
            f = readout(x)
            if f is not None:
                freqs.append(f.cpu())
        return torch.cat(preds).numpy(), (torch.cat(freqs).numpy() if freqs else None)

    history, proposals = [], []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        running, seen = torch.zeros((), device=device), 0
        if group_dro is not None:
            epoch_group_count = torch.zeros(len(q), device=device)
            epoch_group_loss = torch.zeros_like(epoch_group_count)
        for chosen, x, y in batches(train_idx, True, epoch):
            scores = call(x)
            if group_dro is None:
                loss = classification_loss(scores, y)
            else:
                losses = classification_loss(scores, y, reduction="none")
                loss = losses.mean()
                step_groups = groups_for_row[chosen].to(device)
                epoch_group_count.scatter_add_(0, step_groups, torch.ones_like(losses))
                epoch_group_loss.scatter_add_(0, step_groups, losses.detach())
            if scene == "steel" and cfg["invariance"] and front:
                extra = torch.as_tensor(train_idx)[torch.randint(len(train_idx), (128,), generator=generator)]
                loss = loss + cfg["invariance"] * ops.scale_dependence(net.frontend(*inputs(extra, True)), y_all[extra].to(device), unit[extra].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if track_frontend_bounds and bounded:
                proposals.append(torch.cat([module.log.detach().flatten() for _, module in bounded]))
            if project_frontend:
                for _, module in bounded:
                    module.project_()
            if scheduler is not None:
                scheduler.step()
            running += loss.detach() * len(y)
            seen += len(y)
        record = {"epoch": epoch, "train_loss": float(running) / seen, "frontend": snapshot(net)}
        if ordinal or group_dro is not None or steel_spectrum_augment is not None:
            if not math.isfinite(record["train_loss"]):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        if group_dro is not None:
            counts = epoch_group_count.cpu()
            observed = counts > 0
            group_loss = epoch_group_loss.cpu().double() / counts.clamp_min(1)
            if previous_group_loss is None:
                previous_group_loss = group_loss[observed].mean()
            group_loss = torch.where(observed, group_loss, previous_group_loss)
            previous_group_loss = group_loss
            q = capped_group_weights(q.clamp_min(torch.finfo(q.dtype).tiny).log() + eta * (group_loss - group_loss.mean()), cap)
            train_sample_weights = q[group_ids] / group_count[group_ids]
            record["dro"] = {"sample_counts": counts.int().tolist(), "mean_loss": group_loss.tolist(),
                             "next_group_weight": q.tolist()}
        if track_test_history:
            pred, _ = evaluate(test_idx)
            record["test_accuracy"] = float(np.mean(pred == y_all[test_idx].numpy()))
        if validation_idx is not None:
            net.eval()
            with torch.no_grad():
                val_loss = sum(float(net.head.loss(call(x), y, reduction="none").sum() if ordinal else
                                     F.cross_entropy(call(x), y, reduction="sum"))
                               for _, x, y in batches(validation_idx, False)) / len(validation_idx)
            record["validation_loss"] = val_loss
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Nonfinite validation loss at epoch {epoch}")
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if on_epoch is not None:
                on_epoch(record, best_state if best_epoch == epoch else None)
        history.append(record)
        if validation_idx is not None and epoch - best_epoch >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    pred, f_test = evaluate(test_idx)
    train_pred, f_train = evaluate(train_idx)
    y_test = y_all[test_idx].numpy()
    result = {
        "scene": scene, "model": model, "seed": seed, "epochs": epochs, "frontend_lr": frontend_lr,
        "n": int(len(test_idx)), "n_correct": int(np.sum(pred == y_test)),
        "train_accuracy": float(np.mean(train_pred == y_all[train_idx].numpy())),
        "predictions": [{"id": data["ids"][i], "target": data["classes"][t], "prediction": data["classes"][p]} for i, t, p in zip(test_idx, y_test, pred)],
        "frontend_init": init, "frontend_learned": snapshot(net), "history": history,
        "frontend_trainable_parameters": sum(p.numel() for n, p in net.named_parameters() if n.startswith("frontend.") and p.requires_grad),
        "parameters": {"frontend": sum(p.numel() for n, p in net.named_parameters() if n.startswith("frontend.")), "head": sum(p.numel() for n, p in net.named_parameters() if not n.startswith("frontend."))},
    }
    if validation_idx is not None:
        result["best_epoch"] = best_epoch
    if ordinal:
        result["ordinal_thresholds_initial"] = ordinal_thresholds_initial
        result["ordinal_thresholds"] = net.head.thresholds().detach().cpu().tolist()
    if scene == "prism" and model.startswith("route_") and net.marginal and validation_idx is None:
        diagnostics = []
        with torch.no_grad():
            for chosen, x, _ in batches(test_idx, False):
                readings, posterior = net.frontend.hypotheses(*x)
                idx = posterior.argmax(1)
                peaks = readings[torch.arange(len(idx), device=idx.device), idx].reshape(len(idx), 3, -1).argmax(-1)
                for row, bins, hz in zip(chosen.tolist(), peaks.cpu().tolist(), net.frontend.rotation.candidates[idx].cpu().tolist()):
                    diagnostics.append({"id": data["ids"][row], "sides": int(data["classes"][data["y"][row]]),
                                        "order_peaks": [cfg["ratios"][j] for j in bins], "map_hz": hz,
                                        "reference_hz": float(data["rotation_hz"][row])})
        result["order_diagnostics"] = diagnostics
    if proposals:
        result["front_boundary_trace"] = boundary_summary(bounded, proposals)
    if f_test is not None:
        true_test = data["rotation_hz"][test_idx].numpy()
        true_train = data["rotation_hz"][train_idx].numpy()
        result["rotation_hz_test"] = f_test.tolist()
        result["rotation_within_5pct"] = {"test": float(np.mean(np.abs(np.log(f_test / true_test)) < 0.05)), "train": float(np.mean(np.abs(np.log(f_train / true_train)) < 0.05))}
    return result, net


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=("steel", "prism"), required=True)
    parser.add_argument("--dataset", default="expanded", help="Named steel dataset in paths.steel_datasets()")
    parser.add_argument("--steel-common-window", action="store_true", help="Restrict steel readings to the common post-flash frames through --steel-common-window-ms")
    parser.add_argument("--steel-common-window-ms", type=float, default=150.0, help="Nominal observation limit in ms after the flash (default 150)")
    parser.add_argument("--steel-exclude-shape", help="Remove this steel shape from both training and testing")
    parser.add_argument("--steel-holdout-shape", help="Run only this leave-one-shape-out fold")
    parser.add_argument("--steel-repeat-train-label", help="Repeat the given thickness once within each steel training fold")
    parser.add_argument("--steel-band-profile", choices=tuple(STEEL_BAND_PROFILES), help="Steel band-count/bandwidth menu (4w/4n/5w/5n/6w/6n)")
    parser.add_argument("--steel-grid-phase", type=float, choices=STEEL_GRID_PHASES, default=0.50, help="Phase p of the equal-ratio centre grid")
    parser.add_argument("--models", nargs="+", default=["dpf", "dpf_frozen"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--frontend-lr", type=float, default=1e-2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.steel_common_window and args.scene != "steel":
        parser.error("--steel-common-window requires --scene steel")
    if args.steel_common_window_ms != 150.0 and not args.steel_common_window:
        parser.error("--steel-common-window-ms requires --steel-common-window")
    if args.steel_common_window and args.steel_common_window_ms <= 0:
        parser.error("--steel-common-window-ms must be positive")
    if args.steel_exclude_shape and args.scene != "steel":
        parser.error("--steel-exclude-shape requires --scene steel")
    if args.steel_holdout_shape and args.scene != "steel":
        parser.error("--steel-holdout-shape requires --scene steel")
    if args.steel_repeat_train_label and args.scene != "steel":
        parser.error("--steel-repeat-train-label requires --scene steel")
    if args.steel_band_profile and args.scene != "steel":
        parser.error("--steel-band-profile requires --scene steel")
    plan = steel_band_plan(args.steel_band_profile, args.steel_grid_phase) if args.steel_band_profile else None
    overrides = band_overrides(plan) if plan is not None else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, groups = (steel_data(args.dataset, device, exclude_shape=args.steel_exclude_shape)
                    if args.scene == "steel" else prism_data(device))
    if args.steel_common_window:
        data = steel_common_window(data, args.steel_common_window_ms)
    if args.steel_holdout_shape:
        if args.steel_holdout_shape not in groups:
            parser.error(f"Unknown steel holdout shape {args.steel_holdout_shape}")
        groups = [args.steel_holdout_shape]
    repeat_label = args.steel_repeat_train_label
    if repeat_label is not None and repeat_label not in data["classes"]:
        parser.error(f"Unknown steel thickness {repeat_label}")
    tag = f"steel_{args.dataset}" if args.scene == "steel" else "prism"
    default_out = HERE / "results" / tag
    if args.steel_exclude_shape:
        default_out /= f"without_{args.steel_exclude_shape}"
    if args.steel_common_window:
        default_out /= "common_window"
    if args.steel_common_window and args.steel_common_window_ms != 150.0:
        default_out /= f"window_{args.steel_common_window_ms:g}ms"
    if args.steel_holdout_shape:
        default_out /= f"holdout_{args.steel_holdout_shape}"
    if repeat_label is not None:
        default_out /= f"repeat_train_{repeat_label}"
    out_root = Path(args.out) if args.out else default_out
    plan_json = json.loads(json.dumps(plan)) if plan is not None else None
    frontend_mode = {model: ("frozen" if model.endswith("_frozen") else "learned") for model in args.models}
    group_of = np.array([str(g) for g in data["group"]])
    for model in args.models:
        summary = []
        for seed in args.seeds:
            for g in groups:
                test = np.where(group_of == str(g))[0]
                train = np.where(group_of != str(g))[0]
                if args.scene == "steel" and set(data["y"][train].tolist()) != set(range(len(data["classes"]))):
                    raise ValueError(f"Training fold {g} does not contain all thicknesses")
                if repeat_label is not None:
                    repeated = train[data["y"][train].numpy() == data["classes"].index(repeat_label)]
                    train = np.concatenate((train, repeated))
                out = out_root / model / f"seed_{seed}" / str(g)
                out.mkdir(parents=True, exist_ok=True)
                result_file = out / "result.json"
                checkpoint = out / "model.pt"
                route_cfg = routes.route_config(int(model.split("_")[1])) if model.startswith("route_") else None
                reusable = route_cfg is not None and result_file.is_file() and checkpoint.is_file()
                if reusable:
                    result = json.loads(result_file.read_text(encoding="utf-8"))
                    reusable = (result["epochs"] == args.epochs and result["frontend_lr"] == args.frontend_lr
                                and result["model"] == model and result["seed"] == seed
                                and result.get("route_config", {}) == route_cfg
                                and result.get("data_fingerprint") == data.get("fingerprint")
                                and result.get("preprocess_fingerprint") == data.get("preprocess_fingerprint")
                                and result.get("common_window_ms") == data.get("common_window_ms")
                                and result.get("steel_common_window_ms", 150.0 if args.steel_common_window else None)
                                    == (data.get("steel_common_window_ms") if args.steel_common_window else None)
                                and result.get("excluded_shape") == args.steel_exclude_shape
                                and result.get("repeated_train_label") == repeat_label
                                and result.get("steel_band_plan") == plan_json
                                and [p["id"] for p in result["predictions"]] == [data["ids"][i] for i in test])
                if not reusable:
                    result, net = train_fold(args.scene, model, data, train, test, seed=seed, epochs=args.epochs, frontend_lr=args.frontend_lr, device=device,
                                             overrides=overrides, track_test_history=route_cfg is None)
                    if route_cfg is not None:
                        result["route_config"] = route_cfg
                    if "fingerprint" in data:
                        result["data_fingerprint"] = data["fingerprint"]
                    if args.steel_common_window:
                        result["common_window_ms"] = data["common_window_ms"]
                        result["steel_common_window_ms"] = data["steel_common_window_ms"]
                        result["last_frame_centre_ms"] = data["last_frame_centre_ms"]
                        result["n_frames_used"] = data["n_frames_used"]
                    if "preprocess_fingerprint" in data:
                        result["preprocess_fingerprint"] = data["preprocess_fingerprint"]
                    if plan_json is not None:
                        result["steel_band_plan"] = plan_json
                        result["frontend_mode"] = frontend_mode[model]
                        result["frontend_lr_effective"] = 0.0 if frontend_mode[model] == "frozen" else args.frontend_lr
                    if args.steel_exclude_shape:
                        result.update(excluded_shape=args.steel_exclude_shape, train_n=len(train))
                    if repeat_label is not None:
                        result.update(repeated_train_label=repeat_label, train_n=len(train))
                    torch.save(net.state_dict(), out / "model.tmp")
                    (out / "model.tmp").replace(checkpoint)
                    temp = out / "result.tmp"
                    temp.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                    temp.replace(result_file)
                extra = f"  f_rot within 5%: test {result['rotation_within_5pct']['test']:.2f}" if "rotation_within_5pct" in result else ""
                print(f"  {tag} {model} seed {seed} hold out {g}: {result['n_correct']}/{result['n']}{extra}", flush=True)
                summary.append({"seed": seed, "group": str(g), "n_correct": result["n_correct"], "n": result["n"]})
        per_seed = {s: sum(r["n_correct"] for r in summary if r["seed"] == s) for s in args.seeds}
        n_per_seed = sum(r["n"] for r in summary if r["seed"] == args.seeds[0])
        (out_root / model).mkdir(parents=True, exist_ok=True)
        result = {"scene": args.scene, "dataset": tag, "model": model, "epochs": args.epochs,
                  "frontend_lr": args.frontend_lr, "classes": data["classes"], "folds": summary,
                  "per_seed": per_seed, "n_per_seed": n_per_seed, "n_correct": sum(per_seed.values()),
                  "n": sum(f["n"] for f in summary)}
        if args.steel_common_window:
            result["common_window_ms"] = data["common_window_ms"]
            result["steel_common_window_ms"] = data["steel_common_window_ms"]
            result["last_frame_centre_ms"] = data["last_frame_centre_ms"]
            result["n_frames_used"] = data["n_frames_used"]
        if "preprocess_fingerprint" in data:
            result["preprocess_fingerprint"] = data["preprocess_fingerprint"]
        if plan_json is not None:
            result["steel_band_plan"] = plan_json
            result["frontend_mode"] = frontend_mode[model]
            result["frontend_lr_effective"] = 0.0 if frontend_mode[model] == "frozen" else args.frontend_lr
        if args.steel_exclude_shape:
            result["excluded_shape"] = args.steel_exclude_shape
        if repeat_label is not None:
            result["repeated_train_label"] = repeat_label
        (out_root / model / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"[{tag}] {model}: " + "  ".join(f"seed {s} {k}/{n_per_seed}" for s, k in per_seed.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
