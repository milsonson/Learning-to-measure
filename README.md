# Learning to Measure

**Differentiable Feature Networks for Physical Signals** · Fudan University, 2026

[**Project page**](https://milsonson.github.io/Learning-to-measure/) · [Paper on arXiv](https://arxiv.org/abs/2612.33187) · [Data & checkpoints](https://doi.org/10.5281/zenodo.25439959) · [Verify the results](#1-check-the-reported-numbers-no-data-or-gpu-needed) · [Paper-to-code map](paper_map.md)

[![A signal passing through a set of measurement marks](docs/measurement.svg)](https://milsonson.github.io/Learning-to-measure/)

**What if training a model could also give us a new way to make a measurement?**

Physics can tell us that the decay of a vibration matters. It rarely tells us exactly which frequencies to listen to, or how long to listen. We leave those choices open to learning.

In a **differentiable feature network**, researchers build a measurement procedure from physical operations. We compare candidate designs across experimental conditions. Within each design, the Differentiable Physical Front-end (DPF) and a small classifier train together using only target labels. The settings remain readable in units like hertz and seconds. You can inspect them, change them, or use them in another system.

[**Read the story behind the method →**](https://milsonson.github.io/Learning-to-measure/)

Beining Pan\*, Chongwen Sun\*, Yixiao Chen, Guanqi Chen, Xinyuan Wei<br>
Department of Physics, Fudan University · \* Equal contribution

## What did we learn?

- **Where to listen.** On steel plates of unseen shapes, learning where and when to measure improved thickness recall by **4.63 percentage points** over the frozen front-end. Changing the contrast between neighboring bands revealed how the classifier uses differences in decay to distinguish similar thicknesses.
- **What we can reuse.** For spinning prisms, the frozen design already worked well. Moving the rotation and spectral measurement rules into a classical pipeline yielded **96.87% accuracy** without a speed sensor, close to the trained network’s 97.13%.

| Task | Data | Protocol | Headline result |
|---|---|---|---|
| Steel-plate thickness (0.5 / 0.8 / 1.0 / 1.5 mm) from flash-excited sound | 1,965 single-flash segments, 108 recordings, 9 plate shapes | leave one shape out, cell-balanced recall over 36 shape x thickness cells | DPF 89.95 % (frozen 85.32 %) |
| Rotating-prism side count (3-12 sides) from a modulated 3 kHz tone | 383 recordings, 8 rotation speeds | leave one speed out, accuracy | DPF 97.13 % at 120 epochs (frozen 97.04 %) |

## Repository layout

| Path | Contents |
|---|---|
| `diffphys/dpf/` | Operator library (`ops.py`), the ten candidate structures (`routes.py`), DPF models and the shared training loop (`run.py`), prism baselines (`blackbox.py`, `classical.py`) and prism nested selection (`nested_routes.py`) |
| `diffphys/prism/cache_baseband.py` | 3 kHz demodulation of the prism recordings (input of every prism model) |
| `diffphys/prism/baselines_logo_adapted.py`, `diffphys/prism/legacy/` | 306-feature prism baseline under leave-one-speed-out, with the unchanged flat sources of the original prism repository it imports |
| `experiments/route_comparison/configs/` | Band shape and intensity transform of the ten candidate structures (`route_0` = Gaussian + log, the selected structure) |
| `scripts/` | `train_steel.py` (steel training), `score_steel.py` (cell-balanced recall), `verify_paper_numbers.py` (recomputes the paper's numbers from `results/`) |
| `results/` | Per-segment / per-recording predictions and summary tables behind every table and figure, plus plot data for Fig. 3-5 |
| `paper_map.md` | Where each table, figure and key number of the paper comes from |
| `data/` | Manifests; the audio itself is downloaded from Zenodo (see [data/README.md](data/README.md)) |
| `experiments/` | Archived code of the remaining steel experiments (baselines, nested selection, statistics); see [experiments/README.md](experiments/README.md) |

## Installation

Python 3.12 and a CUDA GPU are recommended (all runs in the paper used an NVIDIA RTX 4060 Laptop GPU).
Install PyTorch for your CUDA version from <https://pytorch.org>, then

```bash
pip install -r requirements.txt
```

## 1. Check the reported numbers (no data or GPU needed)

Only NumPy is required for this step:

```bash
python scripts/verify_paper_numbers.py
```

This recomputes about 290 numbers of the main text and the Supplementary Information (Tables 2-8, S1,
the nested-selection results, interventions, log-linearity and variance-decomposition statistics,
bootstrap intervals and Holm-corrected sign-flip tests) from the tables in `results/` and prints each
next to the value quoted in the paper. It takes a few seconds.

## 2. Get the data

Download the Zenodo record ([doi:10.5281/zenodo.25439959](https://doi.org/10.5281/zenodo.25439959)) and
unzip all parts in the repository root (each archive already contains the `data/...` or
`result_archive/...` prefix):

```bash
for z in steel_part*.zip prism_part*.zip; do unzip -q "$z"; done   # audio -> data/steel, data/prism
unzip -q result_archive.zip                                          # optional: per-fold result files
```

The manifests on Zenodo are identical to `data/manifests/` in this repository. `result_archive/` holds
the per-fold result files (predictions, learned front-end parameters, model states) from which
`results/` was extracted.

## 3. Steel plates

One fold (selected structure, learned front-end, seed 42, 110 x 70 mm held out; about 15 s on the GPU above):

```bash
python scripts/train_steel.py --model route_0 --seeds 42 --shapes 110x70
python scripts/score_steel.py runs/steel/route_0
```

All 27 fits (9 held-out shapes x seeds 42, 7, 123; about 7 min) of each model in the paper:

| Paper | Command (`python scripts/train_steel.py ...`) |
|---|---|
| DPF, learned (Table 2, 4, 5) | `--model route_0` |
| DPF, frozen geometric grid | `--model route_0_frozen --frontend-lr 0` |
| Frozen, bands 2-4 at theoretical f_c (Table 5) | `--model P8_frozen --frontend-lr 0` |
| Learn windows / learn bands only (Table 5) | `--model route_0 --trainable windows` / `--trainable bands` |
| Slope only / energy only (Section 5.4) | `--model D4only` / `--model E4only` |
| Candidate structure *k* = 1..9 (Table 4) | `--model route_k` and `--model route_k_frozen --frontend-lr 0` |
| Spectrogram CNN, same input (Table 2) | `--model panel_cnn --frontend-lr 0` |

Then `python scripts/score_steel.py runs/steel/<model>` gives the cell-balanced and per-thickness recall.

## 4. Rotating prisms

```bash
python diffphys/prism/cache_baseband.py                     # once: demodulated baseband of the 383 recordings
python diffphys/dpf/run.py --scene prism --models route_0 --epochs 120 --frontend-lr 1e-3 --out runs/prism_120
```

| Paper | Command |
|---|---|
| DPF 120 epochs, LR sweep (Table 3, Table S1) | `python diffphys/dpf/run.py --scene prism --models route_0 --epochs 120 --frontend-lr <0.0001, 0.0003, 0.001, 0.003, 0.01>`; frozen: `--models route_0_frozen --frontend-lr 0` |
| Ten candidate structures, 40 epochs (Table 4) | `python experiments/run_route_comparison.py --scenes prism` |
| CNN on DPF-extracted spectra (Table 3) | `python diffphys/dpf/blackbox.py logfreq_dilation` |
| Order-tracking pipelines (Table 3) | `python diffphys/dpf/classical.py prism` |
| 306 handcrafted features (Table 3) | `python diffphys/prism/baselines_logo_adapted.py --mode fixed --out runs/prism_306` (one fold: add `--seeds 42 --gears 80`, about 1.5 min) |
| Nested structure selection (Section 5.3.1) | `python diffphys/dpf/nested_routes.py --scene prism` |

Each run writes `result.json` per fold (predictions, learned parameters, rotation-frequency diagnostics)
and `summary.json` per model.

## Reproducibility notes

* Training with `scripts/train_steel.py` reproduces the archived steel DPF results prediction for
  prediction: ten spot-checked folds (learned, frozen, theoretical f_c, band-only, window-only,
  slope-only, energy-only, power-law and rectangular-band structures) gave identical predictions on
  our GPU with PyTorch 2.11, although the archive was produced with PyTorch 2.5.1. A full 120-epoch
  prism seed (LR 1e-3) and one fold of the 306-feature baseline (seed 42, speed 80) also matched the
  archive exactly.
* The spectrogram CNN is not bit-reproducible: cuDNN convolution training is non-deterministic, and
  repeated runs of one fold differ by several segments.
* Other GPUs or library versions can shift individual predictions; differences of a few tenths of a
  percentage point in the aggregate scores are expected.
* Remaining steel results (SincNet- and LEAF-style front-ends, the statistical substitute, resonance-peak
  and seven-band baselines, classifier substitution, nested selection, interventions) were produced by the
  archived scripts in `experiments/`, which depend on the internal project layout and are provided as
  reference implementations. Their outputs are in `results/` and `result_archive/` (Zenodo);
  `experiments/audit1219/verify.py` independently replays the interventions and the log-linearity
  statistics on the CPU from saved band powers and classifier states.

## License and citation

Code: MIT (see `LICENSE`). Data: see the Zenodo record ([doi:10.5281/zenodo.25439959](https://doi.org/10.5281/zenodo.25439959)). Please cite the paper (`CITATION.cff`).
Correspondence: Xinyuan Wei, xinyuanwei@fudan.edu.cn.
