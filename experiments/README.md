# Archived experiment code

This folder keeps the scripts that produced the steel results which are not covered by
`scripts/train_steel.py`. They are published as reference implementations: they were written for the
internal project layout (protocol locks, cached spectrograms, intermediate audit files) and do not run
from a fresh checkout. Their outputs are in `results/` and, per fold, in `result_archive/` of the Zenodo
record. Comments and log messages are partly in Chinese.

| Path | What it implements |
|---|---|
| `steel_dataset_search/plan3_fit.py`, `plan4_fit.py`, `supplement4_fit.py`, `steel4_fit.py` | the original fold loops for the DPF models, ablations and candidate structures (same call to `diffphys/dpf/run.py::train_fold` as `scripts/train_steel.py`) |
| `steel_dataset_search/plan7_audio.py` | statistical substitute (windowed std and mean) and the LEAF-style waveform front-end |
| `steel_dataset_search/plan8_base.py`, `plan8_net.py`, `plan8_cpu.py` | SincNet-style front-end, resonance-peak and seven-fixed-band baselines, retrained heads and RBF-SVM classifier substitution |
| `steel_dataset_search/supplement8.py` | random forest and gradient-boosted trees on frozen readouts; per-curve variance decomposition (Fig. 5b,c) |
| `steel_dataset_search/plan7_log.py` | log-linearity and gain checks, independent recomputation of the readouts, synthetic harmonic diagnostics of the prism rotation reference |
| `steel_dataset_search/steel4_*.py`, `plan5_mechanism.py`, `plan8_stats.py` | candidate menu, controlled readout interventions and paired statistics |
| `steel_dataset_search/nested1965/` | nested structure selection on the 1,965-segment dataset (inner leave-one-shape-out counts, selection rule, outer scoring) |
| `steel_dataset_search/rescore_1965.py` | scoring of all archived steel predictions on the 1,965 segments |
| `audit1219/` | self-contained CPU replay of the interventions (Table 7) and log-linearity statistics (Section 6.1) from saved band powers, training statistics and classifier states in `audit1219/input/`; run `python experiments/audit1219/verify.py` (prints `OLD PASS` and `NEW PASS`) |
| `run_route_comparison.py` | batch launcher of the ten candidate structures (used for the prism, Table 4) |

`audit1219/verify.py` first replays an earlier evaluation set that also contained 107 segments outside
the paper's dataset (`OLD`), then recomputes everything on the 1,965 segments (`NEW`); only `NEW` enters the paper.
