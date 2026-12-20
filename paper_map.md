# Paper map

Where every table, figure and key number of *Learning to Measure* comes from. "Results" files are in
`results/`; `scripts/verify_paper_numbers.py` recomputes the quoted values from them. "Produced by" names
the code that generated the underlying predictions (training commands are in the README).
Steel scores are cell-balanced recall on the 1,965 segments (36 shape x thickness cells, equal weight,
averaged over seeds 42, 7, 123 unless the model is fit once); prism scores are pooled accuracy over the 383
recordings. Intervals and tests follow Supplementary Note 1 (condition-level bootstrap, 20,000 replicates,
`numpy.random.default_rng(42)`; exact sign-flip tests; Holm correction within the stated family).

## Main text

| Item | Results | Produced by |
|---|---|---|
| Table 1 (ten candidate structures) | `experiments/route_comparison/configs/route_*.yaml` | `diffphys/dpf/routes.py` |
| Table 2 (steel systems) | `steel/summary.csv`, `steel/predictions.csv.gz`, `steel/cells.csv` | DPF and CNN: `scripts/train_steel.py`; LEAF-style: `experiments/steel_dataset_search/plan7_audio.py`; SincNet-style, resonance-peak, seven fixed bands: `plan8_base.py`, `plan8_net.py` |
| Table 3 (prism systems, 95% intervals over speeds) | `prism/summary.csv`, `prism/per_speed.csv` | DPF: `diffphys/dpf/run.py` (120 epochs); CNN: `diffphys/dpf/blackbox.py logfreq_dilation`; order tracking: `diffphys/dpf/classical.py prism`; 306 handcrafted features: `diffphys/prism/baselines_logo_adapted.py --mode fixed` (reported value from the archived 24 folds) |
| Table 4 (all ten structures, 40 epochs) | steel: `steel/summary.csv` (`dpf_*`, `route_k_*`); prism: `prism/summary.csv` (`route_k_*`) | `scripts/train_steel.py --model route_k`; `experiments/run_route_comparison.py --scenes prism` |
| Table 5 (learnable extraction parameters, seven-comparison Holm family) | `steel/summary.csv`, `steel/paired_by_shape.csv` (family `S2`) | `scripts/train_steel.py` (`route_0`, `route_0_frozen`, `P8_frozen`, `--trainable windows/bands`, `D4only`, `E4only`) |
| Table 6 (rotation estimate and side count by speed) | `prism/rotation_by_speed.csv`, `prism/per_speed.csv` (`dpf_120ep_lr1e-3`) | `diffphys/dpf/run.py`, field `rotation_within_5pct` of each fold |
| Table 7 (contrast interventions) | `steel/interventions.csv`; per-shape values in `figures/fig4ab_intervention_by_shape.csv` | `experiments/audit1219/verify.py` (CPU replay; original: `experiments/steel_dataset_search/steel4_mechanism.py`, `plan8_stats.py`) |
| Table 8 (classifier substitution) | `steel/summary.csv` (`*__rbf_svm`, `*__random_forest`, `*__gradient_boosted_trees`) | `experiments/steel_dataset_search/plan8_cpu.py`, `supplement8.py` |
| Fig. 1, Fig. 2, Fig. 6 (schematics and example signals) | - | drawn from the manifests and recordings; no numerical results |
| Fig. 3a (structure chosen per outer fold) | `figures/fig3a_structure_counts.csv`; steel `steel/nested_selection_outer.csv`, `steel/nested_inner_counts.csv`; prism `prism/nested_selection.csv` | steel: `experiments/steel_dataset_search/nested1965/`; prism: `diffphys/dpf/nested_routes.py` |
| Fig. 3b (learned minus frozen per held-out condition) | `figures/fig3b_learned_minus_frozen.csv` | as Tables 2 and 3 |
| Fig. 3c (five steel front-end states) | `figures/fig3c_frontend_states.csv` | as Table 5 |
| Fig. 4a,b (interventions per shape) | `figures/fig4ab_intervention_by_shape.csv` | as Table 7 |
| Fig. 4c (band placement, ideal step responses) | `figures/fig4c_band_placement.csv`; per-fit parameters `steel/learned_band_layout.csv` | learned parameters of the 27 DPF fits |
| Fig. 5a (two readout definitions under two classifiers) | `figures/fig5a_readouts_by_classifier.csv` | as Table 8 and Section 5.4 |
| Fig. 5b,c (variance decomposition, 23,580 band curves) | `figures/fig5bc_band_curves.csv.gz` (one row per segment x band x seed) | `experiments/steel_dataset_search/supplement8.py` (decay records of the statistical front-end) |

## Numbers quoted in the text

| Section | Numbers | Results |
|---|---|---|
| 1, 5.2 | 89.95 vs 55.17 / 51.65 / 84.88 (steel); 97.13 vs 66.41 / 96.26 / 96.87 (prism); +5.07 pp, 7/9 shapes; +18.62 pp at 1.0 mm; hardest cell 54.37 % | `steel/summary.csv`, `steel/cells.csv`, `prism/summary.csv` |
| 5.3.1 | log chosen 9/9 (steel), 7/8 (prism); Gaussian + log 5/9, 4/8; nested 88.62 % vs fixed 90.81 % (steel, seed 42); 94.52 % vs 95.30 % (prism, seed 42); three tied prism folds | `steel/nested_*`, `prism/nested_selection.csv`, `steel/predictions.csv.gz` (seed 42), `prism/per_speed.csv` |
| 5.3.2 | +4.63 pp (7/9), +4.81 pp (8/9), bands only 88.99 %, windows only 85.71 %; prism 40-epoch -0.70 pp, 120-epoch +0.09 pp, LR sweep 96.69-97.30 % | `steel/paired_by_shape.csv`, `prism/summary.csv` |
| 5.4 | slope only 67.70 %, energy only 49.73 %, oracle union 79.25 %; std & mean 86.63 %, +3.32 pp (8 wins, 1 tie) | `steel/summary.csv`, `steel/predictions.csv.gz`; std & mean model: `experiments/steel_dataset_search/plan7_audio.py` |
| 6.1 | R² 0.854 / 0.790 / 0.684 / 0.527; 5,895 pairs, 5,289 vs 606; +12 dB drifts | `steel/log_linearity.csv`, `steel/log_minus_power_r2_by_segment.csv.gz` (layout `L8` = learned) |
| 6.2 | recomputation within 2.56e-5; band-centre medians 5.37 / 8.20 / 10.44 / 14.62 kHz; window medians 130 / 213 / 189 / 108 ms | `steel/learned_band_layout.csv` (recomputation: `experiments/steel_dataset_search/plan7_log.py`) |
| 6.2.2 | 79.3 % (77.6 % frozen) rotation estimates within 5 %; synthetic harmonic diagnostics | `prism/rotation_by_speed.csv`; synthetic check: `experiments/steel_dataset_search/plan7_log.py` (`synthetic`) |
| 6.3.2 | band 2 near f_c(1.5 mm) in 27/27 fits; crossover median 12.384 kHz, within 5 % of f_c(1.0 mm) in 26/27 fits | `steel/learned_band_layout.csv` |
| 6.4 | SVM 87.66 vs 87.60 %; agreement 92.8 %; trees 79.39 / 79.67 %, 1.0 mm read as 0.8 mm 36.4 / 26.7 % | `steel/predictions.csv.gz` |
| 6.5 | 85.8 % variance explained, 99.45 % negative slopes, mean slope 43.7 s⁻¹, reconstruction error 2.0 s⁻¹, 10th percentile 0.57 | `steel/variance_decomposition_summary.csv`, `figures/fig5bc_band_curves.csv.gz` |

## Supplementary Information

| Item | Results | Produced by |
|---|---|---|
| Table S1 (prism front-end LR sweep, 120 epochs) | `prism/per_speed.csv` (`dpf_120ep_*`) | `diffphys/dpf/run.py --scene prism --models route_0 --epochs 120 --frontend-lr <lr>` |
| Note 1 (intervals and tests) | implemented in `scripts/verify_paper_numbers.py` (`paired`, `holm`, `interval`) | - |
