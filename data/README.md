# Data

The audio is distributed through Zenodo ([doi:10.5281/zenodo.25439959](https://doi.org/10.5281/zenodo.25439959)); this folder holds the manifests. Unzip
`steel_part*.zip` and `prism_part*.zip` in the repository root; the paths in the manifests are relative to `data/`.

## Steel plates — `manifests/steel_segments.csv`

1,965 single-flash segments from 108 recordings of type-304 stainless-steel plates (thickness 0.5, 0.8, 1.0,
1.5 mm; nine planar shapes from 100 x 100 mm to 280 x 130 mm). Plates rest on four supports near their
corners and are excited by a xenon flash; a microphone records at 44.1 kHz. One flash is one sample.

| Column | Meaning |
|---|---|
| `id` | segment identifier (recording batch, plate shape and thickness code, take, event index, time in the source recording) |
| `shape` | planar shape; `100sq` = 100 x 100 mm, `110x70` = 110 x 70 mm, ... (nine shapes) |
| `thickness_mm` | target class |
| `recording_id` | source recording; all segments of a recording share its shape and thickness |
| `clip` | segment WAV (two channels, 44.1 kHz), relative to `data/` |
| `source` | source recording (WAV or M4A) the segment was cut from, relative to `data/` |

Preprocessing (in `scripts/train_steel.py`): channel mean, peak normalisation, 1024-point Hann STFT with a
128-sample hop, alignment on the frame of maximum broadband power (the flash), 16 frames before and 52
frames from the flash. Evaluation leaves one shape out; every segment of the held-out shape is tested.

## Rotating prisms — `manifests/prism_recordings.csv`

383 two-channel recordings (14-36 s, 44.1 kHz) of a 3 kHz tone modulated by a rotating regular N-sided prism
(N = 3, 4, 5, 6, 7, 8, 10, 12; one prism per side count), at eight speed settings and six mounting
positions (`c`, `l`, `r`, `u1`, `u2` and `c_blocked`; the last are the recordings in folder `recodings_obs`, whose file names carry the tag `bloked`).

| Column | Meaning |
|---|---|
| `id` | recording identifier relative to `prism/Recordings/` |
| `sides` | target class |
| `position` | mounting position |
| `speed_setting` | turntable setting (80 ... 220); the evaluation leaves one setting out |
| `calibrated_rotation_hz` | independently measured rotation frequency; used only to evaluate the rotation-frequency estimate, never for training or inference |
| `file` | WAV path relative to `data/` |

Folder and file names (including the spellings `recodings_obs` and `bloked`) are kept as recorded.
