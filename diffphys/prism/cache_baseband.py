#!/usr/bin/env python3
"""Complex baseband of every prism recording around the 3 kHz carrier.

z(t) = lowpass(x(t) exp(-i 2 pi 3000 t)), +-180 Hz, decimated 44100 -> 441 Hz.
Everything learnable (fine carrier offset, band width, windows) happens later
on this baseband, so the cache holds no learned choice.

录音位置由 diffphys/paths.py 决定（默认 <包根>/data/prism/Recordings，见那里
的目录表）；输出固定写在包内：diffphys/prism/cache/baseband.pt
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

PRISM = paths.prism_dir()  # 见 diffphys/paths.py：环境变量 DPF_PRISM 优先
OUT = Path(__file__).resolve().parent / "cache" / "baseband.pt"
CARRIER_HZ = 3000.0
FS_IN, DECIMATE = 44100, 100
FS = FS_IN / DECIMATE
NAME = re.compile(r"^(?P<shape>\d+)_(?P<pos>[a-z0-9]+)_(?P<gear>\d+)_(?P<mat>[a-z]+)")
PERIOD_S = {80: 2.522, 100: 1.433, 120: 0.983, 140: 0.733, 160: 0.600, 180: 0.495, 200: 0.4326, 220: 0.397}


def main() -> int:
    files = sorted((PRISM / "Recordings").rglob("*.wav"))
    sos = signal.butter(8, 180.0, "low", fs=FS_IN, output="sos")
    rows = []
    for path in files:
        x, sr = sf.read(str(path), always_2d=True)
        assert sr == FS_IN
        x = x.mean(1)
        t = np.arange(len(x)) / FS_IN
        z = x * np.exp(-2j * np.pi * CARRIER_HZ * t)
        z = signal.sosfiltfilt(sos, z.real) + 1j * signal.sosfiltfilt(sos, z.imag)
        z = z[::DECIMATE]
        m = NAME.match(path.stem)
        gear = int(m.group("gear"))
        rows.append({
            "sample_id": str(path.relative_to(PRISM / "Recordings").with_suffix("")),
            "shape": int(m.group("shape")),
            "position": m.group("pos") + ("_blocked" if "bloked" in path.stem else ""),
            "folder": path.parent.name,
            "gear": gear,
            "rotation_hz": 1.0 / PERIOD_S[gear],
            "z": torch.tensor(np.stack([z.real, z.imag]), dtype=torch.float32),
        })
        print(path.name, len(z), flush=True) if len(rows) % 50 == 0 else None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"fs": FS, "carrier_hz": CARRIER_HZ, "rows": rows}, OUT)
    print(OUT, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
