#!/usr/bin/env python3
"""Black boxes that get exactly the input of the order-layer front-end (dpf3), with and without its dilation draws.

raw      1D CNN on the 14 s complex baseband crop (2 channels, 441 Hz, scaled
         to unit RMS): eight stride-2 layers, receptive field 4.6 s (longer
         than the slowest revolution), mean/std pooling.
logfreq  1D CNN on the three grid spectra the frozen dpf3 comb reads (envelope,
         upper and lower carrier sideband; log-Hz grid, whitening 0.5). A
         change of speed is a shift along the grid, and convolution followed
         by global pooling commutes with a shift: the generic scale-invariant
         architecture, without a rotation read-out.
Training as dpf3: AdamW 3e-3, OneCycle, batch 32, 120 epochs, last epoch,
random 14 s crops; "<model>_dilation": the same time-dilated crops
(run.dilated_crop). Seeds 42, 7, 123, leave-one-gear-out.
Output: results/blackbox/<model>/summary.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

OUT = HERE / "results" / "blackbox"
WIDTHS = {"raw": (2, 16, 24, 32, 48, 64, 96, 128, 128), "logfreq": (3, 32, 64, 96, 128)}
EPOCHS = 120


class ConvNet(nn.Module):
    def __init__(self, widths: tuple[int, ...], n_classes: int) -> None:
        super().__init__()
        self.body = nn.Sequential(*[nn.Sequential(nn.Conv1d(a, b, 9, stride=2, padding=4, bias=False), nn.BatchNorm1d(b), nn.GELU()) for a, b in zip(widths, widths[1:])])
        self.head = nn.Sequential(nn.Linear(2 * widths[-1], 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.std(-1)], 1))


def train_fold(kind: str, dilation: bool, data: dict, train, test, seed: int, device) -> int:
    run.seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    cfg = run.config("prism", "dpf3")
    crop = int(round(cfg["crop_s"] * data["fs"]))
    frontend = run.PrismFrontEnd(cfg, data["fs"], absolute=False).to(device).requires_grad_(False)
    net = ConvNet(WIDTHS[kind], len(data["classes"])).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=EPOCHS * math.ceil(len(train) / 32), pct_start=0.15)
    y = data["y"].to(device)

    def inputs(chosen: torch.Tensor, training: bool) -> torch.Tensor:
        lengths = data["lengths"][chosen]
        if training and dilation:
            z = run.dilated_crop(data["x"][chosen], lengths, crop, cfg["dilation"], generator)
        else:
            room = lengths - crop
            starts = (torch.rand(len(chosen), generator=generator) * (room + 1)).long() if training else room // 2
            index = (starts[:, None] + torch.arange(crop)[None, :]).to(device)
            z = torch.gather(data["x"][chosen], 2, index[:, None, :].expand(-1, 2, -1))
        if kind == "raw":
            return z / z.square().mean((1, 2), keepdim=True).sqrt()
        return torch.stack(frontend.spectra(z)[2], 1)

    for _ in range(EPOCHS):
        net.train()
        order = torch.as_tensor(train)[torch.randperm(len(train), generator=generator)]
        for start in range(0, len(order), 32):
            chosen = order[start : start + 32]
            if len(chosen) == 1:  # BatchNorm cannot train on one sample
                continue
            loss = F.cross_entropy(net(inputs(chosen, True)), y[chosen])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(inputs(torch.as_tensor(test[i : i + 32]), False)).argmax(1) for i in range(0, len(test), 32)])
    return int((pred == y[test]).sum())


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, groups = run.prism_data(device)
    group_of = np.array([str(g) for g in data["group"]])
    seeds = (42, 7, 123)
    for model in sys.argv[1:] or ("raw", "raw_dilation", "logfreq", "logfreq_dilation"):
        kind, dilation = model.removesuffix("_dilation"), model.endswith("_dilation")
        folds = []
        for seed in seeds:
            for g in groups:
                test, train = np.where(group_of == str(g))[0], np.where(group_of != str(g))[0]
                n_correct = train_fold(kind, dilation, data, train, test, seed, device)
                folds.append({"seed": seed, "group": str(g), "n_correct": n_correct, "n": len(test)})
                print(f"  {model} seed {seed} hold out {g}: {n_correct}/{len(test)}", flush=True)
        per_seed = {s: sum(f["n_correct"] for f in folds if f["seed"] == s) for s in seeds}
        (OUT / model).mkdir(parents=True, exist_ok=True)
        (OUT / model / "summary.json").write_text(json.dumps({"model": model, "epochs": EPOCHS, "parameters": sum(p.numel() for p in ConvNet(WIDTHS[kind], len(data["classes"])).parameters()), "folds": folds, "per_seed": per_seed}, indent=1), encoding="utf-8")
        print(f"[blackbox] {model}: " + "  ".join(f"seed {s} {k}/{len(group_of)}" for s, k in per_seed.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
