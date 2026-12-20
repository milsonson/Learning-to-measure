"""Shared helpers for the isolated 1,965-panel nested rerun.

All new writes go under ``nested1965/``.  The old plan6 files are read as
immutable inputs.  The old 2,072-row session cache is read through
``steel4_base.session()``; no old output directory is written by this module.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from datetime import datetime

# Make the old experiment directory importable when this file is run directly.
D = Path(__file__).resolve().parents[1]
if str(D) not in sys.path:
    sys.path.insert(0, str(D))
O = Path(__file__).resolve().parent

import npaths as P
import steel4_base as base

# Read-only, immutable inputs and definitions.
T = base.T
G = base.G
C = base.C
PANEL = base.PANEL
SEED = P.SEED
TARGET = P.TARGET_SHAPE
NEW_OUTER = tuple(g for g in G if g != TARGET)
MENU = base.MENU
MENUS = MENU
PILOT_TASKS = tuple((P.PILOT_OUTER, m) for m in P.PILOT_CANDIDATES)
rel = base.rel
hash_ids = base.f.hash_ids


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + f".{os.getpid()}.tmp")
    pending.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    pending.replace(path)


def table(path: Path, rows) -> None:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + f".{os.getpid()}.tmp")
    pd.DataFrame(rows).to_csv(
        pending, index=False, encoding="utf-8-sig", float_format="%.12g"
    )
    pending.replace(path)


def csv_rows(path: Path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def t_ids(shape: str):
    return [i for i in T if PANEL[i]["shape"] == shape]


def t_train_ids(excluded):
    excluded = set(excluded)
    return [i for i in T if PANEL[i]["shape"] not in excluded]


def t_denom(shape: str):
    return dict(Counter(PANEL[i]["thickness"] for i in t_ids(shape)))


def count_cells(rows, expected_shape: str):
    """Return {thickness: [correct, n]} and validate a per-sample prediction list."""
    expected = t_ids(expected_shape)
    assert len(rows) == len(expected), (len(rows), len(expected))
    assert [(r["id"], r.get("shape")) for r in rows] == [
        (i, PANEL[i]["shape"]) for i in expected
    ]
    out = {c: [0, 0] for c in C}
    for r, i in zip(rows, expected, strict=True):
        assert r["target"] == PANEL[i]["thickness"]
        assert r["prediction"] == C[base.np.argmax(r["logits"])]
        assert r["target"] in C and r["prediction"] in C
        assert base.np.isfinite([*r["logits"], *r["readings"]]).all()
        out[r["target"]][0] += int(r["prediction"] == r["target"])
        out[r["target"]][1] += 1
    assert {k: v[1] for k, v in out.items()} == t_denom(expected_shape)
    return out


def panel_count_cells(rows, shape: str):
    expected = base.ids(shape)
    assert len(rows) == len(expected)
    assert [(r["id"], r["target"]) for r in rows] == [
        (i, PANEL[i]["thickness"]) for i in expected
    ]
    out = {c: [0, 0] for c in C}
    for r in rows:
        assert r["prediction"] == C[base.np.argmax(r["logits"])]
        out[r["target"]][0] += int(r["prediction"] == r["target"])
        out[r["target"]][1] += 1
    assert {k: v[1] for k, v in out.items()} == base.denom(shape)
    return out


def old_fit_ref(m: str, g: str, h: str = TARGET):
    key = "__".join(sorted([g, h]))
    return P.OLD_FITS / base.model(m) / (key + ".json")


def fit_ref(m: str, g: str, h: str = TARGET):
    key = "__".join(sorted([g, h]))
    return P.FITS / base.model(m) / (key + ".json")


def session():
    """Open the validated old panel session read-only and keep its old training key."""
    a = base.session()
    assert a.key == base.verify_lock()
    assert a.data["ids"] == list(PANEL) and len(a.data["ids"]) == 2072
    return a


def jsonable_row(r):
    return {
        k: r[k]
        for k in ("id", "target", "prediction", "logits", "readings")
    }


def write_env(a) -> None:
    # Keep the preflight protocol-audited snapshot at P.ENVIRONMENT unchanged;
    # each worker's live session environment is recorded separately.
    write_json(
        P.AUD / "运行环境.json",
        {
            "when": now(),
            "environment": a.env,
            "identity": a.identity,
            "key": a.key,
            "n_rows": len(a.data["ids"]),
            "source_cache": str(P.OLD_CACHE),
            "cache_note": "validated old 2,072-row session cache used read-only",
        },
    )
