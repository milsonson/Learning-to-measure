"""Isolated selector for the 1,965-panel nested rerun.

This module reads only the new protocol snapshot and the new inner-count table.
It never imports a data, model, old-panel or outer-prediction module.  Exact
Fraction arithmetic and the pre-registered menu order are delegated to the
pure selector in the old repository.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import npaths as P

if str(P.D) not in sys.path:
    sys.path.insert(0, str(P.D))
import steel4_select as pure

LOCK = P.SELECT_LOCK
HEADER = ["g", "h", "candidate", "truth", "correct", "n"]


def sha(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _read_inputs():
    p = json.loads(P.PROTOCOL_LOCK.read_text(encoding="utf-8-sig"))
    rows = []
    with P.COUNTS.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == HEADER
        for g, h, m, c, x, n in reader:
            rows.append((g, h, m, c, int(x), int(n)))
    return p, rows


def _chosen(g, protocol, rows):
    sub = [r for r in rows if r[0] == g]
    if len(sub) != 480:
        raise ValueError(f"{g}: expected 480 inner cells, got {len(sub)}")
    return pure.pick(g, protocol, sub)


def _compute(protocol, rows):
    results = {g: _chosen(g, protocol, rows) for g in protocol["shapes"]}
    assert len(results) == 9
    return results


def _tests(protocol, rows, results):
    names = list(pure.tests(protocol))
    g0 = protocol["shapes"][0]
    base = results[g0]
    # Changes to any other outer fold's counts must not touch this fold.
    altered = []
    for g, h, m, c, x, n in rows:
        if g == g0:
            altered.append((g, h, m, c, x, n))
        else:
            altered.append((g, h, m, c, n - x, n))
    assert _chosen(g0, protocol, altered) == base
    names.append("other_g_counts_blind")

    # The selector's file inputs are exactly the protocol and inner counts.
    from unittest.mock import patch

    opened = []
    original = Path.open

    def spy(self, *args, **kwargs):
        opened.append(self)
        return original(self, *args, **kwargs)

    with patch.object(Path, "open", spy):
        p2, rows2 = _read_inputs()
    assert p2 == protocol and rows2 == rows
    assert set(opened) == {P.PROTOCOL_LOCK, P.COUNTS}
    names.append("only_protocol_and_counts_opened")
    return names


def calculate():
    protocol, rows = _read_inputs()
    results = _compute(protocol, rows)
    return {
        "protocol": sha(P.PROTOCOL_LOCK),
        "counts": sha(P.COUNTS),
        "code": sha(Path(__file__)),
        "scoring": sha(P.D / "steel4_select.py"),
        "tests": _tests(protocol, rows, results),
        "results": results,
        "sha": sha256(json.dumps(results, sort_keys=True).encode()).hexdigest(),
    }


def write_tables(results):
    """Write the 135 candidate scores and the 36 menu choices as CSV views."""
    protocol = json.loads(P.PROTOCOL_LOCK.read_text(encoding="utf-8-sig"))
    joint = pure.menus(protocol)["joint"]
    ranking = []
    for g in protocol["shapes"]:
        scores = results[g]["scores"]
        values = {m: Fraction(v) for m, v in scores.items()}
        order = results[g]["choices"]["joint"]["order"]
        for m in joint:
            v = values[m]
            ranking.append(
                {
                    "g": g,
                    "candidate": m,
                    "exact": scores[m],
                    "inner": 100 * float(v),
                    "rank": 1 + sum(z > v for z in values.values()),
                    "position": order.index(m) + 1,
                }
            )
    assert len(ranking) == 135
    P.RANKING.parent.mkdir(parents=True, exist_ok=True)
    tmp = P.RANKING.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["g", "candidate", "exact", "inner", "rank", "position"]
        )
        w.writeheader()
        w.writerows(ranking)
    tmp.replace(P.RANKING)

    choices = []
    for g in protocol["shapes"]:
        for menu in ("joint", "frozen", "learned", "same6"):
            r = results[g]["choices"][menu]
            choices.append(
                {
                    "g": g,
                    "menu": menu,
                    "first": r["first"],
                    "second": r["second"],
                    "first_score": 100 * float(Fraction(results[g]["scores"][r["first"]])),
                    "second_score": 100 * float(Fraction(results[g]["scores"][r["second"]])),
                    "gap": r["gap"],
                    "gap_pp": 100 * float(Fraction(r["gap"])),
                    "ties": ",".join(r["ties"]),
                    "order": ",".join(r["order"]),
                }
            )
    assert len(choices) == 36
    tmp = P.MENU_CHOICES.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "g",
                "menu",
                "first",
                "second",
                "first_score",
                "second_score",
                "gap",
                "gap_pp",
                "ties",
                "order",
            ],
        )
        w.writeheader()
        w.writerows(choices)
    tmp.replace(P.MENU_CHOICES)


def validate():
    j = json.loads(LOCK.read_text(encoding="utf8"))
    time = j.pop("time")
    assert time
    assert j == calculate()
    return j["results"]


def main():
    if not LOCK.exists():
        q = calculate()
        tmp = LOCK.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(time=datetime.now().astimezone().isoformat(), **q),
                indent=2,
            ),
            encoding="utf8",
        )
        tmp.replace(LOCK)
    results = validate()
    write_tables(results)
    assert len(results) == 9
    print("9 selections locked", sha(LOCK), flush=True)
    for g in results:
        print(
            g,
            results[g]["choices"]["joint"]["first"],
            results[g]["choices"]["joint"]["second"],
            results[g]["choices"]["joint"]["gap"],
            flush=True,
        )


if __name__ == "__main__":
    main()
