"""Merge the old 4,080 reused inner cells with the 240 recomputed cells."""
from __future__ import annotations

import csv
import os
import shutil
from itertools import product

import common as C
import npaths as P
import fit as F


def write_counts(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["g", "h", "candidate", "truth", "correct", "n"])
        w.writeheader()
        w.writerows(rows)
    pending.replace(path)


def ensure_task_subdirs(tasks):
    """Keep the canonical flat JSON and a per-task subdirectory hardlink/copy."""
    for t in tasks:
        flat = C.fit_ref(t["candidate"], t["outer_g"], t["validation_shape"])
        target = flat.parent / flat.stem / "result.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert C.sha(target) == C.sha(flat), target
            continue
        try:
            os.link(flat, target)
        except OSError:
            shutil.copy2(flat, target)
    return len(tasks)


def collect_fits():
    tasks = F.rows()
    ensure_task_subdirs(tasks)
    out = {}
    for t in tasks:
        path = C.fit_ref(t["candidate"], t["outer_g"], t["validation_shape"])
        j = F.validate_result(path, t)
        key = (t["outer_g"], t["candidate"])
        assert key not in out
        out[key] = {
            "counts_T": {c: [int(x) for x in j["counts_T"][c]] for c in C.C},
            "ref": C.rel(path),
            "sha256": C.sha(path),
            "train_ids_sha256": j["train_ids_sha256"],
            "validation_ids_sha256": j["validation_ids_sha256"],
        }
    assert len(out) == 8 * 15 == 120
    assert set(out) == {(g, m) for g in C.NEW_OUTER for m in C.MENU}
    return out


def main():
    old_rows = C.csv_rows(P.OLD_COUNTS)
    assert len(old_rows) == 4320
    old_map = {(r["g"], r["h"], r["candidate"], r["truth"]): r for r in old_rows}
    assert len(old_map) == 4320
    fits = collect_fits()
    new_rows = []
    reuse = []
    recomputed = []
    old_counts_sha = C.sha(P.OLD_COUNTS)
    for r in old_rows:
        g, h, m, c = r["g"], r["h"], r["candidate"], r["truth"]
        x0, n0 = int(r["correct"]), int(r["n"])
        replace = h == C.TARGET and g != C.TARGET and c in ("0.8", "1.0")
        if replace:
            v = fits[(g, m)]
            x, n = v["counts_T"][c]
            new_rows.append(
                {"g": g, "h": h, "candidate": m, "truth": c, "correct": x, "n": n}
            )
            recomputed.append(
                {
                    "g": g,
                    "h": h,
                    "candidate": m,
                    "truth": c,
                    "correct": x,
                    "n": n,
                    "old_correct": x0,
                    "old_n": n0,
                    "ref": v["ref"],
                    "sha256": v["sha256"],
                    "source": "nested1965 new double-exclusion fit",
                    "train_ids_sha256": v["train_ids_sha256"],
                    "validation_ids_sha256": v["validation_ids_sha256"],
                }
            )
        else:
            x, n = x0, n0
            new_rows.append(
                {"g": g, "h": h, "candidate": m, "truth": c, "correct": x, "n": n}
            )
            extra = {}
            if h == C.TARGET and g != C.TARGET:
                extra = {
                    "verified_by": fits[(g, m)]["ref"],
                    "verified_sha256": fits[(g, m)]["sha256"],
                }
            reuse.append(
                {
                    "g": g,
                    "h": h,
                    "candidate": m,
                    "truth": c,
                    "correct": x,
                    "n": n,
                    "old_correct": x0,
                    "old_n": n0,
                    "source": "plan6/嵌套/内层计数.csv",
                    "ref": C.rel(P.OLD_COUNTS),
                    "sha256": old_counts_sha,
                    **extra,
                }
            )
        # Denominator must match the new T-only cell population.
        assert n == C.t_denom(h)[c] and 0 <= x <= n, (g, h, m, c, x, n)
    assert len(recomputed) == 240
    assert len(reuse) == 4080
    assert len(new_rows) == 4320
    # The 0.5 mm and 1.5 mm 110x70 cells were not supposed to change; confirm
    # they agree between the old counts and the new fit predictions.
    for g in C.NEW_OUTER:
        for m in C.MENU:
            for c in ("0.5", "1.5"):
                old = old_map[(g, C.TARGET, m, c)]
                new = fits[(g, m)]["counts_T"][c]
                assert [int(old["correct"]), int(old["n"])] == new, (g, m, c)
    # The new T denominator must be used exactly for the two changed cells.
    for g in C.NEW_OUTER:
        for m in C.MENU:
            for c in ("0.8", "1.0"):
                assert fits[(g, m)]["counts_T"][c][1] == C.t_denom(C.TARGET)[c]
    # Preserve a full-table key set and all old keys.
    assert set((r["g"], r["h"], r["candidate"], r["truth"]) for r in new_rows) == set(old_map)
    write_counts(P.COUNTS, new_rows)
    C.table(P.REUSE, reuse)
    C.table(P.RECOMPUTED, recomputed)
    old_audit = C.csv_rows(P.OLD_FIT_AUDIT)
    reused_fits = [
        dict(r, reuse_source="plan6/嵌套/拟合", used_in_counts=C.rel(P.OLD_COUNTS))
        for r in old_audit
        if C.TARGET not in r["excluded"].split("__")
    ]
    assert len(reused_fits) == 420
    C.table(P.AUD / "复用拟合.csv", reused_fits)
    summary = {
        "when": C.now(),
        "old_counts": C.rel(P.OLD_COUNTS),
        "old_counts_sha256": old_counts_sha,
        "new_counts": C.rel(P.COUNTS),
        "new_counts_sha256": C.sha(P.COUNTS),
        "rows": len(new_rows),
        "reused_rows": len(reuse),
        "recomputed_rows": len(recomputed),
        "reuse_sha256": C.sha(P.REUSE),
        "recomputed_sha256": C.sha(P.RECOMPUTED),
        "reused_fit_manifest": C.rel(P.AUD / "复用拟合.csv"),
        "reused_fit_manifest_sha256": C.sha(P.AUD / "复用拟合.csv"),
        "reused_fits": len(reused_fits),
        "unchanged_110x70_thickness_0.5_1.5_verified": True,
        "all_denominators_match_T": True,
        "new_fits": len(fits),
    }
    C.write_json(P.AUD / "合并验收.json", summary)
    print("merged", len(new_rows), "reused", len(reuse), "recomputed", len(recomputed), C.now(), flush=True)


if __name__ == "__main__":
    main()
