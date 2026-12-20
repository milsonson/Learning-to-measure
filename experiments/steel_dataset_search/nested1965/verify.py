"""Read-only verification of all artifacts produced by the 1,965-panel rerun."""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import common as C
import npaths as P
import preflight as pre
import fit as F
import choice as chooser
import score as S

CN = C.C
G = C.G
T = C.T


def _read(path):
    return C.csv_rows(path)


def _num(row, key):
    return float(row[key])


def sample_scores(rows):
    """Exact shape scores from per-sample rows with shape/target/prediction."""
    groups = {g: {c: [0, 0] for c in CN} for g in G}
    ids = {g: [] for g in G}
    for r in rows:
        g = r["shape"]
        ids[g].append(r["id"])
        groups[g][r["target"]][0] += int(r["prediction"] == r["target"])
        groups[g][r["target"]][1] += 1
    for g in G:
        assert ids[g] == C.t_ids(g), (g, len(ids[g]))
        assert {c: groups[g][c][1] for c in CN} == C.t_denom(g)
    shape = {
        g: sum((Fraction(groups[g][c][0], groups[g][c][1]) for c in CN), Fraction()) / len(CN)
        for g in G
    }
    total = sum(shape.values(), Fraction()) / len(shape)
    return shape, groups, total


def one_shape_score(rows, g):
    assert [r["id"] for r in rows] == C.t_ids(g), g
    counts = {c: [0, 0] for c in CN}
    for r in rows:
        assert r["shape"] == g
        counts[r["target"]][0] += int(r["prediction"] == r["target"])
        counts[r["target"]][1] += 1
    assert {c: counts[c][1] for c in CN} == C.t_denom(g)
    return sum((Fraction(counts[c][0], counts[c][1]) for c in CN), Fraction()) / len(CN)


def make_scores_from_rows(rows, by_key):
    out = {}
    for key in sorted({r[by_key] for r in rows}):
        sub = [r for r in rows if r[by_key] == key]
        out[key], _, _ = sample_scores(sub)
    return out


def check_fits():
    tasks = F.rows()
    assert len(tasks) == 120
    assert sum(t["pilot"] for t in tasks) == 2
    results = {}
    for t in tasks:
        path = C.fit_ref(t["candidate"], t["outer_g"], t["validation_shape"])
        j = F.validate_result(path, t)
        results[(t["candidate"], t["outer_g"])] = j
    assert len(results) == 120
    pilot = C.read_json(P.PILOT)
    assert pilot["all_reproduced"] and pilot["all_reloaded"]
    return results


def check_counts(fits):
    old = _read(P.OLD_COUNTS)
    new = _read(P.COUNTS)
    assert len(old) == len(new) == 4320
    assert list(new[0]) == ["g", "h", "candidate", "truth", "correct", "n"]
    old_map = {(r["g"], r["h"], r["candidate"], r["truth"]): r for r in old}
    new_map = {(r["g"], r["h"], r["candidate"], r["truth"]): r for r in new}
    assert len(old_map) == len(new_map) == 4320 and set(old_map) == set(new_map)
    changed = 0
    for k, r in new_map.items():
        g, h, m, c = k
        x, n = int(r["correct"]), int(r["n"])
        assert n == C.t_denom(h)[c] and 0 <= x <= n, (k, x, n)
        if h == C.TARGET and g != C.TARGET and c in ("0.8", "1.0"):
            changed += 1
            exp = [int(v) for v in fits[(m, g)]["counts_T"][c]]
            assert [x, n] == exp, (k, x, n, exp)
        else:
            o = old_map[k]
            assert [x, n] == [int(o["correct"]), int(o["n"])], k
    assert changed == 240
    assert len(_read(P.REUSE)) == 4080 and len(_read(P.RECOMPUTED)) == 240
    assert len(_read(P.AUD / "复用拟合.csv")) == 420
    return {"rows": 4320, "replaced": 240, "reused": 4080, "reused_fits": 420}


def check_selection():
    results = chooser.validate()
    lock = C.read_json(P.SELECT_LOCK)
    assert len(results) == 9 and len(lock["results"]) == 9
    scores = sum(len(v["scores"]) for v in results.values())
    choices = sum(len(v["choices"]) for v in results.values())
    assert scores == 135 and choices == 36
    old = C.read_json(P.OLD_SELECT_LOCK)
    assert results["110x70"] == old["results"]["110x70"]
    assert lock["tests"] and "only_protocol_and_counts_opened" in lock["tests"]
    assert "other_g_counts_blind" in lock["tests"]
    assert len(_read(P.RANKING)) == 135 and len(_read(P.MENU_CHOICES)) == 36
    return {"scores": scores, "choices": choices, "ranking_rows": 135, "menu_rows": 36, "g110x70_unchanged": True}


def check_outer():
    cand = _read(P.CANDIDATE_ROWS)
    menu = _read(P.OUTER_ROWS)
    assert len(cand) == 15 * 1965 and len(menu) == 4 * 1965
    for name in C.MENU:
        sub = [r for r in cand if r["candidate"] == name]
        assert len(sub) == 1965 and len({r["id"] for r in sub}) == 1965
        assert {r["id"] for r in sub} == set(T)
    for name in ("joint", "frozen", "learned", "same6"):
        sub = [r for r in menu if r["name"] == name]
        assert len(sub) == 1965 and len({r["id"] for r in sub}) == 1965
        assert {r["id"] for r in sub} == set(T)
    # Candidate shape scores from the 15 candidate per-sample tables.
    cshape = make_scores_from_rows(cand, "candidate")
    cfolds = _read(P.CANDIDATE_FOLDS)
    assert len(cfolds) == 135
    for r in cfolds:
        name, g = r["candidate"], r["outer_g"]
        sub = [x for x in cand if x["candidate"] == name and x["shape"] == g]
        total = one_shape_score(sub, g)
        assert abs(100 * float(total) - _num(r, "score")) < 1e-9, (name, g)
    # Menu totals and confusion diagonal from the four menu per-sample tables.
    mshape = make_scores_from_rows(menu, "name")
    totals = {r["menu"]: r for r in _read(P.TOTALS)}
    for name in ("joint", "frozen", "learned", "same6"):
        assert abs(100 * float(sum(mshape[name].values(), Fraction()) / len(G)) - _num(totals[name], "score")) < 1e-9
        # confusion diagonal mean
        sub = [r for r in menu if r["name"] == name]
        diag = []
        for c in CN:
            row = []
            for k in CN:
                vals = []
                for g in G:
                    part = [r for r in sub if r["shape"] == g and r["target"] == c]
                    vals.append(Fraction(sum(r["prediction"] == k for r in part), len(part)))
                row.append(sum(vals, Fraction()) / len(G))
            diag.append(row[CN.index(c)])
        assert abs(100 * float(sum(diag, Fraction()) / 4) - _num(totals[name], "score")) < 1e-9
    # Selected candidate per fold agrees with the lock.
    sel = chooser.validate()
    for r in _read(P.OUTER):
        g, name = r["g"], r["menu"]
        assert r["candidate"] == sel[g]["choices"][name]["first"]
    assert len(_read(P.OUTER)) == 36
    assert len(_read(P.CELLS)) == 144
    assert len(_read(P.CONFUSION)) == 16
    assert len(_read(P.CANDIDATE_CELLS)) == 540
    assert len(_read(P.CANDIDATE_TOTAL)) == 15
    assert len(_read(P.FREQ)) == 36
    assert len(_read(P.STRUCT_FREQ)) >= 4
    return {"candidate_rows": len(cand), "menu_rows": len(menu), "candidate_folds": 135}


def check_s4():
    cand = _read(P.CANDIDATE_ROWS)
    menu = _read(P.OUTER_ROWS)
    mshape = make_scores_from_rows(menu, "name")
    cshape = make_scores_from_rows(cand, "candidate")
    fixed = {
        "fixed_L8": cshape["route_0/learned"],
        "fixed_F8": cshape["route_0/frozen"],
    }
    units = S.make_units()
    tests = [("joint", "fixed_L8"), ("joint", "fixed_F8"), ("same6", "frozen")]
    ids = [
        ("joint", "route_0/learned@42"),
        ("joint", "route_0/frozen@42"),
        ("same6", "frozen"),
    ]
    all_shape = dict(mshape)
    all_shape.update(fixed)
    expected = []
    for (l, r), (ll, rr) in zip(tests, ids):
        vec = [100 * (all_shape[l][g] - all_shape[r][g]) for g in G]
        calc = units.calc(vec, test=True)
        expected.append(
            {
                "left": ll,
                "right": rr,
                "estimate": calc["estimate"],
                "low": calc["low"],
                "high": calc["high"],
                "p": calc["p"],
                "wins": sum(x > 0 for x in vec),
                "ties": sum(x == 0 for x in vec),
                "losses": sum(x < 0 for x in vec),
            }
        )
    S.holm(expected)
    actual = _read(P.S4)
    assert len(actual) == 3
    for e, r in zip(expected, actual, strict=True):
        assert e["left"] == r["left"] and e["right"] == r["right"]
        for key in ("estimate", "low", "high", "p", "holm"):
            assert abs(e[key] - _num(r, key)) < 1e-8, (key, e[key], r[key])
        assert (e["wins"], e["ties"], e["losses"]) == (
            int(r["wins"]),
            int(r["ties"]),
            int(r["losses"]),
        )
    # Old-selection-only diagnostic on T.
    diag = C.read_json(P.AUD / "旧选择换外测.json")
    old = C.read_json(P.OLD_SELECT_LOCK)
    vals = []
    for g in G:
        name = old["results"][g]["choices"]["joint"]["first"]
        sub = [x for x in cand if x["candidate"] == name and x["shape"] == g]
        vals.append(one_shape_score(sub, g))
    expect = 100 * float(sum(vals, Fraction()) / len(vals))
    assert abs(expect - diag["score"]) < 1e-9
    return {"s4_rows": 3, "old_selection_on_T": expect}


def check_file_hashes():
    j = C.read_json(P.FILE_HASHES)
    files = j["files"]
    for rel, h in files.items():
        p = P.ROOT / rel
        assert p.exists() and C.sha(p) == h, rel
    # All regular new files except the manifest itself and cache noise are listed.
    actual = {}
    for p in P.O.rglob("*"):
        if not p.is_file():
            continue
        if (
            p == P.FILE_HASHES
            or p == P.ACCEPTANCE
            or "__pycache__" in p.parts
            or p.suffix == ".pyc"
        ):
            continue
        actual[C.rel(p)] = C.sha(p)
    assert set(actual) == set(files), (set(actual) - set(files), set(files) - set(actual))
    return {"files": len(files)}


def collect(with_file_hashes=True):
    checks = []

    def run(name, fn):
        try:
            detail = fn()
            checks.append({"name": name, "ok": True, "detail": detail})
        except Exception as e:
            checks.append(
                {
                    "name": name,
                    "ok": False,
                    "detail": {"error": f"{type(e).__name__}: {e}"},
                }
            )

    try:
        protocol = pre.verify_existing_protocol()
        project = pre.check_project()
        checks.append(
            {
                "name": "protocol_lock",
                "ok": True,
                "detail": {"protocol": C.sha(P.PROTOCOL_LOCK), "project_check": project},
            }
        )
    except Exception as e:
        checks.append(
            {
                "name": "protocol_lock",
                "ok": False,
                "detail": {"error": f"{type(e).__name__}: {e}"},
            }
        )
    fits = None
    try:
        fits = check_fits()
    except Exception as e:
        checks.append(
            {"name": "120_fits", "ok": False, "detail": {"error": f"{type(e).__name__}: {e}"}}
        )
    else:
        checks.append(
            {
                "name": "120_fits",
                "ok": True,
                "detail": {
                    "fits": 120,
                    "pilot": 2,
                    "pilot_reproduced": C.read_json(P.PILOT)["all_reproduced"],
                    "pilot_reloaded": C.read_json(P.PILOT)["all_reloaded"],
                },
            }
        )
    if fits is not None:
        run("merged_counts", lambda: check_counts(fits))
    run("selection_lock", check_selection)
    run("outer_and_tables", check_outer)
    run("s4_and_diagnostic", check_s4)
    if with_file_hashes and P.FILE_HASHES.exists():
        run("file_hashes", check_file_hashes)
    failed = [c for c in checks if not c["ok"]]
    return {
        "when": C.now(),
        "checks": checks,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "all_ok": not failed,
    }


def main():
    j = collect(True)
    if P.ACCEPTANCE.exists():
        acc = C.read_json(P.ACCEPTANCE)
        j["acceptance_matches"] = acc.get("checks") == j["checks"]
        if not j["acceptance_matches"]:
            j["all_ok"] = False
    print(json.dumps(j, ensure_ascii=False, indent=2))
    if not j["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
