"""Stage 4: reuse seed-42 outer predictions and score only the T panel.

The selector is validated first.  Only after the new selection lock is checked
does this module open the old outer folds.  The 2,072-row old folds are filtered
to the 1,965 T IDs; no outer model is retrained or re-inferred.
"""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from itertools import product
from math import lcm

import common as C
import npaths as P
import steel4_base as base
import steel4_scores as old_scores

np = base.np
CN = C.C
G = C.G
T = C.T
PANEL = C.PANEL
OLD_KEY = base.verify_lock()


def traits(m):
    q = C.read_json(P.OLD_PROTOCOL)["routes"][base.index(m)]
    return {
        "candidate": m,
        "band": q["band"],
        "compression": q["compression"],
        "state": m.split("/")[1],
        "lr": base.lr(m),
        "n_params": base.front_n(m),
    }


def cell_counts(rows, shape):
    expected = C.t_ids(shape)
    assert len(rows) == len(expected), (len(rows), len(expected))
    assert [r["id"] for r in rows] == expected, shape
    out = {c: [0, 0] for c in CN}
    for r in rows:
        i = r["id"]
        assert r["shape"] == shape and r["target"] == PANEL[i]["thickness"]
        assert r["target"] in CN and r["prediction"] in CN
        out[r["target"]][0] += int(r["prediction"] == r["target"])
        out[r["target"]][1] += 1
    assert {c: v[1] for c, v in out.items()} == C.t_denom(shape)
    return out


def cell_fractions(cells):
    return {
        (shape, c): Fraction(x, n)
        for shape, d in cells.items()
        for c, (x, n) in d.items()
    }


def shape_scores_from_cells(cells_by_shape):
    """Return {shape: Fraction} and {shape/thickness: Fraction}."""
    cells = {}
    by_shape = {}
    for g in cells_by_shape:
        vals = []
        for c in CN:
            x, n = cells_by_shape[g][c]
            v = Fraction(x, n)
            cells[g + "/" + c] = v
            vals.append(v)
        by_shape[g] = sum(vals, Fraction()) / len(CN)
    return by_shape, cells


def describe_shapes(by_shape, cells, shape_order=G):
    total = sum((by_shape[g] for g in shape_order), Fraction()) / len(shape_order)
    ordered = sorted(cells, key=cells.get)
    bad = ordered[:3]
    return {
        "exact": str(total),
        "score": 100 * float(total),
        "min_cell": bad[0],
        "minimum": 100 * float(cells[bad[0]]),
        "last3": 100 * float(sum((cells[k] for k in bad), Fraction()) / 3),
        "lt30": sum(v < Fraction(3, 10) for v in cells.values()),
    }


def all_wrong_recordings(rows):
    bad = {}
    for r in rows:
        rec = PANEL[r["id"]]["recording"]
        bad.setdefault(rec, []).append(r["prediction"] == r["target"])
    return ";".join(sorted(k for k, v in bad.items() if not any(v)))


def load_old_candidate_refs():
    rows = C.csv_rows(P.OLD_CAND_REFS)
    assert len(rows) == 135
    out = {}
    for r in rows:
        k = (r["g"], r["candidate"])
        assert k not in out
        out[k] = r
    assert len(out) == 135
    return out


def load_outer_predictions():
    refs = load_old_candidate_refs()
    pred = {}
    info = {}
    for m in C.MENU:
        pred[m] = {}
        info[m] = {}
        for g in G:
            j = old_scores.fold_record(m, 42, g, OLD_KEY)
            expected_train = base.f.hash_ids(C.t_train_ids([g]))
            if "train_hash" in j:
                assert j["train_hash"] == expected_train, (m, g)
            if "fold_training_ids_sha256" in j:
                assert j["fold_training_ids_sha256"] == expected_train, (m, g)
            assert j["n_train"] == len(C.t_train_ids([g]))
            assert j["n"] == len(base.ids(g))
            if "test_hash" in j:
                assert j["test_hash"] == base.f.hash_ids(base.ids(g))
            by_id = {r["id"]: r for r in j["predictions"]}
            assert len(by_id) == len(j["predictions"]) == len(base.ids(g))
            rows = []
            for i in C.t_ids(g):
                r = by_id[i]
                assert r["target"] == PANEL[i]["thickness"]
                assert r["prediction"] == CN[np.argmax(r["logits"])]
                rows.append(
                    {
                        "id": i,
                        "shape": g,
                        "target": r["target"],
                        "prediction": r["prediction"],
                    }
                )
            assert len(rows) == len(C.t_ids(g))
            ref = base.path(m, 42, g)
            ref_rel = C.rel(ref)
            ref_sha = C.sha(ref)
            old = refs[(g, m)]
            assert old["ref"] == ref_rel
            assert old["sha256"] == ref_sha
            assert old["n"] == str(len(base.ids(g)))
            assert old["train_hash"] == expected_train
            assert old["test_hash"] == base.f.hash_ids(base.ids(g))
            pred[m][g] = rows
            info[m][g] = {
                "candidate": m,
                "outer_g": g,
                "n_panel": len(base.ids(g)),
                "n_T": len(C.t_ids(g)),
                "ref": ref_rel,
                "sha256": ref_sha,
                "train_hash": expected_train,
                "test_hash": base.f.hash_ids(base.ids(g)),
                "predictions": len(rows),
            }
    assert set(pred) == set(C.MENU) and all(set(pred[m]) == set(G) for m in C.MENU)
    return pred, info


def candidate_tables(pred, info):
    cells = {m: {} for m in C.MENU}
    fold_rows = []
    cell_rows = []
    total_rows = []
    shape_scores = {}
    shape_cells = {}
    for m in C.MENU:
        by_shape = {}
        for g in G:
            cc = cell_counts(pred[m][g], g)
            cells[m][g] = cc
            single, _ = shape_scores_from_cells({g: cc})
            by_shape[g] = single[g]
            # Candidate per-fold outer score is the equal mean of its four cells.
            score = sum((Fraction(cc[c][0], cc[c][1]) for c in CN), Fraction()) / len(CN)
            cell_fold = {
                "candidate": m,
                "outer_g": g,
                "n": len(C.t_ids(g)),
                "exact": str(score),
                "score": 100 * float(score),
                **{
                    c: 100 * float(Fraction(cc[c][0], cc[c][1])) for c in CN
                },
                **{f"n_{c}": cc[c][1] for c in CN},
                **{f"correct_{c}": cc[c][0] for c in CN},
                **traits(m),
                "ref": info[m][g]["ref"],
                "sha256": info[m][g]["sha256"],
                "train_hash": info[m][g]["train_hash"],
                "test_hash": info[m][g]["test_hash"],
            }
            fold_rows.append(cell_fold)
            for c in CN:
                x, n = cc[c]
                rec = Fraction(x, n)
                other = [k for k in CN if k != c]
                main = max(other, key=lambda k: cc[k][0]) if x < n else ""
                cell_rows.append(
                    {
                        "candidate": m,
                        "seed": 42,
                        "shape": g,
                        "target": c,
                        "n": n,
                        "correct": x,
                        "recall": 100 * float(rec),
                        "main_error": main,
                        **{f"to{k}": cc[k][0] for k in CN},
                    }
                )
        shape_scores[m] = by_shape
        shape_cells[m] = {g: cells[m][g] for g in G}
        # 36-cell equal mean.
        vals = [
            Fraction(cells[m][g][c][0], cells[m][g][c][1])
            for g in G
            for c in CN
        ]
        total = sum(vals, Fraction()) / len(vals)
        ordered = sorted(
            ((g, c, Fraction(cells[m][g][c][0], cells[m][g][c][1])) for g in G for c in CN),
            key=lambda z: z[2],
        )
        bad = ordered[:3]
        total_rows.append(
            {
                **traits(m),
                "n": len(T),
                "exact": str(total),
                "score": 100 * float(total),
                "min_cell": bad[0][0] + "/" + bad[0][1],
                "minimum": 100 * float(bad[0][2]),
                "last3": 100 * float(sum((z[2] for z in bad), Fraction()) / 3),
                "lt30": sum(z[2] < Fraction(3, 10) for z in ordered),
                "all_wrong": all_wrong_recordings(
                    [r for g in G for r in pred[m][g]]
                ),
            }
        )
    assert len(fold_rows) == 135 and len(cell_rows) == 540 and len(total_rows) == 15
    return cells, shape_scores, shape_cells, fold_rows, cell_rows, total_rows


def menu_tables(pred, info, cells, shape_scores, selection):
    menu_names = ("joint", "frozen", "learned", "same6")
    menu_pred = {}
    menu_cells = {}
    menu_shape = {}
    menu_outer = []
    menu_cell_rows = []
    menu_conf = []
    menu_rows = []
    menu_totals = {}

    for menu in menu_names:
        menu_pred[menu] = {}
        menu_cells[menu] = {}
        shape_vals = {}
        counts = Counter()
        close = ties = 0
        for g in G:
            sel = selection[g]["choices"][menu]
            m = sel["first"]
            counts[m] += 1
            gap = Fraction(sel["gap"])
            close += int(gap < Fraction(1, 200))
            ties += int(len(sel["ties"]) > 1)
            rows = pred[m][g]
            cc = cell_counts(rows, g)
            menu_pred[menu][g] = rows
            menu_cells[menu][g] = cc
            shape = sum((Fraction(cc[c][0], cc[c][1]) for c in CN), Fraction()) / len(CN)
            shape_vals[g] = shape
            menu_outer.append(
                {
                    "menu": menu,
                    "g": g,
                    "candidate": m,
                    **traits(m),
                    "second": sel["second"],
                    "first_score": 100 * float(Fraction(selection[g]["scores"][m])),
                    "second_score": 100
                    * float(Fraction(selection[g]["scores"][sel["second"]])),
                    "gap_pp": 100 * float(gap),
                    "ties": ",".join(sel["ties"]),
                    "outer": 100 * float(shape),
                    "minimum": 100
                    * float(min(Fraction(cc[c][0], cc[c][1]) for c in CN)),
                    **{
                        c: 100 * float(Fraction(cc[c][0], cc[c][1])) for c in CN
                    },
                    "n_inner": len(T) - len(C.t_ids(g)),
                    "inner_extra": 0,
                    "outer_extra": 0,
                    "n_outer": len(C.t_ids(g)),
                    "ref": info[m][g]["ref"],
                    "train_hash": info[m][g]["train_hash"],
                    "test_hash": info[m][g]["test_hash"],
                }
            )
            for c in CN:
                x, n = cc[c]
                other = [k for k in CN if k != c]
                main = max(other, key=lambda k: cc[k][0]) if x < n else ""
                menu_cell_rows.append(
                    {
                        "menu": menu,
                        "seed": 42,
                        "shape": g,
                        "target": c,
                        "n": n,
                        "correct": x,
                        "recall": 100 * float(Fraction(x, n)),
                        "main_error": main,
                        **{f"to{k}": cc[k][0] for k in CN},
                    }
                )
        menu_shape[menu] = shape_vals
        total = sum(shape_vals.values(), Fraction()) / len(G)
        # Confusion: per-fold true-class rows, average folds equally.
        cm = []
        for c in CN:
            row = []
            for k in CN:
                v = sum(
                    (
                        Fraction(
                            sum(
                                1
                                for r in menu_pred[menu][g]
                                if r["target"] == c and r["prediction"] == k
                            ),
                            menu_cells[menu][g][c][1],
                        )
                        for g in G
                    ),
                    Fraction(),
                ) / len(G)
                row.append(v)
            cm.append(row)
        diag = sum((cm[i][i] for i in range(4)), Fraction()) / 4
        assert diag == total
        menu_conf.extend(
            {
                "candidate": menu,
                "target": c,
                **{k: 100 * float(v) for k, v in zip(CN, row)},
            }
            for c, row in zip(CN, cm)
        )
        ordered = sorted(
            (
                (g, c, Fraction(menu_cells[menu][g][c][0], menu_cells[menu][g][c][1]))
                for g in G
                for c in CN
            ),
            key=lambda z: z[2],
        )
        bad = ordered[:3]
        menu_totals[menu] = {
            "menu": menu,
            "kind": "menu",
            "candidate": "nested",
            "n": len(T),
            "exact": str(total),
            "score": 100 * float(total),
            "min_cell": bad[0][0] + "/" + bad[0][1],
            "minimum": 100 * float(bad[0][2]),
            "last3": 100 * float(sum((z[2] for z in bad), Fraction()) / 3),
            "lt30": sum(z[2] < Fraction(3, 10) for z in ordered),
            "all_wrong": all_wrong_recordings(
                [r for g in G for r in menu_pred[menu][g]]
            ),
            "close": close,
            "ties": ties,
            "selected": json.dumps(dict(sorted(counts.items())), ensure_ascii=False),
        }
        menu_rows.append(menu_totals[menu])
    return (
        menu_pred,
        menu_cells,
        menu_shape,
        menu_outer,
        menu_cell_rows,
        menu_conf,
        menu_rows,
        menu_totals,
    )


def collect_paper_values(menu_totals, shape_scores, selection, old_selection):
    old_totals = {r["menu"]: float(r["score"]) for r in C.csv_rows(P.OLD_INNER / "总表.csv")}
    old_joint = old_totals["joint"]
    old_l8 = old_totals["route_0/learned"]
    old_f8 = old_totals["route_0/frozen"]
    old_frozen = old_totals["frozen"]
    old_same6 = old_totals["same6"]
    new_l8 = menu_totals["fixed_L8"]["score"] if "fixed_L8" in menu_totals else None
    # Candidate totals are the fixed references; they are supplied by caller.
    return {
        "old_plan6": {
            "joint": old_joint,
            "frozen": old_frozen,
            "same6": old_same6,
            "fixed_L8_seed42": old_l8,
            "fixed_F8_seed42": old_f8,
            "joint_minus_L8": old_joint - old_l8,
            "joint_minus_F8": old_joint - old_f8,
            "same6_minus_frozen": old_same6 - old_frozen,
            "notes": "old 2,072-panel nested results from plan6/嵌套/总表.csv",
        },
        "old_selection_on_T_diagnostic": {
            "score": 100 * float(menu_totals["old_selection"]),
            "selection": {
                g: old_selection[g]["choices"]["joint"]["first"] for g in G
            },
        },
    }


def make_units():
    class Units:
        def __init__(self):
            self.names = list(G)
            n = len(self.names)
            self.w = np.array([1] * n)
            self.idx = np.random.default_rng(42).integers(n, size=(20000, n))
            self.sign = np.array(list(product([-1, 1], repeat=n)))
            self.drop = np.array([np.delete(np.arange(n), i) for i in range(n)])

        def calc(self, x, test=False):
            assert len(x) == len(self.w)
            v = np.array(x, float) * self.w

            def score(i):
                return v[i].sum(-1) / self.w[i].sum(-1)

            est = v.sum() / self.w.sum()
            lo, hi = np.quantile(score(self.idx), [0.025, 0.975])
            d = score(self.drop)
            ret = {
                "estimate": float(est),
                "low": float(lo),
                "high": float(hi),
                "omit_min": float(d.min()),
                "omit_max": float(d.max()),
                "influence": self.names[np.argmax(abs(d - est))],
            }
            if test:
                t = [a * int(w) for a, w in zip(x, self.w)]
                scale = lcm(*(q.denominator for q in t))
                ints = np.array([int(q * scale) for q in t], object)
                ret["p"] = float(
                    np.mean(abs(self.sign @ ints) >= abs(sum(ints)))
                )
            return ret

    return Units()


def holm(rows):
    block = sorted(rows, key=lambda r: r["p"])
    high = 0
    for i, r in enumerate(block):
        high = max(high, min(1, (len(block) - i) * r["p"]))
        r["holm"] = high


def s4_tests(menu_shape, fixed_shape):
    units = make_units()
    assert units.names == list(G)
    labels = {
        "joint": "joint",
        "same6": "same6",
        "frozen": "frozen",
        "fixed_L8": "route_0/learned@42",
        "fixed_F8": "route_0/frozen@42",
    }
    tests = [
        ("joint", "fixed_L8"),
        ("joint", "fixed_F8"),
        ("same6", "frozen"),
    ]
    all_shape = dict(menu_shape)
    all_shape.update(fixed_shape)
    rows = []
    for left, right in tests:
        lv = all_shape[left]
        rv = all_shape[right]
        vec = [100 * (lv[g] - rv[g]) for g in G]
        calc = units.calc(vec, test=True)
        rows.append(
            {
                "family": "S4",
                "left": labels[left],
                "right": labels[right],
                "direction": "left-right",
                **calc,
                "wins": sum(x > 0 for x in vec),
                "ties": sum(x == 0 for x in vec),
                "losses": sum(x < 0 for x in vec),
                **{g: float(v) for g, v in zip(G, vec)},
            }
        )
    holm(rows)
    return rows


def main():
    # Selection lock must be independently validated before any outer file is read.
    import choice as chooser

    selection = chooser.validate()
    old_selection = C.read_json(P.OLD_SELECT_LOCK)["results"]
    pred, info = load_outer_predictions()
    cells, cshape, ccells, cfolds, ccellrows, ctotals = candidate_tables(pred, info)
    (
        menu_pred,
        menu_cells,
        menu_shape,
        menu_outer,
        menu_cellrows,
        menu_conf,
        menu_rows,
        menu_totals,
    ) = menu_tables(pred, info, cells, cshape, selection)

    fixed_total = {r["candidate"]: r for r in ctotals}
    fixed_L8 = fixed_total["route_0/learned"]
    fixed_F8 = fixed_total["route_0/frozen"]
    menu_totals["fixed_L8"] = dict(fixed_L8, kind="fixed")
    menu_totals["fixed_F8"] = dict(fixed_F8, kind="fixed")
    menu_rows.extend(
        [
            dict(fixed_L8, menu="fixed_L8", kind="fixed"),
            dict(fixed_F8, menu="fixed_F8", kind="fixed"),
        ]
    )
    for row in menu_outer:
        g = row["g"]
        row["delta_fixed_L8"] = row["outer"] - 100 * float(cshape["route_0/learned"][g])
        row["delta_fixed_F8"] = row["outer"] - 100 * float(cshape["route_0/frozen"][g])

    # Old plan6 selections evaluated on the 1,965 outer T predictions.
    old_sel_shape = {}
    old_sel_total_rows = []
    old_sel_count = Counter()
    for g in G:
        m = old_selection[g]["choices"]["joint"]["first"]
        old_sel_count[m] += 1
        cc = cell_counts(pred[m][g], g)
        old_sel_shape[g] = (
            sum((Fraction(cc[c][0], cc[c][1]) for c in CN), Fraction()) / len(CN)
        )
    old_sel_total = sum(old_sel_shape.values(), Fraction()) / len(G)
    menu_totals["old_selection"] = {"score": 100 * float(old_sel_total)}
    old_sel_total_rows = [
        {
            "diagnostic": "old_plan6_joint_selections_evaluated_on_T",
            "score": 100 * float(old_sel_total),
            "exact": str(old_sel_total),
            "selected": json.dumps(dict(sorted(old_sel_count.items())), ensure_ascii=False),
        }
    ]

    # Frequency tables.
    protocol = C.read_json(P.PROTOCOL_LOCK)
    freq_rows = []
    struct_rows = []
    for menu in ("joint", "frozen", "learned", "same6"):
        counts = Counter()
        for g in G:
            counts[selection[g]["choices"][menu]["first"]] += 1
        for m in protocol["menus"][menu]:
            freq_rows.append({**traits(m), "menu": menu, "n": counts[m]})
        structures = sorted(
            {(traits(m)["band"], traits(m)["compression"]) for m in protocol["menus"][menu]}
        )
        per_struct = Counter()
        for g in G:
            m = selection[g]["choices"][menu]["first"]
            per_struct[(traits(m)["band"], traits(m)["compression"])] += 1
        top = max(per_struct.values())
        tied = sum(n == top for n in per_struct.values()) > 1
        for band, comp in structures:
            n = per_struct[(band, comp)]
            struct_rows.append(
                {
                    "menu": menu,
                    "band": band,
                    "compression": comp,
                    "n": n,
                    "is_top": n == top,
                    "tied_top": n == top and tied,
                }
            )

    # Per-shape paired differences.
    pair_rows = []
    for g in G:
        row = {
            "g": g,
            "joint": 100 * float(menu_shape["joint"][g]),
            "frozen": 100 * float(menu_shape["frozen"][g]),
            "learned": 100 * float(menu_shape["learned"][g]),
            "same6": 100 * float(menu_shape["same6"][g]),
            "fixed_L8": 100 * float(cshape["route_0/learned"][g]),
            "fixed_F8": 100 * float(cshape["route_0/frozen"][g]),
        }
        row.update(
            {
                "joint_minus_fixed_L8": 100
                * float(menu_shape["joint"][g] - cshape["route_0/learned"][g]),
                "joint_minus_fixed_F8": 100
                * float(menu_shape["joint"][g] - cshape["route_0/frozen"][g]),
                "same6_minus_frozen": 100
                * float(menu_shape["same6"][g] - menu_shape["frozen"][g]),
                "joint_minus_frozen": 100
                * float(menu_shape["joint"][g] - menu_shape["frozen"][g]),
                "learned_minus_same6": 100
                * float(menu_shape["learned"][g] - menu_shape["same6"][g]),
                "learned_minus_frozen": 100
                * float(menu_shape["learned"][g] - menu_shape["frozen"][g]),
                "frozen_minus_fixed_F8": 100
                * float(menu_shape["frozen"][g] - cshape["route_0/frozen"][g]),
                "learned_minus_fixed_L8": 100
                * float(menu_shape["learned"][g] - cshape["route_0/learned"][g]),
            }
        )
        pair_rows.append(row)

    # Export per-sample outer rows: 15 candidates and 4 menus, each 1,965 unique IDs.
    candidate_rows = []
    for m in C.MENU:
        for g in G:
            for r in pred[m][g]:
                candidate_rows.append(
                    {
                        "kind": "candidate",
                        "name": m,
                        "candidate": m,
                        "outer_g": g,
                        "id": r["id"],
                        "shape": r["shape"],
                        "target": r["target"],
                        "prediction": r["prediction"],
                        "correct": int(r["prediction"] == r["target"]),
                        "ref": info[m][g]["ref"],
                    }
                )
    outer_rows = []
    for menu in ("joint", "frozen", "learned", "same6"):
        for g in G:
            m = selection[g]["choices"][menu]["first"]
            for r in pred[m][g]:
                outer_rows.append(
                    {
                        "kind": "menu",
                        "name": menu,
                        "candidate": m,
                        "outer_g": g,
                        "id": r["id"],
                        "shape": r["shape"],
                        "target": r["target"],
                        "prediction": r["prediction"],
                        "correct": int(r["prediction"] == r["target"]),
                        "ref": info[m][g]["ref"],
                    }
                )

    # Independent reconstruction from the per-sample menu rows.
    for menu in ("joint", "frozen", "learned", "same6"):
        rows_m = [r for r in outer_rows if r["name"] == menu]
        assert len(rows_m) == len(T) == 1965
        assert len({r["id"] for r in rows_m}) == 1965
        assert set(r["id"] for r in rows_m) == set(T)
        cells_m = {}
        for g in G:
            part = {r["id"]: r for r in rows_m if r["shape"] == g}
            assert len(part) == len(C.t_ids(g))
            cc = {c: [0, 0] for c in CN}
            for i in C.t_ids(g):
                r = part[i]
                cc[r["target"]][0] += int(r["prediction"] == r["target"])
                cc[r["target"]][1] += 1
            cells_m[g] = cc
        vals = [
            Fraction(cells_m[g][c][0], cells_m[g][c][1])
            for g in G
            for c in CN
        ]
        total = sum(vals, Fraction()) / len(vals)
        assert total == Fraction(menu_totals[menu]["exact"])

    # Candidate-level counts: every candidate must cover all T IDs exactly once.
    for m in C.MENU:
        rows_m = [r for r in candidate_rows if r["candidate"] == m]
        assert len(rows_m) == 1965 and len({r["id"] for r in rows_m}) == 1965
        assert set(r["id"] for r in rows_m) == set(T)

    # S4 paired tests, with the original seven-batch Units construction.
    fixed_shape = {
        "fixed_L8": cshape["route_0/learned"],
        "fixed_F8": cshape["route_0/frozen"],
    }
    s4 = s4_tests(menu_shape, fixed_shape)
    assert len(s4) == 3

    old_totals = {r["menu"]: float(r["score"]) for r in C.csv_rows(P.OLD_INNER / "总表.csv")}
    new_vals = {
        "joint": menu_totals["joint"]["score"],
        "frozen": menu_totals["frozen"]["score"],
        "learned": menu_totals["learned"]["score"],
        "same6": menu_totals["same6"]["score"],
        "fixed_L8_seed42": fixed_L8["score"],
        "fixed_F8_seed42": fixed_F8["score"],
        "nested_old_selection_on_T": 100 * float(old_sel_total),
        "joint_minus_fixed_L8": menu_totals["joint"]["score"] - fixed_L8["score"],
        "joint_minus_fixed_F8": menu_totals["joint"]["score"] - fixed_F8["score"],
        "same6_minus_frozen": menu_totals["same6"]["score"] - menu_totals["frozen"]["score"],
    }
    paper = {
        "old_plan6_2072": {
            "joint": old_totals["joint"],
            "frozen": old_totals["frozen"],
            "learned": old_totals["learned"],
            "same6": old_totals["same6"],
            "fixed_L8_seed42": old_totals["route_0/learned"],
            "fixed_F8_seed42": old_totals["route_0/frozen"],
            "joint_minus_L8": old_totals["joint"] - old_totals["route_0/learned"],
            "joint_minus_F8": old_totals["joint"] - old_totals["route_0/frozen"],
            "same6_minus_frozen": old_totals["same6"] - old_totals["frozen"],
        },
        "new_T_1965": new_vals,
        "expected_checks": {
            "fixed_L8_approx": 90.81,
            "fixed_F8_approx": 85.85,
            "old_selection_on_T_approx": 88.62,
        },
        "s4_tests": s4,
    }

    C.table(P.CANDIDATE_TOTAL, ctotals)
    C.table(P.CANDIDATE_CELLS, ccellrows)
    C.table(P.CANDIDATE_ROWS, candidate_rows)
    C.table(P.CANDIDATE_FOLDS, cfolds)
    C.table(P.OUTER, menu_outer)
    C.table(P.CELLS, menu_cellrows)
    C.table(P.CONFUSION, menu_conf)
    C.table(P.TOTALS, menu_rows)
    C.table(P.FREQ, freq_rows)
    C.table(P.STRUCT_FREQ, struct_rows)
    C.table(P.PAIRS, pair_rows)
    C.table(P.S4, s4)
    C.table(P.OUTER_ROWS, outer_rows)
    C.write_json(P.PAPER_COMPARE_JSON, paper)
    C.write_json(
        P.AUD / "旧选择换外测.json",
        {
            "when": C.now(),
            "diagnostic": "old plan6 joint selections evaluated on T-only outer predictions",
            "score": 100 * float(old_sel_total),
            "exact": str(old_sel_total),
            "selected": dict(sorted(old_sel_count.items())),
            "per_shape": {g: 100 * float(old_sel_shape[g]) for g in G},
        },
    )
    C.write_json(
        P.AUD / "外层验收.json",
        {
            "when": C.now(),
            "selection_lock": C.sha(P.SELECT_LOCK),
            "protocol_lock": C.sha(P.PROTOCOL_LOCK),
            "old_counts": C.sha(P.OLD_COUNTS),
            "candidate_ids": {m: len({r["id"] for r in candidate_rows if r["candidate"] == m}) for m in C.MENU},
            "menu_ids": {m: len({r["id"] for r in outer_rows if r["name"] == m}) for m in ("joint", "frozen", "learned", "same6")},
            "candidate_rows": len(candidate_rows),
            "outer_rows": len(outer_rows),
        },
    )
    print("scored", {k: round(v["score"], 4) for k, v in menu_totals.items() if k != "old_selection"}, flush=True)
    print("fixed", round(fixed_L8["score"], 4), round(fixed_F8["score"], 4), flush=True)
    print("old selection on T", round(100 * float(old_sel_total), 4), flush=True)
    for r in s4:
        print("S4", r["left"], "-", r["right"], round(r["estimate"], 3), round(r["low"], 3), round(r["high"], 3), r["p"], r["holm"], flush=True)


if __name__ == "__main__":
    main()
