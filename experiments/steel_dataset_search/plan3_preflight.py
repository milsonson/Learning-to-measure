"""Read-only checks for the third steel panel plan. No training or cache access."""

from collections import Counter
import math
from statistics import median

import execute as ex


# Keys denote plate groups, never acquisition devices. Keep panel order.
POOLS = {
    "old": "s go bo ho",
    "new": "s gn bn hn",
    "replace_b": "s go bn ho",
    "replace_bc": "s go bn hn",
    "mix_c": "s go bn ho hn",
    "mix_abc": "s go gn bo bn ho hn",
    "shared_only": "s",
    "mix_no_old": "s bn hn",
    "mix_no_h": "s go bn",
    "old_plus_h": "s go bo ho hn",
    "mix_plus_b": "s go bo bn ho hn",
    "mix_plus_g": "s go gn bn ho hn",
}


def group(row):
    if row["cohort"] == "shared":
        return "s"
    cell = (row["shape"], row["thickness"])
    code = {("110x70", "0.8"): "g", ("110x70", "1.0"): "b", ("150x100", "1.0"): "h"}[cell]
    return code + {"old_only": "o", "new_only": "n"}[row["cohort"]]


def pool_ids(panel):
    return {name: [sid for sid, row in panel.items() if group(row) in codes.split()]
            for name, codes in POOLS.items()}


def read_predictions(name, snapshot, fingerprint, panel, shapes):
    predictions, fronts = {}, []
    for seed in ex.SEEDS:
        for shape in shapes:
            path = ex.HERE / f"results_{name}" / ex.ARM / "route_0" / f"seed_{seed}" / shape / "result.json"
            fit = ex.read_json(path)
            assert (fit["fixed_panel"], fit["training_fingerprint"], fit["seed"], fit["fold"]) == (
                fingerprint, snapshot["fingerprint"], seed, shape), path
            assert (fit["frontend_mode"], fit["frontend_lr"], fit["epochs"], fit["model"]) == (
                "learned", .001, 40, "route_0"), path
            assert fit["steel_band_plan"] == ex.PLAN_JSON and fit["common_window_ms"] == [0, 148.02721088435374], path
            assert fit["n_train"] == sum(panel[r[0]]["shape"] != shape for r in snapshot["rows"]), path
            fronts.append(fit["frontend_learned"])
            n_ok = 0
            for p in fit["predictions"]:
                sid = p["id"]
                assert (seed, sid) not in predictions and p["prediction"] in ex.CLASSES, path
                assert (shape, p["target"]) == (panel[sid]["shape"], panel[sid]["thickness"]), path
                predictions[seed, sid] = p["prediction"]
                n_ok += p["target"] == p["prediction"]
            assert (n_ok, len(fit["predictions"])) == (fit["n_correct"], fit["n"]), path
    assert len(predictions) == len(panel) * len(ex.SEEDS)
    return predictions, fronts


def main():
    manifest = ex.read_json(ex.HERE / "评测清单.json")
    panel = {r["sample_id"]: r for r in manifest["rows"]}
    archived = ex.read_json(ex.HERE / "训练候选设备清单.json")["candidates"]
    shapes = sorted({r["shape"] for r in panel.values()})
    assert len(panel) == len(manifest["rows"]) == 2072 and len(shapes) == 9
    assert Counter(map(group, panel.values())) == dict(s=1742, go=53, gn=55, bo=52, bn=67, ho=49, hn=54)
    pools = pool_ids(panel)
    folds = {}
    pred = {}
    print("route_0 · 4n/p050 · 学习前端峰值 lr 1e-3 · 150 ms 共同窗 · 40 轮 · 42/7/123")
    print("训练池 片数 录音数 拆分末批的板形")
    for name, ids in pools.items():
        folds[name] = {s: [k for k in ids if panel[k]["shape"] != s] for s in shapes}
        tail = [s for s, train in folds[name].items() if len(train) % 32 == 1]
        print(name, len(ids), len({panel[s]["recording"] for s in ids}), tail)
        if name in archived:
            assert ids == [r[0] for r in archived[name]["rows"]], name
            pred[name], fronts = read_predictions(name, archived[name], manifest["fingerprint"], panel, shapes)
            if name == "mix_c":
                mix_fronts = fronts
    for shape, names in (("110x70", ["mix_c", "mix_plus_b", "mix_plus_g", "mix_abc", "old_plus_h"]),
                         ("110x70", ["old", "replace_b"]),
                         ("150x100", ["mix_c", "replace_b", "replace_bc", "mix_no_h"])):
        reference = names[0]
        for name in names[1:]:
            assert folds[name][shape] == folds[reference][shape]
            if name in pred:
                assert all(pred[name][k] == v for k, v in pred[reference].items() if panel[k[1]]["shape"] == shape)
        print("训练序列相同，已归档者预测一致", shape, len(folds[reference][shape]), *names)

    def score(name, ids):
        n = sum(pred[name][s, i] == panel[i]["thickness"] for i in ids for s in ex.SEEDS)
        total = len(ids) * len(ex.SEEDS)
        return f"{n}/{total} ({100*n/total:.2f}%)"

    print("范围 old mix_c")
    for name, ids in [("panel", list(panel)), ("old", pools["old"]), ("new", pools["new"])] + [
            (v, [sid for sid, row in panel.items() if v in (row["cohort"], row["shape"], row["thickness"])])
            for v in ("shared", "old_only", "new_only", "110x70", "150x100", *ex.CLASSES)]:
        print(name, score("old", ids), score("mix_c", ids))
    errors = Counter((panel[i]["shape"], panel[i]["thickness"]) for (_, i), label in pred["mix_c"].items()
                     if label != panel[i]["thickness"])
    for cell, n in errors.most_common(5):
        ids = [i for i, row in panel.items() if (row["shape"], row["thickness"]) == cell]
        print(cell, score("mix_c", ids), "错", n, Counter(pred["mix_c"][s, i] for i in ids for s in ex.SEEDS))
    print("mix_c 中心中位数 Hz", [round(median(col), 1) for col in zip(*(f["centre_hz"] for f in mix_fronts))])
    for thickness in ex.CLASSES:
        fc = ex.run.coincidence_hz(float(thickness) / 1000)
        cover = sum(any(abs(math.log2(fc / c)) <= w / 2 for c, w in zip(f["centre_hz"], f["width_oct"]))
                    for f in mix_fronts)
        print(thickness, round(fc, 1), "Hz 半高宽覆盖", cover, "/", len(mix_fronts))


if __name__ == "__main__":
    main()
