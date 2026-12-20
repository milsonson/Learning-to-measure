"""Stage 2a: run and verify the two pre-registered pilot fits."""
from __future__ import annotations

import argparse
from time import perf_counter

import common as C
import npaths as P
import preflight as pre
import fit as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    pre.verify_existing_protocol()
    tasks = [t for t in F.rows() if t["pilot"] == 1]
    assert len(tasks) == 2
    a = C.session()
    C.write_env(a)
    start = perf_counter()
    if args.force:
        for t in tasks:
            p = C.fit_ref(t["candidate"], t["outer_g"], t["validation_shape"])
            if p.exists():
                p.unlink()
    F.run_tasks(tasks, a, strict=True)
    results = []
    for t in tasks:
        j = F.validate_result(
            C.fit_ref(t["candidate"], t["outer_g"], t["validation_shape"]), t
        )
        results.append(
            {
                "candidate": t["candidate"],
                "outer_g": t["outer_g"],
                "validation_shape": t["validation_shape"],
                "seconds": j["seconds"],
                "train_seconds": j.get("train_seconds", j["seconds"]),
                "n_train": j["n_train"],
                "n_validation": j["n_validation"],
                "reproduction_ok": j["reproduction"]["ok"],
                "reload_ok": j["reload"]["ok"],
                "gpu_memory_allocated": j["gpu_memory_allocated"],
                "gpu_max_memory_allocated": j["gpu_max_memory_allocated"],
                "gpu_memory_reserved": j["gpu_memory_reserved"],
                "old_fit": j["old_fit"],
                "old_fit_sha256": j["old_fit_sha256"],
                "source": j["source"],
            }
        )
    elapsed = perf_counter() - start
    mean_seconds = sum(r["seconds"] for r in results) / len(results)
    summary = {
        "when": C.now(),
        "protocol_lock": C.sha(P.PROTOCOL_LOCK),
        "tasks": results,
        "all_reproduced": all(r["reproduction_ok"] for r in results),
        "all_reloaded": all(r["reload_ok"] for r in results),
        "elapsed_seconds": elapsed,
        "observed_mean_seconds_per_fit": mean_seconds,
        "observed_total_seconds_for_120": mean_seconds * 120,
        "note": "The two pilot tasks are counted in the 120. The estimate assumes the observed per-fit mean; concurrency is chosen from measured GPU memory.",
    }
    C.write_json(P.PILOT, summary)
    print(
        "PILOT",
        "repro",
        summary["all_reproduced"],
        "reload",
        summary["all_reloaded"],
        "elapsed",
        round(elapsed, 2),
        "mean_fit",
        round(mean_seconds, 2),
        "estimated_120_seconds",
        round(mean_seconds * 120, 2),
        C.now(),
        flush=True,
    )


if __name__ == "__main__":
    main()
