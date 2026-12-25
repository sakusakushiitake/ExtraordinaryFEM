"""Cold coefficient-table equivalence (fast vs reference), in fresh processes.

Extracted from the retired ``validation/bench_phase1_2b.py`` coordinator.

``python -m tests.support.rates rates [full]`` prints the combined check;
``python -m tests.support.rates table NPZ GRID KIND`` builds one table.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def child(threads, *args, seed=0):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", PYTHONHASHSEED=str(seed), PYTHONUTF8="1")
    cmd = [sys.executable, "-m", "tests.support.rates", *map(str, args)]
    proc = subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=subprocess.PIPE)
    return json.loads(proc.stdout) | dict(exit_code=proc.returncode)


def rates_worker(path, fast, full):
    import numpy as np
    from extraordinaryfem import Project, chemistry
    from extraordinaryfem.local_rates import build_local
    p = Project.from_template("swp_915_ring").set_parameters(fast_rates=fast)
    if full:
        p.set_parameters(coulomb="ee_ei")
    elif full is False:
        p.set_parameters(coulomb="ee_ei", rate_tg_grid=[300.], rate_fraction_grid=[.1],
                         rate_dissociation_grid=[0.])
    start = perf_counter()
    table, u, f = chemistry.for_model(p.model)
    elapsed = perf_counter() - start
    cache = build_local.cache_info()
    if (cache.hits, cache.misses) != (0, 1):
        raise RuntimeError("Expected exactly one cold coefficient table")
    arrays = dict(table, energy_axis=u, distributions=f)
    hashes = {k: sha256(np.asarray(v, dtype="<f8").tobytes()).hexdigest() for k, v in arrays.items()}
    max_error = 0.
    if fast:
        with np.load(path, allow_pickle=False) as ref:
            if set(ref.files) != set(arrays):
                raise RuntimeError("Different coefficient channels")
            for k, value in arrays.items():
                a, b = np.asarray(value), ref[k]
                if a.shape != b.shape or not np.isfinite(a).all():
                    raise RuntimeError("Invalid table: "+k)
                rel = np.max(np.abs(a-b)/np.maximum(np.abs(b), np.finfo(float).tiny))
                max_error = max(max_error, float(rel))
    else:
        np.savez(path, **arrays)
    return dict(seconds=elapsed, hashes=hashes, rows=len(f), max_relative=max_error)


def rate_checks(full):
    threads = int(os.environ["OMP_NUM_THREADS"])
    seed = int(os.environ["PYTHONHASHSEED"])
    result = {}
    with TemporaryDirectory() as tmp:
        for grid in ("standard", "full" if full else "subset"):
            path = Path(tmp)/"rates.npz"
            ref = child(threads, "table", path, grid, "reference", seed=seed)
            fast = child(threads, "table", path, grid, "fast", seed=seed)
            result[grid] = dict(fast=fast, reference=ref, identical=ref["hashes"] == fast["hashes"])
    return dict(tables=result, hashes={k: v["fast"]["hashes"] for k, v in result.items()},
                max_relative=max(v["fast"]["max_relative"] for v in result.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("rates", "table"))
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    if a.action == "rates":
        print(json.dumps(rate_checks("full" in a.args), allow_nan=False))
    else:
        path, grid, kind = a.args
        print(json.dumps(rates_worker(path, kind == "fast", dict(standard=None, subset=False, full=True)[grid]),
                         allow_nan=False))
