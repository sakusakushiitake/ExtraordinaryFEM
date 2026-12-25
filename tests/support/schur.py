"""Opt-in Schur/AMG charge solver samples in fresh processes.

Extracted from the retired ``validation/bench_phase1_3a.py`` coordinator.
Worker: ``python -m tests.support.schur worker CASE VARIANT NPZ``.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.support.phase1 import ROOT, compare, profile, same_solution
from validation.helpers import CASES, GHZ, field_data

__all__ = ["child", "compare", "same_solution", "sample"]

SIZES = dict(B3=.00078, B3plus=.00072)
CASES = dict(CASES, GHz=GHZ, **{k: ("swp_915_ring", dict(size=s, max_nodes=145000))
                               for k, s in SIZES.items()})
VARIANTS = {
    "amd": dict(ordering="amd", parallel_front=False),
    "nd": dict(ordering="nd", parallel_front=True),
    "auto": dict(ordering="auto", parallel_front=True),
    "schur": dict(ordering="nd", parallel_front=True, charge_solver="schur_amg"),
}
STRUCTURE = ("n", "nd", "nonzeros", "factor_entries", "rank1_updates", "largest_front",
             "frontal", "arena", "arena_fallback", "front_workers", "front_jobs", "parallel_bytes")
TIMES = ("seconds_flow", "seconds_stokes", "seconds_stokes_factor", "seconds_wave_factor",
         "seconds_charge_substitution", "seconds_schur", "seconds_schur_setup")
COUNTS = ("schur_setups", "schur_attempts", "schur_iterations", "schur_reuses",
          "schur_accepted", "schur_fallbacks", "schur_setup_errors")
MAXIMA = ("schur_amg_bytes", "schur_local_bytes", "schur_basis_bytes",
          "schur_operator_complexity", "schur_grid_complexity", "schur_true_max")


def sample(case, variant, path):
    from extraordinaryfem.local_rates import build_local
    name, options = CASES[case]
    stages, fields = [], {}

    def stage(r):
        s = r.stats
        rec = {k: s.get(k, 0.) for k in TIMES + COUNTS + MAXIMA}
        for kind in ("gas", "stokes", "wave"):
            rec[kind] = {k: s.get(kind+"_"+k, 0) for k in STRUCTURE}
        rec.update(nodes=len(r.mesh.points), size=r.model.mesh.size, gas_real_workers=s["gas_real_workers"],
                   iterations=s["iterations"], split_solve=bool(r.model.parameters.charge_stage_reuse
                   and s["gas_n"] >= 4096), schur_levels=s.get("schur_levels", 0),
                   traces={k: v.tolist() for k, v in r.series.items() if k.startswith("schur_")})
        stages.append(rec)

    def inspect(r):
        if not r.convergence["converged"] or r.convergence["extinct"]:
            raise RuntimeError(f"Unconverged {case} {variant}: {r.convergence}")
        fields.update(field_data(r, path, variant == "amd"))
    result = profile(name, options | VARIANTS[variant], inspect_result=inspect, inspect_stage=stage)
    m = result["metrics"]
    cache = build_local.cache_info()
    if (cache.hits, cache.misses) != (0, 1) or m["rate_calls"] != 1:
        raise RuntimeError("Not a cold process")
    for key in TIMES + COUNTS:
        m[key] = sum(r[key] for r in stages)
    for key in MAXIMA:
        m[key] = max(r[key] for r in stages)
    return result | fields | dict(stages=stages, threads=int(os.environ["OMP_NUM_THREADS"]),
                                  cache_hits=cache.hits, cache_misses=cache.misses)


def child(case, variant, threads, path):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", PYTHONHASHSEED="0", PYTHONUTF8="1")
    cmd = [sys.executable, "-m", "tests.support.schur", "worker", case, variant, str(path)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, check=True)
    return json.loads(proc.stdout) | dict(exit_code=proc.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["worker"])
    parser.add_argument("case", choices=CASES)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("path", type=Path)
    a = parser.parse_args()
    print(json.dumps(sample(a.case, a.variant, a.path), allow_nan=False))
