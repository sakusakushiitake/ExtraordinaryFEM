"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Matched cold-start comparisons for numerical quality controls.

Capture pre-change results in an empty directory with the ac04339 core and
Python package on PYTHONPATH. Both sides use the same cases and thread counts:
    python validation/bench_phase1_3b.py snapshot build/pre3b
    python validation/bench_phase1_3b.py suite build/pre3b validation/phase1_3b_results.json
No continuation, grid-convergence studies or design searches enter these times.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from validation.bench_phase1 import CASES, compare, profile
from validation.bench_phase1_2a import field_data, same_solution
from validation.bench_phase1_2b import GHZ

CASES = {k: CASES[k] for k in ("B0","B1","B2","S2")} | {
    "GHz": GHZ, "Wave": ("swp_915_ring", dict(size=.0032, wave_refinements=1, max_nodes=32000))}
STAGE_KEYS = """energy_local_residual energy_update_max energy_inner_limit_hits
    transport_relaxed_iters transport_rel_tol_max transport_final_rel_tol
    transport_rel_tol_at_exit transport_exact_at_exit energy_exact_at_exit
    rf_exact_at_exit bias_field_exact post_finish_check_failed""".split()


def worker(case, variant, path):
    from extraordinaryfem.local_rates import build_local
    name, options = CASES[case]
    snapshot = variant == "snapshot"
    if variant in ("strict","relaxed"):
        options = dict(options, transport_adaptive=variant=="relaxed")
    if variant == "no_fmg":
        options = dict(options, fmg=False)
    details, stages = {}, []

    def stage(result):
        stages.append({k:result.stats.get(k,0) for k in STAGE_KEYS})

    def inspect(result):
        if not result.convergence["converged"] or result.convergence["extinct"]:
            raise RuntimeError(f"{case} {variant}: {result.convergence}, {result.warnings}")
        details.update(field_data(result,path,snapshot))
        details.update(wave_levels=result.stats.get("wave_levels"),wave_nodes=result.stats.get("wave_nodes"))
        if not snapshot:
            details.update(assessment=result.assessment, backend=result.metadata["backend"],
                           execution_profile=result.metadata["execution_profile"], quality=stages)

    sample = profile(name,options,inspect_result=inspect,inspect_stage=stage)
    info = build_local.cache_info()
    if info.hits or info.misses != 1 or sample["metrics"]["rate_calls"] != 1:
        raise RuntimeError("Expected one cold coefficient table per solve")
    return sample | details | dict(threads=int(os.environ["OMP_NUM_THREADS"]),cache_hits=info.hits,
                                   cache_misses=info.misses)


def measure(case, variant, t, path):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(t),
               OMP_DYNAMIC="FALSE", PYTHONHASHSEED="0", PYTHONUTF8="1")
    cmd = [sys.executable,"-B",__file__,"worker",case,variant,str(path)]
    proc = subprocess.run(cmd,env=env,stdout=subprocess.PIPE,check=True)
    return json.loads(proc.stdout) | dict(exit_code=proc.returncode)


def run(folder, output):
    if output is None:
        folder.mkdir()
    elif output.exists():
        raise FileExistsError(output)
    report = dict(reference_commit="ac04339", protocol="single cold solve per process and condition",
                  OPENBLAS_NUM_THREADS=1, OMP_DYNAMIC=False, PYTHONHASHSEED=0,
                  cases=CASES, spatial_limit=.005, runs={})
    for case in CASES:
        group = report["runs"][case] = {}
        for t in (6,1):
            path = folder/f"{case}_{t}.npz"
            ref = path.with_suffix(".json")
            if output is None:
                data = measure(case,"snapshot",t,path)
                ref.write_text(json.dumps(data,allow_nan=False),encoding="utf8")
                continue
            before = json.loads(ref.read_bytes())
            if before["threads"] != t or before["exit_code"] != 0:
                raise RuntimeError("Wrong reference conditions")
            group[f"before/{t}"] = before
            variants = ["default","relaxed" if case=="S2" else "strict"]
            if case=="Wave":
                variants.append("no_fmg")
            for variant in variants:
                sample = group[f"{variant}/{t}"] = measure(case,variant,t,path)
                m = sample["metrics"]
                sample["speedup"] = before["metrics"]["total_seconds"]/m["total_seconds"]
                sample["rss_ratio"] = m["peak_rss_MiB"]/before["metrics"]["peak_rss_MiB"]
                gate = sample["gate"] = compare(sample,before)
                checks = gate["checks"]
                checks["spatial"] = max(sample["relative_l2"].values()) < .005
                checks["certified"] = all(
                    s["energy_local_residual"] < 2e-6 and s["transport_exact_at_exit"] == 1 and
                    s["transport_final_rel_tol"] == s["transport_rel_tol_at_exit"] == 1e-19 and
                    s["post_finish_check_failed"] == 0 for s in sample["quality"])
                if t==1:
                    six = group[variant+"/6"]
                    checks["deterministic"] = (same_solution(sample,six) and sample["quality"]==six["quality"]
                                               and sample["assessment"]==six["assessment"])
                gate["passed"] = all(checks.values())
                print(case,variant,t,sample["iterations"],m["total_seconds"],m["peak_rss_MiB"],
                      sample["quality"][-1]["energy_local_residual"],sample["exit_code"],
                      [k for k,v in checks.items() if not v],flush=True)
                output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
                if not gate["passed"]:
                    raise RuntimeError("Quality gate failed")
        if output and not same_solution(group["before/1"],group["before/6"]):
            raise RuntimeError("Inconsistent reference")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("snapshot","suite","worker"))
    parser.add_argument("args",nargs="+")
    a=parser.parse_args()
    if a.action=="worker":
        print(json.dumps(worker(*a.args),allow_nan=False))
    else:
        run(Path(a.args[0]),None if a.action=="snapshot" else Path(a.args[1]))
