"""Historical archive script tied to commit 354cb16~1.

Phase 1-3A: one fresh child process per combination, no B4 jobs.

Run with python -m validation.bench_phase1_3a suite OUTPUT.
The optional --original file is the unmodified c3870a8 B3 capture. On that
revision, with OMP_NUM_THREADS=6, OPENBLAS_NUM_THREADS=1, OMP_DYNAMIC=FALSE
and PYTHONHASHSEED=0, call validation.bench_phase1.profile("swp_915_ring",
dict(size=.00078,max_nodes=145000), inspect_result=...) and merge its result
with validation.bench_phase1_2a.field_data(result, None, True). The archived
capture is embedded in original_b3. --extend may append the short auto runs
to an existing comparison, without modifying the input file.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation._historical import require_historical_inputs
from validation.bench_phase1_2b import (BASELINE, PREVIOUS, PHASE_A, CASES, GHZ, ROOT,
                                      field_data, compare, profile, same_solution)

PHASE_B = BASELINE.with_name("phase1_2b_results.json")
SIZES = dict(B3=.00078, B3plus=.00072)
CASES = dict(CASES, GHz=GHZ, **{k: ("swp_915_ring", dict(size=s, max_nodes=145000))
                               for k,s in SIZES.items()})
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
        rec = {k:s.get(k, 0.) for k in TIMES + COUNTS + MAXIMA}
        for kind in ("gas", "stokes", "wave"):
            rec[kind] = {k:s.get(kind+"_"+k, 0) for k in STRUCTURE}
        rec.update(nodes=len(r.mesh.points), size=r.model.mesh.size, gas_real_workers=s["gas_real_workers"],
                   iterations=s["iterations"], split_solve=bool(r.model.parameters.charge_stage_reuse
                   and s["gas_n"] >= 4096), schur_levels=s.get("schur_levels", 0),
                   traces={k:v.tolist() for k,v in r.series.items() if k.startswith("schur_")})
        stages.append(rec)

    def inspect(r):
        if not r.convergence["converged"] or r.convergence["extinct"]:
            raise RuntimeError(f"Unconverged {case} {variant}: {r.convergence}")
        fields.update(field_data(r, path, variant=="amd"))
    result = profile(name, options | VARIANTS[variant], inspect_result=inspect, inspect_stage=stage)
    m = result["metrics"]
    cache = build_local.cache_info()
    if (cache.hits,cache.misses) != (0,1) or m["rate_calls"] != 1:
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
    cmd = [sys.executable, "-m", "validation.bench_phase1_3a", "worker", case, variant, str(path)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, check=True)
    return json.loads(proc.stdout) | dict(exit_code=proc.returncode)


def suite(output, original, extend=None):
    files = (BASELINE,PREVIOUS,PHASE_A,PHASE_B)
    require_historical_inputs(Path(__file__).name, files)
    if output.exists():
        raise FileExistsError(output)
    base, prev, a, b = [json.loads(p.read_bytes())["runs"] for p in files]
    report = dict(sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  variants=VARIANTS, sizes=SIZES, runs={}, OPENBLAS_NUM_THREADS=1, OMP_DYNAMIC=False,
                  PYTHONHASHSEED=0, l2_limit=.005, reference="fresh AMD 6T",
                  timings="Wall seconds, including FMG; within RF/neutral batches worker seconds. "
                          "Stokes includes symbolic work. Flow includes Stokes. Schur includes AMG setup.",
                  diagnostics="Schur component L1 residuals relative to initial maximum scaled block L1. "
                              "AMGCL complexities rounded to two decimals. Arena in scalar entries.")
    if original:
        report["original_b3"] = json.loads(original.read_bytes())
    if extend:
        saved = json.loads(extend.read_bytes())
        if saved["sha256"] != report["sha256"] or saved["variants"] != VARIANTS:
            raise ValueError("Reference or options mismatch")
        report = saved
    with TemporaryDirectory() as temp:
        for case in ("B1","B2","B3","B0","S2","GHz","B3plus"):
            if extend and case not in ("B0","S2","GHz"):
                continue
            group = report["runs"].setdefault(case,{})
            path = Path(temp)/(case+".npz")
            jobs = [("amd",6),("nd",6),("nd",1)]
            if case in ("B1","B2","B3","B3plus"):
                jobs += [("schur",6)]
            if case in ("B1","B2","B3"):
                jobs += [("schur",1),("auto",6),("auto",1)]
            if case in ("B0","S2","GHz"):
                jobs += [("auto",6),("auto",1)]
            for variant, threads in jobs:
                if extend and variant not in ("amd","auto"):
                    continue
                s = child(case, variant, threads, path)
                if extend:
                    if s["core_sha256"] != group["amd/6"]["core_sha256"]:
                        raise ValueError("Different build")
                    if variant == "amd":
                        if not same_solution(s,group["amd/6"]):
                            raise ValueError("Reference not reproducible")
                        continue
                group[f"{variant}/{threads}"] = s
                m = s["metrics"]
                refs = dict(amd=group["amd/6"])
                if case in b:
                    refs["phase1_2b"] = b[case][f"all/{threads}"]
                if case+"/1" in base:
                    key = f"{case}/{threads}" if f"{case}/{threads}" in base else case+"/1"
                    refs["phase1_0"] = base[key]["samples"][0]
                    refs["phase1_1"] = prev[key]["samples"][0]
                    refs["phase1_2a"] = a[f"{case}/{threads}"]["samples"][0]
                    s["rss_ratio"] = m["peak_rss_MiB"]/base[key]["summary"]["peak_rss_MiB"]["median"]
                if case=="B3" and original:
                    refs["original"] = report["original_b3"]
                if variant=="schur":
                    refs["nd"] = group[f"nd/{threads}"]
                s["checks"] = {k:compare(s, ref) for k,ref in refs.items()}
                s["speedups"] = {k:v["metrics"]["total_seconds"]/m["total_seconds"] for k,v in refs.items()}
                if threads==1:
                    s["deterministic"] = same_solution(s, group[f"{variant}/6"])
                s["passed"] = (all(g["passed"] for g in s["checks"].values())
                               and max(s.get("relative_l2", {"ref":0}).values())<.005
                               and s.get("deterministic",True) and (m["charge_refined"]==m["newton_steps"]
                                    or m["charge_double_fallbacks"]>0 or s["charge_solver"]=="krylov"))
                output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
                print(case,variant,threads,s["nodes"][-1],m["total_seconds"],m["peak_rss_MiB"],
                      m["schur_accepted"],m["schur_fallbacks"],s.get("deterministic"),s["passed"],
                      [k for k,v in s["checks"].items() if not v["passed"]],flush=True)
                if not s["passed"]:
                    raise RuntimeError(f"Failed {case} {variant} {threads}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["suite","worker"])
    parser.add_argument("args", nargs="+")
    parser.add_argument("--original",type=Path)
    parser.add_argument("--extend",type=Path)
    args = parser.parse_args()
    if args.action=="worker":
        print(json.dumps(sample(*args.args),allow_nan=False))
    else:
        suite(Path(args.args[0]),args.original,args.extend)
