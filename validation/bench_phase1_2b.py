"""Historical archive script tied to commit 354cb16~1.

Phase 1-2B cold, single-use processes. Run as python -m validation.bench_phase1_2b suite FILE."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation._historical import require_historical_inputs
from validation.bench_phase1 import BASELINE, CASES, compare, profile
from validation.bench_phase1_2a import PREVIOUS, NAMES, ROOT, field_data, same_solution

PHASE_A = BASELINE.with_name("phase1_2a_results.json")
REFERENCE = (BASELINE, PREVIOUS, PHASE_A)
TARGETS = {"B1": 12.83, "B2": 35.78}
MODES = {
    "rates": dict(fast_rates=True, charge_stage_reuse=False, fmg=False),
    "charge": dict(fast_rates=False, charge_stage_reuse=True, fmg=False),
    "fmg": dict(fast_rates=False, charge_stage_reuse=False, fmg=True),
    "cold": dict(fmg=False),
    "all": {},
}
GHZ = ("swp_2ghz", dict(size=.003))


def child(threads, *args, seed=0):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", PYTHONHASHSEED=str(seed), PYTHONUTF8="1")
    cmd = [sys.executable, "-m", "validation.bench_phase1_2b", *map(str, args)]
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
    return dict(tables=result, hashes={k:v["fast"]["hashes"] for k,v in result.items()},
                max_relative=max(v["fast"]["max_relative"] for v in result.values()))


def worker(case, mode, path):
    from extraordinaryfem.local_rates import build_local
    name, settings = GHZ if case == "GHz" else CASES[case]
    fields = {}
    def inspect(result):
        if not result.convergence["converged"] or result.convergence["extinct"]:
            raise RuntimeError("No converged final field")
        fields.update(field_data(result, path, mode == "cold"))
        fields["sheath_error"] = result.stats.get("sheath_domain_error")
        fields["flags"] = {k:getattr(result.model.parameters,k) for k in MODES["rates"]}
    sample = profile(name, settings | MODES[mode], inspect_result=inspect)
    cache = build_local.cache_info()
    if (cache.hits, cache.misses) != (0, 1) or sample["metrics"]["rate_calls"] != 1:
        raise RuntimeError("Rate table not built exactly once")
    return sample | fields | dict(cache_hits=cache.hits, cache_misses=cache.misses,
                                   threads=int(os.environ["OMP_NUM_THREADS"]))


def suite(output):
    require_historical_inputs(Path(__file__).name, REFERENCE)
    if output.exists() or output.resolve() in REFERENCE:
        raise FileExistsError(output)
    base, previous, phase_a = [json.loads(p.read_bytes())["runs"] for p in REFERENCE]
    runs = {}
    report = dict(runs=runs, modes=MODES, cases={k:CASES[k] for k in NAMES}|{"GHz":GHZ}, sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in REFERENCE},
                  limits_seconds=TARGETS, l2_limit=.005, OPENBLAS_NUM_THREADS=1, PYTHONHASHSEED=0,
                  spatial="Lumped cold gas volumes, P1 continuation aligned at moving sheath",
                  timings="Seconds including every coarse stage and transfer. Batch subtimers sum worker seconds.")
    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    with TemporaryDirectory() as tmp:
        for case in ("B1", "B2", "B0", "S2", "GHz"):
            group = runs[case] = {}
            path = Path(tmp)/(case+".npz")
            plan = [("cold",6), ("all",6), ("all",1)]
            if case in TARGETS:
                plan += [(m,6) for m in ("rates","charge","fmg")]
            for mode,t in plan:
                key = f"{case}/{t}"
                run = group[f"{mode}/{t}"] = child(t, "worker", case, mode, path)
                m = run["metrics"]
                cold = group["cold/6"]
                refs = dict(cold=cold)
                if case in NAMES:
                    source = key if key in base else case+"/1"
                    refs.update(phase1=base[source]["samples"][0],
                                phase1_1=previous[source]["samples"][0],
                                phase1_2a=phase_a[key]["samples"][0])
                    run["baseline_source"] = source
                    for label, data in (("phase1", base[source]), ("phase1_1", previous[source]),
                                        ("phase1_2a", phase_a[key])):
                        ref = data["summary"]
                        run[label] = dict(speedup=ref["total_seconds"]["median"]/m["total_seconds"],
                                          rss_ratio=m["peak_rss_MiB"]/ref["peak_rss_MiB"]["median"])
                run["checks"] = {k:compare(run,v) for k,v in refs.items()}
                run["passed"] = bool(all(x["passed"] for x in run["checks"].values())
                                 and max(run.get("relative_l2", {"cold":0.}).values()) < .005
                                 and (m["charge_double_fallbacks"] or run["charge_solver"]!="mixed"
                                      or m["charge_refined"]==m["newton_steps"]))
                if mode=="all" and t==1:
                    six = group["all/6"]
                    group["deterministic"] = same_solution(run,six)
                    group["krylov_speedup"] = m["seconds_charge_krylov"]/six["metrics"]["seconds_charge_krylov"]
                    group["solve_speedup"] = m["solve_seconds"]/six["metrics"]["solve_seconds"]
                if mode=="all" and t==6 and case in TARGETS:
                    group["targets"] = dict(time=m["total_seconds"]<=TARGETS[case],
                                            rss=run["phase1"]["rss_ratio"]<1.)
                save()
                print(case,mode,t,run["iterations"],m["total_seconds"],m["peak_rss_MiB"],
                      m["seconds_charge_krylov"],m["charge_stage_reused"],run.get("relative_l2"),
                      run["passed"],group.get("deterministic"),flush=True)
                if not run["passed"] or not group.get("deterministic", True):
                    raise RuntimeError(case+" "+mode+" gate failed")
    report["rates"] = {str(n):child(n,"rates","full",seed=seed) for n,seed in ((1,5),(6,19))}
    save()
    if (report["rates"]["1"]["hashes"] != report["rates"]["6"]["hashes"] or
            any(r["max_relative"] >= 1e-12 for r in report["rates"].values())):
        raise RuntimeError("Coefficient equivalence failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("suite", "worker", "rates", "table"))
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    if a.action == "suite":
        suite(Path(a.args[0]))
    elif a.action == "worker":
        print(json.dumps(worker(*a.args), allow_nan=False))
    elif a.action == "rates":
        print(json.dumps(rate_checks("full" in a.args), allow_nan=False))
    else:
        path, grid, kind = a.args
        print(json.dumps(rates_worker(path,kind=="fast",dict(standard=None,subset=False,full=True)[grid]),
                         allow_nan=False))
