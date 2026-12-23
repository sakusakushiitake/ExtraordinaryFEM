"""Historical archive script tied to commit 354cb16~1.

Phase 1-2A. Run isa on both builds, qualify on the selected build, then suite.

python validation/bench_phase1_2a.py isa build/off.json  # after Build.cmd --no-avx2
python validation/bench_phase1_2a.py isa build/on.json   # after Build.cmd --avx2
python validation/bench_phase1_2a.py qualify build/check.json
python validation/bench_phase1_2a.py suite validation/phase1_2a_results.json --inputs build/off.json build/on.json build/check.json
"""
import argparse
from hashlib import sha256
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation._historical import require_historical_inputs
from validation.bench_phase1 import BASELINE, CASES, compare, profile, summarize

PREVIOUS = BASELINE.with_name("phase1_1_results.json")
FIELDS = {"ne": "electron", "Te": "Te", "potential": "phi_bulk", "Tg": "Tg"}
NAMES = ("B0", "B1", "B2", "S2")


def field_data(r, path, write):
    """Mass-lumped relative L2 on the FP64 gas nodes, with the physical voltage gauge."""
    import numpy as np
    from extraordinaryfem.mesh import Mesh
    ids = r.mesh.kernel.gas_nodes
    arrays = {k: r.nodes[k][ids] for k in FIELDS}
    data = dict(field_sha256={k: sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
                height=r.model.geometry.sheath_height)
    if path is None:
        return data
    if write:
        np.savez(path, **r.mesh.arrays(), **arrays, height=data["height"])
    else:
        with np.load(path, allow_pickle=False) as ref:
            mesh = Mesh(**{k: ref[k] for k in r.mesh.arrays()})
            # Use the solver's continuation map to align the moving interface
            # before P1 interpolation. Never discard unmatched quadrature nodes.
            state = r.initial_state(mesh, new_height=float(ref["height"]))
            weights = np.asarray(mesh.kernel.volumes)
            data["reference_nodes"] = len(weights)
            data["reference_height"] = float(ref["height"])
            data["relative_l2"] = {
                k: float(np.sqrt((weights @ ((state[name]-ref[k])**2))/(weights @ (ref[k]**2))))
                for k, name in FIELDS.items()}
    return data


def worker(case, solver, path):
    from extraordinaryfem import _core
    template, settings = CASES[case]
    if solver != "default":
        settings = dict(settings, charge_solver=solver)
    fields = {}
    result = profile(template, settings, inspect_result=lambda r: fields.update(
        field_data(r, path, solver == "krylov")))
    return dict(result, **fields, avx2=_core.avx2, omp=int(os.environ["OMP_NUM_THREADS"]))


def same_solution(a, b):
    return all(a[k] == b[k] for k in ("mesh_sha256", "rates_sha256", "field_sha256",
                                       "physics", "iterations", "convergence"))


def measure(case, threads, solver, path=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", PYTHONHASHSEED="0", PYTHONUTF8="1")
    cmd = [sys.executable, __file__, "worker", case, "--solver", solver]
    if path:
        cmd += ["--fields", str(path)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, check=True)
    s = json.loads(proc.stdout)
    s["exit_code"] = proc.returncode
    ref = json.loads(BASELINE.read_bytes())["runs"][case+"/1"]["samples"][0]
    gate = s["gate"] = compare(s, ref)
    m = s["metrics"]
    if "relative_l2" in s:
        gate["checks"]["spatial"] = all(v < .001 for v in s["relative_l2"].values())
    if s["charge_solver"] == "mixed":
        gate["checks"]["refinement"] = (m["charge_refined"] == m["newton_steps"]
                                       or m["charge_double_fallbacks"] > 0)
    gate["passed"] = all(gate["checks"].values())
    print(case, threads, s["charge_solver"], "AVX2", s["avx2"], s["iterations"],
          m["total_seconds"], m["solve_seconds"], m["peak_rss_MiB"], s.get("relative_l2"),
          "exit", proc.returncode, "failed", [k for k, ok in gate["checks"].items() if not ok],
          flush=True)
    return s


def suite(report, inputs, save):
    off, on, qualification = [json.loads(p.read_bytes())["runs"] for p in inputs]
    for t in ("1", "6"):
        if not all(s["gate"]["passed"] for s in (off[t], on[t])):
            raise RuntimeError("Failed ISA qualification")
        if off[t]["avx2"] or not on[t]["avx2"]:
            raise ValueError("Expected portable, AVX2 and qualification results in that order")
    report.update(isa=dict(portable=off, avx2=on), qualification=qualification,
                  platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                  isa_gate={t: compare(on[t], off[t]) for t in off},
                  isa_speedup={t: {k: off[t]["metrics"][k]/on[t]["metrics"][k]
                                    for k in ("total_seconds", "solve_seconds")} for t in off},
                  relative_l2_limit=.001, edge_exclusion_m=0,
                  fields="Volume-weighted nodal L2 on FP64 gas mesh, moving boundary aligned by P1 continuation",
                  timings="seconds; bias and neutral batch are wall times, within-batch components sum worker times",
                  references={p.name: sha256(p.read_bytes()).hexdigest() for p in (BASELINE, PREVIOUS)})
    baseline, previous = [json.loads(p.read_bytes())["runs"] for p in (BASELINE, PREVIOUS)]
    for case in NAMES:
        check = qualification[case]["mixed"]
        ref64 = qualification[case]["krylov"]
        if (check["core_sha256"] != ref64["core_sha256"] or not check["gate"]["passed"]
                or not ref64["gate"]["passed"] or max(check["relative_l2"].values()) >= .001):
            raise RuntimeError("Failed qualification")
        for t in (1, 6):
            key = f"{case}/{t}"
            # Phase 1-0 and 1-1 did not record 6T for B2 or S2.
            source = key if key in baseline else f"{case}/1"
            samples = []
            group = report["runs"][key] = dict(reference=source, samples=samples)
            for _ in range(3 if case in ("B0", "B1") else 1):
                s = measure(case, t, "default")
                s["previous_gate"] = compare(s, previous[source]["samples"][0])
                samples.append(s)
                s["matches_qualified"] = (s["core_sha256"] == check["core_sha256"]
                                          and s["charge_solver"] == "mixed" and same_solution(s, check))
                save()
                if not s["matches_qualified"] or not s["gate"]["passed"] or not s["previous_gate"]["passed"]:
                    raise RuntimeError("Default vs qualified mismatch: "+key)
            stats = group["summary"] = summarize(samples)
            for label, ref in (("phase1", baseline), ("phase1_1", previous)):
                before = ref[source]["summary"]
                group[label] = dict(speedup=before["total_seconds"]["median"]/stats["total_seconds"]["median"],
                                    rss_ratio=stats["peak_rss_MiB"]["median"]/before["peak_rss_MiB"]["median"])
            if t == 6:
                one = report["runs"][f"{case}/1"]["summary"]
                group["solve_scaling"] = one["solve_seconds"]["median"]/stats["solve_seconds"]["median"]
            save()


def run(args):
    require_historical_inputs(Path(__file__).name, [BASELINE, PREVIOUS] if args.mode == "suite" else [BASELINE])
    output = Path(args.target)
    if output.exists():
        raise FileExistsError(output)
    report = dict(OPENBLAS_NUM_THREADS=1, PYTHONHASHSEED=0, OMP_DYNAMIC=False,
                  mode=args.mode, runs={})
    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if args.mode == "isa":
        for t in (1, 6):
            report["runs"][str(t)] = measure("B1", t, "mixed")
            save()
        a, b = report["runs"].values()
        if not same_solution(a, b) or not (a["gate"]["passed"] and b["gate"]["passed"]):
            raise RuntimeError("B1 ISA check failed")
    elif args.mode == "qualify":
        with tempfile.TemporaryDirectory() as tmp:
            for case in NAMES:
                path = Path(tmp)/"reference.npz"
                a = measure(case, 1, "krylov", path)
                b = measure(case, 1, "mixed", path)
                report["runs"][case] = dict(krylov=a, mixed=b,
                    rss_saved_MiB=a["metrics"]["peak_rss_MiB"]-b["metrics"]["peak_rss_MiB"])
                save()
                if not (a["gate"]["passed"] and b["gate"]["passed"]):
                    raise RuntimeError("Mixed qualification failed: "+case)
    else:
        suite(report, args.inputs, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["worker", "isa", "qualify", "suite"])
    parser.add_argument("target")
    parser.add_argument("--solver", choices=["mixed", "krylov", "default"], default="default")
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--inputs", type=Path, nargs=3)
    args = parser.parse_args()
    if args.mode == "worker":
        print(json.dumps(worker(args.target, args.solver, args.fields), allow_nan=False))
    else:
        run(args)
