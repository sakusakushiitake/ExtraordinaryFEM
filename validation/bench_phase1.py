"""Cold Phase 1 benchmarks. Run with --output PATH (one child per sample)."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RING = dict(gas_model="mixture", rate_model="local", sheath_domain="mean")
CASES = {
    "B0": ("swp_915_ring", dict(RING, size=.005)),
    "B1": ("swp_915_ring", dict(RING, size=.00195)),
    "B1-mixed": ("swp_915_ring", dict(RING, size=.00195, charge_solver="mixed")),
    "B2": ("swp_915_ring", dict(RING, size=.0011)),
    "S2": ("swp_50ohm", dict(size=.007, gas_model="mixture", vibration_model="transport")),
}
PLAN = [(case, n, 3) for case in ("B0", "B1") for n in (1, 6)] + [
    ("B1-mixed", 1, 1), ("S2", 1, 1), ("B2", 1, 1)]
TIMERS = ["seconds_" + k for k in """
    maxwell continuity electron_energy neutral_heat circuit projection
    bias_assemble bias_factor bias_solve bias_lift rf_circuit
    charge_assemble charge_factor charge_krylov energy_assemble energy_factor energy_solve
    neutral_heavy neutral_heat_eq neutral_mixture neutral_vibration""".split()]
COUNTS = """iterations charge_factorizations charge_krylov_steps newton_steps
    energy_inner_iters anderson_calls anderson_resets anderson_rejected
    bias_field_solves bias_field_reuse""".split()
CHECKS = """absorbed reflected ne_avg Te_volume_average dc_bias element_error
    element_local_error energy_error gas_energy_error particle_error residual""".split()


def profile(template, settings):
    import numpy as np
    import psutil
    sys.path.insert(0, str(ROOT))
    from extraordinaryfem import Project, _core, chemistry

    project = Project.from_template(template).set_parameters(**settings)
    single = Project._single
    steps = []

    def record(self, **kwargs):
        result = single(self, **kwargs)
        # The sheath loop overwrites iterations on the final result.
        steps.append((len(result.mesh.points), result.metadata.copy(), result.stats.copy()))
        return result

    with patch.object(Project, "_single", record):
        start = perf_counter()
        r = project.solve()
        elapsed = perf_counter() - start
    peak = psutil.Process().memory_info().peak_wset / 2**20
    stats = r.stats
    physics = {k: stats[k] for k in CHECKS}
    for name in ("ion_flux", "N_flux"):
        trace = r.wafer.uniformity(name, edge_exclusion=0.)
        for metric in ("mean", "cv"):
            physics[name+"_"+metric] = trace[metric]
    metrics = dict(total_seconds=elapsed, peak_rss_MiB=peak,
                   charge_factor_bytes=max(s["charge_factor_bytes"] for _, _, s in steps))
    for key in ("mesh_seconds", "coefficients_seconds", "solve_seconds"):
        metrics[key] = sum(m[key] for _, m, _ in steps)
    for key in TIMERS + COUNTS:
        metrics[key] = sum(s[key] for _, _, s in steps)
    metrics["charge_double_fallbacks"] = sum(s.get("charge_double_fallbacks", 0) for _, _, s in steps)
    metrics["solve_ms_per_iter"] = 1000*metrics["solve_seconds"]/metrics["iterations"]
    rates = chemistry.for_model(project.model)[0]
    digest = sha256()
    for key in sorted(rates):
        digest.update(key.encode())
        digest.update(np.asarray(rates[key], dtype="<f8").tobytes())
    return dict(metrics=metrics, physics=physics, convergence=r.convergence,
                nodes=[n for n, _, _ in steps], iterations=[s["iterations"] for _, _, s in steps],
                charge_solver=project.model.parameters.charge_solver,
                factor_precision=[s["charge_factor_precision"] for _, _, s in steps],
                model_sha256=sha256(project.model.model_dump_json().encode()).hexdigest(),
                mesh_sha256=r.mesh.digest, rates_sha256=digest.hexdigest(),
                core_sha256=sha256(Path(_core.__file__).read_bytes()).hexdigest(),
                warnings=r.warnings, numpy=np.__version__)


def summarize(samples):
    summary = {}
    for name in samples[0]["metrics"]:
        values = [s["metrics"][name] for s in samples]
        summary[name] = dict(min=min(values), median=statistics.median(values), max=max(values))
    return summary


def run(output):
    if output.exists():
        raise FileExistsError(output)
    runs = {}
    report = dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                  cases=CASES, OPENBLAS_NUM_THREADS=1, PYTHONHASHSEED=0, edge_exclusion_m=0,
                  timings="seconds, summed across sheath steps; maximum charge factor bytes",
                  runs=runs)
    for case, threads, count in PLAN:
        samples = []
        group = runs[f"{case}/{threads}"] = dict(OMP_NUM_THREADS=threads, samples=samples)
        for i in range(count):
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
                       PYTHONHASHSEED="0", PYTHONUTF8="1")
            proc = subprocess.run([sys.executable, __file__, "--worker", case], cwd=ROOT,
                                  env=env, stdout=subprocess.PIPE, check=True)
            sample = json.loads(proc.stdout)
            sample["exit_code"] = proc.returncode
            samples.append(sample)
            group["summary"] = summarize(samples)
            output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
            print(case, threads, i+1, sample["nodes"], sample["convergence"],
                  sample["metrics"]["total_seconds"], "s", sample["metrics"]["peak_rss_MiB"],
                  "MiB exit", proc.returncode, flush=True)
            if not sample["convergence"]["converged"] or sample["convergence"]["extinct"]:
                raise RuntimeError(f"{case} failed to converge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", choices=CASES)
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(profile(*CASES[args.worker]), allow_nan=False))
    else:
        run(args.output)
