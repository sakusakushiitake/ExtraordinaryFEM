"""Historical archive script tied to commit 354cb16~1.

Cold Phase 1 benchmarks. --output PATH runs the integrated and ablation plan.

Each sample uses a fresh process. --only CASE ... selects diagnostic subsets.
The frozen baseline is read-only. No previous output is replaced.
"""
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
if not __package__:
    sys.path.insert(0, str(ROOT))
from validation._historical import require_historical_inputs
RING = dict(gas_model="mixture", rate_model="local", sheath_domain="mean")
CASES = {
    "B0": ("swp_915_ring", dict(RING, size=.005)),
    "B1": ("swp_915_ring", dict(RING, size=.00195)),
    "B1-mixed": ("swp_915_ring", dict(RING, size=.00195, charge_solver="mixed")),
    "B2": ("swp_915_ring", dict(RING, size=.0011)),
    "S2": ("swp_50ohm", dict(size=.007, gas_model="mixture", vibration_model="transport")),
}
BASELINE = Path(__file__).with_name("phase1_baseline.json")
OFF = dict(anderson_qr=False, sheath_inexact=False, rf_field_mode="exact", energy_adaptive=False)
ABLATIONS = {"B1-qr": dict(anderson_qr=True), "B1-sheath": dict(sheath_inexact=True),
             "B1-rf": dict(rf_field_mode="adaptive"), "B1-energy": dict(energy_adaptive=True)}
for name, switch in ABLATIONS.items():
    template, options = CASES["B1"]
    CASES[name] = (template, options | OFF | switch)
PLAN = ([(case, 1, 1) for case in ABLATIONS] +
        [(case, n, 3) for case in ("B0", "B1") for n in (1, 6)] +
        [("B2", 1, 1), ("S2", 1, 1)])
RELATIVE = dict(absorbed=.001, reflected=.001, ne_avg=.002, Te_volume_average=.002,
                dc_bias=.002, ion_flux_mean=.002, N_flux_mean=.002)
ABSOLUTE = dict(ion_flux_cv=.001, N_flux_cv=.001)
BALANCES = ("element_error", "element_local_error", "energy_error", "gas_energy_error", "particle_error")
TIMERS = ["seconds_" + k for k in """
    maxwell continuity electron_energy neutral_heat circuit projection
    bias_assemble bias_factor bias_solve bias_lift rf_circuit
    charge_assemble charge_factor charge_krylov energy_assemble energy_factor energy_solve
    neutral_heavy neutral_heat_eq neutral_mixture neutral_vibration""".split()]
COUNTS = """iterations charge_factorizations charge_krylov_steps newton_steps
    energy_inner_iters anderson_calls anderson_resets anderson_rejected
    anderson_dropped_cols anderson_rejected_norm anderson_rejected_rank anderson_norm_retries
    bias_field_solves bias_field_reuse""".split()
CHECKS = """absorbed reflected ne_avg Te_volume_average dc_bias element_error
    element_local_error energy_error gas_energy_error particle_error residual""".split()


def profile(template, settings, *, inspect_result=None, inspect_stage=None):
    import numpy as np
    import psutil
    sys.path.insert(0, str(ROOT))
    from extraordinaryfem import Project, _core, chemistry

    # Phase 1 compares the exact stored rate-table digest as well as the
    # fields. Pin the historical solver inputs independently of new defaults.
    historical = dict(cold_rates="legacy", triplet_solver="scalar",
                      kinetic_grid="uniform", n2_rotation="forward_only")
    project = Project.from_template(template).set_parameters(**(historical | settings))
    single = Project._single
    steps = []
    original = chemistry.for_model
    rate_calls = []
    def capture(model):
        # Reproduce the actual Phase 1 input file format, before the
        # extra vibrational energy column was introduced in Phase 1B.
        # Reject unrepresentable reactions. The solver and the unmodified
        # digest calculation below must receive the very same table.
        rates, u, f = original(model)
        rates = rates.copy()
        for key, row in rates.items():
            if key.startswith("rx_event_"):
                if len(row) != 9 + 2*len(model.mechanism.elements) or row[8] != 0.:
                    raise ValueError(f"Reaction {key} cannot be represented in the Phase 1 format")
                rates[key] = row[:8] + row[9:]
        rate_calls.append(rates)
        return rates, u, f

    def record(self, **kwargs):
        result = single(self, **kwargs)
        if inspect_stage is not None:
            inspect_stage(result)
        # The sheath loop overwrites iterations on the final result.
        steps.append((len(result.mesh.points), result.metadata.copy(), result.stats.copy()))
        return result

    with patch.object(Project, "_single", record), patch.object(chemistry, "for_model", capture):
        start = perf_counter()
        r = project.solve()
        elapsed = perf_counter() - start
    peak = psutil.Process().memory_info().peak_wset / 2**20
    if inspect_result is not None:
        inspect_result(r)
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
    histories = [*r.metadata.get("fmg_levels", []), r.metadata.get("sheath_domain", {})]
    transfers = [row for level in histories for row in level.get("history", [])]
    metrics["mesh_seconds"] += sum(row.get("transfer_mesh_seconds", 0) for row in transfers)
    metrics["transfer_seconds"] = sum(row.get("transfer_seconds", 0) for row in transfers)
    for key in TIMERS + COUNTS:
        metrics[key] = sum(s[key] for _, _, s in steps)
    for k in ("seconds_bias_batch", "seconds_neutral_batch", "charge_refined"):
        metrics[k] = sum(s.get(k, 0) for _, _, s in steps)
    for k in ("neutral_workers", "bias_workers_max", "parallel_workspace_estimate", "charge_linear_error_max"):
        metrics[k] = max(s.get(k, 0) for _, _, s in steps)
    metrics["energy_early_exits"] = sum(s.get("energy_early_exits", 0) for _, _, s in steps)
    metrics["charge_double_fallbacks"] = sum(s.get("charge_double_fallbacks", 0) for _, _, s in steps)
    metrics["solve_ms_per_iter"] = 1000*metrics["solve_seconds"]/metrics["iterations"]
    rates = rate_calls[0]
    metrics["rate_calls"] = len(rate_calls)
    for k in ("charge_stage_reused", "charge_pattern_reused", "rf_profile_transferred"):
        metrics[k] = sum(s.get(k, 0) for _, _, s in steps)
    digest = sha256()
    for key in sorted(rates):
        digest.update(key.encode())
        digest.update(np.asarray(rates[key], dtype="<f8").tobytes())
    exact = ("bias_field_exact", "rf_exact_at_exit", "energy_exact_at_exit")
    params = project.model.parameters
    return dict(metrics=metrics, physics=physics, convergence=r.convergence,
                switches={name: getattr(params, name) for name in OFF},
                final_tolerance=r.model.parameters.tolerance, tolerance=params.tolerance,
                bias_field_exact=stats["bias_field_exact"],
                fallback_iterations=[s.get("anderson_fallback_iteration") for _, _, s in steps],
                exact_steps=[{k: s[k] for k in exact} for _, _, s in steps],
                fmg_levels=r.metadata.get("fmg_levels", []),
                stage_stats=[{k: s.get(k,0) for k in ("charge_stage_reused","charge_pattern_reused",
                              "rf_profile_transferred","charge_factorizations","charge_krylov_steps",
                              "seconds_charge_factor","seconds_charge_krylov","core_seconds")} for _, _, s in steps],
                sheath_history=r.metadata.get("sheath_domain", {}).get("history", []),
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


def compare(sample, reference):
    a, b = sample["physics"], reference["physics"]
    relative = {k: abs(a[k]-b[k])/abs(b[k]) for k in RELATIVE}
    absolute = {k: abs(a[k]-b[k]) for k in ABSOLUTE}
    checks = {k: relative[k] <= lim for k, lim in RELATIVE.items()}
    checks.update({k: absolute[k] <= lim for k, lim in ABSOLUTE.items()})
    # Apply the original physical convergence tolerance also to diagnostics
    # recomputed at the final state, not a relative ratio of near-zero errors.
    tol = sample["tolerance"]
    checks.update({k: abs(a[k]) <= tol for k in BALANCES})
    checks.update(converged=sample["convergence"]["converged"] and not sample["convergence"]["extinct"],
                  tolerance=sample["final_tolerance"] == tol and a["residual"] < tol,
                  exact=sample["bias_field_exact"] == 1 and
                  all(v == 1 for step in sample["exact_steps"] for v in step.values()),
                  rates=sample["rates_sha256"] == reference["rates_sha256"])
    return dict(relative=relative, absolute=absolute, checks=checks, passed=all(checks.values()))


def run(output, only=None):
    require_historical_inputs(Path(__file__).name, [BASELINE])
    if output.exists() or output.resolve() == BASELINE.resolve():
        raise FileExistsError(output)
    baseline = json.loads(BASELINE.read_bytes())
    runs = {}
    report = dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                  cases=CASES, OPENBLAS_NUM_THREADS=1, PYTHONHASHSEED=0, edge_exclusion_m=0,
                  timings="seconds, summed across sheath steps; maximum charge factor bytes",
                  relative_limits=RELATIVE, absolute_limits=ABSOLUTE,
                  balance_limits="absolute <= original case tolerance",
                  baseline_sha256=sha256(BASELINE.read_bytes()).hexdigest(), runs=runs)
    for case, threads, count in PLAN:
        if only and case not in only:
            continue
        source = "B1" if case in ABLATIONS else case
        ref = baseline["runs"][f"{source}/{threads}"]
        samples = []
        group = runs[f"{case}/{threads}"] = dict(OMP_NUM_THREADS=threads, samples=samples)
        for i in range(count):
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
                       PYTHONHASHSEED="0", PYTHONUTF8="1")
            proc = subprocess.run([sys.executable, __file__, "--worker", case], cwd=ROOT,
                                  env=env, stdout=subprocess.PIPE, check=True)
            sample = json.loads(proc.stdout)
            sample["exit_code"] = proc.returncode
            sample["gate"] = compare(sample, ref["samples"][0])
            samples.append(sample)
            group["summary"] = summarize(samples)
            group["speedup"] = ref["summary"]["total_seconds"]["median"]/group["summary"]["total_seconds"]["median"]
            group["rss_ratio"] = group["summary"]["peak_rss_MiB"]["median"]/ref["summary"]["peak_rss_MiB"]["median"]
            group["passed"] = all(s["gate"]["passed"] for s in samples)
            output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
            print(case, threads, i+1, sample["nodes"], sample["convergence"],
                  sample["metrics"]["total_seconds"], "s", sample["metrics"]["peak_rss_MiB"],
                  "MiB exit", proc.returncode, "gate", sample["gate"]["passed"],
                  [k for k, v in sample["gate"]["checks"].items() if not v], flush=True)
    if not all(g["passed"] for g in runs.values()):
        raise RuntimeError("Phase 1 precision gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", choices=CASES)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--only", nargs="+", choices=sorted({c for c, _, _ in PLAN}))
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(profile(*CASES[args.worker]), allow_nan=False))
    else:
        run(args.output, args.only)
