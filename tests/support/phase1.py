"""Phase 1 cold-process profiling and precision gate, used by the regression tests.

Extracted from the retired ``validation/bench_phase1.py`` and
``validation/bench_phase1_2a.py`` coordinators. The gate compares two fresh
samples; it reads no saved baseline.

Worker: ``python -m tests.support.phase1 worker CASE [--solver S] [--fields NPZ]``.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from validation.helpers import CASES, field_data

ROOT = Path(__file__).resolve().parents[2]
OFF = dict(anderson_qr=False, sheath_inexact=False, rf_field_mode="exact", energy_adaptive=False)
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
    """Solve one case in this process and record metrics, physics and digests."""
    import numpy as np
    import psutil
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
        # Reproduce the Phase 1 input file format, before the extra
        # vibrational energy column. Reject unrepresentable reactions. The
        # solver and the digest below must receive the very same table.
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
                stage_stats=[{k: s.get(k, 0) for k in ("charge_stage_reused", "charge_pattern_reused",
                              "rf_profile_transferred", "charge_factorizations", "charge_krylov_steps",
                              "seconds_charge_factor", "seconds_charge_krylov", "core_seconds")}
                             for _, _, s in steps],
                sheath_history=r.metadata.get("sheath_domain", {}).get("history", []),
                nodes=[n for n, _, _ in steps], iterations=[s["iterations"] for _, _, s in steps],
                charge_solver=project.model.parameters.charge_solver,
                factor_precision=[s["charge_factor_precision"] for _, _, s in steps],
                model_sha256=sha256(project.model.model_dump_json().encode()).hexdigest(),
                mesh_sha256=r.mesh.digest, rates_sha256=digest.hexdigest(),
                core_sha256=sha256(Path(_core.__file__).read_bytes()).hexdigest(),
                warnings=r.warnings, numpy=np.__version__)


def compare(sample, reference):
    """Phase 1 precision gate of ``sample`` against a stored reference sample."""
    a, b = sample["physics"], reference["physics"]
    relative = {k: abs(a[k]-b[k])/abs(b[k]) if b[k] else abs(a[k]) for k in RELATIVE}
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


def same_solution(a, b):
    return all(a[k] == b[k] for k in ("mesh_sha256", "rates_sha256", "field_sha256",
                                       "physics", "iterations", "convergence"))


def worker(case, solver, path):
    from extraordinaryfem import _core
    template, settings = CASES[case]
    if solver != "default":
        settings = dict(settings, charge_solver=solver)
    fields = {}
    result = profile(template, settings, inspect_result=lambda r: fields.update(
        field_data(r, path, solver == "krylov")))
    return dict(result, **fields, avx2=_core.avx2, omp=int(os.environ["OMP_NUM_THREADS"]))


def measure(case, threads, solver, path=None, reference=None):
    """Profile one case in a fresh process and apply the precision gate.

    ``reference`` is another ``measure`` sample, normally a fresh FP64 run of the
    same case. Without it the sample is gated against itself, which checks only
    convergence, tolerance, exact final steps and the balances.
    """
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", PYTHONHASHSEED="0", PYTHONUTF8="1")
    cmd = [sys.executable, "-m", "tests.support.phase1", "worker", case, "--solver", solver]
    if path:
        cmd += ["--fields", str(path)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, check=True)
    s = json.loads(proc.stdout)
    s["exit_code"] = proc.returncode
    gate = s["gate"] = compare(s, s if reference is None else reference)
    m = s["metrics"]
    if "relative_l2" in s:
        gate["checks"]["spatial"] = all(v < .001 for v in s["relative_l2"].values())
    if s["charge_solver"] == "mixed":
        gate["checks"]["refinement"] = (m["charge_refined"] == m["newton_steps"]
                                       or m["charge_double_fallbacks"] > 0)
    gate["passed"] = all(gate["checks"].values())
    return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["worker"])
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--solver", choices=["mixed", "krylov", "default"], default="default")
    parser.add_argument("--fields", type=Path)
    args = parser.parse_args()
    print(json.dumps(worker(args.case, args.solver, args.fields), allow_nan=False))
