"""Diagnostics and paired cold starts for N2 rotational energy exchange."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def energy_diagnostics(stats):
    """Interpret the final electron balance without changing certification.

    The local norm is the sum of absolute control-volume defects divided
    by the magnitude of the *electron* input, not the microwave setpoint.
    Old archives may lack the floor breakdown or contain only a global sum.
    """
    if not {"energy_local_residual", "electron_input", "floor_absolute_W", "floor_nodes"} <= stats.keys():
        return {}
    power = abs(stats["electron_input"])
    if power == 0 or stats.get("extinct") or stats.get("unpowered"):
        return {}
    goal = stats.get("energy_local_goal", 2.e-6)
    limit = power * goal
    total = power * stats["energy_local_residual"]
    floor = stats["floor_absolute_W"]
    if not all(math.isfinite(x) for x in (total, floor, limit)) or min(total, floor) < 0 or limit <= 0:
        return {}
    other = max(0., total - floor)
    return dict(
        threshold=goal, limit_W=limit, absolute_W=total, outside_floor_W=other,
        floor_fraction=floor / total if total else 0.,
        floor_limit_ratio=floor / limit,
        floor_alone_exceeds=floor >= limit,
        outside_alone_exceeds=other >= limit,
        local_passed=stats["energy_local_residual"] < goal,
        floor_eV=stats.get("electron_temperature_floor_eV", .06),
    )


def rotation_passed(assessment, convergence, energy):
    """Require a sustained plasma and a certified, locally balanced solution."""
    return bool(assessment["converged"] and assessment["balances"]["passed"] is True
                and not assessment["warnings"]["numerical_invalid"] and not convergence.get("extinct")
                and not convergence.get("unpowered") and energy.get("local_passed", False))


def _measure(result):
    s = result.stats
    assessment = result.assessment
    valid = rotation_passed(assessment, result.convergence, result.electron_energy)
    names = ("iterations", "residual", "energy_error", "energy_local_residual", "electron_input",
             "Te_min", "triplet_local_residual", "triplet_global_residual", "cold_inventory_fraction",
             "poisson_error", "current_divergence", "ion_local_error", "charge_newton_error",
             "rf_profile_residual", "rf_charge_error", "gas_energy_error", "particle_error",
             "cost_N2_rotation_W", "gas_rotation_W", "rotation_transfer_error_W", "worst_power_error",
             "rotation_restart_iteration", "rotation_restart_depth", "rotation_restart_residual",
             "rotation_restart_eligible", "floor_inventory_fraction",
             "energy_inner_limit_hits", "energy_knot_corrections", "energy_knot_slopes",
             "coupling_restart_iteration", "coupling_restart_relaxation", "coupling_restart_residual",
             "coupling_relaxation_iteration", "coupling_relaxation", "coupling_strict_iteration")
    stats = {k: s[k] for k in names if k in s}
    stats.update({k: v for k, v in s.items() if k.startswith("floor_")})
    quantities = {}
    if valid:
        for name in ("ne_avg", "Te_electron_average", "Te_volume_average", "Te_max", "Tg_max", "absorbed"):
            if name in s:
                quantities[name] = s[name]
        # Use gas volumes and the complete wafer, independent of plot settings.
        import numpy as np
        volume = result.mesh.kernel.volumes
        gas = result.mesh.kernel.gas_nodes
        for name in ("N", "N2", "Ar_plus", "N_plus", "N2_plus", "N3_plus", "N4_plus", "Tv"):
            if name in result.nodes:
                quantities[name+"_mean"] = float(np.average(result.nodes[name][gas], weights=volume))
        if "N_mean" in quantities and quantities.get("N2_mean", 0.) > 0:
            quantities["N_over_N2"] = quantities["N_mean"] / quantities["N2_mean"]
        ions = {k.removesuffix("_mean"): v for k, v in quantities.items() if k.endswith("_plus_mean")}
        ion_total = sum(ions.values())
        if ion_total > 0:
            for name, value in ions.items():
                quantities[name+"_fraction"] = value / ion_total
        for name in ("ion_flux", "N_flux"):
            if name in result.wafer.data:
                wafer = result.wafer.uniformity(name, edge_exclusion=0.)
                quantities[name+"_mean"] = wafer["mean"]
                quantities[name+"_cv"] = wafer["cv"]
    return dict(ok=valid, stats=stats, quantities=quantities, energy=result.electron_energy,
                kinetics=result.metadata.get("ar_n2_kinetics"), assessment=assessment,
                warnings=result.warnings, convergence=result.convergence, mesh=result.mesh.digest,
                solution_id=result.metadata.get("solution_id"))


def _solve_case(choice, path=None):
    from .project import Project

    try:
        # Each run starts from the specified initial state, even after a
        # failed row. No previous solution or alternative chemistry is used.
        result = Project(choice).solve()
        measured = _measure(result)
        # Do not let one invalid diagnostic corrupt the rest of the file.
        json.dumps(measured, allow_nan=False)
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        return dict(ok=False, error=str(exc), kinetics=choice.kinetic_options())
    if path is not None:
        result.save(path)
        measured["result_file"] = path.name
    return measured


def _restarted(case):
    stats = case.get("stats", {})
    return bool(stats.get("rotation_restart_iteration") or stats.get("coupling_restart_iteration"))


def _settings(model):
    p = model.parameters
    return dict(gas=p.gas, pressure_Pa=p.pressure,
                microwave_power_W=p.microwave_power, power_reference=p.microwave_reference,
                bias_mode=p.bias_mode, bias_power_W=p.bias_power if p.bias_mode=="power" else None,
                gas_heat=p.gas_heat, gas_temperature_K=p.gas_temperature, wall_temperature_K=p.wall_temperature,
                vibration_model=p.vibration_model, rate_model=p.rate_model,
                eedf=p.eedf, rate_cache=p.rate_cache, coulomb=p.coulomb, microwave_frequency_Hz=p.microwave_frequency,
                rotation_restart_enabled=p.n2_rotation_restart, swp_recovery=p.swp_recovery, anderson=p.anderson,
                relaxation=p.relaxation, anderson_qr=p.anderson_qr,
                energy_cells=p.energy_cells, tolerance=p.tolerance, max_iterations=p.max_iterations)


def compare_rotation(model, *, progress=None):
    """Compare physical choices, without warm starts or automatic model selection."""
    sides = {}
    for choice in model.rotation_pair():
        key = choice.parameters.n2_rotation
        sides[key] = _solve_case(choice)
        if progress is not None:
            progress(key, sides[key])

    f, r = sides["forward_only"], sides["reversible"]
    status = {(True, True): "both", (False, True): "recovered",
              (True, False): "regressed", (False, False): "neither"}[f["ok"], r["ok"]]
    deltas = {}
    if status == "both":
        for k, a in f["quantities"].items():
            b = r["quantities"].get(k)
            if a is not None and b is not None:
                deltas[k] = dict(absolute=b-a, relative=(b-a)/a if a else None)
    return dict(status=status, **_settings(model),
                rotation_restart_used=_restarted(r),
                same_final_mesh=f["mesh"] == r["mesh"] if "mesh" in f and "mesh" in r else None,
                changes=deltas, **sides)


def write_comparison_csv(report, destination):
    """Write one row per input, including failed cases and their diagnostics."""

    def text(value):
        # Identifiers and solver messages may come from a user-supplied file.
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'"+value
        return value

    rows = []
    for item in report.get("cases", [report]):
        row = dict(original_id=text(item.get("id")), source_group=text(item.get("source_group")),
                   N2_fraction=item["gas"].get("N2", 0.), pressure_Pa=item["pressure_Pa"],
                   power_W=item["microwave_power_W"], power_reference=item["power_reference"],
                   bias_mode=item["bias_mode"], bias_power_W=item["bias_power_W"],
                   gas_heat=item["gas_heat"], gas_temperature_K=item["gas_temperature_K"],
                   wall_temperature_K=item["wall_temperature_K"], rate_model=item["rate_model"],
                   status=item["status"], tolerance=item["tolerance"], max_iterations=item["max_iterations"],
                   anderson=item.get("anderson"), relaxation=item.get("relaxation"))
        if "same_final_mesh" in item:
            row["same_final_mesh"] = item["same_final_mesh"]
        for tag, key in (("F_", "forward_only"), ("R_", "reversible")):
            if key not in item:
                continue
            side = item[key]
            if "result_file" in side:
                row[tag+"result_file"] = side["result_file"]
            row[tag+"ok"] = side["ok"]
            row[tag+"conservation_passed"] = side.get("assessment", {}).get("balances", {}).get("passed")
            row[tag+"warnings"] = " | ".join(side.get("warnings", []))
            row[tag+"error"] = text(side.get("error"))
            for group in ("kinetics", "stats", "energy", "quantities"):
                for k, v in (side.get(group) or {}).items():
                    if isinstance(v, (bool, int, float, str)):
                        row[tag+k] = text(v)
        if item.get("rotation_restart_used") is not None:
            row["R_restart_used"] = item["rotation_restart_used"]
        for key, change in item.get("changes", {}).items():
            if change["relative"] is not None:
                row[key+"_change_pct"] = 100*change["relative"]
        rows.append(row)
    with open(destination, "x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def _conditions(project, file):
    from .config import changed
    gases = {"Ar": {"Ar": 1.}, "N2": {"N2": 1.}, "Ar/N2 50:50": {"Ar": .5, "N2": .5}}
    # Validate the base chemistry before replacing any inlet fractions.
    project.model.rotation_pair()
    if project.model.parameters.mode == "ccp":
        raise ValueError("Column power_W specifies source power and cannot set a CCP bias")
    cases = []
    if file is None:
        for name, gas in zip(("ar","n2","mix"), gases.values()):
            for pressure in (10, 20, 50, 100, 200):
                for power in (50, 100, 200, 500, 1000):
                    case = changed(project.model, dict(gas=gas, pressure=pressure, microwave_power=power))
                    cases.append((f"{name}-{pressure}-{power}", None, case))
        return cases
    with open(file, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not {"gas", "pressure_Pa", "power_W"} <= set(names):
            raise ValueError("Rotation CSV requires unique headers including gas, pressure_Pa, power_W")
        for row in reader:
            try:
                if None in row:
                    raise ValueError("Extra fields")
                values = dict(gas=gases[row["gas"]], pressure=float(row["pressure_Pa"]),
                              microwave_power=float(row["power_W"]))
                if not all(math.isfinite(values[k]) for k in ("pressure", "microwave_power")):
                    raise ValueError("Non-finite input")
                case = changed(project.model, values)
                case.rotation_pair()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid rotation case on CSV line {reader.line_num}: "
                                 f"check gas, pressure_Pa, power_W ({exc})") from exc
            cases.append((row.get("original_id") or str(len(cases)+1), row.get("source_group"), case))
    if not cases:
        raise ValueError("No rotation cases")
    return cases


def reversible_sweep(project, file=None, *, progress=None, save_dir=None):
    """Apply reversible rotation to every independent SWP solve up front."""
    from .config import changed

    if project.model.parameters.mode != "swp":
        raise ValueError("The Ar/N2 rotation sweep requires an SWP project")
    # Validate the complete set before the first solve or file write.
    cases = [(key, group, changed(case, {"n2_rotation": "reversible"}))
             for key, group, case in _conditions(project, file)]
    directory = Path(save_dir) if save_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (key, group, case) in enumerate(cases, 1):
        path = directory / f"case-{i:03d}.h5" if directory is not None else None
        r = _solve_case(case, path)
        status = "error" if "error" in r else "passed" if r["ok"] else "failed"
        row = dict(id=key, source_group=group, status=status, **_settings(case),
                   rotation_restart_used=_restarted(r),
                   reversible=r)
        rows.append(row)
        if progress is not None:
            progress(i, len(cases), row)
    return dict(kind="rotation_sweep", n2_rotation="reversible", cases=rows,
                counts={key: sum(x["status"] == key for x in rows) for key in ("passed", "failed", "error")})


def compare_conditions(project, file, *, progress=None):
    """Validate the entire CSV first, then run independent pairs in input order."""
    cases = _conditions(project, file)
    rows = []
    for i, (key, group, case) in enumerate(cases, 1):
        row = dict(id=key, source_group=group, **compare_rotation(case))
        rows.append(row)
        if progress is not None:
            progress(i, len(cases), row)
    return dict(cases=rows, counts={k: sum(c["status"]==k for c in rows)
                                   for k in ("both", "recovered", "regressed", "neither")})
