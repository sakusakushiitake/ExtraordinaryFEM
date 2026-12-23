"""Paired longitudinal-wave comparisons on frozen and re-equilibrated SWP loads."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .config import Strict, changed
from .refinement import integrals, profile_change


CLOSURES = {"local": (0, 0), "isothermal": (1, 0), "adiabatic": (3, 0),
            "kinetic4": (3, 4), "kinetic8": (3, 8), "kinetic10": (3, 10)}
FLUXES = ("ion_flux", "N_flux", "O_flux", "H_flux","SiH3_flux")
PRIMARY = ("absorbed", "incident", "ne_avg", "Te_max", *FLUXES)
DIAGNOSTICS = ("incident", "absorbed", "reflected", "phase_mixing_W", "collisional_mw_W",
               "pressure_redistribution_W", "pressure_coarse_fraction", "pressure_global_error",
               "wave_modulation_max", "em_error", "wave_transfer_error", "ne_avg", "Te_max",
               "Te_volume_average", "alpha_inventory", "O_avg",
               "resonance_unresolved_fraction", "resonance_width", "resonance_segments")


class WaveSensitivity(Strict):
    closures: tuple[str, ...] = tuple(CLOSURES)
    references: tuple[Literal["incident", "absorbed"], ...] = ("incident", "absorbed")
    coupled: bool = True
    levels: int = Field(default=1, ge=0, le=7)
    verify_grid: bool = True
    check_seed: bool = True

    @model_validator(mode="after")
    def valid(self):
        if not self.references or len(set(self.references)) != len(self.references):
            raise ValueError("Choose distinct power references")
        if not self.closures or self.closures[0] != "local" or len(self.closures) < 2:
            raise ValueError("Start with local and include at least one pressure response")
        if set(self.closures)-CLOSURES.keys() or len(set(self.closures)) != len(self.closures):
            raise ValueError("Unknown or duplicate wave closure")
        return self


def settings(closure):
    gamma, poles = CLOSURES[closure]
    return dict(wave_pressure=gamma, pressure_poles=poles, tm_basis="radial")


def describe(result):
    s = result.stats
    series = result.series
    a = result.assessment
    values = {k: float(s[k]) for k in DIAGNOSTICS if k in s}
    if "resonance_area" in series and series["resonance_area"].sum() > 0:
        for k in ("r", "z"):
            values["resonance_"+k+"_m"] = float(np.average(series["resonance_"+k],
                                                          weights=series["resonance_area"]))
    for k in FLUXES:
        if k in series:
            u = result.wafer.uniformity(k)
            values[k] = float(u["mean"])
            if u["cv"] is not None:
                values[k+"_cv"] = float(u["cv"])
    if "q_mw" in result.cells:
        x, vol = integrals(result.mesh)
        power = vol*result.cells["q_mw"]
        if power.sum() > 0:
            for j, k in enumerate(("r", "z")):
                values["heat_"+k+"_m"] = float(np.average(x[:, :, j].mean(axis=1), weights=power))
            if "wave_modulation" in result.nodes and "wave_marks" not in series:
                strong = result.nodes["wave_modulation"][result.mesh.triangles].max(axis=1) > .2
                values["strong_heat_fraction"] = float(power[strong].sum()/power.sum())
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite wave diagnostic")
    issues = set(a["excluded_warnings"])
    if not a["numerical_converged"] or result.convergence.get("extinct"):
        issues.add("no_sustained_solution")
    if a["conservation_passed"] is not True:
        issues.add("conservation")
    if values.get("pressure_coarse_fraction", 0) > .01:
        issues.add("longitudinal_resolution")
    if values.get("wave_modulation_max", 0) > .2:
        issues.add("wave_nonlinear")
    if abs(values.get("pressure_global_error", 0)) > .005:
        issues.add("pressure_balance")
    if "resonance_thin" in result.warnings:
        issues.add("resonance_thin")
    return dict(values=values, mesh=result.mesh.digest, nodes=int(s.get("wave_nodes", len(result.mesh.points))),
                converged=bool(a["numerical_converged"]), conservation=a["conservation_passed"],
                iterations=int(result.convergence.get("iterations") or 0),
                warnings=sorted(set(result.warnings)), issues=sorted(issues))


def relative(a, b):
    """Signed change with respect to the first solution. Zero has no relative change."""
    return {k: (b[k]-v)/abs(v) for k, v in a.items() if k in b and v != 0.}


def compare(a, b, first, second):
    delta = relative(first["values"], second["values"])
    profile = {key: profile_change(a, b, key) for key in FLUXES
               if key in a.series and key in b.series}
    return dict(relative=delta, profile_L2=profile)


def classify(effect, uncertainty, issues):
    if effect is None or uncertainty is None or issues or abs(effect) <= uncertainty:
        return "unresolved"
    return "small" if abs(effect) < .05 else "medium" if abs(effect) < .15 else "large"


def assess(row, local, coarse=None, coarse_local=None):
    """Separate model contrast from the change in that contrast with mesh."""
    issues = set(row["issues"] + local["issues"])
    if not coarse or not coarse_local:
        issues.add("grid_unverified")
    else:
        issues.update(coarse["issues"] + coarse_local["issues"])
        for record in (row, local):
            grid = record.get("grid", {})
            if any(abs(v) > .02 for k, v in grid.get("relative", {}).items() if k in PRIMARY):
                issues.add("grid_integral")
            if any(v > .05 for v in grid.get("profile_L2", {}).values()):
                issues.add("grid_profile")
    row["issues"] = sorted(issues)
    changes = relative(local["values"], row["values"])
    prior = relative(coarse_local["values"], coarse["values"]) if coarse and coarse_local else {}
    row["effect"] = {}
    for k in PRIMARY:
        if k not in changes:
            continue
        uncertainty = None
        if k in prior and "grid" in row and "grid" in local:
            uncertainty = max(abs(changes[k]-prior[k]),
                              abs(row["grid"]["relative"].get(k, 0.)),
                              abs(local["grid"]["relative"].get(k, 0.)))
        row["effect"][k] = dict(relative=changes[k], uncertainty=uncertainty,
                                band=classify(changes[k], uncertainty, issues))


def run(project, spec, progress=None, initial=None):
    """The incident local solution defines the target W for absorbed-power pairs."""
    from .project import Project

    model = project.model
    p = model.parameters
    if p.wave_response!="linear":
        raise ValueError("Start a paired linear wave study with wave_response='linear'")
    if p.mode != "swp" or p.microwave_reference != "incident" or p.microwave_power <= 0:
        raise ValueError("Start wave sensitivity from a positive incident-power SWP project")
    if p.matching == "automatic":
        raise ValueError("Turn off automatic matching or specify fixed matching for a paired study")
    if p.electron_wave_refinements:
        raise ValueError("Disable electron trajectory mesh refinement for paired studies")
    rows = []
    report = dict(schema="wave-sensitivity-v1", config=spec.model_dump(mode="json"),
                  input=model.model_dump(mode="json"), rows=rows, experimentally_validated=False,
                  recommendation_eligible=False)
    base = Project(changed(model, dict(**settings("local"), wave_refinements=0,wave_pressure_levels=0))).solve(initial=initial)
    if initial is not None:
        report["initialization"] = base.metadata.get("initialization")
    report["source"] = describe(base)
    if (not report["source"]["converged"] or not report["source"]["conservation"]
            or base.convergence["extinct"] or base.stats.get("absorbed", 0) <= 0):
        report["error"] = "No converged, balanced and sustained local reference"
        return report
    targets = {"incident": p.microwave_power, "absorbed": base.stats["absorbed"]}
    report["targets_W"] = targets
    levels = [spec.levels, spec.levels+1] if spec.verify_grid else [spec.levels]
    # Independent transport-grid and seed checks are performed on the local branch.
    source_issues = set(report["source"]["issues"])
    if spec.check_seed:
        for key, overrides in (("seed", {"ne_initial": .5*p.ne_initial}),
                               ("transport", {"size": model.mesh.size*.75})):
            try:
                other = Project(changed(base.model, overrides)).solve()
                info = describe(other)
                diff = compare(base, other, report["source"], info)
                report[key] = dict(**info, **diff)
                if (not info["converged"] or info["conservation"] is not True
                        or any(abs(v) > .02 for k, v in diff["relative"].items() if k in PRIMARY)
                        or any(v > .05 for v in diff["profile_L2"].values())):
                    source_issues.add(key+"_sensitivity")
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                report[key] = dict(error=str(exc))
                source_issues.add(key+"_failed")
    else:
        source_issues.add("branch_unverified")

    # Mark once per depth on a pressure-sensitive load. Every closure at
    # that depth then uses identical coordinates and the same effective Te.
    grids = []
    anchor = "kinetic4" if "kinetic4" in spec.closures else "adiabatic"
    def focus(depth):
        # Use the same marking sequence on every shared level, including
        # the extra level used to measure spatial error.
        return max(0,depth-(p.wave_refinements-p.wave_pressure_levels)) if p.wave_pressure_levels else 0
    for depth in levels:
        try:
            grids.append(base.wave_solution(**settings(anchor), additional_levels=depth,
                                            wave_pressure_levels=focus(depth)) if depth else base)
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            # Keep independent coupled comparisons even when a fixed-load
            # grid could not be constructed within the source mesh budget.
            grids.append(str(exc))
    for mode in (("frozen", "coupled") if spec.coupled else ("frozen",)):
        for reference in spec.references:
            common = dict(microwave_power=targets[reference], microwave_reference=reference)
            local = {}
            for closure in spec.closures:
                prev = prev_info = None
                for depth, grid in zip(levels, grids):
                    label = dict(mode=mode, reference=reference, closure=closure, levels=depth)
                    if progress:
                        progress(label)
                    try:
                        opts = common | settings(closure)
                        if mode == "frozen":
                            if isinstance(grid, str):
                                raise ValueError("Common grid failed: "+grid)
                            r = grid.wave_solution(**opts)
                        elif closure == "local" and depth == 0 and reference == "incident":
                            r = base
                        else:
                            if {"O2","He","H2","SiH4"} & p.gas.keys():
                                # The gas-specific drivers assemble on the transport mesh. For a
                                # coupled grid check refine the physical grid itself.
                                overrides = dict(size=model.mesh.size*.75**depth,wave_refinements=0)
                                label["grid_type"] = "transport"
                            else:
                                overrides = dict(wave_refinements=depth,
                                                 wave_pressure_levels=0 if closure=="local" else focus(depth))
                            q = Project(changed(model, opts | overrides))
                            r = q.solve(initial=base)
                        row = label | describe(r)
                        row["issues"] = sorted(set(row["issues"]) | source_issues)
                        if mode == "frozen" and "wave_budget" in grid.warnings:
                            row["issues"].append("wave_budget")
                        if prev is not None:
                            row["grid"] = compare(prev, r, prev_info, row)
                            if row["nodes"] <= prev_info["nodes"]:
                                row["issues"].append("no_refinement")
                        if closure == "local":
                            local[depth] = (r, row)
                        elif depth in local:
                            ref, ref_info = local[depth]
                            if all(x["converged"] and x["conservation"] for x in (ref_info, row)):
                                row["contrast"] = compare(ref, r, ref_info, row)
                                if depth == levels[-1]:
                                    coarse = local.get(levels[0]) if spec.verify_grid else None
                                    assess(row, ref_info, prev_info, coarse[1] if coarse else None)
                            else:
                                row["issues"].append("invalid_pair")
                        else:
                            row["issues"].append("missing_local")
                        prev, prev_info = r, row
                    except (RuntimeError, ValueError, ArithmeticError) as exc:
                        row = dict(**label, error=str(exc), issues=["failed"])
                        prev = prev_info = None
                    rows.append(row)
    return report
