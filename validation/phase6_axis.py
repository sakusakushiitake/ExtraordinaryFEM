"""One-port 915 MHz R-Z harmonic response and absorbed-power continuation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Result, Project
from extraordinaryfem.axis_harmonics import AxisStudy, AxisResponse
from extraordinaryfem.refinement import profile_change


def compare_grid(source):
    rows = []
    for level in (0, 1, 2, 3):
        carrier = source.wave_solution(wave_pressure=3., pressure_poles=0,
                                       tm_basis="radial", additional_levels=level)
        for h in (3,5):
            system = AxisResponse(carrier, AxisStudy(harmonics=h))
            for scale in (.01, .1, .25, .5, 1.):
                system.spec.field_scale = scale
                ref, _ = system.solve(nonlinear=False)
                row, _ = system.solve()
                projected = carrier.stats["absorbed"]*scale**2
                error = abs(ref["absorbed_W"]/projected-1.)
                if error > 1.e-8 or ref["charge_error"] > 1.e-9:
                    raise RuntimeError("Carrier normalization or neutrality failed")
                rows.append(dict(level=level,harmonics=h,carrier_W=projected,projection_error=error,
                                 carrier_warnings=carrier.warnings,**row))
                print(level,h,scale,row["converged"],row.get("power_error"),flush=True)
    return rows


def case(power, size=.005, order=5):
    return Project.from_template("swp_50ohm").set_parameters(
        size=size, pressure=10., gas={"Ar":.9, "N2":.1}, microwave_power=power,
        microwave_reference="absorbed", coherent=True, inner_power_fraction=1., tm_basis="radial",
        wave_pressure=3., wave_response="nonlinear", wave_harmonics=order,
        max_iterations=800, compute_device="cpu")


def snapshot(r):
    s = r.stats
    result = dict(converged=r.convergence["converged"], warnings=r.warnings,
                  conservation=r.assessment["conservation_passed"],
                  recommendation_eligible=r.assessment["recommendation_eligible"],
                  iterations=r.convergence["iterations"], reason=r.metadata["nonlinear_swp"]["reason"])
    if result["converged"] and result["conservation"]:
        for k in ("ne_avg","Te_max","Tg_max","nonlinear_peak_modulation","nonlinear_heat_residual",
                  "nonlinear_field_scale","nonlinear_power_error","nonlinear_discarded","absorbed",
                  "nonlinear_passes","pressure_coarse_fraction"):
            result[k] = float(s[k])
        for k in ("N_flux","ion_flux"):
            result[k] = r.wafer.uniformity(k)["mean"]
        result["spectrum"] = r.series["nonlinear_density_peak"].tolist()
        if result["recommendation_eligible"]:
            raise AssertionError("Research-only response")
        if abs(result["absorbed"]/r.model.parameters.microwave_power-1) > 1.e-8:
            raise AssertionError("Absorbed power mismatch")
    return result


def sweep(dest):
    rows = []
    rising = {}
    for branch, powers in (("up", (100,200,300,400)), ("down", (400,300,200,100))):
        initial = None
        for power in powers:
            row = dict(pressure=10.,power=power,branch=branch,continued=initial is not None)
            try:
                r = case(power).solve(initial=initial)
                data = snapshot(r)
                row.update(data)
                initial = r if data["converged"] and data["conservation"] else None
                if initial:
                    r.export(dest/f"feedback-{branch}-{power}.h5")
                    if branch == "up":
                        rising[power] = r
                    elif power in rising:
                        row["profile_L2"] = {k:profile_change(rising[power], r, k) for k in ("ion_flux","N_flux")}
                        row["relative_ne"] = float(r.stats["ne_avg"]/rising[power].stats["ne_avg"]-1.)
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row.update(error=str(exc), converged=False)
                initial = None
            rows.append(row)
            print(branch,power,row.get("converged"),row.get("reason"),row.get("error"),flush=True)
            (dest/"feedback.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Run fixed carrier checks only")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.source:
        results = compare_grid(Result.load(args.source))
        (args.output/"axis.json").write_text(json.dumps(results, allow_nan=False),encoding="utf-8")
    else:
        sweep(args.output)
