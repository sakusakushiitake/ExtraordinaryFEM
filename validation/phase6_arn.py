"""Conditional Ar-N screening in frozen chambers, independent of the phase 5 files."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

from extraordinaryfem import ArNRates, Project, Result


def scenarios():
    # Not nominal coefficients. Vary one association rate across decades and
    # compare to a case with loss channels and to a second momentum model.
    yield "reference", ArNRates()
    for k in (1e-45, 1e-43, 1e-41):
        yield f"k{k:.0e}", ArNRates(arn2_assoc_m6_s=k)
    yield "loss", ArNRates(arn2_assoc_m6_s=1e-43, arn2_plus_dr_m3_s=1e-13,
                            arn2_break_m3_s=1e-17, arn2_to_arn_s=1.e3,
                            arn_plus_dr_m3_s=1e-13)
    yield "mobility", ArNRates(arn2_assoc_m6_s=1e-43, momentum_m2=5e-19)
    yield "window", ArNRates(arn_plus_cross_section_m2=1e-19)


def cases():
    for shape in ("swp_50ohm", "kang_2011"):
        for pressure, fraction in ((10., .1), (30., .5), (60., .5), (2*133.322368421, .5),
                                   (2*133.322368421, .9), (3*133.322368421, .5)):
            yield shape, pressure, fraction


def solve_case(shape, pressure, fraction):
    p = Project.from_template(shape).with_ar_n2_physics(
        "high_pressure", pressure=pressure, gas={"Ar": 1-fraction, "N2": fraction}, size=.006,
        max_iterations=800, gas_heat=True, cold_rates="extended", triplet_solver="coupled",
        compute_device="cpu", vibration_products=True)
    return p.solve()


def study(r):
    cases = {}
    for label, rates in scenarios():
        try:
            rec = r.screen_arn(rates)
            cases[label] = {key:rec[key] for key in (
                "transport_verified", "critical_arn2_association_m6_s", "wafer_ion_ratio",
                "added_ion_ratio", "electron_dr_ratio", "charge_inventory_ratio", "feedback_required")}
            if label == "reference":
                cases[label].update(threshold_5pct=rec["threshold_5pct"], unknown_formation=rec["unknown_formation"],
                                    residuals=rec["residuals"], volume_mean_m3=rec["volume_mean_m3"])
        except (RuntimeError, ValueError) as exc:
            cases[label] = dict(transport_verified=False, error=str(exc))
    return dict(source=r.origin(), warnings=r.warnings, assessment=r.assessment,
                cases=cases, baseline_wafer_s=float(r.series["area"]@r.series["ion_flux"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    data = dict(schema="phase6-arn-v1", scenarios={k:v.model_dump(exclude_none=True) for k,v in scenarios()},
                experimentally_validated=False, recommendation_eligible=False,
                assumptions="Frozen background. Only the reference uses no hypothetical formation coefficients.",
                rows=[])
    for number, case in enumerate(cases()):
        file = dest/f"arn-{number:02d}.h5"
        row = dict(template=case[0], pressure_Pa=case[1], N2=case[2])
        try:
            if args.reuse and file.exists():
                r = Result.load(file)
                if (abs(r.model.parameters.pressure-case[1]) > 1e-6
                    or r.model.parameters.gas["N2"] != case[2] or
                    r.model.name != Project.from_template(case[0]).model.name):
                    raise ValueError("Stored result has different operating conditions")
            else:
                r = solve_case(*case)
                r.export(file)
            if r.assessment["numerical_converged"] and r.assessment["conservation_passed"]:
                row.update(study(r))
            else:
                row.update(error="invalid baseline", assessment=r.assessment, warnings=r.warnings)
        except (RuntimeError, ValueError) as exc:
            row.update(error=str(exc))
        data["rows"].append(row)
        print(number, case, row.get("error") or row["cases"]["reference"], flush=True)
        (dest/"arn.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
