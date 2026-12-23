"""Non-destructive Ar/N2 comparison. Run as python -m validation.convergence_915.

Keep the mesh, gas, solver tolerances and available power identical between arms.
All numbers describe public proxies. No fit to the experimental data is made.
"""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
from extraordinaryfem import Project
from extraordinaryfem.config import ar_n2_physics
from validation import ar_n2_kinetics_benchmark as bench


def cases():
    for name in ("swp_50ohm", "swp_915_ring"):
        for pressure, power, fraction in [(200, 50, .5), (50, 100, 1.), (200, 50, 1.), (10, 500, .1)]:
            for tolerance in (None, .001):
                options = dict(pressure=pressure, microwave_power=power, microwave_reference="net",
                               gas={"N2": fraction, "Ar": 1-fraction} if fraction < 1 else {"N2": 1.})
                if tolerance:
                    options["tolerance"] = tolerance
                if pressure == 10:
                    options["coulomb"] = "ee_ei"
                key = f"{name}_{pressure}_{power}_{fraction}_{tolerance or 'native'}"
                yield key, Project.from_template(name).set_parameters(**options)
    # Longer source-to-wafer distance stresses the weakly heated downstream region.
    yield "swp_long_gap", Project.from_template("swp_50ohm").set_parameters(
        gap=.20, gas={"Ar": .5, "N2": .5}, pressure=200., microwave_power=50.,
        microwave_reference="net", rate_model="local")
    for name in ("kang_2011", "shin_2022", "yasaka_2013"):
        yield name, Project.from_template(name)
    for p in (100, 200):
        yield f"kang_Ar_{p}", Project.from_template("kang_2011").set_parameters(
            pressure=f"{p} mTorr", gas={"Ar": 1.}, size=.006, max_iterations=700)
    yield "singh_2000", bench.build_singh_2000_model(
        pressure_mTorr=30., gas={"N2": 1.}, power_W=400., wall_n_recombination=.20,
        gas_heat=True, size=.006, **ar_n2_physics("validated"))
    for name in ("kang_2011", "swp_50ohm"):
        for p in (2, 3):
            yield f"{name}_hp_{p}T", Project.from_template(name).set_parameters(**ar_n2_physics(
                "high_pressure", pressure=p*133.322368421, gas={"Ar": .5, "N2": .5},
                size=.006, gas_heat=True, max_iterations=650))


def settings(arm):
    if arm == "default":
        return {}
    if arm == "auto":
        return dict(cold_rates="auto", triplet_solver="auto")
    if arm == "grid":
        return dict(settings("000"), kinetic_grid="refined")
    if len(arm) != 3 or set(arm)-set("01"):
        raise ValueError("Expected three binary switches, grid or default")
    cold, rot, block = [x == "1" for x in arm]
    return dict(cold_rates="extended" if cold else "legacy",
                kinetic_grid="refined" if rot else "uniform",
                n2_rotation="reversible" if rot else "forward_only",
                triplet_solver="coupled" if block else "scalar")


def measure(project):
    r = project.solve()
    s = r.stats
    row = dict(converged=r.convergence["converged"], warnings=r.warnings, assessment=r.assessment,
               kinetics=r.metadata.get("ar_n2_kinetics"), coefficients_seconds=r.metadata.get("coefficients_seconds"),
               solve_seconds=r.metadata.get("solve_seconds"))
    for k in ("iterations", "residual", "energy_local_residual", "energy_error", "cost_error",
              "absorbed", "gas_rotation_W", "cost_N2_rotation_W", "triplet_local_residual",
              "triplet_global_residual", "floor_nodes", "floor_absolute_W", "floor_signed_W",
              "triplet_ptc_steps", "triplet_fallbacks", "cold_inventory_fraction"):
        if k in s:
            row[k] = float(s[k])
    if "sheath_domain" in r.metadata:
        row["sheath_iterations"] = r.stats.get("sheath_domain_iterations")
        row["stage_iterations"] = [stage["iterations"] for stage in r.metadata["sheath_domain"]["history"]]
    valid = np.isfinite(r.nodes["Te"]) & (r.nodes["Te"] > 0)
    for k in ("Te", "Tg", "Tv", "ne", "N", "N2", "N2_A", "N2_B", "N2_C",
              "Ar_plus", "N2_plus", "N_plus", "N4_plus", "N3_plus"):
        if k in r.nodes and valid.any():
            a = r.nodes[k][valid]
            row[k] = [float(x) for x in (a.min(), a.mean(), a.max(), a.std())]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--arms", nargs="+", default=["default"])
    ap.add_argument("--filter", default="")
    ap.add_argument("--holdouts", action="store_true")
    args = ap.parse_args()
    import re
    arms = (["".join(x) for x in itertools.product("01", repeat=3)]
            if args.arms == ["all"] else args.arms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        if args.holdouts:
            for case in bench.cases():
                if not re.search(args.filter, case["label"]):
                    continue
                for arm in arms:
                    item, seconds = bench.snapshot(case, settings(arm))
                    item.update(case=case["label"], arm=arm, seconds=round(seconds, 3))
                    print(item["case"], arm, item["converged"], item.get("error", ""), flush=True)
                    print(json.dumps(item, ensure_ascii=False, default=str), file=out, flush=True)
            return
        for key, project in cases():
            if not re.search(args.filter, key):
                continue
            for arm in arms:
                start = time.perf_counter()
                try:
                    row = measure(Project(project.model).set_parameters(**settings(arm)))
                except Exception as exc:
                    row = dict(error=str(exc), converged=False)
                row.update(case=key, arm=arm, seconds=round(time.perf_counter()-start, 3))
                print(key, arm, row["seconds"], row.get("error", row.get("iterations")),
                      row["converged"], row.get("energy_local_residual"), flush=True)
                print(json.dumps(row, ensure_ascii=False, default=str), file=out, flush=True)


if __name__ == "__main__":
    main()
