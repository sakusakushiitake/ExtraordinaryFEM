"""Shape-only comparisons with digitized 391.4 nm proxies. No emission or apparatus fit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project

BASE = Path(__file__).resolve().parent / "reference"


def comparison(name, mtorr):
    kimura = name == "kimura_2010"
    observable = "N2plus_rel_I391_over_ne" if kimura else "N2plus_rel_I391"
    template = "kang_2011" if kimura else "swp_50ohm"
    power = 200 if kimura else 500
    with (BASE / (name+".csv")).open(encoding="utf-8-sig") as source:
        points = [x for x in csv.DictReader(source) if x["observable"] == observable
                  and float(x["pressure_mTorr"]) == mtorr]
    rows = []
    for x in points:
        ar = float(x["Ar_fraction"])
        row = dict(Ar=ar, observed=float(x["value"]), figure=x["source_loc"])
        level = "full" if kimura else "high_pressure"
        p = Project.from_template(template).with_ar_n2_physics(
            level, pressure=f"{mtorr} mTorr", gas={"Ar": ar, "N2": 1-ar},
            microwave_power=power, gas_heat=True, size=.006, max_iterations=800,
            cold_rates="extended", triplet_solver="coupled",
            vibration_products=not kimura, compute_device="cpu")
        try:
            r = p.solve()
            a = r.assessment
            row.update(converged=a["converged"], conserved=a["balances"]["passed"],
                       warnings=r.warnings, iterations=r.convergence["iterations"])
            if row["converged"] and row["conserved"] and not a["warnings"]["numerical_invalid"] and not r.convergence["extinct"]:
                nodes = r.mesh.kernel.gas_nodes
                vol = np.asarray(r.mesh.kernel.volumes)
                n2p = float(np.average(r.nodes["N2_plus"][nodes], weights=vol))
                ne = r.stats["ne_avg"]
                row.update(N2plus=n2p, ne=ne, proxy=n2p if kimura else n2p/ne)
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            row["error"] = str(exc)
        rows.append(row)
        print(name, mtorr, ar, row.get("proxy", row.get("error", "rejected")), flush=True)
    valid = [x for x in rows if "proxy" in x]
    info = dict(reference=name, observable=observable, pressure_mTorr=mtorr,
                template=template, power_W=power, level=level, size_m=.006,
                proxy="volume_mean_N2plus" if kimura else "integral_N2plus/integral_ne",
                assumptions=("Kang ICP surrogate geometry. No collisional-radiative model."
                             if kimura else "915 MHz SWP surrogate, 500 W incident assumed. Experimental ne not imposed."),
                valid=len(valid), rows=rows)
    if len(valid) >= 3:
        observed = np.array([x["observed"] for x in valid])
        proxy = np.array([x["proxy"] for x in valid])
        if min(observed.max(), proxy.max()) > 0:
            obs, pred = observed/observed.max(), proxy/proxy.max()
            info["normalized_shape_L2"] = float(np.linalg.norm(pred-obs)/np.linalg.norm(obs))
            for row, x, y in zip(valid, obs, pred):
                row.update(normalized_observation=float(x), normalized_proxy=float(y))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = dict(schema="phase5-shape-v1", experimentally_validated=False, comparisons=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, pressure in (("kimura_2010", 30), ("kimura_2010", 110),
                           ("henriques_2002", 500), ("henriques_2002", 2000)):
        report["comparisons"].append(comparison(name, pressure))
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
