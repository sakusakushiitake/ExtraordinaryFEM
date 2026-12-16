"""Independent comparison of generalized electron moment fluxes in 1D CCRF."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project, Result
from .rf_fluid import BASE, METHODS, CASES, compare


def run_case(pressure, n, nt, density, results, load=False):
    m = Project.from_template(f"rf_becker_{pressure}pa").set_parameters(
        rf_cells=n, rf_samples=nt, rf_electron_model="ddan", rf_stretch=.75,
        rf_step_refinement=5, rf_closure_density=density,
        rf_energy_floor=300.*density, rf_max_newton=20)
    file = results/f"ddan_{pressure}_{n}_{nt}_{density:.1e}.h5"
    if load:
        r = Result.load(file)
        if r.model != m.model:
            raise ValueError(f"Input mismatch {file}")
    else:
        r = m.solve()
        r.export(file)
    data, rows = compare(r)
    data.update(closure_density_m3=density, energy_floor_m_s=300.*density,
                max_artificial_flux_W_m2=r.stats["rf_max_regularization_W_m2"],
                subdivisions=r.stats["rf_refinements"], max_depth=r.stats["rf_max_depth"])
    print(pressure, n, nt, density, r.convergence["converged"],
          data["comparison"]["Fluid-DDAn"], flush=True)
    return data, [[n,nt,density,*row] for row in rows]


def benchmark(output=BASE, results=Path(".cache/ddan"), load=False):
    results.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    profiles = []
    for n,nt,density in [(120,144,1.e11), (120,144,1.e12), (240,320,1.e11)]:
        for pressure in CASES:
            data,rows = run_case(pressure,n,nt,density,results,load)
            cases.append(data)
            profiles.extend(rows)
    report = dict(reference="https://doi.org/10.34711/inptdat.72",
        comparison="Becker et al., Table 6. DDAn with regularized mean energy transport. Modified Frost mobility and HLL ion outflow.",
        calibration=False, cases=cases)
    (output/"ddan.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    with (output/"ddan_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["cells","steps","closure_density_m3","pressure_Pa","z_over_d","ni_1e15",*METHODS])
        w.writerows(profiles)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(".cache/ddan"))
    parser.add_argument("--output",type=Path,default=BASE)
    parser.add_argument("--load",action="store_true")
    benchmark(**vars(parser.parse_args()))
