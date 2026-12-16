"""CCRF argon at fixed fundamental current. Compare to both fluid and kinetic data."""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
from pathlib import Path

import numpy as np

from extraordinaryfem import Project,Result
from extraordinaryfem.rf_fluid import phases
from .pic_benchmark import METHODS,CASES,TABLE6,BASE


def compare(result):
    p=result.model.parameters
    pa=int(p.pressure)
    if pa not in CASES or pa!=p.pressure or p.mode!="rf_fluid":
        raise ValueError("Choose one of the Becker RF argon cases")
    if p.bias_mode!="current" or p.rf_current_density!=TABLE6[pa][0] or p.bias_frequency!=13.56e6:
        raise ValueError("Mismatch of RF current or frequency")
    path=BASE/"reference"/f"argon{pa}.csv"
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in (path.parent/"README.md").read_text(encoding="utf-8"):
        raise ValueError("Argon profile checksum")
    profile=np.loadtxt(path,delimiter=",",skiprows=1)
    x=profile[:,0]
    z=result.series["rf_z"]
    ni=phases(result.series)["rf_ni"].mean(axis=0)
    pred=np.interp(x,z/z[-1],ni)*1.e-15
    s=result.stats
    data=dict(zip(METHODS,profile[:,1:].T))
    data["pic_average"]=profile[:,1:3].mean(axis=1)
    metrics={k:dict(relative_l2=float(np.linalg.norm(pred-y)/np.linalg.norm(y)),
                    peak_error=float(pred.max()/y.max()-1.),
                    integral_error=float(np.trapezoid(pred,x)/np.trapezoid(y,x)-1.))
             for k,y in data.items()}
    return dict(pressure_Pa=pa,source=digest,grid_cells=p.rf_cells,steps=p.rf_samples,
        closure=p.rf_electron_model,ion_transport=p.ion_transport,ion_drag=p.rf_drag,
        ne_avg_m3=s["ne_avg"],seed_m3=p.ne_initial,convergence=result.convergence,power_W=s["bias_power"],
        peak_1e15=float(ni.max()/1.e15),current_A_m2=s["rf_current_amplitude"],
        current_target_A_m2=p.rf_current_density,voltage_V=s["rf_amplitude"],
        current_error=s["rf_current_error"],balance=s["rf_balance_error"],
        particle_balance=s["rf_ion_balance"],ion_arrival_m2s=s["ion_arrival_m2s"],
        comparison=metrics,warning_codes=result.warnings,
        time_s=result.metadata["total_seconds"]),zip([pa]*len(x),x,pred,*profile[:,1:].T)


def benchmark(output=BASE,results=None,load=False):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if results:
        results=Path(results)
        results.mkdir(parents=True,exist_ok=True)
    if load and results is None:raise ValueError("Specify --results")
    cases=[]
    profiles=[]
    for n,nt in [(90,96),(240,320)]:
        for P in CASES:
            m=Project.from_template(f"rf_becker_{P}pa").set_parameters(rf_cells=n,rf_samples=nt)
            path=results/f"becker_{n}_{P}pa.h5" if results else None
            r=Result.load(path) if load else m.solve()
            if r.model!=m.model:raise ValueError(f"Model mismatch {path}")
            if not load and path:r.export(path)
            metric,rows=compare(r)
            print(n,P,metric["convergence"]["converged"],metric["comparison"]["Fluid-DDA53"],flush=True)
            cases.append(metric)
            profiles.extend([n,nt,*row] for row in rows)
    report=dict(reaction_table=r.metadata["chemistry"],calibration=False,
        reference="https://doi.org/10.34711/inptdat.72",
        comparison="Becker et al. Ar, Table 6 current density, same eight-term tables and DDA53 flux. Modified Frost ion mobility, HLL ion outflow and BDF2 differ.",
        cases=cases)
    (output/"rf_fluid.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    with (output/"rf_fluid_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["cells","steps","pressure_Pa","z_over_d","ni_1e15",*METHODS])
        w.writerows(profiles)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--output",type=Path,default=BASE)
    parser.add_argument("--load",action="store_true")
    benchmark(**vars(parser.parse_args()))
