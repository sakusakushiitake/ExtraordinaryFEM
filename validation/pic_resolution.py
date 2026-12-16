"""Convergence and sensitivity matrix for the 25 mm pure-argon reference.

Run with python -m validation.pic_resolution .cache/r2base .cache/r2fine
.cache/r2split .cache/r2ion .cache/r2seed (reference resolution first).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from extraordinaryfem import Result
from .pic_benchmark import BASE,SCALARS,compare

def values(r:Result):
    run,rows=compare(r)
    param=run["parameters"]
    data=np.asarray(list(rows))
    profile=data[:,2]
    ref1,ref2=data[:,3],data[:,4]
    obs=run["pic_average"]
    s=run["stats"]
    v=dict(pressure_Pa=run["pressure_Pa"],revision=run["chemistry"]["revision"],
       splitting=param["pic_splitting"],ion_fit=param["pic_ion_fit"],
       seed=param["random_seed"],particles=param["pic_particles"],
       cells=param["pic_cells"],steps=param["pic_steps"],cycles=param["pic_cycles"],
       average=param["pic_average"],ion_stride=param["pic_ion_stride"],
       converged=run["convergence"]["converged"],warnings=" ".join(run["warnings"]),
       L2_vs_PIC_average=obs["relative_l2"],peak_vs_average=obs["peak_error"],
       integral_vs_average=obs["integral_error"],
       L2_between_reference_codes=np.linalg.norm(ref1-ref2)/np.linalg.norm(.5*(ref1+ref2)),
       asymmetry_L2=np.linalg.norm(profile-profile[::-1])/np.linalg.norm(profile),
       current_Am2=s[SCALARS[0]],peak_ni_m3=s[SCALARS[1]],ion_flux_m2s=s[SCALARS[2]],
       current_error=run["table_6"][SCALARS[0]]["relative_error"],
       flux_error=run["table_6"][SCALARS[2]]["relative_error"],
       particle_error=s["particle_error"],energy_error=s["energy_error"],
       omega_dt=s["pic_omega_dt"],dz_over_debye=s["pic_dz_over_debye"],
       population_drift=s["pic_population_drift"],seconds=s["core_seconds"])
    return v,profile

def report(dirs,output):
    base={}
    results=[]
    for j,d in enumerate(dirs):
        candidates=sorted(d.glob("pic_ar_*pa.h5"))
        if not candidates:raise FileNotFoundError(f"No saved Becker et al. cases in {d}")
        for path in candidates:
            v,w=values(Result.load(path))
            p=v["pressure_Pa"]
            if j==0:base[p]=(v,w)
            a,b=base[p]
            v.update(profile_change_vs_first=np.linalg.norm(w-b)/np.linalg.norm(b),
                     current_change_vs_first=v["current_Am2"]/a["current_Am2"]-1,
                     flux_change_vs_first=v["ion_flux_m2s"]/a["ion_flux_m2s"]-1)
            print(d.name,p, f'{100*v["L2_vs_PIC_average"]:.3f}%',v["warnings"])
            results.append(v)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    return results

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results",nargs="+",type=Path)
    ap.add_argument("--output",type=Path,default=BASE/"pic_resolution.csv")
    args=ap.parse_args()
    report(args.results,args.output)

if __name__=="__main__":main()
