"""Static multiplicity under continuation in nominal element size, SWP 915 MHz."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project,Result
from .branches import HERE, metrics, specification

ROUTES = {
    "up": (6.,.075,[5.,4.,3.,2.,1.5,1.25]),
    "dn": (3.,.12,[4.,5.,6.,3.,2.,1.5,1.25]),
}


def run(out=HERE,results=Path(".cache/branches"),load=False):
    out.mkdir(parents=True,exist_ok=True)
    results.mkdir(parents=True,exist_ok=True)
    points=[]
    profiles=[]
    solutions={}
    for tag,(start,relax,steps) in ROUTES.items():
        trial=Project(specification(start*.001).model).set_parameters(
            relaxation=relax,tolerance=.0002,max_iterations=550)
        path=results/("vibtch0.h5" if tag=="up" else "vibtch5.h5")
        seed=Result.load(path) if load else trial.solve()
        if not load:seed.export(path)
        if seed.model!=trial.model or not seed.convergence["converged"]:
            raise RuntimeError(f"Initialization mismatch: {path}")
        r=seed
        for h in steps:
            if h==start:
                r=seed
                continue
            model=specification(h*.001).model
            path=results/f"vibbranch{tag}_{h}.h5"
            r=Result.load(path) if load else Project(model).solve(initial=r)
            if not load:r.export(path)
            if r.model!=model or not r.convergence["converged"]:
                raise RuntimeError(f"Result mismatch: {path}")
            row=metrics(len(points),r)
            row.update(path=tag,seed_mm=start,size_mm=h)
            points.append(row)
            solutions[tag,h]=r
            print(tag,h,row["absorbed_W"],row["dc_V"])
            for radius,ion,atom in zip(r.wafer["r"],r.wafer["ion_flux"],r.wafer["N_flux"]):
                profiles.append([row["index"],h,radius,ion,atom])
    comparison=[]
    for h in (5.,4.,2.,1.5,1.25):
        a,b=solutions["up",h],solutions["dn",h]
        if a.mesh.digest!=b.mesh.digest:
            raise RuntimeError("Each pair must have identical final meshes")
        delta={k:float(abs(a.stats[k]-b.stats[k])/max(abs(a.stats[k]),abs(b.stats[k]))) for k in ("ne_avg","absorbed","dc_bias")}
        for k in ("ion_flux","N_flux"):
            x,y=a.wafer[k],b.wafer[k]
            delta[k]=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),np.linalg.norm(y)))
        comparison.append(dict(size_mm=h,relative_difference=delta))
    doc=dict(cases=points,pairs=comparison,
             routes_mm=ROUTES,caveat="Continuation in resolution. The 3 mm starting point is reused before going to 2 mm. No dynamic stability inferred.")
    (out/"branch_mesh.json").write_text(json.dumps(doc,indent=2)+"\n",encoding="utf8")
    np.savetxt(out/"branch_mesh_profiles.csv",profiles,delimiter=",",header="index,h_mm,r_m,ion_flux_m-2s-1,N_flux_m-2s-1",comments="")
    return doc


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--load",action="store_true")
    arg.add_argument("--out",type=Path,default=HERE)
    arg.add_argument("--results",type=Path,default=Path(".cache/branches"))
    run(**vars(arg.parse_args()))
