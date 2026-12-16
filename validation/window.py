"""Same-CPU measurement of a two-load 2 GHz launcher sweep.

Use validation.tuning first or supply --results pointing at its two HDF5
loads. Imports, reference HDF5 reads and input validation are outside the
timer. Both paths include interpolation, all meshing, solves and heating
integrals. The window cache is rebuilt for every independent repetition.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np

from .tuning import CASES
from .performance import peak,machine_info
from .coupled import BASE

def trial(results,kind,n,h):
    from extraordinaryfem import Result
    from extraordinaryfem.launcher import LauncherStudy,FrozenLoad,WindowResponse,_project,_full
    from extraordinaryfem.config import changed
    fixed=[Result.load(results/(name+".h5")) for name in CASES]
    candidate=json.loads((BASE/"launcher_2.json").read_text(encoding="utf8"))
    study=LauncherStudy.model_validate(candidate["study"])
    model=_project(study.model)
    for inp,row in zip(fixed,candidate["loads"]):
        if row["mesh_hash"]!=inp.mesh.digest:raise ValueError("Incorrect input mesh")
    rows=[]
    times=[]
    start=perf_counter()
    profiles=[FrozenLoad(study.model,r) for r in fixed]
    if kind=="window":
        w=WindowResponse(study.model,profiles,size_mm=h,target_radius_mm=study.target_radius_mm)
    init=perf_counter()-start
    for c in candidate["candidates"][:n]:
        t=perf_counter()
        if kind=="window":
            response=w.screen(changed(model,c["parameters"]).geometry,size_mm=h)
        else:
            _,response=_full(study,model,profiles,c["parameters"],h)
        rows.append([[v[key] for key in ("absorption","worst_absorption","radial_fraction","coupling")] for v in response])
        times.append(perf_counter()-t)
    return dict(seconds=perf_counter()-start,setup=init,median_candidate=statistics.median(times),
                peak_rss_bytes=peak(),values=rows,window=w.stats if kind=="window" else None)

def benchmark(results,n,h,reps,output):
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    raw={"window":[],"direct":[]}
    for j in range(reps):
        for name in list(raw)[::1 if j%2==0 else -1]:
            r=subprocess.run([sys.executable,"-m","validation.window","--child",name,
                "--results",str(results),"--n",str(n),"--h",str(h)],check=True,
                env=env,text=True,encoding="utf8",stdout=subprocess.PIPE)
            row=json.loads(r.stdout)
            raw[name].append(row)
            print(j+1,name,row["seconds"],row["peak_rss_bytes"],flush=True)
    values={}
    med={}
    for name,rows in raw.items():
        values[name]=np.array(rows[0]["values"])
        for row in rows:
            if not np.allclose(row.pop("values"),values[name],atol=1.e-10,rtol=1.e-10):
                raise RuntimeError("Repetition mismatch")
        med[name]={key:statistics.median(r[key] for r in rows)
            for key in ("seconds","peak_rss_bytes","median_candidate","setup")}
    diff=np.abs(values["window"]-values["direct"])
    rel=diff[:,:,:2]/values["direct"][:,:,:2]
    checks=bool(rel.max()<=.03 and diff[:,:,2:].max()<=.03)
    report=dict(machine=machine_info(),omp_threads=1,blas_threads=1,upper_mm=h,lower_mm=h,
        candidates=n,loads=2,repetitions=reps,raw=raw,medians=med,scope="internal",
        error_check=checks,criteria="Relative differences <=3% in absorption and worst absorption. Absolute differences <=0.03 in radial fraction and cross-coupling.",
        max_relative_heating_error=float(rel.max()),max_absolute_difference=diff.max(axis=(0,1)).tolist(),
        columns=["absorption","worst_absorption","radial_fraction","coupling"],data={k:x.tolist() for k,x in values.items()},
        speedup=med["direct"]["seconds"]/med["window"]["seconds"] if checks and reps>=5 else None,
        peak_memory_ratio=med["window"]["peak_rss_bytes"]/med["direct"]["peak_rss_bytes"] if checks and reps>=5 else None,
        limits="Same nominal spacing with distinct meshes and fixed plasma. Includes setup, excludes HDF5 and imports. No coupled or external speed claim.")
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for key in ("speedup","peak_memory_ratio","max_relative_heating_error","max_absolute_difference"):
        print(key,report[key])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    p.add_argument("--n",type=int,default=48,choices=range(1,55))
    p.add_argument("--h",type=float,default=2.)
    p.add_argument("--reps",type=int,default=5)
    p.add_argument("--output",type=Path,default=BASE/"window.json")
    p.add_argument("--child",choices=["window","direct"])
    args=p.parse_args()
    if args.child:
        print(json.dumps(trial(args.results,args.child,args.n,args.h),allow_nan=False))
    else:benchmark(args.results,args.n,args.h,args.reps,args.output)
