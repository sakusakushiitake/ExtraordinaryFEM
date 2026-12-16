"""Rebuild or inspect the two-frequency launcher screen and coupled finalists.

The driven 2 GHz cases use independent 250 W sources. Absolute dimensions of
the launchers are design assumptions. No experimental calibration is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project,Result
from extraordinaryfem.launcher import LauncherSpace

from .coupled import BASE,save,profile,summary

START=[58.25,206.5,151.5,11.,10.25,5.25,0.,11.,2.5]
SECOND=[62.75,206.75,151.5,11.,10.,5.,0.,11.,2.5]
CASES=("ghz_tx0_2","ghz_gas0")
THREE=LauncherSpace(slots_mm=[(35.,83.),(90.,124.),(160.,217.)],
    divider_mm=(126.,161.),width_mm=(7.,24.),lower_height_mm=(4.,20.),
    upper_height_mm=(4.,20.),center_mm=(8.,19.))
STUDIES={
    1:dict(generations=72,population=8,finalists=48,start_mm=START,coarse_mm=3.4,fine_mm=2.),
    2:dict(generations=84,population=8,space=THREE,seed=999,finalists=54,coarse_mm=3.5,fine_mm=2.,
           target_inner_absorption=.28,target_radius_mm=137.)
}


def decode(x):
    # Fixed starting geometries of the two reference loads.
    a,b,c,d,e,f,g,l,r=x
    ratio=np.exp(50/59.9584916)
    y=ratio*l+r
    return dict(slot_radii=[a*.001,b*.001],divider=c*.001,slot_width=d*.001,inner_cavity_height=e*.001,
        cavity_height=(e+f+2)*.001,window_standoff=g*.001,feed_width=(ratio-1)*l*.001,
        outer_feed_width=(ratio-1)*y*.001,feed_radii=[.5*(1+ratio)*l*.001,.5*(1+ratio)*y*.001],feed_length=.086)


def project(**changes):
    opts=dict(microwave_frequency=2.e9,matching="off",max_iterations=450,relaxation=.12,anderson=9)
    return Project.from_template("swp_50ohm").set_parameters(**(opts|changes))


def generate(p:Project,file:Path,load:bool,initial=None):
    if load:r=Result.load(file)
    else:
        r=p.solve(initial=initial)
        r.export(file)
    check=r.model
    if check.parameters!=p.model.parameters or check.mesh.size!=p.model.mesh.size:
        raise ValueError(f"Wrong study input in {file}")
    a=p.model.geometry.model_copy(update={"sheath_height":check.geometry.sheath_height})
    if a!=check.geometry:raise ValueError(f"Wrong chamber in {file}")
    print(file.stem,r.convergence["converged"],r.stats.get("absorbed"),r.stats.get("dc_bias"),flush=True)
    return r


def source(results,load):
    models=[project(size=.002,**decode(START)),project(size=.004,gas_model="mixture",**decode(SECOND))]
    return [generate(p,results/(tag+".h5"),load) for tag,p in zip(CASES,models)]


def obtain(index,results,load,bases):
    path=results/f"lrobust{index}.json"
    if load:
        out=json.loads(path.read_text(encoding="utf8"))
        if [b.mesh.digest for b in bases]!=[b["mesh_hash"] for b in out["loads"]]:
            raise ValueError(f"Unexpected reference loads in {path}")
        return out
    o=bases[0].screen_launchers(bases[1:],**STUDIES[index])
    path.write_text(json.dumps(o,indent=2),encoding="utf8")
    return o


def run(results=Path(".cache/coupled"),out=BASE,load=False):
    results.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    bases=source(results,load)
    rows=[]
    profiles=[]
    for k in range(6):
        mode=["off","automatic"][k%2]
        p=Project.from_template(["swp_50ohm","swp_nested","swp_300mm"][k//2])
        p.set_parameters(microwave_frequency=2.e9,matching=mode,size=.005,max_iterations=450,
                         relaxation=.12,anderson=9)
        v=generate(p,results/f"ghz_{k}.h5",load)
        rows.append(summary(v)|dict(index=len(rows),source=v.model.name,matching=mode,
            forward_w=v.stats["feed_forward"],note="915 MHz dimensions at 2 GHz"))
        profiles.extend(profile(v,len(rows)-1))
    for design in (1,2):
        tuning=obtain(design,results,load,bases)
        (out/f"launcher_{design}.json").write_text(json.dumps(tuning,indent=2,allow_nan=False)+"\n",encoding="utf8")
        for index in (0,1,3):
            cfg=tuning["candidates"][index]["parameters"]
            r=None
            for h in [4.,2.5,1.5]:
                params=dict(gas_model="mixture",rate_model="local",sheath_domain="mean",
                    ion_transport="momentum",max_iterations=550,size=h*.001)
                case=project(**params,**cfg)
                file=results/f"ghz_rob{design}_{index}_{h}.h5"
                v=generate(case,file,load,r)
                rows.append(summary(v)|dict(index=len(rows),design=design,finalist=index,
                    source=v.model.name,matching="off",forward_w=v.stats["feed_forward"]))
                profiles.extend(profile(v,len(rows)-1))
                if v.convergence["converged"]:r=v
    save(out,"tuning",dict(cases=rows,fixed_loads=[summary(r) for r in bases],
        incumbent="swp_2ghz uses design 2, finalist 3 with an 8 mm powered extension",
        caveat="Assumed dimensions. Plasma feedback is re-solved for the coupled cases. Times include concurrent jobs."),profiles)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--load",action="store_true")
    ap.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    ap.add_argument("--out",type=Path,default=BASE)
    run(**vars(ap.parse_args()))
