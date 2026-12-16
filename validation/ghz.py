"""Power split, powered edge and continuation sensitivity at 2 GHz.

All powers are incident at the two independent port reference planes.
Histories are sequences of steady solves. A numerical branch difference
does not demonstrate dynamical stability or experimental hysteresis.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from extraordinaryfem import Project,Result
from .coupled import BASE,launcher,summary,profile,save
from .tuning import project,generate
from extraordinaryfem.refinement import changes,defaults,values

FRACTIONS=(.5,.425,.35,.275,.20,.575,.65,.725)
SEQUENCES=dict(lo=[350,360,370,380,390,400,410,420,425,440,460,500],
               hi=[425,420,410,400,390,380,370,360,350,340,320,300])

GRADIENT=[(3000,500),(2500,500),(2000,500),(2000,475),(2000,450),(2000,440),
          (2000,430),(2000,425),(2000,415),(2000,410),(2000,400)]

def contrast(a,b):
    keys=defaults(a)
    delta=changes(a,b,values(a,keys),values(b,keys))
    return dict(maximum=max(delta.values()),limiting=max(delta,key=delta.get),relative=delta)

def run(results=Path(".cache/coupled"),out=BASE,load=False,stage="fine"):
    results.mkdir(exist_ok=True,parents=True)
    rows=[]
    samples=[]
    def record(p,filename,previous=None,stage="split",design=2,branch=None):
        v=generate(p,results/filename,load,previous)
        i=len(rows)
        rows.append(summary(v)|dict(index=i,design=design,branch=branch,stage=stage,
            power_fraction=v.model.parameters.inner_power_fraction,
            extension_m=v.model.geometry.powered_ring_width,
            solution=v.origin()["solution_id"],initial=previous.origin()["solution_id"] if previous is not None else None))
        if stage=="refine" and v.convergence["converged"]:
            rows[-1]["refinement"]=contrast(previous,v)
        samples.extend(profile(v,i))
        return v

    for d,idx in [(2,3),(1,0)]:
        for mm in (8,16,0):
            prev=ref=None
            for f in FRACTIONS:
                if f==.575:prev=ref
                p=project(size=.0035,**launcher(d,idx),gas_model="mixture",rate_model="local",
                    sheath_domain="mean",ion_transport="momentum",max_iterations=500,
                    powered_ring_width=mm*.001,inner_power_fraction=f)
                v=record(p,f"ghz_power{d}_{mm}_{int(f*1000)}.h5",prev,design=d)
                if v.convergence["converged"]:prev=v
                if f==.5:ref=prev
    if stage!="split":
        for h in [.0035,.002]:
            for name,seq in SEQUENCES.items():
                r=Result.load(results/f"ghz_power2_8_{seq[0]}.h5")
                for frac in seq:
                    p=Project(r.model).set_parameters(size=h,inner_power_fraction=frac*.001,
                        tolerance=.0001,max_iterations=600,sheath_tolerance=.003)
                    v=record(p,f"hys2_{name}_{int(h*10000)}_{frac}.h5",r,"continuation",branch=name)
                    if v.convergence["converged"]:r=v

    pairs=[]
    if stage in ("gradient","fine"):
        r=Result.load(results/"ghz_power2_8_500.h5")
        for microns,frac in GRADIENT:
            p=Project(r.model).set_parameters(size=microns*1.e-6,inner_power_fraction=frac*.001,
                tolerance=1.e-4,sheath_tolerance=.003,max_iterations=600)
            v=record(p,f"hysgrad_{microns}_{frac}.h5",r,"gradient",branch="grad")
            if v.convergence["converged"]:r=v
    if stage=="fine":
        for frac in (425,500):
            first={}
            for name in SEQUENCES:
                file=(f"hys2_{name}_20_{frac}.h5" if frac==425 or name=="lo"
                      else "hysgrad_2000_500.h5")
                r=Result.load(results/file)
                for microns in [2000,1300,850,550]:
                    if microns!=2000:
                        p=Project(r.model).set_parameters(size=microns*1.e-6,
                            **({"max_nodes":500000} if frac==500 or microns==550 else {}))
                        file=f"hysfine_{name}_{microns}_{frac}.h5"
                        r=record(p,file,r,"refine",branch=name)
                    if not r.convergence["converged"]:break
                    if name=="lo":first[microns]=file
                    elif microns in first:
                        ref=Result.load(results/first[microns])
                        pairs.append(dict(size_um=microns,power_fraction=frac*.001,
                            low=first[microns],high=file,**contrast(ref,r)))
    save(out,"ghz",dict(stage=stage,frequency_hz=2.e9,incident_w=500.,bias_w=50.,
         assumption="Assumed launcher dimensions. Coupled stationary solutions, stability unknown. Times include concurrent runs.",
         branch_differences=pairs,gradient_um_per_mille=GRADIENT,sequence_per_mille=SEQUENCES,launcher_candidates={1:0,2:3},cases=rows),samples)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--load",action="store_true")
    ap.add_argument("--stage",choices=["split","continuation","gradient","fine"],default="fine")
    ap.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    ap.add_argument("--out",type=Path,default=BASE)
    run(**vars(ap.parse_args()))
