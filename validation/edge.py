"""Convergence of manufactured edge fields and sensitivity of the ion diagnostic."""
from __future__ import annotations
import argparse
import json
import csv
from pathlib import Path
import numpy as np
from extraordinaryfem import _core,EdgeResult,Project,Result
from extraordinaryfem.chemistry import EPS0,EV
from .coupled import SETTINGS,summary

BASE=Path(__file__).resolve().parent

def manufactured(n):
    R=.16
    H=.02
    r=np.linspace(0,R,2*n+1)
    z=np.linspace(0,H,n+1)
    T=3.
    kr=np.pi/R
    kz=np.pi/H
    cs=np.cos(kr*r)
    amp=2*np.sin(kz*z[:,None])
    exact=5*(1.-z[:,None]/H)+cs*amp
    # Regular limit of the cylindrical derivative at the origin.
    lap=amp*(-(kr**2+kz**2)*cs-kr**2*np.sinc(kr*r/np.pi))
    ns=np.full_like(r,3.e13)
    ni=ns*np.exp(-exact/T)+EPS0/EV*lap
    assert ni.min()>0
    data=dict(r=r,z=z,ni=ni.ravel(),ns=ns,Ji=ns*0,voltage=np.ones_like(r)*5)
    cfg=dict(phases=1,frequency=1.e6,Te=T,tolerance=1.e-9)
    x=_core.edge_field(cfg,data)["series"]["drop"].reshape(n+1,-1)
    err=x-exact
    return dict(cells=[2*n,n],max_v=float(np.max(np.abs(err))),
                relative_l2_nodes=float(np.linalg.norm(err)/np.linalg.norm(exact)))

def cases(tag,width):
    for k,(cells,nt,back) in enumerate([(64,32,0.),(64,32,1.),(108,64,0.),(108,64,1.)]):
        yield f"ering_{tag}_{k}",dict(samples=100000,phases=nt,axial_cells=cells,
                        radial_cells=cells,guard_cells=8 if cells==64 else 12,
                        bins=75,backing_fraction=back,tracks=28,ions=["N2_plus"])
    if width>8:return
    for dr in [6.,12.,24.]:
        for back in [0.,1.]:
            yield f"extend_{tag}_{int(dr)}_{int(back)}",dict(samples=60000,phases=32,axial_cells=64,
                       radial_cells=64,guard_cells=8,bins=75,backing_fraction=back,tracks=16,
                       ions=["N2_plus"],launch_extension=dr*1.e-3,max_steps=200000)

def experiment(results=Path(".cache/coupled"),out=BASE,load=False):
    out.mkdir(exist_ok=True,parents=True)
    results.mkdir(exist_ok=True,parents=True)
    inputs={}
    diagnostics=[]
    profiles=[]
    base=SETTINGS["mixture"][2]
    for width in (0,8,16,24,32,40):
        tag=f"ringlocal_{width}" if width else "adMixture0"
        project=Project.from_template("swp_50ohm").set_parameters(powered_ring_width=width*.001,**base)
        path=results/(tag+".h5")
        if load:r=Result.load(path)
        else:
            r=project.solve()
            r.export(path)
        assert r.model.parameters==project.model.parameters and r.convergence["converged"]
        assert r.model.geometry.powered_ring_width==width*.001
        source=summary(r)
        source.update(ring_ion_fraction=r.stats.get("ring_ion_fraction",0.))
        inputs[width]=source
        if width>16:continue
        for label,settings in cases(tag,width):
            file=results/(label+".h5")
            if load:y=EdgeResult.load(file)
            else:
                y=r.edge_sheath(**settings)
                y.export(file)
            assert all(getattr(y.study,k)==v for k,v in settings.items())
            data=y.profiles["N2_plus"]
            edge=y.study.bins-1
            entry={k:float(v[edge]) for k,v in data.items()}
            diagnostics.append(dict(case=label,width_mm=width,options=y.study.model_dump(),
                         metadata=y.metadata,stats=y.stats,collection=y.collection,warnings=y.warnings,
                         final_2mm=entry))
            for i in range(len(data["r"])):
                profiles.append(dict(case=label,**{k:v[i] for k,v in data.items()}))
            print(label,entry["effective_hits"],entry["radial_angle"],entry["radial_angle_se"],flush=True)
    report=dict(manufactured=[manufactured(n) for n in (8,16,32,64,128)],settings=base,
        template="swp_50ohm",source_by_width_mm=inputs,diagnostics=diagnostics,
        units="SI except energy [eV], phase and angles [deg], Te [eV]",
        caveats=["Independent postprocessing on a coplanar guard and ground.",
                 "The ion density in the field equation is prescribed, not updated by the test particles.",
                 "A radial source extended beyond the powered boundary uses the last sampled edge flux.",
                 "Zero placeholder in bins without hits. Interpret SE only with adequate effective sample size.",
                 "Times include concurrent runs."])
    (out/"edge.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (out/"edge_profiles.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(profiles[0]))
        w.writeheader()
        w.writerows(profiles)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--load",action="store_true")
    p.add_argument("--out",type=Path,default=BASE)
    p.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    experiment(**vars(p.parse_args()))
