"""Independent assessment of successive grids in the 915 MHz or 2 GHz mixed discharge.

Pass --load to analyze existing HDF5 levels. Cold start from the default
template, then continue both the plasma fields and displaced sheath edge.
Refine for a fixed number of levels even if one comparison passes early.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project,Result
from extraordinaryfem.refinement import Refinement,defaults,values,changes,next_mesh

BASE=Path(__file__).resolve().parent
SETTINGS=dict(
    fixed=("ad50",5,dict(max_iterations=260)),
    mixture=("adMixture",7,dict(gas_model="mixture",rate_model="local",sheath_domain="mean",
                           sheath_tolerance=.004,tolerance=.00015)),
    ring=("adRing",6,dict(powered_ring_width=.008,gas_model="mixture",rate_model="local",
                          sheath_domain="mean",sheath_tolerance=.004,tolerance=.00015)),
    vibration=("v3_ad",6,dict(vibration_model="transport",ion_transport="momentum",
                          gas_model="mixture",rate_model="local",sheath_domain="mean",
                          sheath_tolerance=.004,tolerance=.00015,anderson=8,max_iterations=500)))
def launcher(number,index):
    path=BASE/f"launcher_{number}.json"
    return json.loads(path.read_text(encoding="utf8"))["candidates"][index]["parameters"]

SETTINGS["ghz_a"]=("adGHzA",7,dict(microwave_frequency=2e9,ion_transport="momentum",
          relaxation=.12,anderson=9,max_iterations=550,gas_model="mixture",rate_model="local",
          sheath_domain="mean",sheath_tolerance=.004,tolerance=.00015))
PROFILE=("r","ion_flux","Ar_plus_flux","N2_plus_flux","N_plus_flux","Ar_meta_flux","N_flux","N2_A_flux","N2_B_flux","N2_C_flux","N_recombined","ion_heat_flux")
METRICS=("incident","absorbed","efficiency","reflected","net_power","dielectric_loss","conductor_loss",
         "critical_density","ne_avg","ne_max","Te_electron_average","Te_volume_average",
         "Te_max","dc_bias","bias_power","bias_voltage_fundamental","sheath_height","sheath_width",
         "sheath_width_max","kn_max","vibration_T_avg","vibration_T_max","Tg_max","wall_ions_s",
         "iterations","residual","energy_error","em_error","gas_energy_error","rf_balance_error",
         "rf_charge_error","rf_harmonic_error","ion_local_error","current_divergence","particle_error",
         "N_balance_error","Ar_balance_error","poisson_error","vibration_error","sheath_domain_error",
         "vibration_cold_fraction","rate_grid_outside","negative_edge_weight_fraction")

def summary(r):
    return dict(converged=r.convergence["converged"],mesh=r.mesh.quality,mesh_hash=r.mesh.digest,
        size_m=r.model.mesh.size,seconds=r.metadata["total_seconds"],warnings=r.warnings,
        values={k:r.stats[k] for k in METRICS if k in r.stats},
        ledger={k:v["relative_error"] for k,v in r.power_ledger.items()},
        wafer=r.wafer.summary(),full_wafer=r.wafer.summary(0.))

def profile(r,index):
    names=[k for k in PROFILE if k in r.wafer.data]
    return [dict(index=index,**dict(zip(names,row))) for row in zip(*(r.wafer[k] for k in names))]

def save(out,name,report,samples):
    out.mkdir(exist_ok=True,parents=True)
    (out/(name+".json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (out/(name+"_profiles.csv")).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,["index"]+[key for key in PROFILE if any(key in row for row in samples)])
        writer.writeheader()
        writer.writerows(samples)

def experiment(name="mixture",out=BASE,results=Path(".cache/coupled"),load=False,levels=None):
    slug,count,kw=SETTINGS[name]
    if name=="ghz_a":kw=kw | launcher(1,0)
    depth=count if levels is None else levels
    if not 2<=depth<=9:raise ValueError("Use 2 to 9 levels")
    base=Project.from_template("swp_50ohm").set_parameters(**kw)
    experiment=Refinement(model=base.model,levels=depth)
    history=[]
    samples=[]
    prev=None
    results.mkdir(exist_ok=True,parents=True)
    for i in range(depth):
        file=results/f"{slug}{i}.h5"
        if load:
            current=Result.load(file)
        else:
            p=base if prev is None else Project(prev.model).set_parameters(
                **next_mesh(prev,experiment),max_nodes=500000)
            current=p.solve(initial=prev)
            current.export(file)
        observed=current.model
        g=observed.geometry
        c=base.model.geometry
        if (observed.parameters!=base.model.parameters or g.feed_layout!="coaxial"
            or not np.allclose([*g.feed_radii,*g.slot_radii,g.divider,g.window,g.gap,g.powered_ring_width],
                               [*c.feed_radii,*c.slot_radii,c.divider,c.window,c.gap,c.powered_ring_width],rtol=1.e-10)):
            raise ValueError(f"Unexpected model for {file}")
        record=summary(current)
        record.update(index=i)
        if i==0:keys=defaults(current)
        if prev is not None:
            diffs=changes(prev,current,values(prev,keys),values(current,keys))
            selected={k:v for k,v in diffs.items() if "_full." not in k}
            full={k:v for k,v in diffs.items() if "_full." in k or k.startswith("stats.")}
            record.update(changes=diffs,max_change=max(diffs.values()),max_selected=max(selected.values()),
                          max_full=max(full.values()),
                          within_two_percent=bool(max(diffs.values())<=.02 and record["converged"]))
        history.append(record)
        samples.extend(profile(current,i))
        print(i,len(current.mesh.points),current.stats["absorbed"],current.stats["dc_bias"],
            current.wafer.uniformity()["cv"],record.get("max_change"),flush=True)
        if not record["converged"]:break
        prev=current
    report=dict(template="swp_50ohm",settings=kw,study=name,levels=depth,
        measured_levels=len(history),grid_ratio=experiment.ratio,threshold=.02,metrics=keys,
        units="SI except temperature in eV for electrons and K for other species",
        caveat="Successive grid differences, no experimental accuracy inferred. Times include concurrent runs.",
        edge_exclusion_m=base.model.parameters.edge_exclusion,history=history,
        pass_all_metrics=history[-1].get("within_two_percent",False))
    save(out,"coupled_"+name,report,samples)
    return report


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--name",choices=list(SETTINGS),default="mixture")
    arg.add_argument("--load",action="store_true")
    arg.add_argument("--out",type=Path,default=BASE)
    arg.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    arg.add_argument("--levels",type=int)
    experiment(**vars(arg.parse_args()))
