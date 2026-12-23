"""A closed 0D Ar/N2 chemistry comparison on a simulated pulse trajectory.

The 2D electron and gas temperatures and the wall ion loss frequency
are prescribed at each interval. No spatial averages of reaction rates
are imposed. The species are advanced by the independent C1 reactor.
"""
from __future__ import annotations

import math
import numpy as np

from .chem_model import Reaction, legacy_network
from .chemistry import KB, MASSES, for_model
from .reactor import Reactor

IONS=("Ar_plus","N2_plus","N_plus")
METASTABLES=("Ar_meta","N2_A","N2_B","N2_C")


def _surface_area(mesh):
    edge=mesh.boundary
    gas=np.zeros(len(mesh.points),bool)
    gas[mesh.kernel.gas_nodes]=True
    exposed=gas[edge[:,:2]].all(axis=1)&~np.isin(edge[:,2],(1,13))
    x=mesh.points[edge[exposed,:2]]
    return float(np.pi*x[:,:,0].sum(axis=1)@np.linalg.norm(x[:,1]-x[:,0],axis=1))


def _inventory(initial,p):
    density={k:initial.get(k,0.) for k in (*IONS,*METASTABLES,"N")}
    density["e"]=sum(density[k] for k in IONS)
    # Start from the mean pressure and inlet equivalents. The vessel
    # remains closed during this diagnostic so total nuclei cannot change.
    atom=.5*(density["N"]+density["N_plus"])
    total=p.pressure/(KB*initial["Tg"])-atom
    density["Ar"]=total*p.gas.get("Ar",0.)-density["Ar_meta"]-density["Ar_plus"]
    density["N2"]=(total*p.gas.get("N2",0.)-atom-density["N2_plus"]
                   -sum(density[k] for k in METASTABLES[1:]))
    if min(density.values())<0. or density["e"]<=0.:
        raise ValueError("Cannot reconstruct a neutral closed vessel from the initial inventories")
    return density


def _network(model,table,te,tg,wall,area_volume):
    grid=table["temperature"]
    if te<grid[0] or te>grid[-1]:
        raise ValueError("The 0D temperature leaves the supplied rate table")
    moments={k:float(np.interp(te,grid,table[k])) for k in (
        "Ar_ion","N2_ion","N_ion","Ar_loss","N2_loss","N_loss","N2_diss","N2_A",
        "N2_B","N2_C","N2_di","Ar_meta")}
    moments.update(Te=te,step=model.mechanism.ar_stepwise*te**.67*math.exp(-4.2/te))
    mechanism=legacy_network(model.mechanism,moments)

    def removal(name,product,rate,source,count=1,ion=False):
        left={name:count}
        if ion:
            left["e"]=1
        mechanism.reactions.append(Reaction(id="return_"+name,reactants=left,products={product:1},
            orders={name:1},prefactor=rate/count,source=source,original_units="1/s"))
    for name,product in zip(IONS,("Ar","N2","N")):
        removal(name,product,wall,"Matched electron and ion loss at 2D mean frequency",ion=True)
    for name,product in zip(METASTABLES,("Ar","N2","N2","N2")):
        mass=MASSES[product]*1.66053906660e-27
        removal(name,product,area_volume*math.sqrt(KB*tg/(2*np.pi*mass)),"Thermal unit wall quench")
    n_thermal=math.sqrt(KB*tg/(2*np.pi*MASSES["N"]*1.66053906660e-27))
    removal("N","N2",model.parameters.wall_n_recombination*n_thermal*area_volume,
            "Atomic wall return at prescribed probability",count=2)
    return mechanism


def compare(result, *, cycle=None, substeps=1):
    model=result.model
    p=model.parameters
    report=result.metadata.get("pulse")
    if not report:
        raise ValueError("Select a pulsed discharge")
    if (set(p.gas)-{"Ar","N2"} or p.rate_model!="inlet" or p.vibration_model!="off" or
        p.coulomb!="off" or p.cluster_ions!="off" or p.n2_plus_closure!="off" or model.mechanism.tracers):
        raise ValueError("The 0D reference requires the Ar/N2 three-ion inlet table without vibration or additional states")
    if cycle is None:cycle=len(report["cycles"])
    if type(cycle) is not int or not 1<=cycle<=len(report["cycles"]):
        raise ValueError("Unknown pulse cycle")
    if type(substeps) is not int or not 1<=substeps<=128:
        raise ValueError("Choose 1 to 128 0D substeps")
    s=result.series
    indices=np.flatnonzero(s["pulse_cycle"]==cycle)
    start=indices[0]
    initial=report["initial"].copy()
    if start:
        for key in (*IONS,*METASTABLES,"N","Tg"):
            if "pulse_"+key in s:initial[key]=s["pulse_"+key][start-1]
    y=_inventory(initial,p)
    volume=float(sum(result.mesh.kernel.volumes))
    area=_surface_area(result.mesh)
    rates=for_model(model)[0]
    history={k:[] for k in y}
    inventory={k:[] for k in ("Ar","N","charge")}
    impl=model.mechanism.elements
    for i in indices:
        te,tg=s["pulse_Te_mean"][i],s["pulse_Tg"][i]
        wall=s["pulse_wall_ions_s"][i]/s["pulse_electron_count"][i]
        chemistry=_network(model,rates,te,tg,wall,area/volume)
        step=Reactor(mechanism=chemistry,volume=volume,density=y,Te=te,Tg=tg,
                     dt=s["pulse_dt_s"][i]/substeps,steps=substeps).solve()
        y=step.density
        for key,value in y.items():history[key].append(value)
        for j,k in enumerate(inventory):
            inventory[k].append(math.fsum(impl[key][j]*v for key,v in y.items()))
    baseline=_inventory(initial,p)
    errors={}
    for j,(k,values) in enumerate(inventory.items()):
        ref=math.fsum(impl[key][j]*v for key,v in baseline.items())
        norm=baseline["e"] if k=="charge" else max(ref,1.)
        errors[k]=float(np.max(np.abs(np.asarray(values)-ref))/norm)
    weights=s["pulse_dt_s"][indices]
    return dict(schema="pulse-chemistry-v1",source=result.solution_id(),cycle=cycle,substeps=substeps,
                initial=baseline,series=history,time_s=s["pulse_time_s"][indices].tolist(),
                mean_ne_m3=float(np.average(history["e"],weights=weights)),
                chamber_mean_ne_m3=float(np.average(s["pulse_ne"][indices],weights=weights)),
                area_m2=area,volume_m3=volume,inventory_errors=errors,
                balances_passed=max(errors.values())<1.e-7,
                prescribed=["Te_mean","Tg","wall_ions_s/electron_count"],
                experimentally_validated=False,recommendation_eligible=False)
