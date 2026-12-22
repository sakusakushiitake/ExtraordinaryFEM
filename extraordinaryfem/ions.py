"""Flux-weighted, species-resolved 1D3V transport across the periodic wafer sheath."""
from __future__ import annotations
import time
import numpy as np
from . import _core
from .chemistry import EV,EPS0

IONS=("Ar_plus","N2_plus","N_plus")

def ion_flow(mesh, fields, *, pressure, gas_temperature=300., ion_cx_cross_section=5e-19,
             tolerance=1e-8, max_iterations=2000, momentum_relaxation=.45):
    """Compute steady ion velocities for given potential, densities and sources.

    SI units except for Te [eV]. Each array is scalar, full-mesh or gas-only in
    mesh.kernel.gas_nodes order. Keys are potential, Te, Tg, the ion names in
    IONS and their *_source volumetric production rates. The density, electric
    field and neutral gas (at rest) are imposed. Use Project.solve() with
    ion_transport="momentum" to couple to the rest of the system.
    """
    cfg=dict(pressure=pressure, gas_temperature=gas_temperature, ion_cx_cross_section=ion_cx_cross_section,
             tolerance=tolerance, max_iterations=max_iterations, momentum_relaxation=momentum_relaxation)
    if (not all(np.isfinite(x) and x>0 for x in cfg.values()) or momentum_relaxation>1
            or max_iterations>50000 or int(max_iterations)!=max_iterations):
        raise ValueError("Invalid momentum settings")
    gas=mesh.kernel.gas_nodes
    args={}
    if not gas or "potential" not in fields or not any(name in fields for name in IONS):
        raise ValueError("Expected gas mesh, potential and ion density")
    for name,field in fields.items():
        if name not in ("potential","Te","Tg",*IONS) and name not in [s+"_source" for s in IONS]:
            raise ValueError(f"Unknown momentum field {name}")
        values=np.asarray(field,dtype=float)
        if values.ndim==0:values=np.full(len(gas),values)
        elif values.shape==(len(mesh.points),):values=values[gas]
        if values.shape!=(len(gas),):raise ValueError("Expected scalar or one value per node")
        args[name]=values
    return mesh.kernel.prescribed_ions(cfg,args)


def _conditions(result):
    s=result.series
    if "wafer_charge" not in s or "Te" not in result.nodes or result.model.parameters.mode=="dc_glow":
        raise ValueError("A sustained discharge with a matched RF sheath is required")
    v=s["wafer_drop"]
    width=s["sheath_width"]
    area=s.get("electrode_area",s["area"])
    beta=np.divide(s["wafer_charge"]*width,EPS0*area.sum()*v,
                   out=np.full_like(v,4./3.),where=v>0)
    tag=12 if result.model.geometry.sheath_height else 2
    surface=np.unique(result.mesh.boundary[result.mesh.boundary[:,2]==tag,:2])
    order=np.argsort(result.mesh.points[surface,0])
    ids=surface[order]
    if len(ids)!=len(area):raise ValueError("Invalid wafer nodes")
    # The circuit uses the density weighted electron temperature and
    # the area averaged neutral density (harmonic gas temperature).
    idx=np.argsort(s.get("electrode_r",s["r"]))
    w=area[idx]
    te=np.average(result.nodes["Te"][ids],weights=w*result.nodes["ne"][ids])
    tg=1./np.average(1./result.nodes["Tg"][ids],weights=w)
    args=dict(width=width,voltage=v,exponent=np.clip(beta,4/3,5/3))
    if "sheath_wafer_x" in s:
        args.update(sheath_position=s["sheath_wafer_x"],
                    wall_coordinate=s["wafer_charge"]/area.sum(),
                    ion_coordinate=s["sheath_wafer_charge_area"])
    return te,tg,args

def impacts(result,*,samples=4096,seed=237,phase_steps=48,segments=256,
            collisions="phelps",elastic=1.e-19,max_steps=50000):
    """Trace incident ions. Return energies (eV), angles (deg), time (s), status per history.

    samples is per populated species. Status +1 hit, -1 returned to the
    plasma, 0 still in flight at the step limit. Ar⁺/Ar uses a Phelps fit
    unless collisions='constant'. The other pairs use constant cross
    sections. Only resonant, parent-neutral charge exchange is included.
    """
    p=result.model.parameters
    if collisions not in ("off","constant","phelps"):
        raise ValueError("Choose phelps, constant or off")
    if not 0<=seed<=2**32-1:raise ValueError("Seed must be an unsigned 32-bit integer")
    te,tg,rf=_conditions(result)
    base=dict(pressure=p.pressure if collisions!="off" else 0.,fraction_n2=p.gas.get("N2",0.),
              frequency=p.bias_frequency,Te=te,Tg=tg,Ti=tg,count=samples,phase_steps=phase_steps,
              segments=segments,cx=p.ion_cx_cross_section,iso=elastic,phelps=float(collisions=="phelps"),
              max_steps=max_steps,
              compute_gpu=1. if p.compute_device=="gpu" else (-1. if p.compute_device=="cpu" else 0.))
    traces={}
    for idx,ion in enumerate(IONS):
        rate=result.series["area"]@result.series[ion+"_flux"]
        if rate<=0:continue
        f=_core.ion_trace(base|dict(species=idx,seed=(seed+5287*idx)%(2**32)),rf)
        traces[ion]=dict(rate=rate,**f)
    if not traces:raise ValueError("No incident ion flux")
    return traces

def append(result):
    p=result.model.parameters
    t0=time.perf_counter()
    histories=impacts(result,samples=p.ion_samples,seed=p.random_seed,
                      phase_steps=p.ion_phase_steps,collisions=p.ion_collisions,
                      elastic=p.ion_elastic_cross_section,max_steps=p.ion_max_steps)
    stats=result.stats
    series=result.series
    result.metadata["ion_transport"]=dict(model="1D3V periodic sheath",seed=p.random_seed,
        collision_model=p.ion_collisions,weighting="Bohm-flux mixture, conditional on arrival",
        sampling="independent histories for each populated species",source="Phelps 2005 (Ar+ in Ar), constant cross sections otherwise")
    stats["seconds_ions_mcc"]=time.perf_counter()-t0
    stats["ion_samples"]=p.ion_samples*len(histories)
    total=sum(f["rate"] for f in histories.values())
    samples=[]
    heat_flux=np.zeros_like(series["r"])
    for species,h in histories.items():
        good=h["status"]==1
        count=int(good.sum())
        stats[species+"_hits"]=count
        stats[species+"_return_fraction"]=float(np.mean(h["status"]<0))
        stats[species+"_unresolved_fraction"]=float(np.mean(h["status"]==0))
        if stats[species+"_unresolved_fraction"]>.005 or count<100:
            if "ion_sampling" not in result.warnings:result.warnings.append("ion_sampling")
        if stats[species+"_return_fraction"]>.05 and "ion_return" not in result.warnings:
            result.warnings.append("ion_return")
        if not count:continue
        w=h["rate"]/total
        e=h["energy"][good];a=h["angle"][good]
        stats[species+"_energy_ev"]=float(e.mean())
        stats[species+"_energy_se_ev"]=float(e.std()/np.sqrt(count))
        stats[species+"_angle_deg"]=float(a.mean())
        stats[species+"_flight_s"]=float(np.mean(h["time"][good]))
        stats[species+"_cx_mean"]=float(np.mean(h["cx"][good]))
        samples.append((species,e,a,h["phase"][good],w))
        heat_flux+=series[species+"_flux"]*(EV*e.mean())
    if len(samples)!=len(histories):
        result.warnings.append("ion_missing");return
    eu=np.linspace(0,1,181)**2*max(np.max(e) for _,e,*_ in samples)*1.001
    au=np.linspace(0,90,91)
    ph=np.linspace(0,360,73)
    def mid(a):return .5*(a[1:]+a[:-1])
    series.update(iedf_energy=mid(eu),iedf_width=np.diff(eu),iadf_angle=mid(au),
                  ion_impact_phase=mid(ph),ion_heat_flux=heat_flux)
    series["iedf"]=np.zeros(len(eu)-1);series["iadf"]=np.zeros(len(au)-1)
    joint=np.zeros((len(eu)-1,len(au)-1));phase=np.zeros(len(ph)-1);weighted=phase.copy()
    for species,e,a,theta,w in samples:
        he=np.histogram(e,bins=eu,density=True)[0]
        ha=np.histogram(a,bins=au,density=True)[0]
        series[species+"_iedf"]=he;series[species+"_iadf"]=ha
        series["iedf"]+=w*he;series["iadf"]+=w*ha
        joint+=np.histogram2d(e,a,bins=(eu,au))[0]*(w/len(e))
        phase+=np.histogram(theta,bins=ph)[0]*(w/len(e))
        weighted+=np.histogram(theta,bins=ph,weights=e)[0]*(w/len(e))
    series.update(iead_probability=joint.ravel(),ion_phase_probability=phase,
                  ion_phase_energy=np.divide(weighted,phase,out=np.zeros_like(phase),where=phase>0))
    stats["ion_mean_ev"]=float(sum(w*e.mean() for _,e,_,_,w in samples))
    stats["ion_se_ev"]=float(np.sqrt(sum(w*w*np.var(e)/len(e) for _,e,_,_,w in samples)))
    stats["ion_mean_angle_deg"]=float(sum(w*a.mean() for _,_,a,_,w in samples))
    stats["ion_impact_power"]=float(np.dot(heat_flux,series["area"]))
    result.wafer.data["ion_heat_flux"]=heat_flux[np.argsort(series["r"])]
    if p.ion_collisions!="off" and p.gas.get("N2",0)>0:result.warnings.append("ion_mix")
