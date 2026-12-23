"""Flux-weighted, species-resolved 1D3V transport across the periodic wafer sheath."""
from __future__ import annotations
import time
import numpy as np
from . import _core
from .chemistry import EV,EPS0

FLOW_IONS=("Ar_plus","N2_plus","N_plus")
CLUSTER_IONS=("N4_plus","N3_plus")
IONS=FLOW_IONS+CLUSTER_IONS
ARN_IONS=("ArN_plus","ArN2_plus","Ar2_plus")
_CLUSTER_MODEL=("Constant isotropic elastic scattering on Ar and N2 only, "
                "no in-sheath dissociation or asymmetric charge transfer")
ION_SPECS={
    "Ar_plus":dict(index=0,mass_amu=39.948,collision_model="Ar Phelps fit or constant elastic and CX, N2 elastic"),
    "N2_plus":dict(index=1,mass_amu=28.0134,collision_model="Constant elastic on Ar and N2, resonant CX on N2"),
    "N_plus":dict(index=2,mass_amu=14.0067,collision_model="Constant isotropic elastic on Ar and N2 only"),
    "N4_plus":dict(index=3,mass_amu=56.0268,collision_model=_CLUSTER_MODEL),
    "N3_plus":dict(index=4,mass_amu=42.0201,collision_model=_CLUSTER_MODEL),
    "ArN_plus":dict(index=5,mass_amu=53.9547,collision_model=_CLUSTER_MODEL),
    "ArN2_plus":dict(index=6,mass_amu=67.9614,collision_model=_CLUSTER_MODEL),
    "Ar2_plus":dict(index=7,mass_amu=79.896,collision_model=_CLUSTER_MODEL),
}
_OTHER_FLUXES={"ion_flux","ne_flux","ion_heat_flux","N_flux","Ar_meta_flux","N2_A_flux",
               "N2_B_flux","N2_C_flux","O_flux","SiH3_flux","SiH2_flux","SiH_flux","H_flux",
               "O_minus_flux","SiH3_minus_flux"}


def _flux_coverage(model,keys,rate,tracked_rates,total):
    """Audit incident surface rates independently of the sampled trajectories."""
    tracked=float(sum(tracked_rates.values()))
    if total is None:total=tracked
    # The full and high-pressure mechanisms also export neutral excited-state
    # fluxes (Ar_res4, Ar_res2, N_2D, N_2P, N2_ap) under the same suffix.
    neutral={state.name+"_flux" for state in model.mechanism.states}
    omitted=sorted(k.removesuffix("_flux") for k in keys
                   if k.endswith("_flux") and not k.startswith("ring_")
                   and k not in _OTHER_FLUXES and k not in neutral
                   and k.removesuffix("_flux") not in tracked_rates and rate(k)>0)
    fraction=max(0.,(total-tracked)/total) if total>0 else 0.
    return dict(tracked_species=list(tracked_rates),omitted_species=omitted,
                tracked_flux_s=tracked,total_ion_flux_s=total,omitted_flux_fraction=fraction,
                partial_result=fraction>1.e-6 or bool(omitted))


def _wafer_coverage(result,histories):
    series=result.series
    def rate(key):return float(series["area"]@series[key])
    return _flux_coverage(result.model,series,rate,{k:f["rate"] for k,f in histories.items()},
                          rate("ion_flux") if "ion_flux" in series else None)


def ion_flow(mesh, fields, *, pressure, gas_temperature=300., ion_cx_cross_section=5e-19,
             tolerance=1e-8, max_iterations=2000, momentum_relaxation=.45):
    """Compute steady ion velocities for given potential, densities and sources.

    SI units except for Te [eV]. Each array is scalar, full-mesh or gas-only in
    mesh.kernel.gas_nodes order. Keys are potential, Te, Tg, the ion names in
    FLOW_IONS (Ar_plus, N2_plus, N_plus) and their *_source volumetric
    production rates. The density, electric field and neutral gas (at rest)
    are imposed. Use Project.solve() with
    ion_transport="momentum" to couple to the rest of the system.
    """
    cfg=dict(pressure=pressure, gas_temperature=gas_temperature, ion_cx_cross_section=ion_cx_cross_section,
             tolerance=tolerance, max_iterations=max_iterations, momentum_relaxation=momentum_relaxation)
    if (not all(np.isfinite(x) and x>0 for x in cfg.values()) or momentum_relaxation>1
            or max_iterations>50000 or int(max_iterations)!=max_iterations):
        raise ValueError("Invalid momentum settings")
    gas=mesh.kernel.gas_nodes
    args={}
    if not gas or "potential" not in fields or not any(name in fields for name in FLOW_IONS):
        raise ValueError("Expected gas mesh, potential and ion density")
    for name,field in fields.items():
        if name not in ("potential","Te","Tg",*FLOW_IONS) and name not in [s+"_source" for s in FLOW_IONS]:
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
    for ion in IONS+ARN_IONS:
        idx=ION_SPECS[ion]["index"]
        if ion+"_flux" not in result.series:continue
        rate=result.series["area"]@result.series[ion+"_flux"]
        if rate<=0:continue
        f=_core.ion_trace(base|dict(species=idx,seed=(seed+5287*idx)%(2**32)),rf)
        traces[ion]=dict(rate=rate,**f)
    if not traces and not _wafer_coverage(result,traces)["partial_result"]:
        raise ValueError("No incident ion flux")
    return traces

def append(result):
    p=result.model.parameters
    t0=time.perf_counter()
    histories=impacts(result,samples=p.ion_samples,seed=p.random_seed,
                      phase_steps=p.ion_phase_steps,collisions=p.ion_collisions,
                      elastic=p.ion_elastic_cross_section,max_steps=p.ion_max_steps)
    stats=result.stats
    series=result.series
    coverage=_wafer_coverage(result,histories)
    result.metadata["ion_transport"]=dict(model="1D3V periodic sheath",seed=p.random_seed,
        collision_model=p.ion_collisions,weighting="Bohm-flux mixture, conditional on arrival",
        sampling="independent histories for each populated species",source="Phelps 2005 (Ar+ in Ar), constant cross sections otherwise",
        collision_models={k:ION_SPECS[k]["collision_model"] for k in histories},**coverage)
    stats["seconds_ions_mcc"]=time.perf_counter()-t0
    stats["ion_samples"]=p.ion_samples*len(histories)
    total=coverage["tracked_flux_s"]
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
    if p.ion_collisions!="off" and (p.gas.get("N2",0)>0 or any(k in histories for k in CLUSTER_IONS)):
        if "ion_mix" not in result.warnings:result.warnings.append("ion_mix")
    if coverage["partial_result"] and "ion_species_omitted" not in result.warnings:
        result.warnings.append("ion_species_omitted")
    if len(samples)!=len(histories) and "ion_missing" not in result.warnings:
        result.warnings.append("ion_missing")
    if coverage["partial_result"] or len(samples)!=len(histories):
        # A repeated append must not expose a previous, fully normalized mixture.
        for key in ("iedf","iadf","iedf_energy","iedf_width","iadf_angle","ion_impact_phase",
                    "iead_probability","ion_phase_probability","ion_phase_energy","ion_heat_flux"):
            series.pop(key,None)
        for species in IONS+ARN_IONS:
            series.pop(species+"_iedf",None)
            series.pop(species+"_iadf",None)
        for key in ("ion_mean_ev","ion_se_ev","ion_mean_angle_deg","ion_impact_power"):
            stats.pop(key,None)
        result.wafer.data.pop("ion_heat_flux",None)
        return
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
