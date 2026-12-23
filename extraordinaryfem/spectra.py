"""Frozen-load frequency sweep using the full dispersive TM finite element system."""
from __future__ import annotations

import time
import numpy as np
from pydantic import Field,model_validator

from .config import Strict,quantity,changed


class WaveStudy(Strict):
    additional_levels:int=Field(default=0,ge=0,le=8)
    wave_pressure_levels:int=Field(default=0,ge=0,le=8)
    wave_pressure:float|None=Field(default=None,ge=0.,le=3.)
    pressure_poles:int|None=Field(default=None,ge=0,le=10)
    wave_fraction:float|None=Field(default=None,gt=0.,le=1.)
    max_nodes:int|None=Field(default=None,ge=100,le=500000)

    @model_validator(mode="after")
    def check_levels(self):
        if self.wave_pressure_levels and (self.wave_pressure==0. or self.wave_pressure_levels>self.additional_levels):
            raise ValueError("Choose a pressure response and enough additional levels for wave_pressure_levels")
        return self


class Spectrum(Strict):
    frequencies:list[float|str]=Field(min_length=1,max_length=4096)
    retune:bool=False

    @model_validator(mode="after")
    def validate_frequencies(self):
        hz=self.hz
        if not np.isfinite(hz).all() or np.min(hz)<=0 or np.max(hz)>1.e11:
            raise ValueError("Require finite frequencies in (0,100 GHz]")
        return self

    @property
    def hz(self):
        return np.asarray([quantity("microwave_frequency",v) for v in self.frequencies],dtype=float)


def prescribed(model,kernel,fields):
    """Complete a uniform or user supplied effective Drude load."""
    p=model.parameters
    if p.mode!="microwave":raise ValueError("Use a microwave model or a solved SWP result")
    fields={} if fields is None else dict(fields)
    if fields and set(fields)-{"physical_Te"} not in ({"ne","nu"},{"ne","nu","Te"}):
        raise ValueError("A prescribed TM plasma load requires ne and nu on the gas nodes")
    if "ne" not in fields and p.ne_initial:
        n=len(kernel.gas_nodes)
        collision=p.collision_frequency
        if not collision:
            from . import chemistry
            rates=chemistry.for_model(model)[0]
            collision=sum(v*np.interp(p.te_initial,rates["temperature"],rates[k+"_mt"])
                          for k,v in p.gas.items())*p.pressure/(chemistry.KB*p.gas_temperature)
        fields.update(ne=np.full(n,p.ne_initial),nu=np.full(n,collision))
    if fields:
        n=len(kernel.gas_nodes)
        if "Te" in fields and not p.wave_pressure:
            raise ValueError("Set wave_pressure to use an electron temperature field")
        if p.wave_pressure:fields.setdefault("Te",np.full(n,p.te_initial))
        for k,v in fields.items():
            a=np.asarray(v,dtype=float)
            if a.shape!=(n,) or not np.isfinite(a).all() or (a<0.).any() or (k in ("Te","physical_Te") and min(a)<=0.):
                raise ValueError(f"Invalid gas nodal field {k}")
            fields[k]=a
    return fields


def drude(r):
    p=r.model.parameters
    nodes=r.mesh.kernel.gas_nodes
    if p.mode=="microwave":
        if "drude_ne" in r.nodes:
            return {k:r.nodes["drude_"+k][nodes] for k in ("ne","nu","Te","physical_Te") if "drude_"+k in r.nodes}
        return prescribed(r.model,r.mesh.kernel,None)
    if p.mode!="swp":raise ValueError("Frequency scan requires a TM or SWP result")
    if r.convergence["extinct"]:return {}
    if not all(k in r.nodes for k in ("nu_ac","ac_inertia","ne")):
        raise ValueError("Missing AC transport response in this SWP result")
    inertia=r.nodes["ac_inertia"][nodes]
    extra=2.*np.pi*p.microwave_frequency*p.nonlocal_broadening
    fields=dict(ne=r.nodes["ne"][nodes]/inertia,nu=(r.nodes["nu_ac"][nodes]+extra)/inertia)
    # Keep the screening mass proportional to the physical ne/Te even
    # when the RF collision integral has an effective electron inertia.
    if p.wave_pressure:fields["Te"]=r.nodes["Te"][nodes]/inertia
    return fields


def wave_grid(r,fields):
    """Prolong gas-local fields and reproduce the solved EM discretization."""
    if "wave_marks" not in r.series:return r.mesh,fields
    from .mesh import Mesh,checked
    x,t,mat,bd,values=r.mesh.kernel.wave_grid(r.series["wave_marks"],fields)
    fine=checked(Mesh(x,t,mat,bd))
    if len(fine.points)!=r.stats["wave_nodes"]:raise ValueError("Inconsistent wave history")
    return fine,values


def frozen_model(model, **changes):
    """Take the TM settings of a discharge. The load is supplied separately."""
    from .config import CLUSTER_DEFAULTS, PHASE2_DEFAULTS
    return changed(model,dict(mode="microwave",bias_mode="off",sheath_domain="fixed",wave_response="linear",ar_newton=False,
        n2_plus_closure="off",vv_heating=False,rate_cache="off",he_penning=6.8e-17,**PHASE2_DEFAULTS,**CLUSTER_DEFAULTS,
        wall_h_recombination=.1,he_h2_penning_fraction=0.,h2_energy_max_ev=120.,
        ne_initial=0.,ion_transport="drift_diffusion",vibration_model="off",electron_samples=0,electron_wave_refinements=0,
        ion_samples=0,hybrid_iterations=0,gas_model="reservoir",rate_model="inlet",coulomb="off",**changes))


def resolve(r,additional_levels,changes):
    from .project import Project
    p=r.model.parameters
    allowed={"wave_pressure","pressure_poles","pressure_solver","wave_fraction","wave_pressure_levels","tm_basis","max_nodes","phase_deg","coherent",
             "microwave_power","inner_power_fraction","matching","matching_inner","matching_outer",
             "microwave_frequency","microwave_reference","wall_conductivity","port_model"}
    if set(changes)-allowed:
        raise ValueError("Expected a TM wave override, got "+", ".join(sorted(set(changes)-allowed)))
    if changes.get("wave_pressure", 3) != 3:
        changes.setdefault("pressure_poles", 0)
    # Pressure marks belong to the grid being reconstructed. Opt in
    # separately for new levels, which can use a different pressure law.
    changes.setdefault("wave_pressure_levels",0)
    # Keep the parent model intact. Frozen TM loads carry no discharge
    # equations, including the opt-in Ar/N2 tracers and cluster closure.
    model=frozen_model(r.model,wave_refinements=additional_levels,**changes)
    fields=drude(r)
    if fields and "Te" not in fields:
        if p.mode=="swp":
            nodes=r.mesh.kernel.gas_nodes
            fields["Te"]=r.nodes["Te"][nodes]/r.nodes["ac_inertia"][nodes]
        elif "drude_effective_Te" in r.nodes:
            fields["Te"]=r.nodes["drude_effective_Te"][r.mesh.kernel.gas_nodes]
        elif model.parameters.wave_pressure:fields["Te"]=np.full_like(fields["ne"],p.te_initial)
    if p.mode=="swp" and fields:
        fields["physical_Te"]=r.nodes["Te"][r.mesh.kernel.gas_nodes]
    mesh,fields=wave_grid(r,fields)
    def solve_wave():
        load=dict(fields)
        if not model.parameters.wave_pressure:load.pop("Te",None)
        return Project(model)._single(fields=load,mesh_override=mesh)
    result=solve_wave()
    diagnostic={k:v.tolist() for k,v in result.series.items() if k.startswith("wave_level_")}
    transport_marks=np.r_[r.series.get("wave_marks",[]),result.series.get("wave_marks",[])]
    if "wave_marks" in result.series:
        mesh,fields=wave_grid(result,fields)
        model=changed(model,dict(wave_refinements=0,wave_pressure_levels=0))
        limited=result.stats.get("wave_limited")
        result=solve_wave()
        if limited:result.warnings.append("wave_budget")
    if "Te" in fields and not model.parameters.wave_pressure:
        # A later local -> pressure comparison must not silently substitute
        # the uniform seed temperature for the effective AC temperature.
        effective=np.zeros(len(mesh.points))
        effective[mesh.kernel.gas_nodes]=fields["Te"]
        result.nodes["drude_effective_Te"]=effective
    if len(transport_marks):result.series["transport_wave_marks"]=transport_marks
    result.metadata["frozen_wave"]={"source":r.origin(),"source_converged":r.convergence["converged"],
        "source_mesh":r.mesh.digest,"source_wave_levels":r.stats.get("wave_levels",0),
        "additional_levels":additional_levels,"history":diagnostic}
    if changes["wave_pressure_levels"]:
        result.metadata["frozen_wave"]["wave_pressure_levels"]=changes["wave_pressure_levels"]
    if r.assessment.get("research_only"):
        result.metadata["frozen_wave"]["research_only"]=True
    return result


def scan(r,spec: Spectrum,notify=None):
    p=r.model.parameters
    mesh,data=wave_grid(r,drude(r))
    k=mesh.kernel
    f=spec.hz
    params=r.model.native()
    if p.matching=="automatic" and not spec.retune:
        params.update(matching=2.,rho1r=r.stats["rho1_re"],rho1i=r.stats["rho1_im"],
                      rho2r=r.stats["rho2_re"],rho2i=r.stats["rho2_im"])
    media=[d.numeric() for d in r.model.materials]
    values={}
    start=time.perf_counter()
    for low in range(0,len(f),64):
        hz=f[low:low+64]
        out=k.tm_table(params,media,data,hz,np.full_like(hz,p.inner_power_fraction),
                       np.full_like(hz,np.deg2rad(p.phase_deg)))
        for name,column in out.items():
            if name not in values:values[name]=np.full(len(f),np.nan)
            values[name][low:low+len(column)]=column
        if notify:notify(low+len(hz),len(f),dict(frequency_Hz=float(hz[-1]),absorbed=float(out["absorbed"][-1])))
    peak=int(np.argmax(values["absorbed"]))
    return dict(kind="spectrum",frozen_load=True,source_converged=r.convergence["converged"],
        retuned=bool(spec.retune and p.matching=="automatic"),
        mesh_hash=mesh.digest,source_mesh_hash=r.mesh.digest,reference_Hz=p.microwave_frequency,frequency_Hz=f.tolist(),
        power_reference=p.microwave_reference,elapsed_s=time.perf_counter()-start,
        values={k:[float(x) if np.isfinite(x) else None for x in column] for k,column in values.items()},
        peak_absorption_at_Hz=float(f[peak]),peak_absorption_W=float(values["absorbed"][peak]),
        max_power_error=float(max(abs(values["em_error"]))),
        note="Frozen effective Drude density and damping from the original frequency. The guide boundary, dielectric factors and metal impedance are recomputed at each sample.")
