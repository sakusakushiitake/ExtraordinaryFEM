"""Single-solve driver adapters. Re-entry options are local to each invocation."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Callable
from uuid import uuid4

import numpy as np

from . import chemistry, _core
from .config import Model
from .mesh import Mesh
from .result import Result


@dataclass
class Run:
    model: Model
    mesh: Mesh
    kernel: object
    native: dict
    materials: list
    meta: dict
    warnings: list
    begin: float
    tmesh: float
    progress: Callable | None
    checkpoint: str | Path | None
    resume: bool
    initial: Result | dict | None
    fields: dict | None
    shared: dict | None
    heating: np.ndarray | None
    pulse: tuple | None
    registered: tuple | None


def record_execution(result):
    p, s = result.model.parameters, result.stats
    precision = int(s.get("charge_factor_precision", 0)) or None
    actual = {name: ("nd" if s[name+"_nd"] else "amd")
              for name in ("gas", "wave", "stokes") if name+"_nd" in s}
    result.metadata["execution_profile"] = dict(
        charge_solver=p.charge_solver if s.get("charge_active") or precision else None,
        factor_precision=precision, charge_double_fallbacks=int(s.get("charge_double_fallbacks",0)),
        schur_fallbacks=int(s.get("schur_fallbacks",0)),
        ordering=p.ordering, ordering_used=actual, parallel_front=p.parallel_front,
        front_workers={k:int(s[k+"_front_workers"]) for k in actual if k+"_front_workers" in s},
        fmg_requested=p.fmg, fmg=bool(result.metadata.get("fmg_levels")),
        avx2=bool(_core.avx2), transport_relaxed_iters=int(s.get("transport_relaxed_iters",0)))
    result.metadata["backend"] = ("C++20 CPU FP64 + FP32 charge factors" if precision == 32
                                  else "C++20 CPU FP64")


def _finish_coupled(run, raw, details, check):
    from .power import audit

    if run.model.parameters.mode=="swp" and raw["stats"].get("feed_forward",0.)>10*raw["stats"].get("incident",0.):
        run.warnings.append("strong_matching")
    raw["warnings"].extend(run.warnings)
    run.meta.update(details,solve_seconds=time.perf_counter()-run.tmesh,total_seconds=time.perf_counter()-run.begin)
    result=Result(run.model,run.mesh,raw,run.meta)
    audit(result)
    check(result)
    if run.model.parameters.mode=="swp":
        from .resonance import attach
        attach(result)
    record_execution(result)
    return result


def silane(run):
    from . import silane as r1

    if run.resume or run.fields is not None or (run.initial is not None and not isinstance(run.initial,Result)):
        raise ValueError("Supply a certified silane Result for continuation")
    raw,details=r1.solve(run.model,run.mesh,run.initial,run.progress,registered=run.registered)
    if run.model.parameters.mode=="swp":
        if "ac_inertia" not in raw["nodes"] or "Hphi_inner_re" not in raw["nodes"]:
            raise RuntimeError("Rebuild the native module for the R1 TM drive")
        details.update(general_drive="tm",deposition_prediction=False)
    return _finish_coupled(run,raw,details,r1.audit)


def general_plasma(run):
    from .general_plasma import icp, certify

    if run.resume or run.fields is not None or (run.initial is not None and not isinstance(run.initial,Result)):
        raise ValueError("Use a matching GeneralPlasma discharge for continuation")
    raw,details=icp(run.model,run.mesh,run.initial,run.progress)
    return _finish_coupled(run,raw,details,certify)


def _coefficients(run):
    model,meta,shared=run.model,run.meta,run.shared
    p=model.parameters
    if p.rate_cache=="adaptive":
        from .local_rates import plasma_provider
        if shared is None:rates,u,f=plasma_provider(model)
        else:
            if "rates" not in shared:shared["rates"]=plasma_provider(model)
            rates,u,f=shared["rates"]
        meta.update(rate_cache="adaptive",moment_model_key=f.model_key)
    elif shared is None:
        rates,u,f=chemistry.for_model(model)
    else:
        # A solve-local table. Only geometry, mesh and numerical
        # tolerances vary between free-boundary and FMG stages.
        if "rates" not in shared:shared["rates"]=chemistry.for_model(model)
        rates,u,f=shared["rates"]
    meta.update(chemistry=chemistry.metadata(model.chemistry),eedf=p.eedf,coulomb=p.coulomb,
                temperature_interval=[rates["temperature"][0],rates["temperature"][-1]],
                plasma_model=p.transport_model+" bulk + two matched sheaths",experimentally_validated=False)
    return rates,u,f


def plasma(run):
    model,meta=run.model,run.meta
    p=model.parameters
    rates,u,f=_coefficients(run)
    meta["ar_n2_kinetics"]=dict(**model.kinetic_options(),
        rotation_heat=("external_bath" if not p.gas_heat else
                       "signed" if p.n2_rotation=="reversible" else "vibration_only"))
    if p.vibration_vdf=="two_moment":
        meta["ar_n2_kinetics"].update(vibration_products=p.vibration_products,
            vibration_pumping=p.vibration_pumping, pumping_weights=(
                "shifted_cross_sections_maxwellian_46" if p.vibration_pumping=="state_resolved"
                else "low_band_only"))
    meta.update(vibration_model=p.vibration_model,bulk_ion_transport=p.ion_transport,gas_model=p.gas_model,rate_model=p.rate_model,
                rate_axes={k:rates[k].tolist() for k in ("tg_grid","fraction_grid","dissociation_grid","vibration_energy_grid","ionization_grid") if k in rates})
    if p.cluster_ions=="ar2":
        from .arn import ion_metadata
        from .config import ArNIonRates
        meta["cluster_ions"]=dict(model="ar2",ions=["Ar_plus","Ar2_plus"])
        meta["arn_ions"]=ion_metadata(ArNIonRates(),dimer=True)
    elif p.cluster_ions!="off":
        meta["cluster_ions"]=dict(model=p.cluster_ions,ions=["Ar_plus","N2_plus","N_plus","N4_plus"]+(["N3_plus"] if p.cluster_ions=="n3_n4" else []),
                                  n4_ar_efficiency=p.n4_ar_efficiency,n4_breakup_law=p.n4_breakup_law,n4_b4=p.n4_b4)
    if p.arn_ions is not None:
        from .arn import ion_metadata
        meta["arn_ions"]=ion_metadata(p.arn_ions)
        meta["cluster_ions"]["ions"].extend(meta["arn_ions"]["ions"])
    from .physics_db import mechanism
    meta["reaction_network"]=mechanism(model).catalog()
    return _discharge(run,rates,u,f)


def dc_glow(run):
    model,meta,native,warnings=run.model,run.meta,run.native,run.warnings
    p=model.parameters
    rates,u,f=_coefficients(run)
    if not native["glow_lfa"]:
        from .physics_db import mechanism
        meta["reaction_network"]=mechanism(model).catalog()
    if native["glow_lfa"]:
        meta.update(plasma_model="DC local-field Poisson–SG, effective cation, fixed neutral temperature",eedf="two_term")
    if native["glow_lfa"] and p.dc_transport_floor_td:
        rates=dict(rates)
        minimum=p.dc_transport_floor_td*1.e-21*p.pressure/(chemistry.KB*p.gas_temperature)
        for key in ("electron_mu","electron_D"):
            rates[key]=np.interp(np.maximum(rates["field"],minimum),rates["field"],rates[key])
        warnings.append("dc_floor")
    return _discharge(run,rates,u,f)


def pic(run):
    model,meta=run.model,run.meta
    p=model.parameters
    meta.update(plasma_model="1D3V electrostatic PIC/MCC, Ar, absorbing plane electrodes",
        chemistry={"origin":"bundled_literature","dataset_id":"phelps-1999-ar-becker",
            "source":"https://doi.org/10.1088/0963-0252/8/3/201","ion_model":p.pic_ion_fit,"revision":"ar-fig3-r2",
            "thresholds_ev":[11.55,15.76]} if p.pic_cross_sections=="becker" else chemistry.metadata(model.chemistry),
        eedf="particle histogram",experimentally_validated=False,dimensions=1)
    init,_,notify,start=_start_discharge(run)
    from .pic import solve
    return _finish(run,solve(model,init,notify),start)


def rf_fluid(run):
    model,meta=run.model,run.meta
    p=model.parameters
    if p.rf_electron_model!="project":
        from . import becker
        rates={}
        meta.update(chemistry=becker.metadata(),eedf="tabulated eight-term Boltzmann moments",
                    experimentally_validated=False)
    else:
        rates,_,_=_coefficients(run)
    meta.update(plasma_model="Time-resolved planar RF fluid, Ar, "+p.rf_discretization,
                dimensions=1,rf_history="last RF period",electron_transport=p.electron_transport if p.rf_electron_model=="project" else p.rf_electron_model,
                ion_transport=p.ion_transport,ion_drag=p.rf_drag)
    init,_,notify,start=_start_discharge(run)
    from .rf_fluid import solve
    return _finish(run,solve(model,init,rates,notify),start)


def _initial(run):
    model,mesh,meta,native=run.model,run.mesh,run.meta,run.native
    initial,resume,checkpoint=run.initial,run.resume,run.checkpoint
    heating,pulse,progress=run.heating,run.pulse,run.progress
    p=model.parameters
    seed_stats=None
    if (p.rate_cache=="adaptive" and p.vibration_model=="transport" and initial is None
            and not resume and p.max_iterations>=120):
        # Strong superelastic heating can make an ignition trial
        # inaccessible. Continue from v=0 on the very same mesh.
        from .project import Project
        seed=Project(model).set_parameters(vibration_model="off",vv_heating=False,
               tolerance=max(.005,p.tolerance),max_iterations=p.max_iterations//3)
        start_state=seed._single(mesh_override=mesh,progress=progress)
        seed_stats=start_state.stats
        native["max_iterations"]-=int(seed_stats["iterations"])
        meta["vibration_start"]={"iterations":int(seed_stats["iterations"]),
                "converged":start_state.convergence["converged"],
                "seconds":start_state.metadata["total_seconds"]}
        if start_state.convergence["converged"] and not start_state.convergence.get("extinct"):
            initial=start_state
    if isinstance(initial,Result):
        if initial.model.geometry!=model.geometry:
            raise ValueError("Continuation requires the same geometry")
        if p.mode=="rf_fluid":
            from .rf_fluid import initial as phase_seed
            init=phase_seed(model,initial)
        else:init=initial.initial_state(mesh)
        meta["continued_from_mesh"]=initial.mesh.digest
    else:init=initial or {}
    if heating is not None:
        native["nonlinear_heat_shape"]=1.
        init=dict(init,nonlinear_heat_shape=heating)
    if pulse is not None:
        dt, prior = pulse
        native["pulse_dt"]=dt
        init=init | {"prior_"+k:v for k,v in prior.items()}
    if resume:
        if not checkpoint:raise ValueError("Specify the saved checkpoint")
        with np.load(checkpoint,allow_pickle=False) as h:
            if h["mesh_hash"].item()!=mesh.digest:raise ValueError("Checkpoint mesh mismatch")
            saved=h["model"].item()
            previous=Model.model_validate_json(saved)
            # Require a complete current checkpoint before comparing physical inputs.
            a=previous.frozen_kinetics().model_dump(mode="json")
            if json.loads(saved)!=a:
                raise ValueError("Checkpoint model schema mismatch")
            b=model.frozen_kinetics().model_dump(mode="json")
            for x in [a,b]:
                for k in ("max_iterations","tolerance","anderson","relaxation"):x["parameters"].pop(k)
            if a!=b:raise ValueError("Checkpoint physics mismatch")
            init={k:h[k] for k in h.files if k not in ("mesh_hash","model","iteration")}
            meta["resumed_at"]=int(h["iteration"])
    return init,seed_stats


def _start_discharge(run):
    model,mesh=run.model,run.mesh
    progress,checkpoint=run.progress,run.checkpoint
    init,seed_stats=_initial(run)
    def notify(i,metrics,state):
        if checkpoint and state is not None:
            dest=Path(checkpoint);dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_name(dest.name+"."+uuid4().hex+".tmp")
            with tmp.open("wb") as h:
                np.savez(h,mesh_hash=mesh.digest,iteration=i,model=model.frozen_kinetics().model_dump_json(),**state)
            os.replace(tmp,dest)
        if progress:progress(i,metrics)
    return init,seed_stats,notify if checkpoint or progress else None,time.perf_counter()


def _discharge(run,rates,u,f):
    model,meta,native,shared=run.model,run.meta,run.native,run.shared
    p,kernel,mt=model.parameters,run.kernel,run.materials
    init,seed_stats,notify,start=_start_discharge(run)
    cache=None if shared is None else shared.get("cache")
    if shared and shared.get("transfer"):
        native["fmg_transfer"]=1.
        if shared.get("final_tolerance")==p.tolerance:
            native["fmg_fine"]=1.
    if shared and shared.get("prolongation") and p.anderson_qr and p.anderson:
        # Use the QR corrector's effective damping from the first
        # smoothing step on an already converged coarse seed.
        native["relaxation"]=max(p.relaxation,min(.30,2*p.relaxation))
    if p.rate_cache=="adaptive":
        raw=kernel.discharge(native,mt,rates,init,notify,cache,f.prepare)
        f.finish(raw,kernel)
        if seed_stats:
            for k in ("iterations","core_seconds","direct_solves","interpolation_hits","rejected_steps",
                      "refinement_requests","evictions","branch_conflicts","reconstruction_solves",
                      "seconds_direct","seconds_lookup","seconds_reconstruction"):
                raw["stats"][k]=raw["stats"].get(k,0)+seed_stats.get(k,0)
            for k in ("moment_cache_peak_bytes","transport_scratch_peak_bytes","index_peak_bytes",
                      "reconstruction_peak_bytes"):
                raw["stats"][k]=max(raw["stats"][k],seed_stats.get(k,0))
        meta["moment_spots"]=getattr(f,"diagnostics",[])
        meta["moment_digest"]=f.fingerprint()
        meta["moment_publications"]=f.publications.hexdigest()
    elif p.ar_newton:
        from .argon_newton import discharge
        raw,meta["ar_newton"]=discharge(kernel,native,mt,rates,init,notify)
    else:raw=kernel.discharge(native,mt,rates,init,notify,cache)
    if p.mode in ("swp","icp"):
        raw["stats"]["critical_density"]=chemistry.ME*chemistry.EPS0*(2*np.pi*p.microwave_frequency/chemistry.EV)**2
    if p.rate_cache=="off" and "Te" in raw["nodes"]:
        te=raw["nodes"]["Te"][kernel.gas_nodes]
        _eedf(raw,te,kernel,rates,u,f)
    return _finish(run,raw,start,rates,u,f)


def em(run):
    model,mesh,native=run.model,run.mesh,run.native
    p,kernel,mt=model.parameters,run.kernel,run.materials
    fields,warnings=run.fields,run.warnings
    kind={"microwave":"tm","magnetic":"te","edge":"mfem","electrostatic":"scalar","conduction":"scalar","cavity_tm":"cavity_tm","cavity_te":"cavity_te","surface_mode":"surface_mode"}[p.mode]
    fields={} if fields is None else dict(fields)
    if kind=="tm":
        from .spectra import prescribed
        fields=prescribed(model,kernel,fields)
    start=time.perf_counter()
    raw=kernel.field(kind,native,mt,fields)
    if kind=="tm":
        for k,v in fields.items():
            arr=np.zeros(len(mesh.points))
            arr[kernel.gas_nodes]=v
            raw["nodes"]["drude_"+k]=arr
        if "chi_rms" in raw["nodes"] and "wave_modulation" not in raw["nodes"]:
            chi=raw["nodes"]["density_potential_rms" if p.pressure_poles else "chi_rms"]
            mod=np.zeros_like(chi)
            ix=kernel.gas_nodes
            mod[ix]=chi[ix]/((1. if p.pressure_poles else p.wave_pressure)*np.asarray(fields.get("physical_Te",fields["Te"])))
            raw["nodes"]["wave_modulation"]=mod
            raw["stats"]["wave_modulation_max"]=float(np.max(mod))
            if np.max(mod)>.2:warnings.append("wave_nonlinear")
    return _finish(run,raw,start)


def _finish(run,raw,start,rates=None,u=None,f=None):
    model,mesh,meta,native=run.model,run.mesh,run.meta,run.native
    p,kernel,mt=model.parameters,run.kernel,run.materials
    progress,warnings=run.progress,run.warnings
    begin,tmesh=run.begin,run.tmesh
    if model.discharge and raw["stats"].get("sheath_width",0)>model.geometry.gap:
        warnings.append("overlap")
    end=time.perf_counter()
    meta.update(total_seconds=end-begin,coefficients_seconds=start-tmesh,solve_seconds=end-start)
    s=raw["stats"]
    if p.arn_ions is not None and "ArN2_plus" not in raw["nodes"]:
        raise RuntimeError("Rebuild the native module for Ar-N ion feedback")
    if p.cluster_ions=="ar2":
        if "Ar2_plus" not in raw["nodes"]:
            raise RuntimeError("Rebuild the native module for Ar2+ transport")
        if any(np.any(raw["nodes"][k]) for k in ("N2_plus","N_plus","N4_plus","N3_plus","ArN_plus","ArN2_plus")):
            raise ValueError("Pure Ar dimer transport requires a nitrogen-free initial state")
    if p.wave_pressure_levels and "wave_level_nodes" in raw["series"] and "wave_level_pressure_focus" not in raw["series"]:
        raise RuntimeError("Rebuild the native module for pressure-focused refinement")
    if "ar_n2_kinetics" in meta:
        from .rotation import energy_diagnostics
        meta["ar_n2_kinetics"].update(triplet_active=bool(s.get("triplet_coupled")),
                                      rotation_restart_enabled=p.n2_rotation_restart,
                                      rotation_restart_eligible=bool(s.get("rotation_restart_eligible")))
        if s.get("coupling_restart_iteration"):
            warnings.append("coupling_restart")
        if p.gas.get("N2"):
            energy=energy_diagnostics(s)
            if energy.get("floor_alone_exceeds") and not energy["local_passed"]:
                warnings.append("electron_floor_residual")
            if p.n2_rotation=="reversible" and p.kinetic_grid=="uniform":
                warnings.append("rotation_uniform_grid")
            if s.get("rotation_restart_iteration"):
                warnings.append("rotation_restart")
        if p.vibration_products or p.vibration_pumping=="state_resolved":
            warnings.append("vibration_reconstruction")
        if "vibration_N_source_s" in s and s.get("N_production_s",0.)>0:
            s["vibration_N_share"]=s["vibration_N_source_s"]/s["N_production_s"]
    if s.get("feed_forward",0)>10*s.get("incident",0):warnings.append("strong_matching")
    if "float_voltage" in s and p.linear_solver=="amg":warnings.append("scalar_amg_fallback")
    raw["warnings"].extend(warnings)
    result=Result(model,mesh,raw,meta)
    if p.electron_samples and p.mode in ("swp","icp","ccp") and "Te" in result.nodes:
        from . import kinetics
        if p.hybrid_iterations:
            def resolve(state,outer):
                def notify_hybrid(i,metrics,unused):
                    if progress:progress(i,metrics|{"hybrid_iteration":outer})
                data=kernel.discharge(native,mt,rates,state,notify_hybrid if progress else None)
                if "critical_density" in s:data["stats"]["critical_density"]=s["critical_density"]
                if "Te" in data["nodes"]:
                    _eedf(data,data["nodes"]["Te"][kernel.gas_nodes],kernel,rates,u,f)
                extra=[w for w in warnings if w not in ("strong_matching","overlap")]
                if data["stats"].get("feed_forward",0)>10*data["stats"].get("incident",0):extra.append("strong_matching")
                if data["stats"].get("sheath_width",0)>model.geometry.gap:extra.append("overlap")
                data["warnings"].extend(extra)
                return Result(model,mesh,data,meta)
            result=kinetics.hybrid(result,resolve)
        else:kinetics.merge(result,kinetics.run(result))
        meta["total_seconds"]=time.perf_counter()-begin
    if p.ion_samples and p.mode in ("swp","icp","ccp") and "wafer_charge" in result.series:
        from . import ions
        ions.append(result)
        meta["total_seconds"]=time.perf_counter()-begin
    from .power import audit
    audit(result)
    # The assembled power ledger is available only after Python postprocessing.
    if result.stats.get("converged") and result.stats.get("worst_power_error",0.)>.01:
        result.stats.update(post_finish_check_failed=1.,post_finish_failed_power_ledger=1.)
        result.warnings.append("post_finish_check_failed")
    if p.mode in ("swp","microwave"):
        from .resonance import attach
        attach(result)
    meta["total_seconds"]=time.perf_counter()-begin
    record_execution(result)
    return result


def _eedf(raw,te,kernel,rates,u,f):
    if len(u)>1 and not np.allclose(np.diff(u),u[1]-u[0],rtol=1.e-10,atol=1.e-12):
        from .kinetic_grid import widths_from_centres
        raw["series"]["energy_width_ev"]=widths_from_centres(u)
    avg=np.average(te,weights=kernel.volumes)
    if "ionization_fraction" in raw["nodes"]:
        from .local_rates import average_distributions
        by_volume,by_particle=average_distributions(rates,f,raw["nodes"],kernel)
        raw["series"].update(energy_ev=u,eedf=np.sqrt(u)*by_volume,eedf_density=np.sqrt(u)*by_particle)
        raw["stats"]["Te_volume_average"]=float(avg)
        w=kernel.volumes*raw["nodes"]["ne"][kernel.gas_nodes]
        raw["stats"]["Te_electron_average"]=float(np.average(te,weights=w))
        return
    temp=rates.get("field",rates["temperature"])
    value=raw["stats"].get("mean_field",avg)
    idx=int(np.clip(np.searchsorted(temp,value),1,len(temp)-1))
    mix=np.clip((value-temp[idx-1])/(temp[idx]-temp[idx-1]),0,1)
    if "ionization_grid" in rates:
        x=rates["ionization_grid"]
        v=raw["stats"]["ionization_avg"]
        j=int(np.clip(np.searchsorted(x,v),1,len(x)-1))
        a=np.clip((v-x[j-1])/(x[j]-x[j-1]),0,1)
        block=f.reshape(len(x),len(temp),-1)
        f=(1-a)*block[j-1]+a*block[j]
    raw["series"].update(energy_ev=u,eedf=np.sqrt(u)*((1-mix)*f[idx-1]+mix*f[idx]))
    raw["stats"]["Te_volume_average"]=float(avg)
