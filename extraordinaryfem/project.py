"""Common entry point for Python, REST workers, command line and WebView2."""
from __future__ import annotations
from pathlib import Path
import os
import platform
import time
from uuid import uuid4
import numpy as np
from . import chemistry, _core
from .config import Model, changed, ar_n2_physics
from .geometry import topology,partition
from .mesh import build
from .result import Result,WARNINGS
TEMPLATES=("swp_300mm","swp_nested","swp_50ohm","swp_he","swp_he_n2","swp_ar_o2","swp_he_o2","swp_he_h2","swp_ar_h2","swp_sih4_ar","swp_915_ring","swp_2ghz","yasaka_2013","nagatsu_1999","icp_300mm","icp_ar_o2","icp_sih4_ar","kang_2011","kang_2011_ar","shin_2022","ccp_300mm","dc_glow","magnetic","parallel_plate","coax","circular","cavity","rf_argon_1torr","rf_becker_20pa","rf_becker_40pa","rf_becker_80pa","pic_ar_20pa","pic_ar_40pa","pic_ar_80pa")
VERSION="0.1.0"

def capabilities():
    gpu = _core.gpu_info()
    backend = f"C++20 OpenMP ({_core.rate_threads()}T) + OpenCL GPU ({gpu['selected_device']})" if gpu.get("available") else f"C++20 CPU OpenMP ({_core.rate_threads()}T) FP64"
    return dict(version=VERSION,templates=list(TEMPLATES),schema=Model.model_json_schema(),
                reference_nd=_core.mfem, backend=backend,
                cpu_cores=os.cpu_count() or 1, omp_threads=_core.rate_threads(), gpu=gpu,
                warnings=WARNINGS,
                units="SI except eV, sccm, phase_deg", validated_hardware=False,
                closures=["axisymmetric_m0","quasineutral_ambipolar","poisson_sg_bulk","periodic_current_sheath","shift_invert_cavity",
                           "steady_stokes","trace_species","two_term_or_maxwellian",
                           "nonlinear_longitudinal","pulse_envelope","helium_swp","electronegative_swp"],
                data=chemistry.metadata(),benchmark={"speedup":None,"peak_memory_ratio":None})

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


class AutoContinuationError(RuntimeError):
    """solve(auto_continue=True) stopped before the requested condition.

    partial_result is the last intermediate Result (or None), tagged with the
    continuation_incomplete warning and metadata['auto_continuation']. It is
    not a solution at the requested pressure or mesh size."""
    def __init__(self,message,*,partial_result=None,requested=None,reached=None,stages=None,reason="",direct_attempt=None):
        super().__init__(message)
        self.partial_result=partial_result
        self.requested=dict(requested or {})
        self.reached=dict(reached or {})
        self.stages=list(stages or [])
        self.reason=reason
        self.direct_attempt=dict(direct_attempt or {})


class Project:
    def __init__(self,model=None):
        self.model=Model.model_validate(model or {}) if not isinstance(model,Model) else model.model_copy(deep=True)
        self._mesh=None
        self._local_collisions=None

    def provenance(self,db=None):
        from .physics_db import provenance_report
        return provenance_report(self,db=db)

    def export_citations(self,fmt="markdown",db=None):
        from .physics_db import export_citations
        return export_citations(self,fmt,db=db)

    def _physics(self,field,value):
        from .physics_db import PhysicsSelection
        data=(self.model.physics or PhysicsSelection()).model_dump()
        if field=="datasets":data[field].update(value)
        else:data[field].append(value)
        self.model.physics=PhysicsSelection.model_validate(data)
        return self

    def with_physics_dataset(self,target,revision_key):
        return self._physics("datasets",{target:revision_key})

    def with_channel_override(self,**kw):
        return self._physics("channel_overrides",kw)

    def with_reaction_override(self,**kw):
        return self._physics("reaction_overrides",kw)

    def with_collision_dataset(self,manifest,file):
        """Resolve approved local bytes only during solve. No paths in the project or HDF5."""
        if "SiH4" not in self.model.parameters.gas:raise ValueError("Expected a silane project")
        if self.model.parameters.collision_dataset_id:raise ValueError("Conflicting collision sources")
        self._local_collisions=(manifest,Path(file))
        return self

    def with_registered_collisions(self,pin):
        """Bind a portable pin. Resolution uses EFEM_COLLISION_REGISTRY."""
        if self._local_collisions is not None:raise ValueError("Conflicting collision sources")
        return self.set_parameters(**pin.parameters())

    def with_lxcat(self,file,*,source="local_lxcat",license_name="user_supplied",version="local",retrieved=None):
        """Register a local BOLSIG+/LXCat Ar/N2/N text file and bind it to this project."""
        key=chemistry.register(file,source=source,license_name=license_name,version=version,retrieved=retrieved)
        self.model=changed(self.model,{"chemistry":key})
        self._mesh=None
        return self

    @classmethod
    def from_template(cls,name="swp_300mm"):
        return cls(Model.template(name))
    @classmethod
    def load(cls,file):
        return cls(Model.model_validate_json(Path(file).read_text(encoding="utf-8-sig")))
    def save(self,file):
        Path(file).write_text(self.model.model_dump_json(indent=2),encoding="utf8")
    def set_parameters(self,**changes):
        self.model=changed(self.model,changes)
        self._mesh=None
        return self
    def with_ar_n2_physics(self,level="validated",**overrides):
        """Apply config.ar_n2_physics(level, **overrides) (Ar/N2 physical preset)."""
        return self.set_parameters(**ar_n2_physics(level,**overrides))
    def species_catalog(self):
        """List species, reactions, electrode returns and local data availability."""
        from .species_catalog import catalog
        return catalog(self.model)
    def validate(self):
        model=Model.model_validate(self.model.model_dump())
        topology(model)
        p=model.parameters
        w=[]
        if p.arn_ions is not None:w.append("arn_sensitivity")
        if p.cluster_ions=="ar2":w.append("argon_dimer")
        if "SiH4" in p.gas and p.mode in ("swp","microwave"):w.append("silane_swp")
        if p.pressure<2.7 and model.discharge:w.append("low_pressure")
        if (p.pressure<1 or p.pressure>1000 or p.microwave_power>1000 or
            (p.microwave_frequency>2e9 and p.mode in ("swp","microwave","edge"))):w.append("outside_range")
        if model.geometry.template=="swp_300mm" and model.geometry.window<3*model.mesh.size*model.mesh.wall_factor:
            w.append("thin_window")
        if model.discharge and p.bias_frequency>50e6 and p.bias_mode!="off":w.append("high_frequency_ccp")
        if p.mode=="edge" and not _core.mfem:raise ValueError("Rebuild with EFEM_MFEM enabled")
        if p.mode=="edge" and (p.matching!="off" or p.wall_conductivity or p.ne_initial):
            raise ValueError("Reference ND solve uses a passive cavity. Set matching off, wall conductivity=0 and ne_initial=0.")
        if p.mode=="conduction":
            for k,poly in partition(model)[0]:
                if model.materials[k].conductivity<=0:raise ValueError("Each DC conductor needs positive conductivity")
        if model.discharge:chemistry.load(model.chemistry)
        return {"valid":True,"warnings":[{"code":k,"message":WARNINGS[k]} for k in w]}
    def mesh(self):
        if self.model.parameters.mode in ("pic","rf_fluid"):
            from .pic import slab
            from .rf_fluid import grid
            self._mesh=slab(self.model,grid(self.model) if self.model.parameters.mode=="rf_fluid" else None)
        else:self._mesh=build(self.model)
        return self._mesh
    def solve(self,*,progress=None,checkpoint=None,resume=False,initial=None,fields=None,auto_continue=False,
              wave_response=None):
        if wave_response is not None:
            case=Project(self.model).set_parameters(wave_response=wave_response)
            case._local_collisions=self._local_collisions
            return case.solve(progress=progress,checkpoint=checkpoint,resume=resume,initial=initial,
                              fields=fields,auto_continue=auto_continue)
        if resume and initial is not None:raise ValueError("Choose either a checkpoint or an initial state")
        mode=self.model.parameters.mode
        if isinstance(initial,Result) and mode not in ("swp","icp","ccp","rf_fluid"):
            raise ValueError("Solution continuation requires a coupled discharge or a planar RF fluid run")
        if auto_continue and initial is None and not resume and mode in ("swp","icp","ccp"):
            return self._solve_auto_continue(progress=progress,checkpoint=checkpoint,fields=fields)
        kw=dict(progress=progress,checkpoint=checkpoint,resume=resume,initial=initial,fields=fields)
        if self.model.parameters.wave_response!="linear":
            from .axis_harmonics import coupled
            if resume or checkpoint is not None or fields is not None:
                raise ValueError("Nonlinear SWP uses result continuation; checkpoint and prescribed fields are unavailable")
            result=coupled(self,progress,initial)
            record_execution(result)
        elif self.model.parameters.sheath_domain!="fixed":
            from .sheath_domain import solve
            result=solve(self,**kw)
            record_execution(result)
        else:
            result=self._single(**kw)
        if self.model.discharge:
            result.metadata["solution_id"]=result.solution_id()
            if result.metadata.get("effective_initial")=="temperature_ladder_restart":
                result.metadata["initialization"]="temperature_ladder_restart"
            elif isinstance(initial,Result):
                parent=initial.origin()
                result.metadata["initialization"]="continuation"
                result.metadata["continued_from"]=parent
                result.metadata["lineage"]=(initial.metadata.get("lineage",[])+[parent])[-16:]
                result.metadata["continuation_steps"]=initial.metadata.get("continuation_steps",0)+1
            else:
                result.metadata["initialization"]="checkpoint" if resume else "arrays" if initial else "cold"
        return result

    def _solve_auto_continue(self,*,progress=None,checkpoint=None,fields=None):
        """Automatic pressure and coarse-to-fine mesh continuation ladder.

        Returns a Result at the requested pressure and mesh size. If a stage
        before the target fails, raises AutoContinuationError carrying the last
        intermediate Result (marked continuation_incomplete) instead of
        returning it as if it were the requested condition."""
        # Invalid models fail here, never inside the fallback ladder.
        self.validate()
        p=self.model.parameters
        target_p=float(p.pressure)
        target_size=float(self.model.mesh.size)
        is_silane="SiH4" in p.gas
        requested={"pressure_Pa":target_p,"mesh_size_m":target_size}
        # For moderate conditions try direct solve first; fall back to ladder on failure.
        if not (is_silane and target_p>80.):
            try:
                direct=self.solve(progress=progress,checkpoint=checkpoint,fields=fields,auto_continue=False)
            except (ValueError,RuntimeError,FloatingPointError) as ex:
                direct_attempt={"attempted":True,"succeeded":False,"converged":False,"extinct":False,
                                "error":f"{type(ex).__name__}: {ex}"}
            else:
                direct_attempt={"attempted":True,"succeeded":True,"converged":bool(direct.convergence["converged"]),
                                "extinct":bool(direct.convergence.get("extinct")),"error":None}
                if direct_attempt["converged"] and not direct_attempt["extinct"]:
                    direct.metadata["auto_continuation"]={"used":False,"completed":True,"target_reached":True,
                        "requested_pressure_Pa":target_p,"requested_mesh_size_m":target_size,
                        "reached_pressure_Pa":target_p,"reached_mesh_size_m":target_size,
                        "failure_reason":None,"direct_attempt":direct_attempt,"stages":[]}
                    return direct
        else:
            direct_attempt={"attempted":False,"reason":"skipped_high_pressure_silane"}
        # Deterministic pressure ladder (<= 1.8x per step) on a staging mesh,
        # then one refinement stage to the requested mesh size if needed.
        coarse_size=max(target_size,0.005) if target_size<0.0045 else target_size
        pressures=[]
        if target_p>80.:
            cur=50.0
            while cur<target_p*0.95:
                pressures.append(round(cur,4))
                cur=min(target_p,cur*1.8)
        pressures.append(target_p)
        plan=[(pr,coarse_size) for pr in pressures]
        if coarse_size>target_size:
            plan.append((target_p,target_size))
        # Weakly coupled oxygen discharges can start on a highly
        # reflecting branch. A fixed-absorption stage supplies an
        # established plasma before restoring the requested drive.
        pilot=p.mode=="swp" and bool({"O2","He","H2"} & p.gas.keys()) and p.microwave_reference!="absorbed"
        if pilot:
            plan.insert(0,plan[0])

        def record(result,reached,reason,target_reached):
            result.metadata["auto_continuation"]={"used":True,"completed":reason is None,"target_reached":target_reached,
                "requested_pressure_Pa":target_p,"requested_mesh_size_m":target_size,
                "reached_pressure_Pa":reached["pressure_Pa"],"reached_mesh_size_m":reached["mesh_size_m"],
                "failure_reason":reason,"direct_attempt":direct_attempt,"stages":stages}

        def incomplete(result,reached,reason):
            if "continuation_incomplete" not in result.warnings:
                result.warnings.append("continuation_incomplete")
            record(result,reached,reason,False)

        stages=[]
        parent=None
        for idx,(pr,sz) in enumerate(plan):
            is_final=idx==len(plan)-1
            if pilot and idx==0:
                stage_proj=Project(self.model).set_parameters(pressure=pr,size=sz,microwave_reference="absorbed")
            elif pr==target_p and sz==target_size:
                stage_proj=Project(self.model)
            else:
                stage_proj=Project(self.model).set_parameters(pressure=pr,size=sz)
            if self._local_collisions is not None:
                stage_proj._local_collisions=self._local_collisions
            # Checkpoint and requested fields belong to the requested condition only.
            extra=dict(checkpoint=checkpoint,fields=fields) if is_final else {}
            try:
                cur=stage_proj.solve(progress=progress,initial=parent,auto_continue=False,**extra)
            except (ValueError,RuntimeError,FloatingPointError) as ex:
                error=f"{type(ex).__name__}: {ex}"
                stages.append({"stage":idx+1,"pressure_Pa":pr,"mesh_size_m":sz,"converged":False,
                               "extinct":False,"iterations":0,"error":error})
                if pilot:stages[-1]["microwave_reference"]=stage_proj.model.parameters.microwave_reference
                reached={"pressure_Pa":float(parent.model.parameters.pressure) if parent is not None else None,
                         "mesh_size_m":float(parent.model.mesh.size) if parent is not None else None}
                reason=f"stage_error: {error}"
                if parent is not None:incomplete(parent,reached,reason)
                raise AutoContinuationError(
                    f"Automatic continuation failed at stage {idx+1}/{len(plan)} "
                    f"(pressure={pr} Pa, size={sz} m): {error}",
                    partial_result=parent,requested=requested,reached=reached,stages=stages,
                    reason=reason,direct_attempt=direct_attempt) from ex
            converged=bool(cur.convergence["converged"])
            extinct=bool(cur.convergence.get("extinct"))
            stages.append({"stage":idx+1,"pressure_Pa":pr,"mesh_size_m":sz,"converged":converged,
                           "extinct":extinct,"iterations":int(cur.convergence["iterations"]),"error":None})
            if pilot:stages[-1]["microwave_reference"]=stage_proj.model.parameters.microwave_reference
            if not is_final and (not converged or extinct):
                reason="stage_extinct" if extinct else "stage_not_converged"
                reached={"pressure_Pa":pr,"mesh_size_m":sz}
                incomplete(cur,reached,reason)
                raise AutoContinuationError(
                    f"Automatic continuation stopped at stage {idx+1}/{len(plan)} "
                    f"(pressure={pr} Pa, size={sz} m) before the requested pressure={target_p} Pa, "
                    f"size={target_size} m: {reason}",
                    partial_result=cur,requested=requested,reached=reached,stages=stages,
                    reason=reason,direct_attempt=direct_attempt)
            parent=cur
        # The final stage solved the requested condition; report its own status.
        completed=bool(parent.convergence["converged"] and not parent.convergence.get("extinct"))
        reason=None if completed else ("final_extinct" if parent.convergence.get("extinct") else "final_not_converged")
        record(parent,{"pressure_Pa":target_p,"mesh_size_m":target_size},reason,True)
        return parent

    def solve_pulsed(self, *, initial=None, progress=None, store=None, **settings):
        """Integrate a microwave power envelope using implicit physical time steps."""
        from .pulse import Pulse, integrate
        return integrate(self,Pulse(**settings),initial=initial,progress=progress,store=store)

    def _single(self,*,progress=None,checkpoint=None,resume=False,initial=None,fields=None,mesh_override=None,shared=None,
                heating=None,pulse=None):
        begin=time.perf_counter()
        warnings=[x["code"] for x in self.validate()["warnings"]]
        model=self.model.model_copy(deep=True)
        p=model.parameters
        if p.wave_response!="linear":
            raise ValueError("Use Project.solve for nonlinear SWP feedback")
        registered=None
        if p.collision_dataset_id and model.discharge:
            if self._local_collisions is not None:raise ValueError("Conflicting collision sources")
            from .collision_registry import load_for_model
            registered=load_for_model(model)
        mesh=self.mesh() if mesh_override is None else mesh_override
        mt=[x.numeric() for x in model.materials]
        native=model.native()
        kernel=mesh.kernel
        tmesh=time.perf_counter()
        meta=dict(version=VERSION,mesh_hash=mesh.digest,backend="C++20 CPU FP64",os=platform.platform(),
                   machine=platform.machine(),mesh_seconds=tmesh-begin)
        if model.physics is not None:
            if ("SiH4" in p.gas or p.mode=="pic") and any(model.physics.model_dump().values()):
                raise ValueError("This driver requires its dedicated collision configuration")
            meta["physics_provenance"]=self.provenance()
        if p.mode=="icp":
            meta.update(icp_power_plane=p.icp_power_plane,icp_wall="Leontovich" if p.wall_conductivity else "PEC",
                        icp_circuit="Net delivered generator power; series losses referred to coil RMS current")
        if "SiH4" in p.gas and model.discharge:
            from . import silane,power
            if resume or fields is not None or (initial is not None and not isinstance(initial,Result)):
                raise ValueError("Supply a certified silane Result for continuation")
            raw,details=silane.solve(model,mesh,initial,progress,self._local_collisions,registered=registered)
            if p.mode=="swp":
                if "ac_inertia" not in raw["nodes"] or "Hphi_inner_re" not in raw["nodes"]:
                    raise RuntimeError("Rebuild the native module for the R1 TM drive")
                details.update(general_drive="tm",deposition_prediction=False)
                if raw["stats"].get("feed_forward",0.)>10*raw["stats"].get("incident",0.):
                    warnings.append("strong_matching")
            raw["warnings"].extend(warnings)
            meta.update(details,solve_seconds=time.perf_counter()-tmesh,total_seconds=time.perf_counter()-begin)
            result=Result(model,mesh,raw,meta)
            power.audit(result)
            silane.certify(result)
            if p.mode=="swp":
                from .resonance import attach
                attach(result)
            record_execution(result)
            return result
        if ({"O2","He","H2"} & p.gas.keys()) and model.discharge:
            from . import oxygen,power
            if resume or fields is not None or (initial is not None and not isinstance(initial,Result)):
                raise ValueError("Use a matching GeneralPlasma discharge for continuation")
            raw,details=oxygen.icp(model,mesh,initial,progress)
            if p.mode=="swp" and raw["stats"].get("feed_forward",0.)>10*raw["stats"].get("incident",0.):
                warnings.append("strong_matching")
            raw["warnings"].extend(warnings)
            meta.update(details,solve_seconds=time.perf_counter()-tmesh,total_seconds=time.perf_counter()-begin)
            result=Result(model,mesh,raw,meta)
            power.audit(result)
            oxygen.certify(result)
            if p.mode=="swp":
                from .resonance import attach
                attach(result)
            record_execution(result)
            return result
        if model.discharge:
            if p.mode=="pic":
                meta.update(plasma_model="1D3V electrostatic PIC/MCC, Ar, absorbing plane electrodes",
                    chemistry={"origin":"bundled_literature","dataset_id":"phelps-1999-ar-becker",
                        "source":"https://doi.org/10.1088/0963-0252/8/3/201","ion_model":p.pic_ion_fit,"revision":"ar-fig3-r2",
                        "thresholds_ev":[11.55,15.76]} if p.pic_cross_sections=="becker" else chemistry.metadata(model.chemistry),
                    eedf="particle histogram",experimentally_validated=False,dimensions=1)
            elif p.mode=="rf_fluid" and p.rf_electron_model!="project":
                from . import becker
                rates={}
                meta.update(chemistry=becker.metadata(),eedf="tabulated eight-term Boltzmann moments",
                            experimentally_validated=False)
            else:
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
            if p.mode in ("swp","icp","ccp"):
                if not ({"O2","SiH4"} & p.gas.keys()):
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
            if p.mode in ("swp","icp","ccp") or (p.mode=="dc_glow" and not native["glow_lfa"]):
                from .physics_db import mechanism
                meta["reaction_network"]=mechanism(model).catalog()
            if p.mode=="rf_fluid":
                meta.update(plasma_model="Time-resolved planar RF fluid, Ar, "+p.rf_discretization,
                            dimensions=1,rf_history="last RF period",electron_transport=p.electron_transport if p.rf_electron_model=="project" else p.rf_electron_model,
                            ion_transport=p.ion_transport,ion_drag=p.rf_drag)
            if native["glow_lfa"]:
                meta.update(plasma_model="DC local-field Poisson–SG, effective cation, fixed neutral temperature",eedf="two_term")
            if native["glow_lfa"] and p.dc_transport_floor_td:
                rates=dict(rates)
                minimum=p.dc_transport_floor_td*1.e-21*p.pressure/(chemistry.KB*p.gas_temperature)
                for key in ("electron_mu","electron_D"):
                    rates[key]=np.interp(np.maximum(rates["field"],minimum),rates["field"],rates[key])
                warnings.append("dc_floor")
            seed_stats=None
            if (p.rate_cache=="adaptive" and p.vibration_model=="transport" and initial is None
                    and not resume and p.max_iterations>=120):
                # Strong superelastic heating can make an ignition trial
                # inaccessible. Continue from v=0 on the very same mesh.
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
                    previous=Model.model_validate_json(h["model"].item())
                    if p.mode=="pic" and "pic_ion_fit" not in previous.parameters.model_fields_set:
                        raise ValueError("Checkpoint uses a superseded collision dataset")
                    if previous.parameters.mode=="swp":
                        previous_fields=previous.parameters.model_fields_set
                        if "cold_rates" not in previous_fields and "triplet_solver" not in previous_fields:
                            previous=previous.model_copy(update={"parameters":previous.parameters.model_copy(
                                update={"cold_rates":"legacy","triplet_solver":"scalar"})})
                    a=previous.frozen_kinetics().model_dump();b=model.frozen_kinetics().model_dump()
                    for x in [a,b]:
                        for k in ("max_iterations","tolerance","anderson","relaxation"):x["parameters"].pop(k)
                    if a!=b:raise ValueError("Checkpoint physics mismatch")
                    init={k:h[k] for k in h.files if k not in ("mesh_hash","model","iteration")}
                    meta["resumed_at"]=int(h["iteration"])
            def notify(i,metrics,state):
                if checkpoint and state is not None:
                    dest=Path(checkpoint);dest.parent.mkdir(parents=True,exist_ok=True)
                    tmp=dest.with_name(dest.name+"."+uuid4().hex+".tmp")
                    with tmp.open("wb") as h:
                        np.savez(h,mesh_hash=mesh.digest,iteration=i,model=model.frozen_kinetics().model_dump_json(),**state)
                    os.replace(tmp,dest)
                if progress:progress(i,metrics)
            start=time.perf_counter()
            if p.mode=="pic":
                from . import pic
                raw=pic.solve(model,init,notify if checkpoint or progress else None)
            elif p.mode=="rf_fluid":
                from . import rf_fluid
                raw=rf_fluid.solve(model,init,rates,notify if checkpoint or progress else None)
            else:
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
                    raw=kernel.discharge(native,mt,rates,init,notify if checkpoint or progress else None,cache,f.prepare)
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
                    raw,meta["ar_newton"]=discharge(kernel,native,mt,rates,init,notify if checkpoint or progress else None)
                else:raw=kernel.discharge(native,mt,rates,init,notify if checkpoint or progress else None,cache)
            if p.mode in ("swp","icp"):
                raw["stats"]["critical_density"]=chemistry.ME*chemistry.EPS0*(2*np.pi*p.microwave_frequency/chemistry.EV)**2
            if p.rate_cache=="off" and p.mode not in ("pic","rf_fluid") and "Te" in raw["nodes"]:
                te=raw["nodes"]["Te"][kernel.gas_nodes]
                self._eedf(raw,te,kernel,rates,u,f)
            if raw["stats"].get("sheath_width",0)>model.geometry.gap:warnings.append("overlap")
        else:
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
                        self._eedf(data,data["nodes"]["Te"][kernel.gas_nodes],kernel,rates,u,f)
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
            result.stats.update(converged=0.,post_finish_check_failed=1.,post_finish_failed_power_ledger=1.)
            result.warnings.append("post_finish_check_failed")
        if p.mode in ("swp","microwave"):
            from .resonance import attach
            attach(result)
        meta["total_seconds"]=time.perf_counter()-begin
        record_execution(result)
        return result

    def microwave_response(self,fields=None):
        """Compute integrated two-port forms only, with a prescribed TM load."""
        from .spectra import prescribed
        mesh=self._mesh if self._mesh is not None else self.mesh()
        model=self.model
        if model.parameters.wave_refinements:
            return self.solve(fields=fields).microwave
        fields=prescribed(model,mesh.kernel,fields)
        raw=mesh.kernel.field("tm",model.native()|{"forms_only":1.},
                              [d.numeric() for d in model.materials],fields)
        return Result(model,mesh,raw).microwave

    def sweep(self,axes,*,paths=None,continuation=False,branch_tolerance=.03,notify=None,store=None):
        """Explore operating points. Each path starts independently."""
        from .studies import Sweep,execute
        return execute(Sweep(model=self.model,axes=axes,paths=paths or [],continuation=continuation,
                             branch_tolerance=branch_tolerance),notify,store)

    def optimize(self,bounds,*,notify=None,store=None,**options):
        """Constrained derivative-free search. Bounds are numeric in project units."""
        from .studies import Optimization,execute
        return execute(Optimization(model=self.model,bounds=bounds,**options),notify,store)

    def compare_rotation(self, *, progress=None):
        """Solve independent forward-only and reversible cold starts on this model's grid.

        Keep the effective table, triplet solver and all other inputs fixed.
        Returns a JSON-safe comparison. Each side has its own iteration budget.
        """
        from .rotation import compare_rotation
        return compare_rotation(self.model,progress=progress)

    def reversible_sweep(self, conditions=None, *, progress=None, save_dir=None):
        """Run Ar/N2 SWP cases with reversible rotation from the initial state.

        Use the 75 public example conditions or the supplied CSV. The source
        project is unchanged. Set save_dir to a new directory for HDF5 results.
        """
        from .rotation import reversible_sweep
        return reversible_sweep(self,conditions,progress=progress,save_dir=save_dir)

    def wave_sensitivity(self, *, progress=None, initial=None, **settings):
        """Compare linear longitudinal responses at fixed load and after re-equilibration."""
        from .wave_study import WaveSensitivity, run
        return run(self, WaveSensitivity(**settings), progress=progress, initial=initial)

    def solve_adaptive(self,*,progress=None,store=None,**settings):
        """Run a sequence of refined meshes. The solver and the mesh
        convergence flags are separate. The input project is unchanged.
        """
        from .refinement import Refinement,solve
        return solve(Refinement(model=self.model,**settings),progress=progress,store=store)

    @staticmethod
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
