"""Common entry point for Python, REST workers, command line and WebView2."""
from __future__ import annotations
from pathlib import Path
import os
import platform
import time
from . import chemistry, _core
from .config import Model, changed, ar_n2_physics
from .continuation import AutoContinuationError as AutoContinuationError, auto_continue as continuation_ladder
from .drivers import Run, record_execution
from .resolved import DRIVERS, driver_key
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

class Project:
    def __init__(self,model=None):
        self.model=Model.model_validate(model or {}) if not isinstance(model,Model) else model.model_copy(deep=True)
        self._mesh=None

    def provenance(self,db=None):
        from .physics_db import provenance_report
        return provenance_report(self,db=db)

    def export_citations(self,fmt="markdown",db=None):
        from .physics_db import export_citations
        return export_citations(self,fmt,db=db)

    def _physics(self,field,value):
        from .physics.models import PhysicsSelection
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

    def with_registered_collisions(self,pin):
        """Bind the immutable R1 revision stored in PhysicsDB."""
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
            return case.solve(progress=progress,checkpoint=checkpoint,resume=resume,initial=initial,
                              fields=fields,auto_continue=auto_continue)
        if resume and initial is not None:raise ValueError("Choose either a checkpoint or an initial state")
        mode=self.model.parameters.mode
        if isinstance(initial,Result) and mode not in ("swp","icp","ccp","rf_fluid"):
            raise ValueError("Solution continuation requires a coupled discharge or a planar RF fluid run")
        if auto_continue and initial is None and not resume and mode in ("swp","icp","ccp"):
            return continuation_ladder(self,progress=progress,checkpoint=checkpoint,fields=fields)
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
        driver=driver_key(model)
        registered=None
        if p.collision_dataset_id and model.discharge:
            from .silane_collisions import load_for_model
            registered=load_for_model(model)
        mesh=self.mesh() if mesh_override is None else mesh_override
        mt=[x.numeric() for x in model.materials]
        native=model.native()
        kernel=mesh.kernel
        tmesh=time.perf_counter()
        meta=dict(version=VERSION,mesh_hash=mesh.digest,backend="C++20 CPU FP64",os=platform.platform(),
                   machine=platform.machine(),mesh_seconds=tmesh-begin)
        if model.physics is not None or driver=="silane":
            if driver in ("silane","pic") and model.physics and any(model.physics.model_dump().values()):
                raise ValueError("This driver requires its dedicated collision configuration")
            meta["physics_provenance"]=self.provenance()
        if p.mode=="icp":
            meta.update(icp_power_plane=p.icp_power_plane,icp_wall="Leontovich" if p.wall_conductivity else "PEC",
                        icp_circuit="Net delivered generator power; series losses referred to coil RMS current")
        run=Run(model=model,mesh=mesh,kernel=kernel,native=native,materials=mt,meta=meta,warnings=warnings,
                begin=begin,tmesh=tmesh,progress=progress,checkpoint=checkpoint,resume=resume,
                initial=initial,fields=fields,shared=shared,heating=heating,pulse=pulse,registered=registered)
        return DRIVERS[driver].execute(run)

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
