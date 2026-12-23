"""Bounded sweeps and constrained mesh searches share the normal Project path."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
from math import prod,isfinite
import os
from pathlib import Path
import tempfile
from typing import Literal
import psutil
from pydantic import Field,model_validator
from .config import Model,Strict,changed,quantity
from .project import Project
from .result import Result,assessment,recommendation_eligible

class Start(Strict):
    """One path through the same operating points, optionally in reverse order."""
    ne_initial:float|str|None=None
    te_initial:float|str|None=None
    seed_mesh:float|str|None=None
    reverse:bool=False
    via:list[dict[str,float|str]]=Field(default_factory=list,max_length=12)

    def overrides(self):
        return self.model_dump(exclude_none=True,include={"ne_initial","te_initial"})

class Sweep(Strict):
    model:Model
    continuation:bool=False
    axes:dict[str,list[float|str]]=Field(min_length=1,max_length=6)
    paths:list[Start]=Field(default_factory=list,max_length=16)
    branch_tolerance:float=Field(default=.03,gt=0,lt=1.)

    @model_validator(mode="after")
    def valid(self):
        if not 1<=self.count<=128:raise ValueError("Choose 1-128 cases, including all start paths")
        if self.paths:
            if self.model.parameters.mode not in ("icp","swp","ccp"):
                raise ValueError("Multiple start paths require an RF discharge")
            if {"te_initial","ne_initial"}.intersection(self.axes):
                raise ValueError("Specify initial conditions only in paths")
        for path in self.paths or [Start()]:
            if path.reverse and not self.continuation:
                raise ValueError("Reverse path requires continuation")
            for model,params in self.cases(path):
                if path.seed_mesh is not None:changed(model,{"size":path.seed_mesh})
                for step in path.via:
                    if not step or not compatible(model,changed(model,step)):
                        raise ValueError("An initialization step must keep the gas, geometry and discharge mode")
        extra=sum(len(path.via)+int(path.seed_mesh is not None) for path in self.paths)
        if self.count+extra*(1 if self.continuation else prod(map(len,self.axes.values())))>128:
            raise ValueError("At most 128 operating points including explicit starts")
        return self

    @property
    def count(self):
        return prod(map(len,self.axes.values()))*max(1,len(self.paths))

    def cases(self,path=None):
        path=path or Start()
        axes=[vals[::-1] if path.reverse else vals for vals in self.axes.values()]
        for point in product(*axes):
            params=dict(zip(self.axes,point))
            yield changed(self.model,params|path.overrides()),params

class Limit(Strict):
    metric:str
    operator:Literal["<=",">="]
    value:float

class Goal(Strict):
    metric:str=Field(min_length=1,max_length=128)
    direction:Literal["min","max"]="min"
    scale:float=Field(default=1.,ge=1.e-30,le=1.e40)
    weight:float=Field(default=1.,gt=0.,le=1.e6)

    def score(self,value):
        return (1. if self.direction=="min" else -1.)*value*self.weight/self.scale


class Scenario(Strict):
    """A different load, perturbation of the design or initialization path."""
    name:str=Field(min_length=1,max_length=48)
    settings:dict[str,float|str]=Field(default_factory=dict,max_length=12)
    offsets:dict[str,float]=Field(default_factory=dict,max_length=6)
    via:list[dict[str,float|str]]=Field(default_factory=list,max_length=12)

    def conditions(self,nominal):
        return nominal|self.settings|{k:nominal[k]+delta for k,delta in self.offsets.items()}


# Flat parameter names use the same precedence as config.changed. New controls
# require an explicit decision here; no unclassified parameter is optimizable.
VARIABLE_GROUPS = {
    "design": """
        radius wafer_radius powered_ring_width gap window slot_radii slot_width coil_width
        coil_height coil_standoff shield_height rings feed_layout inner_cavity_height separator
        window_standoff stage_height plate cavity_height feed_length feed_width outer_feed_width
        feed_radii divider guard outlet_width inlet_height regions boundaries rf_series_resistance
        rf_series_inductance blocking_capacitance ballast_resistance
    """,
    "operating": """
        microwave_frequency microwave_power inner_power_fraction coherent matching matching_limit
        matching_inner matching_outer rf_current_density phase_deg bias_frequency bias_mode bias_power
        bias_voltage voltage float_charge magnetic_frequency pressure flow_sccm gas gas.Ar gas.He gas.N2 gas.O2 gas.H2 gas.SiH4
        gas_temperature wall_temperature
    """,
    "uncertainty": """
        n2_plus_closure ar_resonance_model ar_trapping_mode n_excited_model
        cluster_ions n4_breakup_law arn_ions
        materials chemistry wall_conductivity coil_resistance matching_resistance contact_resistivity mode template rf_bulk_model
        sheath_material sheath_model sheath_domain ion_transport rf_electron_model rf_wall rf_drag
        rf_blocking pic_ion_fit pic_cross_sections pic_blocking ion_collisions dc_model dc_ionization
        dielectric_charging rate_model n2_rotation vibration_model vibration_vdf vibration_pumping vibration_products vv_rate_model vv_heating gas_model transport_model electron_transport wave_response
        h2_plus_model h2_plus_rate_scale collision_dataset_id collision_dataset_version collision_raw_sha256 collision_normalized_sha256
        silyl_non_growth_branch film_hydrogen_fraction hydrogenated_density
        electron_heat_fraction slip_length_mfp temperature_jump_mfp
        chemistry_profile abstraction_rate silyl_loss silyl_sticking inlet_bc deposition_wall outlet_backflow_policy
        collision_profile neutral_transport conductivity_model coulomb eedf gas_heat n2_predissociation sr_dissociation
    """,
    "calibration": """
        vib_ct_v4_rate n2_plus_k_rc n2_plus_k_rh n2_plus_k_hc n2_plus_k_ch_eff
        n2_plus_k_hc_ar n2_plus_beta_f n2_plus_beta_e_offset
        n4_ar_efficiency n4_b4
        mechanism ion_cx_cross_section rf_background_pairs rf_background_energy rf_ground_emission
        rf_secondary_energy rf_ion_mobility rf_ion_diffusion pic_secondary_energy ion_elastic_cross_section
        stochastic_factor vibration_wafer vibration_wall vibration_window vibration_charge_transfer
        vt_atoms vt_molecules binary_diffusion film_density gamma_O negative_ion_temperature he_penning wall_n_recombination secondary_emission collision_frequency
        wave_pressure nonlocal_broadening he_h2_penning_fraction wall_h_recombination
    """,
    "evaluation": "edge_exclusion microwave_reference icp_power_plane",
    "numerical": """
        generator size wafer_spacing interface_spacing wall_factor max_nodes refine radial_bands axial_bands
        sheath_height port_model inner_mode outer_mode rf_field_mode rf_field_tolerance energy_adaptive
        transport_adaptive sheath_inexact fmg charge_stage_reuse ordering parallel_front compute_device fast_rates cold_rates kinetic_grid triplet_solver n2_rotation_restart swp_recovery rate_cache anderson_qr ar_newton
        sheath_iterations sheath_tolerance sheath_cells momentum_relaxation rf_cells rf_closure_density
        rf_closure_energy rf_energy_floor rf_absolute_tolerance rf_step_refinement rf_max_newton rf_seed
        rf_stretch rf_discretization rf_order pic_splitting pic_particles pic_limit pic_steps pic_cells
        pic_cycles pic_average pic_ion_stride pic_phases pic_tolerance hybrid_iterations hybrid_weight
        hybrid_damping hybrid_limit hybrid_tolerance electron_field electron_samples electron_wave_refinements
        electron_time electron_max_dt electron_steps_per_cycle electron_energy_bins electron_max_ev
        electron_burn_fraction electron_smoothing electron_branch_limit ion_samples random_seed ion_phase_steps
        ion_max_steps anderson rf_harmonics rf_samples dc_transport_floor_td rate_tg_grid rate_fraction_grid
        rate_dissociation_grid vibration_grid ne_initial te_initial charge_solver charge_iterations subcell
        tm_basis wave_refinements wave_pressure_levels wave_fraction pressure_solver pressure_poles wave_harmonics energy_cells h2_energy_max_ev max_iterations
        tolerance relaxation linear_solver r1_linear_tolerance r1_min_field_td r1_signed_potential
    """,
}
VARIABLE_CLASSES = {key: category for category, names in VARIABLE_GROUPS.items() for key in names.split()}


def variable_class(key):
    if key.startswith("arn_ions."):
        from .config import ArNIonRates
        if key.partition(".")[2] in ArNIonRates.model_fields:return "uncertainty"
    if key.startswith("mechanism."):
        return "calibration"
    if "." in key and key.split(".",1)[0] in ("rings","slot_radii","feed_radii"):
        return "design"
    if key not in VARIABLE_CLASSES:
        raise ValueError(f"Unclassified optimization parameter: {key}")
    return VARIABLE_CLASSES[key]


class Optimization(Strict):
    allow_non_design: bool=Field(default=False,strict=True)
    model:Model
    continuation:bool=False
    branch_tolerance:float=Field(default=.03,gt=0,lt=1.)
    bounds:dict[str,tuple[float,float]]=Field(min_length=1,max_length=6)
    objective:str="wafer.ion_flux.cv"
    direction:Literal["min","max"]="min"
    objective_scale:float=Field(default=1.,ge=1.e-30,le=1.e40)
    additional:list[Goal]=Field(default_factory=list,max_length=5)
    constraints:list[Limit]=Field(default_factory=list,max_length=16)
    budget:int=Field(default=12,ge=3,le=128)
    scenarios:list[Scenario]=Field(default_factory=list,max_length=7)
    initial_path:list[dict[str,float|str]]=Field(default_factory=list,max_length=12)
    method:Literal["coordinate","hybrid"]="coordinate"

    @property
    def goals(self):
        return [Goal(metric=self.objective,direction=self.direction,scale=self.objective_scale),*self.additional]

    @property
    def loads(self):
        return [Scenario(name="nominal",via=self.initial_path),*self.scenarios]

    @property
    def per_design(self):return sum(1+len(s.via) for s in self.loads)

    @model_validator(mode="after")
    def valid(self):
        if len({s.name for s in self.loads})!=len(self.loads):raise ValueError("Choose distinct scenario names")
        if len({g.metric for g in self.goals})!=len(self.goals):raise ValueError("Objectives must be distinct")
        if self.budget<3*self.per_design:
            raise ValueError(f"Use a budget of at least {3*self.per_design}, including starts and scenarios")
        for key,(low,high) in self.bounds.items():
            kind=variable_class(key)
            if kind not in ("design","operating") and not self.allow_non_design:
                raise ValueError(f"{key} is a {kind} variable. Only design and operating bounds are allowed "
                                 "unless allow_non_design=True is explicitly requested for research.")
            if low>=high:raise ValueError("Invalid optimization interval")
            for v in (low,high):changed(self.model,{key:v})
        for scenario in self.loads:
            if set(scenario.settings).intersection(self.bounds):
                raise ValueError("Use offsets to perturb design variables")
            if set(scenario.offsets)-set(self.bounds):
                raise ValueError("Offsets apply to design variables only")
            if scenario.via and self.model.parameters.mode not in ("swp","icp","ccp"):
                raise ValueError("Initialization paths require a 2D RF discharge")
            if scenario.via and self.continuation:
                raise ValueError("An explicit initialization path already defines the continuation")
            root=changed(self.model,scenario.settings)
            for key,delta in scenario.offsets.items():
                for a in self.bounds[key]:changed(root,{key:a+delta})
            for step in scenario.via:
                if not step or not compatible(root,changed(root,step)):
                    raise ValueError("An initialization step must keep the gas, geometry and discharge mode")
        return self

def lookup(summary,key):
    x=summary
    for name in key.split("."):
        if not isinstance(x,dict) or name not in x:raise ValueError(f"Unknown metric {key}")
        x=x[name]
    if not isinstance(x,(int,float)) or not isfinite(x):raise ValueError(f"Undefined metric {key}")
    return x

# Floors keep a vanishing bias or a missing trace species from defining
# a separate operating state by roundoff alone. No stability test is implied.
RESPONSE={
    "stats.H2_plus_avg":1.e10,"wafer.H2_plus_flux.mean":1.e12,
    "stats.deposition_A_min":1.e-6,"stats.Si_utilization":1.e-8,"wafer.SiH3_flux.mean":1.e12,
    "stats.alpha_inventory":1.e-8,"stats.alpha_0":1.e-8,"stats.alpha_s_max":1.e-8,
    "stats.O_avg":1.e10,"wafer.O_flux.mean":1.e12,
    "stats.ne_avg":1.e10,"stats.absorbed":1.,"stats.dc_bias":1.,
    "wafer.ion_flux.mean":1.e12,"wafer.N_flux.mean":1.e12,
    "wafer.ion_flux.cv":1.e-3,"wafer.N_flux.cv":1.e-3,
}
def _responses(case):
    values={}
    for key in RESPONSE:
        try:values[key]=lookup(case,key)
        except ValueError:pass
    return values

def _different_starts(a,b):
    # Use the state actually passed to solve. A failed continuation that
    # retries cold, duplicate paths and equivalent units must not count twice.
    if any(r.get("parent_discarded") or r.get("branch_independent") is False for r in (a,b)):
        return False
    if "effective_initial_hash" in a or "effective_initial_hash" in b:
        return bool(a.get("effective_initial_hash") and b.get("effective_initial_hash")
                    and a["effective_initial_hash"]!=b["effective_initial_hash"])
    return a.get("start_state",a.get("path"))!=b.get("start_state",b.get("path"))


def _response_gap(x,y):
    return {key:abs(v-y[key])/max(abs(v),abs(y[key]),RESPONSE[key])
            for key,v in x.items() if key in y}


def summarize_paths(study,records):
    """Compare repeated operating points. Cluster by complete linkage so
    the most dissimilar pair in each class stays within branch_tolerance."""
    points={}
    curves={}
    outputs={r["index"]:_responses(r) for r in records if r["eligible"]}
    for r in records:
        at=tuple(r["parameters"].items())
        points.setdefault(at,[]).append(r)
        for axis,value in at:
            fixed=tuple((k,v) for k,v in at if k!=axis)
            curves.setdefault((r.get("path",0),axis,fixed),[]).append((value,r))
    summaries=[]
    for point,items in points.items():
        if len(items)<2:continue
        ids=[r["index"] for r in items if r["index"] in outputs and outputs[r["index"]]]
        gaps={}
        pairs=[]
        for a in ids:
            for b in ids:
                if b<=a:continue
                gap=_response_gap(outputs[a],outputs[b])
                gaps[a,b]=max(gap.values(),default=0.)
                pairs.append(dict(a=a,b=b,differences=gap,
                                  independent=_different_starts(records[a],records[b])))
        comparable=[p for p in pairs if p["independent"] and p["differences"]]
        independent_ids={p[k] for p in comparable for k in ("a","b")}
        checked=bool(comparable) and len(independent_ids)==len(items)
        multiple=any(gaps[p["a"],p["b"]]>study.branch_tolerance for p in comparable)
        groups=[[i] for i in ids]
        while len(groups)>1:
            distances=[(max(gaps[min(a,b),max(a,b)] for a in x for b in y),i,j)
                       for i,x in enumerate(groups) for j,y in enumerate(groups) if j>i]
            d,i,j=min(distances)
            if d>study.branch_tolerance:break
            groups[i]+=groups.pop(j)
        groups.sort(key=lambda group:-sum(outputs[i].get("stats.absorbed",0.) for i in group)/len(group))
        for index,group in enumerate(groups):
            for i in group:
                records[i].update(solution=index+1,solutions=len(groups))
                if "assessment" in records[i]:
                    _branch(records[i]["assessment"],checked,multiple)
        summaries.append(dict(parameters=dict(point),groups=groups,pairs=pairs,distinct=len(groups),
                              attempted=len(items),eligible=len(ids),branch_checked=checked,multiple_solutions=multiple))
    # Secants only along the same path with all other control variables
    # fixed. Do not bridge failed or excluded operating points.
    slopes=[]
    for (path,axis,fixed),items in curves.items():
        for (a,first),(b,last) in zip(items,items[1:]):
            if not first["eligible"] or not last["eligible"]:continue
            try:u,v=map(float,(quantity(axis,a),quantity(axis,b)))
            except (TypeError,ValueError):continue
            if u==v:continue
            i,j=first["index"],last["index"]
            raw={};scaled={}
            for key,x in outputs[i].items():
                if key not in outputs[j]:continue
                y=outputs[j][key]
                raw[key]=(y-x)/(v-u)
                if abs(x+y)>RESPONSE[key]:
                    scaled[key]=raw[key]*(u+v)/(x+y)
            slopes.append(dict(axis=axis,path=path,first=i,last=j,start=u,end=v,
                               derivative=raw,elasticity=scaled))
    return dict(operating_points=summaries,secants=slopes,
                branch_tolerance=study.branch_tolerance,
                branch_checked=bool(points) and len(summaries)==len(points) and all(p["branch_checked"] for p in summaries),
                multiple_solutions=any(p["multiple_solutions"] for p in summaries))

def compatible(a,b):
    if any(getattr(a.parameters,k)!=getattr(b.parameters,k) for k in
           ("h2_plus_model","collision_dataset_id","collision_dataset_version",
            "collision_raw_sha256","collision_normalized_sha256")):return False
    if a.parameters.mode not in ("swp","icp","ccp") or a.parameters.mode!=b.parameters.mode:return False
    if ("He" in a.parameters.gas)!=("He" in b.parameters.gas):return False
    if (a.parameters.gas!=b.parameters.gas and not any(all(k in m.parameters.gas for m in (a,b)) for k in ("O2","SiH4","H2"))
            and not all({"He","N2"}==set(m.parameters.gas) for m in (a,b))):return False
    if a.parameters.sheath_domain!="fixed" and a.parameters.sheath_domain==b.parameters.sheath_domain:
        return a.geometry.model_copy(update={"sheath_height":b.geometry.sheath_height})==b.geometry
    return a.geometry==b.geometry

def assess_case(summary,item,opt=None):
    evaluation=assessment(summary["convergence"],summary["warnings"],
                          summary.get("stats",{}),summary.get("metadata",{}))
    for key in ("requested_initial","effective_initial","parent_discarded","effective_initial_hash","branch_independent"):
        if key in summary.get("metadata",{}):item[key]=summary["metadata"][key]
    item["assessment"]=evaluation
    kinetics=summary.get("metadata",{}).get("ar_n2_kinetics",{})
    if kinetics.get("n2_rotation")=="reversible":
        from .rotation import rotation_passed
        item["ar_n2_kinetics"]=kinetics
        item["rotation_passed"]=rotation_passed(evaluation,summary["convergence"],summary.get("electron_energy",{}))
    item["excluded"]=evaluation["excluded_warnings"]
    item["eligible"]=evaluation["design_eligible"]
    if opt is not None and item["eligible"]:
        vals={g.metric:lookup(summary,g.metric) for g in opt.goals}
        violation=0.
        margins=[]
        for c in opt.constraints:
            diff=lookup(summary,c.metric)-c.value
            if c.operator==">=":diff=-diff
            margins.append(-diff)
            violation+=max(0.,diff)/max(1.e-12,abs(c.value))
        item.update(value=vals[opt.objective],objectives=vals,feasible=violation==0,
                    margins=margins,violation=violation)


def score_design(study,records,point,design):
    """Minimize the weighted worst response per metric. Never drop a failed scenario."""
    valid=bool(records) and all(r["eligible"] for r in records)
    entry=dict(design=design,parameters=point,indices=[r["index"] for r in records],
               eligible=valid,feasible=False)
    if study.model.parameters.mode in ("swp","icp","ccp"):
        # Worst-case scoring still includes every scenario. Distinct loads
        # cannot substitute for re-solving the same load from another state.
        verified=set()
        multiple=set()
        for i,a in enumerate(records):
            for b in records[:i]:
                if not (a["eligible"] and b["eligible"] and _different_starts(a,b)):continue
                if a["parameters"]!=b["parameters"]:continue
                gap=_response_gap(_responses(a),_responses(b))
                if not gap:continue
                verified.update([a["index"],b["index"]])
                if max(gap.values())>study.branch_tolerance:
                    multiple.update([a["index"],b["index"]])
        for r in records:
            if "assessment" in r:
                _branch(r["assessment"],r["index"] in verified,r["index"] in multiple)
        checked=valid and len(verified)==len(records)
        diagnostics=[] if checked else ["branch_unchecked"]
        if multiple:diagnostics.append("multiple_solutions")
        entry.update(branch_checked=checked,multiple_solutions=bool(multiple),diagnostics=diagnostics)
    else:
        # No independent starts exist for these solvers. Report the status
        # explicitly so that no consumer mistakes absence for a check.
        checked=valid and all((r.get("assessment") or {}).get("branch_checked") is True for r in records)
        multiple=any((r.get("assessment") or {}).get("multiple_solutions") is True for r in records)
        diagnostics=([] if checked else ["branch_unchecked"])+(["multiple_solutions"] if multiple else [])
        entry.update(branch_checked=checked,multiple_solutions=multiple,diagnostics=diagnostics)
    entry["recommendation_eligible"]=bool(valid and entry["branch_checked"] and not entry["multiple_solutions"]
        and all((r.get("assessment") or {}).get("recommendation_eligible") is True for r in records))
    if not valid:return entry
    goals=study.goals
    worst={g.metric:max(records,key=lambda r:g.score(r["objectives"][g.metric])) for g in goals}
    values={name:r["objectives"][name] for name,r in worst.items()}
    violation=max(r["violation"] for r in records)
    costs=[g.score(values[g.metric]) for g in goals]
    if not isfinite(sum(costs)+violation):raise ValueError("Optimization score overflow. Review objective scales")
    entry.update(objectives=values,limiting_case={k:v["index"] for k,v in worst.items()},
        violation=violation,feasible=violation==0.,score=sum(costs),costs=costs)
    if any("via" in r for r in records):
        # Only compare starts whose physical controls are identical.
        entry["path_variation"]={}
        ref=records[0]
        for other in records[1:]:
            if other["parameters"]!=ref["parameters"]:continue
            x,y=_responses(ref),_responses(other)
            entry["path_variation"][other["scenario"]]=_response_gap(x,y)
    return entry


def _branch(a,checked,multiple):
    a.update(branch_checked=bool(checked),multiple_solutions=bool(multiple))
    a["recommendation_eligible"]=recommendation_eligible(a)


def frontier(designs):
    valid=[r for r in designs if r["feasible"]]
    def dominates(x,y):
        pairs=list(zip(x["costs"],y["costs"]))
        return all(a<=b for a,b in pairs) and any(a<b for a,b in pairs)
    return [a["design"] for a in valid if not any(dominates(b,a) for b in valid)]


def study_assessment(records):
    # A study may contain both eligible and failed cases. Never promote
    # an individual candidate's validity to an entire job.
    return dict(scope="study", cases=len(records),
                branch_checked=bool(records) and all(r.get("assessment",{}).get("branch_checked") for r in records),
                multiple_solutions=any(r.get("assessment",{}).get("multiple_solutions") for r in records),
                recommendation_eligible=bool(records) and all(r.get("assessment",{}).get("recommendation_eligible") is True
                                                              for r in records),
                recommendation_eligible_count=sum(r.get("assessment",{}).get("recommendation_eligible") is True
                                                  for r in records),
                assessed=sum("assessment" in item for item in records),
                numerical_converged_count=sum(item.get("assessment",{}).get("numerical_converged",False)
                                              for item in records),
                design_eligible_count=sum(item["eligible"] for item in records))


FINAL_KEYS=("solution","solutions","design","scenario","path","solution_id","mesh_hash")


def manifest(report):
    """Finalized per-case status, keyed by case index and solution ID."""
    rows=[]
    for r in report.get("cases",[]):
        a=r.get("assessment") or {}
        rows.append({"index":r["index"],"file":f"case-{r['index']}.h5",
                     **{k:r[k] for k in FINAL_KEYS if r.get(k) is not None},
                     "parameters":r.get("parameters"),"eligible":r.get("eligible",False),"error":r.get("error"),
                     "branch_checked":a.get("branch_checked") is True,
                     "multiple_solutions":a.get("multiple_solutions") is True,
                     "recommendation_eligible":a.get("recommendation_eligible") is True})
    return dict(finalized=True,branch_tolerance=report.get("branch_tolerance"),
                branch_checked=report.get("assessment",{}).get("branch_checked"),
                multiple_solutions=report.get("assessment",{}).get("multiple_solutions"),
                best_design=report.get("best_design"),best_index=report.get("best_index"),cases=rows)


def finalize_cases(report,finalize):
    """Pass the finalized branch status of every case to `finalize(index,
    metadata, study)`, e.g. to rewrite stored case files (the callback skips
    cases that were never stored). Results are stored before the paths of a
    study are compared, so this must run afterwards."""
    for r in report["cases"]:
        a=r.get("assessment") or {}
        flags=dict(branch_checked=a.get("branch_checked") is True,multiple_solutions=a.get("multiple_solutions") is True)
        finalize(r["index"],flags,dict(flags,finalized=True,**{k:r[k] for k in FINAL_KEYS if r.get(k) is not None}))


def _init_study_worker(omp_threads:int):
    os.environ["OMP_NUM_THREADS"]=str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    from . import _core
    if hasattr(_core,"set_omp_threads"):_core.set_omp_threads(omp_threads)


def _run_sweep_unit(unit,continuation:bool,save_dir:str|None):
    """Execute one independent sweep case or continuation path inside a worker process."""
    previous={}
    used=0
    out=[]
    for i,number,path_dump,model_dump,params in unit:
        path=Start.model_validate(path_dump) if path_dump is not None else None
        model=Model.model_validate(model_dump) if model_dump is not None else None
        item=dict(index=i,parameters=params,eligible=False)
        if path is not None:item.update(path=number,start=path.model_dump(exclude_none=True))
        def single(case,start=None):
            nonlocal used
            used+=1
            return Project(case).solve(initial=start)
        saved_file=None
        try:
            if model is None:raise ValueError("Invalid perturbed model")
            warm=None
            if continuation and number in previous:
                prev,prevno=previous[number]
                if compatible(model,prev.model):
                    item["continued_from"]=prevno
                    warm=prev
            via=path.via if path is not None else []
            if warm is None:
                if path and path.seed_mesh is not None:
                    seed=single(changed(model,{"size":path.seed_mesh}))
                    item.update(seed_convergence=seed.convergence,seed_nodes=len(seed.mesh.points))
                    if not seed.convergence["converged"]:raise ValueError("Initial mesh solution did not converge")
                    warm=seed
                for delta in via:
                    case=changed(model,delta)
                    if not compatible(model,case):
                        raise ValueError("An initialization step changed the gas domain")
                    seed=single(case,warm)
                    item.setdefault("via",[]).append(dict(settings=delta,convergence=seed.convergence,
                        mesh_hash=seed.mesh.digest,solution_id=seed.solution_id(),absorbed_W=seed.stats.get("absorbed")))
                    if not seed.convergence["converged"] or seed.convergence["extinct"]:
                        raise ValueError("Initialization path did not reach a sustained discharge")
                    warm=seed
            if warm is not None and not via:
                try:
                    r=single(model,warm)
                    if not r.convergence["converged"]:raise ValueError("Continuation did not converge")
                except (ValueError,RuntimeError,FloatingPointError) as e:
                    item["cold_retry"]=str(e)
                    r=single(model)
            else:r=single(model,warm)
            if continuation and r.convergence["converged"]:
                previous[number]=(r,i)
            if model.parameters.mode in ("swp","icp","ccp"):
                item["start_state"]=(r.metadata["continued_from"]["solution_id"]
                                     if r.metadata.get("initialization")=="continuation"
                                     else [model.parameters.ne_initial,model.parameters.te_initial])
            r.metadata["study"]={k:v for k,v in item.items() if k!="eligible"}
            if model.parameters.collision_dataset_id:
                item["collision_pin"]=r.metadata["collision_preflight"]["pin"]
            summary=r.summary()
            if save_dir is not None:
                saved_file=str(Path(save_dir)/f"case-{i}.h5")
                r.save(saved_file)
            item.update(stats=r.stats,convergence=r.convergence,wafer=summary["wafer"],
                        wafer_full=summary["wafer_full"],warnings=r.warnings,mesh_hash=r.mesh.digest,
                        solution_id=r.metadata.get("solution_id") or r.solution_id(),
                        initialization=r.metadata.get("initialization"))
            assess_case(summary,item,None)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            item.update(error=str(e),eligible=False)
        out.append((i,item,saved_file))
    return out,used


def _sweep_worker_plan(unit_count:int,workers:int|None):
    if unit_count<=1:return 1,1
    cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1
    if workers is not None:
        w=max(1,min(unit_count,int(workers)))
    elif os.environ.get("EFEM_STUDY_WORKERS"):
        w=max(1,min(unit_count,int(os.environ["EFEM_STUDY_WORKERS"])))
    else:
        target_omp=4 if cores>=16 else 2
        w=min(unit_count,16,max(1,cores//target_omp))
    omp=max(1,min(32,cores//w))
    return w,omp


def execute(study,notify=None,store=None,finalize=None,workers=None):
    report=_execute(study,notify,store,workers=workers)
    if finalize is not None:finalize_cases(report,finalize)
    report["finalized"]=True
    return report


def _execute(study,notify=None,store=None,workers=None):
    records=[]
    opt=isinstance(study,Optimization)
    total=study.budget if opt else study.count
    previous={}
    used=0

    def evaluate(model,params,path=None,number=0,scenario=None,design=None):
        nonlocal used
        i=len(records)
        item=dict(index=i,parameters=params,eligible=False)
        if scenario is not None:item.update(scenario=scenario.name,design=design)
        if path is not None:item.update(path=number,start=path.model_dump(exclude_none=True))
        def progress(k,v):
            if notify:notify(max(0,used-1) if opt else i,total,k,v)
        def single(case,start=None):
            nonlocal used
            used+=1
            progress(0,{})
            return Project(case).solve(progress=progress,initial=start)
        try:
            if model is None:raise ValueError("Invalid perturbed model")
            warm=None
            if study.continuation and number in previous:
                prev,prevno=previous[number]
                if compatible(model,prev.model):
                    item["continued_from"]=prevno
                    warm=prev
            via=scenario.via if scenario is not None else path.via if path is not None else []
            if warm is None:
                if path and path.seed_mesh is not None:
                    seed=single(changed(model,{"size":path.seed_mesh}))
                    item.update(seed_convergence=seed.convergence,seed_nodes=len(seed.mesh.points))
                    if not seed.convergence["converged"]:raise ValueError("Initial mesh solution did not converge")
                    warm=seed
                for delta in via:
                    case=changed(model,delta)
                    if not compatible(model,case):
                        raise ValueError("An initialization step changed the gas domain")
                    seed=single(case,warm)
                    item.setdefault("via",[]).append(dict(settings=delta,convergence=seed.convergence,
                        mesh_hash=seed.mesh.digest,solution_id=seed.solution_id(),absorbed_W=seed.stats.get("absorbed")))
                    if not seed.convergence["converged"] or seed.convergence["extinct"]:
                        raise ValueError("Initialization path did not reach a sustained discharge")
                    warm=seed
            if warm is not None and not opt and not via:
                try:
                    r=single(model,warm)
                    if not r.convergence["converged"]:raise ValueError("Continuation did not converge")
                except (ValueError,RuntimeError,FloatingPointError) as e:
                    item["cold_retry"]=str(e)
                    r=single(model)
            else:r=single(model,warm)
            if study.continuation and r.convergence["converged"]:
                previous[number]=(r,i)
            if model.parameters.mode in ("swp","icp","ccp"):
                item["start_state"]=(r.metadata["continued_from"]["solution_id"]
                                     if r.metadata.get("initialization")=="continuation"
                                     else [model.parameters.ne_initial,model.parameters.te_initial])
            r.metadata["study"]={k:v for k,v in item.items() if k!="eligible"}
            if model.parameters.collision_dataset_id:
                item["collision_pin"]=r.metadata["collision_preflight"]["pin"]
            summary=r.summary()
            if store:store(i,r)
            item.update(stats=r.stats,convergence=r.convergence,wafer=summary["wafer"],
                        wafer_full=summary["wafer_full"],warnings=r.warnings,mesh_hash=r.mesh.digest,
                        solution_id=r.metadata.get("solution_id") or r.solution_id(),
                        initialization=r.metadata.get("initialization"))
            assess_case(summary,item,study if opt else None)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            item.update(error=str(e),eligible=False)
        records.append(item)
        return item

    if not opt:
        units=[]
        idx=0
        for number,path in enumerate(study.paths or [None]):
            path_dump=path.model_dump(exclude_none=True) if path is not None else None
            path_items=[]
            for model,params in study.cases(path):
                model_dump=model.model_dump(mode="json") if model is not None else None
                entry=(idx,number,path_dump,model_dump,params)
                idx+=1
                if study.continuation:path_items.append(entry)
                else:units.append([entry])
            if study.continuation and path_items:units.append(path_items)
        n_workers,omp_per_worker=_sweep_worker_plan(len(units),workers)
        if n_workers>1:
            done_items={}
            with tempfile.TemporaryDirectory(prefix="efem-study-") as tmpdir:
                save_dir=tmpdir if store is not None else None
                with ProcessPoolExecutor(max_workers=n_workers,initializer=_init_study_worker,
                                         initargs=(omp_per_worker,)) as pool:
                    futures=[pool.submit(_run_sweep_unit,u,study.continuation,save_dir) for u in units]
                    completed_cases=0
                    for fut in as_completed(futures):
                        unit_out,unit_used=fut.result()
                        used+=unit_used
                        for ci,item,saved_file in unit_out:
                            done_items[ci]=(item,saved_file)
                            completed_cases+=1
                            if notify:notify(completed_cases-1,total,0,{})
                for ci in range(idx):
                    item,saved_file=done_items[ci]
                    if store is not None and saved_file is not None:
                        store(ci,Result.load(saved_file))
                    records.append(item)
            return dict(**summarize_paths(study,records),assessment=study_assessment(records),cases=records,best_index=None,feasible_count=0,
                        solves=used,eligible_count=sum(r["eligible"] for r in records),study_workers=n_workers)
        for number,path in enumerate(study.paths or [None]):
            previous.clear()
            for model,params in study.cases(path):evaluate(model,params,path,number)
        return dict(**summarize_paths(study,records),assessment=study_assessment(records),cases=records,best_index=None,feasible_count=0,
                    solves=used,eligible_count=sum(r["eligible"] for r in records),study_workers=1)

    designs=[]
    best=None
    seen=set()
    capacity=study.budget//study.per_design
    loads=study.loads
    rejected=[]
    def attempt(point):
        nonlocal best
        if len(designs)>=capacity:return
        key=tuple(point[k] for k in study.bounds)
        if key in seen:return
        seen.add(key)
        try:
            work=[]
            for number,load in enumerate(loads):
                params=load.conditions(point)
                work.append((changed(study.model,params),params,number,load))
        except ValueError as exc:
            if len(rejected)<100:rejected.append(dict(parameters=point,reason=str(exc)[:500]))
            return
        idx=len(designs)
        cases=[evaluate(model,params,number=i,scenario=load,design=idx) for model,params,i,load in work]
        candidate=score_design(study,cases,point,idx)
        designs.append(candidate)
        if candidate["eligible"]:
            score=candidate["violation"],candidate["score"]
            if best is None or score<(best["violation"],best["score"]):best=candidate

    center={k:(a+b)*.5 for k,(a,b) in study.bounds.items()}
    attempt(center)
    if study.method=="hybrid":
        # A deterministic space-filling start explores the whole box.
        from scipy.stats import qmc
        sampler=qmc.Halton(d=len(study.bounds),scramble=True,seed=76423)
        for x in sampler.random(capacity*2):
            if len(designs)>=max(2,capacity//2):break
            attempt({k:lo+(hi-lo)*float(u) for (k,(lo,hi)),u in zip(study.bounds.items(),x)})
    step=.5
    while len(designs)<capacity and step>1.e-6:
        incumbent=best
        if incumbent is not None:center=incumbent["parameters"]
        for key,(lo,hi) in study.bounds.items():
            for sign in (-1,1):
                value=min(hi,max(lo,center[key]+sign*step*(hi-lo)))
                attempt(center|{key:value})
        if best is incumbent:step*=.5

    pick=best if best is not None and best["feasible"] else None
    pareto=frontier(designs)
    return dict(cases=records,assessment=study_assessment(records),solves=used,budget=study.budget,
        variable_classes={k:variable_class(k) for k in study.bounds}, allow_non_design=study.allow_non_design,
        designs=designs,rejected=rejected,pareto=pareto,
        branch_tolerance=study.branch_tolerance,
        diagnostics=sorted({code for d in designs for code in d.get("diagnostics",[])}),
        goals=[g.model_dump() for g in study.goals],scenarios=[s.model_dump() for s in loads],
        constraints=[c.model_dump() for c in study.constraints],aggregation="worst_per_metric",
        best_design=pick["design"] if pick else None,best_index=pick["indices"][0] if pick else None,
        feasible_design_count=sum(d["feasible"] for d in designs),
        feasible_count=sum(r.get("feasible",False) for r in records),
        eligible_count=sum(r["eligible"] for r in records))
