"""Bounded sweeps and constrained mesh searches share the normal Project path."""
from __future__ import annotations
from itertools import product
from math import prod,isfinite
from typing import Literal
from pydantic import Field,model_validator
from .config import Model,Strict,changed,quantity
from .project import Project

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


class Optimization(Strict):
    model:Model
    continuation:bool=False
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
                gap={}
                for key,floor in RESPONSE.items():
                    if key in outputs[a] and key in outputs[b]:
                        x,y=outputs[a][key],outputs[b][key]
                        gap[key]=abs(x-y)/max(abs(x),abs(y),floor)
                gaps[a,b]=max(gap.values(),default=0.)
                pairs.append(dict(a=a,b=b,differences=gap))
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
        summaries.append(dict(parameters=dict(point),groups=groups,pairs=pairs,distinct=len(groups),
                              attempted=len(items),eligible=len(ids)))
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
                multiple_solutions=any(p["distinct"]>1 for p in summaries))

def compatible(a,b):
    if a.parameters.mode not in ("swp","icp","ccp") or a.parameters.mode!=b.parameters.mode:return False
    if a.parameters.gas!=b.parameters.gas:return False
    if a.parameters.sheath_domain!="fixed" and a.parameters.sheath_domain==b.parameters.sheath_domain:
        return a.geometry.model_copy(update={"sheath_height":b.geometry.sheath_height})==b.geometry
    return a.geometry==b.geometry

# Numerical exclusion is separated from model warnings such as Knudsen
# number. A finite but extinguished discharge is not a process candidate.
EXCLUDE={"power_ledger","mixture_limited","thermal_limited","overlap","rate_range",
         "reservoir_limited","hybrid_invalid","hybrid_iteration","ion_missing","em_balance",
         "rf_periodic","rf_time_resolution","longitudinal_resolution","wave_nonlinear","wave_budget"}


def assess_case(summary,item,opt=None):
    warnings=summary["warnings"]
    codes={w["code"] if isinstance(w,dict) else w for w in warnings}
    excluded=sorted(codes&EXCLUDE)
    ok=summary["convergence"]
    item["excluded"]=excluded
    item["eligible"]=bool(ok["converged"] and not ok.get("extinct") and not excluded)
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
            entry["path_variation"][other["scenario"]]={k:abs(v-y[k])/max(abs(v),abs(y[k]),RESPONSE[k])
                for k,v in x.items() if k in y}
    return entry


def frontier(designs):
    valid=[r for r in designs if r["feasible"]]
    def dominates(x,y):
        pairs=list(zip(x["costs"],y["costs"]))
        return all(a<=b for a,b in pairs) and any(a<b for a,b in pairs)
    return [a["design"] for a in valid if not any(dominates(b,a) for b in valid)]


def execute(study,notify=None,store=None):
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
            r.metadata["study"]={k:v for k,v in item.items() if k!="eligible"}
            summary=r.summary()
            if store:store(i,r)
            item.update(stats=r.stats,convergence=r.convergence,wafer=summary["wafer"],
                        wafer_full=summary["wafer_full"],warnings=r.warnings,mesh_hash=r.mesh.digest,
                        solution_id=r.metadata.get("solution_id"),initialization=r.metadata.get("initialization"))
            assess_case(summary,item,study if opt else None)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            item.update(error=str(e),eligible=False)
        records.append(item)
        return item

    if not opt:
        for number,path in enumerate(study.paths or [None]):
            previous.clear()
            for model,params in study.cases(path):evaluate(model,params,path,number)
        return dict(**summarize_paths(study,records),cases=records,best_index=None,feasible_count=0,
                    solves=used,eligible_count=sum(r["eligible"] for r in records))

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
    return dict(cases=records,solves=used,budget=study.budget,
        designs=designs,rejected=rejected,pareto=pareto,
        goals=[g.model_dump() for g in study.goals],scenarios=[s.model_dump() for s in loads],
        constraints=[c.model_dump() for c in study.constraints],aggregation="worst_per_metric",
        best_design=pick["design"] if pick else None,best_index=pick["indices"][0] if pick else None,
        feasible_design_count=sum(d["feasible"] for d in designs),
        feasible_count=sum(r.get("feasible",False) for r in records),
        eligible_count=sum(r["eligible"] for r in records))
