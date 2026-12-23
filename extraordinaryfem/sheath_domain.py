"""Free-boundary iteration for the axially displaced wafer sheath.

The plasma domain ends at the matched sheath edge. The microwave field
extends through it. Its vertical rim is a no-flux closure, not a wall.
"""
from __future__ import annotations
import time
import numpy as np
from .config import Model
from .result import Result

def next_height(history,ceiling,inexact=False):
    x=history[-1]["height"]
    d=history[-1]["mismatch"]
    trial=x+.65*d
    left=[a for a in history if a["mismatch"]>0.]
    right=[a for a in history if a["mismatch"]<0.]
    if left and right:
        i,j=min(((a,b) for a in left for b in right),key=lambda q:abs(q[0]["height"]-q[1]["height"]))
        frac=i["mismatch"]/(i["mismatch"]-j["mismatch"])
        guard=.02 if inexact else .1
        trial=i["height"]+np.clip(frac,guard,1.-guard)*(j["height"]-i["height"])
        if inexact and len(history)>=3:
            # On a wide bracket, a local secant can be much more accurate
            # than interpolation against the initial zero-height endpoint.
            prev=history[-2]
            dx=x-prev["height"]
            delta=prev["mismatch"]-d
            if delta*dx>0.:
                candidate=x+d*dx/delta
                lo,hi=sorted((i["height"],j["height"]))
                if lo<candidate<hi and abs(candidate-x)<abs(dx):trial=candidate
    elif len(history)>=2:
        prev=history[-2]
        dx=x-prev["height"]
        delta=prev["mismatch"]-d
        if delta*dx>0.:
            slope=np.clip(dx/delta,.25,1.3)
            trial=x+slope*d
    return round(float(np.clip(trial,1.e-7,ceiling)),10)

def solve(project,*,progress=None,checkpoint=None,resume=False,initial=None,fields=None):
    from . import _core
    from .project import Project
    start=time.perf_counter()
    model=project.model
    p=model.parameters
    levels=coarse_sizes(model) if p.fmg and initial is None and not resume and fields is None else []
    shared={}
    if p.charge_stage_reuse or levels:shared["cache"]=_core.StageCache()
    shared["transfer"]=bool(levels)
    stages=[]
    total=0
    last=initial
    for size in levels:
        # Nested Maxwell marks are local to the destination mesh. Never
        # prolongate them or charge a coarse level for fine-grid refinement.
        opts=dict(size=size,refine=[],wave_refinements=0,wave_pressure_levels=0,tolerance=max(.005,p.tolerance),
                  sheath_tolerance=max(.10,p.sheath_tolerance))
        for key in ("wafer_spacing","interface_spacing"):
            if getattr(model.mesh,key):opts[key]=getattr(model.mesh,key)*size/model.mesh.size
        coarse=Project(model).set_parameters(**opts)
        r=_level(coarse,progress,None,False,last,None,shared,total,last is not None)
        stages.append(dict(size=size,nodes=len(r.mesh.points),iterations=int(r.stats["iterations"]),
                           wave_refinements=r.model.parameters.wave_refinements,
                           refine_count=len(r.model.mesh.refine),
                           converged=r.convergence["converged"],**r.metadata["sheath_domain"]))
        total+=int(r.stats["iterations"])
        if not r.convergence["converged"] or r.convergence["extinct"]:
            shared.pop("cache",None)
            shared["transfer"]=False
            last=None
            break
        last=r
    shared["final_tolerance"]=p.tolerance if levels else None
    r=_level(project,progress,checkpoint,resume,last,fields,shared,total,last is not None and bool(levels))
    if levels:
        r.metadata["fmg_levels"]=stages
        r.stats["fmg_iterations"]=total
        r.stats["iterations"]+=total
        r.stats["core_seconds"]+=sum(row["core_seconds"] for level in stages for row in level["history"])
    r.metadata["total_seconds"]=time.perf_counter()-start
    return r


def coarse_sizes(model):
    p,m=model.parameters,model.mesh
    if (p.mode!="swp" or not p.sheath_inexact or m.size>=.0035 or p.electron_samples or p.ion_samples
            or m.generator=="gmsh" or (m.refine and m.generator!="mapped")):
        return []
    # On the 300 mm geometry a 4.8 mm mesh has ~3100 nodes. Limit the
    # coarsest spacing to 32 free-space cells/wavelength for GHz branches.
    ceiling=min(.0048,299792458./(32*p.microwave_frequency))
    if ceiling<1.4*m.size:return []
    levels=[ceiling]
    while levels[-1]>2.8*m.size:
        levels.append(levels[-1]/2)
    return levels


def _level(project,progress,checkpoint,resume,initial,fields,shared,offset,internal):
    from .project import Project
    model=project.model
    p=model.parameters
    shared["prolongation"]=internal
    history=[]
    height=model.geometry.sheath_height
    ceiling=model.geometry.gap*(1.-1.e-3)
    if resume:
        if not checkpoint:raise ValueError("Specify a checkpoint")
        with np.load(checkpoint,allow_pickle=False) as data:
            previous=Model.model_validate_json(data["model"].item())
            height=previous.geometry.sheath_height
    elif isinstance(initial,Result) and initial.model.parameters.sheath_domain==p.sheath_domain:
        height=initial.model.geometry.sheath_height
    last=initial
    key="sheath_width" if p.sheath_domain=="mean" else "sheath_width_max"
    total=0
    converged=False
    strict=not p.sheath_inexact or resume or (isinstance(initial,Result) and not internal)
    bracket=[]
    for outer in range(p.sheath_iterations):
        previous=history[-1]["residual"] if history else 1.
        strict=strict or outer==p.sheath_iterations-1 or previous<=4*p.sheath_tolerance
        if (len(bracket)>=3 or internal) and previous<.1:strict=True
        tolerance=p.tolerance if strict else max(p.tolerance,min(.005,.02*previous))
        case=Project(model).set_parameters(sheath_height=height,tolerance=tolerance)
        seed=last
        mesh=None
        mesh_time=transfer_time=0.
        if isinstance(last,Result):
            a=last.model.geometry.model_copy(update={"sheath_height":height})
            if a!=case.model.geometry:
                raise ValueError("Continuation requires the same chamber")
            started=time.perf_counter()
            mesh=case.mesh()
            mesh_time=time.perf_counter()-started
            started=time.perf_counter()
            seed=last.initial_state(mesh,new_height=height)
            transfer_time=time.perf_counter()-started
        def monitor(i,metrics):
            if progress:
                progress(offset+total+i,metrics|{"sheath_iteration":outer+1,"sheath_height":height})
        r=case._single(progress=monitor if progress else None,checkpoint=checkpoint,
                       resume=resume and not outer,initial=seed,fields=fields,mesh_override=mesh,shared=shared)
        st=r.stats
        total+=int(st["iterations"])
        width=st.get(key,0.)
        error=abs(width-height)/max(height,width,1.e-7)
        record=dict(iteration=outer+1,inner_tolerance=tolerance,height=height,predicted=width,mismatch=width-height,
                    transfer_seconds=transfer_time,transfer_mesh_seconds=mesh_time,
                    residual=error,converged=r.convergence["converged"],iterations=int(st["iterations"]),
                    nodes=r.mesh.quality["nodes"],ne_avg=st.get("ne_avg",0.),dc_bias=st.get("dc_bias",0.),
                    absorbed=st.get("absorbed",0.),core_seconds=st.get("core_seconds",0.))
        for field in ("ion_flux","N_flux"):
            if field in r.series:record[field]=r.wafer.uniformity(field)["mean"]
        history.append(record)
        if not r.convergence["converged"]:break
        exact=tolerance==p.tolerance
        if exact and error<=p.sheath_tolerance:
            converged=True;break
        last=r
        # A worsening or apparently converged loose prediction must be
        # re-evaluated at this height before it can change the bracket.
        if not exact and ((outer and error>=previous) or error<=p.sheath_tolerance):
            strict=True
            continue
        bracket.append(record)
        # A wide bracket (initial height zero) can force a 10% step
        # past an already close root. Keep the secant strictly interior.
        upcoming=next_height(bracket,ceiling,not exact)
        if abs(upcoming-height)<1.e-9:
            if exact:break
            bracket.pop()
            strict=True
            continue
        height=upcoming
    r.stats.update(sheath_domain_converged=float(converged),sheath_domain_error=error,
                   sheath_domain_iterations=len(history),iterations=total,
                   core_seconds=sum(row["core_seconds"] for row in history))
    r.metadata["sheath_domain"]=dict(target=p.sheath_domain,tolerance=p.sheath_tolerance,
        original_height=model.geometry.sheath_height,history=history)
    if not converged and not r.convergence["extinct"]:r.warnings.append("sheath_iteration")
    return r
