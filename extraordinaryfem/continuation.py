"""Automatic pressure staging and final mesh transfer."""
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


def auto_continue(project,*,progress=None,checkpoint=None,fields=None):
    """Automatic pressure and coarse-to-fine mesh continuation ladder.

    Returns a Result at the requested pressure and mesh size. If a stage
    before the target fails, raises AutoContinuationError carrying the last
    intermediate Result (marked continuation_incomplete) instead of
    returning it as if it were the requested condition."""
    from .project import Project

    # Invalid models fail here, never inside the fallback ladder.
    project.validate()
    p=project.model.parameters
    target_p=float(p.pressure)
    target_size=float(project.model.mesh.size)
    is_silane="SiH4" in p.gas
    requested={"pressure_Pa":target_p,"mesh_size_m":target_size}
    # For moderate conditions try direct solve first; fall back to ladder on failure.
    if not (is_silane and target_p>80.):
        try:
            direct=project.solve(progress=progress,checkpoint=checkpoint,fields=fields,auto_continue=False)
        except (ValueError,RuntimeError,FloatingPointError) as ex:
            direct_attempt={"attempted":True,"succeeded":False,"converged":False,"extinct":False,
                            "error":f"{type(ex).__name__}: {ex}"}
        else:
            direct_attempt={"attempted":True,"succeeded":True,"converged":bool(direct.convergence["converged"]),
                            "extinct":bool(direct.convergence.get("extinct")),"error":None}
            if direct_attempt["converged"] and not direct_attempt["extinct"] and not direct.stats.get("post_finish_check_failed"):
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
            stage_proj=Project(project.model).set_parameters(pressure=pr,size=sz,microwave_reference="absorbed")
        elif pr==target_p and sz==target_size:
            stage_proj=Project(project.model)
        else:
            stage_proj=Project(project.model).set_parameters(pressure=pr,size=sz)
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
        if not is_final and (not converged or extinct or cur.stats.get("post_finish_check_failed")):
            reason="stage_extinct" if extinct else "stage_not_converged" if not converged else "stage_audit_failed"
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
    completed=bool(parent.convergence["converged"] and not parent.convergence.get("extinct")
                   and not parent.stats.get("post_finish_check_failed"))
    reason=None if completed else ("final_extinct" if parent.convergence.get("extinct") else
                                  "final_not_converged" if not parent.convergence["converged"] else "final_audit_failed")
    record(parent,{"pressure_Pa":target_p,"mesh_size_m":target_size},reason,True)
    return parent

