"""Bounded frozen-background Newton continuation. Run from the repository root."""
import json
from pathlib import Path
from time import monotonic

from extraordinaryfem import Result
from extraordinaryfem.axis_harmonics import AxisStudy
from extraordinaryfem.harmonic_tm import DrivenTM


class DiagnosticTM(DrivenTM):
    """Use Newton directly, retaining the normal solution audits."""
    def _iteration(self,incident,initial):
        return self.newton(incident,initial,width=self.restart,gmres_maxiter=self.restarts)

    def products(self,*args,diagnostic=None,**kwargs):
        if diagnostic is not None:
            self.attempts.append(diagnostic)
        return super().products(*args,diagnostic=diagnostic,**kwargs)

    def tangent(self,chi,u):
        apply=super().tangent(chi,u)
        def bounded(*args):
            if monotonic()>self.deadline:
                raise TimeoutError
            return apply(*args)
        return bounded


def summarize(row):
    trace=row.get("newton_trace") or []
    density=row.get("density_trace") or []
    row.setdefault("true_linear_residual",next((s["true_linear_residual"] for s in reversed(trace)
                                               if s.get("true_linear_residual") is not None),None))
    accepted=[]
    rejected=[]
    for step in trace:
        for trial in step["trials"]:
            target=accepted if step.get("weight") is not None and step["weight"]==trial["weight"] else rejected
            target.append(trial["min_density_ratio"])
    # Timeout is raised inside the next GMRES, so the last trial before
    # each reset to unit weight (and the final trial) was accepted.
    for i,t in enumerate(density[1:],1):
        ok=t["admissible"] and (i+1==len(density) or density[i+1]["weight"]==1.)
        (accepted if ok else rejected).append(t["min_density_ratio"])
    seed=(trace or density or [row])[0].get("min_density_ratio")
    obs=("rejected_trial" if trace and trace[-1]["trials"] and trace[-1].get("weight") is None else
         "accepted" if accepted else "seed_only" if seed is not None else "unavailable")
    row.update(accepted_steps=len(accepted),
               seed_min_density_ratio=seed,
               accepted_min_density_ratio=min((x for x in accepted if x is not None),default=None),
               rejected_min_density_ratio=min((x for x in rejected if x is not None),default=None),
               min_density_observation=obs,
               time_budget_exhausted=bool(row.get("time_budget_exhausted")))


def run():
    import numpy as np
    from extraordinaryfem.axis_harmonics import _samples
    root=Path("runs/phase6")
    path=root/"maxwell_diag/results.json"
    data=json.loads(path.read_text())
    start=monotonic()
    for group in ("rows","first_correction","krylov_comparison"):
        for row in data[group]:
            summarize(row)

    def save():
        data.update(extension_seconds=monotonic()-start,experimentally_validated=False,recommendation_eligible=False)
        path.write_text(json.dumps(data,allow_nan=False))

    def ladder(name,order,levels):
        source=Result.load(root/"maxwell"/name)
        if not all(source.assessment[k] for k in ("numerical_converged","conservation_passed")):
            raise ValueError(name)
        system=DiagnosticTM(source,AxisStudy(solver="maxwell",harmonics=order))
        system.restart,system.restarts=24,1
        seed=None
        best=None
        for level in levels:
            if monotonic()-start>=475:
                break
            power=source.stats["incident"]*level**2
            row=dict(background=name,order=order,field_scale=level,incident_W=power,
                     width=24,gmres_maxiter=1,continued=seed is not None,discarded_harmonics=None)
            system.attempts=[]
            system.deadline=min(start+475,monotonic()+178)
            # Preserve the attempted point even if an external job limit kills the process.
            pending=dict(row,status="interrupted",time_budget_exhausted=True)
            summarize(pending)
            data["rows"].append(pending)
            save()
            try:
                result,state=system.solve(power,seed=seed,fields=True)
            except TimeoutError:
                row.update(status="timeout",time_budget_exhausted=True,density_trace=system.attempts)
                state=None
            else:
                result.pop("port_powers",None)
                if state is not None:
                    heat=np.array(result.pop("fields")["heat_w_m3"])
                    base=source.cells["q_mw"][system.mask]*level**2
                    linear=source.stats["absorbed"]*level**2
                    vol=system.vol.reshape(-1,system.width).sum(axis=1)
                    phases=system.phases*4
                    delta=_samples((system.B@state[0].T).T,phases)*system.inverse
                    row.update(D_Q=float(.5*vol@abs(heat/result["absorbed_W"]-base/linear)),
                               relative_absorption=result["absorbed_W"]/linear-1.,
                               dense_phases=phases,dense_min_density_ratio=float(1+delta.min()))
                row.update(result,status=result.get("reason","converged"))
            summarize(row)
            data["rows"].pop()
            # Keep historical traces intact and add only matched replay diagnostics.
            old=next((x for x in data["rows"] if (x["background"],x["order"],x["field_scale"])==
                      (name,order,level) and x["status"]==row["status"]=="converged"),None)
            if old:
                old.update({k:v for k,v in row.items() if k not in old})
            else:
                data["rows"].append(row)
            print(name,order,level,row["status"],row["accepted_min_density_ratio"],monotonic()-start,flush=True)
            save()
            if state is None or (row["accepted_min_density_ratio"] or 0)<.1 or row["dense_min_density_ratio"]<=.02:
                break
            seed=state
            best=level
        return best

    save()
    for name in ("swp_50ohm-4.h5","continued-ring-4.h5"):
        best=ladder(name,5,[.25,.5,.75,.8,.825])
        if best and best>=.75:
            ladder(name,7,[.25,.5,.75]+([best] if best>.75 else []))
    ladder("swp_50ohm-3.h5",5,[.75])


if __name__=="__main__":
    run()
