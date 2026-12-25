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


def compare(path,seconds=30):
    """Three matched full-power Newton steps from an admissible linear seed."""
    start=monotonic()
    report=json.loads(path.read_text(encoding="utf8"))
    r=Result.load(path.parent.parent/"maxwell/swp_50ohm-4.h5")
    system=DiagnosticTM(r,AxisStudy(solver="maxwell",harmonics=5))
    incident=r.stats["incident"]
    system.attempts=[]
    seed=system.linear(incident)
    seed_scale=1.
    try:
        system.products(*seed[:2])
    except ArithmeticError:
        seed_scale=.75
        seed=system.linear(incident*seed_scale**2)
    comparisons=[]
    for width,restarts in ((24,1),(36,3)):
        system.deadline=start+seconds
        system.attempts=[]
        row=dict(width=width,gmres_maxiter=restarts,field_scale=1.,order=5,incident_W=incident,
                 background="swp_50ohm-4.h5",linear_seed_scale=seed_scale,steps=3)
        try:
            state,info=system.newton(incident,seed,steps=3,width=width,gmres_maxiter=restarts)
            trace=info["newton_trace"]
            row.update(status=info.get("reason","converged"),newton_trace=trace,
                       true_linear_residual=next((s["true_linear_residual"] for s in reversed(trace) if s["trials"]),None))
        except TimeoutError:
            row.update(status="iteration_limit",time_budget_exhausted=True)
        last=system.attempts[-1]
        row.update(min_density_ratio=last["min_density_ratio"],min_density_rz=last["min_density_rz"],
                   discarded_harmonics=None)
        comparisons.append(row)
        print(width,row["status"],row.get("true_linear_residual"),flush=True)
    if "krylov_comparison" in report:
        report["first_correction"]=report["krylov_comparison"]
    report.update(krylov_comparison=comparisons,seconds=report["seconds"]+monotonic()-start)
    path.write_text(json.dumps(report,allow_nan=False),encoding="utf8")


def run():
    start=monotonic()
    root=Path("runs/phase6")
    path=root/"maxwell_diag/results.json"
    path.parent.mkdir(exist_ok=True)
    rows=[]
    def save():
        path.write_text(json.dumps(dict(seconds=monotonic()-start,rows=rows,
            recommendation_eligible=False),allow_nan=False),encoding="utf8")

    for mm in (4,3):
        for order in (5,7):
            for name in ("swp_50ohm","continued-ring"):
                if monotonic()-start>195:
                    compare(path)
                    return
                file=root/"maxwell"/f"{name}-{mm}.h5"
                r=Result.load(file)
                if not all(r.assessment[k] for k in ("numerical_converged","conservation_passed")):
                    raise ValueError(file)
                system=DiagnosticTM(r,AxisStudy(solver="maxwell",harmonics=order))
                system.deadline=min(start+200,monotonic()+50)
                seed=None
                for scale in (.25,.5,.75,.9,1.):
                    incident=r.stats["incident"]*scale**2
                    for width,restarts in ((24,1),(36,3)):
                        system.restart,system.restarts=width,restarts
                        row=dict(background=file.name,order=order,field_scale=scale,incident_W=incident,
                                 width=width,gmres_maxiter=restarts,continued=seed is not None)
                        rows.append(row)
                        system.attempts=[]
                        try:
                            result,state=system.solve(incident,seed=seed)
                        except TimeoutError:
                            row.update(status="iteration_limit",time_budget_exhausted=True,
                                       density_trace=system.attempts,discarded_harmonics=None,
                                       true_linear_residual=None,**{k:v for k,v in system.attempts[-1].items()
                                                                   if k.startswith("min_density_")})
                            state=None
                            save()
                            break
                        trace=result["newton_trace"]
                        trials=[t for step in trace for t in step["trials"]]
                        last=trials[-1] if trials else trace[-1] if trace else result
                        row.update(status=result.get("reason","converged"),newton_trace=trace,
                            min_density_ratio=result.get("min_density_ratio",last["min_density_ratio"]),
                            min_density_rz=last["min_density_rz"],discarded_harmonics=result.get("discarded_harmonics"),
                            true_linear_residual=next((s["true_linear_residual"] for s in reversed(trace)
                                                       if s["trials"]),None))
                        print(file.name,order,scale,width,row["status"],round(monotonic()-start,2),flush=True)
                        save()
                        if state is not None or mm!=4 or order!=5:
                            break
                    if state is None:
                        break
                    seed=state
                del system


    compare(path)


if __name__=="__main__":
    run()
