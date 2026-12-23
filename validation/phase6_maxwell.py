"""Microwave scattering at a fixed background, with density and current harmonics.

The two chambers share a single driven inner port and a fixed sheath.
Intermediate and failed continuations are never used as measurements.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project,Result
from extraordinaryfem.axis_harmonics import AxisStudy
from extraordinaryfem.harmonic_tm import DrivenTM


def case(name,mm):
    return Project.from_template(name).set_parameters(
        size=mm*.001,sheath_domain="fixed",inner_power_fraction=1.,coherent=True,tm_basis="radial",
        microwave_reference="incident",microwave_power=500.,wave_pressure=3.,pressure_poles=0,
        max_iterations=800,compute_device="cpu")


def accepted(r):
    a=r.assessment
    return bool(a["numerical_converged"] and a["conservation_passed"] and not r.convergence["extinct"])


def reference(folder,name,mm,previous,reuse):
    p=case(name,mm)
    path=folder/f"{name}-{mm}.h5"
    if reuse and path.exists():
        direct=Result.load(path)
        if direct.model!=p.model.frozen_kinetics() or not accepted(direct):
            raise ValueError("Different direct plasma solution")
    elif reuse and name=="swp_915_ring" and (folder/f"failed-{mm}.json").exists():
        saved=json.loads((folder/f"failed-{mm}.json").read_text(encoding="utf-8"))
        if saved["converged"] or saved["mesh"]!=p.mesh().digest:
            raise ValueError("Inconsistent direct start")
        direct=None
    else:
        trial=p.solve()
        direct=Result.load(trial.export(path)) if accepted(trial) else None
        if direct is None:
            (folder/f"failed-{mm}.json").write_text(json.dumps(dict(converged=False,mesh=trial.mesh.digest,
                warnings=trial.warnings,convergence=trial.convergence),allow_nan=False),encoding="utf-8")
    if name=="swp_50ohm":
        if direct is None:raise ValueError("No reference discharge")
        return direct,{}
    file=folder/f"continued-ring-{mm}.h5"
    if reuse and file.exists():
        r=Result.load(file)
        if r.model!=p.model.frozen_kinetics() or not accepted(r):raise ValueError("Different continued plasma solution")
    else:
        if previous is None:
            previous=Project(p.model).set_parameters(microwave_reference="absorbed",microwave_power=420.,
                                                     relaxation=.12,max_iterations=520).solve()
            if not accepted(previous):raise ValueError("No accepted ring seed")
        trial=p.solve(initial=previous)
        if not accepted(trial):raise ValueError("No accepted ring continuation")
        r=Result.load(trial.export(file))
    return r,dict(direct=direct is not None,absorbed_change=(
        r.stats["absorbed"]/direct.stats["absorbed"]-1. if direct is not None else None))


def compare(system,scale):
    r=system.source
    incident=r.stats["incident"]*scale**2
    linear,seed=system.solve(incident,nonlinear=False,fields=True)
    value,solution=system.solve(incident,fields=True,seed=seed)
    baseline=np.asarray(linear.pop("fields")["heat_w_m3"])
    expected=r.cells["q_mw"][system.mask]*scale**2
    vol=system.vol.reshape(-1,system.width).sum(axis=1)
    mismatch=float(vol@abs(expected-baseline)/linear["absorbed_W"])
    power_error=max(abs(linear["absorbed_W"]/(scale**2*r.stats["absorbed"])-1.),
        abs(linear["outgoing_W"]-scale**2*(r.stats["reflected"]+r.stats["transmitted"]))/incident)
    if max(mismatch,power_error)>1.e-7:
        raise ArithmeticError("Different linear reference")
    row=dict(field_scale=scale,harmonics=system.spec.harmonics,incident_W=incident,linear_W=linear["absorbed_W"],
             linear_outgoing_W=linear["outgoing_W"],linear_mismatch=mismatch,linear_error=power_error,
             converged=solution is not None,warnings=value["warnings"],iterations=value["iterations"])
    if solution is None:
        row.update(reason=value["reason"],residual=value.get("residual"))
        return row
    if max(value["em_balance_error"],value["power_error"],value["continuity_residual"])>1.e-5:
        raise ArithmeticError("Inconsistent driven harmonic solution")
    heat=np.asarray(value.pop("fields")["heat_w_m3"])
    shape=vol@(abs(heat/value["absorbed_W"]-baseline/linear["absorbed_W"])*.5)
    if abs(heat@vol/value["absorbed_W"]-1.)>1.e-9:
        raise ArithmeticError("Heat integral mismatch")
    row.update(relative_absorption=value["absorbed_W"]/linear["absorbed_W"]-1.,redistributed=shape,
               coarse_fraction=float(vol@(heat*(r.cells["longitudinal_step"][system.mask]>np.pi/5))/value["absorbed_W"]))
    row.update({k:value[k] for k in ("residual","absorbed_W","port_powers","power_error","peak_modulation",
        "spectrum","peak_dc_fraction","min_density_ratio","rectified_voltage_span_V","harmonic_outgoing_W",
        "outgoing_W","passive_loss_W","em_balance_error","charge_error","continuity_residual","discarded_harmonics")})
    if value.get("newton_trace"):
        row.update(newton_steps=len(value["newton_trace"])-1)
    return row


def run(folder,resume):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"driven.json"
    old={}
    if resume and path.exists():
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            old[row["solution_id"],row["harmonics"],row["field_scale"]]=row
    rows=[]
    previous={}
    for mm in (5,4,3):
        for name in ("swp_50ohm","swp_915_ring"):
            r,branches=reference(folder,name,mm,previous.get(name),resume)
            previous[name]=r
            for order in (3,5,7):
                system=DrivenTM(r,AxisStudy(harmonics=order,solver="maxwell",max_iterations=100))
                for scale in ((.01,.25,1.) if order==3 else (1.,)):
                    key=r.solution_id(),order,scale
                    if key in old:
                        data=old[key]
                    else:
                        data=compare(system,scale)
                        data.update(solution_id=key[0],template=name,size_mm=mm,nodes=len(r.mesh.points),
                            carrier_coarse_fraction=r.stats["pressure_coarse_fraction"],source_warnings=r.warnings,
                            initialization=branches)
                    rows.append(data)
                    print(name,mm,order,scale,data["converged"],data.get("reason"),data.get("absorbed_W"),
                          data.get("harmonic_outgoing_W"),data.get("discarded_harmonics"),flush=True)
                    tmp=path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(schema="maxwell-harmonics-v1",rows=rows,
                        experimentally_validated=False,recommendation_eligible=False),allow_nan=False),encoding="utf-8")
                    tmp.replace(path)
                del system


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.folder,args.resume)
