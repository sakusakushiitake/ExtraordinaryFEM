"""Longer trajectories for non-steady short-pulse records. Preserve the originals."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Result,PulseStepError
from validation.phase7_pulse import make_project,report,CASES

CONTROL={
    "fast":(8,32),"ramps":(12,20),"unbiased":(8,24),"vibrational":(8,16),"nonlinear":(4,8)
}


def continue_case(root,case,verify_only=False):
    folder=root/"periodic"
    folder.mkdir(exist_ok=True,parents=True)
    ref=root/"refined" if case in ("fast","ramps") else root
    r=Result.load(ref/(case+".h5"))
    project=make_project(case)
    coarse,fine=CONTROL[case]
    common=CASES[case]|dict(stop_when_periodic=True)
    for tag,settings in (("settling",dict(cycles=96,steps_per_cycle=coarse,max_steps=3200)),
                         ("fine",dict(cycles=8,steps_per_cycle=fine,verify_timestep=True,compare_cw=True,max_steps=3200))):
        options=common|settings
        name=case+"-"+tag
        if verify_only and tag=="settling":
            data=json.loads((folder/(name+".json")).read_text(encoding="utf-8"))
            if data["parent"]!=r.solution_id() or data["settings"]!=options:
                raise ValueError("Mismatched settling trajectory")
            r=Result.load(folder/(name+".h5"))
            if data["solution"]!=r.solution_id():
                raise ValueError("Invalid settling archive")
            continue
        record=dict(case=name,parent=r.solution_id(),settings=options,
                    recommendation_eligible=False,experimentally_validated=False)
        try:
            r=project.solve_pulsed(initial=r,**options,
                progress=lambda i,v:print(name,i,v["cycle"],flush=True) if i%100==0 else None)
            check=Result.load(r.export(folder/(name+".h5")))
            if check.solution_id()!=r.solution_id():
                raise ValueError("Solution changed on reload")
            record.update(report(check),solution=check.solution_id())
        except (RuntimeError,ValueError,ArithmeticError) as e:
            record.update(error=str(e))
            if isinstance(e,PulseStepError):
                record.update(reached_s=e.time_s)
        (folder/(name+".json")).write_text(json.dumps(record,allow_nan=False),encoding="utf-8")
        print(name,record.get("cycles"),record.get("periodic"),record.get("grid"),record.get("error"),flush=True)
        if "error" in record:
            break


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--cases",nargs="+",choices=list(CONTROL),default=list(CONTROL))
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    for name in args.cases:
        continue_case(args.root,name,args.verify_only)
