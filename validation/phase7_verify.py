"""Refine a completed pulse trajectory, preserving its earlier time-grid comparisons."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Result, PulseStepError
from validation.phase7_periods import CONTROL
from validation.phase7_pulse import make_project,report


def refine(root,name,resume=False):
    p=make_project(name)
    folder=root/"periodic"
    source=folder/(name+"-fine.h5")
    r=Result.load(source)
    for level in range(1,5):
        prior=r.metadata["pulse"]
        if prior["timestep_verified"] and prior["periodic"]:
            break
        inputs=prior["requested_settings"].copy()
        # First allow a remaining slow state to settle, then increase
        # temporal resolution when the two time grids disagree.
        if not prior["timestep_verified"]:
            if inputs["steps_per_cycle"]>128:
                print(name,"paired-grid limit reached",flush=True)
                break
            inputs["steps_per_cycle"]*=2
            # Finite ramps already have dedicated intervals. Very short
            # geometric cuts at their smooth ends can stall an implicit solve.
            if not inputs.get("rise_s") and not inputs.get("fall_s"):
                inputs["edge_refinements"]=max(inputs.get("edge_refinements",0),3)
        inputs.update(stop_when_periodic=True,compare_cw=True,verify_timestep=True,
                      cycles=8,max_steps=12000)
        key=f"{name}-check{level}"
        parent=r.solution_id()
        record=folder/(key+".json")
        if resume and record.exists():
            saved=json.loads(record.read_text(encoding="utf-8"))
            if saved["parent"]!=parent or saved["settings"]!=inputs:
                raise ValueError("The continuation does not match the previous time grid")
            if "error" not in saved:
                r=Result.load(folder/(key+".h5"))
                if saved["solution"]!=r.solution_id():
                    raise ValueError("Mismatched saved trajectory")
                print(key,"restored",flush=True)
                continue
        try:
            result=p.solve_pulsed(initial=r,**inputs,progress=lambda i,v:print(
                key,i,v["cycle"],v.get("time_grid"),flush=True) if i%200==0 else None)
        except PulseStepError as exc:
            data=dict(case=key,settings=inputs,parent=parent,error=str(exc),reached_s=exc.time_s,
                      recommendation_eligible=False,experimentally_validated=False)
            record.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
            print(key,str(exc),flush=True)
            break
        r=Result.load(result.export(folder/(key+".h5")))
        if r.solution_id()!=result.solution_id():
            raise AssertionError("HDF5 changed the transient solution")
        data=report(r)|dict(case=key,settings=inputs,parent=parent,solution=r.solution_id(),
                            recommendation_eligible=False,experimentally_validated=False)
        record.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
        print(key,data["cycles"],data["periodic"],data["grid"],max(data["grid_change"].values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--cases",nargs="+",choices=list(CONTROL),default=list(CONTROL))
    p.add_argument("--resume",action="store_true",help="Continue from matching HDF5 and JSON pairs")
    args=p.parse_args()
    for name in args.cases:
        refine(args.root,name,args.resume)
