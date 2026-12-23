"""Continue a 1 kHz afterglow without replacing an unverified prior cycle."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Result
from validation.phase7_pulse import make_project,report


def run(directory, seed):
    project=make_project("slow")
    r=Result.load(seed)
    directory.mkdir(exist_ok=True,parents=True)
    for label, options in (
        ("settling",dict(cycles=32,steps_per_cycle=32,edge_refinements=5,max_steps=3000)),
        ("fine",dict(cycles=6,steps_per_cycle=128,edge_refinements=4,
                     max_steps=4000,verify_timestep=True,compare_cw=True))):
        settings=dict(frequency=1.e3,duty=.5,power_on=500.,power_off=0.,stop_when_periodic=True,**options)
        parent=r.solution_id()
        r=project.solve_pulsed(**settings,initial=r,
            progress=lambda n,v:print(label,n,v["time_s"],flush=True) if n%100==0 else None)
        saved=Result.load(r.export(directory/(label+".h5")))
        data=report(saved)|dict(case=label,settings=settings,parent=parent,solution=saved.solution_id())
        (directory/(label+".json")).write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
        print(label,data["cycles"],data["grid"],data["periodic"],data["cycle_error"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("seed",type=Path)
    a=p.parse_args()
    run(a.directory,a.seed)
