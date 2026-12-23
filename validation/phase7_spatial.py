"""Repeat the pulsed trajectory on a distinct physical mesh from its own ON state."""
import argparse
import json
from pathlib import Path

from extraordinaryfem import Result, PulseStepError
from extraordinaryfem.refinement import profile_change
from validation.phase7_pulse import make_project,report


def run(directory,size,reference,*,reuse=False,resume=False):
    p=make_project("slow").set_parameters(size=size,max_iterations=640)
    directory.mkdir(exist_ok=True,parents=True)
    base=Result.load(reference)
    if not base.metadata["pulse"]["periodic"] or not base.metadata["pulse"]["timestep_verified"]:
        raise ValueError("A periodic, time-resolved reference is required")
    if base.model.mesh.size<=size:
        raise ValueError("The next spatial grid must be finer than its reference")
    ref=base.metadata["pulse"]["settings"]
    if (ref["frequency"]!=1.e3 or ref["duty"]!=.5 or ref["power_on"]!=500. or ref["power_off"]!=0.
            or ref["rise_s"] or ref["fall_s"] or base.model.parameters.gas!=p.model.parameters.gas
            or base.model.parameters.pressure!=p.model.parameters.pressure):
        raise ValueError("Different waveform or gas for the 1 kHz comparison")
    r=None
    for label,options in (
        ("settling",dict(cycles=48,steps_per_cycle=32,edge_refinements=5,max_steps=3500)),
        ("fine",dict(cycles=8,steps_per_cycle=128,edge_refinements=4,max_steps=5200,
                     compare_cw=True,verify_timestep=True))):
        settings=dict(frequency=1.e3,duty=.5,power_on=500.,power_off=0.,stop_when_periodic=True,**options)
        if reuse:
            settings["reuse_preconditioner"]=True
        data=dict(case=label,settings=settings,mesh_size_m=size,parent=r.solution_id() if r else None,
                  experimentally_validated=False,recommendation_eligible=False)
        path=directory/(label+".json")
        if label=="settling" and resume and path.exists():
            saved=json.loads(path.read_text(encoding="utf-8"))
            if saved.get("solution"):
                r=Result.load(directory/"settling.h5")
                if (r.model.mesh.size!=size or saved["settings"]!=settings or r.solution_id()!=saved["solution"]):
                    raise ValueError("Different settling trajectory")
                print(label,"restored",flush=True)
                continue
        try:
            r=p.solve_pulsed(**settings,initial=r,
                progress=lambda i,v:print(label,i,v["cycle"],v["time_s"],v["ne_avg"],flush=True)
                    if i%100==0 else None)
        except PulseStepError as exc:
            data.update(error=str(exc),reached_s=exc.time_s)
            path.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
            raise
        r=Result.load(r.export(directory/(label+".h5")))
        data.update(report(r),solution=r.solution_id(),nodes=len(r.mesh.points),
                    charge_blocks_reused=r.metadata["pulse"]["charge_blocks_reused"],
                    charge_factorizations=r.metadata["pulse"]["charge_factorizations"])
        if label=="fine" and data["periodic"] and data["grid"]:
            a,b=base.metadata["pulse"],r.metadata["pulse"]
            change={k:b["last_cycle_mean"][k]/a["last_cycle_mean"][k]-1. for k in
                    ("absorbed","ne","Te_mean","N","ion_flux","N_flux","Ar_meta","N2_A")}
            change["residual_ne"]=b["residual_ne_m3"]/a["residual_ne_m3"]-1.
            profiles={k:profile_change(base,r,"pulse_avg_"+k) for k in ("ion_flux","N_flux")}
            data.update(grid_source=base.solution_id(),mesh_change=change,profile_l2=profiles,
                        spatial_verified=bool(max(abs(v) for v in change.values())<=.02 and max(profiles.values())<=.05))
        path.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
        print(label,data["cycles"],data["periodic"],data["grid"],data.get("mesh_change"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--size",type=float,default=.006)
    parser.add_argument("--reuse",action="store_true",help="Reuse mixed Poisson preconditioners between time steps")
    parser.add_argument("--resume",action="store_true",help="Restore the matching settling result if present")
    args=parser.parse_args()
    run(args.directory,args.size,args.reference,reuse=args.reuse,resume=args.resume)
