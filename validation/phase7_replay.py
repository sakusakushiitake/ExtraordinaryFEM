"""Audit both clocks when a saved fine result predates coarse-cycle logging."""
import argparse
import json
from pathlib import Path

from extraordinaryfem import Result
from validation.phase7_pulse import make_project,report


CASES={"refined/shallow":"shallow","periodic/vibrational-fine":"vibrational",
       "periodic/nonlinear-fine":"nonlinear","continued/fine":"slow","spatial6/fine":"slow"}


def differences(a,b):
    values={}
    for k in ("absorbed","ne","Te_mean","Tg","N","ion_flux","N_flux","Ar_meta","N2_A"):
        x,y=a["last_cycle_mean"].get(k),b["last_cycle_mean"].get(k)
        if x is not None and y is not None:
            values[k]=abs(x-y)/max(abs(x),abs(y),1.e-30)
    values["residual_ne"]=abs(a["residual_ne_m3"]-b["residual_ne_m3"])/max(b["residual_ne_m3"],1.)
    return values


def run(root,resume=False):
    out=root/"replay"
    out.mkdir(exist_ok=True,parents=True)
    for name,project in CASES.items():
        source=root/name
        saved=json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        fine=Result.load(source.with_suffix(".h5"))
        meta=fine.metadata["pulse"]
        if saved.get("solution",fine.solution_id())!=fine.solution_id() or not meta["timestep_verified"]:
            raise ValueError(f"Unverified fine reference {name}")
        if "coarse_periodic" in meta:
            continue
        initial=None
        if saved.get("parent"):
            parent=source.with_name(source.name.replace("fine","settling")).with_suffix(".h5")
            initial=Result.load(parent)
            if saved["parent"]!=initial.solution_id():
                raise ValueError(f"Different restart {name}")
        target=out/(name.replace("/","-")+".h5")
        options=dict(saved["settings"],cycles=len(meta["cycles"]),verify_timestep=False,
                     stop_when_periodic=False,compare_cw=False)
        if resume and target.exists():
            coarse=Result.load(target)
            previous=json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            if (previous["settings"]!=options or previous["coarse"]!=coarse.solution_id()
                    or previous["fine"]!=fine.solution_id()):
                raise ValueError("Different time-grid controls")
        else:
            p=make_project(project)
            if name.startswith("spatial"):p.set_parameters(size=fine.model.mesh.size,max_iterations=640)
            r=p.solve_pulsed(**options,initial=initial,
                progress=lambda i,d: print(name,i,d["cycle"],flush=True) if i%100==0 else None)
            coarse=Result.load(r.export(target))
        info=coarse.metadata["pulse"]
        summary=report(coarse)
        if (len(info["cycles"])!=len(meta["cycles"]) or fine.mesh.digest!=coarse.mesh.digest
                or abs(info["initial"]["ne"]/meta["initial"]["ne"]-1.)>1.e-6):
            raise ValueError(f"Time or space mismatch for {name}")
        diff=differences(info,meta)
        mismatch=max(abs(v-meta["time_grid_change"][k]) for k,v in diff.items())
        row=dict(path=name,fine=fine.solution_id(),coarse=coarse.solution_id(),settings=options,
                 periodic=info["periodic"],steps=info["steps"],cycles=info["cycles"],
                 grid_change=diff,grid_difference=mismatch,storage_error=summary["electron_storage_error"],
                 warnings=coarse.warnings,conservation=coarse.assessment["conservation_passed"],
                 experimentally_validated=False,recommendation_eligible=False)
        target.with_suffix(".json").write_text(json.dumps(row,allow_nan=False),encoding="utf-8")
        print(name,row["periodic"],mismatch,max(diff.values()),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.root,args.resume)
