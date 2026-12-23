"""Separate the Ar-N feedback contrast from changes due to spatial refinement."""
import argparse
import json
from pathlib import Path

from extraordinaryfem import Project,Result
from extraordinaryfem.refinement import profile_change
from validation.phase6_feedback import controls,evaluate,metrics
from validation.phase6_arn import cases


def compare(old,new):
    a,b=metrics(old),metrics(new)
    delta={k:b[k]/a[k]-1. for k in ("ne","N","ion","loss","Te","all_ions_s")}
    norm={k:profile_change(old,new,k) for k in ("ion_flux","N_flux")}
    if "ArN2_plus" in new.nodes:
        k="ArN2_plus_wafer_flux_fraction"
        delta[k]=new.stats[k]/old.stats[k]-1.
        norm["ArN2_plus_flux"]=profile_change(old,new,"ArN2_plus_flux")
    return dict(previous_size_m=old.model.mesh.size,relative=delta,profile_l2=norm,
        grid_verified=max(abs(x) for x in delta.values())<=.02 and max(norm.values())<=.05)


def run(folder):
    path=folder/"feedback"
    output=path/"mesh.json"
    rates=dict(controls())
    keys=("k1e-43","loss")
    rows=[]
    for idx in (9,11,3,5):
        name,pressure,x=list(cases())[idx]
        parent=Result.load(folder/f"arn-{idx:02d}.h5")
        prev={k:Result.load(path/f"{idx:02d}-{k}.h5") for k in keys}
        for size in (.0045,.003375):
            entry=dict(index=idx,template=name,pressure_Pa=pressure,N2=x,size_m=size,
                       cases={},recommendation_eligible=False,experimentally_validated=False)
            tag=f"{idx:02d}-{size*1.e6:g}"
            try:
                temp=Project(parent.model).set_parameters(size=size,max_iterations=900).solve(initial=parent)
                entry.update(converged=temp.assessment["numerical_converged"],
                             conservation=temp.assessment["conservation_passed"],
                             warnings=temp.warnings,nodes=len(temp.mesh.points))
                if entry["converged"] and entry["conservation"] and not temp.convergence["extinct"]:
                    entry.update(parent=compare(parent,temp),metrics=metrics(temp))
                    parent=Result.load(temp.export(path/(tag+"-parent.h5")))
                    for k in keys:
                        file=path/(tag+"-"+k+".h5")
                        case=evaluate(parent,rates[k],save=file)
                        entry["cases"][k]=case
                        if "metrics" in case:
                            current=Result.load(file)
                            case["mesh"]=compare(prev[k],current)
                            prev[k]=current
            except (RuntimeError,ValueError,ArithmeticError) as e:
                entry["error"]=str(e)
            print(tag,entry.get("converged"),entry.get("conservation"),
                  [(k,q.get("relative",{}).get("ne"),q.get("mesh",{}).get("grid_verified"))
                   for k,q in entry["cases"].items()],entry.get("error",""),flush=True)
            rows.append(entry)
            output.write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    run(parser.parse_args().directory)
