"""Selection and hold-out refinement in the 915 MHz, 300 mm example.

Each sampled design is tested at three pressures. The nominal design
response is never substituted for a failed neighbouring solve. Fresh
starts and grid transfers are evaluated separately in the recheck.
"""
from __future__ import annotations
import csv
import argparse
import json
from pathlib import Path

from extraordinaryfem import Project, Result
from extraordinaryfem.studies import Optimization,execute,assess_case,score_design,frontier
from .coupled import BASE,summary
from .ghz import contrast

SPEC=BASE.parent/"examples"/"robust.json"
RESULTS=Path(".cache/robust1")
DEFAULT=BASE/"design.json"


def read(folder):
    return Optimization.model_validate_json((folder/"study.json").read_text(encoding="utf8"))


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


def run(folder,spec=SPEC):
    folder.mkdir(exist_ok=True,parents=True)
    s=Optimization.model_validate_json(spec.read_text(encoding="utf8"))
    (folder/"study.json").write_text(s.model_dump_json(indent=2),encoding="utf8")
    def store(i,r):
        r.export(folder/f"case-{i}.h5")
        print(i,r.convergence["converged"],r.stats.get("absorbed"),flush=True)
    write_json(folder/"summary.json",execute(s,store=store))


def view(study,result,attributes):
    row=attributes.copy()
    assess_case(result.summary(),row,study)
    row.update(converged=result.convergence["converged"],mesh=result.mesh.digest,
        pressure_pa=result.model.parameters.pressure,nodes=len(result.mesh.points),
        size_m=result.model.mesh.size,warnings=result.warnings,solution=result.origin()["solution_id"],
        values=summary(result)["values"],ledger=summary(result)["ledger"])
    for name in ("ion_flux","N_flux","Ar_meta_flux"):
        if name in result.wafer.data:
            vals=result.wafer.uniformity(name,edge_exclusion=0.)
            row[name]={k:vals[k] for k in ("mean","cv","integral")}
    return row


def evaluate(folder,spec=SPEC):
    s=read(folder)
    if s!=Optimization.model_validate_json(spec.read_text(encoding="utf8")):
        raise ValueError("Wrong optimization configuration")
    src=json.loads((folder/"summary.json").read_text(encoding="utf8"))
    rows=[]
    designs=[]
    for d in src["designs"]:
        batch=[]
        for i in d["indices"]:
            point=src["cases"][i]
            if "error" in point:raise RuntimeError(point["error"])
            r=Result.load(folder/f"case-{i}.h5")
            record=view(s,r,r.metadata["study"])
            if (r.origin()["solution_id"]!=point["solution_id"] or record["eligible"]!=point["eligible"]
                or record.get("feasible")!=point.get("feasible")):
                raise ValueError("The saved solution or eligibility changed in case "+str(i))
            batch.append(record)
        rows.extend(batch)
        designs.append(score_design(s,batch,d["parameters"],d["design"]))
    if designs!=src["designs"] or frontier(designs)!=src["pareto"]:raise ValueError("Design score mismatch")
    best=min((d for d in designs if d["feasible"]),key=lambda d:d["score"],default=None)
    if best is None or best["design"]!=src["best_design"]:raise ValueError("No consistent best design")
    return src|dict(cases=rows,source=f"examples/{spec.name}",assumption="Simulation only. No measured validation or assurance of global optimality. All pressures tested independently. Rechecks do not change selection.")


def verify(folder,design,*,run=False):
    """Do the rankings and worst case survive new meshing and initialization?"""
    s=read(folder)
    report={}
    names=["continue3","continue2","cold3","alternative3"]
    for name in names:report[name]=[]
    for j in range(len(s.loads)):
        i=design*len(s.loads)+j
        reference=Result.load(folder/f"case-{i}.h5")
        attributes=reference.metadata["study"]
        assert attributes["design"]==design
        point=attributes["parameters"]
        parent=reference
        warm=None
        for name in names:
            h=.002 if name=="continue2" else .003
            p=Project(s.model).set_parameters(**point,size=h,tolerance=1.e-4,sheath_tolerance=.003,
                max_iterations=750,rf_field_tolerance=0.,charge_solver="direct")
            if name=="alternative3":
                p.set_parameters(ne_initial=4.e16)
            if name.startswith("continue"):
                warm=parent
                if not warm.convergence["converged"]:
                    report[name].append(dict(index=i,parameters=point,eligible=False,error="Invalid parent for transfer"))
                    continue
                p=Project(warm.model).set_parameters(size=h,tolerance=1.e-4,sheath_tolerance=.003,
                    max_iterations=750,rf_field_tolerance=0.,charge_solver="direct")
            else:warm=None
            filename=folder/f"check-{i}-{name}.h5"
            if run and not filename.exists():
                r=p.solve(initial=warm)
                r.export(filename)
            else:r=Result.load(filename)
            if r.model.parameters!=p.model.parameters or r.model.mesh.size!=h:
                raise ValueError("Incorrect recheck "+filename.name)
            record=view(s,r,attributes)
            if record["eligible"]:
                record["from_selection"]=contrast(reference,r)
                if warm:record["from_previous"]=contrast(warm,r)
            if name.startswith("continue"):parent=r
            report[name].append(record)
            print(design,i,name,r.convergence["converged"],r.stats["absorbed"],
                  record["ion_flux"]["cv"],record["N_flux"]["cv"],flush=True)
    return {k:dict(score=score_design(s,rows,rows[0]["parameters"],design),cases=rows) for k,rows in report.items()}

def save(report,dest=DEFAULT):
    write_json(dest,report)
    with dest.with_suffix(".csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["design","case","pressure_pa","split","input_w","absorbed_w","dc_bias_v","ne_m-3",
            "ion_m-2s-1","ion_cv","N_m-2s-1","N_cv","converged","eligible","feasible"])
        for c in report["cases"]:
            u=c["parameters"]
            v=c["values"]
            writer.writerow([c["design"],c["index"],c["pressure_pa"],u["inner_power_fraction"],
                u["microwave_power"],v["absorbed"],v["dc_bias"],v["ne_avg"],c["ion_flux"]["mean"],
                c["ion_flux"]["cv"],c["N_flux"]["mean"],c["N_flux"]["cv"],c["converged"],c["eligible"],c.get("feasible",False)])


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--results",type=Path,default=RESULTS)
    arg.add_argument("--out",type=Path,default=DEFAULT)
    arg.add_argument("--wide",action="store_true",help="Use 40 to 96 percent and 500 to 1000 W")
    arg.add_argument("--load",action="store_true")
    arg.add_argument("--recheck",action="store_true")
    arg.add_argument("--check-only",action="store_true")
    opts=arg.parse_args()
    spec=SPEC
    if opts.wide:
        spec=SPEC.with_name("robust_wide.json")
        if opts.results==RESULTS:opts.results=RESULTS.with_name("robust_wide")
        if opts.out==DEFAULT:opts.out=DEFAULT.with_name("design_wide.json")
    if not opts.load and not opts.check_only:run(opts.results,spec)
    report=evaluate(opts.results,spec)
    print("selected",report["best_design"],report["pareto"],flush=True)
    if opts.recheck or opts.check_only:
        report["recheck"]=verify(opts.results,report["best_design"],run=not opts.load)
    save(report,opts.out)
