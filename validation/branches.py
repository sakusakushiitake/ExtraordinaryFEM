"""Two independently initialized paths through the same SWP conditions.

The mesh of each reported solution is identical. The 3 and 6 mm grids
are used for initialization only. This tests static multiplicity and is
not evidence for the dynamic stability of either operating state.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


from extraordinaryfem import Project,Result
from extraordinaryfem.studies import Sweep,execute,summarize_paths

HERE=Path(__file__).resolve().parent

def specification(h=.004):
    p=Project.from_template("swp_50ohm").set_parameters(
        gas_model="mixture",size=h,vibration_model="transport",coulomb="ee_ei",
        anderson=9,relaxation=.105,max_iterations=600,tolerance=1.e-4)
    return Sweep(model=p.model,axes={"inner_power_fraction":[.5,.45,.55]},
                 paths=[{"seed_mesh":"6 mm"},{"seed_mesh":"3 mm"}],continuation=True)

def metrics(i,r):
    s=r.stats
    return dict(index=i,path=i//3+1,inner_fraction=r.model.parameters.inner_power_fraction,
        converged=r.convergence["converged"],nodes=len(r.mesh.points),mesh_hash=r.mesh.digest,
        iterations=s["iterations"],residual=s["residual"],
        ne_m3=s["ne_avg"],absorbed_W=s["absorbed"],dc_V=s["dc_bias"],
        Tv_max_K=s["vibration_T_max"],vibration_error=s["vibration_error"],
        power_error=r.power_ledger["modeled_total"]["relative_error"],
        wafer=r.wafer.summary(),full_wafer=r.wafer.summary(0.),warnings=r.warnings)

def run(out=HERE,results=Path(".cache/branches"),load=False,spacing=.004):
    spec=specification(spacing)
    out.mkdir(parents=True,exist_ok=True)
    paths=[results/f"path_{i}.h5" for i in range(spec.count)]
    if not load:
        results.mkdir(parents=True,exist_ok=True)
        def store(i,r):
            r.export(paths[i])
            print(i,r.convergence,flush=True)
        batch=execute(spec,store=store)
        if batch["eligible_count"]!=spec.count:
            raise RuntimeError("Some runs failed the eligibility check. Inspect "+str(results))
    points=[]
    raw=[]
    profiles=[]
    for i,file in enumerate(paths):
        r=Result.load(file)
        meta=r.metadata["study"]
        model,params=list(spec.cases(spec.paths[i//3]))[i%3]
        if not r.convergence["converged"] or meta["index"]!=i or model!=r.model:
            raise ValueError(f"Result does not match branch specification: {file}")
        row=metrics(i,r)
        points.append(row)
        raw.append(dict(index=i,parameters=params,path=i//3,stats=r.stats,wafer=row["wafer"],eligible=True))
        profiles.extend([[i,radius,*v] for radius,*v in zip(r.wafer["r"],r.wafer["ion_flux"],
            r.wafer["N_flux"],r.wafer["Ar_meta_flux"])])
    if len({p["mesh_hash"] for p in points})!=1:raise ValueError("Inconsistent final mesh")
    report=summarize_paths(spec,raw)
    for a,b in zip(raw,points):b.update(solution=a["solution"],solutions=a["solutions"])
    report.update(cases=points,spacing_m=spacing,
        caveat="Steady numerical states at fixed mesh. No temporal stability, grid convergence or experimental validation inferred.")
    (out/"branches.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    with (out/"branch_profiles.csv").open("w",encoding="utf8",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["case","r_m","ion_flux_m-2s-1","N_flux_m-2s-1","Ar_meta_flux_m-2s-1"])
        writer.writerows(profiles)
    for p in points:
        print(p["path"],p["inner_fraction"],p["solution"],p["absorbed_W"],p["wafer"]["ion_flux"]["cv"])
    return report


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--load",action="store_true")
    arg.add_argument("--out",type=Path,default=HERE)
    arg.add_argument("--results",type=Path,default=Path(".cache/branches"))
    arg.add_argument("--spacing",type=float,default=.004)
    run(**vars(arg.parse_args()))
