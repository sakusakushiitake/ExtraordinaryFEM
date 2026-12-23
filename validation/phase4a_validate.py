"""Historical archive script tied to commit 354cb16~1.

R1 solver ablations. Use --isolated-bench on a quiet Windows host."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from validation._historical import require_historical_inputs
BASE=Path(__file__).with_name("phase4_baseline.json")
FRONT=BASE.with_name("phase2b_4c2_results.json")
KEYS=("charge_factorizations charge_repeat_factors charge_krylov_steps coupled_fallbacks anderson_resets "
      "seconds_prepare_properties seconds_excl_prepare seconds_linear").split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,
                              default=lambda x:x.tolist())+"\n",encoding="utf8")


def compare(a,b):
    """Gas CV, EM P1/cell and boundary Gauss weighted errors. Keep
    near-zero residual fields in their own absolute and relative table."""
    from validation.phase2b_4a2 import all_fields,L2
    fields=all_fields(a,b)
    assert a.surface.keys()==b.surface.keys()
    surf={k:L2(v,b.surface[k],a.surface["area"]) for k,v in a.surface.items()}
    physical={k:v for k,v in fields.items() if "residual" not in k}
    physical_wall={k:v for k,v in surf.items() if "residual" not in k}
    absolute={f"{group}.{k}":float(abs(v-getattr(b,group)[k]).max())
              for group in ("nodes","surface") for k,v in getattr(a,group).items() if "residual" in k}
    keys=("ne","Te","Tg","potential","Ar","H2","SiH4","SiH3","SiH2","H","Si2H6",
          "Ar_plus","H2_plus","H3_plus","SiH3_plus","SiH2_plus","SiH3_minus")
    rate=a.stats["deposition_A_min"]
    return dict(field_L2=fields,surface_L2=surf,residual_max_abs=absolute,
        physical_L2=max(physical.values()),surface_physical_L2=max(physical_wall.values()),
        major_L2=max(fields[k] for k in keys if k in fields),
        all_L2=max(max(fields.values()),max(surf.values())),
        deposition_relative=abs(b.stats["deposition_A_min"]/rate-1) if rate else None,
        delta_cv_pp=100*(b.stats["deposition_cv"]-a.stats["deposition_cv"]),
        both_certified=bool(a.convergence["converged"] and b.convergence["converged"]),
        same_iterations=a.stats["iterations"]==b.stats["iterations"],
        same_initial=a.metadata["effective_initial_hash"]==b.metadata["effective_initial_hash"])


def worker(folder,tag,opts,parent,threads,isolated,profile):
    from extraordinaryfem import Project,Result,_core,silane
    if profile is not None:silane._solver_stage.set(profile)
    from validation.phase4_baseline import isolation
    if isolated:isolation()
    assert _core.rate_threads()==threads
    p=Project.from_template("icp_sih4_ar").set_parameters(**opts)
    seed=Result.load(folder/(parent+".h5")) if parent else None
    if seed is not None and not seed.convergence["converged"]:raise ValueError("Uncertified parent "+parent)
    info=dict(tag=tag,threads=threads,isolated=isolated,profile=profile,parameters=opts,parent=parent,
              git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              pyd_sha256=digest(Path(_core.__file__).read_bytes()),model_hash=digest(p.model.model_dump_json().encode()),
              parent_id=seed.solution_id() if seed else None,converged=False)
    trace=[]
    def progress(i,s):
        trace.append(dict(iteration=i,**{k:v for k,v in s.items() if k in (
            "residual","species_error","neutral_residual","gas_energy_error","energy_local_residual",
            "step","pseudo_inverse_dt","linear_defect","element_error","front_movement","anderson_resets",
            "anderson_accepted","anderson_rejected","charge_factorizations","charge_krylov_steps")}))
    start=time.perf_counter()
    try:
        r=p.solve(initial=seed,progress=progress)
        elapsed=time.perf_counter()-start
        peak=psutil.Process().memory_info().peak_wset/2**20
        m=r.metadata;s=r.stats
        info.update(seconds=elapsed,peak_RSS_MiB=peak,solution_id=r.solution_id(),mesh_hash=r.mesh.digest,
                    nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),stats=s,
                    initial_hash=m["effective_initial_hash"],initial=m["effective_initial"],
                    collision_manifest_sha256=m["collision_manifest_sha256"],stages=m["continuation_stages"],
                    status=m["certification_status"],assessment=r.assessment,warnings=r.warnings,
                    iterations=int(s["iterations"]),converged=r.convergence["converged"],
                    ledger=m["ledger"],metrics={k:s.get(k,0.) for k in KEYS})
        back=Result.load(r.save(folder/(tag+".h5")))
        assert back.solution_id()==r.solution_id() and back.convergence==r.convergence
    except (RuntimeError,ValueError,FloatingPointError,MemoryError) as exc:
        info.update(error=repr(exc),seconds=time.perf_counter()-start,
                    peak_RSS_MiB=psutil.Process().memory_info().peak_wset/2**20,converged=False)
    info["tail"]=trace[-5:]
    write(folder/(tag+".json"),info)
    write(folder/(tag+".trace"),trace)
    print(tag,info["converged"],round(info["seconds"],2),len(trace),
          *(int(info.get("metrics",{}).get(k,-1)) for k in KEYS[:5]),info.get("error",""),flush=True)
    if isolated:isolation()


def run(folder,tag,options,parent="",threads=6,*,profile=None,isolated=False):
    folder.mkdir(exist_ok=True,parents=True)
    payload=json.dumps([tag,options,parent,threads,isolated,profile])
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"worker",str(folder),payload],
        cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",
        PYTHONHASHSEED=str(threads)),check=True)
    return read(folder/(tag+".json"))


def split_plan():
    rows=read(BASE)["cases"]
    path=[]
    tag="signed260.0"
    while tag:
        path.append(tag)
        tag=rows[tag]["parent"]
    return ["A1_MS",*reversed(path)]


def split(folder,isolated=False):
    rows=read(BASE)["cases"]
    for tag in split_plan():
        row=rows[tag]
        x=run(folder,tag,row["parameters"],row["parent"],profile=0,isolated=isolated)
        if not x["converged"] or x["solution_id"]!=row["solution_id"]:
            raise ValueError("Split changed field: "+tag)


def legacy(name):
    return dict(size=.009) if name=="reference" else dict(size=.009,chemistry_profile="r1_physical",h2_plus_model=name)


def standard_plan():
    rows=read(BASE)["cases"]
    for name in ("reference","qssa","explicit"):
        for prefix,profile in (("oracle_",0),("current_",4)):
            yield prefix+name,legacy(name),"",6,profile
    for key in ("E1_CE_6T","E2_CE_transfer","E2_MS_transfer"):
        v=rows[key]
        yield "oracle_"+key,v["parameters"],v["parent"],6,0
    for stage in (1,2,3):
        for key in ("signed260.0","E2_CE_transfer"):
            v=rows[key]
            yield f"stage{stage}_"+key,v["parameters"],v["parent"],6,stage
    for key,label,n in (("E1_CE_6T","E1_6T",6),("E1_CE_1T","E1_1T",1),
            ("E2_CE_transfer","E2_CE",6),("E2_MS_transfer","E2_MS",6),("E2_CE_cold","E2_cold",6)):
        row=rows[key]
        yield label,row["parameters"],row["parent"],n,4
    for key in ("A1_MS","signed260.0"):
        v=rows[key]
        yield "replay_"+key,v["parameters"],v["parent"],6,0
    for solver in ("mixed","krylov"):
        for label,limit in (("equal",16),("converged",500)):
            opts=rows["E2_CE_transfer"]["parameters"]|dict(size=.0035,charge_solver=solver,max_iterations=limit)
            yield label+"_"+solver,opts,"A1_CE",6,4
    for label in ("E2_CE","E2_MS"):
        row=rows[label+"_transfer"]
        yield label+"_fp64",row["parameters"]|dict(charge_solver="krylov"),row["parent"],6,4


LADDER=(("fine260",260),("rise270",270),("rise280",280),("rise300",300),
        ("fall280",280),("fall270",270),("fall260",260))


def high_plan():
    coarse=read(BASE)["cases"]["signed260.0"]
    yield "HP260",coarse["parameters"],coarse["parent"],6,4
    front=read(FRONT)["cases"]["signed_front260.0"]["options"]
    params=coarse["parameters"]|front
    parent="HP260"
    for tag,pressure in LADDER:
        yield tag,params|dict(pressure=pressure,max_iterations=240 if tag=="fine260" else 360),parent,6,4
        parent=tag
    yield "HP260_1T",coarse["parameters"],coarse["parent"],1,4


def execute(folder,plan,isolated=False):
    for tag,options,parent,threads,stage in plan:
        a=run(folder,tag,options,parent,threads,profile=stage,isolated=isolated)
        if "error" in a or (not tag.startswith("equal_") and not a["converged"]):
            raise RuntimeError("Trial not certified: "+tag)


def explore(folder):
    parent="rise300"
    opts=read(folder/"rise300.json")["parameters"]
    for pr in (325,350,400):
        tag="explore"+str(pr)
        a=run(folder,tag,opts|dict(pressure=pr,max_iterations=300),parent,profile=4)
        if a["converged"]:parent=tag


def official(folder):
    """Fresh-process timing of both implementations on one host.

    Prepare the common pressure parent outside the timed trials. Each
    transfer includes its own timed 5 mm seed. Cold runs remain separate.
    """
    base=read(BASE)["cases"]
    from validation.phase4_baseline import isolation
    isolation()
    output=ROOT/"validation/phase4a_isolated.json"
    if output.exists():raise FileExistsError(output)
    split(folder,True)
    results={}
    for profile in (0,4):
        ids={}
        for name in ("A1_CE","A1_MS","E1_CE_1T","E1_CE_6T","E2_CE_cold",
                     "E2_CE_transfer","E2_MS_transfer","signed260.0"):
            row=base[name]
            seed=row["parent"]
            if name.endswith("_transfer"):seed=ids[seed]["tag"]
            ids[name]=a=run(folder,f"bench{profile}_"+name,row["parameters"],seed,
                            row["threads"],profile=profile,isolated=True)
            if not a["converged"]:raise ValueError("Rejected timed trial "+name)
            a["including_seed_s"]=a["seconds"]+(ids[row["parent"]]["seconds"] if name.endswith("_transfer") else 0.)
        if ids["E1_CE_1T"]["solution_id"]!=ids["E1_CE_6T"]["solution_id"]:raise ValueError("Thread drift")
        results[str(profile)]=ids
    write(output,dict(method="isolated, sequential, one run per condition",runs=results))
    print(output,digest(output.read_bytes()))


def summarize(folder):
    import numpy as np
    from extraordinaryfem import Result
    base=read(BASE)["cases"]
    def row(tag):
        return read(folder/(tag+".json"))
    def fields(tag):
        return Result.load(folder/(tag+".h5"))
    def pair(a,b):
        return dict(reference=a,candidate=b,**compare(fields(a),fields(b)))
    cases={}
    for tag,params,parent,threads,profile in (*standard_plan(),*high_plan()):
        r=row(tag)
        assert r["threads"]==threads and r["parameters"]==params
        assert r["parent"]==parent and (not parent or r["parent_id"]==row(parent)["solution_id"])
        # The pre-algorithm oracle predates the solver_stage counter.
        if "solver_stage" not in r["stats"]:
            assert profile==r["profile"]==0 and tag.startswith("oracle_")
            assert r["pyd_sha256"]==row("A1_MS")["pyd_sha256"]
        else:
            assert r["stats"]["solver_stage"]==(profile if params.get("h2_plus_model")=="explicit" else 0)
        b=fields(tag)
        assert r["solution_id"]==b.solution_id() and r["converged"]==b.convergence["converged"]
        cases[tag]=r
    for pr in (325,350,400):
        tag="explore"+str(pr)
        if (folder/(tag+".json")).is_file():cases[tag]=row(tag)
    split_rows={tag:row(tag) for tag in split_plan()}
    eq={k:r["solution_id"]==base[k]["solution_id"] for k,r in split_rows.items()}
    comparison={k:pair("oracle_"+k,"current_"+k) for k in ("reference","qssa","explicit")}
    for label,name in (("E1_6T","E1_CE_6T"),("E2_CE","E2_CE_transfer"),("E2_MS","E2_MS_transfer")):
        comparison[label]=pair("oracle_"+name,label)
    comparison["signed260"]=pair("signed260.0","HP260")
    precision={label:pair(label+"_krylov",label+"_mixed") for label in ("equal","converged")}
    for label in ("E2_CE","E2_MS"):precision[label]=pair(label+"_fp64",label)
    hyst={str(pr):pair("fine260" if pr==260 else "rise"+str(pr),"fall"+str(pr)) for pr in (260,270,280)}
    vertical={}
    from validation.phase2b_4c2 import cold_limit
    extras=[k for k,v in cases.items() if k.startswith("explore") and "error" not in v]
    for tag in ("HP260",*(k for k,_ in LADDER),*extras):
        b=fields(tag)
        ids=np.asarray(b.mesh.kernel.gas_nodes)
        vertical[tag]=dict(Te_min=float(min(b.nodes["Te"][ids])),phi_min=float(min(b.nodes["potential"][ids])),
                           min_wall_barrier=float(min(b.surface["drop"])),alpha_max=float(max(b.nodes["alpha"][ids])))
        if tag=="rise300" or tag in extras:
            try:vertical[tag]["cold_limit"]=cold_limit(b)
            except (RuntimeError,ValueError) as ex:
                if cases[tag]["converged"]:raise
                vertical[tag]["cold_limit_error"]=str(ex)
    ablation={}
    for initial,end in (("signed260.0","HP260"),("E2_CE_transfer","E2_CE")):
        labels=[initial if end=="HP260" else "oracle_"+initial,
                *(f"stage{stage}_"+initial for stage in (1,2,3)),end]
        ablation[initial]=[{k:r[k] for k in ("tag","seconds","peak_RSS_MiB","iterations","metrics","solution_id")}
            for r in map(row,labels)]
    mandatory=[r for tag,r in cases.items() if not tag.startswith(("equal_","explore"))]
    final=[r for r in mandatory if r["stats"].get("solver_stage",0)==4]
    checks=dict(split=all(eq.values()),replay=all(row("replay_"+k)["solution_id"]==base[k]["solution_id"]
            for k in ("A1_MS","signed260.0")),
        certification=all(r["converged"] and
        all(v=="passed" for v in r["status"].values()) for r in mandatory),
        reuse=all(r["metrics"]["charge_repeat_factors"]==0 for r in mandatory if r["stats"].get("solver_stage",0)>0),
        property_bits=all(a[1]["solution_id"]==a[2]["solution_id"] for a in ablation.values()),
        E1_threads=row("E1_1T")["solution_id"]==row("E1_6T")["solution_id"],
        pressure_threads=row("HP260")["solution_id"]==row("HP260_1T")["solution_id"],
        pressure_mesh=len({row(k)["mesh_hash"] for k,_ in LADDER})==1,
        pressure_path=all(r["major_L2"]<1.e-3 and r["deposition_relative"]<1.e-3 for r in hyst.values()),
        end_state=all(r["stats"]["linear_exact_at_exit"]==1 and r["stats"]["pseudo_inverse_dt"]==0
            and r["stats"]["ptc_charge_storage_s"]==0 and r["stats"].get("anderson_worst_ratio",0)<=1
            and r["stats"]["linear_defect"]<=r["stats"]["linear_target"] for r in final),
        budget=max(r["stats"]["c2_peak_bytes"] for r in mandatory)<=320*2**20,
        physical=all(r["major_L2"]<1.e-3 and r["deposition_relative"]<1.e-3 and
            abs(r["delta_cv_pp"])<=.1 for r in comparison.values()),
        ptc=all(row(k)["stats"]["ptc_charge_storage_peak_s"]>0. and row(k)["stats"]["ptc_steps"]>0
                for k,_ in LADDER),
        linear_gates=all(r["stats"]["linear_target"]==r["parameters"].get("r1_linear_tolerance",1.e-5)
                         and r["stats"]["strict_linear_steps"]>0 for r in final),
        mixed_converged_1e10=all(v["physical_L2"]<=1.e-10 and v["surface_physical_L2"]<=1.e-10
                                  for k,v in precision.items() if k!="equal"),
        fixed_iterations=precision["equal"]["same_iterations"] and precision["equal"]["same_initial"],
        mixed=all(v["same_initial"] and v["major_L2"]<=1.e-10 for v in precision.values()))
    data=dict(checks=checks,stage0_sha256=digest(BASE.read_bytes()),step0=split_rows,split_match=eq,
        protocol="Concurrent timing is indicative only. Controlled ablations use identical saved parents. "
                 "Stages 0=split, 1=GCR, 2=properties+stencils, 3=Schur+forcing, 4=guarded Anderson+PTC. "
                 "Synthetic collision data, not an experimental validation. Fixed iteration fields are unaccepted.",
        gates="Relative to reference: major densities/Te/Tg/phi and deposition <1e-3, CV within 0.1 pp. "
              "Report 1e-10 precision separately; diagnostic residuals are retained, with absolute differences.",
        precision_1e10={k:dict(all_fields=v["all_L2"]<=1.e-10,major=v["major_L2"]<=1.e-10,
                            physical=v["physical_L2"]<=1.e-10,surface=v["surface_physical_L2"]<=1.e-10)
                        for k,v in precision.items()},
        official_command=r".\.runtime\Scripts\python.exe validation/phase4a_validate.py --isolated-bench",
        linear_scope="Explicit H2+ R1. Binary and QSSA remain on the legacy trajectory.",
        front_counter_scope="front_reset_steps is the legacy count of steps with at least one state flip. "
                            "anderson_resets tracks actual history clears in stage 4.",
        data_fidelity="synthetic",L2="blocked_missing_dataset",L3="blocked_missing_dataset",
        dt_scope="Pressure sweeps all start from certified parents. Timings exclude loading a parent and HDF5 writes.",
        preliminary_rejected=sorted(k for k,v in cases.items() if not v["converged"]),
        ablation=ablation,physics=comparison,mixed_vs_fp64=precision,
        hysteresis=hyst,pressure=vertical,cases=cases,
        max_errors={k:max(abs(r["stats"][k]) for r in mandatory) for k in ("mass_error","element_error",
            "element_local_error","electron_residual","charge_error","energy_local_residual",
            "combined_energy_error","c2_peak_bytes")})
    # Retain the rejected diagonal-only prototype when reporting the initial campaign.
    if (folder/"p3_signed260.0.json").exists():
        data["development"]=dict(diagonal_only=row("p3_signed260.0"),
            E2_diagonal_only="Stopped before completion after a fallback on every signed260 solve.")
    result=Path(__file__).with_name("phase4a_results.json")
    write(result,data)
    print(checks,digest(result.read_bytes()))
    if not all(checks.values()):raise SystemExit(1)


def main():
    if sys.argv[1:2]==["worker"]:return worker(Path(sys.argv[2]),*json.loads(sys.argv[3]))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-bench",action="store_true")
    parser.add_argument("--group",choices=("all","split","standard","high","explore","summarize"),default="all")
    args=parser.parse_args()
    if args.isolated_bench or args.group in ("split","standard"):
        require_historical_inputs(Path(__file__).name,[BASE])
    elif args.group in ("all","high","summarize"):
        require_historical_inputs(Path(__file__).name,[BASE,FRONT])
    if args.isolated_bench:return official(ROOT/"runs/phase4a_isolated")
    folder=ROOT/"runs/4a"
    if args.group in ("all","split"):split(folder)
    if args.group in ("all","high"):execute(folder,high_plan())
    if args.group in ("all","standard"):execute(folder,standard_plan())
    if args.group in ("all","explore"):explore(folder)
    if args.group in ("all","summarize"):summarize(folder)


if __name__=="__main__":main()
