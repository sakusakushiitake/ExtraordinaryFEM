"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

C3c certification and sensitivity experiments.

Run with the runtime Python. --diagnostics DIR and --profiles DIR allow
separating sweeps from serial cold timings. Only temporary fields in DIR
are used for the two independent 500 W branch transfers.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from extraordinaryfem import Project,Model,Result
from extraordinaryfem import oxygen as o
from extraordinaryfem.refinement import mesh_error,FLUX_ABS

OUT=Path(__file__).with_name("phase2b_3c_results.json")
SIZES={"E0":.006,"E1":.0026,"E2":.00155,"large":.00130}
PROFILE_FIELDS=("ne","Te","potential","Tg","O_minus","O_plus","O2_plus","Ar_plus","O")
SOURCES={"IAA":o.IAA,"product_model":o.SR_SOURCE,
         "IAA_energy_assignment":"https://master.lxcat.net/notes/index.php?download=iaa2#page=12",
         "IAA_continuum":"https://archive.iaa.csic.es/sites/default/files/thesis/tesis_iaa_schmalzried_anthony.pdf#page=134"}
MEASURES=("O_avg","O_plus_fraction","alpha_inventory","R_att_s","R_det_s","R_mutual_s")
WALLS=("wafer","side","window","inlet","exit")


class SerialSubstitution(Model):
    """Control experiment: same physical configuration and block factors."""
    def native(self):
        return super().native()|dict(plan_solve=0.)


def save(file,d):
    path=Path(file)
    if ROOT/"validation" in path.resolve().parents and path.resolve()!=OUT.resolve():
        raise ValueError("Refuse overwrite of existing validation data")
    path.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


def audit():
    lines=gzip.open(ROOT/"extraordinaryfem/data/iaa-2023.txt.gz","rt",encoding="utf8").read().splitlines()
    headers=[i for i,t in enumerate(lines) if t.strip() in ("O2 -> O2*(SR)","O2 -> O2*(HC)","O2 -> O2*(LB)")]
    assert len(headers)==4
    rows={}
    for i,j in enumerate(headers,44):
        end=next(k for k in range(j+9,len(lines)) if lines[k].startswith("---"))
        key=f"O2/{i}"
        rows[key]=dict(header=lines[j-1:j+7],threshold_eV=float(lines[j+1]),
            first_row=lines[j+9],last_row=lines[end-1],source_yield=None,
            sensitivity_products=o.SR_PRODUCTS.get(key),sensitivity_yield=1. if key in o.SR_PRODUCTS else None)
    return dict(sources=SOURCES,digest=o.DIGEST,channels=rows,interpretation=[
        "44 and 45 partition SR excitation for a discretized energy loss spectrum. The IAA note describes 8.6 eV as centroid, with a separate 6.12 eV onset. Neither is a product yield. Bulk tabulation starts at 10 eV despite header 8.60 and param Eth=6.12.",
        "Use the cited electron-impact 6.12/8.4 eV product model as a unit-yield sensitivity bound only. No extra electron loss or change to default 43.",
        "HC param eta_pd=0.9643 alone does not establish state-resolved product yields. LB has no product mapping. Both remain excitation only."])


def run(label,mesh="E0",initial=None,split=True,**kw):
    project=Project.from_template("icp_ar_o2").set_parameters(size=SIZES[mesh],**kw)
    if not split:project=Project(SerialSubstitution.model_validate(project.model.model_dump()))
    t=time.perf_counter()
    r=project.solve(initial=initial)
    elapsed=time.perf_counter()-t
    peak=psutil.Process().memory_info().peak_wset/2**20
    p=r.model.parameters
    s=r.stats
    checks=o.certification(s,r.nodes,p.gas_heat)
    checks["converged"]=r.convergence["converged"]
    pos=sum(s[k+"_avg"] for k in ("Ar_plus","O2_plus","O_plus"))
    metrics={k:s[k] for k in MEASURES if k!="O_plus_fraction"}
    metrics["O_plus_fraction"]=s["O_plus_avg"]/pos
    meta={k:r.metadata[k] for k in ("requested_initial","effective_initial","parent_discarded",
            "effective_initial_hash","branch_independent","moment_witness_worst","continuation_stages")}
    sample=dict(label=label,mesh=mesh,mesh_hash=r.mesh.digest,solution_id=r.solution_id(),
        nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),temperature=p.gas_temperature,
        x=p.gas["O2"],power=p.microwave_power,sr=p.sr_dissociation,plan_requested=split,
        threads=int(os.environ["OMP_NUM_THREADS"]),seconds=elapsed,peak_rss_MiB=peak,
        chemistry=r.metadata["chemistry_digest"],metadata=meta,stats=s,wafer=r.wafer.summary(0.),
        warnings=r.warnings,checks=checks,passed=all(checks.values()),metrics=metrics)
    print(label,sample["nodes"],sample["passed"],"iterations",s["iterations"],f"{elapsed:.3f}s {peak:.1f} MiB",
          "alpha",round(s["alpha_inventory"],6),meta["effective_initial"],[k for k,v in checks.items() if not v],flush=True)
    return sample,r


def diagnostics(directory):
    data=dict(paths={},sensitivity=[],audit=audit())
    dest=directory/"diagnostics.json"
    for name,steps in (("up",(100,250,500)),("down",(1000,750,500))):
        initial=None
        rows=data["paths"][name]=[]
        for w in steps:
            sample,initial=run(f"{name}/{w}",initial=initial,microwave_power=w)
            rows.append(sample)
            save(dest,data)
            if not sample["passed"]:break
        if sample["passed"] and w==500:
            initial.save(directory/(name+".h5"))
    for x in (.1,.9):
        for w in (500,1000):
            group=[]
            for sr in ("off","O2/44","O2/45"):
                sample,_=run(f"SR/{x}/{w}/{sr}",microwave_power=w,sr_dissociation=sr,**{"gas.O2":x})
                group.append(sample)
                if group[0]["passed"] and sample["passed"]:
                    sample["change_vs_off"]={k:v/group[0]["metrics"][k]-1 for k,v in sample["metrics"].items()}
            data["sensitivity"].extend(group)
            save(dest,data)
    return data


def transfer(directory):
    data={}
    for mesh in ("E1","E2"):
        results={}
        rows=data[mesh]={}
        for direction in ("up","down"):
            parent=Result.load(directory/(direction+".h5"))
            assert parent.convergence["converged"]
            try:
                sample,r=run(mesh+"/"+direction,mesh=mesh,initial=parent)
                rows[direction]=sample
                results[direction]=r
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                rows[direction]=dict(passed=False,error=str(exc))
                print("transfer failed",mesh,direction,exc,flush=True)
            save(directory/"transfer.json",data)
        valid=all(rows[d]["passed"] for d in ("up","down"))
        independent=valid and all(rows[d]["metadata"]["branch_independent"] for d in ("up","down")) and (
            rows["up"]["metadata"]["effective_initial_hash"]!=rows["down"]["metadata"]["effective_initial_hash"])
        rows["independent"]=independent
        if valid:
            a,b=results["up"],results["down"]
            assert a.mesh.digest==b.mesh.digest
            ids=b.mesh.kernel.gas_nodes
            weights=np.asarray(b.mesh.kernel.volumes)
            diffs={}
            for name in PROFILE_FIELDS:
                x,y=a.nodes[name][ids],b.nodes[name][ids]
                diffs[name]=float(np.sqrt(weights@(x-y)**2/(weights@y**2)))
            rows["relative_L2"]=diffs
            keys=("ne_avg","alpha_inventory","alpha_s_max","alpha_0","O_avg")
            rows["relative_peak_normalized"]={k:abs(a.stats[k]-b.stats[k])/max(abs(a.stats[k]),abs(b.stats[k]),1.e-30)
                                             for k in keys}
            rows["different_at_3pct"]=max(rows["relative_peak_normalized"].values())>.03 if independent else None
        save(directory/"transfer.json",data)
    return data

def child(directory,key,mesh,plan):
    row,r=run(key,mesh,split=plan)
    path=Path(directory)
    save(path/"sample.json",row)


def profile(mesh,threads,plan=True):
    label=f"{mesh}/{threads}T/"+("split" if plan else "serial")
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",
             PYTHONUTF8="1",PYTHONHASHSEED=str(47+threads))
    with TemporaryDirectory() as directory:
        cmd=[sys.executable,str(Path(__file__).resolve()),"--child",directory,label,mesh,str(int(plan))]
        result=subprocess.run(cmd,env=env,check=True)
        sample=json.loads((Path(directory)/"sample.json").read_text(encoding="utf8"))
        sample["exit_code"]=result.returncode
        return sample


def flux_comparison(a,b):
    changes={}
    for k,x in a["wafer"].items():
        y=b["wafer"][k]
        delta=abs(x["mean"]-y["mean"])
        changes[k]=dict(E1=x["mean"],E2=y["mean"],absolute_difference=delta,
            relative_difference=delta/abs(y["mean"]) if y["mean"] else None,
            bound=FLUX_ABS+.03*abs(y["mean"]),underflow=[x["underflow"],y["underflow"]],
            passed=refinement_pass(x["mean"],y["mean"]))
    return changes


def refinement_pass(coarse,fine):
    return mesh_error(coarse,fine,.03,FLUX_ABS)<=.03


def profiles(directory):
    data=json.loads((directory/"diagnostics.json").read_text(encoding="utf8"))
    data.update(transfers=json.loads((directory/"transfer.json").read_text(encoding="utf8")),
        baseline="67caa46",protocol="Independent cold processes for profiles. Diagnostic runs may overlap tests and have cumulative process RSS.",
        profile_units="SI, s, MiB; C2 byte counters are budget estimates. O+ share is relative to total positive ion inventory.",
        validation=dict(strict=o.STRICT_LIMITS,inclusive=o.CACHE_LIMITS|dict(worst_power_error=.01),
                        major_share=o.MAJOR_SHARE,rate_floor_m3_s=o.RATE_FLOOR,
                        flux_absolute_m2s=FLUX_ABS,flux_relative=.03))
    data["audit"]=audit()
    data["mesh_step_diagnostics"]=[json.loads(file.read_text(encoding="utf8"))
                                   for file in sorted(directory.glob("*.json"))
                                   if file.stem.startswith(("step0.","noaa0."))]
    # Keep the direct comparison and the parent-preserving recovery
    # separately. A failed trial never acquires a passing certificate.
    if not data["transfers"]["E1"]["up"]["passed"]:
        f=directory/"back.json"
        back=json.loads(f.read_text(encoding="utf8")) if f.exists() else back_transfer(directory)
        data["via_E2"]=back
        if len(back)==2 and back[-1]["passed"]:
            down=data["transfers"]["E1"]["down"]
            if down["passed"]:
                assert down["mesh_hash"]==back[-1]["mesh_hash"]
                assert back[0]["metadata"]["requested_initial"]["parent_solution_id"]==data["paths"]["up"][-1]["solution_id"]
                assert back[-1]["metadata"]["requested_initial"]["parent_solution_id"]==back[0]["solution_id"]
                data["via_E2_independent"]=all(r["metadata"]["branch_independent"] for r in [*back,down])
                data["via_E2_relative_E1"]={k:abs(back[-1]["stats"][k]-v)/max(abs(v),1.e-30)
                    for k,v in down["stats"].items() if k in ("alpha_inventory","alpha_0","alpha_s_max","O_avg","ne_avg")
                    or k.endswith(("_alpha_s","_bohm_m_s"))}
    cold=data["profiles"]={}
    for name,mesh,nt,plan in (("E1_1","E1",1,True),("E1_6","E1",6,True),
                              ("E1_6_serial","E1",6,False),("E2_6","E2",6,True),
                              ("large_6","large",6,True)):
        cold[name]=profile(mesh,nt,plan)
        save(OUT,data)
    a,b,c=cold["E1_1"],cold["E1_6"],cold["E1_6_serial"]
    speed=data["speedup"]={}
    for label,x,y in (("1T_to_6T",a,b),("split_on_vs_off_6T",c,b)):
        speed[label]=dict(total=x["seconds"]/y["seconds"],
                         **{k:x["stats"][k]/v for k,v in y["stats"].items()
                            if k.startswith("seconds_") and v and k in x["stats"]})
    data["bit_identical_E1"]=a["solution_id"]==b["solution_id"]
    data["same_fields_with_plan_disabled"]=b["solution_id"]==c["solution_id"]
    data["above_32768"]=cold["large_6"]["gas_nodes"]>32768
    data["wafer_mesh"]=flux_comparison(b,cold["E2_6"])
    raw=[*data["sensitivity"],*cold.values(),*(r for path in data["paths"].values() for r in path)]
    data["operating_points_passed"]=all(r["passed"] for r in raw)
    data["transfer_certificates"]={}
    for level,m in data["transfers"].items():
        for direction in ("up","down"):
            direct=m[direction]
            raw.append(direct)
            origin=data["paths"][direction][-1]["solution_id"]
            valid={origin}
            certificate=None
            for trial in [direct,*data.get("via_E2",[])]:
                if not trial["passed"]:continue
                meta=trial["metadata"]
                if not meta["branch_independent"] or meta["requested_initial"]["parent_solution_id"] not in valid:continue
                valid.add(trial["solution_id"])
                if trial["mesh"]==level and trial["mesh_hash"]==cold[level+"_6"]["mesh_hash"]:
                    certificate=trial["label"]
                    break
            data["transfer_certificates"][level+"/"+direction]=certificate
    passed=[r for r in raw if r["passed"]]
    data.update(samples=len(raw),passes=len(passed),
                failed=[r.get("label",r.get("error")) for r in raw if not r["passed"]],
                maximum_errors={k:max(abs(v["stats"][k]) for v in passed)
                                for k in (*o.STRICT_LIMITS,*o.CACHE_LIMITS,"worst_power_error")})
    data["all_targets_certified"]=data["operating_points_passed"] and all(data["transfer_certificates"].values())
    save(OUT,data)
    print("Numerical",len(passed),"/",len(raw),"1T/6T",data["bit_identical_E1"],
          "large",data["above_32768"],"SHA256",hashlib.sha256(OUT.read_bytes()).hexdigest())
    if not data["all_targets_certified"] or not data["bit_identical_E1"] or not data["above_32768"]:raise SystemExit(1)


def mesh_steps(directory):
    """Optional smaller-step diagnostic. No substitution for failed paths."""
    parent=Result.load(directory/"up.h5")
    for h in (.005,.004,.0033,.0026):
        SIZES["step"]=h
        item,r=run(f"mesh_{h}","step",initial=parent,max_iterations=95)
        save(directory/f"step{h}.json",item)
        if not item["passed"]:
            retry,_=run(f"mesh_noaa_{h}","step",initial=parent,max_iterations=220,anderson=0)
            save(directory/f"noaa{h}.json",retry)
            break
        parent=r


def back_transfer(directory):
    """Independent check on E1 if a direct projection stalls: use the
    same E0 parent, prolong to E2 first, then restrict the certified field.
    Do not replace the failed direct experiment or discard the parent.
    """
    parent=Result.load(directory/"up.h5")
    rows=[]
    for mesh in ("E2","E1"):
        item,parent=run("via_E2/"+mesh,mesh,initial=parent)
        rows.append(item)
        if not item["passed"] or not item["metadata"]["branch_independent"]:break
    save(directory/"back.json",rows)
    return rows


if __name__=="__main__":
    if sys.argv[1:2]==["--child"]:
        child(*sys.argv[2:5],bool(int(sys.argv[5])))
    elif os.environ.get("OMP_NUM_THREADS")!="6" or os.environ.get("OPENBLAS_NUM_THREADS")!="1":
        subprocess.run([sys.executable,*sys.argv],check=True,
                       env=dict(os.environ,OMP_NUM_THREADS="6",OPENBLAS_NUM_THREADS="1"))
    elif len(sys.argv)==3:
        dest=Path(sys.argv[2])
        dest.mkdir(exist_ok=True,parents=True)
        {"--diagnostics":diagnostics,"--transfer":transfer,"--profiles":profiles,"--back":back_transfer,"--steps":mesh_steps}[sys.argv[1]](dest)
    else:
        with TemporaryDirectory() as tmp:
            diagnostics(Path(tmp))
            transfer(Path(tmp))
            mesh_steps(Path(tmp))
            profiles(Path(tmp))
