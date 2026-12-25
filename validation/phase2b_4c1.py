"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Numerical verification of H2+ transport; no licensed curves in this suite."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import psutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extraordinaryfem import Project,Result,_core,silane as si,silane_physics as phys
from validation.helpers import SIZES,L2,all_fields
from validation.phase2b_4b2 import write

OUT=Path(__file__).with_name("phase2b_4c1_results.json")
CASES={"A1_P50":(.9,50.),"A1_P500":(.9,500.),"A1_X10":(.1,50.),
       "A1_X01":(.01,50.),"A2_X30":(.3,50.)}
SIZES=SIZES|{"comparison":.005}


def digest(data):return hashlib.sha256(data).hexdigest()


def setup(case,model="explicit",grid="comparison",factor=1.,solver="mixed",strict=False,controlled=False,transfer=False):
    x,power=CASES[case]
    return Project.from_template("icp_sih4_ar").set_parameters(size=SIZES[grid],max_iterations=240 if strict else 900,
        anderson=2 if transfer else 3 if controlled else 6,
        tolerance=1.e-10 if strict else 1.e-8 if controlled or transfer else 4.e-7,
        r1_linear_tolerance=1.e-8 if strict else 1.e-7 if controlled or transfer else 1.e-5,
        chemistry_profile="r1_physical",h2_plus_model=model,h2_plus_rate_scale=factor,
        charge_solver=solver,microwave_power=power,deposition_wall="wafer_only" if case.startswith("A2") else
        "wafer_and_chamber",**{"gas.SiH4":x})


def identity(p):
    return dict(git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        core_pyd_sha256=digest(Path(_core.__file__).read_bytes()),model_hash=digest(p.model.model_dump_json().encode()),
        threads=_core.rate_threads(),audit_version=phys.AUDIT_VERSION)


def snapshot(r):
    m=r.metadata;f=r.surface;s=r.stats
    w=f["patch"]==2
    def mean(key):return float(np.average(f[key][w],weights=f["area"][w]))
    ids=r.mesh.kernel.gas_nodes;vol=np.array(r.mesh.kernel.volumes)
    def avg(key):return float(vol@r.nodes[key][ids]/vol.sum())
    key="H2_plus" if "H2_plus" in r.nodes else "H2_plus_qssa"
    return dict(solution_id=r.solution_id(),nodes=len(r.mesh.points),gas_nodes=len(ids),assessment=r.assessment,
        checks=si.audit(r)["checks"],converged=(r.assessment["converged"] and r.metadata["r1_audit"]["passed"]),warnings=r.warnings,
        collision_manifest_sha256=m["collision_manifest_sha256"],initial_hash=m["effective_initial_hash"],
        statistics=s,observables=dict(deposition_A_min=s["deposition_A_min"],cv=s.get("deposition_cv"),
            ne=avg("ne"),Te=avg("Te"),H2_plus=avg(key),H3_plus=avg("H3_plus"),SiH3_plus=avg("SiH3_plus"),
            sheath_drop=mean("drop"),ion_flux=mean("ion_flux")),
        H2=m["r1_audit"]["h2_plus_qssa"],ledger=m["ledger"],energy=m["formation_audit"],
        witness=m["witness_comparisons"],stages=m["continuation_stages"])


def worker(folder,tag,opts):
    seed=opts.pop("seed",None)
    project=setup(**opts)
    d=identity(project)|dict(options=opts,tag=tag,seed=seed,converged=False)
    initial=Result.load(folder/(seed+".h5")) if seed else None
    t=time.perf_counter()
    try:
        result=project.solve(initial=initial)
        d.update(seconds=time.perf_counter()-t,peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
        d.update(snapshot(result))
        loaded=Result.load(result.save(folder/(tag+".h5")))
        d["archive_match"]=(result.solution_id()==loaded.solution_id() and
                           (result.assessment["converged"] and result.metadata["r1_audit"]["passed"])==(loaded.assessment["converged"] and loaded.metadata["r1_audit"]["passed"]))
    except Exception as exc:
        d.update(error=repr(exc),traceback=traceback.format_exc())
    d.setdefault("seconds",time.perf_counter()-t)
    d.setdefault("peak_MiB",psutil.Process().memory_info().peak_wset/2**20)
    print(tag,d["converged"],round(d["seconds"],3),round(d["peak_MiB"],1),
          d.get("statistics",{}).get("iterations"),d.get("observables",{}).get("deposition_A_min"),
          d.get("error",""),flush=True)
    write(folder/(tag+".json"),d)


def sample(folder,tag,case,threads=6,**opts):
    cmd=[sys.executable,str(Path(__file__).resolve()),"worker",str(folder),tag,json.dumps(dict(opts,case=case))]
    subprocess.run(cmd,check=True,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS=str(threads),
                    OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(threads)))
    return json.loads((folder/(tag+".json")).read_text(encoding="utf8"))


def fixture(registry,home,mode):
    """No measured silane data. The hybrid test exercises declared surrogates."""
    import re
    from datetime import date
    from extraordinaryfem.collision_data import CollisionDataset
    manifest,raw=si.synthetic_dataset(True,qssa=True)
    parts=re.split(rb"(?m)(?=^(?:ELASTIC|EXCITATION|IONIZATION|ATTACHMENT)\r?$)",raw)[1:]
    selected=[];body=[]
    for c,part in zip(manifest.channels,parts,strict=True):
        if mode=="hybrid" and c.target not in ("H2","SiH4"):continue
        if mode=="missing" and c.target=="H2" and c.kind=="IONIZATION":continue
        if mode=="short" and c.id=="H2/0":
            lines=part.splitlines()
            start=lines.index(b"-----")+1
            part=b"\n".join(lines[:start+3]+[b"-----",b""])
        selected.append(c)
        body.append(part)
    raw=b"".join(body)
    file=home/(mode+"_private.txt")
    file.write_bytes(raw)
    item=CollisionDataset.model_validate(manifest.model_dump()|dict(origin="user_local",dataset_id="fixture_"+mode,
        source="https://example.invalid/synthetic-ci",channels=selected,sha256=digest(raw)))
    donors={k:"H2" if k in ("Ar_meta","H") else "SiH4"
            for k in si.NEUTRALS if k not in ("Ar","SiH4","H2")} if mode=="hybrid" else {}
    return registry.register(item,file,retrieved=date.today().isoformat(),classes={c.id:"theoretical" for c in selected},
                             proxies=donors,bundled_ar=True,synthetic=True)


def outside():
    return Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")


def registry_run(folder,home):
    from extraordinaryfem import studies,refinement
    from extraordinaryfem.collision_registry import CollisionRegistry
    import h5py
    store=CollisionRegistry()
    results={}
    try:fixture(store,home,"missing")
    except ValueError as err:
        if "H2/ionization" not in str(err):raise
        results["missing"]=dict(rejected=True,reason=str(err))
    else:raise AssertionError("Unassigned ionization")
    short=fixture(store,home,"short")
    denied=setup("A1_P50").set_parameters(size=.009).with_registered_collisions(short)
    pre=store.preflight(short,denied.model)
    assert not pre.passed and max(v.get("outside_probability",0.) for v in pre.samples)>pre.outside_limit
    try:denied.solve()
    except ValueError as exc:
        if "preflight failed" not in str(exc):raise
        results["short"]=dict(rejected=True,report=pre.public())
    else:raise AssertionError("Insufficient energy coverage accepted")
    for mode in ("full","hybrid"):
        pin=fixture(store,home,mode)
        p=setup("A1_P50").set_parameters(size=.009).with_registered_collisions(pin)
        report=store.preflight(pin,p.model)
        if not report.passed:raise ValueError(report.issues)
        project_file=folder/(mode+"_model.json")
        p.save(project_file)
        restored=Project.load(project_file)
        samples=[]
        def archive(index,r):
            path=r.save(folder/(mode+"_"+str(len(samples))+".h5"))
            loaded=Result.load(path)
            assert loaded.solution_id()==r.solution_id() and (loaded.assessment["converged"] and loaded.metadata["r1_audit"]["passed"])
            meta=r.metadata
            assert meta["collision_preflight"]["pin"]==report.public()["pin"]
            assert not r.assessment["provenance"]["experimentally_validated"]
            with h5py.File(path) as f:
                keys=[]
                f.visit(keys.append)
                assert not any(v in "/".join(keys) for v in ("cross_section","sigma","collision_table"))
            for raw in (path.read_bytes(),project_file.read_bytes(),json.dumps(r.summary()).encode()):
                assert str(home).encode() not in raw and home.name.encode() not in raw
                assert b"_private.txt" not in raw and b"PARAM.: Eth=" not in raw
            samples.append(identity(Project(r.model))|dict(id=r.solution_id(),assessment=r.assessment,
                raw=meta["collision_manifest_sha256"],normalized=meta["collision_normalized_sha256"],
                peak_C2_bytes=r.stats["c2_peak_bytes"],seconds=meta["total_seconds"],iterations=r.stats["iterations"],
                deposition_A_min=r.stats["deposition_A_min"],h2=r.stats["H2_plus_avg"]))
        first=restored.solve()
        archive(0,first)
        sweep=studies.execute(studies.Sweep(model=restored.model,continuation=True,
                   axes={"microwave_power":[50.,55.]}),store=archive)
        levels=refinement.solve(refinement.Refinement(model=restored.model,levels=2,strategy="global",ratio=1.2,
                                 metrics=["stats.ne_avg","stats.deposition_A_min"]),store=archive)
        hist=levels.metadata["refinement"]
        assert len(samples)==5 and all(row["collision_pin"]==report.public()["pin"]
                    for row in [*sweep["cases"],*hist["history"]])
        assert first.metadata["data_fidelity"]==("synthetic" if mode=="full" else "hybrid_unvalidated")
        results[mode]=dict(pin=pin.parameters(),coverage=report.coverage,preflight=report.public(),
            samples=samples,study_cases=len(sweep["cases"]),refinement=hist,no_export=True,
            fidelity=first.metadata["data_fidelity"],electron=first.metadata["electron_collision_fidelity"])
        print(mode,results[mode]["fidelity"],len(samples),hist["stop"],flush=True)
    return results


def registry(folder):
    prev=os.environ.get("EFEM_COLLISION_REGISTRY")
    try:
        with tempfile.TemporaryDirectory(dir=outside()) as tmp:
            home=Path(tmp)
            os.environ["EFEM_COLLISION_REGISTRY"]=str(home/"registry")
            data=registry_run(folder,home)
    finally:
        if prev is None:os.environ.pop("EFEM_COLLISION_REGISTRY",None)
        else:os.environ["EFEM_COLLISION_REGISTRY"]=prev
    for mode in ("full","hybrid"):
        r=Result.load(folder/(mode+"_0.h5"))
        assert (r.assessment["converged"] and r.metadata["r1_audit"]["passed"])
        data[mode]["offline_archive"]=True
    write(folder/"registry.json",data)


def compare_fields(folder,left,right):
    a,b=(Result.load(folder/(tag+".h5")) for tag in (left,right))
    errors=all_fields(a,b)
    residuals={k:v for k,v in errors.items() if "residual" in k}
    absolute={k:float(np.max(abs(a.nodes[k]-b.nodes[k]))) for k in residuals}
    physical={k:v for k,v in errors.items() if k not in residuals}
    return dict(reference=left,candidate=right,both_certified=(a.assessment["converged"] and a.metadata["r1_audit"]["passed"]) and (b.assessment["converged"] and b.metadata["r1_audit"]["passed"]),
        field_L2=errors,diagnostic_absolute_max=absolute,max_all=max(errors.values()),
        max_physical=max(physical.values()),worst_physical=max(physical,key=physical.get),
        max_charged=max(physical[k] for k in ("ne","Te","Tg","potential","H2_plus","H3_plus","SiH3_plus")),
        relative_deposition=abs(a.stats["deposition_A_min"]/b.stats["deposition_A_min"]-1),
        physical_pass=max(physical.values())<=1.e-10,all_pass=max(errors.values())<=1.e-10)


def archive(folder,tag):
    a=json.loads((folder/(tag+".json")).read_text(encoding="utf8"))
    if a.get("error"):return a
    r=Result.load(folder/(tag+".h5"))
    assert a["solution_id"]==r.solution_id() and a["converged"]==(r.assessment["converged"] and r.metadata["r1_audit"]["passed"])
    # New energy partition view is derived from the actual saved extents.
    # It never contributes a second kinetic or chemical power term.
    if "H2_plus" in r.nodes:
        a["six_by_nine_mobility_pairs"]=len(r.metadata["r1_audit"]["ion_mobility_pairs"])
        energy=a["energy"]
        reactions=energy["reactions"]
        a["wall_and_gas_release"]=dict(incident_kinetic_W=r.stats["H2_plus_wall_kinetic_W"],
            chemical_release_W={k:-reactions[k]["chemical_W"] for k in
                ("wall_H2_plus","mutual_H2_plus","H2_transfer_H2","H2_transfer_SiH4")},
            assigned_heat_W=None)
    a["checks"]=si.audit(r)["checks"]
    return a


def estimate_limit(folder,name,rows):
    out=[]
    for scale in (1,10,100):
        q=name+"_qssa"+("" if scale==1 else "_x"+str(scale))
        e=name+("_explicit" if scale==1 else "_x"+str(scale))
        a,b=(Result.load(folder/(key+".h5")) for key in (q,e))
        assert a.mesh.digest==b.mesh.digest and rows[q]["collision_manifest_sha256"]==rows[e]["collision_manifest_sha256"]
        ids=a.mesh.kernel.gas_nodes;v=np.array(a.mesh.kernel.volumes)
        errors={k:L2(a.nodes["H2_plus_qssa" if k=="H2_plus" else k][ids],b.nodes[k][ids],v)
            for k in ("ne","Te","H2_plus","H3_plus","SiH3_plus")}
        errors["deposition_A_min"]=abs(b.stats["deposition_A_min"]/a.stats["deposition_A_min"]-1)
        out.append(dict(multiplier=scale,qssa=q,explicit=e,relative_errors=errors))
    trends={k:bool(np.all(np.diff([v["relative_errors"][k] for v in out])<0)) for k in out[0]["relative_errors"]}
    return dict(stages=out,monotonic=trends)


def archive_mobility(folder):
    sample=Result.load(folder/"A1_P50_explicit.h5")
    return sample.metadata["r1_audit"]["ion_mobility_pairs"]


def summarize(folder):
    names=[]
    for name in CASES:
        names.extend((name+"_qssa",name+"_explicit"))
    points=("A1_P50","A1_X10")
    for name in points:
        for k in (10,100):names.extend((name+"_x"+str(k),name+"_qssa_x"+str(k)))
        for mesh in ("E1","E2"):
            names.extend(mesh+"_"+name+"_"+suffix for suffix in ("mixed_6","mixed_1","krylov_6"))
    rows={tag:archive(folder,tag) for tag in names}
    extra={};precision={};grids={};experimental={};pairs={}
    for name in CASES:
        q=rows[name+"_qssa"];e=rows[name+"_explicit"]
        assert q["collision_manifest_sha256"]==e["collision_manifest_sha256"]
        pairs[name]=dict(qssa=q["observables"],explicit=e["observables"],
            relative_change={k:b/q["observables"][k]-1 if q["observables"][k] else None for k,b in e["observables"].items()})
    for name in points:
        a,b=(rows[mesh+"_"+name+"_mixed_6"]["observables"] for mesh in ("E1","E2"))
        grids[name]=dict(E1=a,E2=b,relative_change={k:a[k]/v-1 for k,v in b.items() if v},CV_change_pp=100*(b["cv"]-a["cv"]))
        for mesh in ("E1","E2"):
            tag=mesh+"_"+name
            mix=tag+"_mixed_6";fp=tag+"_krylov_6"
            val=precision[tag]=compare_fields(folder,fp,mix)
            val["bitwise_threads"]=rows[mix]["solution_id"]==rows[tag+"_mixed_1"]["solution_id"]
            for suffix in ("_tight","_control","_transfer","_cold2"):
                if not (folder/(mix+suffix+".json")).exists():continue
                for key in (mix,fp):extra[key+suffix]=archive(folder,key+suffix)
                if all("error" not in extra[key+suffix] for key in (mix,fp)):
                    experimental[tag+suffix]=compare_fields(folder,fp+suffix,mix+suffix)
            if mesh=="E1" and (folder/("refine_"+name+".h5")).exists():
                key="refine_"+name
                extra[key]=archive(folder,key)
                experimental[key]=compare_fields(folder,fp,key)
    limits={name:estimate_limit(folder,name,rows) for name in points}
    legacy={}
    for f in folder.glob("base_*.h5"):
        updated=f.with_name(f.name.replace("base_","reg_",1))
        before,after=Result.load(f),Result.load(updated)
        legacy[f.stem]=dict(before=before.solution_id(),after=after.solution_id(),
            fields_identical=before.solution_id()==after.solution_id(),converged=(after.assessment["converged"] and after.metadata["r1_audit"]["passed"]))
    registry_data=json.loads((folder/"registry.json").read_text())
    explicit=[a for a in rows.values() if a["options"].get("model","explicit")=="explicit"]
    health=dict(trials=len(rows),certified=sum(v["converged"] for v in rows.values()),explicit=len(explicit),
          maximum_C2_bytes=max(v["statistics"]["c2_peak_bytes"] for v in rows.values()),
          H2_relative_balance_max=max(a["H2"]["relative_balance"] for a in explicit),
          experimentally_validated=sum(v["assessment"]["provenance"]["experimentally_validated"] for v in rows.values()),
          higher_silane_warning=sum("higher_silane_outflow" in v["warnings"] for v in rows.values()),
          thermochemistry_complete=sum(v["energy"]["thermochemistry_complete"] for v in rows.values()),
          coupled_fallbacks=sum(a["statistics"].get("coupled_fallbacks",0) for a in explicit))
    accurate={}
    for tag in precision:
        key=tag+"_cold2"
        if key in experimental:
            entry=experimental[key]
            one=tag+"_mixed_1_cold2"
            if (folder/(one+".json")).exists():
                extra[one]=archive(folder,one)
                entry["bitwise_threads"]=extra[one]["solution_id"]==extra[tag+"_mixed_6_cold2"]["solution_id"]
            accurate[tag]=entry
    transferred={}
    for tag in precision:
        key=tag+"_transfer"
        if key not in experimental:continue
        entry=experimental[key]
        one=tag+"_mixed_1_transfer"
        if (folder/(one+".json")).exists():
            extra[one]=archive(folder,one)
            entry["bitwise_threads"]=extra[one]["solution_id"]==extra[tag+"_mixed_6_transfer"]["solution_id"]
        transferred[tag]=entry
    gates=dict(convergence=all(v["converged"] and all(v["checks"].values()) and v["archive_match"] for v in rows.values()),
        legacy=all(v["fields_identical"] and v["converged"] for v in legacy.values()) if legacy else None,
        C2=health["maximum_C2_bytes"]<=320*2**20,asymptotic=all(all(v["monotonic"].values()) for v in limits.values()),
        bitwise=all(v["bitwise_threads"] for v in precision.values()),
        precision_all=all(v["all_pass"] for v in precision.values()),
        precision_physical=all(v["physical_pass"] for v in precision.values()),
        cold2_physical=len(accurate)==4 and all(v["both_certified"] and v["physical_pass"] for v in accurate.values()),
        cold2_threads=len(accurate)==4 and all(v.get("bitwise_threads") for v in accurate.values()),
        transfer_physical=len(transferred)==4 and all(v["both_certified"] and v["physical_pass"] for v in transferred.values()),
        transfer_threads=len(transferred)==4 and all(v.get("bitwise_threads") for v in transferred.values()),
        registry=registry_data["missing"]["rejected"] and all(registry_data[k]["offline_archive"] for k in ("full","hybrid")))
    validated=[*rows.values(),*extra.values()]
    health["extended"]=dict(trials=len(validated),certified=sum(v["converged"] for v in validated),
        maximum_C2_bytes=max(v["statistics"]["c2_peak_bytes"] for v in validated),
        failed=[k for k,v in extra.items() if not v["converged"]],
        experimental_claims=False)
    health["accuracy_protocol"]={"anderson":2,"tolerance":1.e-8,"r1_linear_tolerance":1.e-7,
                                 "cold_start":True,"physical_field_target":1.e-10}
    health["accuracy_grid"]={}
    for name in points:
        if all(mesh+"_"+name in accurate for mesh in ("E1","E2")):
            a,b=(extra[mesh+"_"+name+"_mixed_6_cold2"]["observables"] for mesh in ("E1","E2"))
            health["accuracy_grid"][name]=dict(E1=a,E2=b,relative_change={k:a[k]/v-1 for k,v in b.items() if v},
                CV_change_pp=100*(b["cv"]-a["cv"]))
    gates["extended_budget"]=health["extended"]["maximum_C2_bytes"]<=320*2**20
    health["swarm_preflight"]={k:dict(passed=registry_data[k]["preflight"]["passed"],
        maximum_outside=max(a["outside_probability"] for a in registry_data[k]["preflight"]["samples"]),
        samples=len(registry_data[k]["preflight"]["samples"])) for k in ("full","hybrid")}
    health["charged_layout"]=dict(charged=si.SpeciesLayout(setup("A1_P50").model.parameters).ions,
        blocks=8,full_fallback=9,electron="ne",electron_temperature="Te")
    data=dict(protocol="Independent cold grid samples. Same composition, power, grid and solver controls within each default precision comparison. Time may overlap other runs. Diagnostics are retained even near zero. Additional convergence experiments do not replace baseline gates.",
        limitations=["Synthetic or hybrid-unvalidated, no redistribution of third-party tables",
            "H2+ velocity-reset approximation adds thermal charge exchange to polarization drag",
            "refine_*: isolated experimental binary, two frozen charge defect corrections; not a production option",
            "tight: separate restart of each solver at 1e-10; control: cold, depth 3, 1e-8; transfer: common coarse seed, depth 2, 1e-8; cold2: identical controls without a seed"],
        L2="blocked_missing_dataset",L3="blocked_missing_dataset",health=health,checks=gates,reference=legacy,
        precision_scope="All = node/cell fields including four near-zero diagnostic residual fields. Physical = all except mass_residual and element_residual_*. Absolute diagnostic errors retained separately.",
        data_fidelity="synthetic",rate_assumptions=dict(physical_H2=phys.KH,physical_SiH4=phys.KS,
            mutual_proxy=1.e-13,units="m3/s",thermal_CX_m3_s=6.4e-16),
        ion_pair_metadata=archive_mobility(folder),
        pair_comparison=pairs,limits=limits,grid=grids,precision=precision,extra_precision=experimental,
        registry=registry_data,measurements=rows,extra_measurements=extra,
        development_failures=[json.loads(f.read_text()) for f in sorted(folder.glob("*before_import_fix.json"))])
    if (folder/"probe.json").exists():data["native"]=json.loads((folder/"probe.json").read_text())
    write(OUT,data)
    print({k:v for k,v in health.items() if k!="accuracy_grid"},gates,digest(OUT.read_bytes()),flush=True)
    if False in gates.values():raise SystemExit(1)


def main(argv):
    group=argv[0] if argv else "all"
    folder=Path(argv[1]) if len(argv)>1 else ROOT/"runs/c1"
    if (ROOT/"runs").resolve() not in folder.resolve().parents:raise ValueError("Use an isolated runs folder")
    folder.mkdir(exist_ok=True,parents=True)
    if group=="worker":return worker(folder,argv[2],json.loads(argv[3]))
    for name in ("A1_P50","A1_X10"):
        for mesh in ("E1","E2"):
            if group in ("all",mesh+name):
                for th,solver in ((6,"mixed"),(1,"mixed"),(6,"krylov")):
                    sample(folder,f"{mesh}_{name}_{solver}_{th}",name,threads=th,grid=mesh,solver=solver)
            if group=="cold_one"+name:
                sample(folder,f"{mesh}_{name}_mixed_1_cold2",name,threads=1,grid=mesh,transfer=True)
            if group in ("all","accuracy","cold2"+mesh+name):
                if group in ("all","accuracy"):
                    sample(folder,f"{mesh}_{name}_mixed_1_cold2",name,threads=1,grid=mesh,transfer=True)
                for solver in ("mixed","krylov"):
                    sample(folder,f"{mesh}_{name}_{solver}_6_cold2",name,grid=mesh,solver=solver,transfer=True)
            if group=="one"+name:
                sample(folder,f"{mesh}_{name}_mixed_1_transfer",name,grid=mesh,threads=1,transfer=True,seed=name+"_explicit")
            if group=="transfer"+mesh+name:
                for solver in ("mixed","krylov"):
                    sample(folder,f"{mesh}_{name}_{solver}_6_transfer",name,grid=mesh,solver=solver,
                           transfer=True,seed=name+"_explicit")
            if group=="control"+mesh+name:
                for solver in ("mixed","krylov"):
                    sample(folder,f"{mesh}_{name}_{solver}_6_control",name,grid=mesh,solver=solver,controlled=True)
            if group=="strict"+mesh+name:
                for solver in ("mixed","krylov"):
                    parent=f"{mesh}_{name}_{solver}_6"
                    sample(folder,parent+"_tight",name,grid=mesh,solver=solver,strict=True,seed=parent)
    if group in ("all","compare"):
        for model in ("qssa","explicit"):
            for name in CASES:
                seed="A1_X10_"+model if name=="A1_X01" else None
                sample(folder,name+"_"+model,name,model=model,seed=seed)
    if group in ("all","limit"):
        for name in ("A1_P50","A1_X10"):
            for scale in (10.,100.):
                sample(folder,name+"_x"+str(int(scale)),name,factor=scale)
    if group in ("all","scaled_qssa"):
        for name in ("A1_P50","A1_X10"):
            for scale in (10.,100.):
                sample(folder,name+"_qssa_x"+str(int(scale)),name,model="qssa",factor=scale)
    if group=="all":
        for name in ("A1_P50","A1_X10"):
            for mesh in ("E1","E2"):
                for th,solver in ((6,"mixed"),(1,"mixed"),(6,"krylov")):
                    sample(folder,f"{mesh}_{name}_{solver}_{th}_transfer",name,grid=mesh,threads=th,
                           solver=solver,transfer=True,seed=name+"_explicit")
    if group in ("all","registry"):registry(folder)
    if group in ("all","summarize"):summarize(folder)


if __name__=="__main__":main(sys.argv[1:])
