"""Historical archive generator tied to commit 354cb16~1. Only --extended reads the archived report.

R1 numerical verification. Default: all tests, including fresh cold profiles.
Use --diagnostics DIR then --profiles DIR to isolate timings from other work.
All local collision bytes are synthetic and live outside the source tree.
"""
import json
import hashlib
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import traceback
import numpy as np
import psutil
import h5py

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from validation._historical import require_historical_inputs
from extraordinaryfem import Project,Result,oxygen,power,silane as si,_core
from extraordinaryfem.chemistry import KB,EV
from extraordinaryfem.collision_data import CollisionDataset
from extraordinaryfem.result import FLUX_ABS

OUT=Path(__file__).with_name("phase2b_4a2_results.json")
SIZES=dict(E0=.0035,E0fine=.003,E1=.00155,E2=.00092)
TIMERS=("charge_factor","charge_solve","neutrals","stokes","surface","maxwell",
        "moment_interp","direct","chem_eval","linear","j_apply","gcr_ortho","reconstruction")
META=("plasma_model","data_fidelity","collision_manifest_sha256","collision_library","ledger",
      "wafer_deposition","requested_initial","effective_initial","effective_initial_hash","parent_discarded",
      "branch_independent","moment_witness_worst","witness_nodes","active_collision_partners",
      "thermochemistry_complete","excluded_reactions","continuation_stages","discharge_state","execution_profile")
FIELDS=(*si.SPECIES,"potential","Te","Tg","alpha","rho","pressure_delta","velocity_r","velocity_z")
MEANS=("ne_avg","Te_volume_average","Tg_avg","SiH4_avg","SiH3_avg","SiH2_avg","alpha_inventory","Si_utilization")


def save(path,data):
    if path!=OUT and (ROOT/"validation") in path.resolve().parents:raise ValueError("Use a scratch directory")
    path.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False,default=lambda x:x.item())+"\n",encoding="utf8")


def L2(a,b,v):
    a,b=np.asarray(a),np.asarray(b)
    scale=max(abs(a).max(),abs(b).max())
    if not scale:return 0.
    norm=v@((a/scale)**2)
    return float(np.sqrt((v@(((a-b)/scale)**2))/norm)) if norm else 1.


def cross(x):
    p=Project.from_template("icp_ar_o2").set_parameters(**{"gas.O2":x})
    reference=[]
    old=p.solve(progress=lambda i,s:reference.append(dict(s)))
    history=[]
    raw,meta=oxygen.icp(old.model,old.mesh,None,lambda i,s:history.append(dict(s)),coupled=True)
    new=Result(old.model,old.mesh,raw,meta)
    power.audit(new)
    oxygen.certify(new)
    ids=np.array(old.mesh.kernel.gas_nodes)
    v=np.array(old.mesh.kernel.volumes)
    errors={k:L2(a[ids],new.nodes[k][ids],v) for k,a in old.nodes.items() if k in new.nodes}
    # Same initial fields, before the first linear correction. Normalize
    # integrated equation norms against the reference row scales.
    errors0={k:abs(value-history[0][k])/max(abs(value),1.e-30) for k,value in reference[0].items()
             if k.endswith("_residual") or k in ("charge_error","current_error","poisson_error","energy_error")}
    net=oxygen.mechanism().compile()
    rates=np.asarray(new.series["volume_events"]).reshape(len(ids),-1)
    cols={k.removeprefix("coefficient_"):a for k,a in new.series.items() if k.startswith("coefficient_")}
    names=["ne",*net.gas[1:]]
    difference=0.
    for j,node in enumerate(ids):
        c=[new.nodes[k][node] for k in names]
        moments={k:a[j] for k,a in cols.items()}
        # Frozen C3b map evaluator versus packed channel slots.
        y=net.native.context(c,new.nodes["Tg"][node],new.nodes["Te"][node],moments,{},[])["rates"]
        difference=max(difference,float(np.max(abs(rates[j]-y)/np.maximum(np.abs(y),1.e-100))))
    sg=0.
    for a,b,w,*flux in np.asarray(new.series["charge_faces"]).reshape(-1,7):
        i,j=int(a),int(b)
        for k in range(4):
            theta=new.series["negative_temperature"] if k==3 else new.nodes["Tg"][ids]*KB/EV
            u=new.nodes[names[k+1]]
            mu=new.series["mu"+str(k)]
            dv=new.nodes["potential"][ids[i]]-new.nodes["potential"][ids[j]]
            f=_core.charged_face(net.z[k+1],u[ids[i]]/1.e16,u[ids[j]]/1.e16,w,dv,
                                 theta[i],theta[j],.5*(mu[i]+mu[j]))
            # Normalize against gross opposed particle flows at equilibrium.
            scale=(abs(f[1]*u[ids[i]])+abs(f[2]*u[ids[j]]))
            sg=max(sg,float(abs(f[0]*1.e16-flux[k])/max(1.e-100,scale)))
    passed=(old.convergence["converged"] and new.convergence["converged"] and difference<1.e-12
            and sg<1.e-12 and max(errors0.values())<1.e-10 and max(errors.values())<1.e-3)
    print("Ar/O2",x,passed,difference,sg,max(errors0.values()),max(errors.values()),flush=True)
    return dict(x=x,passed=passed,reference_iterations=old.stats["iterations"],iterations=new.stats["iterations"],
                reaction_error=difference,SG_error=sg,first_assembly=errors0,volume_L2=errors,
                reference_id=old.solution_id(),collision_sha256=si.DIGEST,gas_nodes=len(ids))


def ladder():
    p=Project.from_template("icp_sih4_ar").set_parameters(size=.008,gas_heat=False,**{"gas.SiH4":.01})
    m=p.mesh()
    data=None
    stages=[]
    for diss,att,sites,dep,heat in [(0.,0.,False,0.,False),(1.,0.,False,0.,False),(1.,1.,False,0.,False),
                                    (1.,1.,True,0.,False),(1.,1.,True,1.,True)]:
        net=si.mechanism(dissociation=diss,sites=sites,deposition=dep).compile()
        blocks,h=si.collision_library(net,None)
        cache=si.SilaneCache(p.model.parameters,net,blocks,h["manifest_digest"])
        r=si.run_native(p.model,m,cache,data,options=dict(attachment=att,gas_heat=heat,max_iterations=120))
        s=r["stats"]
        steps=dict(dissociation=diss,attachment=att,sites=sites,deposition=dep,heat=heat,
                   mechanism=net.digest,stats=s,solver_converged=bool(s["converged"]))
        stages.append(steps)
        if not steps["solver_converged"]:break
        data=si.seed(r["nodes"],m)
    # Initialization only: no incomplete stage is a physical certificate.
    return dict(stages=stages,passed=len(stages)==5 and all(z["solver_converged"] for z in stages))


def sample(label,mesh="E0",x=.9,w=50.,initial=None,solver="mixed",local=None):
    p=Project.from_template("icp_sih4_ar").set_parameters(size=SIZES[mesh],microwave_power=w,
                         charge_solver=solver,**{"gas.SiH4":x})
    if local:p.with_collision_dataset(*local)
    t=time.perf_counter()
    r=p.solve(initial=initial)
    dt=time.perf_counter()-t
    checks=si.certification(r)
    checks["converged"]=r.convergence["converged"]
    checks["safety"]=not any(r.assessment[k] for k in ("design_eligible","recommendation_eligible","experimentally_validated"))
    checks["geometry"]=r.stats["surface_quadrature_error"]<1.e-13
    if not x:checks["argon"]=all(not r.nodes[k].any() for k in si.IONS[1:])
    record=dict(label=label,watts=w,x=x,mesh=mesh,threads=_core.rate_threads(),solver=solver,
        passed=all(checks.values()),checks=checks,mesh_hash=r.mesh.digest,solution_id=r.solution_id(),
        total_seconds=dt,peak_rss_MiB=psutil.Process().memory_info().peak_wset/2**20,
        nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),stats=r.stats,
        metadata={k:r.metadata.get(k) for k in META},warnings=r.warnings,
        assessment=r.assessment,power=r.power_ledger,
        timings={k:r.stats.get("seconds_"+k) for k in TIMERS})
    print(label,record["passed"],record["nodes"],round(dt,3),round(record["peak_rss_MiB"],2),
          r.stats["iterations"],r.stats["deposition_A_min"],[k for k,v in checks.items() if not v],flush=True)
    return record,r

def compare(a,b):
    assert a.mesh.digest==b.mesh.digest
    ids=np.array(a.mesh.kernel.gas_nodes)
    v=np.asarray(a.mesh.kernel.volumes)
    return {k:L2(a.nodes[k][ids],b.nodes[k][ids],v) for k in FIELDS}


def diagnostics(dest):
    out=dict(ladder=ladder(),runs={})
    def record(key,**kw):
        row,r=sample(key,**kw)
        out["runs"][key]=row
        save(dest/"diagnostics.json",out)
        return r
    record("pure_Ar",x=0.)
    record("trace",x=.01)
    for x in (.1,.9):
        for w in (50.,500.):
            r=record(f"{x}/{w}",x=x,w=w)
            if x==.9 and w==50 and r.convergence["converged"]:r.save(dest/"up.h5")
    hot=record("warm100",w=100.)
    down=record("warm50",initial=hot)
    if down.convergence["converged"]:down.save(dest/"down.h5")
    save(dest/"diagnostics.json",out)


def branches(dest):
    pairs={}
    for mesh in ("E0","E1","E2"):
        pair=pairs[mesh]={}
        fields={}
        for direction in ("up","down"):
            parent=Result.load(dest/(direction+".h5"))
            if mesh=="E0":
                fields[direction]=parent
                pair[direction]=dict(solution_id=parent.solution_id(),passed=parent.convergence["converged"])
                continue
            try:
                row,r=sample(mesh+"_"+direction,mesh,initial=parent)
                pair[direction]=row
                if row["passed"]:
                    fields[direction]=r
                    r.save(dest/(direction+".h5"))
            except (ValueError,RuntimeError,MemoryError,FloatingPointError) as exc:
                print(mesh,direction,str(exc),flush=True)
                pair[direction]=dict(passed=False,error=str(exc))
        if len(fields)==2:
            a,b=fields["up"],fields["down"]
            pair["independent"]=(a.metadata["effective_initial_hash"]!=b.metadata["effective_initial_hash"]
                                  and not a.metadata["parent_discarded"] and not b.metadata["parent_discarded"])
            pair["volume_L2"]=compare(a,b)
            pair["deposition_difference"]=abs(a.stats["deposition_A_min"]/b.stats["deposition_A_min"]-1)
        save(dest/"branches.json",pairs)
    return pairs


def external(dest):
    manifest,raw=si.synthetic_dataset()
    home=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
    with tempfile.TemporaryDirectory(dir=home) as folder:
        path=Path(folder)/"local-fixture.txt"
        path.write_bytes(raw)
        local=CollisionDataset.model_validate(manifest.model_dump()|dict(
              origin="user_local",source="https://example.invalid/synthetic-validation"))
        row,r=sample("local",local=(local,path))
        h5=r.save(dest/"local.h5")
        with h5py.File(h5) as f:
            row["archive_groups"]=sorted(f)
            row["no_source"]=str(path) not in f.attrs["summary"] and not any(
                k in f for k in ("cross_sections","collision_table","sigma"))
            row["surface_keys"]=sorted(f["surface"])
            row["series_keys"]=sorted(f["series"])
    loaded=Result.load(h5)
    row["archive_verified"]=loaded.convergence["converged"] and loaded.solution_id()==r.solution_id()
    row["passed"] &= row["no_source"] and row["archive_verified"] and (
        loaded.metadata["collision_manifest_sha256"]==hashlib.sha256(raw).hexdigest())
    save(dest/"local.json",row)
    return row

def cold(dest,label,mesh,nt,solver):
    env=dict(os.environ,OMP_NUM_THREADS=str(nt),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(nt+19),PYTHONUTF8="1")
    t=time.perf_counter()
    cmd=[sys.executable,str(Path(__file__).resolve()),"--child",str(dest),label,mesh,solver]
    p=subprocess.run(cmd,env=env,check=True)
    row=json.loads((dest/(label+".json")).read_text(encoding="utf8"))
    row["process_seconds"]=time.perf_counter()-t
    row["exit_code"]=p.returncode
    return row


def mesh_compare(x,y):
    means={}
    for k in MEANS:
        a,b=x["stats"][k],y["stats"][k]
        means[k]=abs(a-b)/max(abs(b),1.e-100)
    f={}
    for k in ("ion_flux","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux","Si_atoms_m2_s"):
        a,b=x["flux"][k],y["flux"][k]
        f[k]=dict(coarse=a,fine=b,relative=abs(a-b)/abs(b) if b else None,
                  passed=abs(a-b)<=FLUX_ABS+.03*abs(b))
    a,b=[j["metadata"]["wafer_deposition"]["full"] for j in (x,y)]
    diff=abs(a["mean_A_min"]/b["mean_A_min"]-1)
    cv=100*abs(a["cv"]-b["cv"])
    return dict(averages=means,flux=f,deposition_relative=diff,cv_pp=cv,
                targets=dict(averages=max(means.values())<=.02,flux=all(v["passed"] for v in f.values()),
                             deposition=diff<=.03,cv=cv<=.1))


def all_fields(a,b):
    """CV weights for gas fields, all-region P1 and cell weights for EM."""
    assert a.mesh.digest==b.mesh.digest and a.nodes.keys()==b.nodes.keys() and a.cells.keys()==b.cells.keys()
    mesh=a.mesh
    tri=mesh.triangles
    p=mesh.points[tri]
    r=p[:,:,0]
    dr=p[:,1:]-p[:,:1]
    area=.5*abs(dr[:,0,0]*dr[:,1,1]-dr[:,0,1]*dr[:,1,0])
    volume=area*2*np.pi*r.mean(axis=1)
    lump=2*np.pi*area[:,None]*(r.sum(axis=1)[:,None]+r)/12
    node_volume=np.bincount(tri.ravel(),weights=lump.ravel(),minlength=len(mesh.points))
    ids=np.array(mesh.kernel.gas_nodes)
    gas_volume=np.asarray(mesh.kernel.volumes)
    output={}
    for k,u in a.nodes.items():
        if k.startswith(("Aphi_","Ephi_")):
            output[k]=L2(u,b.nodes[k],node_volume)
        else:output[k]=L2(u[ids],b.nodes[k][ids],gas_volume)
    for k,u in a.cells.items():output["cells."+k]=L2(u,b.cells[k],volume)
    return output


def profiles(dest):
    def read(key):
        return json.loads((dest/(key+".json")).read_text(encoding="utf8"))
    data=read("diagnostics")
    data.update(baseline="54be294bb62a7c3139e1d2ac59fd2c464a51747e",
         protocol="Cold cases: independent processes. Diagnostics/branch transfers share a process and can overlap tests. No data in this file are experimental.",
         transport="Axisymmetric P1 mapped submesh, SI, screened ports, conductivity exp(+i omega t).",
         synthetic_model=si.mechanism().model_dump(mode="json"),
         sizes=SIZES,flux_absolute_floor=FLUX_ABS,
         precursor_checks=read("c1")["checks"],oxygen=read("cross"),external=read("local"),branches=read("branches"))
    profiles=data["cold"]={}
    for label,level,t,kind in [("E0_6","E0",6,"mixed"),("E1_1","E1",1,"mixed"),("E1_6","E1",6,"mixed"),
                               ("E1_64","E1",6,"krylov"),("E2_6","E2",6,"mixed")]:
        profiles[label]=cold(dest,label,level,t,kind)
        save(OUT,data)
    def load(key):return Result.load(dest/(key+".h5"))
    a,b=load("E1_1"),load("E1_6")
    fp64=load("E1_64")
    accuracy=all_fields(fp64,b)
    data["E1_precision"]=dict(L2=accuracy,bitwise=a.solution_id()==b.solution_id(),
                              passed=max(accuracy.values())<1.e-3 and a.solution_id()==b.solution_id())
    data["grid"]={k+"_"+v:mesh_compare(profiles[k+"_6"],profiles[v+"_6"])
                  for k,v in (("E0","E1"),("E1","E2"))}
    samples=[*profiles.values(),*data["runs"].values(),data["external"]]
    for level in ("E1","E2"):
        samples.extend([data["branches"][level][k] for k in ("up","down")])
    passed=[q for q in samples if q["passed"]]
    data["maximum_errors"]={k:max(abs(q["stats"][k]) for q in passed) for k in (
        *oxygen.STRICT_LIMITS,*oxygen.CACHE_LIMITS,"worst_power_error","momentum_residual",
        "continuity_residual","mass_error","Si_ledger_error","Si_feed_error","site_error","mass_flux_closure")}
    data.update(sample_count=len(samples),passed_count=len(passed),
                failures=[v.get("label",v.get("error")) for v in samples if not v["passed"]])
    data["additional_grid"]=cold(dest,"E0fine_6","E0fine",6,"mixed")
    data["additional_grid_to_E1"]=mesh_compare(data["additional_grid"],profiles["E1_6"])
    save(OUT,data)
    print("Certified",len(passed),"/",len(samples),data["failures"])
    print("Precision",data["E1_precision"])
    print("Grid",data["grid"])
    print("SHA256",hashlib.sha256(OUT.read_bytes()).hexdigest())
    if (not data["additional_grid"]["passed"] or data["failures"] or not data["E1_precision"]["passed"] or not all(v["passed"] for v in data["oxygen"])
            or not data["ladder"]["passed"] or not all(data["precursor_checks"].values())):raise SystemExit(1)


def extended_audit(dest):
    require_historical_inputs(Path(__file__).name,[OUT])
    # Recheck the original independent profiles without replacing their
    # cold timings. Reject stale or unrelated saved fields.
    data=json.loads(OUT.read_text(encoding="utf8"))
    states=[]
    for name in ("E1_64","E1_6"):
        r=Result.load(dest/(name+".h5"))
        assert r.convergence["converged"] and r.solution_id()==data["cold"][name]["solution_id"]
        states.append(r)
    data["sizes"]=SIZES
    precision=data["E1_precision"]
    precision["L2"]=all_fields(*states)
    precision["passed"]=precision["bitwise"] and max(precision["L2"].values())<1.e-3
    data["additional_grid"]=cold(dest,"E0fine_6","E0fine",6,"mixed")
    data["additional_grid_to_E1"]=mesh_compare(data["additional_grid"],data["cold"]["E1_6"])
    save(OUT,data)
    print("all fields",len(precision["L2"]),max(precision["L2"].values()))
    print("fine E0",data["additional_grid_to_E1"])
    print("SHA256",hashlib.sha256(OUT.read_bytes()).hexdigest())
    if not precision["passed"] or not data["additional_grid"]["passed"]:raise SystemExit(1)


def prepare(dest):
    old=ROOT/"validation"/"phase2b_4a1.py"
    # Run the frozen tests in a child with an isolated output path.
    code="import validation.phase2b_4a1 as v;from pathlib import Path;v.OUT=Path("+repr(str(dest/"c1.json"))+");v.run()"
    subprocess.run([sys.executable,"-c",code],cwd=old.parents[1],env=os.environ,check=True)
    save(dest/"cross.json",[cross(x) for x in (0.,.9)])
    diagnostics(dest)
    external(dest)
    branches(dest)


if __name__=="__main__":
    if sys.argv[1:2]==["--child"]:
        folder,label,level,solver=sys.argv[2:]
        sample_data,r=sample(label,level,solver=solver)
        a=r.surface
        where=a["patch"]==2
        sample_data["flux"]={k:float(np.average(a[k][where],weights=a["area"][where]))
                       for k in ("ion_flux","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux","Si_atoms_m2_s")}
        save(Path(folder)/(label+".json"),sample_data)
        r.save(Path(folder)/(label+".h5"))
    elif os.environ.get("OMP_NUM_THREADS")!="6" or os.environ.get("OPENBLAS_NUM_THREADS")!="1":
        subprocess.run([sys.executable,*sys.argv],check=True,
                       env=dict(os.environ,OMP_NUM_THREADS="6",OPENBLAS_NUM_THREADS="1"))
    elif len(sys.argv)==3:
        folder=Path(sys.argv[2])
        folder.mkdir(exist_ok=True,parents=True)
        {"--diagnostics":prepare,"--profiles":profiles,"--branches":branches,"--extended":extended_audit}[sys.argv[1]](folder)
    else:
        with tempfile.TemporaryDirectory() as folder:
            prepare(Path(folder))
            profiles(Path(folder))
