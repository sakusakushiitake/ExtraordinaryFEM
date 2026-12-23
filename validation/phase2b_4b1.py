"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

C4b staged measurements. Frozen baseline HDF5 files come from commit
805679d using phase2b_4a2.py --child DIR base_E1 E1 mixed (also E2).
No baseline is inferred from a different executable or from rounded means.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import numpy as np
import psutil
from pydantic import Field

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extraordinaryfem import Project,Result,Model,_core,silane as si
from validation.phase2b_4a2 import all_fields,SIZES
OUT=Path(__file__).with_name("phase2b_4b1_results.json")


def write(path,value):
    if path!=OUT and ROOT/"validation" in path.resolve().parents:raise ValueError("Use an isolated scratch directory")
    path.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda v:v.item())+"\n",encoding="utf8")


class Variant(Model):
    options:dict[str,float]=Field(default_factory=dict,exclude=True)
    def native(self):
        return super().native()|self.options


def native(directory):
    exe=directory/"volume_probe.exe"
    subprocess.run([str(ROOT/".tools/mingw64/bin/g++.exe"),"-std=c++20","-static","-O2","-ffp-contract=off",
        "-Icore","-I.tools/eigen-3.4.0","tests/phase4b.cpp","-o",str(exe)],cwd=ROOT,check=True)
    result=subprocess.run([exe],capture_output=True,text=True)
    print("volume and sheath",result.returncode,result.stdout,result.stderr,flush=True)
    result.check_returncode()
    return dict(zip(("allocation_count","chemical_jacobian_error","sheath_IFT_error"),map(float,result.stdout.split())))


def worker(path,label,mesh,options):
    m=Project.from_template("icp_sih4_ar").set_parameters(size=SIZES[mesh],**{"gas.SiH4":.9}).model
    origin=options.pop("catalogue",None)
    project=Project(Variant(**m.model_dump(),options=options)) if options else Project(m)
    if origin:
        project.set_parameters(neutral_transport="chapman_enskog",collision_profile="distinct")
    if origin=="user_local":
        from extraordinaryfem.collision_data import CollisionDataset
        home=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
        with tempfile.TemporaryDirectory(dir=home) as folder:
            manifest,raw=si.synthetic_dataset(True)
            user=CollisionDataset.model_validate(manifest.model_dump()|dict(origin=origin,
                  source="https://example.invalid/c4b1-synthetic-loader"))
            f=Path(folder)/"input.txt";f.write_bytes(raw)
            project.with_collision_dataset(user,f)
            t=time.perf_counter()
            result=project.solve()
    else:
        t=time.perf_counter()
        result=project.solve()
    elapsed=time.perf_counter()-t
    stats=result.stats
    record=dict(label=label,mesh=mesh,options=options,threads=_core.rate_threads(),seconds=elapsed,
                peak_rss_MiB=psutil.Process().memory_info().peak_wset/2**20,stats=stats,
                passed=result.convergence["converged"],id=result.solution_id())
    if origin:
        record.update(metadata=result.metadata,checks=si.certification(result),assessment=result.assessment,
                      power=result.power_ledger)
        record["passed"] &= all(record["checks"].values()) and not any(
           result.assessment[k] for k in ("experimentally_validated","design_eligible","recommendation_eligible"))
    print(label,elapsed,record["peak_rss_MiB"],stats["iterations"],stats["seconds_chem_eval"],
          stats["seconds_surface"],stats["seconds_neutrals"],record["passed"],flush=True)
    result.save(path/(label+".h5"))
    if origin:
        import h5py
        archived=Result.load(path/(label+".h5"))
        with h5py.File(path/(label+".h5")) as f:
            safe=not any(key in f for key in ("cross_sections","collision_table","sigma","blocks"))
        record["archive"]=safe and archived.solution_id()==result.solution_id() and archived.convergence["converged"]
        record["passed"] &= record["archive"]
    write(path/(label+".json"),record)


def child(path,label,mesh,threads=6,**options):
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",str(path),label,mesh,json.dumps(options)],
                   env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",
                            PYTHONHASHSEED=str(threads)),check=True)
    return json.loads((path/(label+".json")).read_text(encoding="utf8"))


def gate1(path):
    out={}
    for mesh in ("E1","E2"):
        base=Result.load(path/f"base_{mesh}.h5")
        initial=json.loads((path/f"base_{mesh}.json").read_text(encoding="utf8"))
        out[mesh]=dict(baseline=initial["total_seconds"],peak=initial["peak_rss_MiB"],
                       baseline_stats=initial["stats"],baseline_hash=base.solution_id())
        for name,threads,opts in (("optimized",6,{}),("one",1,{}),
                     ("serial",6,dict(serial_volume=1,serial_surface=1,serial_neutral=1)),
                     ("serial_neutral",6,dict(serial_neutral=1)),
                     ("analytic",6,dict(analytic_sheath=1))):
            label=mesh+"_"+name
            record=child(path,label,mesh,threads,**opts)
            with_data=Result.load(path/(label+".h5"))
            record["field_error"]=all_fields(base,with_data)
            record["bitwise_reference"]=base.solution_id()==with_data.solution_id()
            record["max_relative_L2"]=max(record["field_error"].values())
            record["reference_passed"]=record["max_relative_L2"]<1.e-12
            print("L2",record["max_relative_L2"],flush=True)
            out[mesh][name]=record
            write(path/"gate1.json",out)
        group=out[mesh]
        group["bitwise"]=group["optimized"]["id"]==group["one"]["id"]
        group["scaling"]=group["one"]["seconds"]/group["optimized"]["seconds"]
        group["speedup"]=group["baseline"]/group["optimized"]["seconds"]
        write(path/"gate1.json",out)
    return out


if __name__=="__main__" and sys.argv[1:2]==["--worker"]:
    worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4],json.loads(sys.argv[5]))

def energy_checks():
    from extraordinaryfem.transport_data import (R,T0,ThermochemistryAudit,EnergyPartition,ThermoRecord,
                                                  nist_records,PiecewiseHeat,F)
    from extraordinaryfem.chem_model import Chemistry,Reaction,Species
    def reaction(name,left,right,**kw):
        return Reaction(id=name,reactants=left,products=right,source="analytic audit fixture",prefactor=1.,**kw)
    net=Chemistry(elements={"H":1.008},sites={"s":1.e18},
        species=[Species(id="H",composition={"H":1}),Species(id="H2",composition={"H":2}),
                 Species(id="vacant",phase="surface",occupancy={"s":1}),
                 Species(id="H_ads",phase="surface",composition={"H":1},occupancy={"s":1}),
                 Species(id="H_solid",phase="solid",composition={"H":1})],
        reactions=[reaction("split",dict(H2=1),dict(H=2)),reaction("join",dict(H=2),dict(H2=1)),
            reaction("ads",dict(H=1,vacant=1),dict(H_ads=1),location="surface"),
            reaction("bulk",dict(H_ads=1),dict(H_solid=1,vacant=1),location="surface")]).compile()
    records=nist_records()
    for name,phase,h in [("H_ads","surface",25000.),("vacant","surface",0.),("H_solid","solid",10000.)]:
        records[name]=ThermoRecord(name,phase,"synthetic closure test","poly",(12.,.001),(250.,900.),h)
    split=435998.8
    parts={k:EnergyPartition(e,0.,g,w,0.,"Independent allocation fixture") for k,e,g,w in [
        ("split",480000.,480000.-split,0.),("join",0.,split,0.),
        ("ads",0.,0.,217999.4-25000.),("bulk",0.,0.,15000.)]}
    flows=dict(split=.001,join=.0002,ads=.0016,bulk=.0016)
    full=ThermochemistryAudit(records,parts).evaluate(net,510.,flows)
    bad=ThermochemistryAudit(nist_records(),parts).evaluate(net,510.,flows)
    twice=ThermochemistryAudit(records,parts|dict(split=EnergyPartition(480000.,0.,480000.,0.,0.,"duplicate"))).evaluate(net,510.,flows)
    cycle=abs(full["events"]["split"]["delta_h"]+full["events"]["join"]["delta_h"])/split
    H=records["H"]
    converted=ThermoRecord("H","gas","internal fixture","poly",(2.5*R,),(T0,1000.),
                           (H.formation-R*T0)/F,basis="internal_eV_particle")
    err=abs(converted.h(T0)/H.formation-1)
    pieces=PiecewiseHeat((ThermoRecord("A","gas","test","poly",(25.,),(200.,500.),1.),
                          ThermoRecord("A","gas","test","poly",(20.,.01),(500.,900.),1.)))
    return dict(complete=full,incomplete=bad,double_count=twice,cycle=cycle,conversion=err,
        segment_error=abs(pieces.h(600.)-(1.+(500-T0)*25+2000.+550.)),
        ledger_difference_W=abs(sum(e["total_W"] for e in full["events"].values())-
                                sum(e["sensible_W"] for e in full["events"].values())))


def transport_checks():
    from extraordinaryfem.transport_data import r1_properties,MixtureTransport,BinaryTransport,T0
    tp=r1_properties(si.mechanism().compile())
    selected=MixtureTransport([tp.records[j] for j in (0,2,6)])
    rows=[]
    for T in (300.,500.,850.):
        x=np.array([.25,.15,.60]);p=6.6661
        d=selected.properties(T,p,x)
        binary=np.array(d["binary"]).reshape(3,3)
        ref=np.array([[BinaryTransport(a,b).diffusion(T,p) for a in selected.records] for b in selected.records])
        grad=np.array([.01,.03,-.04])
        ms=selected.maxwell_stefan(T,p,x,grad)
        W=np.array([a.M for a in selected.records]);Y=x*W/(x@W)
        j=-p/(8.31446261815324*T)*W/1000*d["D"]*grad
        j-=Y*sum(j)
        rows.append(dict(T=T,D=d["D"],D_H2_over_SiH4=d["D"][2]/d["D"][1],
            mu=d["mixture"][0],lambda_W_mK=d["mixture"][1],binary_relative_error=np.max(abs(binary/ref-1)),
            maxwell_stefan=ms.tolist(),mixture=j.tolist(),relative_L2=np.linalg.norm(ms-j)/np.linalg.norm(ms)))
    cp_error=0.
    for T in (310.,530.,850.):
        x=np.full(len(tp.records),1./len(tp.records))
        vals=tp.properties(T,6.6661,x)
        lo=tp.properties(T-.001,6.6661,x);hi=tp.properties(T+.001,6.6661,x)
        fd=(np.array(hi["h"])-lo["h"])/.002
        cp_error=max(cp_error,np.max(abs(fd/vals["cp"]-1)))
    pure=selected.properties(300.,6.6661,[1.,0.,0.])
    single=np.array(pure["binary"]).reshape(3,3)
    return dict(cases=rows,derivative=cp_error,pure_limit=np.max(abs(pure["D"]/single[:,0]-1)))


def face_checks():
    # Frozen-D primitive and directional derivative, including dD, dlog(M)
    # and the variation of the mass available after charged flow.
    x=np.array([.25,.5,.25]);y=np.array([.11,.52,.37]);a=np.array([.9,.7,2.4])
    dx=np.array([.08,-.04,-.04]);dy=np.array([.17,-.01,-.16]);da=a*.19
    def val(t):
        return np.array(_core.species_face(x+t*dx,y+t*dy,a+t*da,.6+.2*t,.1,-.3+.1*t,
                    dx,dy,da,.1,.2)["flux"])
    row=_core.species_face(x,y,a,.6,.1,-.3,dx,dy,da,.1,.2)
    rev=_core.species_face(y,x,a,-.6,-.1,.3,dy,dx,da,-.1,-.2)
    fd=(val(1.e-5)-val(-1.e-5))/2.e-5
    common=_core.species_face(x,y,np.ones(3),.6,.1,0.,dx,dy,da,.1,.2)
    h=.5/np.expm1(.5)+.25
    exact=h*(x-y)+.25*(x+y)
    return dict(antisymmetry=max(abs(np.array(rev["flux"])+row["flux"])),
        mass=abs(sum(row["flux"])+.1-.6),common=max(abs(common["flux"]-exact))/max(abs(exact)),
        jvp=np.linalg.norm(fd-row["jvp"])/np.linalg.norm(fd))


def surface_native(path):
    import runpy
    build=runpy.run_path(str(ROOT/"tests/test_phase0.py"))["build_native"]
    exe=build(path/"surface_probe.exe")
    report=subprocess.check_output([exe,"c4"],text=True).split()
    assert report[0]=="c4"
    return dict(zip(("area","antisymmetry","closure","surface_IFT_error","surface_scatter_error",
                     "incident_consumption","electrode_mass"),map(float,report[1:])))


def gate2(path):
    out=dict(energy=energy_checks(),transport=transport_checks(),faces=face_checks(),native=native(path))
    out["surface"]=surface_native(path)
    e,t,f=out["energy"],out["transport"],out["faces"]
    checks=dict(thermal=e["complete"]["thermochemistry_complete"] and not e["incomplete"]["thermochemistry_complete"]
                       and not e["double_count"]["thermochemistry_complete"],
          cycle=max(e["cycle"],e["conversion"],e["ledger_difference_W"],e["segment_error"])<1.e-10,
          binary=max(v["binary_relative_error"] for v in t["cases"])<1.e-8,
          cp=t["derivative"]<1.e-7,pure=t["pure_limit"]<1.e-12,face=f["common"]<1.e-12,
          correction=max(f["mass"],f["antisymmetry"])<1.e-13,jac=f["jvp"]<1.e-6)
    checks["hot_loop"]=out["native"]["allocation_count"]==0 and out["native"]["chemical_jacobian_error"]<1.e-12
    checks["IFT"]=max(out["surface"]["surface_IFT_error"],out["surface"]["surface_scatter_error"],
                      out["native"]["sheath_IFT_error"])<1.e-6
    out["checks"]=checks
    print(checks,t,f,flush=True)
    r=Project.from_template("icp_sih4_ar").set_parameters(neutral_transport="chapman_enskog").solve()
    out["coupled"]=r.summary()
    checks["coupled"]=r.convergence["converged"] and not r.metadata["thermochemistry_complete"]
    write(path/"gate2.json",out)
    if not all(checks.values()):raise AssertionError(checks)
    return out


def e2e(path):
    report={}
    for mesh in ("E0","E1","E2"):
        samples=report[mesh]={}
        for label,threads,source in (("one",1,"synthetic_ci"),("six",6,"synthetic_ci"),
                                     ("external",6,"user_local")):
            name="distinct_"+mesh+"_"+label
            row=child(path,name,mesh,threads,catalogue=source)
            samples[label]=row
            write(path/"gate3.json",report)
        samples["deterministic"]=samples["one"]["id"]==samples["six"]["id"]
        samples["external_equal"]=samples["six"]["id"]==samples["external"]["id"]
        samples["passed"]=samples["deterministic"] and samples["external_equal"] and all(
            samples[k]["passed"] for k in ("one","six","external"))
        write(path/"gate3.json",report)
    return report


def recheck(path):
    rows={}
    for mesh in ("E1","E2"):
        label="final_"+mesh
        row=child(path,label,mesh)
        base=Result.load(path/f"base_{mesh}.h5")
        fresh=Result.load(path/f"{label}.h5")
        row["field_error"]=all_fields(base,fresh)
        row["bitwise_reference"]=base.solution_id()==fresh.solution_id()
        print(mesh,row["bitwise_reference"],max(row["field_error"].values()),flush=True)
        serial=child(path,label+"_one",mesh,threads=1)
        row["one"]=serial
        row["bitwise_threads"]=row["id"]==serial["id"]
        rows[mesh]=row
        write(path/"recheck.json",rows)
    return rows


def finalize(path):
    def read(k):return json.loads((path/(k+".json")).read_text(encoding="utf8"))
    one,two,three,final=map(read,("gate1","gate2","gate3","recheck"))
    aro=read("aro")
    data=dict(baseline_commit="805679db569ba26ceec4bff0d3addd2176f1d960",
              gate1=one,gate2=two,gate3=three,final_reference=final,argon_oxygen=aro,
              protocol="Gate 1: same-machine cold 4A2 profiles, one sample per variant. Analytic derivative is a separate nonlinear trajectory. Serial variants disable outer loop parallelism only. Gate 3 and final reference runs may overlap pytest; memory is process peak working set.",
              fidelity="Synthetic electron, heavy and surface kinetics. LJ and Cp sources plus explicit proxies in transport_records. External fixtures generated from analytic curves outside repository.")
    required={}
    for k,rows in one.items():
        best=rows["optimized"]
        required[k+"_4a2"]=all(rows[name]["reference_passed"] and rows[name]["passed"]
                                for name in ("optimized","one","serial_neutral","serial"))
        required[k+"_bits"]=rows["bitwise"]
        required[k+"_final"]=final[k]["passed"] and max(final[k]["field_error"].values())<1.e-12
        required[k+"_final_bits"]=final[k]["bitwise_threads"] and final[k]["one"]["passed"]
        rows["performance"]=dict(time=best["seconds"]<=(35 if k=="E1" else 105),
                challenge=best["seconds"]<=(28 if k=="E1" else 80))
        if k=="E1":rows["performance"].update(scaling=rows["scaling"]>=1.30)
        else:rows["performance"].update(rss=best["peak_rss_MiB"]<=950)
    required["argon_oxygen"]=all(v["passed"] for v in aro)
    required.update(two["checks"])
    required.update({m+"_distinct":v["passed"] for m,v in three.items()})
    data["required"]=required
    write(OUT,data)
    print(required,hashlib.sha256(OUT.read_bytes()).hexdigest())
    if not all(required.values()):raise SystemExit(1)


if __name__=="__main__" and sys.argv[1:2]!=["--worker"]:
    path=Path(sys.argv[2]) if len(sys.argv)==3 else ROOT/"runs/p2b4b1_tmp"
    if sys.argv[1:2]==["--gate3"]:e2e(path)
    elif sys.argv[1:2]==["--gate2"]:gate2(path)
    elif sys.argv[1:2]==["--recheck"]:recheck(path)
    elif sys.argv[1:2]==["--finalize"]:finalize(path)
    else:
        if not (path/"base_E2.h5").exists():raise SystemExit("Supply the two frozen baseline profiles described above.")
        gate1(path)
        gate2(path)
        from validation.phase2b_4a2 import cross
        write(path/"aro.json",[cross(x) for x in (0.,.9)])
        e2e(path)
        recheck(path)
        finalize(path)
