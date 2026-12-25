"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

C4b-2, L0 conservation and L1 trend comparisons. No experimental score.
Run with .runtime/Scripts/python validation/phase2b_4b2.py [suite] [scratch]
where suite is all, A1, A2, B1, B2, sensitivity, ladder, grid, external,
retries or summarize. Use a new folder for a new campaign. The optional
legacy comparison is from a change-before/change-after pair with the same
E0 settings (validation/phase2b_4b1.py --worker DIR base E0 '{}').
Independent subprocesses keep thread settings and peak working sets separate.
"""
from pathlib import Path
import os
import sys
import time
import subprocess
import json
import hashlib
import tempfile

import psutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extraordinaryfem import Project,Result,silane as si,silane_physics as phys
from extraordinaryfem.chemistry import KB
from extraordinaryfem.collision_data import CollisionDataset
from extraordinaryfem.transport_data import r1_properties,MixtureTransport,R
from validation.helpers import SIZES,all_fields

OUT=Path(__file__).with_name("phase2b_4b2_results.json")
MATRIX=("A1","A2","B1","B2")
POWERS=(50,100,200,350,500)
X=(.01,.10,.30,.50,.70,.80,.90)
SIZE=.005
U=6.02214076e23


def write(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,
              default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())+"\n",encoding="utf8")


def compare_diffusion(r):
    # Largest local silane mole-fraction gradient inside the gas.
    tp=r1_properties(si.mechanism().compile())
    mix=MixtureTransport([tp.records[k] for k in (6,2,3)])
    mesh=r.mesh
    tri=mesh.triangles[mesh.material==0]
    e=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
    n=np.array([r.nodes[k] for k in ("H2","SiH4","SiH3")]).T
    e=e[np.all(n[e]>0,axis=(1,2))]
    if not len(e):return None
    dx=np.linalg.norm(mesh.points[e[:,0]]-mesh.points[e[:,1]],axis=1)
    X=n[e]/n[e].sum(axis=2,keepdims=True)
    grad=(X[:,1]-X[:,0])/dx[:,None]
    j=int(np.argmax(abs(grad[:,1])))
    x=X[j].mean(axis=0);g=grad[j].copy();g[-1]=-g[0]-g[1]
    T=float(r.nodes["Tg"][e[j]].mean())
    p=r.model.parameters.pressure
    ms=mix.maxwell_stefan(T,p,x,g)
    M=np.array([a.M for a in mix.records])
    flux=-p/(R*T)*M/1000*mix.properties(T,p,x)["D"]*g
    flux-=x*M/(x@M)*sum(flux)
    return dict(scope="ternary normalized neutral subsystem",species=["H2","SiH4","SiH3"],
                endpoints_m=mesh.points[e[j]],X=x,T=T,gradient=g,mixture_kg_m2s=flux,
                maxwell_stefan_kg_m2s=ms,relative_L2=float(np.linalg.norm(flux-ms)/np.linalg.norm(ms)))


def observations(r):
    m=r.metadata;s=r.stats;f=r.surface
    ids=f["patch"]==2
    area=f["area"][ids]
    def integral(key):return float(area@f[key][ids])
    def ratio(a,b):return a/b if b else None
    v=m["wafer_deposition"]["full"]["mean_m_s"]
    t=m["extent_mol_s"]
    # Same P1 boundary quadrature points, one-sided gas traces.
    y=r.mesh.points
    wafer=(y[:,1]==0.)&(y[:,0]<=r.model.geometry.wafer_radius+1.e-10)
    order=np.flatnonzero(wafer)
    order=order[np.argsort(y[order,0])]
    if not len(order) or y[order[-1],0]<r.model.geometry.wafer_radius-1.e-10:
        raise ValueError("Missing wafer trace")
    def trace(k):return np.interp(f["r"][ids],y[order,0],r.nodes[k][order])
    density3,density2=trace("SiH3"),trace("SiH2")
    fraction=r.model.parameters.gas["SiH4"]
    depletion=1.-s["SiH4_avg"]/(fraction*sum(s[k+"_avg"] for k in si.NEUTRALS))
    return dict(wafer=m["wafer_deposition"],ledger=m["ledger"],energy=r.power_ledger,
        surface_r_m=f["r"][ids],normalized_profile=f["deposition_rate"][ids]/v if v else None,
        density_ratio_profile=[ratio(a,b) for a,b in zip(density3,density2)],
        density_ratio=ratio(area@density3,area@density2),
        arrival_ratio=ratio(integral("SiH3_flux"),integral("SiH2_flux")),
        growth_ratio=ratio(integral("growth_9"),integral("growth_10")),
        growth_atoms_s={k:integral("growth_"+str(i)) for i,k in [(9,"SiH3"),(10,"SiH2"),(11,"SiH")]},
        SiH4_depletion_inventory=depletion,theta_H=float(integral("theta_H_ads")/sum(area)),
        mass_action_events_s={k:a*U for k,a in t.items()},
        attachment_s=sum(t[k]*U for k,row in m["r1_audit"]["reactions"].items()
                         if "SiH3_minus" in row["products"] and row["temperature_axis"]=="Tg"),
        detachment_s=t["detach"]*U,mutual_s=sum(a*U for k,a in t.items() if k.startswith("mutual_")),
        qssa=m["r1_audit"]["h2_plus_qssa"],silane=m["r1_audit"]["higher_silane"],
        witness=m["witness_comparisons"],thermal=m["formation_audit"],checks=si.audit(r)["checks"])


def worker(folder,tag,options):
    seed=options.pop("seed",None)
    external=options.pop("external",False)
    initial=Result.load(folder/(seed+".h5")) if seed else None
    entry=dict(options=options,seed=seed,threads=int(os.environ["OMP_NUM_THREADS"]),tag=tag,certified=False)
    start=time.perf_counter()
    try:
        project=Project.from_template("icp_sih4_ar").set_parameters(chemistry_profile="r1_physical",**options)
        if external:
            import h5py
            data,raw=si.synthetic_dataset(True,qssa=True)
            manifest=CollisionDataset.model_validate(data.model_dump()|dict(origin="user_local",
                       source="https://example.invalid/synthetic-qssa-ci"))
            home=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
            with tempfile.TemporaryDirectory(dir=home) as temp:
                path=Path(temp)/"synthetic.txt";path.write_bytes(raw)
                r=project.with_collision_dataset(manifest,path).solve(initial=initial)
        else:r=project.solve(initial=initial)
        entry.update(seconds=time.perf_counter()-start,peak_MiB=psutil.Process().memory_info().peak_wset/2**20,
            nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),id=r.solution_id(),stats=r.stats,
            assessment=r.assessment,warnings=r.warnings,stages=r.metadata["continuation_stages"],
            initial_hash=r.metadata["effective_initial_hash"],effective_initial=r.metadata["effective_initial"],
            parent_discarded=r.metadata["parent_discarded"],manifest=r.metadata["collision_manifest_sha256"],
            origin=r.metadata["collision_library"]["origin"],data_fidelity=r.metadata["data_fidelity"],
            level=r.metadata["validation_level"],conditions=r.metadata["r1_audit"]["application"])
        entry.update(observations(r))
        file=folder/(tag+".h5")
        r.save(file)
        back=Result.load(file)
        entry["archive"]=back.solution_id()==r.solution_id()
        if external:
            with h5py.File(file) as store:
                paths=[]
                store.visit(paths.append)
                assert not any(k in a.lower() for a in paths for k in ("cross_section","collision_table"))
                assert raw[:100] not in file.read_bytes()
            assert entry["manifest"]==hashlib.sha256(raw).hexdigest()
        if tag in ("A1_P50","E1_6","E2_6"):
            entry.update(provenance=r.metadata["r1_audit"],local_transport=compare_diffusion(r))
        entry["certified"]=bool((r.assessment["converged"] and r.metadata["r1_audit"]["passed"]) and (back.assessment["converged"] and back.metadata["r1_audit"]["passed"])
            and entry["archive"] and all(entry["checks"].values()) and r.stats["c2_peak_bytes"]<=320*2**20
            and not r.assessment["provenance"]["experimentally_validated"])
    except Exception as exc:
        import traceback
        entry.update(error=repr(exc),traceback=traceback.format_exc())
    entry.setdefault("seconds",time.perf_counter()-start)
    print(tag,entry["certified"],round(entry["seconds"],3),entry.get("stats",{}).get("iterations"),
          entry.get("stats",{}).get("deposition_A_min"),entry.get("error",""),flush=True)
    write(folder/(tag+".json"),entry)


def case(folder,tag,threads=6,seed=None,**kw):
    opts=dict(size=SIZE,max_iterations=640)|kw
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"worker",str(folder),tag,
        json.dumps(dict(opts,seed=seed))],cwd=ROOT,check=True,
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS=str(threads),PYTHONHASHSEED=str(threads)))
    return read(folder,tag)


def read(folder,tag):return json.loads((folder/(tag+".json")).read_text(encoding="utf8"))


def grid(folder):
    for mesh,threads in (("E1",6),("E1",1),("E2",6),("E2",1)):
        case(folder,f"{mesh}_{threads}",threads,size=SIZES[mesh])
    if read(folder,"E1_6")["certified"]:
        case(folder,"E2_transfer",size=SIZES["E2"],seed="E1_6")


def matrix(folder,k):
    opts=dict(inlet_bc="total_species_flux" if k[0]=="A" else "fixed_mole_fraction",
              deposition_wall="wafer_and_chamber" if k[1]=="1" else "wafer_only")
    parent=None
    for w in POWERS:
        tag=f"{k}_P{w}"
        res=case(folder,tag,seed=parent,microwave_power=w,**opts)
        if res["certified"]:parent=tag
    if k[0]=="A":
        parent=None
        for x in (.10,.01,.30,.50,.70,.80):
            tag=f"{k}_X{round(100*x)}"
            res=case(folder,tag,seed=parent if x==.01 else None,**opts,**{"gas.SiH4":x})
            if res["certified"]:parent=tag


def sensitivity(folder):
    # Independent perturbations from the common 50 W operating point.
    for tag,change in [("DB",dict(abstraction_rate="de_bleecker")),
                       ("s07",dict(silyl_sticking=.07)),("s11",dict(silyl_sticking=.11)),
                       ("b21",dict(silyl_loss=.21)),("b31",dict(silyl_loss=.31))]:
        case(folder,tag,seed="A1_P50",**change)
    for w in (50,500):
        last=f"A1_P{w}"
        for mt in (25,10,5):
            tag=f"low_{w}_{mt}"
            out=case(folder,tag,pressure=mt*6.6661/50,microwave_power=w,seed=last)
            if out["certified"]:last=tag
    case(folder,"return50",seed="A1_P100",microwave_power=50.)


def ladder(folder):
    for power in (50,500):
        last=f"low_{power}_10"
        for m in (7.5,6,5):
            tag=f"refined_{power}_{m}"
            row=case(folder,tag,pressure=m*6.6661/50,microwave_power=power,seed=last)
            if row["certified"]:last=tag


def logarithmic_slope(a,b):
    if not a["certified"] or not b["certified"]:return None
    return float(np.log(b["stats"]["deposition_A_min"]/a["stats"]["deposition_A_min"])/
                 np.log(b["options"]["microwave_power"]/a["options"]["microwave_power"]))


def mechanisms(row):
    if not row["certified"]:return None
    v=row["mass_action_events_s"]
    g=row["growth_atoms_s"]
    s=row["ledger"]["Si"]
    t=row["stats"]
    return dict(impact_ionization_s=v["impact_0"]+v["impact_1"]+v["impact_10"]+v["qssa_H2"]+v["qssa_SiH4"],
        silane_dissociation_s=sum(v["impact_"+str(i)] for i in (2,3,4)),
        incorporation_s=g,Si2H6_net_s=v["insert"]+v["pair_wall"]-v["disilane_H"],
        abstraction_s=v["H_abstraction"],wall_reemission_s=v["abstract_wall"],
        depletion=row["SiH4_depletion_inventory"],theta_H=row["theta_H"],Si_balance=s["fractions"],
        eta_nominal=s["eta_nominal"],eta_actual=s["eta_actual"],inlet_excess_s=s["diffusion_excess"],
        reverse_kg_s=t["backflow_kg_s"],ion_neutralization_s=row["mutual_s"])


def branch(folder,first,second,rows):
    a,b=rows[first],rows[second]
    distinct=a.get("initial_hash")!=b.get("initial_hash") and not b.get("parent_discarded")
    if not (distinct and a["certified"] and b["certified"]):return dict(checked=False)
    x,y=(Result.load(folder/(tag+".h5")) for tag in (first,second))
    diff=all_fields(x,y)
    return dict(checked=True,distinct_initial_states=distinct,fields=diff,max_relative_L2=max(diff.values()),
                deposition_relative=abs(a["stats"]["deposition_A_min"]/b["stats"]["deposition_A_min"]-1))


def summarize(folder):
    taglist=[f"{k}_P{w}" for k in MATRIX for w in POWERS]+[
        f"{k}_X{round(x*100)}" for k in ("A1","A2") for x in X[:-1]]
    tags=taglist+["DB","s07","s11","b21","b31","external","E1_1","E1_6","E2_6","E2_1","E2_transfer","return50"]
    tags+=[f"low_{w}_{p}" for w in (50,500) for p in (25,10,5)]
    tags+=[f"refined_{w}_{p}" for w in (50,500) for p in (7.5,6,5)]
    trials={t:read(folder,t) for t in tags}
    rows=trials.copy()
    # Preserve all failed attempts. Retrying a record-budget exhaustion
    # does not turn a failed conservation check into a passing one.
    for t in taglist:
        extra=t.replace("_P","_retry")
        if (folder/(extra+".json")).exists():
            attempt=read(folder,extra)
            trials[extra]=attempt
            if rows[t].get("error","").startswith("MemoryError"):rows[t]=attempt
    curves={}
    for key in MATRIX:
        y=[rows[f"{key}_P{w}"] for w in POWERS]
        curves[key]=dict(power_W=POWERS,certified=[r["certified"] for r in y],
            mean_A_min=[r["stats"]["deposition_A_min"] if r["certified"] else None for r in y],
            adjacent_log_slopes=[logarithmic_slope(a,b) for a,b in zip(y,y[1:])],
            contributions=[mechanisms(r) for r in y])
    v=rows["E1_6"];u=rows["E2_6"]
    grid_data={}
    if v["certified"] and u["certified"]:
        grid_data={k:abs(v["stats"][k]/u["stats"][k]-1) for k in
            ["deposition_A_min","ne_avg","Tg_avg","Te_volume_average","SiH3_avg","SiH2_avg","Si_utilization"]}
        grid_data["CV_difference_pp"]=100*abs(v["stats"]["deposition_cv"]-u["stats"]["deposition_cv"])
    cold=branch(folder,"E2_6","E2_transfer",rows)
    returned=branch(folder,"A1_P50","return50",rows)
    # Repeat the formation-energy audit on the stored event extents.
    # This also supports archived samples predating new ATcT entries.
    base=si.mechanism()
    _,lib=si.collision_library(phys.verification_network(base),None,True,physical=True)
    p=Project.from_template("icp_sih4_ar").set_parameters(chemistry_profile="r1_physical").model.parameters
    chemistry,sources,_=phys.compile_physical(base,lib["products"],p,lib)
    for row in trials.values():
        if "thermal" not in row:continue
        # Re-audit stored fields with the current product loader, including
        # all rejected candidates. Never replace a failed utilization test.
        restored=Result.load(folder/(row["tag"]+".h5"))
        row["rechecked"]=si.audit(restored)["checks"]
        # Sum the actual boundary arrays a second time independently of
        # the native mass and element ledgers (outward-positive convention).
        weights=restored.series
        atom_row=chemistry.A[chemistry.elements.index("Si")]
        species={chemistry.gas[i]:float(-sum(weights[f"port_{i}"])) for i in range(6,15)}
        inlet=sum(weights["inlet_flow"])
        atoms=sum(species[chemistry.gas[i]]*atom_row[i]/chemistry.masses[i] for i in range(6,15))
        row["reintegrated"]=dict(species_kg_s=species,Si_atoms_s=atoms,
            relative_mass=abs(sum(species.values())/inlet-1),
            relative_silicon=abs(atoms-row["ledger"]["Si"]["actual"])/max(abs(atoms),1.))
        if restored.solution_id()!=row["id"] or (restored.assessment["converged"] and restored.metadata["r1_audit"]["passed"])!=row["certified"]:
            raise AssertionError("Archive certification mismatch: "+row["tag"])
        old=row["thermal"]
        audit=phys.energy_audit(chemistry,{k:a/U for k,a in row["mass_action_events_s"].items()},
                                old["gross_electronic_loss_W"])
        row["formation_reaudit"]=audit
        row["energy_resolution"]={"original_unassigned_W":old["unassigned_energy_W"],
                                  "updated_unassigned_W":audit["unassigned_energy_W"]}
    accepted=[v for v in trials.values() if v["certified"]]
    failed={k:v.get("error") or [name for name,b in v["checks"].items() if not b]
            for k,v in trials.items() if not v["certified"]}
    require=dict(ports=all(a["reintegrated"]["relative_mass"]<1.e-5 and
                    a["reintegrated"]["relative_silicon"]<1.e-8 for a in accepted),
        archived=all(all(a["rechecked"].values()) for a in accepted),
        threads=v["id"]==rows["E1_1"]["id"] and v["certified"] and rows["E1_1"]["certified"],
        E2_threads=u["id"]==rows["E2_1"]["id"] and u["certified"] and rows["E2_1"]["certified"],
        external=rows["external"]["certified"] and rows["external"]["id"]==rows["A1_P50"]["id"],
        synthetic=all(a["assessment"]["provenance"]["data_source"]=="synthetic_demo"
                and not a["assessment"]["provenance"]["experimentally_validated"] for a in accepted),
        physical_budget=all(a["stats"]["c2_peak_bytes"]<=320*2**20 for a in accepted),
        no_overdraw=all(0<=a["ledger"]["Si"]["eta_actual"]<=1 for a in accepted),
        distinct_start=cold["checked"] and returned["checked"],
        A1_A2=all(rows[t]["certified"] for t in taglist if t.startswith("A")),
        true_feed=all(abs(a["ledger"]["Si"]["actual"]/a["ledger"]["Si"]["nominal"]-1)<1.e-8
                      for k,a in rows.items() if k.startswith("A") and a["certified"]),
        reject_unphysical=all(not a["certified"] for a in trials.values() if a.get("ledger",{}).get("Si",{}).get("eta_actual",0)>1),
        mismatch=all("feed_flux_mismatch" in a["warnings"] for k,a in rows.items() if k.startswith("B")
                     and a["certified"] and a["stats"]["Si_nominal_deviation"]>1.e-3))
    trend={}
    for k in ("A1","A2"):
        order=[rows[k+"_X"+str(round(x*100))] for x in X[:-1]]+[rows[k+"_P50"]]
        trend[k]=dict(fraction_density_ratio=[r["density_ratio"] for r in order],
            growth_increases_with_fraction=bool(np.all(np.diff([r["stats"]["deposition_A_min"] for r in order])>0)),
            density_ratio_increases_with_fraction=bool(np.all(np.diff([r["density_ratio"] for r in order])>0)),
            density_ratio_decreases_with_power=bool(np.all(np.diff([rows[f"{k}_P{w}"]["density_ratio"] for w in POWERS])<0)))
    summary=dict(base="d0262d3b06cfe223f899b2fb5f8360235e8d0de3",comparison_level="L0/L1",
        L2="blocked_missing_dataset",L3="blocked_missing_dataset",reference=phys.COMSOL,trend=trend,
        selected_matrix_attempts={t:rows[t]["tag"] for t in taglist},
        rejected_matrix_points=[t for t in taglist if not rows[t]["certified"]],
        all_operating_points_certified=all(rows[t]["certified"] for t in taglist),
        limitations=["Synthetic electron collision curves except bundled Ar. No data fit.",
        "Reverse flow uses Ar and is flagged. Fixed inlet cases do not represent normal pump operation.",
        "Ratios are separately area-integrated traces, arrivals and incorporation. Slopes use accepted endpoints only.",
        "Concurrent campaigns; timing is descriptive, not an isolated speed benchmark.",
        "thermal and stats retain original snapshots. formation_reaudit uses the complete updated ATcT ion list on the same extents.",
        "Recovery after record-budget failures retains the local Newton knot band. Original failures are kept. No retry can reverse an overdraw rejection.",
        "QSSA validity is a transport diagnostic. Net H can be zero under fixed composition, so gross exchange normalizes the H residual."],
        reaction_sources=sources,matrix=curves,composition={k:[rows[f"{k}_X{round(100*x)}" if x!=.9 else k+"_P50"]["tag"] for x in X] for k in ("A1","A2")},
        conditions=dict(silane_fractions=X,pressure_Pa=6.6661,sccm=5.,mesh_m=SIZE,wall_temperature_K=300.),
        comparisons=dict(E1_E2=grid_data,cold_vs_transfer=cold,return_sweep=returned),
        checks=require,failed_attempts=failed,matrix_certified=sum(rows[t]["certified"] for t in taglist),
        matrix_attempted=len(taglist),cases=trials)
    if (folder/"baseline_comparison.json").exists():summary["legacy"]=read(folder,"baseline_comparison")
    write(OUT,summary)
    print(require,"matrix",summary["matrix_certified"],len(taglist),"failed attempts",list(failed),
          hashlib.sha256(OUT.read_bytes()).hexdigest())
    if not all(require.values()):raise SystemExit(1)


def main(argv):
    group=argv[0] if argv else "all"
    folder=Path(argv[1]) if len(argv)>1 else ROOT/"runs/p2b4b2_tmp"
    if (ROOT/"runs").resolve() not in folder.resolve().parents:raise ValueError("Use a scratch subdirectory of runs")
    folder.mkdir(parents=True,exist_ok=True)
    if group=="worker":return worker(folder,argv[2],json.loads(argv[3]))
    if group in ("grid","all"):grid(folder)
    for k in MATRIX:
        if group in ("all",k):matrix(folder,k)
    if group in ("external","all"):case(folder,"external",external=True)
    if group=="retries":
        # Separate recovery after a memory exception. No selecting by sign.
        for w in (100,350,500):
            if read(folder,f"B2_P{w}").get("error","").startswith("MemoryError"):
                seed="B2_P50"
                if w>100 and (folder/"B2_retry100.json").exists() and read(folder,"B2_retry100")["certified"]:
                    seed="B2_retry100"
                case(folder,f"B2_retry{w}",seed=seed,microwave_power=w,inlet_bc="fixed_mole_fraction",
                     deposition_wall="wafer_only")
    if group in ("sensitivity","all"):sensitivity(folder)
    if group in ("ladder","all"):ladder(folder)
    if group in ("summarize","all"):summarize(folder)


if __name__=="__main__":main(sys.argv[1:])
