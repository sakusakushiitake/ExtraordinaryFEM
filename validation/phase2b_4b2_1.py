"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

C4b-2.1. Run suites seed, 200, 350, 500, flow, summarize or all.
Use a new runs subdirectory. Strict steps start from the saved numerical
candidate even if the one-sided utilization gate rejected it. No rejected
state is ever reported as a certified operating point.
"""
from pathlib import Path
import os
import json
import hashlib
import sys
import subprocess
import time
import traceback
import psutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extraordinaryfem import Project,Result,_core,silane as si,silane_physics as phys
from extraordinaryfem.transport_data import r1_properties
from validation.phase2b_4a2 import SIZES
from validation.phase2b_4b2 import write
OUT=Path(__file__).with_name("phase2b_4b2_1_results.json")
U=6.02214076e23
DEFAULT=dict(size=.005,chemistry_profile="r1_physical",max_iterations=640)
STRICT=dict(tolerance=1.e-9,r1_linear_tolerance=1.e-8)
B2=dict(inlet_bc="fixed_mole_fraction",outlet_backflow_policy="inert_reservoir",deposition_wall="wafer_only")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def worker(folder,label,opts,seed):
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    project=Project.from_template("icp_sih4_ar").set_parameters(**(DEFAULT|opts))
    model=project.model
    initial=Result.load(folder/(seed+".h5")) if seed else None
    manifest,_=si.synthetic_dataset(True,qssa=True)
    t=time.perf_counter()
    d=dict(tag=label,git_head=head,core_pyd_sha256=digest(Path(_core.__file__).read_bytes()),
           model_hash=digest(model.model_dump_json().encode()),parameters=opts,
           collision_manifest_sha256=manifest.sha256,audit_version=phys.AUDIT_VERSION,threads=_core.rate_threads(),
           initial_state=dict(kind="continuation" if seed else "cold",seed=seed,
                solution_id=initial.solution_id() if initial else None,
                certified=initial.convergence["converged"] if initial else None),
           certified=False)
    try:
        if label.endswith("_strict"):
            from extraordinaryfem import power
            mesh=project.mesh()
            raw,meta=si.solve(model,mesh,initial,None,residual_retry=True)
            raw["warnings"].extend(w["code"] for w in project.validate()["warnings"])
            r=Result(model,mesh,raw,meta)
            power.audit(r)
            si.certify(r)
            from extraordinaryfem.project import record_execution
            record_execution(r)
            r.metadata["solution_id"]=r.solution_id()
        else:r=project.solve(initial=initial)
        m=r.metadata;s=r.stats
        d.update(seconds=time.perf_counter()-t,peak_MiB=psutil.Process().memory_info().peak_wset/2**20,
             nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),
             stats=s,id=r.solution_id(),warnings=r.warnings,assessment=r.assessment,
             checks=si.certification(r),ledger=m["ledger"],wafer=m["wafer_deposition"],
             profile=m["effective_parameters"],knudsen=m["knudsen"],channels=m["formation_audit"],
             stages=m["continuation_stages"],limits=m["model_limitations"],
             transport=m["r1_audit"]["transport_assumptions"],higher=m["r1_audit"]["higher_silane"],
             qssa=m["r1_audit"]["h2_plus_qssa"],thermochemistry_complete=m["thermochemistry_complete"],
             resolution_atoms_s=m["utilization_resolution_atoms_s"],
             silicon_species_signed_s={x:s[f"Si_species_signed_s_{i}"] for i,x in enumerate(si.SPECIES) if i},
             rejected_by_gate=sorted(k for k,v in si.certification(r).items() if not v))
        d["initial_state"].update(effective_hash=m["effective_initial_hash"],effective_kind=m["effective_initial"])
        d["silicon_species_sum_s"]=sum(d["silicon_species_signed_s"].values())
        d["silicon_signed_budget_s"]=sum(d["ledger"]["Si"][k] for k in ("wafer","chamber","exhaust"))-d["ledger"]["Si"]["actual"]
        assert m["collision_manifest_sha256"]==manifest.sha256 and m["audit_version"]==phys.AUDIT_VERSION
        back=Result.load(r.save(folder/(label+".h5")))
        assert back.solution_id()==r.solution_id() and back.convergence["converged"]==r.convergence["converged"]
        assert back.assessment["stationary_residual_passed"]==r.assessment["stationary_residual_passed"]
        d["certified"]=bool(r.convergence["converged"])
    except Exception as exc:
        d.update(error=repr(exc),traceback=traceback.format_exc())
    d.setdefault("seconds",time.perf_counter()-t)
    d.setdefault("peak_MiB",psutil.Process().memory_info().peak_wset/2**20)
    print(label,round(d["seconds"],2),d["certified"],d.get("ledger",{}).get("Si",{}).get("eta_actual"),
          d.get("stats",{}).get("element_local_error"),d.get("rejected_by_gate"),d.get("error"),flush=True)
    write(folder/(label+".json"),d)


def case(folder,label,opts,seed="",threads=6):
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"worker",str(folder),label,json.dumps(opts),seed],
        env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(threads)),
        cwd=ROOT,check=True)
    return json.loads((folder/(label+".json")).read_text(encoding="utf8"))


def high(folder,w):
    tag="B2_"+str(w)
    row=case(folder,tag,dict(B2,microwave_power=w),"B2_50")
    if "error" in row:raise RuntimeError(row["error"])
    case(folder,tag+"_strict",dict(B2,microwave_power=w,**STRICT),tag)


def maxwell_stefan(r):
    """Compare like-for-like normal diffusion on actual orthogonal gas faces.

    The MS reference solves for molar fluxes, avoiding divisions by trace X.
    Isothermal/isobaric composition driving only. No fitted thermal diffusion.
    Transported mass flow includes the pressure-stabilization contribution.
    """
    net=si.mechanism().compile()
    prop=r1_properties(net)
    molar=np.array([a.M/1000 for a in prop.records])
    sigma=np.array([a.sigma for a in prop.records])
    epsilon=np.array([a.epsilon for a in prop.records])
    names=si.NEUTRALS
    g=r.model.geometry
    nodes=r.nodes;d=r.series
    ids=np.asarray(r.mesh.kernel.gas_nodes)
    i,j=d["link_i"].astype(int),d["link_j"].astype(int)
    weight=d["link_weight"]
    coords=r.mesh.points[ids];delta=coords[j]-coords[i]
    dx=np.linalg.norm(delta,axis=1)
    area=dx*weight
    if not np.all((weight>0)&(dx>0)&(np.min(abs(delta),axis=1)<1.e-12*dx)):
        raise ValueError("Non-transport link in MS reference")
    mid=.5*(coords[i]+coords[j]);rad,z=mid.T
    T=nodes["Tg"][ids];P=r.model.parameters.pressure
    rho=nodes["rho"][ids];total=nodes["mixture_total_density"][ids]
    n=np.stack([nodes[k][ids] for k in names],axis=1)
    X=n/n.sum(axis=1)[:,None]
    x=.5*(X[i]+X[j]);grad=(X[j]-X[i])/dx[:,None]
    temp=.5*(T[i]+T[j]);c=P/(8.31446261815324*temp)
    y=x*molar;y/=y.sum(axis=1)[:,None]
    # Neutral mass velocity uses only its fraction of barycentric flow.
    wind=d["link_mass"];charged=d["link_charged"]
    neutral=wind*(rho[i]+rho[j])/(total[i]+total[j])
    jc=charged-(wind-neutral)
    adv=y*neutral[:,None]
    correction=-y*jc[:,None]
    sg=np.stack([d[f"link_flux_{k}"] for k in range(6,15)],axis=1)
    diff=sg-adv
    ref=np.empty_like(diff);raw=np.empty_like(diff)
    for begin in range(0,len(i),1024):
        q=slice(begin,begin+1024)
        a=x[q];W=a@molar
        Tq=temp[q,None,None]
        t=Tq/np.sqrt(epsilon[:,None]*epsilon)
        omega=1.06036*t**(-.15610)+.193*np.exp(-.47635*t)+1.03587*np.exp(-1.52996*t)+1.76474*np.exp(-3.89411*t)
        D=1.858e-7*(101325./P)*Tq**1.5*np.sqrt(.001/molar[:,None]+.001/molar)/(
            (.5*(sigma[:,None]+sigma))**2*omega)
        inv=(1.-np.eye(9))/D
        denom=(a[:,None,:]*inv).sum(axis=2)
        matrix=-a[:,:,None]*inv
        ind=np.arange(9)
        matrix[:,ind,ind]=denom
        matrix[:,-1,:]=molar/molar.max()
        rhs=-c[q,None]*grad[q]
        rhs[:,-1]=0.
        ref[q]=np.linalg.solve(matrix,rhs[...,None])[...,0]*molar*area[q,None]
        dm=np.divide(1-y[q],denom,out=D[:,ind,ind].copy(),where=denom>0)
        raw[q]=-dm*c[q,None]*molar*grad[q]*area[q,None]
    # Show closure and discretization separately. All terms below in kg/s.
    projection=-y*raw.sum(axis=1)[:,None]
    mix=raw+projection+correction
    ms=ref+correction
    reaction=nodes["H2_plus_source"][ids]
    inlet=(rad>=g.radius-g.inlet_height)&(z>=g.gap-g.inlet_height)
    wafer=(rad<=g.wafer_radius)&(abs(z)<=g.inlet_height)
    wall=((rad>=g.radius-g.inlet_height)|(z>=g.gap-g.inlet_height)|
          ((rad>g.wafer_radius)&(z<=g.inlet_height)))&~inlet&~wafer
    regions=dict(all=area>0,wafer=wafer,inlet=inlet,wall=wall,
                 reaction=.5*(reaction[i]+reaction[j])>=.5*reaction.max())
    vol=np.asarray(r.mesh.kernel.volumes)
    def divergence(flux):
        return (np.bincount(i,flux,minlength=len(ids))-np.bincount(j,flux,minlength=len(ids)))/vol
    def relative(a,b):
        den=np.linalg.norm(b)
        return float(np.linalg.norm(a-b)/den) if den else None
    def stats(k):
        dv=divergence(diff[:,k]-ms[:,k])
        dm=divergence(mix[:,k]-ms[:,k])
        dr=divergence(ms[:,k])
        out={}
        for key,mask in regions.items():
            A=area[mask];surface=A.sum()
            if surface==0:
                out[key]=None
                continue
            vertices=np.unique(np.r_[i[mask],j[mask]])
            def flux(a):return a[mask,k]/A
            b=flux(ms);u=flux(diff);v=flux(mix)
            def flip(a):
                return float(A[(a*b<0)&(np.minimum(abs(a),abs(b))>1.e-18)].sum()/surface)
            def integral(a):return float(abs(a[mask,k]).sum())
            out[key]=dict(area_fraction_SG_reversed=flip(u),area_fraction_mixture_reversed=flip(v),
                MS_absolute_kg_s=integral(ms),SG_absolute_kg_s=integral(diff),mixture_absolute_kg_s=integral(mix),
                convection_absolute_kg_s=integral(adv),raw_absolute_kg_s=integral(raw),
                neutral_projection_absolute_kg_s=integral(projection),charge_correction_absolute_kg_s=integral(correction),
                SG_remainder_absolute_kg_s=integral(diff-mix),max_abs_flux_error_kg_m2_s=float(max(abs(u-b))),
                area_weighted_mean_absolute_error_kg_m2_s=float(A@abs(u-b)/surface),
                relative_SG_L2=relative(np.sqrt(A)*u,np.sqrt(A)*b),
                relative_mixture_L2=relative(np.sqrt(A)*v,np.sqrt(A)*b),
                divergence_volume_L1_kg_s=float(vol[vertices]@abs(dv[vertices])),
                divergence_mixture_L1_kg_s=float(vol[vertices]@abs(dm[vertices])),
                divergence_reference_L1_kg_s=float(vol[vertices]@abs(dr[vertices])),
                divergence_max_kg_m3_s=float(max(abs(dv[vertices]))))
        return out
    return dict(faces=len(i),components=list(names),sign_floor_kg_m2_s=1.e-18,
        scope="Nine neutrals. Composition gradients only. Actual SG minus common face advection vs MS and mixture average with charged mass correction.",
        region_rule="9 mm patches; reaction = H2 ionization >= half peak; divergence uses all links incident on selected cells",
        regions={k:dict(area_m2=float(area[v].sum()),faces=int(v.sum())) for k,v in regions.items()},
        max_mass_defect_kg_s={k:float(max(abs(a.sum(axis=1)+jc))) for k,a in
                              [("SG",diff),("MS",ms),("mixture",mix)]},
        species={k:stats(a) for a,k in enumerate(names)})


def summarize(folder):
    labels=["A1_50","B1_50","B1_reject","B2_50","x10","x01","E1","E1_one","E2"]
    labels+=[f"{k}_{w}" for k in ("A1","B1") for w in (100,200,350,500)]
    labels+=[f"B2_{w}{post}" for w in (200,350,500) for post in ("","_strict")]
    trials={};ms={};comparison={}
    def read(path):
        d=json.loads(path.read_text(encoding="utf8"))
        assert all(d[k] for k in ("git_head","core_pyd_sha256","model_hash","collision_manifest_sha256",
                                  "audit_version","threads","initial_state"))
        return d
    library,meta=si.collision_library(phys.verification_network(si.mechanism()),None,True,physical=True)
    catalogue=meta["products"]
    roles=si.loss_roles(list(catalogue),{f"{b.target}/{b.index}":b.multiplicity for b in library},catalogue)
    for k in labels:
        trial=trials[k]=read(folder/(k+".json"))
        if trial.get("error"):continue
        r=Result.load(folder/(k+".h5"))
        assert r.solution_id()==trial["id"] and r.convergence["converged"]==trial["certified"]
        assert meta["sha256"]==trial["collision_manifest_sha256"]
        phys.group_channels(trial["channels"],roles)
        trial["assessment"]=r.assessment
        trial["profile"]=si.effective_parameters(r.model)
        trial["checks"]=si.certification(r)
        trial["rejected_by_gate"]=[name for name,v in trial["checks"].items() if not v]
        if k in ("E1","E2","A1_50","B1_50"):ms[k]=maxwell_stefan(r)
    for w in (200,350,500):
        a,b=(trials["B2_"+str(w)+tag] for tag in ("","_strict"))
        if "error" in a or "error" in b:continue
        comparison[w]=dict(
            tolerances=[[v["profile"]["driver_tol"],v["profile"]["r1_linear_tolerance"]] for v in (a,b)],
            signed_species_Si_s=[v["silicon_species_sum_s"] for v in (a,b)],
            net_budget_Si_s=[v["silicon_signed_budget_s"] for v in (a,b)],
            eta_actual=[v["ledger"]["Si"]["eta_actual"] for v in (a,b)],
            resolution_atoms_s=[v["resolution_atoms_s"] for v in (a,b)],
            strict_pass=[v["assessment"]["strict_utilization_passed"] for v in (a,b)],
            resolved=[v["assessment"]["utilization_bound_resolved"] for v in (a,b)])
    measured=[v for v in trials.values() if not v.get("error")]
    eligible=[v for v in measured if v["certified"]]
    counts=dict(trials=len(labels),stationary=sum(v["assessment"]["stationary_residual_passed"] for v in measured),
                numerically_certified=len(eligible),operating_points=sum(v["assessment"]["operating_point_valid"] for v in measured))
    def quality(rows):
        return dict(n=len(rows),qssa_valid=sum(r["qssa"]["valid"] is True for r in rows),
            no_higher_silane_warning=sum(not r["higher"]["higher_silane_model_incomplete"] for r in rows),
            thermochemistry_complete=sum(r["thermochemistry_complete"] for r in rows),
            experimentally_validated=sum(r["assessment"]["experimentally_validated"] for r in rows),
            recommendation_eligible=sum(r["assessment"]["recommendation_eligible"] for r in rows))
    checks=dict(completed=len(measured)==len(trials),
        E1_bits=trials["E1"]["id"]==trials["E1_one"]["id"],stationarity=counts["stationary"]==len(labels),
        local_elements=all(v["assessment"]["element_balance_passed"] for v in measured),
        projected_species=all(abs(v["silicon_species_sum_s"]-v["silicon_signed_budget_s"])<
               1.e-10*v["ledger"]["Si"]["gross_inlet"] for v in measured),
        same_sg=len({v["profile"]["internal_SG"] for v in measured})==1,
        backflow=not trials["B1_reject"]["certified"] and trials["B1_50"]["certified"],
        actual_flow=all(v["stats"]["gas_re"]>0 and v["stats"]["flow_mass_error"]<1.e-6 for v in measured),
        strict_steps=len(comparison)==3 and all(b["tolerances"][1][i]<b["tolerances"][0][i]
                for b in comparison.values() for i in (0,1)),
        no_invalid_operating_point=all(not v["assessment"]["operating_point_valid"] for k,v in trials.items()
               if k.startswith("B") and not v.get("error")),
        overdraw_rejected=all("silicon_budget" in v["warnings"] and not v["certified"] for v in measured
                              if v["ledger"]["Si"]["eta_actual"]>1),
        energy=all(v["channels"]["channel_balance"]<1.e-10 for v in measured),
        C2=all(v["stats"]["c2_peak_bytes"]<=320*2**20 for v in measured),
        ms=all(len(v["components"])==9 and max(v["max_mass_defect_kg_s"].values())<1.e-14 for v in ms.values()))
    out=dict(protocol="C4b-2.1, 50 mTorr, 5 SCCM. A and B use the same correction-velocity SG operator. "
        "Concurrent runs. Strict continuation of numerical candidates is not a product-design approval.",
        provenance="model_hash: SHA-256(model_dump_json), initial_state.solution_id: parent content digest",
        summary=counts,quality_all=quality(measured),quality_certified=quality(eligible),checks=checks,
        convergence_ladder=comparison,maxwell_stefan=ms,trials=trials,
        development_failures={file.stem:read(file) for file in sorted(folder.glob("*_guard.json"))})
    write(OUT,out)
    print(counts,quality(eligible),checks,digest(OUT.read_bytes()))
    if not all(checks.values()):raise SystemExit(1)


def main(argv):
    group=argv[0] if argv else "all"
    folder=Path(argv[1]) if len(argv)>1 else ROOT/"runs/p421_tmp"
    if (ROOT/"runs").resolve() not in folder.resolve().parents:raise ValueError("Use an isolated runs directory")
    folder.mkdir(parents=True,exist_ok=True)
    if group=="worker":return worker(folder,argv[2],json.loads(argv[3]),argv[4])
    if group.startswith("strict"):
        w=int(group[6:])
        return case(folder,f"B2_{w}_strict",dict(B2,microwave_power=w,**STRICT),f"B2_{w}")
    if group in ("all","seed"):case(folder,"B2_50",B2)
    for w in (200,350,500):
        if group in ("all",str(w)):high(folder,w)
    if group in ("all","flow"):
        case(folder,"A1_50",{})
        case(folder,"B1_50",dict(B2,deposition_wall="wafer_and_chamber"))
        case(folder,"E1",dict(size=SIZES["E1"]))
        case(folder,"E2",dict(size=SIZES["E2"]))
    for mode in ("A1","B1"):
        if group in ("all",mode):
            parent=mode+"_50"
            for power in (100,200,350,500):
                tag=mode+"_"+str(power)
                opts={} if mode=="A1" else dict(B2,deposition_wall="wafer_and_chamber")
                row=case(folder,tag,dict(opts,microwave_power=power),parent)
                if row["certified"]:parent=tag
    if group in ("all","threads"):case(folder,"E1_one",dict(size=SIZES["E1"]),threads=1)
    if group in ("all","controls"):
        case(folder,"B1_reject",dict(inlet_bc="fixed_mole_fraction"))
        case(folder,"x10",{"gas.SiH4":.10})
        case(folder,"x01",{"gas.SiH4":.01},"x10")
    if group in ("all","summarize"):summarize(folder)


if __name__=="__main__":main(sys.argv[1:])
