"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Conservative R1 sensitivity campaign, synthetic electron data only.
Run 'seed' before transport/accuracy cases. Use a clean runs subfolder.
"""
import sys
import json
import hashlib
import time
import os
from pathlib import Path
import subprocess
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extraordinaryfem import Project,Result,silane as si,_core
from extraordinaryfem.transport_data import R,r1_properties
from validation.phase2b_4c1 import identity,snapshot,compare_fields,SIZES
from validation.phase2b_4b2 import write
OUT=Path(__file__).with_name("phase2b_4c2_results.json")
U=6.02214076e23
MS="maxwell_stefan"
PRECISE=dict(anderson=2,tolerance=1.e-8,r1_linear_tolerance=1.e-7)
BASE=dict(size=.005,max_iterations=900,chemistry_profile="r1_physical",h2_plus_model="explicit")
PRESSURES=[6.6661,26.7,100.,300.]


def read(folder,key):
    return json.loads((folder/(key+".json")).read_text(encoding="utf8"))


def worker(folder,label,parameters,seed):
    p=Project.from_template("icp_sih4_ar").set_parameters(**(BASE|parameters))
    initial=Result.load(folder/(seed+".h5")) if seed else None
    if initial is not None and not (initial.assessment["converged"] and initial.metadata["r1_audit"]["passed"]):raise ValueError("Rejected seed")
    entry=identity(p)|dict(tag=label,options=parameters,seed=seed,converged=False,
                            parent=initial.solution_id() if initial else None,
                            collision_manifest_sha256=si.synthetic_dataset(True,qssa=True)[0].sha256)
    trace=[]
    def progress(i,s):
        trace.append(dict(iteration=i,**{k:s[k] for k in ("residual","species_error","neutral_residual",
            "poisson_error","current_error","energy_local_residual","element_error","gas_energy_error",
            "flow_update","alpha_s_max","step","linear_defect","continuation_power") if k in s}))
    start=time.perf_counter()
    try:
        r=p.solve(initial=initial,progress=progress)
        entry.update(seconds=time.perf_counter()-start,peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
        entry.update(snapshot(r))
        m=r.metadata;f=r.surface;w=f["patch"]==2
        weights=f["area"][w]
        def wafer(k):return float(np.average(f[k][w],weights=weights))
        ids=r.mesh.kernel.gas_nodes
        entry.update(higher=m["r1_audit"]["higher_silane"],wafer=m["wafer_deposition"],film=m["film"],
            surface=m["r1_audit"]["surface_policy"],knudsen=m["knudsen"],power=r.power_ledger,
            rate_key=m["chemistry_digest"],parameters=m["effective_parameters"],
            arrivals={k:wafer(k+"_flux") for k in ("SiH3","SiH2","H")},
            density={k:r.stats[k+"_avg"] for k in si.NEUTRALS},
            thermal=dict(min_K=float(min(r.nodes["Tg"][ids])),max_K=r.stats["Tg_max"],
                         mean_K=r.stats["Tg_avg"],wafer_theta=wafer("theta_H_ads")),
            site_events_s={k:v*6.02214076e23 for k,v in m["extent_mol_s"].items()},
            discharge_state=m["discharge_state"])
        b=Result.load(r.save(folder/(label+".h5")))
        entry["archived"]=b.solution_id()==r.solution_id() and b.convergence==r.convergence
    except Exception as exc:
        entry.update(error=repr(exc),converged=False)
    entry.update(iterations_seen=len(trace),tail=trace[-8:])
    entry.setdefault("seconds",time.perf_counter()-start)
    entry.setdefault("peak_MiB",psutil.Process().memory_info().peak_wset/2**20)
    print(label,entry["converged"],round(entry["seconds"],3),round(entry["peak_MiB"],1),len(trace),
          entry.get("observables",{}).get("deposition_A_min"),entry.get("error",""),flush=True)
    write(folder/(label+".json"),entry)


def sample(folder,label,threads=6,seed="",**kw):
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"worker",str(folder),label,json.dumps(kw),seed or ""],
        cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS=str(threads),PYTHONHASHSEED=str(threads)),
        check=True)
    return read(folder,label)


def ms_checks():
    """FP64 NumPy reference with an independent velocity-based formulation."""
    tp=r1_properties(si.mechanism().compile())
    M=np.array([a.M/1000. for a in tp.records])
    T=360.;P=6.6661
    x=np.array([.2,.01,.23,.02,.04,.01,.3,.03,.16])
    direction=np.array([.1,-.01,-.06,.02,-.03,.01,.04,-.03,-.04])
    left=x+.1*direction;right=x-.1*direction
    dleft=direction[::-1];dright=direction
    weight=.08
    cw=weight*P/(R*T)
    D=np.array(tp.properties(T,P,x)["binary"])
    zero=np.zeros_like(x)
    def evaluate(l,r,flow=3.e-7,charge=8.e-9,coeff=D):
        return _core.ms_face(l,r,M,coeff,cw,flow,charge,dleft,dright,zero_flow)
    zero_flow=1.e-7
    y=x*M/(x@M)
    # Use independent scalar CE coefficients in the friction reference.
    ref=tp.maxwell_stefan(T,P,x,right-left)*weight+y*(3.e-7-8.e-9)
    solved=evaluate(left,right)
    observed=np.array(solved["flux"])
    def shifted(t):
        return np.array(evaluate(left+t*dleft,right+t*dright,3.e-7+t*zero_flow)["flux"])
    h=1.e-5
    fd=(shifted(h)-shifted(-h))/(2*h)
    rev=np.array(evaluate(right,left,-3.e-7,-8.e-9)["flux"])
    common=.31
    exact=cw*common*(M*(left-right)-y*(M@(left-right)))
    same=np.array(evaluate(left,right,0.,0.,np.full(81,common))["flux"])
    pure=zero.copy();pure[2]=1.
    pure_flux=max(abs(np.array(evaluate(pure,pure,0.,0.)["flux"])))
    dilute=zero.copy();dilute[0]=.9;dilute[2]=.1
    b=np.array(evaluate(pure,dilute,0.,0.)["flux"])
    def relative(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    return dict(reference=ref,computed=observed,relative=relative(observed,ref),
         derivative=relative(fd,np.array(solved["jvp"])),antisymmetry=relative(observed,-rev),
         mass=abs(sum(observed)+8.e-9-3.e-7)/sum(abs(observed)),
         common=relative(same,exact),pure=pure_flux,absent=float(max(abs(np.delete(b,[0,2])))),
         binary=abs(b[0]+b[2])/abs(b[0]))


def fields(folder,key):
    return Result.load(folder/(key+".h5"))


def ms_reference(r):
    """Frozen-state 9-species friction system, independent NumPy assembly.
    Same gas state, no trace mole-fraction divisions.
    """
    t=r.series;mesh=r.mesh
    ids=np.asarray(mesh.kernel.gas_nodes)
    i,j=t["link_i"].astype(int),t["link_j"].astype(int)
    w=t["link_weight"]
    area=w*np.linalg.norm(mesh.points[ids[j]]-mesh.points[ids[i]],axis=1)
    # The primary unknown is Y. Recover the *same* double-precision
    # traces; normalizing rounded output densities again loses digits
    # of the nearly constant H2 difference on the finest faces.
    lookup={v:int(k.split("_")[-1]) for k,v in r.metadata["link_species"].items()}
    atoms=si.mechanism().compile()
    mass=np.array([atoms.masses[atoms.gas.index(k)] for k in si.NEUTRALS])
    Ynode=np.array([r.nodes[f"Y{lookup[k]}"][ids] for k in si.NEUTRALS]).T
    mean=1./sum(Ynode[:,k]/mass[k] for k in range(len(mass)))
    x=Ynode*(mean[:,None]/mass)
    T=r.nodes["Tg"][ids];p=r.model.parameters.pressure
    rows=r1_properties(si.mechanism().compile()).records
    M=np.array([z.M for z in rows])*.001
    diameter=np.array([z.sigma for z in rows])
    epsilon=np.array([z.epsilon for z in rows])
    ref=np.empty((len(i),len(M)))
    Y=np.empty_like(ref)
    for k in range(0,len(i),512):
        sl=slice(k,k+512)
        a,b=x[i[sl]],x[j[sl]]
        m=(a+b)*.5
        mid=.5*(T[i[sl]]+T[j[sl]])
        u=mid[:,None,None]/np.sqrt(epsilon[:,None]*epsilon)
        omega=1.06036*u**(-.1561)+.193*np.exp(-.47635*u)+1.03587*np.exp(-1.52996*u)+1.76474*np.exp(-3.89411*u)
        D=.001858*mid[:,None,None]**1.5*np.sqrt(.001/M[:,None]+.001/M)*1.e-4/(
              ((diameter[:,None]+diameter)*.5)**2*omega*(p/101325.))
        # Rank-one augmentation of the singular operator imposes zero
        # diffusive mass independently of the native pivot-row replacement.
        inv=1./D
        A=-m[:,:,None]*inv
        ix=np.arange(len(M))
        A[:,ix,ix]+=(m[:,None,:]*inv).sum(axis=2)
        A+=m[:,:,None]*M[None,None,:]/M.max()
        rhs=p/(R*mid[:,None])*w[sl,None]*(a-b)
        # The driving forces have one dependent entry since sum X=1.
        # Enforce this identity before solving the augmented system.
        anchor=np.argmax(m,axis=1)
        ii=np.arange(len(m))
        rhs[ii,anchor]=0.
        rhs[ii,anchor]=-rhs.sum(axis=1)
        J=np.linalg.solve(A,rhs[...,None])[...,0]
        Y[sl]=m*M/(m@M)[:,None]
        ref[sl]=J*M+Y[sl]*(t["link_mass"]-t["link_charged"])[sl,None]
    fields={v:k for k,v in r.metadata["link_species"].items()}
    native=np.array([t[fields[k]] for k in si.NEUTRALS]).T
    rho=r.nodes["rho"][ids];total=r.nodes["mixture_total_density"][ids]
    adv=Y*(t["link_mass"]*(rho[i]+rho[j])/(total[i]+total[j]))[:,None]
    rel=lambda v,u:float(np.linalg.norm(v/np.sqrt(area))/np.linalg.norm(u/np.sqrt(area)))
    return dict(relative_all_flows=float(np.linalg.norm(ref-native)/np.linalg.norm(ref)),
        relative_diffusion={k:rel(ref[:,s]-native[:,s],ref[:,s]-adv[:,s]) for s,k in enumerate(si.NEUTRALS)},
        reference="MS evaluated at this same stored state")


def flow_comparison(folder,tag):
    a,b=[fields(folder,tag+"_"+name) for name in ("CE","MS")]
    if not ((a.assessment["converged"] and a.metadata["r1_audit"]["passed"]) and (b.assessment["converged"] and b.metadata["r1_audit"]["passed"]) and a.mesh.digest==b.mesh.digest):
        raise ValueError("Compare only certified solutions on identical grids")
    ids=np.asarray(a.mesh.kernel.gas_nodes)
    vol=np.asarray(a.mesh.kernel.volumes)
    f=a.series
    i,j=[f["link_"+k].astype(int) for k in ("i","j")]
    for k in ("link_i","link_j","link_weight"):
        if not np.array_equal(f[k],b.series[k]):raise ValueError("Different active faces")
    area=f["link_weight"]*np.linalg.norm(a.mesh.points[ids[i]]-a.mesh.points[ids[j]],axis=1)
    if min(area)<=0:raise ValueError("Inactive transport face")
    def split(r):
        # Subtract the neutral share of mass advection, retaining the
        # mixture-average or MS correction due to the charged relative flow.
        y=np.stack([r.nodes[k][ids] for k in si.NEUTRALS],axis=1)
        x=y/y.sum(axis=1,keepdims=True)
        net=si.mechanism().compile()
        masses=np.array([net.masses[net.gas.index(k)] for k in si.NEUTRALS])
        frac=(x[i]+x[j])*masses
        frac/=frac.sum(axis=1,keepdims=True)
        rho=r.nodes["rho"][ids];total=r.nodes["mixture_total_density"][ids]
        speed=r.series["link_mass"]*(rho[i]+rho[j])/(total[i]+total[j])
        table={v:k for k,v in r.metadata["link_species"].items()}
        raw=np.stack([r.series[table[k]] for k in si.NEUTRALS],axis=1)
        return raw,raw-frac*speed[:,None]
    fa,da=split(a);fb,db=split(b)
    def relative(x,y,w):
        n=w@(x*x)
        return float(np.sqrt((w@((y-x)**2))/n)) if n>0 else None
    density={};flux={}
    for k,name in enumerate(si.NEUTRALS):
        density[name]=relative(a.nodes[name][ids],b.nodes[name][ids],vol)
        u,v=da[:,k]/area,db[:,k]/area
        flip=(u*v<0)&(np.minimum(abs(u),abs(v))>1.e-18)
        flux[name]=dict(total_L2=relative(fa[:,k]/area,fb[:,k]/area,area),diffusive_L2=relative(u,v,area),
             CE_abs_kg_s=float(abs(da[:,k]).sum()),MS_abs_kg_s=float(abs(db[:,k]).sum()),
             opposite_area_fraction=float(area[flip].sum()/area.sum()),
             mean_abs_change_kg_m2_s=float(area@abs(v-u)/area.sum()))
    def ratios(r):
        w=r.series["area"]
        v={k:float(w@r.series[k+"_flux"]/w.sum()) for k in ("SiH3","SiH2","H")}
        return v|dict(SiH3_SiH2=v["SiH3"]/v["SiH2"],H_SiH3=v["H"]/v["SiH3"])
    return dict(at_CE_state=ms_reference(a),at_MS_state=ms_reference(b),faces=len(i),density_L2=density,flux=flux,arrivals_CE=ratios(a),arrivals_MS=ratios(b),
        sign_floor_kg_m2_s=1.e-18,relative_to="CE",deposition_change=b.stats["deposition_A_min"]/a.stats["deposition_A_min"]-1.,
        delta_CV_pp=100*(b.stats["deposition_cv"]-a.stats["deposition_cv"]),
        utilization_change=b.stats["Si_utilization"]/a.stats["Si_utilization"]-1.)


def thermal_comparison(folder,base,test):
    a,b=fields(folder,base),fields(folder,test)
    ids=a.mesh.kernel.gas_nodes
    v=np.asarray(a.mesh.kernel.volumes)
    def change(k):
        x,y=a.nodes[k][ids],b.nodes[k][ids]
        return dict(L2=float(np.sqrt(v@((x-y)**2)/(v@(x*x)))),max_abs=float(max(abs(x-y))))
    return {k:change(k) for k in ("Tg","rho","SiH3","SiH4","H2","Si2H6")}|dict(
            delta_max_K=b.stats["Tg_max"]-a.stats["Tg_max"],
            deposition_change=b.stats["deposition_A_min"]/a.stats["deposition_A_min"]-1.,
            delta_CV_pp=100*(b.stats["deposition_cv"]-a.stats["deposition_cv"]))


def branch_audit(r):
    policy=r.metadata["r1_audit"]["surface_policy"]
    f=r.surface;m=r.metadata["extent_mol_s"]
    imp=f["area"]@f["SiH3_flux"]
    active=(f["patch"]==2) if r.model.parameters.deposition_wall=="wafer_only" else np.ones(len(f["patch"]),bool)
    expected=f["area"][active]@f["SiH3_flux"][active]*policy["s"]
    grown=f["area"]@f[next(k for k,v in r.metadata["surface_growth_species"].items() if v=="SiH3")]
    absorbed=U*m["abstract_wall"]
    paired=2.*U*m["pair_wall"]
    return dict(incident_s=imp,incorporation_s=grown,abstraction_s=absorbed,paired_particles_s=paired,
       non_growth_error=abs((absorbed+paired)/imp-(policy["beta"]-policy["s"])),
       incorporation_error=abs(grown-expected)/imp,reflection_on_active=1-policy["beta"],
       inactive_rule="growth channel reflects")


def cold_limit(r):
    """Independently recover the lowest accessible hot-arc knot at coldest node."""
    from extraordinaryfem import silane_physics as ph
    p=r.model.parameters
    net=ph.verification_network(si.mechanism())
    blocks,lib=si.collision_library(net,None,True,physical=True,bins=p.energy_cells)
    products=lib.pop("products")
    net,_,_=ph.compile_physical(si.mechanism(),products,p,lib)
    cache=si.SilaneCache(p,net,blocks,lib["manifest_digest"],products)
    active=r.metadata["active_collision_partners"]
    if len(active)>3:
        cache.promote_next=list(active[3:]);cache.promote()
    ids=r.mesh.kernel.gas_nodes;idx=ids[np.argmin(r.nodes["Te"][ids])]
    t=r.nodes["Te"][idx]
    n={k:r.nodes[k][idx] for k in si.NEUTRALS}
    tail=[k for k in n if k not in ("Ar","SiH4")]
    rest=sum(n[k] for k in tail)
    v=n["SiH4"]+rest
    point=[n["Ar"]/(n["Ar"]+v),n["SiH4"]/v,r.nodes["Tg"][idx]]
    for k in cache.extra:
        mass=sum(n[j] for j in tail)
        point.append(n[k]/mass if mass else 0.)
        tail.remove(k)
    req=_core.moment_requests(cache.axes,[point+[t,t]])
    cache.prepare_icp(req)
    lower=max(cache.records[0,tuple(q[:-2])].knots[0] for q in req)
    return dict(T_eV=t,energy_cell_limit_eV=120./(3.*p.energy_cells),hot_arc_lower_eV=lower,
                remaining_margin_eV=t-lower,native_scan_min_Td=p.r1_min_field_td,rz=r.mesh.points[idx])


def legacy(d):
    # Archived solution hashes measured on the clean cfc7b9f checkout
    # with 6 threads, AVX2/MinGW and .009 m template mesh.
    expected=dict(reference="2a8db163c49063e5a3cca2c30ef905eaf8061050248b96c36cc2b7c9fe65ce32",
        qssa="e67136d6a238a2110d61b1457255e7c145273ba028193088366d0a1723ea4426",
        explicit="01cca2ba555460fde072dadcdf8434ed4450fef8102ab5bce3dca8ebce9702bc")
    rows={}
    for name,before in expected.items():
        kw={} if name=="reference" else dict(chemistry_profile="r1_physical",h2_plus_model=name)
        p=Project.from_template("icp_sih4_ar").set_parameters(size=.009,**kw)
        r=p.solve()
        rows[name]=identity(p)|dict(before=before,after=r.solution_id(),same=r.solution_id()==before,
                                    converged=(r.assessment["converged"] and r.metadata["r1_audit"]["passed"]))
    write(d/"compatibility.json",rows)


def summarize(d):
    required=["A1_CE","A1_MS","X10_CE","X10_MS","P500_CE","P500_MS","A2_CE",
        "E1_CE","E2_CE","E1_MS","E2_MS","MS_one","E2_MS_one","heat50","heat100","P500_heat100",
        "slip","jump","both","film","stop_mixed","stop_krylov","transfer_mixed","transfer_krylov"]
    required.extend(tag+"_"+branch for tag in ("A1","A2","P500") for branch in ("all_abstraction","all_recombination"))
    probes=sorted(t.stem for t in d.glob("*.json") if t.stem.startswith(("p","corner","step","fine","extend","dense","ladder","signed")))
    cases={tag:read(d,tag) for tag in required+probes}
    for tag,row in cases.items():
        assert row["git_head"] and row["core_pyd_sha256"] and row["model_hash"]
        if "error" in row:continue
        r=fields(d,tag)
        assert r.solution_id()==row["solution_id"] and (r.assessment["converged"] and r.metadata["r1_audit"]["passed"])==row["converged"]
        row["archived"]=True
        row["initialization"]={key:r.metadata[key] for key in
            ("requested_initial","effective_initial","effective_initial_hash","parent_discarded","branch_independent")}
        row["checks"]=si.audit(r)["checks"]
        if row["converged"]:row["surface_balance"]=branch_audit(r)
        if tag in probes:
            if tag in ("fine110.0","extend160.0","dense180.0","dense1920_160.0","dense1920_175.0","dense1920_300.0") or tag.startswith(("ladder","signed")):
                try:
                    row["cold_limit"]=cold_limit(r)
                except (ValueError, RuntimeError) as exc:
                    if row["converged"]:raise
                    row["cold_limit_error"]=str(exc)
            idx=r.mesh.kernel.gas_nodes
            i=idx[np.argmin(r.nodes["potential"][idx])]
            row["lowest_potential"]=dict(V=r.nodes["potential"][i],rz_m=r.mesh.points[i],
                window_drop_V=r.nodes['window_drop'][i],ground_drop_V=r.nodes['ground_drop'][i],
                minimum_ne_m3=float(min(r.nodes["ne"][idx])),step_failed=bool(r.stats.get("step_failed")))

            i=idx[np.argmin(r.nodes["Te"][idx])]
            row["sheath_min_V"]=float(min(r.surface["drop"]))
            row["lowest_Te"]=dict(eV=r.nodes["Te"][i],rz_m=r.mesh.points[i])
            ends=np.asarray(idx)[np.array([r.series[k] for k in ("link_i","link_j")],dtype=int)]
            delta=np.abs(np.diff(r.nodes["alpha"][ends],axis=0))[0]
            row["negative_ion_front"]=dict(max_alpha=float(max(r.nodes["alpha"][idx])),
                max_alpha_jump=delta.max(),largest_jump_link_m=r.mesh.points[ends[:,delta.argmax()]],
                alpha_ge_one_nodes=int(np.sum(r.nodes["alpha"][idx]>=1.)),
                anderson_resets=r.stats.get("anderson_resets"))
            row["depleted_ions"]={}
            for ion in (*si.IONS,"H2_plus"):
                i=idx[np.argmin(r.nodes[ion][idx])]
                row["depleted_ions"][ion]=dict(minimum_m3=r.nodes[ion][i],rz_m=r.mesh.points[i])
    coupled={t:flow_comparison(d,t) for t in ("A1","X10","P500","E1","E2")}
    temp={name:thermal_comparison(d,"P500_CE" if name.startswith("P500") else "A1_CE",name)
        for name in ("heat50","heat100","P500_heat100","slip","jump","both")}
    unit=ms_checks()
    certified=[r for r in cases.values() if r["converged"]]
    profile={t:compare_fields(d,t+"_krylov",t+"_mixed") for t in ("transfer","stop")}
    checks=dict(replay_MS=all(v["at_MS_state"]["relative_all_flows"]<1.e-12 for v in coupled.values()),
        required=all(cases[k]["converged"] and cases[k].get("archived") and
                    all(cases[k]["checks"].values()) for k in required),
        independent_MS=unit["relative"]<1.e-12 and unit["common"]<1.e-12,
        zero=max(unit[k] for k in ("pure","absent","binary"))<1.e-13,
        jvp=unit["derivative"]<1.e-6,antisymmetry=max(unit["mass"],unit["antisymmetry"])<1.e-13,
        threads=all(cases[k]["solution_id"]==cases[j]["solution_id"] for k,j in
                    (("MS_one","A1_MS"),("E2_MS_one","E2_MS"))),
        branches=all(max(r["surface_balance"]["incorporation_error"],r["surface_balance"]["non_growth_error"])<1.e-12
                     for r in certified),
        thermal=all(abs(r["energy"]["thermalized_W"]-r["energy"]["transfer_fraction"]*r["energy"]["unassigned_energy_W"])<1.e-8
                    for r in certified),
        projected=all(max(r["statistics"][k] for k in ("mass_error","element_local_error","element_error"))<1.e-5
                      for r in certified),
        initial_states=all(cases[tag+"_mixed"]["initial_hash"]==cases[tag+"_krylov"]["initial_hash"]
            and all(not cases[tag+"_"+solver]["initialization"]["parent_discarded"] for solver in ("mixed","krylov"))
            for tag in ("stop","transfer")),
        transfer_precision=profile["transfer"]["physical_pass"] and profile["transfer"]["both_certified"],
        disilane=all(r["higher"]["disilane_balance_relative"]<1.e-5 for r in certified),
        C2=all(r["statistics"]["c2_peak_bytes"]<=320*2**20 for r in certified))
    stats=dict(required=len(required),required_certified=sum(cases[t]["converged"] for t in required),
              total=len(cases),certified=len(certified),failed=[k for k,v in cases.items() if not v["converged"]],
              highest_certified_Pa=max([r["options"].get("pressure",6.6661) for r in certified]),
              no_higher_silane_warning=sum(not r["higher"]["higher_silane_model_incomplete"] for r in certified),
              thermochemistry_complete=sum(r["energy"]["thermochemistry_complete"] for r in certified),
              experimentally_validated=sum(r["assessment"]["provenance"]["experimentally_validated"] for r in certified))
    stats.update(pressure_attempts=len(probes),pressure_certified=sum(cases[k]["converged"] for k in probes),
        pressure_exceptions=sum("error" in cases[k] for k in probes),
        peak_C2_MiB=max(r["statistics"]["c2_peak_bytes"] for r in certified)/2**20,
        mixed_vs_FP64={k:{name:v[name] for name in ("max_physical","max_all","physical_pass","all_pass")}
                       for k,v in profile.items()})
    out=dict(health=stats,checks=checks,MS=unit,transport=coupled,sensitivities=temp,precision=profile,cases=cases,
        builds={sha:[key for key,row in cases.items() if row["core_pyd_sha256"]==sha]
                for sha in sorted({r["core_pyd_sha256"] for r in cases.values()})},
        scope="R1-physical with synthetic collision data, L0/L1 only. Concurrent runs. Pressure trials include failed candidates, never continued. E2 cold and common coarse-seed precision are separately reported.",
        L2="blocked_missing_dataset",L3="blocked_missing_dataset",protocol=dict(baseline=BASE,
        accuracy=PRECISE,pressure_targets_Pa=PRESSURES,scope="Same .005 m coarse seed per transport, solve each finer mesh independently. Compare mixed vs FP64 within closure and identical seed."))
    out["protocol"].update(
        production="Cold starts at tolerance 4e-7: use for exploration, no 1e-10 precision guarantee.",
        signed="R1 opt-in. Guard ground-trace positivity and each sheath drop; permit signed bulk and floating-window potentials.",
        research="Seed each closure and feed on the 5 mm mesh. Transfer the same certified state to each E2 solver. "
                 "Require equal effective initial hashes, independent final certification, compare all physical fields. "
                 "Report near-zero residual fields separately, including their raw relative errors.",
        pressure="Refine stage edges, extend direct field samples and refine energy grid as separate sensitivities. "
                 "Numerical certification does not validate chemistry or continuum assumptions.",
        stopping_158={k:next((v for v in cases["stop_"+k]["tail"] if v["iteration"]==158),None)
                      for k in ("mixed","krylov")})
    if (d/"compatibility.json").exists():
        out["unchanged"]=read(d,"compatibility")
        checks["legacy"]=all(r["same"] and r["converged"] for r in out["unchanged"].values())
    for ref in ("A1_MS","signed175.0"):
        test=read(d,"replay_"+ref)
        out.setdefault("clean_build_replay",{})[ref]=test
        checks["clean_build_"+ref]=test["converged"] and test["solution_id"]==cases[ref]["solution_id"]
    write(OUT,out)
    print(stats,checks,hashlib.sha256(OUT.read_bytes()).hexdigest())
    if not all(checks.values()):raise SystemExit(1)


def main(argv):
    group=argv[0] if argv else "all"
    d=Path(argv[1]) if len(argv)>1 else ROOT/"runs/c2"
    if (ROOT/"runs").resolve() not in d.resolve().parents:raise ValueError("Use isolated scratch folder")
    d.mkdir(parents=True,exist_ok=True)
    if group=="worker":return worker(d,argv[2],json.loads(argv[3]),argv[4])
    if group in ("all","legacy"):legacy(d)
    if group in ("all","seed"):
        for tag,kw in [("A1",{}),("X10",{"gas.SiH4":.1})]:
            for tr,opts in [("CE",{}),("MS",dict(neutral_transport=MS))]:
                sample(d,tag+"_"+tr,**kw,**opts)
    for mesh in ("E1","E2"):
        for tr,mode in (("MS",MS),("CE","chapman_enskog")):
            if group in ("all",mesh+tr):
                sample(d,mesh+"_"+tr,size=SIZES[mesh],neutral_transport=mode,seed="A1_"+tr,**PRECISE)
    if group in ("all","stop","transfer"):
        for label,seed in (("stop",None),("transfer","X10_CE")):
            if group not in ("all",label):continue
            for solver in ("mixed","krylov"):
                sample(d,label+"_"+solver,seed=seed,size=SIZES["E2"],charge_solver=solver,**PRECISE,**{"gas.SiH4":.1})
    if group in ("all","pressure"):
        seed="A1_CE"
        for p in PRESSURES[1:]:
            key="p"+str(p)
            row=sample(d,key,pressure=p,seed=seed)
            if row["converged"]:seed=key
    if group in ("all","steps"):
        seed="A1_CE"
        for pressure in (10.,14.,18.,22.,26.7,35.,50.,70.,100.,150.,220.,300.):
            key=f"step{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=2,r1_linear_tolerance=1.e-7,max_iterations=360)
            if row["converged"]:seed=key
            elif pressure>=35. and pressure not in (100.,300.):
                # Do not propagate a failed field. Retain attempts at 100/300.
                if pressure>=50. and not read(d,"step35.0")["converged"]:break
    if group in ("all","corner"):
        seed="step18.0"
        for pressure in (22.,26.7,35.,45.,60.,80.,100.,150.,220.,300.):
            key=f"corner{pressure}"
            opts=dict(radial_bands=[(.156,.002,.0005)],axial_bands=[(-.015,.002,.0005)])
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,max_iterations=350,**opts)
            if row["converged"]:seed=key
            elif pressure>=45. and not read(d,"corner35.0")["converged"]:break
    if group in ("all","fine"):
        seed="corner80.0"
        opts=dict(radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                  axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
        for pressure in (80.,90.,100.,110.,125.,150.,200.,250.,300.):
            key=f"fine{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,max_iterations=230,**opts)
            if row["converged"]:seed=key
            elif pressure>=125. and seed in ("corner80.0","fine80.0","fine90.0"):break
    if group in ("all","extend"):
        seed="fine100.0"
        opts=dict(radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                  axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
        for pressure in (100.,110.,125.,140.,160.,180.,200.,240.,270.,300.):
            key=f"extend{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=250,r1_min_field_td=.05,**opts)
            if row["converged"]:seed=key
    if group in ("all","dense"):
        seed="extend140.0"
        opts=dict(radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                  axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
        for pressure in (140.,160.,180.,200.,240.,270.,300.):
            key=f"dense{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=260,r1_min_field_td=.05,energy_cells=960,**opts)
            if row["converged"]:seed=key
    if group in ("all","ultra"):
        seed="dense160.0"
        opts=dict(radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                  axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
        for pressure in (160.,175.,190.,210.,230.,260.,280.,300.):
            key=f"dense1920_{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=220,r1_min_field_td=.01,energy_cells=1920,**opts)
            if row["converged"]:seed=key
    if group in ("all","ladder"):
        seed="dense1920_160.0"
        for pressure in (162.,165.,170.,175.,180.,190.,200.,220.,240.,270.,300.):
            key=f"ladder{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=220,r1_min_field_td=.01,energy_cells=1920,
                       radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                       axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
            if not row["converged"]:break
            seed=key
    if group in ("all","signed"):
        seed="dense1920_160.0"
        for pressure in (175.,190.,210.,230.,260.,280.,300.):
            key=f"signed{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=220,r1_min_field_td=.01,energy_cells=1920,r1_signed_potential=True,
                       radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                       axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
            if row["converged"]:seed=key
    if group in ("all","damped"):
        seed="signed260.0"
        for pressure in (270.,280.,290.,300.):
            key=f"signed_damped{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=380,relaxation=.30,r1_min_field_td=.01,
                       energy_cells=1920,r1_signed_potential=True,
                       radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                       axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
            if not row["converged"]:break
            seed=key
    if group in ("all","front"):
        # On the original mesh alpha changes by 2.17 across one face in
        # z at r=105 mm. Refine the entire observed alpha=1 region.
        seed="signed260.0"
        for pressure in (260.,280.,300.):
            key=f"signed_front{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=240,r1_min_field_td=.01,energy_cells=1920,r1_signed_potential=True,
                       radial_bands=[(.1,.055,.0025),(.156,.0015,.00025),(.2,.001,.00025)],
                       axial_bands=[(-.015,.0015,.00025),(.068,.017,.001)],
                       wafer_spacing=.00025,interface_spacing=.0004)
            if not row["converged"]:break
            seed=key
    if group in ("all","beyond") and read(d,"signed300.0")["converged"]:
        seed="signed300.0"
        for pressure in (325.,350.,400.,500.,700.,1000.):
            key=f"signed{pressure}"
            row=sample(d,key,pressure=pressure,seed=seed,anderson=3,r1_linear_tolerance=1.e-7,
                       max_iterations=220,r1_min_field_td=.01,energy_cells=1920,r1_signed_potential=True,
                       radial_bands=[(.156,.0015,.00025),(.2,.001,.00025)],
                       axial_bands=[(-.015,.0015,.00025)],wafer_spacing=.00025,interface_spacing=.0004)
            if row["converged"]:seed=key
    if group in ("all","surface"):
        for tag,opts in (("A1",{}),("P500",dict(microwave_power=500.)),("A2",dict(deposition_wall="wafer_only"))):
            if tag!="A1":sample(d,tag+"_CE",**opts)
            for branch in ("all_abstraction","all_recombination"):
                sample(d,tag+"_"+branch,silyl_non_growth_branch=branch,**opts)
        sample(d,"P500_MS",microwave_power=500.,neutral_transport=MS)
    if group in ("all","sensitivities"):
        for tag,opts in (("heat50",dict(electron_heat_fraction=.5)),("heat100",dict(electron_heat_fraction=1.)),
                        ("slip",dict(slip_length_mfp=1.)),("jump",dict(temperature_jump_mfp=1.)),
                        ("both",dict(slip_length_mfp=1.,temperature_jump_mfp=1.)),
                        ("film",dict(film_hydrogen_fraction=.1,hydrogenated_density=2200.))):
            sample(d,tag,**opts)
        sample(d,"MS_one",threads=1,neutral_transport=MS)
    if group in ("all","MS1"):
        sample(d,"E2_MS_one",threads=1,size=SIZES["E2"],neutral_transport=MS,seed="A1_MS",**PRECISE)
    if group in ("all","extra_heat"):
        sample(d,"P500_heat100",microwave_power=500.,electron_heat_fraction=1.)
    if group in ("all","replay"):
        # Verify the pre/post signed-potential builds against the clean build.
        for ref in ("A1_MS","signed175.0"):
            old=read(d,ref)
            sample(d,"replay_"+ref,threads=old["threads"],seed=old["seed"],**old["options"])
    if group in ("all","summarize"):summarize(d)


if __name__=="__main__":main(sys.argv[1:])
