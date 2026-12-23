"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Run with python -m validation.phase2b_2a. Independent temporal swarms, no fits.
The angular-truncation comparison is reported separately from algebraic
and statistical consistency tests. No reuse of old benchmark results.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

import numpy as np

from extraordinaryfem import SwarmStudy, _core
from extraordinaryfem.chemistry import EV, KB, GAMMA, angular_response
from extraordinaryfem.collision_data import CollisionSet, BranchMap, DIGEST, builtin

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name("phase2b_2a_results.json")
MIXTURES = {"O2":{"O2":1.},"Ar_O2":{"Ar":.5,"O2":.5},"O2_O":{"O2":.8,"O":.2}}
# Fixed comparison neighbourhoods chosen from preliminary, independent short runs.
FIELDS = {"O2":[116.,118.,120.,122.,124.],"Ar_O2":[99.,101.,103.,105.,107.],
          "O2_O":[101.,103.,105.,107.,109.]}


def secant(fields,values):
    return [float(x-a*(y-x)/(b-a)) for x,y,a,b in zip(fields,fields[1:],values,values[1:])
            if a*b<=0 and a!=b]


def mc_scan(key,mode):
    rows = []
    draws = []
    thresholds={b.target:b.threshold for b in builtin(MIXTURES[key]) if b.multiplicity==2}
    rng = np.random.default_rng(261217)
    for j,td in enumerate(FIELDS[key]):
        seed = 71991+100*list(MIXTURES).index(key)+j+int(mode=="branching")*1000
        study = SwarmStudy(field_td=td,gas=MIXTURES[key],population=mode,batches=24,per_batch=1024,
                           temperature=300.,frames=512,burn_frames=128,energy_bins=4800,max_ev=120.,seed=seed)
        r = study.solve()
        a,ref = r["stats"],r["two_term"]
        samples = r["series"]["survivor_growth_m3s"]
        if a["extinctions"] or len(samples)!=study.batches:
            raise ValueError("Survivor bias in crossover scan")
        draws.append(rng.choice(samples,(4000,len(samples)),replace=True).mean(axis=1))
        relative = {k:a[k]/ref[q]-1 for k,q in (("mean_ev","energy_ev"),("flux_velocity","flux_velocity"),
                    ("ion_m3s","ionization_N"),("attachment_m3s","attachment_N"),
                    ("attachment_energy_m3s_ev","attachment_energy_N"))}
        # Keep every comparison, including disagreements with the P1 approximation.
        tails={}
        for name,threshold in thresholds.items():
            high=r["series"]["energy_ev"]>=threshold
            du=study.max_ev/study.energy_bins
            pmc=float(r["series"]["pdf"][high].sum()*du)
            pboltz=float(r["series"]["two_term_pdf"][high].sum()*du)
            tails[name]=dict(threshold=threshold,mc=pmc,two_term=pboltz,relative=pmc/pboltz-1.)
        rows.append(dict(td=td,settings=r["settings"],stats=a,two_term=ref,warnings=r["warnings"],tails=tails,
                         batch_net_N=samples.tolist(),relative_to_two_term=relative))
        print(key,mode,td,a["moment_growth_m3s"],a["se_moment_growth_m3s"],flush=True)
    fields = FIELDS[key]
    roots = secant(fields,[r["stats"]["moment_growth_m3s"] for r in rows])
    if len(roots)!=1:raise ValueError(f"Expected one resolved MC bracket, got {roots}")
    crossing = [x[0] for col in np.array(draws).T if len(x:=secant(fields,col))==1]
    return dict(rows=rows,crossover_td=roots[0],interval95_td=np.quantile(crossing,[.025,.975]).tolist(),
                bootstrap_resolved=len(crossing),bootstrap_total=4000)


def compare_mc(key,fixed,branching,reference):
    metrics = ["mean_ev","flux_velocity","ion_m3s","attachment_m3s","attachment_energy_m3s_ev"]
    differences = []
    for a,b in zip(fixed["rows"],branching["rows"]):
        assert a["td"]==b["td"]
        row = {}
        for k in metrics:
            x,y = a["stats"],b["stats"]
            se = math.hypot(x["se_"+k],y["se_"+k])
            delta = abs(x[k]-y[k])
            limit = 3*se+.01*abs(y[k])
            row[k] = dict(absolute=delta,relative=delta/abs(y[k]),SE=se,limit=limit,passed=delta<=limit)
        differences.append(dict(td=a["td"],metrics=row))
    for item in (fixed,branching):
        item["vs_direct"] = item["crossover_td"]/reference-1.
        item["max_abs_relative"] = {k:max(abs(r["relative_to_two_term"][k]) for r in item["rows"]) for k in metrics}
        item["model_targets"] = {k:v<=(.05 if k in ("mean_ev","flux_velocity") else .10)
                                 for k,v in item["max_abs_relative"].items()}
        item["model_targets"]["crossover"] = abs(item["vs_direct"])<=.05
    return dict(gas=MIXTURES[key],reference_td=reference,fixed=fixed,branching=branching,
                fixed_vs_branching=differences)


def extinction(interval,burn):
    # Pure killing with almost constant flight energy, including extinction in burn-in.
    table = _core.GasTable(.1,[2.e-26],[1.],[0],[8],[0.],[np.full(1000,1.e-18)])
    cfg = dict(per_batch=16,batches=16,burn=burn,frames=20,branching=1,temperature=300.,
               frequency=0.,field_rms=.1,seed=11,interval=interval)
    r = _core.swarm_mc(cfg,table,[1.e21],[2.],[1.])
    return dict(config=cfg,stats=r["stats"],series={k:v.tolist() for k,v in r["series"].items()
                                                   if k not in ("pdf","mean_ev")})


def digest():
    data = {}
    for mode in ("fixed","branching"):
        r = SwarmStudy(gas=MIXTURES["O2"],field_td=120.,batches=8,per_batch=256,frames=128,
                       burn_frames=64,energy_bins=2400,max_ev=120.,population=mode,seed=71).solve()
        r["stats"].pop("seconds")
        data[mode] = dict(stats=r["stats"],series={k:v.tolist() for k,v in r["series"].items()})
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def reproducible():
    return [subprocess.check_output([sys.executable,"-c","from validation.phase2b_2a import digest;print(digest())"],
            cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",
                              PYTHONHASHSEED=str(seed)),text=True).strip() for threads,seed in ((1,3),(6,17))]

def manufactured():
    h=.05
    u=(np.arange(1200)+.5)*h
    mt=np.full_like(u,1.e-19)
    k=3.e-15
    attachment=k/(GAMMA*np.sqrt(u))
    def killing(momentum,x):
        return _core.Swarm(h,300.,0.,momentum,mt*1.e-4,[0.],[0],[x]).direct(2.,1.e21,retain=True)
    plain=killing(mt,0*attachment)
    loss=killing(mt+attachment,attachment)
    singular=killing(attachment,attachment)
    negative=killing(.5*attachment,attachment)
    assert plain.status==loss.status=="ok"
    f=np.array(loss.F)
    answer=dict(plain=plain.stats,loss=loss.stats,singular=singular.stats,negative=negative.stats,
                growth_relative=abs(loss.stats["net_N"]/(-k)-1.),
                eepf_l1=float(h*np.sum(np.sqrt(u)*abs(f-plain.F))),
                energy_reference_N=k*h*float(np.dot(f,u**1.5)))
    # An equal positive and negative hazard should give zero growth
    # even though both gross rates are finite.
    zero=_core.Swarm(h,300.,0.,mt+2*attachment,mt*1.e-4,[0.,0.],[2,0],
                     [attachment,attachment]).direct(5.,1.e21)
    answer["cancellation"]=zero.stats
    return answer


def detailed_balance():
    h=.02
    u=(np.arange(400)+.5)*h
    T=.32
    d=15
    forward=np.where((u>.3)&(u<4.),(u-.3)*1.e-20,0.)
    reverse=np.zeros_like(u)
    reverse[:-d]=forward[d:]*u[d:]/u[:-d]*np.exp(-d*h/T)
    mt=np.full_like(u,1.e-19)
    sw=_core.Swarm(h,T*EV/KB,0.,mt,mt*1.e-4,[d*h,-d*h],[1,1],[forward,reverse])
    r=sw.direct(0.,retain=True)
    eq=np.exp(-u/T)
    eq/=np.sum(eq*np.sqrt(u))*h
    assert r.status=="ok",r.status
    flux=np.array(_core.landau_flux(eq,h))
    return dict(stats=r.stats,max_equilibrium_error=float(np.max(abs(eq-r.F))),
                landau_flux_max=float(np.max(abs(flux))),landau_number=float(np.diff(flux).sum()),
                landau_energy=float(np.dot(np.diff(flux),u)))


def inversion():
    # Independent artificial map with two folds, three roots and a gap.
    def response(td):
        x=math.log(td)
        return dict(status="ok",temperature=4+x**3-x)
    fields=np.geomspace(.2,5.,32)
    z=BranchMap(response,fields)
    answer=dict(triple=z.roots(4.),unreachable=z.roots(30.),
                gap=BranchMap(lambda td:dict(status="closure_invalid") if .7<td<1.4 else
                              dict(status="ok",temperature=td),fields).roots(1.))
    sw=CollisionSet({"O2":1.},bins=800,reversible=True,density=1.e21)
    results=[]
    for mode,nz2 in (("off",None),("ee",None),("ee_ei",None),("ee_ei",3.e16)):
        opts=dict(coulomb=mode,electron_density=1.e16,ion_z2_density=nz2)
        target=sw.direct(100.,channels=False,**opts)
        assert target["status"]=="ok",target
        r=sw.inverse(target["temperature"],np.geomspace(70.,150.,9),**opts)
        assert r["status"]=="ok",r
        y=r["candidates"][0]
        results.append(dict(mode=mode,forward=target,inverse={k:v for k,v in y.items() if k not in ("rates","costs")},
                            relative_td=abs(y["field_td"]/100.-1),relative_te=abs(y["temperature"]/target["temperature"]-1)))
    answer["roundtrips"]=results
    return answer


def angular():
    s=CollisionSet({"O2":1.},bins=1200,frequency=13.56e6)
    r=s.direct(100.,retain=True)
    assert r["status"]=="ok",r
    # Independent NumPy quadrature including attachment-frequency interpolation.
    f=r["F"]
    u=s.u
    face=u[1:]-.5*s.du
    att=sum(a*s.fractions[t] for _,_,m,a,t in s.events if not m)
    mt=s.mt-att
    sf=.5*(mt[1:]+mt[:-1])+(.5*(att[1:]*np.sqrt(u[1:])+att[:-1]*np.sqrt(u[:-1]))+
                              r["net_N"]/GAMMA)/np.sqrt(face)
    mu=-GAMMA/3*np.sum(np.diff(f)*face*angular_response(sf,s.omega_N/(GAMMA*np.sqrt(face))))
    ac=complex(r["mobility_ac_real_N"],r["mobility_ac_imag_N"])
    small=CollisionSet({"O2":1.},bins=192,max_ev=50.)
    a,b=[small.direct(120.,channels=False,coupled=x) for x in (False,True)]
    return dict(ac_relative=float(abs(mu/ac-1)),ac_reference=[float(mu.real),float(mu.imag)],
                coupled=b,eliminated=a,coupled_temperature_error=abs(b["temperature"]/a["temperature"]-1))


def grid_scan(key):
    result=[]
    for bins,max_ev in ((2400,120.),(4800,120.),(9600,120.),(12000,150.)):
        s=CollisionSet(MIXTURES[key],bins=bins,max_ev=max_ev)
        curve=s.response_curve(np.geomspace(20.,300.,24),quantity="net_N")
        roots=curve.roots()
        assert roots["complete"] and len(roots["candidates"])==1,roots
        td=roots["candidates"][0]["field_td"]
        rec=s.direct(td)
        assert rec["status"]=="ok",rec
        result.append(dict(bins=bins,max_ev=max_ev,td=td,map=roots,
                           solution={k:v for k,v in rec.items() if k not in ("rates","costs")},
                           cancellation=abs(rec["net_N"])/(rec["attachment_N"]+rec["ionization_N"])))
    return dict(rows=result,relative_grid=abs(result[2]["td"]/result[1]["td"]-1.),
                relative_cutoff=abs(result[3]["td"]/result[2]["td"]-1.))


def effective():
    reports={}
    for name in ("O2","NO"):
        reports[name]=[]
        for n in (2400,4800,9600,12000):
            s=CollisionSet({name:1.},bins=n,effective_policy="audit")
            index=int(np.argmin(s.recoil))
            blocks=builtin([name])
            components={}
            for key,_,_,xs,_ in s.events:
                kind=blocks[int(key.split("/")[1])].kind
                components[kind]=components.get(kind,0.)+float(xs[index])
            worst=dict(energy_ev=float(s.u[index]),effective_m2=float(s.mt[index]),inelastic_m2=components)
            reports[name].append(dict(bins=n,du=s.du,at_minimum=worst,**s.audit[name]))
    return reports


def sensitivity():
    # Replicate the diagnostic point at a finer grid and independently
    # from a Maxwellian with longer burn-in. Keep unsuccessful targets.
    rows=[]
    for key,td in (("O2",120.),("O2_O",105.)):
        for n,burn,launch in ((4800,128,None),(9600,128,None),(9600,256,2.)):
            study=SwarmStudy(field_td=td,gas=MIXTURES[key],population="fixed",batches=24,per_batch=1024,
                             temperature=300.,frames=512,burn_frames=burn,max_ev=120.,energy_bins=n,
                             launch_temperature=launch,seed=62904)
            r=study.solve()
            a,b=r["stats"],r["two_term"]
            rows.append(dict(settings=r["settings"],field_td=td,gas=key,
                mc_ionization_N=a["ion_m3s"],mc_se=a["se_ion_m3s"],event_ionization_N=a["event_ion_m3s"],
                event_se=a["se_event_ion_m3s"],direct_ionization_N=b["ionization_N"],
                relative=a["ion_m3s"]/b["ionization_N"]-1.,warnings=r["warnings"]))
    return rows


def native_check():
    with tempfile.TemporaryDirectory() as tmp:
        exe=runpy.run_path(str(ROOT/"tests/test_phase0.py"))["build_native"](Path(tmp)/"phase0.exe")
        line=subprocess.check_output([exe,"signed_swarm"],text=True)
    _,m,_,p=line.split()
    return dict(multiplicity_error=float(m),pivot_residual=float(p))


def main():
    t=time.perf_counter()
    doc=dict(source_sha256=DIGEST,temperature_K=300.,frequency_Hz=0.,
             notes=[
                 "Temporal electron population growth, binary collisions. Not a breakdown or spatial avalanche threshold.",
                 "MC samples use 10 Pa, equal sharing and isotropic scattering. Boltzmann crossover scans use N=1e21 m^-3.",
                 "No Coulomb processes for the comparison. Binary DC similarity leaves only E/N and Tg.",
                 "MC root uses linear interpolation of adjacent signed moment estimates. Independent seeds by field and mode.",
                 "Intervals are percentile bootstrap of whole batches (4000 resamples). No model or discretization uncertainty included.",
                 "The fixed and branching growth_m3s estimates use population logs; count_growth_m3s uses exposure.",
                 "Model targets and numerical checks are distinct. All model disagreements are retained.",
                 "Subgrid transition means threshold below one cell. Remap energy bias is separate from discrete residual.",
                 "EFFECTIVE includes attachment by assumption. No negative elastic bin is silently accepted.",
                 "NO raise_total is a flagged sensitivity calculation only; the default rejects inconsistent data."])
    doc["native"]=native_check()
    doc["manufactured"]=manufactured()
    doc["detailed_balance"]=detailed_balance()
    doc["angular"]=angular()
    doc["inverse"]=inversion()
    doc["effective"]=effective()
    doc["NO_sensitivity"]=CollisionSet({"NO":1.},effective_policy="raise_total").direct(100.,channels=False)
    doc["extinction"]=[extinction(iv,burn) for iv,burn in ((1.e-10,0),(1.e-8,0),(1.e-8,2))]
    doc["thread_digests"]=reproducible()
    doc["grid"]={k:grid_scan(k) for k in MIXTURES}
    doc["MC"]={}
    for key in MIXTURES:
        ref=doc["grid"][key]["rows"][2]["td"]
        doc["MC"][key]=compare_mc(key,mc_scan(key,"fixed"),mc_scan(key,"branching"),ref)
    doc["sensitivity"]=sensitivity()
    checks={}
    def check(key,error,bound):
        checks[key]=dict(error=float(error),limit=bound,passed=bool(math.isfinite(error) and abs(error)<=bound))
    x=doc["manufactured"]
    check("multiplicity",doc["native"]["multiplicity_error"],1.e-12)
    check("reversible_pivot",doc["native"]["pivot_residual"],1.e-14)
    check("constant_attachment",x["growth_relative"],1.e-10)
    check("unchanged_eepf",x["eepf_l1"],1.e-10)
    check("removed_energy",x["loss"]["attachment_energy_N"]/x["energy_reference_N"]-1.,1.e-10)
    for key in ("singular","negative"):check(key,x[key]["closure_valid"],0.)
    z=x["cancellation"]
    check("zero_growth",z["net_N"]/(z["ionization_N"]+z["attachment_N"]),1.e-10)
    check("equilibrium",doc["detailed_balance"]["max_equilibrium_error"],1.e-9)
    for k in ("landau_number","landau_energy"):check(k,doc["detailed_balance"][k],1.e-10)
    check("angular_AC",doc["angular"]["ac_relative"],1.e-12)
    check("coupled",doc["angular"]["coupled_temperature_error"],.001)
    branches=doc["inverse"]
    check("folds",len(branches["triple"]["candidates"])-3,0)
    check("invalid_gap",branches["gap"]["status"]!="closure_invalid",0)
    check("unreachable",branches["unreachable"]["status"]!="unreachable_energy",0)
    for i,v in enumerate(branches["roundtrips"]):
        check(f"inverse_{i}",max(v["relative_td"],v["relative_te"]),1.e-6)
    check("threads",len(set(doc["thread_digests"]))-1,0)
    for i,s in enumerate(doc["extinction"]):
        v=s["stats"]
        check(f"finite_{i}",not all(math.isfinite(w) for w in v.values()),0)
        check(f"population_{i}",v["initial_total"]-v["attachments"]-v["final_total"],0)
        check(f"estimable_{i}",v["growth_estimable"]-int(i==0),0)
    for key,grid in doc["grid"].items():
        check(key+"_resolution",grid["relative_grid"],.005)
        check(key+"_cutoff",grid["relative_cutoff"],.005)
        check(key+"_root",max(r["cancellation"] for r in grid["rows"]),1.e-8)
        for k,tol in dict(number_error=1.e-10,energy_error=1.e-8,normalization_error=1.e-12,row_error=1.e-8).items():
            check(key+"_"+k,max(r["solution"][k] for r in grid["rows"]),tol)
        mc=doc["MC"][key]
        check(key+"_population_agreement",max(a["absolute"]/a["limit"] for v in mc["fixed_vs_branching"]
                                              for a in v["metrics"].values()),1.)
        for mode in ("fixed","branching"):
            rows=mc[mode]["rows"]
            tag=key+"_"+mode
            check(tag+"_energy",max(r["stats"]["energy_error_max"] for r in rows),1.e-9)
            check(tag+"_centroid",max(r["stats"]["centroid_defect"]/abs(r["stats"]["bulk_velocity"]) for r in rows),1.e-10)
            check(tag+"_work",max(r["stats"]["work_velocity_defect"]/abs(r["stats"]["flux_velocity"]) for r in rows),1.e-10)
            check(tag+"_bootstrap",1.-mc[mode]["bootstrap_resolved"]/mc[mode]["bootstrap_total"],.01)
    doc["checks"]=checks
    doc["numerical_failures"]=[k for k,x in checks.items() if not x["passed"]]
    doc["model_target_misses"]=[f"{key}/{mode}/{k}" for key,r in doc["MC"].items()
                                for mode in ("fixed","branching") for k,x in r[mode]["model_targets"].items() if not x]
    doc["elapsed_s"]=time.perf_counter()-t
    OUTPUT.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(len(checks),"numerical checks, failed",doc["numerical_failures"])
    print("Model targets missed",doc["model_target_misses"])
    if doc["numerical_failures"]:raise SystemExit(1)


if __name__=="__main__":
    main()
