"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Cold C2 qualification. Relative error floors fixed before measurement."""
# Rates smaller than one event per 10^6 total inelastic collisions (per
# target) are trace channels. Major channels account for >= 1% of events.
# Absolute floors correspond to one event/s at N=1e21 m^-3 and 1 eV/event.
RATE_FLOOR = 1.e-21
COST_FLOOR = 1.e-21
TRACE_SHARE = 1.e-6
MAJOR_SHARE = .01
LIMITS = dict(transport=.01, conductivity=.01, major=.02, rates=.05,
              loss=.02, net=.01, crossover=.01, derivative=1.e-6,
              sensitivity=.05, normalization=1.e-10, mean_energy=.01)

from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from extraordinaryfem import Project
from extraordinaryfem.local_rates import AdaptiveMomentCache, RateState, BUDGET, growth_error
from extraordinaryfem.collision_data import BranchMap
from .bench_phase1 import CASES
from .bench_phase1_2a import field_data

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=Path(__file__).with_name("phase2b_2b_results.json")
# x follows sorted targets. Targets are not T knots. Temperature sweeps
# use fixed field windows; neither samples nor acceptance floors are fitted.
CASES_C2=[
    ("oxygen","O2",(1.,),3.4445,0,"off"),
    ("oxygen_low","O2",(1.,),1.927,0,"off"),
    ("Ar_O2","Ar O2",(.4837,.5163),3.514,0,"off"),
    ("trace_O2","Ar O2",(.99999,.00001),3.257,0,"off"),
    ("O2_O","O O2",(.1971,.8029),3.369,0,"off"),
    ("trace_O","O O2",(.00001,.99999),3.454,0,"off"),
    ("nitrogen_DC","Ar N N2",(.8902,.0065,.1033),2.238,0,"off"),
    ("nitrogen_AC","Ar N N2",(.8902,.0065,.1033),1.618,915e6,"off"),
    ("cold_AC","Ar N N2",(.8879,.009,.1031),.933,915e6,"off"),
    ("nitrogen_DC_ee","Ar N N2",(.8902,.0065,.1033),2.238,0,"ee"),
    ("nitrogen_AC_ei","Ar N N2",(.8902,.0065,.1033),1.618,915e6,"ee_ei"),
]


def settings(case):
    key,gases,x,t,freq,coulomb=case
    fields=(np.geomspace(270.,3400.,14) if freq else np.geomspace(.5 if key=='trace_O2' else 6.,240.,21))
    n=2.378e21
    ne=1.8e-5 if coulomb!="off" else 0.
    return AdaptiveMomentCache(gases.split(),fields,coulomb=coulomb),RateState(
        x,337. if freq else 300.,n,2*math.pi*freq/n,t,ne,ne if coulomb=="ee_ei" else 0.)


def relative(a,b,floor):
    return abs(a-b)/max(abs(b),floor)


def holdout(case):
    cache,s=settings(case)
    # The exact holdout Te is not even used for curve preparation.
    training=replace(s,Te=s.Te*1.0013)
    view=cache.prepare([training])
    ref=cache.direct(s)
    before=cache.fingerprint()
    approx=cache.evaluate_many(view,[s])[0]
    d=cache.evaluate_many(view,[s],derivative=True)[0]
    assert approx["status"]=="ok"
    assert all(abs(t-s.Te)>1.e-13 for curve in view.curves for t in curve.knots)
    selected={k:v for k,v in ref.items() if k.startswith("k/")}
    scale=max(RATE_FLOOR,sum(selected.values()))
    rates={k:relative(approx[k],v,RATE_FLOOR) for k,v in selected.items() if v>=max(scale*TRACE_SHARE,RATE_FLOOR)}
    major={k:e for k,e in rates.items() if ref[k]>=MAJOR_SHARE*scale}
    keys=list(major)+["mobility_N","diffusion_N","ionization_N","attachment_N"]
    h=s.Te*1.e-7
    low,high=[view.evaluate(replace(s,Te=s.Te+x)) for x in (-h,h)]
    exact_low,exact_high=[cache.direct(replace(s,Te=s.Te+x)) for x in (-100*h,100*h)]
    # Dimensionless derivatives, with an absolute error scale for flat
    # responses (<1% logarithmic slope) and vanishing reaction rates.
    fd={}
    sensitivity={}
    for k in keys:
        f=(high[k]-low[k])/(2*h)
        g=(exact_high[k]-exact_low[k])/(200*h)
        norm=max(abs(ref[k]),RATE_FLOOR)/s.Te
        fd[k]=relative(d[k],f,norm)
        sensitivity[k]=relative(d[k],g,.01*norm)
    def ac(y):return complex(y["mobility_ac_real_N"],y["mobility_ac_imag_N"])
    f=cache.reconstruct(view,s)
    du=cache.max_ev/cache.n
    u=(np.arange(cache.n)+.5)*du
    pdf=np.sqrt(u)*f
    costs=[k for k in ref if k.startswith("loss/") and int(k.split("/")[-1]) in
           [b.index for b in cache.blocks if b.target==k.split("/")[1] and b.multiplicity!=1]]
    errors=dict(transport=max(relative(approx[k],ref[k],0.) for k in ("mobility_N","diffusion_N")),
        conductivity=abs(ac(approx)/ac(ref)-1.),major=max(major.values()),rates=max(rates.values()),
        loss=max(relative(approx[k],ref[k],COST_FLOOR) for k in costs+["attachment_energy_N"]),
        net=growth_error(approx,ref),derivative=max(fd.values()),sensitivity=max(sensitivity.values()),
        normalization=abs(float(np.sum(pdf)*du)-1),mean_energy=abs(float(np.sum(pdf*u)*du)/(1.5*s.Te)-1))
    return dict(state=vars(s),digest=before,model_key=cache.model_key,vertices=view.vertices,
                immutable=before==cache.fingerprint(),errors=errors,channel_errors=rates,fd=fd,sensitivity=sensitivity,
                direct=ref,interpolated=approx,stats=cache.stats,
                failures=[k for k,e in errors.items() if not (e<LIMITS[k] if k in ("derivative","normalization") else e<=LIMITS[k])])

def crossover(index=0):
    # Independent bracket, cache cells prepared away from the root.
    c,s=settings(CASES_C2[index])
    a,b=.96*s.Te,1.04*s.Te
    view=c.prepare([replace(s,Te=a),replace(s,Te=b)],halo=.05)
    direct=c._gas(s).response_curve(c.fields,quantity="net_N").roots()
    ref=direct["candidates"][0]["field_td"]
    assert view.evaluate(replace(s,Te=a))["net_N"]<0<view.evaluate(replace(s,Te=b))["net_N"]
    for _ in range(50):
        t=.5*(a+b)
        x=view.evaluate(replace(s,Te=t))
        if x["net_N"]>0:b=t
        else:a=t
    return dict(temperature=t,reference_td=ref,cache_td=x["field_td"],
                relative=abs(x["field_td"]/ref-1.),net_N=x["net_N"])


def folding():
    # Same temperature occurs on all three monotone arcs of the artificial
    # log-field response. Make disjoint native views with the actual roots.
    from extraordinaryfem import _core
    arc=BranchMap(lambda td:dict(status="ok",temperature=4+math.log(td)**3-math.log(td)),
                  np.geomspace(.2,5.,32))
    views=[]
    for idx in range(len(arc.arcs)):
        td=[arc.roots(v,idx)["candidates"][0]["field_td"] for v in [3.95,4.,4.05]]
        curve=_core.MomentCurve([3.95,4.,4.05],1,td)
        views.append(_core.FrozenRateView([], [[]],[curve],["field_td"],[],idx))
    crossed=0
    for i,v in enumerate(views):
        for j in range(len(views)):
            if i==j:continue
            try:v.evaluate([],4.,j,False)
            except ValueError as e:
                if "branch" not in str(e):raise
            else:crossed+=1
    return dict(folds=arc.folds,crossed=crossed,fields=[v.evaluate([],4.,i,False)["field_td"] for i,v in enumerate(views)])


def check_holdouts():
    data={case[0]:holdout(case) for case in CASES_C2}
    x={CASES_C2[i][0]:crossover(i) for i in (0,2,4)}
    folds=folding()
    return dict(data=data,crossover=x,folding=folds,
                failures={k:v["failures"] for k,v in data.items() if v["failures"] or not v["immutable"]})


COUNTERS="""moment_cache_bytes moment_cache_peak_bytes index_peak_bytes transport_scratch_peak_bytes
reconstruction_peak_bytes direct_solves interpolation_hits refinement_requests rejected_steps evictions
branch_conflicts reconstruction_solves seconds_direct seconds_lookup seconds_reconstruction
cold_step_backtracks worker_limit scratch_per_worker_bytes""".split()


def legacy_spots(r):
    """Unmeasured postprocessing on the same five indices as the opt-in audit."""
    from extraordinaryfem import chemistry
    from extraordinaryfem.local_rates import PlasmaCache, _ArNOracle, coordinates, weights
    model=r.model
    cache=PlasmaCache(model)
    p=model.parameters
    table,_,f=chemistry.for_model(model)
    ids=np.asarray(r.mesh.kernel.gas_nodes)
    points=np.linspace(0,len(ids)-1,min(5,len(ids)),dtype=int)
    coords=coordinates(r.nodes,ids[points])
    terms=list(weights(table,coords))
    result=[]
    for i,j in enumerate(points):
        te,x,tg,ar,n2,n,ev=(float(v[i]) for v in coords)
        if p.rate_model=="local":
            y=(n2+.5*n)/(ar+n2+.5*n)
            d=.5*n/(n2+.5*n) if n2+.5*n else 0.
        else:
            y,d,tg=p.gas["N2"],0.,p.gas_temperature
        q=[tg,y,d,x if p.coulomb!="off" else 0.,ev]
        solver=_ArNOracle(cache,q)
        exact,_=solver.solve(te)
        keys=("mobility_N","diffusion_N","Ar_ion","N2_ion","N2_diss","N_ion","Ar_meta","N2_A","N2_vibration_loss")
        used={k:float(sum(w[i]*table[k][idx[i]] for idx,w in terms)) for k in keys}
        reconstructed=sum(w[i]*f[idx[i]] for idx,w in terms)
        values=solver.integrate(reconstructed,0.,exact["field_td"])
        result.append(dict(node=int(j),temperature=te,point=q,used=used,
                           direct={k:exact[k] for k in keys},reconstructed={k:values[k] for k in keys}))
    return result


def spot_errors(spots):
    return {name:max(relative(a["used"][key],v,RATE_FLOOR)
                     for a in spots for key,v in a[name].items()) for name in ("direct","reconstructed")}


def coupled(case,mode,path):
    import psutil
    from .bench_phase1_2a import field_data
    n,kw=CASES[case]
    p=Project.from_template(n).set_parameters(**kw,rate_cache=mode)
    start=perf_counter()
    r=p.solve()
    total=perf_counter()-start
    peak=psutil.Process().memory_info().peak_wset/2**20
    stats=r.stats
    spots=r.metadata["moment_spots"] if mode=="adaptive" else legacy_spots(r)
    physics={k:stats[k] for k in ("iterations","ne_avg","absorbed","reflected","Te_volume_average",
              "dc_bias","cost_error","energy_local_residual","post_finish_check_failed",
              "energy_exact_at_exit","transport_exact_at_exit","rf_exact_at_exit","bias_field_exact",
              "moment_reconstruction_error","moment_direct_error","reconstruction_normalization_error",
              "reconstruction_temperature_error","rate_grid_outside") if k in stats}
    return dict(case=case,mode=mode,threads=int(os.environ["OMP_NUM_THREADS"]),total_seconds=total,
           peak_rss_MiB=peak,solution_id=r.solution_id(),mesh=r.mesh.digest,nodes=len(r.mesh.points),
           convergence=r.convergence,warnings=r.warnings,physics=physics,
           cache={k:stats.get(k,0.) for k in COUNTERS} if mode=="adaptive" else None,
           model_key=r.metadata.get("moment_model_key"),spots=spots,spot_errors=spot_errors(spots),
           digest=r.metadata.get("moment_digest"),publications=r.metadata.get("moment_publications"),
           vibration_start=r.metadata.get("vibration_start"),**field_data(r,path,mode=="off"))


def run_worker(args,n):
    cmd=[sys.executable,"-m","validation.phase2b_2b",*args]
    env=dict(os.environ,OMP_NUM_THREADS=str(n),OPENBLAS_NUM_THREADS="1",OMP_DYNAMIC="FALSE",
             PYTHONHASHSEED="29" if n==1 else "103",PYTHONUTF8="1")
    proc=subprocess.run(cmd,cwd=ROOT,env=env,check=True,stdout=subprocess.PIPE,text=True)
    return json.loads(proc.stdout)|dict(exit_code=proc.returncode)


def invariant(data):
    return {k:v for k,v in data.items() if k not in ("seconds_direct","seconds_lookup",
           "seconds_reconstruction","transport_scratch_peak_bytes","worker_limit")}


def suite():
    start=perf_counter()
    h1,h6=[run_worker(["holdouts"],n) for n in (1,6)]
    checks={"folds":h1["folding"]["crossed"]==0 and len(h1["folding"]["fields"])==3,
            "crossover":max(x["relative"] for x in h1["crossover"].values())<=LIMITS["crossover"],
            "crossover_and_folds_deterministic":h1["crossover"]==h6["crossover"] and h1["folding"]==h6["folding"],
            "holdouts":not h1["failures"] and not h6["failures"]}
    for name,first in h1["data"].items():
        second=h6["data"][name]
        checks[name+"_bitwise"]=(invariant(first["stats"])==invariant(second["stats"])
           and all(first[k]==second[k] for k in first if k!="stats"))
    samples={}
    with tempfile.TemporaryDirectory() as d:
        for case in ("B0","B1","S2"):
            for n in (1,6):
                path=str(Path(d)/f"{case}_{n}.npz")
                for mode in ("off","adaptive"):
                    k=f"{case}/{mode}/{n}"
                    sample=run_worker(["coupled",case,mode,path],n)
                    samples[k]=sample
                    s=sample["physics"]
                    checks[k+"_exact"]=(sample["convergence"]["converged"] and not s["post_finish_check_failed"]
                        and s["energy_local_residual"]<2.e-6 and abs(s["cost_error"])<1.e-10
                        and all(s[name]==1 for name in ("energy_exact_at_exit","transport_exact_at_exit",
                                                        "rf_exact_at_exit","bias_field_exact")))
                    if mode=="adaptive":
                        m=sample["cache"]
                        checks[k+"_budget"]=(m["moment_cache_peak_bytes"]<=BUDGET["records"] and
                            m["index_peak_bytes"]<=BUDGET["index"] and m["transport_scratch_peak_bytes"]<=BUDGET["scratch"] and
                            m["reconstruction_peak_bytes"]<=BUDGET["reconstruction"])
                        checks[k+"_quality"]=(s["reconstruction_normalization_error"]<1.e-10 and
                            s["reconstruction_temperature_error"]<=.01 and s["moment_direct_error"]<=.05)
                    if n==6:
                        ref=samples[f"{case}/{mode}/1"]
                        checks[k+"_bitwise"]=(all(sample[j]==ref[j] for j in
                            ("physics","mesh","field_sha256","solution_id","convergence","warnings","spots","model_key","digest","publications"))
                            and (mode=="off" or invariant(sample["cache"])==invariant(ref["cache"])))
                    print(k,sample["total_seconds"],sample["peak_rss_MiB"],sample.get("relative_l2"),flush=True)
    report=dict(limits=LIMITS,floors=dict(rate=RATE_FLOOR,cost=COST_FLOOR,trace=TRACE_SHARE,major=MAJOR_SHARE),
               budget_bytes=BUDGET,holdout_1T=h1,holdout_6T=h6,coupled=samples,checks=checks,
               failures=[k for k,v in checks.items() if not v],elapsed_s=perf_counter()-start,
               notes=["Independent cold processes, seeds 29 and 103. Lookup seconds sum individual thread times.",
                      "B0/B1 use local gas composition; S2 uses the inlet closure with transported vibrational energy.",
                      "Adaptive vibrational cold starts include a v=0 predictor within the iteration budget.",
                      "Relative L2 uses mass lumping on the default mesh and moving-sheath alignment.",
                      "Only clocks and worker-dependent workspace diagnostics are excluded from numerical equality."])
    OUTPUT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(len(checks),"checks; failures",report["failures"])
    if report["failures"]:raise SystemExit(1)


if __name__=="__main__":
    if len(sys.argv)==1:suite()
    else:
        result=check_holdouts() if sys.argv[1]=="holdouts" else coupled(*sys.argv[2:])
        print(json.dumps(result,allow_nan=False))
