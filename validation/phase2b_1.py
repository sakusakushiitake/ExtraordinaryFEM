"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Run python -m validation.phase2b_1 after Build.cmd --skip-gui."""
from __future__ import annotations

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
from extraordinaryfem import Project
from extraordinaryfem.chemistry import KB,EV,ME
from extraordinaryfem.chem_model import Chemistry, Species, Reaction, legacy_network, AMU
from extraordinaryfem.collision_data import builtin, populations
from extraordinaryfem.network import Mechanism
from extraordinaryfem.reactor import Reactor, Flow1D

ROOT = Path(__file__).resolve().parents[1]
C = 1.e20
SITE = 1.e17


def gas(name,atoms=1,**kw):
    return Species(id=name,composition={"X":atoms},diffusion=.001,**kw)


def event(name,left,right,k,**kw):
    return Reaction(id=name,reactants=left,products=right,prefactor=k,source="manufactured",**kw)


def network(species,events,sites=None):
    return Chemistry(elements={"X":40.},species=species,reactions=events,sites=sites or {})


def wall_model(multi=False):
    states = [gas("A"),gas("B"),Species(id="star",phase="surface",occupancy={"s":1}),
              Species(id="ads",phase="surface",occupancy={"s":1},composition={"X":1}),
              Species(id="film",phase="solid",composition={"X":1})]
    sites = {"s":SITE}
    vacant = {"star":1}
    if multi:
        states.append(Species(id="free",phase="surface",occupancy={"b":1}))
        states[3].occupancy["b"] = 1
        sites["b"] = SITE
        vacant["free"] = 1
    return network(states,[
        event("adsorption",{"A":1,**vacant},{"ads":1},2*SITE/C/math.sqrt(KB*300./(2*math.pi*40*AMU)),
              location="surface",incident="A"),
        event("desorption",{"ads":1},{"A":1,**vacant},SITE,location="surface",desorption=True),
        event("deposition",{"ads":1},{"film":1,**vacant},3*SITE,location="surface")],sites)


def measure(actual,reference=0.,limit=1.e-10,relative=False):
    a,b = float(actual),float(reference)
    error = abs(a-b)/(abs(b) if relative else 1.)
    return dict(actual=a,reference=b,error=error,limit=limit,relative=relative,passed=math.isfinite(error) and error<=limit)


def rejects(fn):
    try:
        fn()
    except ValueError:
        return measure(1,1,0)
    return measure(0,1,0)


def compiler():
    checks = {}
    old = Mechanism()
    m = legacy_network(old).compile()
    surf = wall_model(True).compile()
    for name,rows,model in [("elements",m.A,m),("charge",[m.z],m),("sites",surf.B,surf)]:
        d = np.array(model.plus,dtype=np.int64)-np.array(model.minus,dtype=np.int64)
        checks[name] = measure(np.max(abs(np.asarray(rows)@d.T)),0,0)
    e = Species(id="e",charge=-1)
    checks["bad_attachment"] = rejects(lambda:network([gas("A"),e],[
        event("loss",{"e":1,"A":1},{"A":1},1.)]).compile())
    checks["missing_film"] = rejects(lambda:network([gas("A"),gas("B")],[
        event("loss",{"A":1,"B":1},{"B":1},1.)]).compile())
    bad = wall_model()
    bad.reactions[0].reactants.pop("star")
    checks["bad_site"] = rejects(bad.compile)
    law = event("power",{"A":1},{"B":1},3.,orders={"A":2},third_body={"B":.5})
    pair = network([gas("A"),gas("B")],[law]).compile()
    checks["orders_third_body"] = measure(pair.evaluate({"A":2,"B":5})["rates"][0],30.,1.e-12)
    zero = pair.evaluate({"A":2})["jacobian"]
    checks["zero_jacobian"] = measure(zero[3],6.,1.e-12)
    # Independent direct evaluation using the legacy Python definitions.
    densities = {k:(i+1)*1.e15 for i,k in enumerate(m.names)}
    result = m.evaluate(densities,500.,2.4)
    prod = np.zeros(len(m.gas))
    loss = prod.copy()
    rates,energy = [],np.zeros(4)
    for key in m.reactions:
        r = next(a for a in old.processes if a.name==key)
        rate = r.rate(500. if r.temperature=="gas" else 2.4)*math.prod(densities[k]**v for k,v in r.reactants.items())
        rates.append(rate)
        energy += rate*np.array([r.electron_loss_ev,r.gas_heat_ev,0.,r.radiation_ev])
        for i,k in enumerate(m.names):
            nu = r.products.get(k,0)-r.reactants.get(k,0)
            prod[i] += max(0,nu)*rate
            loss[i] += max(0,-nu)*rate
    for key,ref in (("rates",rates),("production",prod),("loss",loss),("source",prod-loss),("energy_ev",energy)):
        err = np.max(abs(np.array(result[key][:len(ref)])-ref)/np.maximum(1.,np.abs(ref)))
        checks["legacy_"+key] = measure(err,0,1.e-12)
    blocks = builtin()
    for k,count in dict(Ar=32,N2=109,N=12,O2=67,O=18,NO=102).items():
        checks["blocks_"+k] = measure(sum(b.target==k for b in blocks),count,0)
    checks["unclassified"] = measure(sum(b.process=="unclassified" for b in blocks),0,0)
    checks["oxygen_fine_structure"] = measure(sum(b.process=="atomic_fine_structure" for b in blocks),3,0)
    weights = populations(blocks,300.)
    for group in sorted({k[:2] for k in weights}):
        observed = {k:w for k,w in weights.items() if k[:2]==group}
        alone = populations(builtin([group[0]]),300.)
        checks["partition_"+group[0]] = measure(math.fsum(observed.values()),1.,1.e-14)
        checks["independent_"+group[0]] = measure(int(alone==observed),1,0)
    for b in blocks:
        if b.kind!="ATTACHMENT":continue
        checks["no_Boltzmann_"+b.target] = rejects(b.require_boltzmann)
        atoms = {"O":2} if b.target=="O2" else {"N":1,"O":1}
        chem = Chemistry(elements={"O":16.,"N":14.},species=[e,Species(id=b.target,composition=atoms),
               Species(id="O_minus",composition={"O":1},charge=-1),
               Species(id=b.products[0] if b.target=="NO" else "O",composition={"N" if b.target=="NO" else "O":1})],
               reactions=[b.attachment(1.)]).compile()
        checks["electron_sink_"+b.target] = measure(chem.evaluate({"e":1,b.target:1})["source"][0],-1,0)
        checks["mass_"+b.target] = measure(chem.masses[2],16*AMU+ME,1.e-15,True)
    return checks


def zero_d():
    a,b = gas("A",formation_ev=.01),gas("B",formation_ev=0.)
    forward = event("forward",{"A":1},{"B":1},2.,energy={"gas_heat":.01})
    reverse = event("reverse",{"B":1},{"A":1},1.,energy={"gas_heat":-.01})
    cfg = dict(density={"A":C},dt=1.,steps=40)
    r = Reactor(mechanism=network([a,b],[forward,reverse]),**cfg).solve()
    out = {"equilibrium":measure(r.density["B"]/C,2/3,1.e-10)}
    dimer = network([a,gas("AA",2)],[event("pair",{"A":2},{"AA":1},1/C)])
    d = Reactor(mechanism=dimer,**cfg).solve()
    out["dimer_atoms"] = measure(d.invariants["X"])
    ion = network([a,gas("ion",charge=1),Species(id="e",charge=-1)],[
        event("ionize",{"A":1},{"ion":1,"e":1},.1),event("recombine",{"ion":1,"e":1},{"A":1},.2/C)])
    charged = Reactor(mechanism=ion,**cfg).solve()
    out["ion_charge"] = measure(charged.invariants["charge"])
    out["ion_mass"] = measure(charged.invariants["mass"])
    cstr = Reactor(mechanism=network([a,b],[forward]),pressure=C*KB*300.,feed={"A":C},**cfg).solve()
    out["CSTR"] = measure(cstr.density["A"]/C,1/3,1.e-8)
    out["exhaust"] = measure(cstr.outlet_m3_s,1.,1.e-10)
    hot = Reactor(mechanism=network([a,b],[forward]),thermal="adiabatic",**cfg).solve()
    out["closed_energy"] = measure(hot.energy_J["required_bath"]/hot.energy_J["initial"],0.,1.e-8)
    out["temperature"] = measure(hot.temperature,300.+.01*EV/(1.5*KB),1.e-8,True)
    for multi in (False,True):
        m = wall_model(multi).compile()
        w = m.wall({"A":C})
        f = w["coverage"][m.surface.index("ads")]
        key = "multi" if multi else "pair"
        out[key+"_theta"] = measure(f,2-math.sqrt(3) if multi else 1/3,1.e-10)
        out[key+"_sites"] = measure(max(abs(f+t-1) for i,t in enumerate(w["coverage"]) if m.surface[i]!="ads"),0.,1.e-12)
        out[key+"_arrival"] = measure(w["incident"][0],w["reflected"][0]+w["adsorbed"][0],1.e-12,True)
        out[key+"_return"] = measure(w["net_gas_flux"][0],w["adsorbed"][0]-w["desorbed"][0],1.e-12,True)
        h = C*1.e-5
        def flux(x):return m.wall({"A":x})["net_gas_flux"][0]
        out[key+"_jac"] = measure(w["jacobian"][0],(flux(C+h)-flux(C-h))/(2*h),1.e-6,True)
    t = Reactor(mechanism=wall_model(),area=.1,surface_mode="transient",**cfg).solve()
    out["storage_atoms"] = measure(t.invariants["X"],0.,1.e-8)
    out["film_bound"] = measure(max(0.,t.solid_count["film"]/C-1),0.,1.e-12)
    out["film_inventory"] = measure(t.solid_count["film"]+t.surface_change["ads"],C-t.density["A"],1.e-8,True)
    return out

def flow_model(kind="film"):
    film = Species(id="film",phase="solid",composition={"X":1})
    laws = {
        "film":event("film",{"A":1},{"film":1},.02,location="surface"),
        "constant":event("film",{"A":1},{"film":1},.001*C,orders={},location="surface"),
        "etch":event("etch",{"film":1},{"A":1},.001*C,orders={},location="surface"),
    }
    return network([gas("A"),gas("B"),film],[] if kind=="inert" else [laws[kind]])


def flow_case(kind, axial=True, **kw):
    params = dict(mechanism=flow_model(kind),geometry="axial" if axial else "normal",length=.01,
                  area=.01,pressure=C*KB*300.,viscosity=2.e-5,cross_section=4.e-19,gap=.01,
                  inlet={"A":.3,"B":.7},perimeter=.2 if axial else 0.,
                  inlet_mass_flow=1.e-8 if axial else None)
    return Flow1D(**(params|kw)).solve()


def one_d():
    checks = {}
    inert = flow_case("inert")
    checks["constant_flow"] = measure(max(abs(m/1.e-8-1) for m in inert.mass_flow))
    checks["inactive_wall"] = measure(max(map(abs,inert.raw["net"])),0.,0.)
    checks["pressure"] = measure(inert.pressure_out,C*KB*300.,1.e-14,True)
    checks["viscous_drop"] = measure(inert.pressure_drop,8*math.pi*2.e-5*.01*1.e-8/(40*AMU*C*.01**2),1.e-10,True)
    for kind,sign in (("constant",-1),("etch",1)):
        r = flow_case(kind)
        checks["exhaust_"+kind] = measure(r.mass_flow[-1],1.e-8+sign*.2*.01*.001*C*40*AMU,1.e-8,True)
        checks["diffusion_"+kind] = measure(max(abs(a+b) for a,b in np.reshape(r.raw["diffusion"],(-1,2)))/1.e-8,0.,1.e-12)
    # Equal masses, binary Fick transport. The carrier B cannot enter the wall.
    # ln((1-Xw)/(1-Xin)) = k L Xw / D.
    lo,hi = 0.,.3
    for _ in range(60):
        x = (lo+hi)/2
        if math.log((1-x)/.7)>.2*x:lo=x
        else:hi=x
    errs = []
    for count in (8,16,32,64):
        r = flow_case("film",False,cells=count)
        errs.append(abs(r.fractions["A"][-1]-lo))
        checks[f"normal_{count}"] = measure(r.fractions["A"][-1],lo,1.e-3/count**2)
    checks["second_order"] = measure(math.log2(errs[-2]/errs[-1]),2.,.03)
    r = flow_case("inert",False,mechanism=wall_model(),surface_dt=.05)
    net,ads,solid = [r.raw[k][-1] for k in ("net","ads_storage","solid_mass")]
    checks["Stefan_storage"] = measure(net,ads+solid,1.e-10,True)
    checks["positive_storage"] = measure(int(ads>0 and solid>0),1,0)
    checks["Stefan_velocity"] = measure(r.raw["stefan_velocity"][-1],net/r.raw["density"][-1],1.e-12,True)
    high = flow_case("inert",pressure=2*C*KB*300.)
    checks["Kn_scaling"] = measure(high.Kn_gap[0]/inert.Kn_gap[0],.5,1.e-12)
    gradient = flow_case("inert",temperature=list(range(300,316)),area=[.01+.0001*i for i in range(16)])
    checks["Kn_gradient"] = measure(gradient.Kn_T[0],inert.Kn_gap[0]*16/300.,1.e-10,True)
    checks["Kn_density"] = measure(gradient.Kn_rho[0],inert.Kn_gap[0]*16/301.,1.e-10,True)
    return checks

def snapshot():
    from extraordinaryfem import chemistry
    xs = chemistry.CrossSections()
    digest = hashlib.sha256(b"".join(k.encode()+np.array(v,dtype="<f8").tobytes()
                                     for k,v in xs.channels.items())).hexdigest()
    # SHA-256 measured on the unmodified legacy classifier before bridging.
    expected = "7c17e351acd070c9ec7a599d9da28c75bed4ae744d545b4cbd1273dc1f10c1ff"
    out = {"legacy_channel_layout":measure(int(digest==expected),1,0)}
    old = Mechanism(enabled=False)
    te = 3.
    k = {key:float(value[0]) for key,value in xs.coefficients(xs.maxwell(te)).items()}
    k.update(Te=te,step=old.ar_stepwise*te**.67*math.exp(-4.2/te))
    m = legacy_network(old,k).compile()
    e,ar,n2,n,meta = 5.e16,1.e21,2.e20,5.e18,2.e16
    ai,bi,ni = 1.e16,3.e16,1.e16
    x = m.evaluate(dict(e=e,Ar=ar,N2=n2,N=n,Ar_meta=meta,Ar_plus=ai,N2_plus=bi,N_plus=ni),400.,te)
    src = dict(zip(m.gas,x["source"]))
    rec = old.n2_dissociative_recombination*math.sqrt(.5/te)*bi*e
    cx = old.ar_charge_transfer*ai*n2
    exchange = old.n_charge_transfer*ni*n2
    ref = dict(Ar_plus=e*(ar*k["Ar_ion"]+meta*k["step"])-cx,
               N2_plus=e*n2*k["N2_ion"]+cx+exchange-rec,
               N_plus=e*(n*k["N_ion"]+n2*k["N2_di"])-exchange,
               N=e*((2*k["N2_diss"]+k["N2_di"])*n2-n*k["N_ion"])+2*rec+exchange,
               Ar_meta=e*(ar*k["Ar_meta"]-meta*k["step"]))
    ref.update({key:e*n2*k[key] for key in ("N2_A","N2_B","N2_C")})
    ref["e"] = ref["Ar_plus"]+ref["N2_plus"]+ref["N_plus"]
    for name,value in ref.items():
        out[name] = measure(src[name],value,1.e-12,True)
    energy = e*(ar*k["Ar_loss"]+n2*k["N2_loss"]+n*k["N_loss"]+4.2*meta*k["step"])+1.5*te*rec
    out["electron_energy"] = measure(x["energy_ev"][0],energy,1.e-12,True)
    return out


def deterministic():
    code = """import hashlib,json
from validation.phase2b_1 import wall_model, flow_case, C
m=wall_model(True).compile()
v=[m.digest,m.wall({'A':C}),flow_case("constant").model_dump()]
print(hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest())"""
    return [subprocess.check_output([sys.executable,"-c",code],cwd=ROOT,text=True,
            env=dict(os.environ,OMP_NUM_THREADS=str(n),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(seed))).strip()
            for n,seed in ((1,5),(6,19))]


def native_audit():
    with tempfile.TemporaryDirectory() as tmp:
        build = runpy.run_path(str(ROOT/"tests/test_phase0.py"))["build_native"]
        exe = build(Path(tmp)/"phase0.exe")
        line = subprocess.check_output([exe,"saved_state"],text=True)
    _,clean,perturbed,cancel,invalid,unchanged,repeat = line.split()
    return dict(clean=measure(clean,0.,1.e-12),perturbation=measure(int(float(perturbed)>2.e-6),1,0),
                cancellation=measure(cancel,1,0),invalid=measure(invalid,44,0),
                read_only=measure(unchanged,1,0),repeat=measure(repeat,0,0)),line.strip()

def certification():
    failed = Project.from_template().set_parameters(size=.008,max_iterations=1,te_initial=20.,
               energy_adaptive=False,transport_adaptive=False).solve()
    # The scalar iteration reaches a provisional state that fails its
    # first frozen check. The coupled solution passes on its first try,
    # which would leave the recovery path untested.
    retry = Project.from_template("swp_300mm").set_parameters(size=.006,tolerance=.02,
               sheath_domain="fixed",max_iterations=160,cold_rates="legacy",triplet_solver="scalar").solve()
    s = failed.stats
    t = retry.stats
    checks = dict(exhausted_iters=measure(s["energy_inner_iters"],28,0),
                  exhausted_hits=measure(s["energy_inner_limit_hits"],2,0),
                  exhausted_flag=measure(s["energy_exact_at_exit"],0,0),
                  exhausted_rejected=measure(int(failed.convergence["converged"]),0,0),
                  retry=measure(int(t["final_residual_retries"]>0),1,0),
                  retry_pass=measure(int(retry.convergence["converged"]),1,0),
                  saved=measure(t["energy_local_residual"],0.,2.e-6))
    keys = ("energy_inner_residual","energy_local_residual","energy_exact_at_exit",
            "final_residual_retries","post_finish_check_failed","iterations")
    return checks,[{k:v for k,v in x.items() if k in keys or k.startswith("retry_post_finish")} for x in (s,t)]


def b1():
    from .bench_phase1 import CASES
    name,options = CASES["B1"]
    retries = []
    def progress(i,v):
        if v.get("final_residual_retries",0):
            retries.append(i)
    start = time.perf_counter()
    r = Project.from_template(name).set_parameters(**options).solve(progress=progress)
    elapsed = time.perf_counter()-start
    s = r.stats
    history = hashlib.sha256()
    for k,x in sorted(r.series.items()):
        if k.startswith("history_"):
            history.update(k.encode()+np.ascontiguousarray(x,dtype="<f8").tobytes())
    return dict(threads=int(os.environ["OMP_NUM_THREADS"]),elapsed=elapsed,nodes=len(r.mesh.points),
                core_seconds=s["core_seconds"],history_sha256=history.hexdigest(),
                solution_id=r.solution_id(),mesh=r.mesh.digest,convergence=r.convergence,
                levels=r.metadata["fmg_levels"],sheath=r.metadata["sheath_domain"]["history"],
                retry_observed=bool(retries),warnings=r.warnings,
                stats={k:s[k] for k in ("absorbed","reflected","ne_avg","Te_volume_average","dc_bias","iterations",
                    "energy_inner_residual","energy_local_residual","gas_heat_local_residual",
                    "ion_local_error","energy_exact_at_exit","transport_exact_at_exit","bias_field_exact",
                    "rf_exact_at_exit","post_finish_check_failed","final_energy_corrections")})


def main():
    if "--sample" in sys.argv:
        print(json.dumps(b1(),allow_nan=False))
        return
    start = time.perf_counter()
    report = {f.__name__:f() for f in (compiler,snapshot,zero_d,one_d)}
    report["certification"],stats = certification()
    report["native"],native = native_audit()
    digests = deterministic()
    report["compiler"]["reproducible"] = measure(int(digests[0]==digests[1]),1,0)
    samples = []
    for n in (1,6):
        cmd = [sys.executable,"-m","validation.phase2b_1","--sample"]
        out = subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS=str(n),
                             OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED="0"),check=True,text=True,stdout=subprocess.PIPE)
        samples.append(json.loads(out.stdout)|dict(command=cmd,exit_code=out.returncode))
    same = all(samples[0][k]==samples[1][k] for k in ("solution_id","mesh","history_sha256","convergence","stats"))
    report["B1"] = dict(bitwise=measure(int(same),1,0))
    for sample in samples:
        label = str(sample["threads"])+"T_"
        report["B1"][label+"converged"] = measure(int(sample["convergence"]["converged"]),1,0)
        for k in ("energy_exact_at_exit","transport_exact_at_exit","bias_field_exact","rf_exact_at_exit"):
            report["B1"][label+k] = measure(sample["stats"][k],1,0)
        report["B1"][label+"residual"] = measure(sample["stats"]["energy_local_residual"],0.,2.e-6)
        report["B1"][label+"post_finish"] = measure(sample["stats"]["post_finish_check_failed"],0,0)
    failed = [name+"."+k for name,checks in report.items() for k,c in checks.items() if not c["passed"]]
    doc = dict(checks=report,failing=failed,certification=stats,native=native,hash_seeds_5_19=digests,
               B1=samples,elapsed=time.perf_counter()-start,
               notes=["B1 timing spans cold Project.solve including mesh, rates, all coarse and sheath stages.",
                      "1D wall test uses a binary carrier with zero carrier flux and L=0.01 m.",
                      "Thermodynamic tests use manufactured data. These are numerical verification results."])
    path = Path(__file__).with_name("phase2b_1_results.json")
    path.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("checks",sum(map(len,report.values())),"failed",failed)
    for b in samples:print(b["threads"],b["elapsed"],b["solution_id"],b["stats"])
    if failed:raise SystemExit(1)


if __name__=="__main__":
    main()
