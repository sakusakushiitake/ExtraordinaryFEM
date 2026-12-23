"""Historical archive script tied to commit 354cb16~1.

Run python -m validation.phase2b_3a. All C2 replay files go to a temporary directory.
The 1D reference and matched tests use a uniform pair source for the sheath
comparison. Plasma chemistry is separately verified with prescribed reservoirs.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))
from validation._historical import require_historical_inputs
from extraordinaryfem import _core
from extraordinaryfem.chem_model import AMU
from extraordinaryfem.chemistry import EV,KB,ME
from extraordinaryfem.oxygen import (mechanism, OxygenSlab, continuation, sheath_reference, matched_wall,
                                  collision_manifest, EXCLUDED, GASES)
from validation import phase2b_2b as previous

OUTPUT=Path(__file__).with_name("phase2b_3a_results.json")


def transport():
    anti=equilibrium=fd=manufactured=0.
    for z in (-2,-1,1,2):
        def face(a,b,dv):
            return np.asarray(_core.charged_face(z,a,b,1.7,dv,.3,.3,2.))
        for dv in (-.6,-.03,0.,.1,.6):
            a,b=1.4,.9
            x=face(a,b,dv)
            anti=max(anti,abs(x[0]+face(b,a,-dv)[0]))
            equilibrium=max(equilibrium,abs(face(a,a*math.exp(z*dv/.3),dv)[0]))
            for j in range(3):
                y=np.array([a,b,dv])
                h=1.e-5
                d=np.eye(3)[j]*h
                diff=(face(*(y+d))[0]-face(*(y-d))[0])/(2*h)
                fd=max(fd,abs(x[j+1]-diff)/max(1.,abs(diff)))
        # Constant species in a quadratic potential. With unit permittivity
        # in elementary-charge units, -phi''=0.5. The manufactured volume
        # source for a constant species is z*mu*n*0.5.
        h=1/32
        phi=-.25*(np.arange(33)*h)**2
        flux=np.array([_core.charged_face(z,1.,1.,1/h,dv,.3,.3,2.)[0] for dv in -np.diff(phi)])
        manufactured=max(manufactured,np.max(abs(np.diff(flux)/h-z)),np.max(abs(-np.diff(phi,2)/h**2-.5)))
    return dict(antisymmetry=float(anti),equilibrium=float(equilibrium),sg_jacobian=float(fd),
                manufactured=float(manufactured))


def conservation(practical):
    spec=mechanism(practical,secondary=.05)
    m=spec.compile()
    S=np.array(m.plus,dtype=np.int64)-np.asarray(m.minus,dtype=np.int64)
    A=np.array(m.A,dtype=np.int64)
    E=S@m.z+m.electrode
    zero=lambda a:int(np.max(np.abs(a),initial=0))
    return dict(species=m.gas,reactions=len(m.reactions),elements=zero(S@A.T),charge=zero(E),
                sites=zero(S@np.asarray(m.B,dtype=np.int64).reshape((-1,len(m.names))).T),
                electrode_channels=sum(v!=0 for v in m.electrode),
                sources=[r.model_dump(mode="json") for r in spec.reactions],digest=m.digest)


def chemical(slab):
    m=slab.network
    s=slab.state
    value=slab.view.evaluate(s)
    deriv=slab.view.derivative(s)
    keys=[k for k in value if k.startswith("k/")]
    gas={"e":1.e16,"O_minus":2.e16,"Ar_plus":1.e16,"O2_plus":1.5e16,"O_plus":.5e16,
         "Ar":3.e20,"O2":3.e20,"O":3.e19,"O2_a":1.e18,"Ar_meta":1.e16,"O_D":1.e15}
    def evaluate(x,value,deriv,T):
        return m.context(x,Te=T,Tg=300.,moments={k:value[k] for k in keys},derivatives={k:deriv[k] for k in keys})
    base=evaluate(gas,value,deriv,s.Te)
    J=np.array(base["jacobian"]).reshape(len(gas),-1)
    errors={}
    for i,k in enumerate(m.gas):
        h=gas[k]*1.e-4
        plus,minus=[np.array(evaluate(gas|{k:gas[k]+sign*h},value,deriv,s.Te)["source"]) for sign in (1,-1)]
        slope=(plus-minus)/(2*h)
        errors[k]=float(max(abs(slope-J[:,i]))/max(1.,max(abs(J[:,i]))))
    h=1.e-6*s.Te
    def source(t):return np.array(evaluate(gas,slab.view.evaluate(replace(s,Te=t)),deriv,t)["source"])
    a=(source(s.Te+h)-source(s.Te-h))/(2*h)
    errors["Te"]=float(max(abs(a-base["dTe"]))/max(abs(a)))
    return dict(errors=errors,maximum=max(errors.values()),z2=base["ion_z2_density"][0])


def quasineutral(alpha,Te,Tminus,mass,ne):
    # The zero-Debye-length solution of (x^2 u^2)'=2 x^2 psi'
    # gives x^2=P*integral(P dpsi), P=ne+nminus. First sonic point.
    tau=Tminus/Te
    def sonic(y):
        e=math.exp(-y)
        m=alpha*math.exp(-y/tau)
        I=(1-e)+tau*(alpha-m)
        return I/(e+m)-(e+m)/(e+m/tau)
    a=0.
    for b in np.linspace(.0005,2.,4000):
        if sonic(b)>0:break
        a=b
    else:raise ValueError("No quasineutral sonic point")
    for _ in range(60):
        mid=(a+b)*.5
        if sonic(mid)>0:b=mid
        else:a=mid
    e=ne*math.exp(-b)
    m=ne*alpha*math.exp(-b/tau)
    wall=matched_wall([e+m],[mass],ne=e,negative=m,Te=Te,Tminus=Tminus,reflection=1.)
    return dict(edge_drop=b*Te,alpha_s=m/e,sheath_drop=wall["drop"],velocity=wall["velocity"][0],
                ion_flux=wall["positive"],wall_drop=b*Te+wall["drop"],
                current_error=abs(wall["current"])/(EV*wall["positive"]))


def walls():
    masses=np.array([39.948,31.9988,15.9994])*AMU
    n=1.e16
    T,Tm=3.,.15
    errors=[]
    for alpha in (0.,.01,1.,5.):
        r=matched_wall([(1+alpha)*n],masses[:1],ne=n,negative=n*alpha,Te=T,Tminus=Tm)
        target=math.sqrt(EV*T/masses[0]*(1+alpha)/(1+alpha*T/Tm))
        errors.append(dict(alpha_s=alpha,calculated=r["velocity"][0],reference=target,
                           relative=abs(r["velocity"][0]/target-1.)))
    densities=n*np.array([.65,.5,.15])
    modes={}
    for key,ratios in (("individual",()),("presheath",[1.,1.1,1.2])):
        y=matched_wall(densities,masses,ne=n,negative=.3*n,Te=T,Tminus=Tm,ratios=ratios)
        y["criterion_error"]=abs(float(EV*sum(densities/(masses*y["velocity"]**2))/(n/T+.3*n/Tm)-1))
        y["floating_error"]=abs(y["current"])/(EV*y["positive"])
        modes[key]=y
    y=matched_wall([1.3*n],masses[:1],ne=n,negative=.3*n,Te=T,Tminus=Tm,drop=.3,reflection=.25)
    ratio=y["negative"]/(.3*n*math.sqrt(EV*Tm/(2*math.pi*15.9994*AMU)))
    return dict(single=errors,multi=modes,negative_flux=y["negative"],suppression=ratio,
                suppression_reference=.75*math.exp(-.3/Tm))


def sheath_cases():
    records=[]
    for alpha in (0.,1.,2.,4.):
        matched=quasineutral(alpha,3.,.15,39.948*AMU,1.e16)
        for sg in (False,True):
            rows=[]
            for step in (.2,.1,.05,.025):
                r=sheath_reference(alpha=alpha,step_debye=step,sg=sg)
                rows.append(dict(step_debye=step,nodes=len(r["x"]),**{k:v for k,v in r.items() if np.isscalar(v)}))
            moving=("wall_drop","ion_flux","electron_flux")
            fine,coarse=rows[-1],rows[-2]
            changes={k:abs(fine[k]/coarse[k]-1.) for k in moving}
            diff={k:matched[k]/fine[k]-1. for k in ("ion_flux","sheath_drop","wall_drop")}
            records.append(dict(alpha=alpha,sg=sg,matched=matched,rows=rows,grid_changes=changes,
                                relative=diff,comparison_pass=all(abs(v)<=.05 for v in diff.values())))
    return records


def cache_check():
    c,s=previous.settings(previous.CASES_C2[0])
    # Distinct near-front states in the same simplex and interval.
    states=[replace(s,Te=s.Te+i*1.e-8) for i in range(32)]
    c.prepare(states)
    c.witness.clear()
    t=perf_counter()
    for x in states:c.direct(replace(x,Te=x.Te*(1+.375*.012)))
    baseline=perf_counter()-t
    before=c.stats["witness_checks"]
    t=perf_counter()
    v=c.prepare(states,front=[c.state_key(states[-1])])
    elapsed=perf_counter()-t
    checks=c.stats["witness_checks"]-before
    keys=["mobility_N","diffusion_N","attachment_N","ionization_N"]
    expanded=v.native.expand([x.point() for x in states],[x.Te for x in states],
                             [v.keys.index(k) for k in keys],0)
    scalar=[[f(x)[k] for f in (v.evaluate,v.derivative) for k in keys] for x in states]
    return dict(cells=len(states),witnesses=checks,seconds_per_state_policy=baseline,
                seconds_region_policy=elapsed,speedup=baseline/elapsed,
                expansion_max=float(np.max(abs(np.asarray(expanded)-scalar))),
                diagnostic=c.stats)


def native():
    with tempfile.TemporaryDirectory() as tmp:
        exe=runpy.run_path(str(ROOT/"tests/test_phase0.py"))["build_native"](Path(tmp)/"phase0.exe")
        lines=subprocess.check_output([exe,"charge_blocks"],text=True).splitlines()
        storage=subprocess.check_output([exe,"charge_rows"],text=True).split()
    return dict(blocks=[dict(width=int(n),fp64=float(fp),mixed=float(mixed),difference=float(err),
                        overflow_fallback=bool(int(fallback)),bitwise=True)
                 for _,n,fp,mixed,err,fallback in (line.split() for line in lines)],
                transient=float(storage[1]),steady=float(storage[2]),charge=float(storage[3]))

def scalar_result(r):
    out={k:v for k,v in r.items() if k not in ("state","history","history_inverse_dt","events") and not isinstance(v,np.ndarray)}
    out.update(density_min=min(float(r[f"n{i}"].min()) for i in range(5)),
               ne_max=float(r["n0"].max()),negative_max=float(r["n4"].max()),
               oxygen_ion_max=float(max(r[f"n{i}"].max() for i in (2,3,4))),
               Te_min=float(r["Te"].min()),Te_max=float(r["Te"].max()),
               wall_flux=r["wall_flux"].tolist(),species_residual=r["species_residual"].tolist(),
               history=r["history"].tolist(),history_inverse_dt=r["history_inverse_dt"].tolist(),
               finite=all(np.isfinite(x).all() for x in r.values() if isinstance(x,np.ndarray)))
    return out


def profile(r):
    return {k:r[k].tolist() for k in ("x","n0","n1","n2","n3","n4","potential","Te","alpha")}


def deterministic():
    s=OxygenSlab()
    r=s.solve()
    v=sheath_reference(sg=True)
    digest=hashlib.sha256()
    for group in (r,v):
        for key,x in sorted(group.items()):
            if isinstance(x,(int,float,np.ndarray)):
                digest.update(key.encode()+np.asarray(x,dtype="<f8").tobytes())
    digest.update(s.cache.fingerprint().encode())
    return digest.hexdigest()


def recheck_c2():
    # Never write to previous.OUTPUT in the checkout.
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/"c2.json"
        cmd=[sys.executable,"-c","from validation import phase2b_2b as v; import pathlib,sys; "
             "v.OUTPUT=pathlib.Path(sys.argv[1]); v.suite()",str(dest)]
        subprocess.run(cmd,cwd=ROOT,check=True)
        return json.loads(dest.read_text(encoding="utf8"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",type=Path,help="Fresh C2 replay from the same build; otherwise run its full suite")
    args=parser.parse_args()
    require_historical_inputs(Path(__file__).name,[previous.OUTPUT])
    start=perf_counter()
    if args.replay:
        if args.replay.resolve()==previous.OUTPUT.resolve():raise ValueError("Do not use the historical C2 report")
        replay=json.loads(args.replay.read_text(encoding="utf8"))
    else:replay=recheck_c2()
    gates={}
    def below(name,value,limit):
        gates[name]=dict(value=float(value),limit=limit,passed=bool(abs(value)<limit))
    def exact(name,ok):
        gates[name]=dict(passed=bool(ok))
    historical=json.loads(previous.OUTPUT.read_text(encoding="utf8"))
    exact("C2_replay",len(replay["checks"])==45 and all(replay["checks"].values()) and not replay["failures"])
    for name,ref in historical["holdout_1T"]["data"].items():
        r=replay["holdout_1T"]["data"][name]
        exact(name+"_moments",ref["interpolated"]==r["interpolated"] and ref["errors"]==r["errors"])
    for key,ref in historical["coupled"].items():
        a=replay["coupled"][key]
        exact(key+"_legacy_fields",ref["field_sha256"]==a["field_sha256"] and ref["physics"]==a["physics"])
    doc=dict(c2=dict(checks=replay["checks"],elapsed_s=replay["elapsed_s"],
                     holdouts={k:v["errors"] for k,v in replay["holdout_1T"]["data"].items()}),
             mechanism=dict(reduced=conservation(False),practical=conservation(True),excluded=EXCLUDED,
                            collisions=collision_manifest(),reduced_collisions=collision_manifest(False)),
             notes=["The C2 replay is independent of the archived C2 outputs.",
                    "Planar half-slab, 300 K, prescribed neutral reservoirs. Spatial charged transport and electron energy are solved.",
                    "Neutral exchange closes the specified open reservoirs; neutral reactions and wall inventories are external sinks.",
                    "Total energy is electron power transferred to collisions, charged wall and ion work. No gas heat or film equation.",
                    "Charge mobilities and Tminus are declared sensitivity inputs. No experimental calibration.",
                    "Resolved sheath: uniform cold ion production, reflected negative ions, absorbing floating wall. Source length sets the grid.",
                    "Quasineutral reference uses first sonic point. Resolved sheath reports the outermost transition.",
                    "The 5 percent matched approximation target is separate from discretization and residual gates."])
    for tag in ("reduced","practical"):
        t=doc["mechanism"][tag]
        exact(tag+"_integer",t["elements"]==t["charge"]==t["sites"]==0 and t["electrode_channels"]>0)
    doc["transport"]=transport()
    for k,b in dict(antisymmetry=1.e-13,equilibrium=1.e-11,sg_jacobian=1.e-6,manufactured=1.e-9).items():
        below(k,doc["transport"][k],b)
    print("C2 and SG",flush=True)
    doc["native"]=native()
    x=doc["native"]
    exact("storage",x["transient"]==1. and x["steady"]==x["charge"]==0.)
    for r in x["blocks"]:
        exact(f"blocks{r['width']}",r["bitwise"] and r["overflow_fallback"] and
              max(r["mixed"],r["fp64"],r["difference"])<1.e-10)
    doc["cache"]=cache_check()
    exact("region",doc["cache"]["witnesses"]<doc["cache"]["cells"] and doc["cache"]["expansion_max"]==0.)
    doc["walls"]=walls()
    below("bohm",max(x["relative"] for x in doc["walls"]["single"]),1.e-8)
    below("barrier",doc["walls"]["suppression"]/doc["walls"]["suppression_reference"]-1,1.e-12)
    for k,v in doc["walls"]["multi"].items():
        below(k+"_bohm",v["criterion_error"],1.e-8)
        below(k+"_floating",v["floating_error"],1.e-7)
    doc["sheaths"]=sheath_cases()
    doc["matched_target_misses"]=[]
    for r in doc["sheaths"]:
        key=f"reference_{r['alpha']}_{r['sg']}"
        below(key+"_grid",max(r["grid_changes"].values()),.01)
        below(key+"_current",max(x["floating_error"] for x in r["rows"]),1.e-7)
        below(key+"_discrete",max(x[k] for x in r["rows"] for k in
            ("poisson_defect","momentum_defect","continuity_defect")),1.e-9)
        if not r["comparison_pass"]:doc["matched_target_misses"].append(key)
    doc["reference_limits"]={}
    for alpha in (2.5,3.):
        try: doc["reference_limits"][str(alpha)]=sheath_reference(alpha=alpha)["sheath_drop"]
        except ValueError as e:doc["reference_limits"][str(alpha)]=str(e)
    slab=OxygenSlab()
    doc["chemistry_jacobian"]=chemical(slab)
    below("chemical_jacobian",doc["chemistry_jacobian"]["maximum"],1.e-6)
    runs={}
    for n in (16,32,64,128,256):
        r=slab.solve(cells=n)
        runs[f"mesh_{n}"]=scalar_result(r)
        if n==128:doc["profile_128"]=profile(r)
    for n in (64,128,256):
        below(f"front_{n}",(runs[f"mesh_{n}"]["x_front"]-runs[f"mesh_{n//2}"]["x_front"])/.03,.01)
    for x in (0.,.02,.1,.9,1.):
        runs[f"oxygen_{x}"]=scalar_result(OxygenSlab(x=x).solve())
    exact("pure_Ar",runs["oxygen_0.0"]["oxygen_ion_max"]==0)
    r=continuation([(0.,0.),(.1,0.),(.1,.35),(.25,.7),(.5,1.)])
    runs["continued"]=scalar_result(r)
    doc["slabs"]=runs
    for case,r in runs.items():
        exact(case+"_state",r["finite"] and r["density_min"]>=0 and r["status"]=="sustained" and
              r["pseudo_inverse_dt"]==0 and r["inputs"]["eta"]==1 and r["converged"])
        for k,limit in dict(species_error=1.e-6,electron_residual=1.e-6,poisson_error=1.e-6,
            particle_error=1.e-8,element_error=1.e-8,current_error=1.e-9,wall_current_error=1.e-7,
            event_source_error=1.e-8,electrode_error=1.e-9,energy_local_residual=2.e-6,total_energy_error=1.e-5).items():
            below(case+"_"+k,r[k],limit)
    cmd=[sys.executable,"-c","from validation.phase2b_3a import deterministic; print(deterministic())"]
    doc["thread_digests"]=[subprocess.check_output(cmd,cwd=ROOT,text=True,env=dict(os.environ,
                 OMP_NUM_THREADS=str(i),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(13*i))).strip() for i in (1,6)]
    exact("thread_reproducibility",len(set(doc["thread_digests"]))==1)
    doc.update(checks=gates,numerical_failures=[k for k,v in gates.items() if not v["passed"]],
               elapsed_excluding_separate_replay_s=perf_counter()-start)
    OUTPUT.write_text(json.dumps(doc,indent=2,allow_nan=False,default=lambda x:x.tolist())+"\n",encoding="utf8")
    print(len(gates),"checks, numerical failures",doc["numerical_failures"],"matched misses",doc["matched_target_misses"])
    if doc["numerical_failures"]:raise SystemExit(1)


if __name__=="__main__":
    main()
