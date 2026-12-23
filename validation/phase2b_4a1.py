"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Synthetic verification only. All densities and rates are particle based."""
from pathlib import Path
import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from pydantic import ValidationError
from extraordinaryfem import _core
from extraordinaryfem.pecvd import (PECVD,PrescribedPlasma,SurfaceMaterial,Feed,Outlet,
                                     cylinder,r0,supply_limit)
from extraordinaryfem.chem_model import Chemistry,Species,Reaction,AMU
from extraordinaryfem.chemistry import KB,ME
from extraordinaryfem.reactor import Flow1D
from extraordinaryfem.collision_data import CollisionDataset,synthetic_ci

OUT=Path(__file__).with_name("phase2b_4a1_results.json")


def slab():
    # The reservoir plane is at z=L, the reactive wall at z=0.
    m=Chemistry(elements={"Si":28.,"Ar":39.948},
        species=[Species(id="Ar",composition={"Ar":1},diffusion=.25),
                 Species(id="Si",composition={"Si":1},diffusion=.22),
                 Species(id="Si_bulk",phase="solid",composition={"Si":1})],
        reactions=[Reaction(id="stick",location="surface",incident="Si",reactants={"Si":1},
                    products={"Si_bulk":1},prefactor=.0005,materials=("wafer",),source="R0")])
    f=Feed(composition={"Ar":.8,"Si":.2})
    model=PECVD(mechanism=m,feed=f,plasma=PrescribedPlasma(ion_flux=0.),tolerance=1.e-13)
    r=model.solve(cylinder(6,8,.15,.06,.15,True),normal=True)
    a=Flow1D(mechanism=m,material="wafer",geometry="normal",length=.06,cells=8,area=math.pi*.15**2,
             pressure=model.outlet.pressure,temperature=300,inlet=f.composition,viscosity=model.viscosity,
             cross_section=model.cross_section,gap=.06).solve()
    ref=np.array(a.fractions["Si"])[:,None]
    profile=r.nodes["X_Si"].reshape(9,7)[-2::-1]
    mass=float(-r.raw["outlet"].sum())
    return dict(profile_reference=ref[:,0].tolist(),profile_2d=profile[:,0].tolist(),
                error=float(np.max(abs(profile/ref-1))),flow_error=abs(mass/a.mass_flow[0]-1),
                mass_reference=a.mass_flow[0],mass_2d=mass,stats=r.stats)


def sites():
    model=r0()
    net=model.compile("wafer")
    n=dict(H=4.e17,SiH3=1.e18)
    inc={"Ar_plus":5.e17}
    energy={"Ar_plus":20.}
    a=net.wall(n,incident=inc,energy=energy,Tg=300.,Tw=400.)
    v=lambda k:math.sqrt(KB*300./(2*math.pi*net.masses[net.gas.index(k)]))
    adsorb=.0002*n["SiH3"]*v("SiH3")+.00015*n["H"]*v("H")
    release=.0003*n["H"]*v("H")+1.e18*math.sqrt(400./300.)+.15*5.e17*2.
    exact=adsorb/(adsorb+release)
    k=net.surface.index("H_ads")
    model=Chemistry(elements={"H":1.},sites={"a":1.e18,"b":2.e18},
        species=[Species(id="H",composition={"H":1}),
                 Species(id="va",occupancy={"a":1},phase="surface"),
                 Species(id="vb",occupancy={"b":1},phase="surface"),
                 Species(id="bridge",composition={"H":1},occupancy={"a":1,"b":1},phase="surface")],
        reactions=[Reaction(id="load",location="surface",reactants=dict(H=1,va=1,vb=1),
                    products=dict(bridge=1),prefactor=.4,source="synthetic"),
                   Reaction(id="unload",location="surface",products=dict(H=1,va=1,vb=1),
                    reactants=dict(bridge=1),prefactor=1.e18,source="synthetic")])
    t=model.compile().boundary({"H":1.e18})["coverage"]
    return dict(two_state=a["coverage"][k],reference=exact,error=abs(a["coverage"][k]-exact),
                multisite=t,site_error=max(abs(t[0]+t[2]-1),abs(t[1]+.5*t[2]-1)),
                catalyst_consumption=a["taken"][net.gas.index("Ar_plus")])


def mms():
    levels=[8,16,32]
    errors=[_core.diffusion_mms(k)["errors"] for k in levels]
    return dict(N=levels,errors=errors,orders=[math.log2(a[1]/b[1]) for a,b in zip(errors,errors[1:])])


def release():
    """An initial Si inventory deliberately produces more than the feed."""
    m=r0()
    m.species=[s for s in m.species if s.phase=="gas" or s.id in ("vacant","Si_bulk")]
    m.species.append(Species(id="Si_ads",phase="surface",occupancy={"s":1},composition={"Si":1}))
    m.sites={"s":1.e20}
    m.reactions=[Reaction(id="release",reactants={"Si_ads":1},products={"Si_bulk":1,"vacant":1},
                          location="surface",event="incorporation",prefactor=5.e20,source="synthetic")]
    return PECVD(mechanism=m,surface_dt=.1,wafer=SurfaceMaterial(name="wafer",coverage={"Si_ads":.95}))


def cases():
    return {"standard":PECVD(),
        "heated":PECVD(gas_heat=True,species_conductivity={"H2":.1},
                        wafer=SurfaceMaterial(name="wafer",temperature=350.,heating_W=5.)),
        "fixed":PECVD(feed=Feed(condition="fixed_mole_fraction")),
        "balanced":PECVD(plasma=PrescribedPlasma(mode="balanced")),
        "external":PECVD(plasma=PrescribedPlasma(mode="external")),
        "transient":PECVD(surface_dt=.1,wafer=SurfaceMaterial(name="wafer",coverage={"H_ads":.9})),
        "no_Si":PECVD(feed=Feed(composition={"Ar":1.})),
        "argon_carrier":PECVD(feed=Feed(composition={"Ar":.9,"SiH4":.1}))}


def fingerprint(r):
    h=hashlib.sha256()
    for name,v in sorted(r.raw.items()):
        h.update(name.encode());h.update(np.asarray(v,dtype="<f8").tobytes())
    return h.hexdigest()


def rejected(fn):
    try:fn()
    except (ValueError,RuntimeError,ValidationError):return True
    return False


def manifests():
    a,raw=synthetic_ci()
    net=r0().compile()
    h,_=a.compile(net).verify(raw)
    row=a.model_dump()
    def bad(kind):
        x=a.model_dump()
        c=x["channels"][1]
        if kind=="duplicate":
            x["channels"].append(c|dict(id="partial",block=2,inclusion="partial"))
        if kind in ("IONIZATION","ATTACHMENT"):
            c.update(kind=kind,branches=[])
        if kind=="branch":c["branches"][0]["probability"][0]=.7
        if kind=="charge":c["branches"][0]["products"].pop("SiH3_plus")
        CollisionDataset.model_validate(x).compile(net)
    checks={k:rejected(lambda:bad(k)) for k in ("branch","duplicate","charge","IONIZATION","ATTACHMENT")}
    # Temporary synthetic bytes intentionally outside the checkout. No
    # physical third-party data or persistent catalogue is installed.
    home=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
    with tempfile.TemporaryDirectory(dir=home) as d:
        path=Path(d)/"fixture.txt"
        path.write_bytes(raw)
        user=CollisionDataset.model_validate(row|dict(origin="user_local",source="https://example.invalid/test-only"))
        digest,channels=user.register_local(path,net)
        checks["exact"]=len(channels)==2 and digest==user.verify(raw)[0]
        path.write_bytes(raw+b" ")
        checks["tamper"]=rejected(lambda:user.register_local(path,net))
        checks["repository"]=rejected(lambda:user.register_local(Path(__file__),net))
    return dict(checks=checks,fidelity=a.data_fidelity,synthetic_digest=h,synthetic_sha=a.sha256)


def bad_meshes():
    def attempt(negative):
        mesh=cylinder()
        if negative:
            # Obtuse angle at node 1 while retaining the Cartesian coordinates.
            mesh.triangles[0]=[0,1,15]
        else:
            mesh.points[:,0]+=mesh.points[:,1]*.05
        try:PECVD().solve(mesh)
        except ValueError as exc:
            return ("Negative transmissibility" if negative else "Nonorthogonal") in str(exc)
        return False
    return [attempt(q) for q in (False,True)]


def native():
    with tempfile.TemporaryDirectory() as d:
        start=time.perf_counter()
        exe=runpy.run_path(str(ROOT/"tests/test_phase0.py"))["build_native"](Path(d)/"c4_check.exe")
        p=subprocess.run([exe,"c4"],check=True,text=True,capture_output=True)
        keys=["area","antisymmetry","diffusion","jacobian","off_diagonal","catalyst","electrode"]
        return dict(zip(keys,map(float,p.stdout.split()[1:])),seconds=time.perf_counter()-start,exit_code=p.returncode)


def run():
    start=time.perf_counter()
    data=dict(fidelity="synthetic",reference_commit="6f140c4",cases={},checks={})
    def check(k,condition):
        data["checks"][k]=bool(condition)
    net=r0().compile("wafer")
    S=(np.array(net.plus)-np.array(net.minus)).T
    data["invariants"]=dict(elements=(np.array(net.A)@S).tolist(),
        sites=(np.array(net.B)@S).tolist(),charge=(np.array(net.z)@S+net.electrode).tolist())
    check("integers",all(not np.any(v) for v in data["invariants"].values()))
    a=data["native"]=native()
    for key in ("area","antisymmetry","diffusion"):check(key,a[key]<1.e-13)
    for key in ("jacobian","off_diagonal"):check(key,a[key]<1.e-6)
    check("trigger",a["catalyst"]==0)
    check("electrode",abs(a["electrode"]/(-.6*ME)-1)<1.e-13)
    b=data["sites"]=sites()
    check("sites",b["site_error"]<1.e-11 and b["error"]<1.e-11 and b["catalyst_consumption"]==0)
    z=data["mms"]=mms()
    check("quadratic",max(x[0] for x in z["errors"])<1.e-10)
    check("order",min(z["orders"])>=1.8)
    d=data["slab"]=slab()
    check("1D",d["error"]<1.e-8 and d["flow_error"]<1.e-8)
    area=math.pi*.15**2
    # Independent molar check, using the rounded 28 g/mol benchmark.
    ref=5.e-6*.9*101325./(8.31446261815324*273.15)*.028/(2329.*area)*1.e10
    data["ceiling"]=dict(sccm=5.,fraction=.9,std_K=273.15,std_Pa=101325.,molar_kg=.028,
        density=2329.,area_m2=area,molar_A_min=ref,particle_A_min=supply_limit(Feed(),net,area,2329.),
        reference_A_min=341.47,relative_error=abs(ref/341.47-1))
    check("feed ceiling",abs(ref/341.47-1)<1.e-4 and abs(data["ceiling"]["particle_A_min"]/ref-1)<1.e-8)
    dead=r0()
    dead.reactions=[]
    state=dead.compile().boundary({},{"H_ads":.38})
    data["stopped_surface"]=dict(initial=.38,final=state["coverage"][1],nonunique=state["diagnostics"][2],
                                 history_dependent=state["diagnostics"][3])
    check("dead surface",state["coverage"][1]==.38 and state["diagnostics"][2:4]==[1.,1.])
    for key,problem in (cases()|{"Si_release":release()}).items():
        t=time.perf_counter()
        r=problem.solve()
        item=data["cases"][key]=r.summary()|dict(seconds=time.perf_counter()-t,hash=fingerprint(r),
            Kn_max={k:float(v.max()) for k,v in r.nodes.items() if k.startswith("Kn_")},
            gas_temperature_range=[float(r.nodes["Tg"].min()),float(r.nodes["Tg"].max())])
        s=r.stats;si=r.ledger["Si"]
        check(key+"/steady_flow",r.convergence["converged"] and max(s["continuity_residual"],s["momentum_residual"])<1.e-6)
        check(key+"/conservation",max(s["element_error"],s["mass_error"])<1.e-8)
        check(key+"/face",max(s["flux_closure"],s["diffusion_closure"])<1.e-13)
        check(key+"/algebra",max(r.ledger[k][metric] for k in ("Si","H","Ar","mass","charge")
                                         for metric in ("interface_error","identity_error"))<1.e-12)
        check(key+"/guard",not any(r.assessment[k] for k in ("design_eligible","experimentally_validated","recommendation_eligible")))
        if key=="standard":
            check("Si",si["utilization_certified"] and abs(si["actual_inlet"]/si["nominal"]-1)<1.e-8
                  and 0<=si["utilization_actual"]<=1 and r.wafer_full["mean_A_min"]<=ref)
            corner=set(r.projections["wafer"]["nodes"])&set(r.projections["side"]["nodes"])
            assert len(corner)==1
            node=next(iter(corner))
            item["corner_rates_m_s"]={k:float(a["deposition_rate"][a["nodes"]==node][0])
                                       for k,a in r.projections.items() if node in a["nodes"]}
            item["corner_mixing_count"]=int(len(set(item["corner_rates_m_s"].values()))!=2)
            check("corner",item["corner_mixing_count"]==0 and len(r.projections)==3)
        if key=="Si_release":
            check("inventory release",si["ads_storage"]<0 and si["wafer"]>si["nominal"]
                  and si["utilization_nominal"] is None and si["utilization_actual"] is None
                  and not si["utilization_certified"])
        if key=="fixed":check("mismatch",si["actual_inlet"]>si["nominal"] and "feed_flux_mismatch" in r.warnings)
        if key=="heated":check("heat",s["gas_energy_error"]<1.e-8 and np.ptp(r.nodes["Tg"])>0 and not r.metadata["thermochemistry_complete"])
        if key=="external":check("external",si["external"]>0 and si["utilization_nominal"] is None)
        if key=="balanced":check("balanced",si["external"]==0 and np.any(r.raw["charged_mass_flow"]))
        if key in ("transient","no_Si"):check(key+"/utilization",si["utilization_actual"] is None)
    # Separate actual R0 mesh dependence from the order test of the smooth MMS.
    data["grid_diagnostics"]={}
    for label in ("standard","heated"):
        seq=data["grid_diagnostics"][label]=[]
        for nr in (6,12,24):
            mesh=cylinder(nr,2*nr//3)
            t=time.perf_counter()
            r=cases()[label].solve(mesh)
            seq.append(dict(nr=nr,nz=2*nr//3,nodes=len(mesh.points),seconds=time.perf_counter()-t,
                            peak_process_MiB=psutil.Process().memory_info().peak_wset/2**20,
                            wafer=r.wafer_full,element_error=r.stats["element_error"],
                            converged=r.convergence["converged"]))
        check(label+"/grid",all(x["converged"] for x in seq))
    data["rejected_meshes"]=bad_meshes()
    check("geometry",all(data["rejected_meshes"]))
    data["manifest"]=manifests()
    check("manifest",all(data["manifest"]["checks"].values()))
    data["parallel"]={}
    for nt in (1,6):
        env=dict(os.environ,OMP_NUM_THREADS=str(nt),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(nt))
        child=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker"],env=env,text=True,
                             capture_output=True,check=True)
        data["parallel"][nt]=json.loads(child.stdout)
    check("thread identity",data["parallel"][1]["hash"]==data["parallel"][6]["hash"])
    data["elapsed"]=time.perf_counter()-start
    data["peak_rss_MiB"]=psutil.Process().memory_info().peak_wset/2**20
    OUT.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    failed=[k for k,ok in data["checks"].items() if not ok]
    print(len(data["checks"])-len(failed),"/",len(data["checks"]),failed)
    print("SHA256",hashlib.sha256(OUT.read_bytes()).hexdigest())
    if failed:raise SystemExit(1)


if __name__=="__main__":
    if "--worker" in sys.argv:
        t=time.perf_counter()
        r=cases()["heated"].solve()
        print(json.dumps(dict(hash=fingerprint(r),threads=_core.rate_threads(),seconds=time.perf_counter()-t,
                              peak_rss_MiB=psutil.Process().memory_info().peak_wset/2**20)))
    else:run()
