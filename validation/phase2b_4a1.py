"""Independent surface chemistry, conservation and diffusion checks."""
from pathlib import Path
import json
import math
import os
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from pydantic import ValidationError
from extraordinaryfem import _core
from extraordinaryfem.pecvd import Feed,supply_limit
from extraordinaryfem.chem_model import Channels,Chemistry,Species,Reaction
from extraordinaryfem.chemistry import KB,ME
from extraordinaryfem.collision_data import CollisionDataset,synthetic_ci


def r0():
    """Synthetic conservation problem. Rounded mass 28 u defines the fixture."""
    src="analytic synthetic R0, not calibrated"
    species=[]
    for k,a,z,D,cv in [
        ("Ar",dict(Ar=1),0,.25,1.5),("SiH4",dict(Si=1,H=4),0,.22,3.),
        ("SiH3",dict(Si=1,H=3),0,.26,3.),("H",dict(H=1),0,1.2,1.5),
        ("H2",dict(H=2),0,.9,2.5),("Ar_plus",dict(Ar=1),1,None,1.5),
        ("SiH3_plus",dict(Si=1,H=3),1,None,3.),("e",{},-1,None,1.5)]:
        species.append(Species(id=k,composition=a,charge=z,diffusion=D,cv_kb=cv))
    species.extend([Species(id="vacant",display_name="*",phase="surface",occupancy={"s":1}),
                    Species(id="H_ads",display_name="H*",phase="surface",composition={"H":1},occupancy={"s":1}),
                    Species(id="Si_bulk",display_name="Si(b)",phase="solid",composition={"Si":1})])
    reactions=[Reaction(id="dissociate",reactants={"SiH4":1,"e":1},products={"SiH3":1,"H":1,"e":1},
                        temperature="electron",prefactor=1.,moment="diss",energy=Channels(gas_heat=.1),source=src)]
    def wall(name,lhs,rhs,a,kind,incident=None,**kw):
        reactions.append(Reaction(id=name,reactants=lhs,products=rhs,prefactor=a,incident=incident,
                                  location="surface",event=kind,source=src,**kw))
    for material,prob in (("wafer",.0002),("side",.000035),("window",.000018)):
        wall("grow_"+material,dict(SiH3=1,vacant=1),dict(Si_bulk=1,H_ads=1,H2=1),
             prob,"incorporation","SiH3",materials=(material,))
    wall("hydrogenate",dict(H=1,vacant=1),dict(H_ads=1),.00015,"capture","H")
    wall("abstract",dict(H=1,H_ads=1),dict(H2=1,vacant=1),.0003,"capture","H")
    wall("release",dict(H_ads=1),dict(H=1,vacant=1),1.e18,"thermal_desorption",
         temperature="wall",exponent=.5,desorption=True)
    wall("assist",dict(Ar_plus=1,H_ads=1),dict(Ar_plus=1,H=1,vacant=1),.15,
         "impact_assisted","Ar_plus",external_flux=True,impact_energy_reference=10.)
    wall("collect",dict(SiH3_plus=1),dict(Si_bulk=1,H2=1,H=1),1.,
         "neutralization","SiH3_plus",external_flux=True,electrode=1)
    wall("electron",dict(e=1),{},1.,"neutralization","e",external_flux=True,electrode=-1)
    return Chemistry(elements={"Si":28.,"H":1.008,"Ar":39.948},sites={"s":6.e18},
                     species=species,reactions=reactions)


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


def native():
    from validation.helpers import phase0_exe
    start=time.perf_counter()
    p=subprocess.run([phase0_exe(),"c4"],check=True,text=True,capture_output=True)
    keys=["area","antisymmetry","diffusion","jacobian","off_diagonal","catalyst","electrode"]
    return dict(zip(keys,map(float,p.stdout.split()[1:])),seconds=time.perf_counter()-start,exit_code=p.returncode)


def run():
    start=time.perf_counter()
    data=dict(fidelity="synthetic",checks={})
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
    data["manifest"]=manifests()
    check("manifest",all(data["manifest"]["checks"].values()))
    data["elapsed"]=time.perf_counter()-start
    failed=[k for k,ok in data["checks"].items() if not ok]
    print(len(data["checks"])-len(failed),"/",len(data["checks"]),failed)
    if failed:raise SystemExit(1)
    return data


if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False,allow_nan=False,indent=2))
