"""Conditional 0D nitrogen/hydrogen chemistry with a prescribed electron distribution.

Only the initial neutral mixture determines the EEDF. The closed reactor
then integrates gas and optional surface inventories at fixed Te and Tg.
All coefficients passed to Chemistry are in SI.
"""
from __future__ import annotations

from collections import Counter
import math
from typing import Literal

import numpy as np
from pydantic import Field,model_validator

from .chem_model import Chemistry,Reaction,Species
from .chemistry import KB,EV,GAMMA
from .collision_data import builtin,attachment_average
from .config import Strict
from .reactor import Reactor

BAGHEL="https://doi.org/10.1088/1361-6595/ae918a"
SODE="https://pure.mpg.de/pubman/item/item_2077094_8/component/file_2104796/Sode_measurement.pdf"
VAN_T_VEER="https://medialibrary.uantwerpen.be/oldcontent/container2642/files/papers/jpcc2020plasmacatalytic-SI.pdf"
ELEMENTS={"Ar":39.948,"N":14.0067,"H":1.00794}
NEUTRAL=("Ar","H","H2","N","N2","NH","NH2","NH3")
RETURN={"Ar_plus":"Ar","H_plus":"H","H2_plus":"H2","H3_plus":"H2 H","N_plus":"N","N2_plus":"N2",
        "NH_plus":"NH","NH2_plus":"NH2","NH3_plus":"NH3","NH4_plus":"NH3 H",
        "ArH_plus":"Ar H","N2H_plus":"N2 H"}
ANIONS=("H_minus","NH2_minus")
RADICALS=("N","H","NH","NH2")


class AmmoniaExposure(Strict):
    duration_s:float=Field(default=1.e-7,gt=0.,le=1.)
    steps:int=Field(default=64,ge=2,le=2048)
    verify_timestep:bool=True
    dissociation_yield:float=Field(default=1.,ge=0.,le=1.,
        description="Assumed fraction of NH3 E1-E8 excitations following the suggested breakup channel")
    ion_wall_s:float=Field(default=0.,ge=0.,le=1.e10,
        description="Optional first-order positive ion and matching electron loss frequency in 1/s")
    area_per_volume:float=Field(default=0.,ge=0.,le=1.e6,description="Active wall area per unit gas volume, 1/m")
    sites_m2:float|None=Field(default=None,gt=0.,le=1.e22)
    initial_coverage:dict[Literal["H","N","NH","NH2"],float]=Field(default_factory=dict)

    @model_validator(mode="after")
    def check_wall(self):
        if bool(self.area_per_volume)!=(self.sites_m2 is not None):
            raise ValueError("Provide both active wall area_per_volume and sites_m2")
        if self.initial_coverage and not self.area_per_volume:
            raise ValueError("Initial wall coverage requires the active wall model")
        if any(a<0. for a in self.initial_coverage.values()) or math.fsum(self.initial_coverage.values())>1.:
            raise ValueError("Occupied surface fractions must be nonnegative and sum to at most one")
        return self


def _impact_rates(table,record):
    # Trace targets absent from the initial feed may be created in the
    # reactor. Convolve their channels with the same frozen distribution.
    from .mixtures import _external
    from .hydrogen import ground_attachment
    targets={"H2","NH3","N2"}|({"Ar"} if table.spec.gas.get("Ar") else set())
    blocks=list(table.blocks)
    for gas in sorted(targets-{b.target for b in blocks}):
        from .physics_db import selected,resolve
        if selected(table.spec.physics,gas):
            blocks.extend(resolve(table.spec.physics,gas,directory=table.directory)[0])
        elif gas in ("H2","NH3"):
            blocks.extend(_external(table.directory,gas))
            if gas=="H2":blocks.append(ground_attachment())
        else:blocks.extend(builtin((gas,)))
    u=table.kernel.u
    widths=table.kernel.widths
    weights=np.asarray(record["F"])*widths*u*GAMMA
    for b in blocks:
        if b.process not in ("ionization","dissociation","dissociative_attachment") and not (
                b.target=="NH3" and 3<=b.index<=10):
            continue
        key=f"{b.target}/{b.index}"
        if key in record["rates"]:k=record["rates"][key]
        elif b.integrate_attachment:
            k=weights@attachment_average(u,widths,b.threshold,lambda x:np.interp(x,b.energy,b.sigma,left=0.,right=0.))
        else:
            k=weights@np.where(u>=b.threshold,np.interp(u,b.energy,b.sigma,left=0.,right=0.),0.)
        products=b.products
        if not products and b.target in ("Ar","N2"):
            products=("N","N") if b.process=="dissociation" else (b.target+"_plus",)
        if not products and b.target=="NH3" and 3<=b.index<=10:
            products=("NH2","H") if b.index<=8 else ("NH","H2")
        if not products:raise ValueError("Unassigned product branch "+key)
        yield b,products,float(k)


def mechanism(table,record,spec):
    from .mixtures import species,PROVENANCE
    from .helium_nitrogen import KELLY
    from .hydrogen import ION,DETACH
    populations=[Species(id="e",charge=-1)]
    for k in (*NEUTRAL,*RETURN,*ANIONS):
        item=species(k)
        populations.append(Species(id=k,composition=item["composition"],charge=item["charge"]))
    events=[]
    def add(key,left,right,k,source,**opts):
        if k<0. or not math.isfinite(k):raise ValueError("Invalid reaction rate "+key)
        events.append(Reaction(id=key,reactants=dict(Counter(left.split())),products=dict(Counter(right.split())),
            prefactor=k,source=source,**opts))

    # A catalogue of heavy and wall reactions requires no electron distribution.
    for b,products,k in _impact_rates(table,record) if table is not None else ():
        source=PROVENANCE.get(b.target,"IAA 2023")
        if b.target=="NH3" and (3<=b.index<=10 or b.process=="dissociation"):
            k*=spec.dissociation_yield
            source=BAGHEL+" · assumed fragmentation branch"
        if b.target=="H2" and b.index==26:
            from .hydrogen import JANEV
            source=JANEV+" eq. 124"
        if table.spec.physics and b.target in table.spec.physics.datasets:
            source=table.spec.physics.datasets[b.target]
        add("electron_"+b.target+"_"+str(b.index),"e "+b.target," ".join((*products,*(["e"]*b.multiplicity))),
            k,source,temperature="electron",original_units="m3/s")

    # Selected binary ion conversions. The table index records provenance,
    # including the ArH+ and N2H+ paths competing for protons.
    conversions=(
        (1,"H2_plus H2","H3_plus H",2.e-15),(2,"ArH_plus H2","H3_plus Ar",6.3e-16),
        (3,"H2_plus Ar","ArH_plus H",2.1e-15),(4,"H2_plus Ar","Ar_plus H2",2.e-16),
        (5,"H3_plus Ar","ArH_plus H2",3.7e-16),(6,"Ar_plus H2","ArH_plus H",8.7e-16),
        (7,"Ar_plus H2","H2_plus Ar",1.8e-17),(8,"N_plus N2","N2_plus N",2.e-17),
        (9,"N2_plus N","N_plus N2",1.e-17),
        (10,"Ar_plus N2","N2_plus Ar",1.1e-17),(11,"N2_plus Ar","Ar_plus N2",2.e-19),
        (12,"N2_plus H2","N2H_plus H",2.e-15),(13,"H2_plus N2","N2H_plus H",2.e-15),
        (14,"H3_plus N2","N2H_plus H2",1.9e-15),(15,"H3_plus NH3","NH4_plus H2",4.4e-15),
        (16,"N_plus H2","NH_plus H",5.e-16),(17,"NH2_plus H2","NH3_plus H",2.e-16),
        (18,"H2_plus N","N_plus H2",5.e-16),
        (20,"H_plus NH3","NH3_plus H",5.2e-15),(21,"H2_plus NH3","NH3_plus H2",5.7e-15),
        (22,"H3_plus N","NH_plus H2",2.6e-16),(23,"H3_plus N","NH2_plus H",3.9e-16),
        (24,"N_plus NH3","NH2_plus NH",4.7e-16),(25,"N_plus NH3","NH3_plus N",1.7e-15),
        (26,"N_plus NH3","N2H_plus H2",2.1e-16),(27,"NH_plus H2","H3_plus N",1.8e-16),
        (28,"NH_plus H2","NH2_plus H",1.e-15),(29,"NH_plus NH3","NH3_plus NH",1.8e-15),
        (30,"NH_plus NH3","NH4_plus N",6.e-16),(31,"NH_plus N2","N2H_plus N",6.5e-16),
        (32,"NH2_plus NH3","NH3_plus NH2",1.2e-15),(33,"NH2_plus NH3","NH4_plus NH",1.2e-15),
        (34,"NH3_plus H2","NH4_plus H",4.4e-19),(35,"NH3_plus NH3","NH4_plus NH2",2.1e-15),
        (36,"N2_plus NH3","NH3_plus N2",2.e-15),(38,"N2H_plus NH3","NH4_plus N2",2.3e-15),
        (39,"Ar_plus NH3","NH3_plus Ar",1.6e-15),(41,"ArH_plus NH3","NH4_plus Ar",1.6e-15),
        (42,"ArH_plus N2","N2H_plus Ar",8.e-16),(49,"Ar_plus NH3","ArH_plus NH2",9.2e-17))
    for n,lhs,rhs,k in conversions:
        add(f"transfer_{n}",lhs,rhs,k,SODE+f" · 2.{n}",original_units="m3/s")

    for ion,products,k,power,ref,source in (
        ("H2_plus","H H",1.6e-14,-.43,1.,ION+" I #8"),
        ("H3_plus","H H2",4.36e-14,-.52,1.,ION+" I #9"),
        ("ArH_plus","Ar H",1.e-15,0.,1.,ION+" II #18"),
        ("N2_plus","N N",4.8e-13,-.5,300.*KB/EV,KELLY+" R11")):
        add("recombine_"+ion,"e "+ion,products,k,source,temperature="electron",reference=ref,exponent=power)
    # Selected fits in the SI of van 't Veer et al., converted from cm3/s.
    for n,ion,products,k,power in (
        (34,"NH_plus","N H",4.30e-14,.5),(35,"NH2_plus","NH H",1.02e-13,.4),
        (36,"NH2_plus","N H H",1.98e-13,.4),(37,"NH3_plus","NH H H",1.55e-13,.5),
        (38,"NH3_plus","NH2 H",1.55e-13,.5),(39,"NH4_plus","NH3 H",8.01e-13,.605),
        (40,"NH4_plus","NH2 H H",1.23e-13,.605),(41,"N2H_plus","N2 H",7.1e-13,.72)):
        add(f"dr_{n}","e "+ion,products,k,VAN_T_VEER+f"#page=2 R{n}",
            temperature="electron",reference=.026,exponent=-power,original_units="cm3/s")
    add("detach","H_minus H","H2 e",2.e-15,DETACH+" 300 K")
    for ion,rhs in (("H2_plus","H H H"),("H3_plus","H2 H H"),("N2_plus","H N2"),("N2H_plus","H2 N2")):
        add("neutralize_"+ion,"H_minus "+ion,rhs,2.e-13,VAN_T_VEER+"#page=7",
            reference=300.,exponent=-1.,original_units="cm3/s")

    # Hydrogen abstraction and radical reactions, activation barriers in K.
    for n,lhs,rhs,k,power,barrier in (
        (63,"N NH","H N2",5.e-17,0.,0.),(64,"H NH","N H2",5.4e-17,0.,165.),
        (68,"H NH2","H2 NH",6.6e-17,0.,1840.),(69,"N NH2","N2 H H",1.2e-16,0.,0.),
        (70,"N NH2","N2 H2",1.2e-16,0.,0.),(71,"NH NH2","NH3 N",1.66e-18,0.,0.),
        (73,"H2 NH2","NH3 H",5.4e-17,0.,6492.),(74,"H NH3","NH2 H2",8.4e-20,4.1,4760.)):
        add(f"radical_{n}",lhs,rhs,k,VAN_T_VEER+f"#page={3 if n<=64 else 4} R{n}",reference=300.,
            activation_ev=barrier*KB/EV,exponent=power,original_units="cm3/s")
    if spec.ion_wall_s:
        for ion,products in RETURN.items():
            add("return_"+ion,ion+" e",products,spec.ion_wall_s,SODE+" · table V, assumed wall frequency",
                orders={ion:1},original_units="1/s")

    sites={}
    if spec.area_per_volume:
        sites={"site":spec.sites_m2}
        for name in ("vacant",*RADICALS):
            populations.append(Species(id=name if name=="vacant" else name+"_ads",phase="surface",
                composition={} if name=="vacant" else species(name)["composition"],occupancy={"site":1}))
        def hit(n,a,partner,product,coefficient):
            add(f"surface_{n}",a+" "+partner,product,coefficient,VAN_T_VEER+f"#page=8 R{n}",
                location="surface",incident=a,original_units="probability per incident particle")
        for n,radical in enumerate(RADICALS,183):
            hit(n,radical,"vacant",radical+"_ads",1.)
        hit(187,"N","N_ads","N2 vacant",.006)
        hit(188,"H","H_ads","H2 vacant",.0015)
        for n,a,b,c,k in ((189,"N","H","NH",.01),(190,"NH","H","NH2",.01),
                          (191,"H","N","NH",.008),(192,"H","NH","NH2",.008)):
            hit(n,a,b+"_ads",c+"_ads",k)
        for n,a,b,k in ((193,"NH2","H",.01),(194,"H","NH2",.008),(195,"H2","NH",.0008)):
            hit(n,a,b+"_ads","NH3 vacant",k)
    return Chemistry(elements=ELEMENTS,species=populations,sites=sites,reactions=events)


def _totals(net,y,theta,spec):
    area=spec.area_per_volume
    count=[y[k] for k in net.gas]+[theta[k]*spec.sites_m2*area for k in net.surface]
    return {k:math.fsum(a*b for a,b in zip(row,count,strict=True))
            for k,row in zip(net.elements+["charge"],net.A+[net.z],strict=True)}


def _trajectory(model,net,table,te,initial,spec,steps):
    dt=spec.duration_s/steps
    theta={k+"_ads":spec.initial_coverage.get(k,0.) for k in RADICALS} if spec.area_per_volume else {}
    if theta:theta["vacant"]=1.-math.fsum(theta.values())
    y=initial.copy()
    start=_totals(net,y,theta,spec)
    errors=dict.fromkeys((*start,"sites"),0.)
    history=[dict(time_s=0.,density_m3=initial,coverage=theta)]
    old=0
    residual=0.
    surface_nh3=0.
    for now in sorted({steps*i//min(steps,16) for i in range(1,min(steps,16)+1)}):
        r=Reactor(mechanism=model,volume=1.,area=spec.area_per_volume,Te=te,Tg=table.spec.temperature,
                  density=y,coverage=theta,surface_mode="transient",trace_convergence=True,dt=dt,steps=now-old).solve()
        old=now
        y,theta=r.density,r.coverage
        residual=max(residual,r.residual)
        surface_nh3-=r.raw["to_wall"][net.gas.index("NH3")]
        if min(y.values())<0. or min(theta.values(),default=0.)<0.:
            raise ArithmeticError("Negative ammonia inventory")
        if theta:
            errors["sites"]=max(errors["sites"],abs(math.fsum(theta.values())-1.))
        for name,total in _totals(net,y,theta,spec).items():
            scale=initial["e"] if name=="charge" else max(start[name],1.)
            errors[name]=max(errors[name],abs(total-start[name])/scale)
        history.append(dict(time_s=now*dt,density_m3=y,coverage=theta))
    positive=sum(y[k] for k in RETURN)
    return dict(steps=steps,dt_s=dt,history=history,density_m3=y,coverage=theta,pressure_Pa=r.pressure,
                surface_NH3_m3=surface_nh3,NH3_change_m3=y["NH3"]-initial["NH3"],residual=residual,
                ion_fraction={k:y[k]/positive for k in RETURN} if positive>0. else {},
                inventory_errors=errors,balances_passed=max(errors.values())<=1.e-7)


def run(table,field_td,ne,spec):
    """Short-time sensitivity under a prescribed, unchanging two-term EEDF."""
    from .mixtures import PROVENANCE,PINS
    feed=table.spec.gas
    if not math.isfinite(field_td) or field_td<=0.:
        raise ValueError("Positive reduced field required")
    if set(feed)-{"Ar","N2","H2","NH3"} or not (feed.get("NH3") or feed.get("H2") and feed.get("N2")):
        raise ValueError("Use NH3 or an N2/H2 feed with optional Ar")
    if not math.isfinite(ne) or not 0.<ne<table.spec.density:
        raise ValueError("The seed must be positive and below the initial heavy particle density")
    record=table.kernel.direct(field_td,retain=True)
    if record["status"]!="ok" or not record.get("closure_valid"):
        raise ValueError("Inadmissible electron solution: "+str(record["status"]))
    te=record["temperature"]
    model=mechanism(table,record,spec)
    if table.spec.physics:
        from .physics_db import apply_reaction_overrides
        model=apply_reaction_overrides(model,table.spec.physics.reaction_overrides)
    net=model.compile()
    initial=dict.fromkeys(net.gas,0.)
    initial["e"]=ne
    for k,x in feed.items():
        initial[k]=(table.spec.density-ne)*x
        initial[k+"_plus"]=ne*x
    coarse=_trajectory(model,net,table,te,initial,spec,spec.steps)
    solution=coarse
    difference={}
    if spec.verify_timestep:
        solution=_trajectory(model,net,table,te,initial,spec,spec.steps*2)
        for name in ("e","N","H","NH","NH2","NH3","NH3_plus","NH4_plus","H_minus","NH2_minus"):
            a,b=(s["density_m3"][name] for s in (coarse,solution))
            if max(a,b)>0.:
                difference[name]=abs(a-b)/max(a,b)
        for name in ("surface_NH3_m3","NH3_change_m3"):
            a,b=coarse[name],solution[name]
            if max(abs(a),abs(b))>0.:
                difference[name]=abs(a-b)/max(abs(a),abs(b))
    resolved=bool(difference) and max(difference.values())<=.02
    warnings=["fixed_eedf","isothermal_closed_reactor","unvalidated_nhx_rates",*record["flags"]]
    if spec.area_per_volume:warnings.append("assumed_surface")
    if spec.verify_timestep and not resolved:warnings.append("ammonia_timestep")
    # Check the prescribed distribution's domain rather than renormalising the
    # gas as it dissociates. Report every warning as a model limitation.
    change=max(sum(abs(row["density_m3"][k]-initial[k]) for k in NEUTRAL)
               for row in solution["history"])/table.spec.density
    if change>.05:warnings.append("changed_bath")
    max_charged=max(sum(row["density_m3"][k] for k in RETURN) for row in solution["history"])/table.spec.density
    if max_charged>.01:warnings.append("strong_ionization")
    negative=sum(solution["density_m3"][k] for k in ANIONS)
    if negative>.01*solution["density_m3"]["e"]:warnings.append("unresolved_negative_losses")
    if not (coarse["balances_passed"] and solution["balances_passed"]):
        warnings.append("ammonia_balance")
    sources=dict(electron=table.sources,hydrogen=PROVENANCE["H2"],ammonia=PROVENANCE["NH3"],
                 trace_files={k:v for k,v in PINS.items() if k.startswith(("H2_","NH3_"))},
                 collision_branches=BAGHEL,proton_transfer=SODE,surface=VAN_T_VEER)
    return dict(schema="ammonia-reactor-v1",input=table.spec.model_dump(),exposure=spec.model_dump(),
                field_td=field_td,initial_ne=ne,temperature_eV=te,sources=sources,audit=table.kernel.audit,
                exclusions=["ion transport and sheath dynamics","gas heating","excited-state chemistry",
                            "wall-specific calibration","complete NH2- loss chemistry","EEDF response to changing composition"],
                energy_error=record["energy_error"],mechanism_digest=net.digest,
                reactions=[x.model_dump(exclude_none=True) for x in model.reactions],
                timestep_verified=resolved,timestep_change=difference,
                max_neutral_change=change,max_ionization=max_charged,
                converged="ammonia_balance" not in warnings and (not spec.verify_timestep or resolved),
                warnings=warnings,experimentally_validated=False,recommendation_eligible=False,**solution)
