"""User-facing inventory built from the actual reaction compiler inputs."""
from __future__ import annotations
from collections import Counter
import math

from .chem_model import AMU, Reaction, Species, legacy_network
from .network import LEVEL_EV
from .mixtures import DATABASES, PROVENANCE, PINS, data_directory, _read


def _cluster_inventory(mechanism,p):
    """Append the native ion topology, including temperature-dependent rate labels."""
    from .arn import ATOMS,POSITIVE,REACTIONS,TUE,_rate_fields,ion_metadata
    from .config import ArNIonRates
    if p.cluster_ions=="off":
        return {}
    if p.cluster_ions=="ar2":
        # Pure Ar: only the dimer ion and its two native channels (core/plasma.cpp).
        # No nitrogen species or reactions; the rates are evaluated at Tg=300 K, Te=1 eV
        # for this audit only. The discharge uses the local Tg and Te.
        extra=ion_metadata(ArNIonRates(),dimer=True)
        mechanism.species.append(Species(id="Ar2_plus",charge=1,composition={"Ar":2}))
        mechanism.reactions.append(Reaction(id="return_Ar2_plus",reactants={"Ar2_plus":1},products={"Ar":2},
            prefactor=1.,location="surface",incident="Ar2_plus",external_flux=True,electrode=1,
            source="Native Bohm wall neutralization",original_units="events per incident ion"))
        mechanism.reactions.append(Reaction(id="ar2_assoc",reactants={"Ar_plus":1,"Ar":2},
            products={"Ar2_plus":1,"Ar":1},applicability="native:2.5e-43 (300 K/Tg)",prefactor=2.5e-43,
            temperature="gas",original_units="m⁶/s",source=TUE))
        mechanism.reactions.append(Reaction(id="ar2_dr",reactants={"Ar2_plus":1,"e":1},
            products={"Ar_meta":1,"Ar":1},applicability="native:8.5e-13 (kB·300 K/Te)^0.67 (300 K/Tg)^0.58",
            prefactor=float(_rate_fields({"Te":1.,"Tg":300.},ArNIonRates())["ar2_dr"]),
            temperature="electron",original_units="m³/s",source=TUE))
        return dict(arn_ions=extra)
    state={"N4_plus":{"N":4}}
    returns={"N4_plus":{"N2":2}}
    if p.cluster_ions=="n3_n4":
        state["N3_plus"]={"N":3}
        returns["N3_plus"]={"N2":1,"N":1}
    extra={}
    if p.arn_ions is not None:
        extra=ion_metadata(p.arn_ions)
        returns.update(extra["wall_products"])
        for k in POSITIVE:
            ar,n,_=ATOMS[k]
            state[k]={key:value for key,value in (("Ar",ar),("N",n)) if value}
    for ion,composition in state.items():
        mechanism.species.append(Species(id=ion,charge=1,composition=composition))
        mechanism.reactions.append(Reaction(id="return_"+ion,reactants={ion:1},products=returns[ion],
            prefactor=1.,location="surface",incident=ion,external_flux=True,electrode=1,
            source="Native Bohm wall neutralization",original_units="events per incident ion"))

    # This independent compiler pass checks topology and stoichiometry.
    # Dynamic rates are evaluated only at a declared reference point for
    # this audit. The discharge itself always uses the local Tg and Te.
    reference={"cluster_N4_form":6.8e-41,"cluster_N4_dr":2.e-12*math.sqrt(.025852),
        "cluster_N3_form":9.e-42*math.exp(400./300.),"cluster_N3_dr":2.e-13*math.sqrt(.025852),
        "cluster_N4_break":2.1e-22*math.exp(300./121.) if p.n4_breakup_law=="guerra_c51" else 8.67e-23*math.exp(3.)}
    def add(key,left,right,rate,source,third=None):
        dynamic=isinstance(rate,str)
        order=len(left.split())+bool(third)
        mechanism.reactions.append(Reaction(id=key,reactants=dict(Counter(left.split())),
            products=dict(Counter(right.split())),third_body=third or {},
            applicability="native:"+rate if dynamic else None,
            prefactor=reference[key] if dynamic else rate,
            temperature="electron" if "e" in left.split() else "gas",
            original_units={1:"s⁻¹",2:"m³/s",3:"m⁶/s"}[order],source=source))

    where="core/plasma.cpp · cluster_rates"
    bath={"Ar":p.n4_ar_efficiency,"N2":1.}
    add("cluster_N4_form","N2_plus N2","N4_plus","6.8e-41 (300 K/Tg)^1.64",where,bath)
    add("cluster_N4_break","N4_plus","N2_plus N2",p.n4_breakup_law,where,bath)
    add("cluster_N4_transfer","N4_plus N","N2 N2 N_plus",1.e-17,where)
    add("cluster_N4_dr","N4_plus e","N2 N2","2e-12 (0.025852 eV/Te)^0.5",where)
    if "N3_plus" in state:
        add("cluster_N3_exchange","N2_A N2_plus","N N3_plus",5.5e-17,where)
        add("cluster_N3_reverse","N N3_plus","N2_A N2_plus",6.6e-17,where)
        add("cluster_N3_form","N2_plus N","N3_plus","9e-42 exp(400 K/Tg)",where,bath)
        add("cluster_N3_dr","N3_plus e","N2 N","2e-13 (0.025852 eV/Te)^0.5",where)
    if any(s.id=="N2_ap" for s in mechanism.species):
        for name,lhs,k in (("C41","N2_A N2_ap",1.e-17),("C42","N2_ap N2_ap",5.e-17)):
            add("cluster_"+name+"_N4",lhs,"N4_plus e",p.n4_b4*k,where)
            add("cluster_"+name+"_N2",lhs,"N2_plus N2 e",(1.-p.n4_b4)*k,where)
    if not extra:
        return {}
    reference.update({"candidate_"+k:float(v) for k,v in _rate_fields({"Te":1.,"Tg":300.},p.arn_ions).items()})
    coefficients=extra["rates"]|dict(
        ar2_assoc=f"{2.5e-43*p.arn_ions.ar2_assoc_scale:g} (300 K/Tg)",
        ar2_dr="8.5e-13 (kB·300 K/Te)^0.67 (300 K/Tg)^0.58")
    if p.arn_ions.arn_plus_cross_section_m2 is not None:
        coefficients["hot_arn"]=f"〈vσ〉 8.2–41.2 eV, σ={p.arn_ions.arn_plus_cross_section_m2:g} m²"
    for key,lhs,rhs,k,third,ref in REACTIONS:
        if coefficients.get(k) is not None:
            add("candidate_"+key,lhs,rhs,coefficients[k],ref or "Sensitivity only · "+k,
                {"Ar":1.,"N2":1.} if third else None)
    return dict(arn_ions=extra)


def _mechanism(model):
    p=model.parameters
    if p.mode not in ("icp","swp","ccp"):
        raise ValueError("Select a coupled discharge to list transported species")
    if "H2" in p.gas:
        from . import hydrogen
        return hydrogen.mechanism(p),"GeneralPlasma","compiled",hydrogen.sources(p)
    if "He" in p.gas or "O2" in p.gas:
        from . import oxygen
        if "He" in p.gas:
            module=oxygen._helium_network(p)
            return module.mechanism(p),"GeneralPlasma","compiled",module.SOURCES
        return (oxygen.mechanism(True,p.gamma_O,p.secondary_emission,p.sr_dissociation),
                "GeneralPlasma","compiled",{"source":oxygen.IAA,"sha256":oxygen.DIGEST})
    if "SiH4" in p.gas:
        from . import silane, silane_physics
        chemistry=silane.mechanism()
        if p.collision_dataset_id:
            from .collision_registry import CollisionRegistry,Pin
            _,library,_=CollisionRegistry().resolve(Pin.from_model(p),bins=p.energy_cells)
        else:
            _,library=silane.collision_library(chemistry.compile(),bins=p.energy_cells)
        silane_physics.compile_physical(chemistry,library["products"],p,library)
        return chemistry,"CoupledDriver","compiled",{"source":library["source"],"sha256":library["sha256"]}
    from .physics_db import mechanism as resolved
    mechanism=legacy_network(resolved(model))
    sources={"dataset":model.chemistry}|_cluster_inventory(mechanism,p)
    return mechanism,"Ar/N2","mass_action_subset",sources


def catalog(model):
    mechanism,driver,scope,sources=_mechanism(model)
    extra={}
    if model.physics is not None:
        from .physics_db import provenance_report,apply_reaction_overrides
        if driver=="GeneralPlasma":
            mechanism=apply_reaction_overrides(mechanism,model.physics.reaction_overrides)
        report=provenance_report(model)
        extra=dict(physics=model.physics.model_dump(),physics_digest=report["physics_digest"],
                   effective_datasets=report["effective_datasets"])
    network=mechanism.compile()
    reactions=[]
    species=[]
    for r in mechanism.reactions:
        formula=(r.applicability or "").removeprefix("native:") if (r.applicability or "").startswith("native:") else None
        reactions.append(dict(id=r.id,reactants=r.reactants,products=r.products,location=r.location,
            coefficient=None if r.moment or formula else r.prefactor,moment=r.moment,source=r.source,
            exponent=r.exponent,temperature=r.temperature,reference=r.reference,activation_ev=r.activation_ev,
            units=r.original_units,orders=r.orders or r.reactants,electrode=r.electrode,incident=r.incident,
            third_body=r.third_body,rate_law=formula,
            reference_rate=dict(value=r.prefactor,Tg_K=300.,Te_eV=1.) if formula else None))
    for item in mechanism.species:
        k=item.id
        idx=network.names.index(k)
        parents=[r for r in mechanism.reactions if k in r.products]
        moments=[r.moment for r in parents if r.moment]
        walls=[r.id for r in mechanism.reactions if r.location=="surface" and k in r.reactants]
        energy=item.formation_ev
        if energy is None and driver!="CoupledDriver":
            energy=LEVEL_EV.get(k,{"He":0.,"He_meta":19.82}.get(k))
        species.append(dict(id=k,phase=item.phase,mass_amu=network.masses[idx]/AMU,charge=item.charge,
                            composition=item.composition,formation_ev=energy,impact_moments=moments,
                            wall_reactions=walls,driver=driver))
    external={}
    for gas in sorted(model.parameters.gas.keys()&PROVENANCE.keys()):
        if model.physics and gas in model.physics.datasets:
            continue
        for filename,digest in PINS.items():
            if not filename.startswith(gas+"_"):
                continue
            try:
                _read(data_directory(),filename)
                status="verified"
            except (OSError,ValueError):
                status="missing_or_mismatched"
            external[filename]=dict(source=PROVENANCE[gas],database=DATABASES[gas],sha256=digest,status=status)
    return dict(**extra,schema="species-v1",driver=driver,scope=scope,mode=model.parameters.mode,sources=sources,
                external=external,species=species,reactions=reactions,mechanism_digest=network.digest,
                experimentally_validated=False)
