"""Reduced He/N2 chemistry, including He(2^3S), pooling and two helium ions."""
from __future__ import annotations

import numpy as np

from .chem_model import Chemistry, Reaction, Species
from .chemistry import KB, EV
from .collision_data import builtin
from .mixtures import PINS, PROVENANCE, _external, data_directory
from .oxygen import DIGEST, IAA, MOBILITY_SOURCES, XS_RANGE
from .network import BUILTINS

TABLE = "https://arxiv.org/pdf/2105.05742#page=39"
KELLY = "https://doras.dcu.ie/22950/1/kelly_atomic_oxygen_patterning.pdf#page=7"
PENNING = "https://www.sciencedirect.com/science/article/pii/0009261476850798"
GASES = ("He","N","N2")
MOBILITY = MOBILITY_SOURCES | dict(neutrals=GASES,ions=("He_plus","N2_plus","N_plus","He2_plus"),
                                    alpha=(.208,1.100,1.710))
SOURCES = dict(origin="mixed_literature",dataset_id="ist-he-iaa-nitrogen",nitrogen_source=IAA,
               nitrogen_sha256=DIGEST,helium_source=PROVENANCE["He"],
               helium_sha256=PINS["He_LXCat.txt"],heavy_particles=[TABLE,KELLY],penning=PENNING)
OMISSIONS = ("He excimer and singlet kinetics", "Penning electron birth energy", "He stepwise ionization",
             "N2 vibrational transport and cascade from C", "N3+ and N4+",
             "resonance trapping and species-dependent neutral diffusion")
DENSITIES = ("ne","He_plus","N2_plus","N_plus","He2_plus","He","N2","N","N2_A","He_meta","N2_B")


def collision_blocks():
    return (*_external(data_directory(),"He"),*builtin(("N","N2")))


def mobility():
    masses=np.array([4.002602,14.0067,28.0134])
    ions=np.array([masses[0],masses[2],masses[1],2*masses[0]])[:,None]
    return 13.88/np.sqrt(np.asarray(MOBILITY["alpha"])*ions*masses/(ions+masses))


def mechanism(p):
    atoms=({"He":1},{"N":2},{"N":1},{"He":2},{"He":1},{"N":2},{"N":1},{"N":2},{"He":1},{"N":2})
    species=[Species(id="e",charge=-1)]
    for i,(name,composition) in enumerate(zip(DENSITIES[1:],atoms)):
        species.append(Species(id=name,composition=composition,charge=int(i<4)))
    events=[]
    for key,products in (("He/1",{"He_meta":1}),("He/43",{"He_plus":1,"e":1}),
                         ("N2/1",{"N2_plus":1,"e":1}),("N/11",{"N_plus":1,"e":1}),
                         ("N2/17",{"N":2}),("N2/27",{"N2_A":1}),("N2/23",{"N2_B":1})):
        target=key.split("/")[0]
        events.append(Reaction(id="impact_"+key.replace("/","_"),reactants={"e":1,target:1},
            products=products|{"e":1+products.get("e",0)},temperature="electron",prefactor=1.,
            moment="k/"+key,source=SOURCES["helium_source"] if target=="He" else IAA,
            original_units="cross section m2, energy eV",applicability=XS_RANGE))

    def event(key,lhs,rhs,k,source,**kwargs):
        order=sum(lhs.values())
        events.append(Reaction(id=key,reactants=lhs,products=rhs,prefactor=k,source=source,
            original_units={1:"s^-1",2:"m3/s",3:"m6/s"}[order],
            applicability="Published rate transferred to SWP, not calibrated",**kwargs))

    # Reference temperature is fixed in the two electron DR fits. Its
    # conversion to eV is independent of the local gas energy equation.
    for name,key,products,k,exponent,source in (
            ("dissociative_recombination","N2_plus",{"N":2},4.8e-13,-.5," R11"),
            ("dimer_recombination","He2_plus",{"He":1,"He_meta":1},8.9e-15,-1.5," R5")):
        event(name,{"e":1,key:1},products,k,KELLY+source+" 300 K reference bath",
              temperature="electron",reference=300*KB/EV,exponent=exponent)
    event("association",{"He_plus":1,"He":2},{"He2_plus":1,"He":1},1.1e-43,KELLY+" R6")
    event("pool_dimer",{"He_meta":2},{"He2_plus":1,"e":1},1.5e-15,KELLY+" R8")
    event("pool_atom",{"He_meta":2},{"He_plus":1,"He":1,"e":1},8.7e-16,TABLE+" A2 #15",exponent=.5)
    event("quench",{"He_meta":1,"e":1},{"He":1,"e":1},2.9e-15,KELLY+" R4")
    event("penning_mol",{"He_meta":1,"N2":1},{"He":1,"N2_plus":1,"e":1},p.he_penning,PENNING)
    event("penning_atom",{"He_meta":1,"N":1},{"He":1,"N_plus":1,"e":1},1.5e-16,TABLE+" A4 #49")
    for ion,nhe,k1,k2,k3,ref in (("He_plus",1,1.6e-15,6.5e-16,6.5e-16,24),
                                 ("He2_plus",2,1.2e-15,1.1e-15,7.e-16,29)):
        event(ion+"_atomic", {ion:1,"N":1},{"He":nhe,"N_plus":1},k1,TABLE+f" A4 #{ref}")
        event(ion+"_molecular",{ion:1,"N2":1},{"He":nhe,"N2_plus":1},k2,TABLE+f" A4 #{ref+1}")
        event(ion+"_split",{ion:1,"N2":1},{"He":nhe,"N_plus":1,"N":1},k3,TABLE+f" A4 #{ref+2}")
    event("exchange",{"N_plus":1,"N2":1},{"N":1,"N2_plus":1},4.45e-16,TABLE+" A4 #36")
    for r in BUILTINS:
        if r.name in ("A_pool_B","A_quench_N","A_radiative","B_radiative","B_quench_N2","B_to_A","N_pair_N2"):
            event(r.name,r.reactants,r.products,r.prefactor,r.source)

    def wall(key,initial,products,probability=1.,z=0,count=1):
        if probability:
            events.append(Reaction(id=key,reactants={initial:count},products=products,orders={initial:1},
                prefactor=probability/count,incident=initial,external_flux=True,location="surface",electrode=z,
                source="wall return and neutralization assumption",original_units="events per incident particle"))
    wall("nitrogen_return","N",{"N2":1},p.wall_n_recombination,count=2)
    wall("capture","e",{},z=-1)
    for ion,target,count in (("He_plus","He",1),("He2_plus","He",2),("N_plus","N",1),("N2_plus","N2",1)):
        wall("neutralize_"+ion,ion,{target:count},1-p.secondary_emission,z=1)
        wall("emit_"+ion,ion,{target:count,"e":1},p.secondary_emission,z=2)
    for name in ("N2_A","N2_B","He_meta"):
        wall("return_"+name,name,{"He" if name=="He_meta" else "N2":1})
    return Chemistry(elements={"He":4.002602,"N":14.0067},species=species,reactions=events)
