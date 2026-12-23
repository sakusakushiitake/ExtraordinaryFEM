"""Reduced low-pressure He/O2 network for the oxygen transport equations."""
from __future__ import annotations

import numpy as np

from .chem_model import Chemistry, Reaction, Species
from .collision_data import builtin
from .mixtures import PINS, PROVENANCE, _external, data_directory
from .oxygen import DIGEST, IAA, MOBILITY_SOURCES, WALL, XS_RANGE, mechanism as oxygen_mechanism


TABLE = "https://arxiv.org/pdf/2105.05742#page=36"
GASES = ("He","O","O2")
MOBILITY = MOBILITY_SOURCES | dict(neutrals=GASES,ions=("He_plus","O2_plus","O_plus","O_minus"),
                                    alpha=(.208,.802,1.562))
SOURCES = dict(origin="mixed_literature",dataset_id="ist-he-iaa-oxygen",
               oxygen_source=IAA,oxygen_sha256=DIGEST,helium_source=PROVENANCE["He"],
               helium_sha256=PINS["He_LXCat.txt"],heavy_particles=TABLE)
OMISSIONS = ("He2+ and excimers", "stepwise ionization", "Penning electron birth energy",
             "He(2^1S) and radiative transfer", "high-field mobility and species-dependent neutral diffusion")


def collision_blocks():
    return (*_external(data_directory(),"He"),*builtin(("O","O2")))


def mobility():
    masses=np.array([4.002602,15.9994,31.9988])
    ions=masses[[0,2,1,1],None]
    return 13.88/np.sqrt(np.asarray(MOBILITY["alpha"])*ions*masses/(ions+masses))


def mechanism(p):
    # Only O/O2 events (including surface return) are shared with the
    # argon network. No argon rates or argon products enter this gas.
    oxygen = oxygen_mechanism(True,p.gamma_O,p.secondary_emission,p.sr_dissociation)
    species = [
        Species(id="e",charge=-1),
        Species(id="He_plus",composition={"He":1},charge=1),
        *oxygen.species[2:5],
        Species(id="He",composition={"He":1}),
        *oxygen.species[6:9],
        Species(id="He_meta",composition={"He":1},formation_ev=19.82),
        oxygen.species[10],
    ]
    events = [r for r in oxygen.reactions
              if not any(k.startswith("Ar") for k in r.reactants.keys()|r.products.keys())]
    for index,products in ((1,{"e":1,"He_meta":1}),(43,{"e":2,"He_plus":1})):
        events.append(Reaction(id=f"impact_He_{index}",reactants={"e":1,"He":1},products=products,
            temperature="electron",prefactor=1.,moment=f"k/He/{index}",source=PROVENANCE["He"],
            original_units="cross section m2, energy eV",applicability=XS_RANGE))

    def gas(key, reactants, products, k, exponent, label):
        events.append(Reaction(id=key,reactants=reactants,products=products,prefactor=k,
            exponent=exponent,reference=300.,source=TABLE+" table "+label,original_units="m3/s at 300 K",
            applicability="He/O2 model transfer to low pressure requires independent validation"))
    gas("mutual_helium",{"O_minus":1,"He_plus":1},{"O":1,"He":1},2.e-13,-1.,"A3 #75")
    gas("exchange_atom",{"He_plus":1,"O":1},{"He":1,"O_plus":1},5.e-17,.5,"A3 #38")
    gas("exchange_split",{"He_plus":1,"O2":1},{"He":1,"O_plus":1,"O":1},1.07e-15,.5,"A3 #39")
    gas("exchange_mol",{"He_plus":1,"O2":1},{"He":1,"O2_plus":1},3.3e-17,.5,"A3 #40")
    gas("penning_atom",{"He_meta":1,"O":1},{"He":1,"O_plus":1,"e":1},2.54e-16,.5,"A3 #98")
    gas("penning_mol",{"He_meta":1,"O2":1},{"He":1,"O2_plus":1,"e":1},2.54e-16,.5,"A3 #99")
    gas("pooling",{"He_meta":2},{"He":1,"He_plus":1,"e":1},8.7e-16,.5,"A2 #15")
    for kind,s,products,coefficient,charge in (
        ("neutralize_He_plus","He_plus",{"He":1},1-p.secondary_emission,1),
        ("emit_He_plus","He_plus",{"He":1,"e":1},p.secondary_emission,2),
        ("quench_wall_He","He_meta",{"He":1},1.,0)):
        if coefficient:
            events.append(Reaction(id=kind,reactants={s:1},products=products,
                prefactor=coefficient,incident=s,external_flux=True,location="surface",electrode=charge,
                source=WALL+" imposed boundary probability, not a measured helium coefficient",
                original_units="events per incident particle",applicability="assumed wall return"))
    return Chemistry(elements={"He":4.002602,"O":15.9994},species=species,reactions=events)
