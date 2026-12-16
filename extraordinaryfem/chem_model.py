"""Particle-based SI mechanism compiler for the standalone C1 reactors.

A rate is events/m³/s (gas) or events/m²/s (wall). Surface activities are
adsorbate numbers divided by their limiting site capacity. For an incident
law the prefactor is a sticking probability and the thermal speed factor
is applied once in the kernel. Rate orders need not equal stoichiometry.
"""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import Field, model_validator
from .config import Strict
from .chemistry import ME
from . import _core

Name = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")]
Count = Annotated[int, Field(strict=True, ge=1, le=10000)]
Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
AMU = 1.66053906660e-27


class Species(Strict):
    id: Name
    display_name: str | None = Field(default=None,max_length=64,exclude_if=lambda x:x is None)
    phase: Literal["gas","surface","solid"] = "gas"
    composition: dict[Name,Count] = Field(default_factory=dict)
    charge: int = Field(default=0,strict=True,ge=-100,le=100)
    occupancy: dict[Name,Count] = Field(default_factory=dict)
    formation_ev: float | None = None  # reference internal energy per particle
    cv_kb: Nonnegative = 1.5
    transport: Literal["mixture_averaged","immobile"] = "mixture_averaged"
    diffusion: Positive | None = None  # m²/s at supplied operating conditions

    @model_validator(mode="after")
    def check(self):
        if bool(self.occupancy)!=(self.phase=="surface"):
            raise ValueError("Only surface states require site occupancy")
        if self.id=="e":
            if self.charge!=-1 or self.composition or self.phase!="gas":raise ValueError("Invalid electron")
        elif not self.composition and (self.phase!="surface" or self.charge or len(self.occupancy)!=1
                                       or sum(self.occupancy.values())!=1):
            raise ValueError("Only electrons and single empty sites may lack nuclei")
        return self


class Channels(Strict):
    electron_loss: float = 0.
    gas_heat: float = 0.
    wall_heat: float = 0.
    radiation: Nonnegative = 0.


class Reaction(Strict):
    id: Name
    reactants: dict[Name,Count] = Field(min_length=1)
    products: dict[Name,Count]
    orders: dict[Name,Nonnegative] | None = None
    third_body: dict[Name,Nonnegative] = Field(default_factory=dict)
    prefactor: Nonnegative
    event: Literal["capture","neutralization","reflection","impact_assisted","thermal_desorption","incorporation"] | None = Field(default=None,exclude_if=lambda x:x is None)
    impact_energy_reference: Positive | None = Field(default=None,exclude_if=lambda x:x is None)
    temperature: Literal["gas","electron","wall"] = "gas"
    exponent: float = 0.
    activation_ev: float = 0.
    reference: Positive | None = None
    location: Literal["volume","surface"] = "volume"
    materials: tuple[Name,...] = ()
    incident: Name | None = None
    desorption: bool = False
    moment: str | None = None
    external_flux: bool = False
    electrode: int = Field(default=0,strict=True,ge=-10000,le=10000)
    original_units: str | None = None
    applicability: str | None = None
    energy: Channels = Field(default_factory=Channels)
    source: str = Field(min_length=1)

    @model_validator(mode="after")
    def check(self):
        if (self.materials or self.incident or self.desorption) and self.location!="surface":
            raise ValueError("Incident laws and material selection require a surface")
        if not self.products and not self.electrode:raise ValueError("Missing products")
        if self.electrode and self.location!="surface":raise ValueError("Electrode charge is a wall transfer")
        if self.external_flux and not self.incident:raise ValueError("External flux requires an incident species")
        if self.location!="surface" and (self.event or self.temperature=="wall" or self.impact_energy_reference):
            raise ValueError("Wall event outside surface")
        trigger=self.event in ("impact_assisted","reflection")
        if trigger and (not self.external_flux or self.reactants.get(self.incident)!=1 or self.products.get(self.incident)!=1):
            raise ValueError("A non-consuming trigger must return the incident species unchanged")
        if self.impact_energy_reference and not self.external_flux:
            raise ValueError("An energy yield requires an external flux")
        if self.event=="thermal_desorption" and self.incident:
            raise ValueError("Thermal desorption has no incident particle")
        if self.event=="neutralization" and (not self.external_flux or not self.electrode):
            raise ValueError("Neutralization requires incident and electrode charge")
        if self.incident and not trigger and self.products.get(self.incident,0)>=self.reactants.get(self.incident,0):
            raise ValueError("Use impact_assisted or reflection for a non-consuming projectile")
        if self.moment and self.temperature!="electron":
            raise ValueError("Expected electron impact volume process")
        if self.incident and (self.incident not in self.reactants or (self.prefactor>1 and self.event!="impact_assisted")
                              or (not self.external_flux and self.reactants[self.incident]!=1 and not (self.event=='capture' and self.reactants[self.incident]==2 and self.prefactor<=.5 and self.orders))
                              or (self.orders or self.reactants).get(self.incident)!=1):
            raise ValueError("Specify a single incident particle and sticking probability")
        return self


class Chemistry(Strict):
    elements: dict[Name,Positive] = Field(min_length=1,max_length=64)  # atomic masses in u
    sites: dict[Name,Positive] = Field(default_factory=dict,max_length=32)
    species: list[Species] = Field(min_length=1,max_length=256)
    reactions: list[Reaction] = Field(default_factory=list,max_length=2048)

    def compile(self, material="wall"):
        return Compiled(self,material)


class Compiled:
    def __init__(self, model, material):
        phases = ("gas","surface","solid")
        species = sorted(model.species,key=lambda x:phases.index(x.phase))
        self.names = tuple(s.id for s in species)
        self.display_names = {s.id:s.display_name or s.id for s in species}
        self.gas,self.surface,self.solid = (tuple(s.id for s in species if s.phase==p) for p in phases)
        if not self.gas or len(set(self.names))!=len(species):
            raise ValueError("Gas phase required, species IDs must be unique")
        self.elements,self.sites = sorted(model.elements),sorted(model.sites)
        self.capacities = [model.sites[k] for k in self.sites]
        self.material = material
        self.A = [[s.composition.get(k,0) for s in species] for k in self.elements]
        self.z = [s.charge for s in species]
        self.B = [[s.occupancy.get(k,0) for s in species] for k in self.sites]
        for s in species:
            if s.composition.keys()-model.elements.keys() or s.occupancy.keys()-model.sites.keys():
                raise ValueError(f"Unknown element or site in {s.id}")
        self.masses = [sum(model.elements[k]*s.composition.get(k,0) for k in self.elements)*AMU-s.charge*ME
                       for s in species]
        vacancies = []
        for site in self.sites:
            ids = [i for i,s in enumerate(species) if not s.composition and s.occupancy=={site:1}]
            if len(ids)!=1:raise ValueError(f"Require exactly one vacancy for {site}")
            vacancies.append(ids[0])
        rows = self.A+[self.z]+self.B
        names = self.elements+["charge"]+self.sites
        self.reactions = []
        self.minus,self.plus = [],[]
        self.electrode=[]
        events = []
        if len({r.id for r in model.reactions})!=len(model.reactions):raise ValueError("Duplicate reaction")
        for r in model.reactions:
            orders = r.reactants if r.orders is None else r.orders
            keys = r.reactants.keys()|r.products.keys()|orders.keys()|r.third_body.keys()
            if keys-set(self.names):raise ValueError(f"{r.id}: unknown species {sorted(keys-set(self.names))}")
            if r.location=="volume" and keys-set(self.gas):raise ValueError("Volume reactions require gas species")
            if orders.keys() & set(self.solid) or r.third_body.keys()-set(self.gas):
                raise ValueError("Solid activity must be unity. Third bodies must be gas species")
            if r.desorption and (r.incident or not r.reactants.keys() & set(self.surface) or
                                  not r.products.keys() & set(self.gas)):
                raise ValueError("Desorption requires surface reactants and gas products")
            if r.incident and r.incident not in self.gas:raise ValueError("Expected a gas incident species")
            left,right = ([side.get(k,0) for k in self.names] for side in (r.reactants,r.products))
            for key,row in zip(names,rows):
                imbalance = sum(a*(b-c) for a,b,c in zip(row,right,left))
                if key=="charge":imbalance+=r.electrode
                if imbalance:raise ValueError(f"{r.id} violates {key} conservation by {imbalance:+d}")
            if r.materials and material not in r.materials:continue
            self.electrode.append(r.electrode)
            self.minus.append(left)
            self.plus.append(right)
            self.reactions.append(r.id)
            electron = r.temperature=="electron"
            events.append(dict(left=left,right=right,orders=[orders.get(k,0) for k in self.names],
                               third=[r.third_body.get(k,0) for k in self.names],
                               params=[r.prefactor,r.exponent,r.reference or (1. if electron else 300.),
                                       r.activation_ev,*r.energy.model_dump().values()],
                               flags=[int(r.location=="surface"),int(electron),
                                      self.names.index(r.incident) if r.incident else -1,int(r.desorption)]))
            if r.event or r.impact_energy_reference or r.temperature=="wall":
                events[-1].update(event=r.event or "capture",wall_temperature=r.temperature=="wall",
                                  energy_reference=r.impact_energy_reference or 0.)
            if r.moment or r.external_flux or r.electrode:
                events[-1].update(moment=r.moment or "",electrode=r.electrode,external=r.external_flux)
        self.thermo_complete = all(s.formation_ev is not None for s in species)
        self.diffusivities = [s.diffusion if s.transport!="immobile" else None for s in species if s.phase=="gas"]
        data = dict(gas=len(self.gas),surface=len(self.surface),elements=len(self.elements),
                    invariants=rows,masses=self.masses,sites=self.capacities,vacancies=vacancies,
                    formation=[s.formation_ev or 0. for s in species],cv=[s.cv_kb for s in species],events=events)
        canonical = json.dumps([model.model_dump(mode="json"),material,data],sort_keys=True,
                               separators=(",",":"),allow_nan=False)
        self.digest = hashlib.sha256(canonical.encode()).hexdigest()
        self.native = _core.compile_network(data|dict(names=self.names,element_ids=self.elements))

    def vector(self, values, names=None):
        allowed = self.names if names is None else names
        if values.keys()-set(allowed):raise ValueError("State contains an unknown species or phase")
        return [values.get(k,0.) for k in allowed]

    def evaluate(self, densities, Tg=300., Te=1.):
        return self.native.evaluate(self.vector(densities,self.gas),Tg,Te)

    def context(self,densities,*,Tg,Te,moments=None,derivatives=None,incident=None):
        """External wall flux in particles/m²/s, or gas kinetics with frozen C2 values."""
        return self.native.context(self.vector(densities,self.gas),Tg,Te,moments or {},derivatives or {},
            [] if incident is None else self.vector(incident,self.gas))

    def boundary(self,densities,coverage=None,*,dt=0.,Te=1.,Tg=300.,Tw=300.,phi=0.,drop=0.,
                 incident=None,energy=None,dGamma=(),dEnergy=(),moments=None,derivatives=None):
        """Fluxes in particles/m²/s, E in eV. Extra derivatives are row-major."""
        return self.native.boundary(self.vector(densities,self.gas),self.vector(coverage or {},self.surface),dt,
            dict(Te=Te,Tg=Tg,Tw=Tw,phi=phi,drop=drop),
            dict(incident=self.vector(incident or {},self.gas),energy=self.vector(energy or {},self.gas),
                 dGamma=dGamma,dEnergy=dEnergy),moments or {},derivatives or {})

    def wall(self, densities, coverage=None, dt=0., Tg=300., Te=1., **boundary):
        """dt=0 solves stationary sites. Positive dt is backward Euler.
        coverage contains occupied activities only; vacancies are eliminated.
        """
        if boundary:return self.boundary(densities,coverage,dt=dt,Tg=Tg,Te=Te,**boundary)
        return self.native.wall(self.vector(densities,self.gas),self.vector(coverage or {},self.surface),dt,Tg,Te)


def legacy_network(old, moments=None):
    """Convert the legacy mass-action events in native map order (no duplicate core events)."""
    species = [Species(id=k,composition={s:n for s,n in (("Ar",a),("N",b)) if n},charge=z)
               for k,(a,b,z) in old.elements.items()]
    reactions = [Reaction(id=r.name,reactants=r.reactants,products=r.products,
                          prefactor=r.prefactor*old.multipliers.get(r.name,1.),temperature=r.temperature,
                          exponent=r.exponent,reference=r.t0,activation_ev=r.activation_ev,source=r.source,
                          energy=Channels(electron_loss=r.electron_loss_ev,gas_heat=r.gas_heat_ev,
                                          radiation=r.radiation_ev))
                 for r in sorted(old.processes,key=lambda r:r.name) if old.enabled]
    if moments is not None:
        # Frozen, already interpolated SI rate coefficients. Collisional
        # energy moments include ALL thresholds, including elastic recoil
        # if requested by the caller. Do not count thresholds again here.
        def add(name,lhs,rhs,k,loss=0.,**kw):
            reactions.append(Reaction(id="core_"+name,reactants=lhs,products=rhs,prefactor=k,
                              energy=Channels(electron_loss=loss),source="Ar/N2 local snapshot",**kw))
        for target in ("Ar","N2","N"):
            lhs = {"e":1,target:1}
            add(target+"_ion",lhs,{"e":2,target+"_plus":1},moments[target+"_ion"])
            # Signed energy moments in eV m³/s as energy-only events.
            value = moments[target+"_loss"]
            add(target+"_energy",lhs,lhs,abs(value),1. if value>=0 else -1.)
        for key,product in (("N2_diss",{"N":2}),("N2_A",{"N2_A":1}),("N2_B",{"N2_B":1}),
                            ("N2_C",{"N2_C":1})):
            add(key,{"N2":1,"e":1},product|{"e":1},moments[key])
        add("di",{"N2":1,"e":1},{"e":2,"N":1,"N_plus":1},moments["N2_di"])
        add("meta",{"Ar":1,"e":1},{"e":1,"Ar_meta":1},moments["Ar_meta"])
        add("step",{"Ar_meta":1,"e":1},{"Ar_plus":1,"e":2},moments["step"],4.2)
        add("cx",{"Ar_plus":1,"N2":1},{"Ar":1,"N2_plus":1},moments.get("cx",old.ar_charge_transfer))
        add("exchange",{"N_plus":1,"N2":1},{"N":1,"N2_plus":1},old.n_charge_transfer)
        add("recomb",{"N2_plus":1,"e":1},{"N":2},old.n2_dissociative_recombination,
            1.5*moments["Te"],temperature="electron",exponent=-.5,reference=.5)
    return Chemistry(elements={"Ar":39.948,"N":14.0067},species=species,reactions=reactions)
