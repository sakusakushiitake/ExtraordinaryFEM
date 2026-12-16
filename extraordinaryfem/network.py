"""Validated mass-action mechanisms and separate gas/surface data.

Concentrations use particles per cubic metre. An order k process has an SI
prefactor of m^(3*(k-1))/s. Electron temperatures and activation energies are
in eV, gas temperatures in K. No input is interpreted as executable code.
"""
from __future__ import annotations
from typing import Annotated,Literal
import math
from pydantic import BaseModel,ConfigDict,Field,model_validator

class Definition(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,validate_default=True)

Rate=Annotated[float,Field(ge=0,le=1.e30)]
Fraction=Annotated[float,Field(ge=0,le=1)]
Name=Annotated[str,Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,35}$")]
Count=Annotated[int,Field(ge=1,le=8)]
# Ar nuclei, N nuclei, positive elementary charges, in C++ index order.
FIXED={"e":(0,0,-1),"Ar":(1,0,0),"N2":(0,2,0),"N":(0,1,0),
       "Ar_plus":(1,0,1),"N2_plus":(0,2,1),"N_plus":(0,1,1),
       "Ar_meta":(1,0,0),"N2_A":(0,2,0)}

class Tracer(Definition):
    name:Name
    ar:int=Field(default=0,ge=0,le=12)
    nitrogen:int=Field(default=0,ge=0,le=12)
    diffusion_m2_s:float=Field(default=1.8e-5,ge=1.e-10,le=1,
                             description="Binary diffusion at 300 K, 101325 Pa")
    exponent:float=Field(default=1.7,ge=0,le=4)
    quench:Fraction=1.
    @model_validator(mode="after")
    def check(self):
        if not self.ar+self.nitrogen:raise ValueError("A tracer must contain Ar or N")
        if not self.name.startswith(("Ar_","N_","N2_")) or self.name.endswith("_flux"):
            raise ValueError("Prefix tracer names with Ar_, N_ or N2_. The suffix _flux is reserved")
        return self

class Reaction(Definition):
    name:Name
    reactants:dict[Name,Count]=Field(min_length=1,max_length=3)
    products:dict[Name,Count]=Field(min_length=1,max_length=8)
    prefactor:Rate
    temperature:Literal["gas","electron"]="gas"
    exponent:float=Field(default=0,ge=-8,le=8)
    activation_ev:float=Field(default=0,ge=0,le=500)
    reference_temperature:float|None=Field(default=None,gt=0,le=1.e6)
    electron_loss_ev:float=Field(default=0,ge=-200,le=200)
    gas_heat_ev:float=Field(default=0,ge=-200,le=200)
    radiation_ev:float=Field(default=0,ge=0,le=200)
    source:str=Field(min_length=1,max_length=350)
    @property
    def order(self):return sum(self.reactants.values())
    @property
    def t0(self):return self.reference_temperature or (300. if self.temperature=="gas" else 1.)
    def rate(self,T):
        if T<=0:raise ValueError("Temperature must be positive")
        ev=T if self.temperature=="electron" else T*8.617333262145e-5
        return self.prefactor*(T/self.t0)**self.exponent*math.exp(-self.activation_ev/ev)

class Surface(Definition):
    temperature:float|None=Field(default=None,ge=100,le=5000,description="Solid boundary temperature in K")
    accommodation:Fraction=.8
    n2_ion_dissociation:Fraction=0.
    n_ion_return:Fraction=1.
    loss_probability:dict[Name,Fraction]=Field(default_factory=dict,max_length=40)

class Surfaces(Definition):
    wafer:Surface=Field(default_factory=Surface)
    wall:Surface=Field(default_factory=Surface)
    window:Surface=Field(default_factory=Surface)
    neutral_law:Literal["thermal","two_stream"]="thermal"

STATES=[Tracer(name="N2_B",nitrogen=2),Tracer(name="N2_C",nitrogen=2)]
PAPER="https://doi.org/10.1088/1367-2630/14/4/043016 Table 2, "
def _r(name,k,lhs,rhs,source,**extra):
    return Reaction(name=name,prefactor=k,reactants=lhs,products=rhs,source=source,**extra)

# State-averaged triplet mechanism. Internal excitation may also go into
# vibration or photons. Only explicitly specified energy channels are tallied.
BUILTINS=[
    _r("Ar_pool",6.2e-16,{"Ar_meta":2},{"Ar_plus":1,"Ar":1,"e":1},"effective pooling estimate"),
    _r("Ar_to_C",3.2e-17,{"Ar_meta":1,"N2":1},{"Ar":1,"N2_C":1},PAPER+"18",gas_heat_ev=.52),
    _r("A_pool_B",7.7e-17,{"N2_A":2},{"N2_B":1,"N2":1},PAPER+"12"),
    _r("A_pool_C",1.5e-16,{"N2_A":2},{"N2_C":1,"N2":1},PAPER+"13"),
    _r("A_quench_N",4e-17,{"N2_A":1,"N":1},{"N2":1,"N":1},PAPER+"19"),
    _r("A_radiative",.5,{"N2_A":1},{"N2":1},"effective lifetime assumption",radiation_ev=6.169),
    _r("C_radiative",2.6e7,{"N2_C":1},{"N2_B":1},PAPER+"10",radiation_ev=3.679),
    _r("B_radiative",1.2e5,{"N2_B":1},{"N2_A":1},PAPER+"9",radiation_ev=1.184),
    _r("C_quench_N2",7.1e-18,{"N2_C":1,"N2":1},{"N2":2},PAPER+"15"),
    _r("B_quench_N2",1.5e-18,{"N2_B":1,"N2":1},{"N2":2},PAPER+"14"),
    _r("B_quench_Ar",1.e-19,{"N2_B":1,"Ar":1},{"N2":1,"Ar":1},PAPER+"20"),
    _r("B_to_A",2.85e-17,{"N2_B":1,"N2":1},{"N2_A":1,"N2":1},PAPER+"17, M=N2"),
    _r("N_pair_Ar",4.e-45,{"N":2,"Ar":1},{"N2_B":1,"Ar":1},PAPER+"22"),
    _r("N_pair_N2",4.e-45,{"N":2,"N2":1},{"N2_B":1,"N2":1},PAPER+"21, N+N+N2"),
]
REACTION_MAP={r.name:r for r in BUILTINS}
class Mechanism(Definition):
    enabled:bool=True
    tracers:list[Tracer]=Field(default_factory=list,max_length=24)
    reactions:list[Reaction]=Field(default_factory=list,max_length=128)
    multipliers:dict[Name,Annotated[float,Field(ge=0,le=1.e6)]]=Field(default_factory=dict,max_length=160)
    surfaces:Surfaces=Field(default_factory=Surfaces)
    include_rate_fields:bool=False
    ar_charge_transfer:Rate=7.e-17
    n_charge_transfer:Rate=1.e-16
    n2_dissociative_recombination:Rate=1.e-13
    ar_stepwise:Rate=6.8e-15
    @property
    def states(self):return [*STATES,*self.tracers]
    @property
    def processes(self):return [*BUILTINS,*self.reactions]
    @property
    def elements(self):
        return FIXED|{t.name:(t.ar,t.nitrogen,0) for t in self.states}
    @model_validator(mode="after")
    def check(self):
        z=self.elements
        if len(z)!=len(FIXED)+len(self.states):raise ValueError("Duplicate tracer")
        names=set()
        for r in self.processes:
            if r.name in names:raise ValueError(f"Duplicate reaction {r.name}")
            names.add(r.name)
            if r.order>3:raise ValueError(f"Reaction {r.name} exceeds order three")
            unknown=(r.reactants.keys()|r.products.keys())-z.keys()
            if unknown:raise ValueError(f"Reaction {r.name} contains unknown species {sorted(unknown)}")
            for i,label in enumerate(("Ar","N","charge")):
                def count(side):return sum(z[s][i]*v for s,v in side.items())
                if count(r.reactants)!=count(r.products):
                    raise ValueError(f"Reaction {r.name} violates {label} conservation")
            if r.reactants==r.products and not any((r.electron_loss_ev,r.radiation_ev,r.gas_heat_ev)):
                raise ValueError(f"Reaction {r.name} has no effect")
        if not self.multipliers.keys()<=names:raise ValueError("Unknown reaction multiplier")
        neutral={"N","Ar_meta","N2_A"}|{s.name for s in self.states}
        for a in (self.surfaces.wafer,self.surfaces.wall,self.surfaces.window):
            if not a.loss_probability.keys()<=neutral:raise ValueError("Unknown reactive surface species")
        return self

    def catalog(self):
        return dict(species=list(self.elements),tracers=[s.model_dump() for s in self.states],
            reactions=[r.model_dump()|dict(order=r.order,multiplier=self.multipliers.get(r.name,1.)) for r in self.processes])
    def compile(self):
        data={}
        def surface(species,default):
            return [getattr(self.surfaces,x).loss_probability.get(species,default) for x in ("wafer","wall","window")]
        for i,t in enumerate(self.states):
            data["rx_tracer_"+t.name]=[i,t.ar,t.nitrogen,t.diffusion_m2_s,t.exponent,*surface(t.name,t.quench)]
        if self.enabled:
            for r in self.processes:
                scale=self.multipliers.get(r.name,1.)
                a=[r.prefactor*scale,r.exponent,r.t0,r.activation_ev,float(r.temperature=="electron"),
                   r.electron_loss_ev,r.gas_heat_ev,r.radiation_ev]
                for s in self.elements:a.extend((r.reactants.get(s,0),r.products.get(s,0)))
                data["rx_event_"+r.name]=a
        return data

    def controls(self,p):
        v={"rx_Ar_charge":self.ar_charge_transfer,"rx_N_charge":self.n_charge_transfer,
           "rx_N2_recomb":self.n2_dissociative_recombination,"rx_Ar_step":self.ar_stepwise,
           "rx_track":float(self.include_rate_fields),"rx_two_stream":float(self.surfaces.neutral_law=="two_stream")}
        for i,key in enumerate(("wafer","wall","window")):
            b=getattr(self.surfaces,key)
            v.update({f"rx_{i}_T":b.temperature or p.wall_temperature,f"rx_{i}_a":b.accommodation,
                      f"rx_{i}_N2ion":b.n2_ion_dissociation,f"rx_{i}_Nion":b.n_ion_return})
            for j,species in enumerate(("Ar_meta","N2_A","N")):
                v[f"rx_{i}_s{j}"]=b.loss_probability.get(species,p.wall_n_recombination if j==2 else 1.)
        return v
