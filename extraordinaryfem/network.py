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
    # Energy per event deposited in the N2(X,v) vibrational reservoir. Hidden
    # at its default so legacy model JSON and result digests are unchanged.
    vib_energy_ev:float=Field(default=0.,ge=-200.,le=200.,exclude_if=lambda x:x==0)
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
    # Implicit thermal N+/N2+ exchange (design §4.4), consumed natively from
    # rx_R25..rx_R27. Zero (hidden) by default; see ar_n2_mechanism().
    n2_plus_n_charge_transfer:Rate=Field(default=0.,exclude_if=lambda x:x==0)
    n_plus_n2_vib_charge_transfer:Rate=Field(default=0.,exclude_if=lambda x:x==0)
    n_plus_n2a_charge_transfer:Rate=Field(default=0.,exclude_if=lambda x:x==0)
    # N(2D,2P) stepwise ionization, consumed natively only with
    # n_excited_model="state_resolved". Default (None, hidden): Kimura &
    # Kasugai (2010) Table III k43=1.7e-14 Te^0.5 exp(-13.07/Te) and
    # k44=9.4e-15 Te^0.67 exp(-11.25/Te), multiplied by
    # n_excited_stepwise_scale (rx_N_step_scale; 0 disables). An explicit
    # n_excited_stepwise=A (rx_N_step) restores the legacy shared estimate
    # A Te^0.5 exp(-E/Te) and ignores the scale. Electron energy losses are
    # the thresholds 12.15/10.96 eV in both cases (design §9 uncertainty).
    n_excited_stepwise:Rate|None=Field(default=None,exclude_if=lambda x:x is None)
    n_excited_stepwise_scale:float=Field(default=1.,ge=0.,le=1.e3,exclude_if=lambda x:x==1.)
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
        if self.n_excited_stepwise is not None and self.n_excited_stepwise_scale!=1.:
            raise ValueError("n_excited_stepwise_scale scales the Kimura k43/k44 default; "
                             "omit it with an explicit legacy n_excited_stepwise prefactor")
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
            if r.reactants==r.products and not any((r.electron_loss_ev,r.radiation_ev,r.gas_heat_ev,r.vib_energy_ev)):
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
                   r.electron_loss_ev,r.gas_heat_ev,r.radiation_ev,r.vib_energy_ev]
                for s in self.elements:a.extend((r.reactants.get(s,0),r.products.get(s,0)))
                data["rx_event_"+r.name]=a
        return data

    def controls(self,p):
        v={"rx_Ar_charge":self.ar_charge_transfer,"rx_N_charge":self.n_charge_transfer,
           "rx_N2_recomb":self.n2_dissociative_recombination,"rx_Ar_step":self.ar_stepwise,
           "rx_track":float(self.include_rate_fields),"rx_two_stream":float(self.surfaces.neutral_law=="two_stream"),
           "rx_R25":self.n2_plus_n_charge_transfer,"rx_R26":self.n_plus_n2_vib_charge_transfer,
           "rx_R27":self.n_plus_n2a_charge_transfer}
        if self.n_excited_stepwise is not None:v["rx_N_step"]=self.n_excited_stepwise
        if self.n_excited_stepwise_scale!=1.:v["rx_N_step_scale"]=self.n_excited_stepwise_scale
        for i,key in enumerate(("wafer","wall","window")):
            b=getattr(self.surfaces,key)
            v.update({f"rx_{i}_T":b.temperature or p.wall_temperature,f"rx_{i}_a":b.accommodation,
                      f"rx_{i}_N2ion":b.n2_ion_dissociation,f"rx_{i}_Nion":b.n_ion_return})
            for j,species in enumerate(("Ar_meta","N2_A","N")):
                v[f"rx_{i}_s{j}"]=b.loss_probability.get(species,p.wall_n_recombination if j==2 else 1.)
        return v

# ---------------------------------------------------------------------------
class ResolvedMechanism(Mechanism):
    """Transient full process list. Never append the defaults a second time."""
    reactions:list[Reaction]=Field(max_length=128+len(BUILTINS))

    @property
    def processes(self):
        return self.reactions


# Ar/N2 Phase 1B/1C opt-in mechanism (design 2026-12-22 §4.4, §5.1, §5.2).
# Nothing below alters BUILTINS or the Mechanism() defaults.
AR_TO_B_HEAT_EV=(.52,2.10,4.197)  # control, ~50% partition, full thermalization of 11.55-7.353 eV
POOLING_HEAT={  # (gas_heat_ev, vib_energy_ev) for A_pool_B and A_pool_C
    "pintassilgo_2017":((4.0,.573),(.4,.573)),  # Pintassilgo 2017 R1/R2, N2(X,v=2)
    "guerra_2004":((2.0,2.211),(.4,.573))}      # Guerra 2004 C2 sensitivity, N2(X,v=8) for B
PINTASSILGO="Pintassilgo & Guerra 2017 (R1/R2 heat); "
GUERRA="Guerra et al. 2004 C2 sensitivity; "

def _heat(x,label):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=200:
        raise ValueError(f"{label} must be a finite energy in [0, 200] eV")
    return float(x)

# ---------------------------------------------------------------------------
# Phase 2A: two-state Ar(4s) resonance levels (design 2026-12-22 §6).
# Ar_meta lumps 1s5+1s3 (g=5+1=6, effective 11.55 eV). Kimura's lumped
# metastable->resonant electron mixing (2.0e-13 m^3/s) is partitioned by
# g_j/(g_4+g_2)=1/2, never duplicated; reverse rates follow detailed balance
# (g_m/g_j=2). The ~0.07/0.28 eV gaps are charged to electrons both ways, so
# the mixing pair is energy neutral at Te=Tg. Optically trapped radiation
# A_j*eta(tau_j) is applied natively (core/plasma.cpp), never as an event.
AR_RES_TRACERS=(("Ar_res4",11.62),("Ar_res2",11.83))
KIMURA="Kimura & Kasugai 2010 lumped Ar_m<->Ar_r mixing 2.0e-13 m^3/s, partitioned by g_j/(g_4+g_2); "
KLAGES="Klages et al. 2020 Table 1 state-specific Ar(4s)+N2 quenching, 50:50 B/C; "


def _ar_resonance():
    tracers=[Tracer(name=name,ar=1,diffusion_m2_s=1.8e-5) for name,_ in AR_RES_TRACERS]
    out=[]
    for name,e in AR_RES_TRACERS:
        gap=round(e-11.55,10)
        out+=[_r(f"{name}_mix_up",1.0e-13,{"Ar_meta":1,"e":1},{name:1,"e":1},KIMURA+"forward",
                 temperature="electron",activation_ev=gap,electron_loss_ev=gap),
              _r(f"{name}_mix_down",2.0e-13,{name:1,"e":1},{"Ar_meta":1,"e":1},KIMURA+"detailed balance g_m/g_j=6/3",
                 temperature="electron",electron_loss_ev=-gap)]
    for name,k in (("Ar_res4",.4e-17),("Ar_res2",2.7e-17)):
        out+=[_r(f"{name}_to_B",k,{name:1,"N2":1},{"Ar":1,"N2_B":1},KLAGES+"N2(B)"),
              _r(f"{name}_to_C",k,{name:1,"N2":1},{"Ar":1,"N2_C":1},KLAGES+"N2(C)")]
    return tracers,out


# Phase 2B: state-resolved N(2D), N(2P) and N2(a'). Gas heat stays zero for
# N(2D,2P)+N2 (Pintassilgo 2017 baseline, design §5.2). Superelastic electron
# quenching returns the level gap to electrons (electron_loss_ev < 0).
THORSTEINSSON="Thorsteinsson & Gudmundsson 2009; "
GUERRA_2004="Guerra et al. 2004; Kimura & Kasugai 2010; "
N_EXCITED_TRACERS=(("N_2D",2.38),("N_2P",3.58),("N2_ap",8.398))


def _n_excited():
    tracers=[Tracer(name="N_2D",nitrogen=1,diffusion_m2_s=2.5e-5),
             Tracer(name="N_2P",nitrogen=1,diffusion_m2_s=2.5e-5),
             Tracer(name="N2_ap",nitrogen=2,diffusion_m2_s=1.8e-5)]
    out=[_r("N2D_quench_N2",1.0e-19,{"N_2D":1,"N2":1},{"N":1,"N2":1},THORSTEINSSON+"1e-19 exp(-510/Tg)",
            activation_ev=510*8.617333262145e-5),
         _r("N2P_quench_N2",6.0e-20,{"N_2P":1,"N2":1},{"N":1,"N2":1},THORSTEINSSON+"N(2P)+N2"),
         _r("N2P_quench_N_2D",6.0e-19,{"N_2P":1,"N":1},{"N_2D":1,"N":1},THORSTEINSSON+"N(2P)+N->N(2D)+N"),
         _r("N2P_quench_N_4S",1.8e-18,{"N_2P":1,"N":1},{"N":2},THORSTEINSSON+"N(2P)+N->2N(4S)"),
         _r("N2D_e_quench",5.5e-16,{"N_2D":1,"e":1},{"N":1,"e":1},THORSTEINSSON+"superelastic",
            temperature="electron",electron_loss_ev=-2.38),
         _r("N2P_e_to_2D",1.5e-16,{"N_2P":1,"e":1},{"N_2D":1,"e":1},THORSTEINSSON+"superelastic",
            temperature="electron",electron_loss_ev=-1.20),
         _r("N2ap_quench_N2",1.9e-19,{"N2_ap":1,"N2":1},{"N2_B":1,"N2":1},GUERRA_2004+"a'+N2->B+N2"),
         _r("N2ap_quench_Ar",1.7e-20,{"N2_ap":1,"Ar":1},{"N2_B":1,"Ar":1},GUERRA_2004+"a'+Ar->B+Ar"),
         _r("N2ap_quench_N",1.0e-16,{"N2_ap":1,"N":1},{"N2":1,"N":1},GUERRA_2004+"a'+N->X+N"),
         _r("N2ap_rad",1.0e2,{"N2_ap":1},{"N2":1},GUERRA_2004+"effective a'->X radiation",radiation_ev=8.398)]
    return tracers,out


def ar_n2_mechanism(*,ar_to_b_heat_ev=.52,pooling_heat="pintassilgo_2017",b_to_a_heat_ev=0.,
                    fix_n_plus=True,ar_bc_split=True,base=None,ar_resonance=False,n_excited=False):
    """Return a validated opt-in Ar/N2 mechanism.

    ar_to_b_heat_ev: direct gas heat of Ar_m + N2 -> Ar + N2(B). The staged
        ablation uses AR_TO_B_HEAT_EV = (0.52, 2.10, 4.197) eV; any other
        finite value in [0, 200] eV is accepted for sweeps. Energy above the
        tallied heat stays in unresolved_energy_ledger().
    pooling_heat: "legacy" keeps the BUILTINS pooling events (no heat);
        "pintassilgo_2017" or "guerra_2004" replace A_pool_B/A_pool_C by
        *_phys events with gas heat plus paired N2(X,v) injection
        (vib_energy_ev, reported as reaction_vib_W).
    b_to_a_heat_ev: if positive, B_to_A is replaced by B_to_A_phys with
        this gas heat (0.18 eV = 15%, 0.86 eV = historical 70%).
    fix_n_plus: zero the endothermic N+ + N2 exchange and enable the native
        R25/R26/R27 controls (rx_R25..rx_R27). No generic reactions are added;
        the native plasma/space-charge closure must consume these controls
        (without it N+ loses its volume sink and cold starts may not converge).
    ar_bc_split: halve Ar_to_C and add Ar_to_B at 1.60e-17 m^3/s, keeping
        the total Ar_m + N2 quenching at 3.20e-17 m^3/s (Ar_to_2N = 0).
    base: optional Mechanism to extend; defaults to Mechanism().
    ar_resonance: add Ar_res4/Ar_res2 tracers, partitioned reversible mixing
        with Ar_meta and Klages state-specific N2 quenching (Phase 2A; pair
        with Controls.ar_resonance_model="two_state").
    n_excited: add N_2D/N_2P/N2_ap tracers and their quenching (Phase 2B;
        pair with Controls.n_excited_model="state_resolved"). N2(a')
        associative ionization to N4+ is deliberately left to Phase 3B.
    """
    ar_to_b_heat_ev=_heat(ar_to_b_heat_ev,"ar_to_b_heat_ev")
    b_to_a_heat_ev=_heat(b_to_a_heat_ev,"b_to_a_heat_ev")
    if pooling_heat!="legacy" and pooling_heat not in POOLING_HEAT:
        raise ValueError(f"pooling_heat must be one of {('legacy',*POOLING_HEAT)}")
    base=Mechanism() if base is None else base
    data=base.model_dump()
    mult,extra=data["multipliers"],[]
    if ar_bc_split:
        mult["Ar_to_C"]=.5*base.multipliers.get("Ar_to_C",1.)
        extra.append(_r("Ar_to_B",1.60e-17,{"Ar_meta":1,"N2":1},{"Ar":1,"N2_B":1},
            "Kolts et al. 1977; Klages et al. 2020 (50:50 direct B/C split, Ar_to_2N=0)",
            gas_heat_ev=ar_to_b_heat_ev))
    if pooling_heat in POOLING_HEAT:
        (hb,vb),(hc,vc)=POOLING_HEAT[pooling_heat]
        ref=PINTASSILGO if pooling_heat=="pintassilgo_2017" else GUERRA
        mult["A_pool_B"]=mult["A_pool_C"]=0.
        extra+=[_r("A_pool_B_phys",7.7e-17,{"N2_A":2},{"N2_B":1,"N2":1},ref+PAPER+"12",
                   gas_heat_ev=hb,vib_energy_ev=vb),
                _r("A_pool_C_phys",1.5e-16,{"N2_A":2},{"N2_C":1,"N2":1},ref+PAPER+"13",
                   gas_heat_ev=hc,vib_energy_ev=vc)]
    if b_to_a_heat_ev>0:
        mult["B_to_A"]=0.
        extra.append(_r("B_to_A_phys",2.85e-17,{"N2_B":1,"N2":1},{"N2_A":1,"N2":1},
            PAPER+"17, M=N2; heat partition sensitivity (design §5.2)",gas_heat_ev=b_to_a_heat_ev))
    for flag,build in ((ar_resonance,_ar_resonance),(n_excited,_n_excited)):
        if not flag:continue
        tracers,reactions=build()
        data["tracers"]+=[t.model_dump() for t in tracers]
        extra+=reactions
    data["reactions"]+=[r.model_dump() for r in extra]
    if fix_n_plus:
        data.update(n_charge_transfer=0.,n2_plus_n_charge_transfer=7.2e-19,
                    n_plus_n2_vib_charge_transfer=2.0e-17,n_plus_n2a_charge_transfer=2.0e-17)
    return Mechanism.model_validate(data)

# Internal energy per particle [eV] above Ar, N2(X,v=0) and a resting electron.
ELEMENTARY_CHARGE=1.602176634e-19
N2_BOND_EV=9.7537
LEVEL_EV={"e":0.,"Ar":0.,"N2":0.,"Ar_meta":11.55,"N2_A":6.169,"N2_B":7.353,"N2_C":11.032,
          "N":N2_BOND_EV/2,"Ar_plus":15.7596,"N2_plus":15.581,"N_plus":N2_BOND_EV/2+14.5341,
          # Phase 2A/2B tracers (only reactions naming them use these levels).
          "Ar_res4":11.62,"Ar_res2":11.83,"N_2D":N2_BOND_EV/2+2.38,"N_2P":N2_BOND_EV/2+3.58,"N2_ap":8.398}

def unresolved_energy_ledger(result,*,mechanism=None,levels=None):
    """Per-reaction enthalpy ledger of the mass-action events of a solution.

    delta_E_ev is the internal-energy drop (reactants minus products, using
    LEVEL_EV updated with ``levels``). tallied_ev = gas_heat_ev + radiation_ev
    + vib_energy_ev - electron_loss_ev, where -electron_loss_ev is the energy
    given to electrons (electron_loss_ev > 0 is an electron sink, as in C++).
    unresolved_ev = delta_E_ev - tallied_ev. Each W entry closes exactly:
    available_W = gas_heat_W + radiation_W + vib_W + electron_W + unresolved_W.
    Reactions with species of unknown energy are listed in ``skipped``.
    """
    stats=getattr(result,"stats",result)
    m=mechanism if mechanism is not None else result.model.mechanism
    E=LEVEL_EV|dict(levels or {})
    keys=("available_W","gas_heat_W","radiation_W","vib_W","electron_W","unresolved_W")
    rows,skipped,totals=[],[],dict.fromkeys(keys,0.)
    for r in m.processes:
        key=f"event_{r.name}_s"
        if key not in stats:continue
        if (r.reactants.keys()|r.products.keys())-E.keys():
            skipped.append(r.name);continue
        rate=float(stats[key])
        dE=sum(E[s]*n for s,n in r.reactants.items())-sum(E[s]*n for s,n in r.products.items())
        tallied=r.gas_heat_ev+r.radiation_ev+r.vib_energy_ev-r.electron_loss_ev
        w=ELEMENTARY_CHARGE*rate
        row=dict(name=r.name,rate_s=rate,delta_E_ev=dE,tallied_ev=tallied,unresolved_ev=dE-tallied,
                 available_W=w*dE,gas_heat_W=w*r.gas_heat_ev,radiation_W=w*r.radiation_ev,
                 vib_W=w*r.vib_energy_ev,electron_W=-w*r.electron_loss_ev)
        row["unresolved_W"]=row["available_W"]-row["gas_heat_W"]-row["radiation_W"]-row["vib_W"]-row["electron_W"]
        for k in keys:totals[k]+=row[k]
        rows.append(row)
    # Native totals for cross-checks (reaction_electron_loss_W == -electron_W).
    for s in ("reaction_heat_W","reaction_radiation_W","reaction_vib_W","reaction_electron_loss_W"):
        if s in stats:totals["stats_"+s]=float(stats[s])
    return dict(reactions=rows,totals=totals,skipped=skipped)
