"""Standalone C1 reference reactors. Number densities in m^-3, fluxes in SI.

No electric field or electronegative transport closure. Gas temperatures are
prescribed in the flow solver. An isothermal bath, when used, is explicit.
"""
from __future__ import annotations

import math
from typing import Literal
from pydantic import Field, model_validator
from .config import Strict
from .chem_model import Chemistry, Positive, Nonnegative
from .chemistry import KB


class ReactorResult(Strict):
    mechanism_hash: str
    density: dict[str,float]
    coverage: dict[str,float]
    solid_count: dict[str,float]
    surface_change: dict[str,float]
    exhaust_count: dict[str,float]
    pressure: float
    temperature: float
    outlet_m3_s: float
    residual: float
    iterations: int
    invariants: dict[str,float]
    energy_J: dict[str,float]
    thermo_complete: bool
    raw: dict[str,list[float]]


class Reactor(Strict):
    mechanism: Chemistry
    material: str = "wall"
    density: dict[str,Nonnegative]
    coverage: dict[str,Nonnegative] = Field(default_factory=dict)
    volume: Positive = 1.
    area: Nonnegative = 0.
    Tg: Positive = 300.
    Te: Positive = 1.
    pressure: Positive | None = None
    feed: dict[str,Nonnegative] = Field(default_factory=dict)  # particles/s
    inlet_temperature: Positive | None = None
    surface_mode: Literal["steady","transient"] = "steady"
    trace_convergence: bool = Field(default=False,description="Normalize gas residuals by individual species inventories")
    thermal: Literal["isothermal","adiabatic"] = "isothermal"
    dt: Positive
    steps: int = Field(default=1,ge=1,le=100000)

    @model_validator(mode="after")
    def constraints(self):
        if self.feed and self.pressure is None:
            raise ValueError("Closed vessel cannot have an inlet")
        if self.pressure and self.thermal=="adiabatic":
            raise ValueError("Open reference reactor requires prescribed temperature")
        return self

    def solve(self):
        m = self.mechanism.compile(self.material)
        c = m.vector(self.density,m.gas)
        if not sum(c):raise ValueError("Empty gas")
        if self.pressure:
            initial = KB*self.Tg*sum(v for k,v in zip(m.gas,c) if k!="e")
            if not math.isclose(initial,self.pressure,rel_tol=1.e-10):
                raise ValueError("Initial pressure inconsistent with heavy gas inventory")
        if self.thermal=="adiabatic" and (not m.thermo_complete or "e" in m.gas):
            raise ValueError("Closed thermal evolution requires neutral thermochemical data")
        feed = m.vector(self.feed,m.gas)
        raw = m.native.reactor(dict(volume=self.volume,area=self.area,Tg=self.Tg,Te=self.Te,
                               dt=self.dt,steps=self.steps,pressure=self.pressure or 0.,
                               inlet_temperature=self.inlet_temperature or self.Tg,
                               electron=m.gas.index("e") if "e" in m.gas else -1,
                                surface_transient=int(self.surface_mode=="transient"),trace_convergence=int(self.trace_convergence),
                               adiabatic=int(self.thermal=="adiabatic")),
                               dict(density=c,coverage=m.vector(self.coverage,m.surface),feed=feed))
        time,T,p,out,res,it = raw["state"]
        # Net changes include all phases. For quasi-steady surfaces there is
        # deliberately no time inventory: use transient mode for loading.
        end = raw["density"]
        terms = [[self.volume*b,-self.volume*a,o,-time*f] for a,b,o,f in zip(c,end,raw["exhaust_count"],feed)]
        terms.extend([[x] for x in raw["surface_change"]+raw["solid_count"]])
        invariants = {}
        for name,row in zip(m.elements+["charge","mass"],m.A+[m.z,m.masses]):
            signed = [a*v for a,group in zip(row,terms) for v in group]
            invariants[name] = math.fsum(signed)/max(1.e-100,math.fsum(map(abs,signed)))
        energy = dict(zip(("initial","final","stored","inlet","outlet","escaped","required_bath"),raw["thermal_J"]))
        for key in ("volume","wall"):
            electron,gas,wall,radiation,formation = raw[key+"_J"]
            energy.update({key+"_"+k:v for k,v in dict(electron_loss=electron,gas_heat=gas,wall_heat=wall,
                          radiation=radiation,formation=formation,unassigned=electron-gas-wall-radiation-formation).items()})
        return ReactorResult(mechanism_hash=m.digest,density=dict(zip(m.gas,end)),coverage=dict(zip(m.surface,raw["coverage"])),
                   solid_count=dict(zip(m.solid,raw["solid_count"])),surface_change=dict(zip(m.surface,raw["surface_change"])),
                   exhaust_count=dict(zip(m.gas,raw["exhaust_count"])),pressure=p,temperature=T,outlet_m3_s=out,
                   residual=res,iterations=int(it),invariants=invariants,energy_J=energy,thermo_complete=m.thermo_complete,raw=raw)


class FlowResult(Strict):
    mechanism_hash: str
    x: list[float]
    fractions: dict[str,list[float]]
    mass_flow: list[float]
    pressure_out: float | None
    pressure_drop: float
    residual: float
    iterations: int
    Kn_gap: list[float]
    Kn_rho: list[float]
    Kn_T: list[float]
    diagnostics: list[str]
    raw: dict[str,list[float]]


class Flow1D(Strict):
    """Normal: reservoir at x=0, reactive wall at L. Axial: circular
    hydraulic resistance, prescribed feed mass rate and downstream p0.
    surface_dt is a local transient site step in a quasi-steady gas field.
    """
    mechanism: Chemistry
    material: str = "wall"
    geometry: Literal["normal","axial"]
    length: Positive
    cells: int = Field(default=16,ge=2,le=512)
    area: Positive | list[Positive] = 1.
    perimeter: Nonnegative | list[Nonnegative] = 0.
    pressure: Positive
    temperature: Positive | list[Positive] = 300.
    Te: Positive = 1.
    inlet: dict[str,Nonnegative]
    inlet_mass_flow: Positive | None = None
    viscosity: Positive
    cross_section: Positive  # hard sphere effective gas-gas collision area
    gap: Positive
    coverage: dict[str,Nonnegative] = Field(default_factory=dict)
    surface_dt: Nonnegative = 0.

    @model_validator(mode="after")
    def constraints(self):
        if (self.geometry=="axial")!=(self.inlet_mass_flow is not None):
            raise ValueError("Only axial flow requires prescribed inlet mass flow")
        if self.geometry=="normal" and (self.perimeter!=0 or isinstance(self.area,list)):
            raise ValueError("Normal geometry has constant area and a single end wall")
        for v in (self.temperature,self.area,self.perimeter):
            if isinstance(v,list) and len(v)!=self.cells:raise ValueError("Supply one value per cell")
        return self

    def solve(self):
        m = self.mechanism.compile(self.material)
        if any(m.z[:len(m.gas)]):raise ValueError("Charged species transport is unsupported in C1")
        if None in m.diffusivities:raise ValueError("Provide gas diffusivities at operating conditions")
        def expand(a):
            return a if isinstance(a,list) else [a]*self.cells
        raw = m.native.flow(dict(axial=int(self.geometry=="axial"),length=self.length,
                    pressure=self.pressure,Te=self.Te,viscosity=self.viscosity,cross_section=self.cross_section,
                    inlet_mass_flow=self.inlet_mass_flow or 0.,gap=self.gap,surface_dt=self.surface_dt),
                    dict(temperature=expand(self.temperature),area=expand(self.area),perimeter=expand(self.perimeter),
                         inlet=m.vector(self.inlet,m.gas),D=m.diffusivities,coverage=m.vector(self.coverage,m.surface)))
        it,res,drop,p,scale = raw["stats"]
        diagnostics = []
        kn = max(max(raw[k]) for k in ("Kn_gap","Kn_rho","Kn_T"))
        if kn>=.01:diagnostics.append("free_molecular" if kn>=10 else "transition" if kn>=.1 else "slip")
        if drop>.05*p:diagnostics.append("pressure_perturbation_large")
        if max(map(abs,raw["balance"]))>1.e-8*scale:raise ValueError("Species balance failed")
        return FlowResult(mechanism_hash=m.digest,x=raw["x"],mass_flow=raw["mass_flow"],
                          fractions={k:raw["fractions"][j::len(m.gas)] for j,k in enumerate(m.gas)},
                          pressure_out=p if self.geometry=="axial" else None,pressure_drop=drop,
                          residual=res,iterations=int(it),diagnostics=diagnostics,raw=raw,
                          **{k:raw[k] for k in ("Kn_gap","Kn_rho","Kn_T")})
