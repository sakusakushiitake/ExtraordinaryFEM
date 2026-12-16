"""Independent uniform-field electron swarm with an exact-flight collision clock."""
from __future__ import annotations

from typing import Literal
import math
import numpy as np
from pydantic import Field,model_validator

from . import chemistry,_core
from .config import Strict
from .kinetics import collision_table


class SwarmStudy(Strict):
    """SI units except E/N (Td, rms), grid and launch energies (eV)."""
    field_td: float=Field(gt=0,le=1e5)
    pressure: float=Field(default=10.,gt=0,le=1.e7)
    temperature: float=Field(default=300.,ge=30.,le=10000.)
    frequency: float=Field(default=0.,ge=0.,le=1.e11)
    gas: dict[str,float]=Field(default_factory=lambda:{"Ar":.9,"N2":.1})
    chemistry_id: str=Field(default=chemistry.BUILTIN,pattern=chemistry.KEY_PATTERN)
    batches: int=Field(default=8,ge=2,le=128)
    per_batch: int=Field(default=1024,ge=16,le=100000)
    duration: float|None=Field(default=None,gt=0.,le=.5)
    burn_frames: int=Field(default=128,ge=0,le=100000)
    frames: int=Field(default=256,ge=16,le=100000)
    seed: int=Field(default=237,ge=0,le=2**32-1)
    energy_bins: int=Field(default=4800,ge=200,le=50000)
    max_ev: float=Field(default=240.,ge=30.,le=4000.)
    launch_temperature: float|None=Field(default=None,gt=0.,le=2000.)
    compare_two_term: bool=True
    sharing: Literal["equal","opb"]="equal"
    scattering: Literal["isotropic","vahedi_surendra"]="isotropic"
    population: Literal["fixed","branching"]="fixed"
    general: bool=False
    reversible: bool=False
    effective_policy: Literal["reject","raise_total"]="reject"
    ar_replacements: tuple[Literal["elastic","excitation","ionization"],...]=Field(default=(),max_length=3)

    @model_validator(mode="after")
    def check(self):
        if set(self.gas)-{"Ar","N2","N","O2","O","NO"} or min(self.gas.values(),default=-1)<0 or abs(sum(self.gas.values())-1)>1e-9:
            raise ValueError("Set nonnegative supported gas fractions summing to one")
        if self.use_general:
            if self.sharing!="equal" or self.scattering!="isotropic" or self.ar_replacements:
                raise ValueError("General MC requires equal sharing, isotropic scattering and native data")
            if self.chemistry_id!=chemistry.BUILTIN or self.energy_bins>12000:
                raise ValueError("General MC requires iaa-2023 and at most 12000 bins")
        if self.ar_replacements and (not self.gas.get("Ar") or len(set(self.ar_replacements))!=len(self.ar_replacements)):
            raise ValueError("Ar substitutions require argon and distinct channels")
        if self.sharing=="opb" and self.gas.get("N",0)>0:
            raise ValueError("OPB widths are specified for Ar and N2 only")
        if self.population=="branching" and self.frequency:
            raise ValueError("Independent branching reference is DC only")
        if self.launch_temperature is None and not self.compare_two_term:
            raise ValueError("Set launch_temperature for a Maxwellian start or enable the two-term solve")
        if self.compare_two_term and self.energy_bins>12000:
            raise ValueError("Two-term comparison supports up to 12000 energy bins")
        if (self.frames+self.burn_frames)*self.per_batch*self.batches>2.e9 or self.per_batch*self.batches>2_000_000:
            raise ValueError("Too many swarm samples")
        return self

    @property
    def use_general(self):
        return self.general or self.reversible or bool(set(self.gas)-set(chemistry.TARGETS))

    def report(self):
        result=self.solve()
        result["series"]={k:a.tolist() for k,a in result["series"].items()}
        result["kind"]="swarm"
        result["provenance"]=chemistry.metadata(self.chemistry_id)
        if self.ar_replacements:result["provenance"]["Ar_reference"]="https://doi.org/10.1088/0963-0252/8/3/201"
        return result

    def solve(self):
        active={k:v for k,v in self.gas.items() if v>0}
        N=self.pressure/(self.temperature*chemistry.KB)
        duration=self.duration or 6.e15/N
        cycles=0
        if self.frequency:
            # Exact complete periods for the current harmonic. Ensure
            # equal-time samples visit every phase of the output grid.
            cycles=max(1,round(duration*self.frequency))
            while math.gcd(self.frames,cycles)>1:cycles+=1
            duration=cycles/self.frequency
        if self.use_general:return self._homogeneous(active,N,duration,cycles)
        xs=chemistry.CrossSections(self.chemistry_id,self.temperature,self.energy_bins,self.max_ev,ar_replacements=self.ar_replacements)
        if not set(active)<=xs.gases:
            raise ValueError("No electron scattering data for some targets")
        reference={}
        if self.compare_two_term:
            ref=xs.solve(active,[self.field_td],2*math.pi*self.frequency/N)
            f=ref["F"][0]
            reference={name:float(ref[name][0]) for name in ("energy_ev","mobility_N","mobility_imag_N","diffusion_N")}
            reference["ion_m3s"]=float(sum(frac*ref["rates"].get(g+suffix,np.zeros(1))[0]
                                            for g,frac in active.items() for suffix in ("_ion","_di")))
            reference["flux_velocity"]=reference["mobility_N"]*self.field_td*1.e-21
            target_pdf=np.sqrt(xs.u)*f
        if self.launch_temperature is not None:
            f=xs.maxwell(self.launch_temperature)[0]
        cdf=np.cumsum(f*np.sqrt(xs.u))
        cfg=dict(per_batch=self.per_batch,batches=self.batches,burn=self.burn_frames,frames=self.frames,
                 temperature=self.temperature,frequency=self.frequency,field_rms=N*self.field_td*1.e-21,
                 seed=self.seed,interval=duration/self.frames,opb=float(self.sharing=="opb"),
                 branching=float(self.population=="branching"))
        table=collision_table(self.chemistry_id,self.temperature,self.energy_bins,self.max_ev,
                              self.ar_replacements,self.scattering=="vahedi_surendra")
        out=_core.swarm_mc(cfg,table,[N*active.get(k,0.) for k in chemistry.TARGETS],xs.u,cdf/cdf[-1])
        a=out["stats"]
        flags=[]
        if a["ions"]<100 or a["se_ion_m3s"]>.1*a["ion_m3s"]:flags.append("swarm_ion_statistics")
        if a["maximum_ev"]>.85*self.max_ev:flags.append("swarm_energy_grid")
        if a["se_mobility_N"]>.05*abs(a["mobility_N"]):flags.append("swarm_drift_statistics")
        if abs(a["last_ev"]-a["first_ev"])>.025*a["mean_ev"]:flags.append("swarm_nonstationary")
        if self.population=="fixed" and a["ions"]/(self.per_batch*self.batches)>.1*self.per_batch:
            flags.append("swarm_genealogy")
        if self.frequency:
            reference.pop("flux_velocity",None)
        series=out["series"]|dict(energy_ev=xs.u,time_s=np.arange(1,self.frames+1)*cfg["interval"])
        if reference:
            series["two_term_pdf"]=target_pdf
            a["pdf_l1"]=float(xs.du*np.sum(abs(series["pdf"]-target_pdf)))
        return dict(stats=a,series=series,warnings=flags,two_term=reference,settings=self.model_dump(mode="json"),
                    neutral_density=N,field_rms=cfg["field_rms"],measurement_s=duration,
                    excluded_s=self.burn_frames*cfg["interval"],periods=cycles,
                    collision_data=self.chemistry_id,ensemble=self.batches*self.per_batch,
                    definition=f"Homogeneous temporal swarm, {self.scattering} elastic scattering, "
                               f"{self.sharing} sharing, {self.population} population, no Coulomb collisions",
                    two_term_model="isotropic momentum transfer and equal energy sharing",
                    opb_width_eV={"Ar":10., "N2":13.} if self.sharing=="opb" else {})

    def _homogeneous(self,active,N,duration,cycles):
        from .collision_data import CollisionSet
        xs=CollisionSet(active,self.temperature,self.energy_bins,self.max_ev,frequency=self.frequency,density=N,
                        reversible=self.reversible,effective_policy=self.effective_policy)
        reference={}
        if self.compare_two_term:
            rec=xs.direct(self.field_td,retain=True,channels=False)
            if rec["status"]!="ok":raise ValueError(rec["status"])
            f=rec.pop("F")
            target=np.sqrt(xs.u)*f
            reference=rec|dict(energy_ev=1.5*rec["temperature"],ion_m3s=rec["ionization_N"],
                               attachment_m3s=rec["attachment_N"],mobility_N=rec["mobility_ac_real_N"],
                               mobility_imag_N=rec["mobility_ac_imag_N"])
            if not self.frequency:reference["flux_velocity"]=self.field_td*1.e-21*rec["mobility_N"]
        if self.launch_temperature is not None:
            f=np.exp(-(xs.u-xs.u[0])/self.launch_temperature)
        cdf=np.cumsum(f*np.sqrt(xs.u))
        cfg=dict(per_batch=self.per_batch,batches=self.batches,burn=self.burn_frames,frames=self.frames,
                 temperature=self.temperature,frequency=self.frequency,field_rms=N*self.field_td*1.e-21,
                 seed=self.seed,interval=duration/self.frames,branching=float(self.population=="branching"))
        out=_core.swarm_mc(cfg,xs.table(),[N],xs.u,cdf/cdf[-1])
        a=out["stats"]
        flags=xs.flags.copy()
        if a["extinctions"]:flags.append("partial_extinction" if a["surviving_batches"] else "extinction")
        if a["surviving_batches"]<2:flags.append("insufficient_batches")
        if a["ions"]<100 or a["attachments"]<100:flags.append("rare_event_statistics")
        if a["maximum_ev"]>.85*self.max_ev:flags.append("swarm_energy_grid")
        series=out["series"]|dict(energy_ev=xs.u,time_s=np.arange(1,self.frames+1)*cfg["interval"])
        if a["surviving_batches"]:
            if a["effective_founders"]<.1*self.per_batch:flags.append("swarm_genealogy")
            if abs(a["last_ev"]-a["first_ev"])>.025*a["mean_ev"]:flags.append("swarm_nonstationary")
            if reference:
                series["two_term_pdf"]=target
                a["pdf_l1"]=float(xs.du*np.sum(abs(series["pdf"]-target)))
        return dict(stats=a,series=series,warnings=flags,two_term=reference,settings=self.model_dump(mode="json"),
                    neutral_density=N,field_rms=cfg["field_rms"],measurement_s=duration,
                    excluded_s=self.burn_frames*cfg["interval"],periods=cycles,collision_data=self.chemistry_id,
                    ensemble=self.batches*self.per_batch,audit=xs.audit,
                    definition="Temporal swarm; equal sharing; isotropic; survival-conditional shapes and pooled population growth")
