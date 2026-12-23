"""Electron-impact and fixed-density TM studies for additional feed gases.

These data are not the Ar/N2 chamber's chemistry tables. An external
collision file is used only after byte and channel checks. No implicit
network access, automatic data registration or gas substitution.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import math
import os
from pathlib import Path
import re
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .chemistry import DIGEST, EV, KB, ME
from .collision_data import MASS_U, CollisionSet, builtin, parse
from .config import Strict
from .physics_db import PhysicsSelection, selected, resolve, provenance_report
from .ammonia import AmmoniaExposure


MASS = MASS_U | {"He":4.002602, "H2":2.01588, "H":1.00794, "NH3":17.03052}
PINS = {
    "He_LXCat.txt": "ab87e114459ee175d6c78a2483b03294fae348dfd0d70af9df666f0f79a6686c",
    "H2_LXCat.txt": "97ea512e673d68a21a8a523d817e56c46a0552df9f6986693b1fcc6079cd1b02",
    "H2_rot_LXCat.txt": "ca56d774ccc54cc4bb60c75cff0758726b0040aa933c4f6d57e9187186014fec",
    "NH3_LXCat.txt": "b03cb349bf1cdcba4983687967bb8c24bfb8090a9f1ae30040bbdeaddcc497b6",
    "NH3_rot_LXCat.txt": "1637adcad716b6c87db13eb64c1b88dc90e861e12dbfe6c3993108083e37a80f",
}
Gas = Literal["He","Ar","N2","O2","H2","NH3"]
LOKI_REVISION = "789b2fbfdde25cfcb950b111b03b61159b5c6ce4"
DATABASES = {"He":"IST-Lisbon", "H2":"Alves (test table)", "NH3":"IST-Lisbon"}
PROVENANCE = {gas:f"https://github.com/LoKI-Suite/LoKI-GM/tree/{LOKI_REVISION}/Code/Input/{folder}"
              for gas,folder in (("He","Helium"),("H2","Hydrogen"),("NH3","Ammonia"))}
REFERENCE = "https://doi.org/10.5281/zenodo.8192503"


def data_directory():
    """Server-side location only. Clients cannot supply filesystem paths."""
    return Path(os.environ.get("EFEM_MIXTURE_DIR", Path(__file__).resolve().parents[1]/".cache"/"phase8"))


def composition(name):
    label = name.split("_",1)[0]
    result = {}
    for element,count in re.findall(r"(He|Ar|H|N|O)([0-9]*)",label):
        result[element] = result.get(element,0)+int(count or 1)
    if not result:
        raise ValueError("Missing composition for "+name)
    return result


def species(name):
    nuclei = composition(name)
    masses = {"N":14.0067, "Ar":39.948, "H":1.00794, "O":15.9994, "He":4.002602}
    return dict(composition=nuclei, mass_amu=sum(masses[k]*n for k,n in nuclei.items()),
                charge=1 if name.endswith("_plus") else -1 if name.endswith("_minus") else 0)


def _check_products(block):
    if not block.products:
        return
    from collections import Counter
    total = Counter()
    charge = 0
    for product in block.products:
        item = species(product)
        total.update(item["composition"])
        charge += item["charge"]
    if total!=Counter(composition(block.target)) or charge!=block.multiplicity-1:
        raise ValueError("Unbalanced collision "+block.label)


def _read(directory, filename):
    if directory is None:
        raise ValueError(f"Supply the pinned LXCat file {filename} in data_dir")
    path = Path(directory)/filename
    if not path.is_file() or path.stat().st_size>2_000_000:
        raise ValueError(f"Missing or oversized collision file: {filename}")
    data = path.read_bytes()
    if sha256(data).hexdigest()!=PINS[filename]:
        raise ValueError(f"Unrecognized {filename}; channel assignments require the documented file version")
    return data.decode("utf-8-sig")


def _rotations(directory, gas, first):
    yield from rotation_blocks(_read(directory,gas+"_rot_LXCat.txt"),gas,first)


def rotation_blocks(text,gas,first):
    if gas=="H2":
        # The source gives J->J+2 and the threshold in each PARAM. line.
        def header(m):
            return "EXCITATION\nH2 -> H2(rot)\n"+m[1]+"\n"
        text = re.sub(r"(?m)^ROTATIONAL\r?\nSPECIES:[^\n]*\nPROCESS:[^\n]*\nPARAM\.:\s+E = ([0-9.]+)[^\n]*\n",
                      header,text)
        gaps = (.044,.073,.10,.12)
        energies = {0:0.,1:0.}
    else:
        text = re.sub(r"(?m)^NH3\{[^}]+\}", "NH3", text)
        gaps = (.0025,.0074,.0148,.0246,.0369)
    rows = parse(text,[gas])
    if len(rows)!=len(gaps):
        raise ValueError("Rotational block count mismatch")
    for i,(block,gap) in enumerate(zip(rows,gaps)):
        if block.threshold != gap:
            raise ValueError("Rotational threshold mismatch")
        if gas=="H2":
            # Boltzmann distributions within each spin manifold. The
            # normal-hydrogen 1:3 fractions are applied exactly once.
            a,b = i,i+2
            energies[b] = energies[a]+gap
            group = (gas,"ortho" if i%2 else "para")
            levels = tuple(((*group,j),energies[j],2*j+1.) for j in (a,b))
            strength = (.75 if i%2 else .25)*block.sigma
        else:
            a,b = 0,i+1
            levels = (((gas,"rotation",0),0.,1.),((gas,"rotation",b),gap,b+.5))
            strength = block.sigma
        strength.setflags(write=False)
        yield replace(block,index=first+i,kind="ROTATION",process="rotation",levels=levels,sigma=strength,
                      label=f"{gas}(J={a} -> {b})")


def parse_external(raw, gas):
    if gas=="NH3":
        # This version marks both ionization and attachment as DISSOCIATIVE.
        # Recover the electron yield from the product side of the pinned file.
        def reaction(m):
            # The parity sign in NH{X^3S^-} is not an anion charge.
            kind = "ATTACHMENT" if re.search(r"(NH2|H)\^-\{", m[1]) else "IONIZATION"
            return kind+"\n"+m[1]+"\n"+m[2]+"\nEth="+m[2].strip()+" eV\n"
        raw = re.sub(r"(?m)^DISSOCIATIVE\r?\n([^\n]+)\n([^\n]+)\n",reaction,raw)
        raw = re.sub(r"(?m)^NH3\{X\}", "NH3", raw)
    return parse(raw,[gas])


def _external(directory, gas):
    blocks = parse_external(_read(directory,gas+"_LXCat.txt"),gas)
    expected = {"He":44,"H2":22,"NH3":21}
    if len(blocks)!=expected[gas]:
        raise ValueError(f"Unexpected {gas} block count")
    for i,b in enumerate(blocks):
        products = ()
        if b.kind=="ELASTIC":
            name = "elastic"
        elif b.kind=="IONIZATION":
            name = "ionization"
            if gas=="NH3":
                products = {11:("NH3_plus",),12:("NH_plus","H2"),13:("H","H2","N_plus"),
                            14:("H_plus","NH2"),15:("H2_plus","NH"),20:("H","NH2_plus")}[i]
            elif gas=="H2":
                products = ("H2_plus",) if i==20 else ("H","H_plus")
            else:
                products = ("He_plus",)
        elif b.kind=="ATTACHMENT" and gas=="NH3":
            name = "dissociative_attachment"
            products = {0:("H","NH2_minus"),16:("NH2","H_minus")}[i]
        elif b.kind=="EXCITATION":
            name = "electronic"
            if gas=="He" and i in (1,2):
                name = "metastable"
                products = ("He_2S3" if i==1 else "He_2S1",)
            elif gas=="He" and i==4:
                name,products = "resonance",("He_2P1",)
            elif (gas=="H2" and i<=3) or (gas=="NH3" and i in (1,2,18,19)):
                name = "vibration"
            elif gas=="H2" and (i==4 or 15<=i<=19):
                name,products = "dissociation",("H","H")
        else:
            raise ValueError(f"No physical class for {gas}/{i}")
        yield replace(b,process=name,products=products)
    if gas in ("NH3","H2"):
        yield from _rotations(directory,gas,len(blocks))


class ElectronMixture(Strict):
    """Two-term homogeneous electron transport with optional local data."""
    physics: PhysicsSelection | None = Field(default=None,exclude_if=lambda x:x is None)
    gas: dict[Gas,float] = Field(min_length=1)
    pressure: float = Field(default=30., gt=0., le=1e6)
    temperature: float = Field(default=400., ge=100., le=5000.)
    frequency: float = Field(default=915.e6, ge=0., le=1.e11)
    bins: int = Field(default=3200, ge=600, le=12000)
    max_ev: float = Field(default=120., ge=40., le=500.)
    energy_grid: Literal["uniform","refined"] = Field(default="uniform",
        description="Concentrate one sixth of the total bins below 0.5 eV and another sixth up to 6 eV")
    effective_policy: Literal["reject","raise_total"] = Field(default="reject",
        description="Explicit sensitivity option for negative elastic remainders in EFFECTIVE data")

    @model_validator(mode="after")
    def composition(self):
        if min(self.gas.values())<0. or abs(math.fsum(self.gas.values())-1.)>1.e-9:
            raise ValueError("Expected nonnegative feed fractions summing to one")
        return self

    @property
    def density(self):
        return self.pressure/(KB*self.temperature)

    def prepare(self, data_dir=None):
        return PreparedMixture(self,data_directory() if data_dir is None else data_dir)

    def swarm(self, field_td, *, data_dir=None, distribution=False):
        return self.prepare(data_dir).swarm(field_td,distribution=distribution)


class PreparedMixture:
    def __init__(self, spec, directory):
        self.spec = spec.model_copy(deep=True)
        self.directory = directory
        self.sources = {}
        self.sums = {}
        policies={}
        blocks = []
        for gas,x in sorted(spec.gas.items()):
            if x==0.:
                continue
            if selected(spec.physics,gas):
                rows,sums,revision=resolve(spec.physics,gas,directory=directory)
                blocks.extend(rows)
                self.sums.update(sums)
                if not revision.readonly:policies[gas]=revision.effective_policy
                self.sources[gas]=dict(dataset=revision.key,sha256=revision.normalized_sha256)
            elif gas in PROVENANCE:
                blocks.extend(_external(directory,gas))
                self.sources[gas] = dict(source=PROVENANCE[gas],database=DATABASES[gas],
                    files={k:v for k,v in PINS.items() if k.startswith(gas+"_")})
                if gas=="H2":
                    from .hydrogen import JANEV, ground_attachment
                    blocks.append(ground_attachment())
                    self.sources[gas]["dissociative_attachment"]=JANEV+" eq. 124, table 27, v=0"
            else:
                blocks.extend(builtin((gas,)))
                self.sources[gas] = dict(source=REFERENCE,sha256=DIGEST)
        self.blocks = tuple(blocks)
        for b in self.blocks:
            _check_products(b)
        rotational=("H2","NH3","N2","O2") if spec.energy_grid=="refined" else ("H2","NH3")
        self.kernel = CollisionSet(spec.gas,temperature=spec.temperature,bins=spec.bins,
            max_ev=spec.max_ev,frequency=spec.frequency,density=spec.density,
            masses=MASS,blocks=self.blocks,reversible=True,energy_grid=spec.energy_grid,
            effective_policy=spec.effective_policy,target_policies=policies,
            thermal_rotation=tuple(name for name in rotational if spec.gas.get(name,0.)>0))

    def swarm(self, field_td, *, distribution=False):
        if not math.isfinite(field_td) or field_td<=0.:
            raise ValueError("Positive reduced field in Td required")
        rec = self.kernel.direct(field_td,retain=distribution)
        if rec["status"]!="ok" or not rec.get("closure_valid"):
            raise ValueError("Inadmissible electron solution: "+str(rec["status"]))
        channels = {}
        for block in self.blocks:
            key = f"{block.target}/{block.index}"
            if key not in rec["rates"]:
                continue
            channels[key] = dict(kind=block.kind,process=block.process,threshold_ev=block.threshold,
                                 products=list(block.products),rate_m3_s=float(rec["rates"][key]))
        if distribution:
            rec["F"] = rec["F"].tolist()
            rec["energy_ev"] = self.kernel.u.tolist()
            rec["bin_width_ev"] = self.kernel.widths.tolist()
        return dict(schema="mixture-swarm-v1",input=self.spec.model_dump(),sources=self.sources,
                    audit=self.kernel.audit,
                    solution=rec,channels=channels,experimentally_validated=False,recommendation_eligible=False,
                    species={k:species(k) for k in sorted(set(self.spec.gas)|
                              {k for b in self.blocks for k in b.products})})

    def effective_load(self, field_td, ne):
        if self.spec.frequency<=0. or not math.isfinite(ne) or ne<=0.:
            raise ValueError("An AC load requires positive frequency and density")
        row = self.swarm(field_td)["solution"]
        return self._load(row,ne)

    def ammonia(self,field_td,ne,*,exposure=None):
        """Integrate a closed N/H reactor at the initial swarm temperature."""
        from .ammonia import run
        return run(self,field_td,ne,AmmoniaExposure.model_validate(exposure or {}))

    def _load(self, row, ne):
        sigma = complex(row["conductivity_per_electron_real"],row["conductivity_per_electron_imag"])
        omega = 2.*np.pi*self.spec.frequency
        z = EV**2/(ME*sigma)
        inertia = z.imag/omega
        if inertia<=0. or z.real<=0.:
            raise ValueError("No passive Drude load for this distribution")
        return dict(ne=ne/inertia, nu=z.real/inertia, Te=row["temperature"]/inertia,
                    physical_Te=row["temperature"], inertia=inertia, sigma_real=(ne*sigma).real,
                    sigma_imag=(ne*sigma).imag)

    def _carrier(self, project):
        from .project import Project
        from .spectra import frozen_model
        cfg = project.model
        p = cfg.parameters
        if p.mode not in ("swp","microwave") or p.sheath_domain!="fixed" or p.wave_response!="linear":
            raise ValueError("Use a fixed-geometry SWP or microwave project")
        if p.microwave_frequency!=self.spec.frequency:
            raise ValueError("Match the mixture and microwave frequency")
        case = Project(frozen_model(cfg,gas_heat=False,pressure=self.spec.pressure,
                                    gas_temperature=self.spec.temperature))
        mesh = case.mesh()
        return case,mesh

    @staticmethod
    def _field(case,mesh,load):
        keys = ("ne","nu","physical_Te","Te") if case.model.parameters.wave_pressure else ("ne","nu","physical_Te")
        fields = {k:np.full(len(mesh.kernel.gas_nodes),load[k]) for k in keys}
        return case._single(fields=fields,mesh_override=mesh)

    def microwave(self, project, *, field_td, ne):
        """TM propagation for specified ne and an externally chosen uniform E/N.

        The solved field is not substituted back into the electron distribution.
        """
        load = self.effective_load(field_td,ne)
        case,mesh = self._carrier(project)
        wave = self._field(case,mesh,load)
        return dict(schema="mixture-tm-v1",input=self.spec.model_dump(), sources=self.sources,
                    field_td=field_td, ne=ne, load=load, prescribed_load=True, mesh=wave.mesh.digest,
                    template=project.model.name, warnings=sorted(set(wave.warnings+self.kernel.flags)),audit=self.kernel.audit,
                    power={k:wave.stats[k] for k in ("incident","absorbed","reflected","em_error")},
                    experimentally_validated=False,recommendation_eligible=False)

    def helium_balance(self, project, *, initial_ne=5.e16, initial_td=500., penning_m3_s=6.8e-17,
                       momentum_m2=1.e-18, max_evaluations=80):
        """Couple uniform He/N2 inventories to the 2D TM power integral.

        Single thermal bath, no bias, no atomic nitrogen chemistry or ion
        acceleration through the sheath. This is a global particle/power
        model. The carrier field is spatial, the gas populations are not.
        """
        from scipy.optimize import least_squares
        if self.spec.gas.get("He",0.)<=0. or set(self.spec.gas)-{"He","N2"}:
            raise ValueError("The global inventory model is for He or He/N2 only")
        if project.model.parameters.bias_mode!="off":
            raise ValueError("Disable the substrate bias for global helium balance")
        if (not 0.<=penning_m3_s<=1.e-10 or not 0.<momentum_m2<=1.e-15
                or not isinstance(max_evaluations,int) or not 1<=max_evaluations<=500
                or not 1.e11<=initial_ne<=min(1.e20,.01*self.spec.density) or not .1<=initial_td<=1.e5):
            raise ValueError("Invalid helium balance settings")
        case,mesh = self._carrier(project)
        if case.model.parameters.microwave_power<=0. or self.spec.frequency<=0.:
            raise ValueError("A microwave drive is required")
        geometry = case.model.geometry
        volume = float(sum(mesh.kernel.volumes))
        evaluations = 0
        @lru_cache(maxsize=32)
        def distribution(td):
            return self.swarm(td)["solution"]
        def evaluate(x):
            nonlocal evaluations
            ne,td = np.exp(x)
            s = distribution(td)
            chemistry = _helium(self.spec,s,ne,geometry.radius,geometry.gap,penning_m3_s,momentum_m2,self.sums)
            field = self._field(case,mesh,self._load(s,ne))
            evaluations += 1
            demand = chemistry["loss_W_m3"]*volume
            supplied = float(field.stats["absorbed"])
            ratio = chemistry["positive_ions_m3"]/ne
            if min(demand,supplied)<=0.:
                raise ValueError("No positive absorbed-power branch")
            residual = np.log([max(float(ratio),1.e-80),demand/supplied])
            return residual,chemistry,field,s,demand

        # The loss balance can have multiple branches. Report the seed and
        # withhold a result on stationary least-squares residuals above goal.
        solution = least_squares(lambda x:evaluate(x)[0], np.log([initial_ne,initial_td]),
            bounds=(np.log([1.e11,.1]),np.log([min(1.e20,.01*self.spec.density),1.e5])),
            xtol=1.e-8,ftol=1.e-9,gtol=1.e-8,max_nfev=max_evaluations)
        residual, chemistry, field, s, demand = evaluate(solution.x)
        ne,td = np.exp(solution.x)
        converged = bool(solution.success and abs(residual).max()<1.e-4 and abs(chemistry["particle_error"])<1.e-8
                         and chemistry["bulk_loss_W_m3"]>=0.
                         and abs(field.stats["em_error"])<.005 and abs(s["energy_error"])<1.e-6)
        return dict(schema="helium-global-v1",input=self.spec.model_dump(),sources=self.sources,audit=self.kernel.audit,
            initial_ne=initial_ne,initial_td=initial_td,penning_m3_s=penning_m3_s,momentum_m2=momentum_m2,
            template=project.model.name,mesh=mesh.digest,volume_m3=volume,evaluations=evaluations,
            ne_m3=float(ne),Te_eV=s["temperature"],equivalent_field_td=float(td),
            charge_error=float(np.expm1(residual[0])),power_error=float(np.expm1(residual[1])),
            electron_energy_error=s["energy_error"],demand_W=demand,chemistry=chemistry,
            carrier={k:field.stats[k] for k in ("incident","absorbed","reflected","em_error")},
            converged=converged,warnings=sorted(set(s["flags"]+field.warnings+["uniform_bath","wall_loss_proxy"])),
            experimentally_validated=False,recommendation_eligible=False)


def _helium(spec,s,ne,radius,gap,kp,sigma,sums=None):
    """Steady volume balances. Kinetic constants and limits in docs/mixtures.md."""
    n,tg,te = spec.density,spec.temperature,s["temperature"]
    he,n2 = n*spec.gas["He"],n*spec.gas.get("N2",0.)
    mfp = 1./(n*sigma)
    def wall(mass, ion):
        m = mass*1.66053906660e-27
        speed = math.sqrt(8*KB*tg/(math.pi*m))
        diffusion = KB*tg*mfp/(m*speed)
        if ion:
            diffusion *= 1.+EV*te/(KB*tg)
            h = .86/math.sqrt(3.+gap/(2.*mfp))/gap+.8/math.sqrt(4.+radius/mfp)/radius
            ballistic = 2*math.sqrt(EV*te/m)*h
        else:
            ballistic = .5*speed*(1./gap+1./radius)
        return 1./(1./ballistic+1./(diffusion*((2.405/radius)**2+(math.pi/gap)**2)))
    he_wall = wall(MASS["He"],True)
    dimer_wall = wall(2*MASS["He"],True)
    n_wall = wall(MASS["N2"],True)
    excited_wall = wall(MASS["He"],False)
    rates = s["rates"].copy()
    for dest,extra in (sums or {}).items():
        rates[dest]+=sum(rates[k] for k in extra)
    if not {"He/43","He/1","He/2","He/4"}<=rates.keys():
        raise ValueError("Missing mandatory helium balance bindings")
    # The two spin systems remain separate. Only triplets enter the
    # measured Penning channel; stepwise rates and resonance trapping
    # are uncalibrated in this reduced model.
    primary = he*ne*rates["He/43"]
    n_direct = n2*ne*rates.get("N2/1",0.)
    constants=dict(association=1.1e-43,quench=2.9e-15,pool_dimer=1.5e-15,penning_mol=kp)
    for change in spec.physics.reaction_overrides if spec.physics else ():
        name=change.reaction_id
        if name not in constants or change.op=="add" or any(x is not None for x in
                (change.reactants,change.products,change.temperature,change.exponent,change.activation_ev,change.reference)):
            raise ValueError("Unsupported helium balance reaction "+name)
        constants[name]=change.prefactor if change.op=="replace" else constants[name]*(change.scale or 0.)
    kp=constants["penning_mol"]
    association = constants["association"]*he**2
    he_plus = primary/(he_wall+association)
    dr = 8.9e-15*(KB*tg/(EV*te))**1.5*ne
    transfer = 1.1e-15*n2
    loss = dimer_wall+dr+transfer
    metastable_source = he*ne*rates["He/1"]
    dimer_exc = 2.e-46*he**2
    quench = constants["quench"]*ne
    pool = constants["pool_dimer"]
    # Eliminate He2+ before solving the positive quadratic root.
    a = pool*(2.-dr/loss)
    b = kp*n2+excited_wall+dimer_exc+quench
    c = metastable_source+dr*association*he_plus/loss
    triplet = 2*c/(b+math.sqrt(b*b+4*a*c))
    he2_plus = (association*he_plus+pool*triplet**2)/loss
    excimer = dimer_exc*triplet/(1.e4+wall(2*MASS["He"],False)+3.e-17*n2)
    penning = n2*(kp*triplet+3.e-17*excimer)
    n_dr = 4.8e-13*math.sqrt(KB*tg/(EV*te))*ne
    n2_plus = (n_direct+penning+he2_plus*transfer)/(n_wall+n_dr)
    wall_loss = he_plus*he_wall+he2_plus*dimer_wall+n2_plus*n_wall
    recombination = n2_plus*n_dr+he2_plus*dr
    birth = primary+n_direct+penning+pool*triplet**2
    # The homogeneous swarm spends part of the supplied power on dilution
    # by new electrons. Replace that part by the actual escape / DR terms.
    bulk = ne*(s["conductivity_per_electron_real"]*(s["field_td"]*n*1.e-21)**2
               -1.5*te*EV*n*s["net_N"])
    saturation = ne*math.sqrt(te*EV/(2*math.pi*ME))*(2./radius+2./gap)
    floating = math.log(max(1.,saturation/max(float(wall_loss),1.e-100)))
    removed = EV*te*((2.+floating)*wall_loss+1.5*recombination)
    return dict(He_plus=he_plus,He2_plus=he2_plus,N2_plus=n2_plus,He_triplet=triplet,He2_star=excimer,
                He_singlet_source_m3_s=ne*he*rates["He/2"],He_resonance_source_m3_s=ne*he*rates["He/4"],
                positive_ions_m3=he_plus+he2_plus+n2_plus,wall_ions_m3_s=wall_loss,dr_m3_s=recombination,
                ion_production_m3_s=birth,penning_m3_s=penning,penning_fraction=penning/max(birth,1.e-100),
                particle_error=(birth-wall_loss-recombination)/max(birth,1.e-100),
                bulk_loss_W_m3=bulk,boundary_and_dr_W_m3=removed,loss_W_m3=bulk+removed)


class MixtureStudy(ElectronMixture):
    mode: Literal["swarm","microwave","helium_balance","ammonia"] = "swarm"
    exposure: AmmoniaExposure | None = None
    field_td: float = Field(default=500.,gt=0.,le=1.e5)
    ne: float = Field(default=5.e16,ge=1.e11,le=1.e20)
    penning_m3_s: float = Field(default=6.8e-17,ge=0.,le=1.e-10)
    momentum_m2: float = Field(default=1.e-18,gt=0.,le=1.e-15)
    max_evaluations: int = Field(default=20,ge=2,le=500)

    @model_validator(mode="after")
    def reactor_options(self):
        if self.mode!="ammonia" and self.exposure is not None:
            raise ValueError("Exposure settings apply only to ammonia mode")
        if self.mode=="ammonia" and (set(self.gas)-{"Ar","N2","H2","NH3"} or
            not (self.gas.get("NH3") or self.gas.get("H2") and self.gas.get("N2"))):
            raise ValueError("Use NH3 or N2/H2 with optional argon")
        return self

    def run(self, project=None, *, data_dir=None):
        if self.physics and self.physics.reaction_overrides and self.mode not in ("ammonia","helium_balance"):
            raise ValueError("Reaction overrides require ammonia or helium balance kinetics")
        result=self._run(project,data_dir)
        result["physics_provenance"]=provenance_report(self)
        return result

    def _run(self,project,data_dir):
        params = {k:getattr(self,k) for k in ElectronMixture.model_fields}
        mix = ElectronMixture(**params).prepare(data_dir if data_dir is not None else data_directory())
        if self.mode=="swarm":
            return mix.swarm(self.field_td)
        if self.mode=="ammonia":
            return mix.ammonia(self.field_td,self.ne,exposure=self.exposure)
        if project is None:
            raise ValueError("Choose a TM geometry")
        if self.mode=="microwave":
            return mix.microwave(project,field_td=self.field_td,ne=self.ne)
        return mix.helium_balance(project,initial_td=self.field_td,initial_ne=self.ne,
            penning_m3_s=self.penning_m3_s,momentum_m2=self.momentum_m2,max_evaluations=self.max_evaluations)
