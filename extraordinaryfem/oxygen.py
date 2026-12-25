"""Ar/O2 chemistry, transport data and half-slab reference problems.
All concentrations are in particles/m3, fluxes in particles/m2/s, energies in eV.
No unassigned electronic excitation creates a chemical product.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import numpy as np

from . import _core
from .chem_model import AMU, Chemistry, Reaction, Species
from .chemistry import KB, EV
from .collision_data import builtin, DIGEST
from .local_rates import RateState, AdaptiveMomentCache

IAA="https://doi.org/10.5281/zenodo.8192503"
PLANAR="https://cden.ucsd.edu/internal/Publications/Archive/SFR/Plasma/PlanarIndOxyDisch.pdf#page=5"
GREVE="https://pdml.stanford.edu/sites/g/files/sbiybj24596/files/media/file/greve_phd_thesis.pdf#page=106"
TRANSFER="https://doi.org/10.26464/epp2024064"
WALL="https://doc.comsol.com/6.4/doc/com.comsol.help.models.plasma.icp_argon_oxygen/icp_argon_oxygen.html"
GASES=("Ar","O","O2")
CHARGED=("e","Ar_plus","O2_plus","O_plus","O_minus")
EXCLUDED=("O_minus + O2_a -> O3 + e (no O3 inventory)",
          "O2_minus formation (no molecular negative ion)",
          "electron detachment and attachment to metastables (no matched differential input)",
          "unresolved electronic dissociation branches")
# No temperature interval inferred from a single tabulated value.
HEAVY_RANGE="Published interval unspecified; this reference uses Tg=300 K only"
XS_RANGE="Energy-resolved, no Te fit; use within tabulated energy support"


SR_SOURCE="https://doi.org/10.3389/fphy.2022.1006994"
# Product channels follow the 6.12/8.4 eV model assignments. The IAA
# excitation blocks have no product yields. One dissociation per event
# is an explicit sensitivity bound, not a measured branching fraction.
SR_PRODUCTS={"O2/44":{"e":1,"O":2},"O2/45":{"e":1,"O":1,"O_D":1}}


def collision_manifest(practical=True,sr="off"):
    chemistry={"Ar/31":{"e":2,"Ar_plus":1},"O2/1":{"e":2,"O2_plus":1},
               "O/17":{"e":2,"O_plus":1},"O2/52":{"O_minus":1,"O":1},
               "O2/43":{"e":1,"O":2}}
    if practical:
        chemistry.update({"Ar/8":{"e":1,"Ar_meta":1},"Ar/9":{"e":1,"Ar_meta":1},
                          "O/4":{"e":1,"O_D":1},"O2/48":{"e":1,"O2_a":1}})
    if sr!="off":
        if not practical or sr not in SR_PRODUCTS:raise ValueError("Invalid SR sensitivity")
        chemistry[sr]=SR_PRODUCTS[sr]
    records=[]
    for b in builtin(GASES):
        key=f"{b.target}/{b.index}"
        final=chemistry.get(key)
        records.append(dict(collision_id=key,initial_target=b.target,electron_multiplicity=b.multiplicity,
            process=b.process,label=b.label,final_products=final,branching_fraction=1. if final else None,
            energy_threshold=b.threshold,energy_partition=("electron kinetic removal" if b.multiplicity==0
                else "elastic recoil" if b.kind in ("ELASTIC","EFFECTIVE") else "inelastic loss"),
            source=IAA,source_sha256=DIGEST,original_units="eV, m2",applicability=XS_RANGE,
            chemical_source=final is not None))
    return records


def mechanism(practical=True,gamma_O=.2,secondary=0.,sr="off"):
    """11 species, or 8 in the reduced version. O3 and O2- are excluded.
    Secondary events and neutralization have separate integer columns.
    """
    if not 0<=gamma_O<=1 or not 0<=secondary<=1:raise ValueError("Invalid surface probability")
    ar,o,o2={"Ar":1},{"O":1},{"O":2}
    species=[Species(id="e",charge=-1)]
    for name,atom,z in (("Ar_plus",ar,1),("O2_plus",o2,1),("O_plus",o,1),("O_minus",o,-1),
                        ("Ar",ar,0),("O2",o2,0),("O",o,0)):
        species.append(Species(id=name,composition=atom,charge=z))
    if practical:
        for name,a in (("O2_a",o2),("Ar_meta",ar),("O_D",o)):
            species.append(Species(id=name,composition=a))
    events=[]
    for r in collision_manifest(practical,sr):
        if not r["chemical_source"]:continue
        cid=r["collision_id"]
        events.append(Reaction(id="impact_"+cid.replace("/","_"),reactants={"e":1,r["initial_target"]:1},
            products=r["final_products"],temperature="electron",prefactor=1.,moment="k/"+cid,
            source=IAA+" "+cid+(" unit-yield sensitivity "+SR_SOURCE if cid==sr else ""),original_units="cross section m2, energy eV; moment m3/s",applicability=XS_RANGE))

    def heavy(name,lhs,rhs,k,source,original,exponent=0.,**kw):
        events.append(Reaction(id=name,reactants=lhs,products=rhs,prefactor=k,exponent=exponent,
            source=source,original_units=original,applicability=HEAVY_RANGE,**kw))
    heavy("mutual_molecular",{"O_minus":1,"O2_plus":1},{"O":1,"O2":1},1.5e-13,PLANAR+" k5",
          "1.5e-13 (300/Tg)^0.5 m3/s; molecular branch only",-.5)
    heavy("mutual_atomic",{"O_minus":1,"O_plus":1},{"O":2},2.5e-13,PLANAR+" k6",
          "2.5e-13 (300/Tg)^0.5 m3/s",-.5)
    heavy("associative",{"O_minus":1,"O":1},{"O2":1,"e":1},3.e-16,PLANAR+" k9",
          "3e-16 (300/Tg)^0.5 m3/s",-.5)
    heavy("mutual_argon",{"O_minus":1,"Ar_plus":1},{"O":1,"Ar":1},3.e-13,GREVE+" table 4.2 k30","3e-7 cm3/s")
    heavy("Ar_charge_exchange",{"Ar_plus":1,"O2":1},{"O2_plus":1,"Ar":1},4.9e-17,
          GREVE+" table 4.2 k33","4.9e-11 (300/Tg)^0.78 cm3/s",-.78)
    heavy("dissociative_recombination",{"e":1,"O2_plus":1},{"O":2},2.2e-14,GREVE+" table 4.2 k32",
          "2.2e-8 Te[eV]^(-0.5) cm3/s; Maxwellian fit",-.5,temperature="electron",reference=1.)
    for k,(a,b) in enumerate(((1.7e-17,300.),(8.54e-17,-3467.))):
        heavy(f"O_charge_exchange_{k}",{"O_plus":1,"O2":1},{"O2_plus":1,"O":1},
              a,TRANSFER+" table 2 k31",f"{a} exp({b}/Tg) m3/s",activation_ev=-b*KB/EV)
    if practical:
        heavy("quench_Ar",{"Ar_meta":1,"O2":1},{"Ar":1,"O":2},1.e-16,
              GREVE+" table 4.2 k34","1e-10 cm3/s")
    def surface(name,s,products,coefficient=1.,count=1,electrode=0):
        events.append(Reaction(id=name,reactants={s:count},orders={s:1},products=products,
                   prefactor=coefficient/count,incident=s,external_flux=True,location="surface",electrode=electrode,
                   source=WALL+" table 4; explicit boundary probabilities; conservative product accounting",
                   original_units="events per incident particle",applicability="300 K wall reference; yield is an input"))
    surface("O_recombination","O",{"O2":1},gamma_O,2)
    surface("capture","e",{},electrode=-1)
    for ion,neutral in zip(CHARGED[1:4],("Ar","O2","O")):
        surface("neutralize_"+ion,ion,{neutral:1},1-secondary,electrode=1)
        if secondary:surface("emit_"+ion,ion,{neutral:1,"e":1},secondary,electrode=2)
    surface("neutralize_negative","O_minus",{"O":1},electrode=-1)
    if practical:
        surface("quench_wall_Ar","Ar_meta",{"Ar":1})
        surface("quench_wall_a","O2_a",{"O2":1})
        surface("recombine_D","O_D",{"O2":1},gamma_O,2)
    return Chemistry(elements={"Ar":39.948,"O":15.9994},species=species,reactions=events)


def sheath_reference(*,Te=3.,Tminus=.15,ne=1.e16,mass=39.948*AMU,source=3.e20,
                     alpha=1.,electron_D=3.e4,step_debye=.1,sg=False,wall_drop=None):
    """Cold uniform source half-slab. The absorbing wall position is a result."""
    p=locals().copy()
    if wall_drop is None:p.pop("wall_drop")
    values=_core.sheath_reference(p)
    return {k:v[0] if len(v)==1 else np.asarray(v) for k,v in values.items()}


def matched_wall(n,mass,*,ne,negative,Te,Tminus,ratios=(),charge=None,reflection=0.,
                 emission=0.,drop=None,negative_mass=15.9994*AMU):
    p=dict(ne=ne,negative=negative,Te=Te,Tminus=Tminus,reflection=reflection,
           emission=emission,negative_mass=negative_mass)
    if drop is not None:p["drop"]=drop
    v=_core.matched_wall(mass,[1.]*len(n) if charge is None else charge,n,ratios,p)
    return {k:a[0] if k!="velocity" else np.asarray(a) for k,a in v.items()}


def classify(ne,positive,negative,converged,closure=True,threshold=1.e10):
    if not closure:return "closure_invalid"
    if not converged:return "not_converged"
    if max(ne,positive,negative)<threshold:return "extinct"
    if ne<threshold:return "ion_ion_afterglow" if min(positive,negative)>=threshold else "electron_depleted"
    return "sustained"


def cache_for(model,eta,bins=600):
    if not 0<=eta<=1:raise ValueError("Invalid attachment continuation")
    data=list(builtin(GASES))
    # Change the inclusive momentum total at the same quadrature points.
    # This preserves the elastic remainder through continuation.
    if eta!=1:
        u=(np.arange(bins)+.5)*120/bins
        a=next(b for b in data if b.target=="O2" and b.multiplicity==0)
        removal=np.interp(u,a.energy,a.sigma,left=0,right=0)
        for i,b in enumerate(data):
            if b is a:data[i]=replace(b,sigma=eta*b.sigma)
            if b.target=="O2" and b.kind=="EFFECTIVE":
                data[i]=replace(b,energy=u,sigma=np.interp(u,b.energy,b.sigma)-(1-eta)*removal)
    key=hashlib.sha256(f"{DIGEST}/{eta}".encode()).hexdigest()
    return AdaptiveMomentCache(GASES,np.geomspace(.5,500.,28),bins=bins,blocks=data,source_hash=key,
                               mechanism_hash=model.digest,recoil=True)

def boundary_flux(kind,law,*,density,temperature,mass,drop=0.,resolved=0.,reflection=0.):
    """Outward flux. 'drop' is supplied, in volts, by the boundary model.
    For an RF electrode provide successive phase samples; no assumption
    that each phase is floating. This function does not evolve a circuit.
    """
    if kind not in ("grounded","floating_conductor","dielectric","rf_electrode"):
        raise ValueError("Unknown electrical boundary")
    return _core.incident(kind,law,density,mass,temperature,drop,resolved,reflection)


class OxygenSlab:
    """Planar, one-sided slab with a clamped heavy-gas reservoir.

    x is the mole fraction of oxygen-bearing particles in the reservoir.
    atom is the atomic fraction of that group, not a dissociation degree.
    Uniform electron heating is specified as W per m² of end wall.
    Ion mobilities are explicit sensitivity inputs (m²/V/s per unit z).
    No fitted collision cross sections or hidden gas transport equations.
    """
    def __init__(self,x=.5,atom=.10,*,pressure=2.66,Te_window=(2.028,5.772),eta=1.,
                 practical=True,bins=600,secondary=0.,gamma_O=.2,reflection=0.):
        if not (0<=x<=1 and 0<=atom<=1 and pressure>0 and 0<=reflection<=1):
            raise ValueError("Invalid composition, pressure or reflection")
        self.x,self.atom,self.eta=x,atom,eta
        self.secondary=secondary
        self.reflection=reflection
        self.network=mechanism(practical,gamma_O,secondary).compile()
        self.gas=(1-x,x*atom,x*(1-atom))
        self.N=pressure/(KB*300.)
        self.cache=cache_for(self.network,eta,bins)
        lo,hi=Te_window
        self.state=RateState(self.gas,300.,self.N,0.,(lo+hi)/2)
        self.view=self.cache.prepare([self.state],halo=(hi-lo)/(hi+lo),fixed_coordinates=True)

    def solve(self,*,cells=32,power=400.,length=.03,Tminus=.05,mobility=(6.,6.,6.,6.),
              initial=None,ratios=(),inverse_dt=2.e6,tolerance=1.5e-9,limit=240,scale=1.e16,
              secondary_energy=0.):
        m=self.network
        if (not isinstance(cells,int) or not 4<=cells<=4096 or min(scale,power,length,Tminus)<=0
                or inverse_dt<0 or not 0<tolerance<1 or not 1<=limit<=2000):
            raise ValueError("Invalid slab settings")
        args=dict(cells=cells,length=length,scale=scale,density=self.N,Tg=300.,Tminus=Tminus,
                  power=power,inverse_dt=inverse_dt,tolerance=tolerance,limit=limit,eta=self.eta,
                  emission=self.secondary,reflection=self.reflection,secondary_energy=secondary_energy,
                  recomb_index=m.reactions.index("dissociative_recombination"))
        reservoir=dict(zip(GASES,[f*self.N for f in self.gas]))
        data=dict(density=m.vector(reservoir),ratios=ratios,mobility=mobility,point=self.state.point())
        y=np.zeros((cells,7))
        radius=(np.arange(cells)+.5)/cells
        y[:,6]=4.
        y[:,1]=1.-.75*radius**2
        y[:,0]=y[:,6]*np.log(y[:,1])
        y[:,5]=self.x*self.eta*.5*np.exp(y[:,0]/Tminus)
        for j,f in zip((2,4,3),self.gas):y[:,j]=f*(y[:,1]+y[:,5])
        if initial is not None:
            old=np.asarray(initial["state"]).reshape(cells,7)
            if not np.all(np.isfinite(old)) or np.any(old[:,1:]<0):raise ValueError("Invalid initial density")
            # Activate newly supplied species smoothly at a continuation step.
            y=.95*old+.05*y
            for j,f in zip((2,4,3,5),(*self.gas,self.eta*self.gas[2])):
                if f==0:y[:,j]=0.
            y[:,1]=y[:,2]+y[:,3]+y[:,4]-y[:,5]
            if min(y[:,1])<=0:raise ValueError("Incompatible ion inventory in continuation")
        data["state"]=y.ravel()
        raw=_core.matched_1d(m.native,self.view.native,args,data)
        result={k:a[0] if len(a)==1 and k not in ("history","history_inverse_dt") else np.array(a)
                for k,a in raw.items()}
        result["converged"]=bool(result["converged"])
        result["inputs"]=args|dict(x=self.x,atom=self.atom,ion_mobility=list(mobility),ratios=list(ratios))
        result["species"]=m.names
        result["mechanism"]=m.digest
        result["model_key"]=self.cache.model_key
        result["status"]=classify(max(result["n0"]),max(result["n1"]+result["n2"]+result["n3"]),
                                  max(result["n4"]),result["converged"])
        # The supporting neutral reservoirs have explicit exchange rates.
        # Compute those rates from the volume and surface reaction ledgers,
        # then compare with the independently integrated charged wall flux.
        flux=dict(zip(CHARGED,result["wall_flux"]))
        flux["e"]+=self.secondary*sum(flux[k] for k in CHARGED[1:4])
        flux["O"]=reservoir["O"]*math.sqrt(KB*300./(2*math.pi*m.masses[7]))
        surface=m.context({},Tg=300.,Te=result["Te"][-1],incident=flux)
        wall=np.array(surface["source"])
        volume=result["integrated_source"]
        result["neutral_exchange"]=dict(zip(m.gas[5:],-(volume+wall)[5:]))
        result["electrode_charge_flux"]=surface["electrode"][0]
        result["wall_source"]=wall
        result["event_rates_m2_s"]=dict(zip(m.reactions,result["events"]+np.asarray(surface["rates"])))
        signed=np.asarray(m.plus,dtype=float)-np.asarray(m.minus,dtype=float)
        flux_by_event=np.array(list(result["event_rates_m2_s"].values()))
        result["event_source_error"]=float(np.max(abs(signed.T@flux_by_event-volume-wall))/
            max(1.,np.max(abs(volume)+abs(wall))))
        inventories=volume+wall
        inventories[5:]+=list(result["neutral_exchange"].values())
        result["element_error"]=max(abs(np.dot(a,inventories))/max(np.dot(a,abs(volume)+abs(wall)),1.)
                                    for a in m.A)
        result["electrode_error"]=abs(result["electrode_charge_flux"])/sum(abs(result["wall_flux"]))
        result["converged"]=bool(result["converged"] and result["element_error"]<1.e-8 and
                                  result["electrode_error"]<1.e-7 and self.eta==1.)
        result["stage_accepted"]=bool(raw["converged"][0] and result["element_error"]<1.e-8 and
                                       result["electrode_error"]<1.e-7)
        if result["stage_accepted"] and self.eta!=1.:result["status"]="continuation"
        if not result["stage_accepted"]:result["status"]="not_converged"
        return result


def continuation(path,**settings):
    """Ordered (oxygen fraction, attachment fraction) states, with no restarts
    from failed solutions. Only the final physical eta=1 can be certified.
    """
    if not path or path[-1][1]!=1:raise ValueError("Continuation must end at eta=1")
    stages=[]
    previous=None
    for x,eta in path:
        try:
            slab=OxygenSlab(x=x,eta=eta)
            r=slab.solve(initial=previous,**settings)
        except ValueError as exc:
            if any(key in str(exc) for key in ("closure_invalid","unreachable_energy","needs_refinement","branch_conflict")):
                return dict(status="closure_invalid",converged=False,error=str(exc),stages=stages)
            raise
        stages.append(dict(x=x,eta=eta,status=r["status"],residual=r["residual"],
                           steps=int(r["iterations"]),converged=r["converged"]))
        if not r["stage_accepted"]:break
        previous=r
    r["stages"]=stages
    return r

# Low-field polarization limit. mu_red is in u, polarizability in A^3,
# K0 in cm²/(V s) at 273.15 K and 1 atm. Not measured resonant CX data.
MOBILITY_SOURCES = dict(
    model="Langevin polarization limit, K0 = 13.88/sqrt(alpha * mu_red)",
    units="cm^2/(V s), Angstrom^3, u",
    formula="https://doi.org/10.1088/1748-0221/19/06/P06005",
    polarizability="https://cccbdb.nist.gov/pollistx.asp",
    blanc="https://indico.cern.ch/event/323839/contributions/751950/attachments/627120/862951/ACortez_-_RD51_Collaboration_Meeting_CERN_-_Mini-Week_2014.pdf#page=9",
    applicability="Low-field estimate only. No resonant charge exchange or high-field correction.",
    neutrals=GASES,ions=CHARGED[1:],alpha=(1.664,.802,1.562))


def reduced_mobility():
    masses=np.array([39.948,15.9994,31.9988])
    m=masses[[0,2,1,1],None]
    return 13.88/np.sqrt(np.asarray(MOBILITY_SOURCES["alpha"])*m*masses/(m+masses))



def __getattr__(name):
    """Load the shared verification API only for callers using its old import path."""
    if name in {"OxygenCache", "_chemistry", "certify", "certification", "STRICT_LIMITS",
                "CACHE_LIMITS", "WITNESS_LIMITS", "RATE_FLOOR", "MAJOR_SHARE",
                "aggregate_losses", "witness_errors"}:
        from . import general_plasma
        return getattr(general_plasma, "GeneralPlasmaCache" if name == "OxygenCache" else name)
    raise AttributeError(name)
