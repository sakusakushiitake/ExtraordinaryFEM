"""Ar/O2 half-slab with reservoirs and the axisymmetric GeneralPlasma driver.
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



# Product and validation share these limits. Signed balances use magnitudes.
STRICT_LIMITS=dict(element_error=1.e-5,element_local_error=1.e-5,charge_error=1.e-6,
    current_error=1.e-6,poisson_error=1.e-6,species_error=1.e-5,electron_residual=1.e-5,
    neutral_residual=1.e-5,gas_energy_error=1.e-5,energy_local_residual=2.e-6,
    em_error=1.e-6,combined_energy_error=1.e-3,eedf_norm_error=1.e-10)
WITNESS_LIMITS=dict(mobility=.01,diffusion=.01,conductivity=.01,major=.02,loss=.02,growth=.01,trace=.05)
CACHE_LIMITS={"witness_"+k+"_error":v for k,v in WITNESS_LIMITS.items()}
CACHE_LIMITS.update(moment_reconstruction_error=.01,c2_peak_bytes=320*2**20)
DENSITIES=("ne",*CHARGED[1:],"Ar","O","O2","Ar_meta","O_D","O2_a","ion_z2_density")
RATE_FLOOR=1.e-21  # m3/s; below one collision/s at 1e21 m^-3
MAJOR_SHARE=.01   # relative to all target-weighted chemical events


def certification(stats,nodes,gas_heat,*,densities=DENSITIES):
    """Strict bounds, inclusive accuracy limits and exact switches."""
    def valid(k):
        return isinstance(stats.get(k),(float,int,np.number)) and math.isfinite(stats[k])
    checks={k:bool(valid(k) and abs(stats[k])<limit) for k,limit in STRICT_LIMITS.items()
            if gas_heat or k!="gas_energy_error"}
    for k,limit in dict(CACHE_LIMITS,worst_power_error=.01).items():
        checks[k]=bool(valid(k) and abs(stats[k])<=limit)
    for k,value in dict(eta=1.,inductive_fraction=1.,pseudo_inverse_dt=0.).items():
        checks[k]=bool(valid(k) and stats[k]==value)
    checks["witness_checks"]=bool(valid("witness_checks") and stats["witness_checks"]>0
                                  and stats["witness_checks"]==stats.get("witness_regions"))
    for key in densities:
        k=key.replace("Ar","He") if "He" in nodes else key
        a=np.asarray(nodes.get(k,[]))
        checks[k]=bool(a.size and a.shape==np.shape(nodes.get("ne")) and np.isfinite(a).all() and (a>=0).all())
    return checks


def certify(result):
    s=result.stats
    gas=result.model.parameters.gas
    densities=DENSITIES
    if "N2" in gas and "He" in gas:
        from .helium_nitrogen import DENSITIES as NITROGEN
        densities=(*NITROGEN,"ion_z2_density")
    if "H2" in gas:
        from .hydrogen import names
        densities=(*names(result.model.parameters),"ion_z2_density")
    checks=certification(s,result.nodes,result.model.parameters.gas_heat,densities=densities)
    if result.model.parameters.mode=="swp":
        checks["tm_fraction"]=s.get("tm_fraction")==1.
        ids=result.mesh.kernel.gas_nodes
        for name in ("nu_ac","ac_inertia"):
            field=result.nodes.get(name)
            checks[name]=bool(field is not None and np.all(np.isfinite(field[ids])) and np.all(field[ids]>0.))
        if "He" in gas and "H2" not in gas:
            checks["helium_source"]=bool("He" in result.nodes and "Ar" not in result.nodes and
                                         0.<=s.get("penning_electron_source_fraction",-1.)<=1.+1.e-10)
        if "H2" in gas:
            checks["hydrogen_sources"]=all(0.<=s.get(k,-1.) for k in ("R_att_s","R_det_s","R_mutual_s"))
            if checks["hydrogen_sources"]:
                s["negative_balance_error"]=(s["R_att_s"]-s["R_det_s"]-s["R_mutual_s"]-s["negative_wall_s"])/max(1.,s["R_att_s"])
                checks["negative_balance_error"]=abs(s["negative_balance_error"])<1.e-5
    s.setdefault("solver_converged",s.get("converged",0.))
    failed=sorted(k for k,v in checks.items() if not v)
    warnings=[]
    if failed:
        for k in failed:s["post_finish_failed_"+k]=1.
        s["post_finish_check_failed"]=1.
        warnings.append("post_finish_check_failed")
        if any(not checks[k] for k in (*CACHE_LIMITS,"witness_checks","eedf_norm_error")):
            warnings.append("rate_cache_accuracy")
    result.warnings[:]=list(dict.fromkeys(result.warnings+warnings))
    result.metadata["oxygen_audit"]=dict(passed=not failed,checks=checks,failed=failed,
        residuals={k:float(s[k]) for k in checks if k in s and k.endswith(("_error","_residual"))},
        warnings=warnings)
    return checks


def initial_hash(mesh,p,start):
    digest=hashlib.sha256(mesh.digest.encode())
    noble="He" if "He" in p.gas else "Ar"
    if noble=="He":digest.update(b"He")
    if "ne" not in start:
        digest.update(repr((p.ne_initial,p.te_initial,p.gas.get("O2",p.gas.get("N2",p.gas.get("H2"))),p.gas_temperature,p.pressure)).encode())
    else:
        names=("ne",noble+"_plus",*CHARGED[2:],"potential","Te","Tg","O","O_D",noble+"_meta","O2_a","O2_equivalent")
        if "N2" in p.gas:
            names=("ne","He_plus","N2_plus","N_plus","He2_plus","potential","Te","Tg","N","N2_B","He_meta","N2_A","N2_equivalent")
        if "H2" in p.gas:
            from .hydrogen import names as hydro
            names=(*hydro(p)[:7],"potential","Te","Tg",*hydro(p)[9:],"H2_equivalent")
        for k in names:
            values=start[k]
            if k=="Tg" and not p.gas_heat:values=np.full_like(values,p.gas_temperature)
            digest.update(np.ascontiguousarray(values,dtype="<f8").tobytes())
    return digest.hexdigest()


def aggregate_losses(record,raw,targets=GASES):
    # Attachment is carried separately as the kinetic energy of the removed electron.
    for species in targets:
        record["loss/"+species]=math.fsum(v for k,v in raw["costs"].items()
            if k.startswith(species+"/") and k not in ("O2/52","H2/26"))


def witness_errors(used,ref,state,targets=GASES):
    """Yield (category, channel, normalized error, used, reference)."""
    fractions=dict(zip(targets,state.x))
    def compare(group,key,a,b,scale=None):
        if not np.isfinite([a,b]).all():raise ValueError("closure_invalid: nonfinite witness")
        return group,key,abs(a-b)/(max(abs(b),RATE_FLOOR) if scale is None else scale),a,b
    for k in ("mobility","diffusion"):
        yield compare(k,k+"_N",used[k+"_N"],ref[k+"_N"])
    def ac(r):return complex(r["mobility_ac_real_N"],r["mobility_ac_imag_N"])
    yield compare("conductivity","mobility_ac_N",ac(used),ac(ref))
    contributions={k:fractions[k.split("/")[1]]*ref[k] for k in used
                   if k.startswith("k/") and k.split("/")[1] in fractions}
    total=math.fsum(contributions.values())
    for k in used:
        if k.startswith("k/") and k.split("/")[1] not in fractions:
            yield compare("trace",k,used[k],ref[k])
            continue
        if k.startswith("k/") and not fractions[k.split("/")[1]]:continue
        if k.startswith("loss/") or k=="recoil_energy_N":
            yield compare("loss",k,used[k],ref[k])
        if k in contributions:
            group="major" if contributions[k]>=MAJOR_SHARE*total else "trace"
            yield compare(group,k,used[k],ref[k])
    ki,ka=ref["ionization_N"],ref["attachment_N"]
    for k in ("ionization_N","attachment_N"):
        yield compare("major",k,used[k],ref[k])
    # The charge equations use target-weighted individual interpolants.
    # Audit these independently of interpolation of the grouped coefficients.
    noble="k/He/43" if "He" in targets else "k/Ar/31"
    channels=(noble,"k/N2/1","k/N/11") if "N2" in targets else (noble,"k/O2/1","k/O/17")
    if "H2" in targets:
        channels=(noble,"k/H2/20","k/H2/21","k/H/5")
    iz=sum(fractions[k.split("/")[1]]*used[k] for k in channels)
    att=fractions["O2"]*used["k/O2/52"] if "O2" in targets else 0.
    if "H2" in targets:att=fractions["H2"]*used["k/H2/26"]
    yield compare("major","ionization_used",iz,ki)
    yield compare("major","attachment_used",att,ka)
    yield compare("growth","net_used",iz-att,ki-ka,ki+ka+RATE_FLOOR)
    yield compare("growth","net_N",used["ionization_N"]-used["attachment_N"],ki-ka,ki+ka+RATE_FLOOR)


class OxygenCache(AdaptiveMomentCache):
    """Hot, rising arc. Fixed pressure and frequency determine N and omega/N.
    Two unit intervals parameterize reactive fraction and X/(X+X2).
    Only reachable vertices of the Kuhn partition are built.
    """
    def __init__(self,p,network,physics=None,physics_digest=None):
        from .local_rates import _digest
        self.p=p
        fields=np.geomspace(12.,610.,125)
        kwargs={}
        self.hydrogen="H2" in p.gas
        self.sums={}
        if physics and (physics.datasets or physics.channel_overrides):
            from .mixtures import MASS
            from .physics_db import resolve,selected,_builtin_rows
            rows=[]
            hashes=[]
            self.target_policies={}
            start=7 if self.hydrogen else 5
            noble,molecule,atom=network.names[start:start+3]
            for gas in (noble,atom,molecule):
                if selected(physics,gas):
                    blocks,sums,revision=resolve(physics,gas,coupled=True)
                    self.sums.update(sums)
                    hashes.append(revision.normalized_sha256)
                    self.target_policies[gas]=revision.effective_policy
                elif gas=="H":
                    from .hydrogen import atom_blocks
                    blocks=atom_blocks(p.h2_energy_max_ev)
                else:blocks=_builtin_rows(gas)
                rows.extend(blocks)
            kwargs=dict(blocks=rows,source_hash=physics_digest or _digest([hashes,physics.model_dump()]),masses=MASS)
            if self.hydrogen:
                self.thermal_rotation=("H2",)
                kwargs.update(reversible=True,max_ev=p.h2_energy_max_ev)
        elif self.hydrogen:
            from . import hydrogen
            from .mixtures import MASS
            self.thermal_rotation=("H2",)
            kwargs=dict(blocks=hydrogen.collision_blocks(p),source_hash=_digest(hydrogen.sources(p)),
                        masses=MASS,reversible=True,max_ev=p.h2_energy_max_ev)
        elif "He" in p.gas:
            he=_helium_network(p)
            from .mixtures import MASS
            kwargs=dict(blocks=he.collision_blocks(),source_hash=_digest(he.SOURCES),masses=MASS)
        ground=7 if self.hydrogen else 5
        self.noble,self.molecule,self.atom=network.names[ground:ground+3]
        self.ions=network.names[1:ground]
        super().__init__((self.noble,self.atom,self.molecule),fields,bins=p.energy_cells if p.mode=="swp" else 600,coulomb=p.coulomb,recoil=True,
                         mechanism_hash=network.digest,**kwargs)
        self.keys=("field_td","mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N",
                   "recoil_energy_N","ionization_N","attachment_N","loss/"+self.noble,
                   "loss/"+self.molecule,"loss/"+self.atom,
                   "loss/O2/52" if self.molecule=="O2" else "loss/H2/26" if self.hydrogen else "attachment_energy_N",
                   *(k for k in self.keys if k.startswith("k/") and
                             "impact_"+k[2:].replace("/","_") in network.reactions))
        self.linear=[3,4]
        if self.hydrogen:
            from . import hydrogen
            self.keys+=hydrogen.TRACE_KEYS
            self.linear.extend(self.keys.index(k) for k in ("loss/v1","loss/v2"))
        self.model_key=_digest([self.model_key,p.pressure,p.microwave_frequency,self.keys])
        self.axes=[np.unique(np.r_[0,.001,.005,.01,.02,np.linspace(.05,1.,20)]),
                   np.linspace(0.,1.,17),[100.,200.,250.,300.,350.,425.,550.,750.,1000.,1500.,2500.,5000.]]
        if p.gas[self.molecule]<.05:
            self.axes[0]=np.unique(np.r_[self.axes[0],np.arange(.0025,.05,.0025)])
            self.axes[2]=np.unique(np.r_[self.axes[2],np.arange(300.,350.,20.)])
        if self.coulomb!="off":
            self.axes.extend([np.geomspace(1.e-12,.1,12)]*2)

    def state(self,point,te):
        x,d,t,*ions=point
        N=self.p.pressure/(KB*t)
        fractions={self.noble:1-x,self.atom:x*d,self.molecule:x*(1-d)}
        return RateState(tuple(fractions[k] for k in self.targets),t,N,2*math.pi*self.p.microwave_frequency/N,te,*ions)

    def _record(self,gas,td,opts,retain=False,*,sample=None):
        values,raw=super()._record(gas,td,opts,retain or self.hydrogen,sample=sample)
        for dest,extra in self.sums.items():
            for prefix,group in (("k/","rates"),("loss/","costs")):
                raw[group][dest]+=sum(raw[group].pop(k) for k in extra)
                values[prefix+dest]=raw[group][dest]
        if self.hydrogen:
            from .hydrogen import trace_moments
            values.update(trace_moments(gas,raw["F"],self.blocks,self.sums))
            if not retain:raw.pop("F",None)
        return values,raw

    def build(self,key,lo,hi,current):
        from .local_rates import _curve
        state=self.state(key[1],lo)
        gas=self._gas(state)
        opts=self._options(state)
        rows={}
        # Identify the high-field arc by its endpoint rather than an
        # integer counted from cold folds which can disappear in mixtures.
        # Expand the continuation range as omega/N increases at low
        # pressure. Never extrapolate beyond a valid forward solution.
        maximum=math.hypot(430.,2.35e15*state.omega_N)
        # N2-rich SWP after strong vibrational cooling can fall below the
        # historical oxygen-table endpoint. Follow the computed branch
        # to lower temperatures, stopping at any nonmonotonicity.
        minimum_temperature=.55
        if self.molecule in ("N2","H2"):
            maximum*=1.3
            minimum_temperature=max(.12,1.5*self.max_ev/self.n)
        if self.hydrogen:
            maximum*=self.max_ev/120.
        for td in np.geomspace(maximum,2.,max(185,int(34*math.log(maximum/2.)))):
            try:r,a=self._record(gas,td,opts)
            except ValueError as exc:
                # Locate the highest resolved starting point. The tail
                # test is never relaxed, including at the hot endpoint.
                if not rows and self.molecule in ("N2","H2") and "Insufficient energy cutoff" in str(exc):
                    continue
                # A failed cold Landau solve terminates the arc. Use only
                # the contiguous valid interval; never bridge the gap.
                if "closure_invalid" not in str(exc) or len(rows)<2 or min(rows)>lo:raise
                break
            t=a["temperature"]
            if rows and t>=min(rows):break
            aggregate_losses(r,a,self.targets)
            rows[t]=r
            if t<minimum_temperature:break
        if not rows:
            raise ValueError("closure_invalid: no energy-resolved operating point")
        if not min(rows)<=lo<=hi<=max(rows):
            raise ValueError(f"closure_invalid: hot branch {min(rows)}..{max(rows)} eV")
        # Topology is measured from the common high-field end: no
        # intervening fold may precede a temperature used on this arc.
        ordered=sorted(rows)
        sign=tuple(np.sign(rows[b]["field_td"]-rows[a]["field_td"]) for a,b in zip(ordered,ordered[1:]))
        if not sign or min(sign)!=1:raise ValueError("branch_conflict: non-increasing hot arc")
        return _curve(rows,self.keys),len(rows),((int(sign[-1]),),sum(a!=b for a,b in zip(sign,sign[1:])),min(rows),max(rows))

    def prepare_icp(self,query):
        if 1024*len(query)>self.budget["temporary"]:raise MemoryError("ICP vertex budget exceeded")
        requests={tuple(row[:-2]):tuple(row[-2:]) for row in query}
        self.active=self._publish(self.axes,requests)
        topology={self.topology[0,q][:2] for q in requests}
        if len(topology)!=1:
            self.stats["branch_conflicts"]+=1
            raise ValueError("branch_conflict: incompatible ICP vertices")
        for q,(lo,hi) in requests.items():
            self.check_branches([self.topology[0,q]],lo,hi)
        self.stats["temporary_peak_bytes"]=max(self.stats.get("temporary_peak_bytes",0),len(query)*1024)
        self.stats["request_peak_vertices"]=max(len(query),self.stats.get("request_peak_vertices",0))
        self.stats["interpolation_hits"]+=self.gas_nodes
        return self.active

    def refine_failed(self):
        # Only split occupied failing intervals. Old snapshots have expired
        # and knots of unmodified vertices remain valid.
        for dim,axis in enumerate(self.axes):
            cuts=set()
            for point in self.failed_points:
                j=np.searchsorted(axis,point[dim])
                if j and j<len(axis) and axis[j]!=point[dim]:
                    cuts.add(.5*(axis[j-1]+axis[j]))
            if cuts:self.axes[dim]=np.unique(np.r_[axis,sorted(cuts)])
        self.stats["rejected_steps"]+=1

    def finish_icp(self,raw,mesh):
        import time
        start=time.perf_counter()
        kernel=mesh.kernel
        ids=np.asarray(kernel.gas_nodes)
        V=np.asarray(kernel.volumes)
        fields=raw["nodes"]
        ne=fields["ne"][ids]
        weights=np.stack((V/V.sum(),V*ne/(V@ne)),axis=1)
        knots={}
        regions={}
        for i,node in enumerate(ids):
            ar,o2,o,tg,te=(float(fields[k][node]) for k in (self.noble,self.molecule,self.atom,"Tg","Te"))
            point=[(o2+o)/(ar+o2+o),o/(o2+o) if o2+o else 0.,tg]
            if self.coulomb!="off":
                N=self.p.pressure/(KB*tg)
                point.extend((ne[i]/N,sum(fields[k][node] for k in self.ions)/N))
            support=self.active.weights(point,te)
            region=(tuple(dict.fromkeys(tuple(q) for q,_,_ in support)),math.floor(8*math.log(te)))
            regions.setdefault(region,(node,point,te))
            for key,j,w in support:
                knots.setdefault((tuple(key),j),np.zeros(2))[:] += weights[i]*w
        self.stats["witness_regions"]=len(regions)
        self.stats["witness_checks"]=0
        peaks=dict.fromkeys(WITNESS_LIMITS,0.)
        self.worst={}
        self.failed_points=[]
        def _eval_oxygen_witness(item):
            node,point,te=item
            approx=self.active.evaluate(point,te,0,False)
            state=self.state(point,te)
            oracle=self._gas(state)
            options=self._options(state)
            td=approx["field_td"]
            derivative=self.active.evaluate(point,te,0,True)["field_td"]
            solves=0
            for _ in range(10):
                direct,a=self._record(oracle,td,options)
                solves+=1
                if abs(a["temperature"]-te)<1.e-7*te:break
                td+=derivative*(te-a["temperature"])
            else:raise ValueError("closure_invalid: ICP energy witness")
            aggregate_losses(direct,a,self.targets)
            return node,point,te,approx,state,direct,solves
        items=list(regions.values())
        w_workers=min(self.workers,len(items))
        if w_workers>1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=w_workers) as pool:
                evaluated=list(pool.map(_eval_oxygen_witness,items))
        else:
            evaluated=[_eval_oxygen_witness(it) for it in items]
        for node,point,te,approx,state,direct,solves in evaluated:
            self.stats["direct_solves"]+=solves
            for group,key,error,used,ref in witness_errors(approx,direct,state,self.targets):
                peaks[group]=max(error,peaks[group])
                if error>WITNESS_LIMITS[group]:self.failed_points.append(point)
                if not self.worst or error>self.worst["error"]:
                    self.worst=dict(category=group,channel=key,error=error,node=int(node),
                        rz_m=mesh.points[node].tolist(),composition=dict(zip(self.targets,state.x)),
                        Te=te,Tg=state.Tg,N=state.N,omega_N=state.omega_N,ne_N=state.ne_N,nz2_N=state.nz2_N,
                        direct=[ref.real,ref.imag] if isinstance(ref,complex) else ref,
                        interpolated=[used.real,used.imag] if isinstance(used,complex) else used)
            self.stats["witness_checks"]+=1
        self.stats.update({"witness_"+k+"_error":v for k,v in peaks.items()})
        self.stats["witness_error"]=max(peaks.values())
        self.stats["seconds_direct"]+=time.perf_counter()-start
        if self.failed_points:return
        start=time.perf_counter()
        memory=512*len(knots)+8*self.n*12+weights.nbytes+2048*len(regions)
        if memory>self.budget["reconstruction"]:raise MemoryError("EEDF budget exceeded")
        self.stats["reconstruction_peak_bytes"]=memory
        f=np.zeros((2,self.n))
        vertex=None
        for (key,j),w in sorted(knots.items()):
            if key!=vertex:
                state=self.state(key,1.)
                gas=self._gas(state)
                opts=self._options(state)
                vertex=key
            a=gas.direct(self.records[0,key].row(j)[0],retain=True,**opts)
            if a["status"]!="ok":raise ValueError(a["status"])
            f+=w[:,None]*np.asarray(a["F"])
            self.stats["reconstruction_solves"]+=1
        pdf=f*np.sqrt(gas.u)
        raw["series"].update(energy_ev=gas.u,eedf=pdf[0],eedf_density=pdf[1])
        target=weights.T@raw["nodes"]["Te"][kernel.gas_nodes]
        self.stats.update(eedf_norm_error=float(max(abs(pdf.sum(axis=1)*gas.du-1))),
            moment_reconstruction_error=float(max(abs((pdf@gas.u)*gas.du/(1.5*target)-1))),
            seconds_reconstruction=time.perf_counter()-start)


class ClosureInvalid(ValueError):
    """No residual-certified field exists. Do not fabricate a Result."""
    discharge_state="closure_invalid"

    def __init__(self,reason):
        self.warning="inverse_sheath" if "inverse sheath" in reason else "rate_range"
        super().__init__(f"closure_invalid ({self.warning}): {reason}")


def _helium_network(p):
    if "N2" in p.gas:
        from . import helium_nitrogen as he
    else:
        from . import helium_oxygen as he
    return he


def _chemistry(p,physics=None):
    from .physics_db import apply_reaction_overrides
    def compile_network(network):
        if physics:network=apply_reaction_overrides(network,physics.reaction_overrides)
        return network.compile()
    if "H2" in p.gas:
        from . import hydrogen
        return compile_network(hydrogen.mechanism(p))
    if "He" in p.gas:
        return compile_network(_helium_network(p).mechanism(p))
    return compile_network(mechanism(True,p.gamma_O,p.secondary_emission,p.sr_dissociation))


def icp(model,mesh,initial,progress,*,coupled=False):
    """GeneralPlasma discharge. The historical name is retained for ICP callers."""
    p=model.parameters
    if coupled and p.mode!="icp":
        raise ValueError("CoupledDriver supports ICP only")
    network=_chemistry(p,model.physics)
    native=model.native()
    hydro="H2" in p.gas
    ground=7 if hydro else 5
    noble=network.names[ground]
    helium=noble=="He"
    molecule=network.names[ground+1]
    nitrogen=molecule=="N2"
    if hydro:
        from . import hydrogen
        sources=hydrogen.sources(p)
        mobility,coefficients=hydrogen.mobility(p)
        excluded=hydrogen.OMISSIONS
        native.update(helium_carrier=float(helium),hydrogen_carrier=1.,tri_dr=network.reactions.index("tri_dr"),
                      hydride_dr=network.reactions.index("hydride_dr"))
        for key,events in (("att",("impact_H2_26","impact_v1_attach","impact_v2_attach")),
                           ("det",("impact_Hminus_detach","associative")),
                           ("mutual",tuple(k for k in network.reactions if k.startswith("mutual_")))):
            native[key+"_count"]=len(events)
            for i,event in enumerate(events):native[key+"_index"+str(i)]=network.reactions.index(event)
    elif helium:
        he=_helium_network(p)
        sources=he.SOURCES
        mobility,coefficients=he.MOBILITY,he.mobility()
        excluded=he.OMISSIONS if nitrogen else EXCLUDED+he.OMISSIONS
        native.update(helium_carrier=1.,penning_mol=network.reactions.index("penning_mol"),
                      penning_atom=network.reactions.index("penning_atom"))
    else:
        sources=dict(origin="bundled_literature",dataset_id="iaa-2023-ar-o2",source=IAA,sha256=DIGEST)
        mobility,coefficients,excluded=MOBILITY_SOURCES,reduced_mobility(),EXCLUDED
    wall=p.wall_n_recombination if nitrogen else p.wall_h_recombination if hydro else p.gamma_O
    native.update(oxygen_carrier=float(molecule=="O2"),warm=float(initial is not None),radius=model.geometry.radius,stage=model.geometry.stage_height,
                  fraction_n2=p.gas[molecule],reactive_mixture=1.,gamma_O=wall,
                  recomb_index=network.reactions.index("dissociative_recombination"))
    if nitrogen:
        native.update(helium_nitrogen=1.,dimer_dr=network.reactions.index("dimer_recombination"))
    elif not hydro:
        for label,event in dict(att="impact_O2_52",det="associative",mutual="mutual_molecular",
                                mutual2="mutual_atomic",mutual3="mutual_helium" if helium else "mutual_argon").items():
            native[label+"_index"]=network.reactions.index(event)
    from .physics_db import provenance_report
    digest=provenance_report(model)["physics_digest"] if model.physics else None
    provider=OxygenCache(p,network,model.physics,digest)
    provider.gas_nodes=len(mesh.kernel.gas_nodes)
    init={"K0":(1.e-4*coefficients).ravel()}
    if initial is not None:
        if (molecule not in initial.model.parameters.gas or not initial.convergence["converged"]
                or ("He" in initial.model.parameters.gas)!=helium
                or initial.model.parameters.mode!=p.mode):
            raise ValueError("Continuation requires a converged GeneralPlasma solution")
        values=initial.initial_state(mesh)
        init.update(values)
        old=initial.model.parameters
        # Change only the initialization. Activate new populations in the
        # charge-neutral subspace, leaving absent carriers exactly zero.
        x,x0=p.gas[molecule],old.gas[molecule]
        if x!=x0 and hydro:
            init["H2_equivalent"]=np.full_like(init["ne"],x)
            for k in ("H","H2_v1","H2_v2","H_minus"):
                init[k]=values[k]*(x/x0 if x0 else 0.)
            init[noble+"_meta"]=values[noble+"_meta"]*((1.-x)/(1.-x0) if x0!=1 else 0.)
            hydride=.05*x*(1.-x)
            for k,ratio in zip(provider.ions[:-1],(1.-x-hydride,.15*x,.05*x,.8*x,hydride)):
                init[k]=(values["ne"]+init["H_minus"])*ratio
        elif x!=x0 and nitrogen:
            init["N2_equivalent"]=np.full_like(init["ne"],x)
            for k in ("N","N2_A","N2_B"):
                init[k]=values[k]*(x/x0 if x0 else 0.)
            init["He_meta"]=values["He_meta"]*((1.-x)/(1.-x0) if x0!=1 else 0.)
            for k,ratio in zip(provider.ions,(.99*(1-x),.95*x,.05*x,.01*(1-x))):
                init[k]=values["ne"]*ratio
        elif x!=x0:
            ar=(1-x)/(1-x0) if x0!=1 else 0.
            oxy=x/x0 if x0 else 0.
            init["O2_equivalent"]=np.full_like(init["ne"],x)
            init[noble+"_meta"]=values[noble+"_meta"]*ar
            for k in ("O","O_D","O2_a"):init[k]=values[k]*oxy
            if x0==0:init["O"]=.04*x*p.pressure/(KB*values["Tg"])
            init["O_minus"]=values["O_minus"]*oxy
            if x0==0:init["O_minus"]=x*.01*values["ne"]
            pos=init["O_minus"]+init["ne"]
            ion_ar=values[noble+"_plus"]*ar
            ion_o=values["O_plus"]*oxy
            ion_o2=values["O2_plus"]*oxy
            if x0==0:ion_o,ion_o2=.05*x*pos,.95*x*pos
            if x0==1:ion_ar=(1-x)*pos
            ratio=pos/(ion_ar+ion_o+ion_o2)
            init[noble+"_plus"]=ion_ar*ratio
            init.update(O_plus=ion_o*ratio,O2_plus=ion_o2*ratio)
        # An absorbed-power seed and an incident setpoint are at different
        # reference planes. Preserve the charge-neutral seed on a change of
        # plane, including when it already solves the requested condition.
        if old.microwave_reference==p.microwave_reference:
            for k in ("ne",*provider.ions):init[k]=init[k]*(p.microwave_power/old.microwave_power)
    # A failed cold-ion branch can have several sonic transitions. Only
    # transfer fields from auxiliary warm-ion solves. Retest the requested
    # closure with zero pseudo time, the actual field and full attachment.
    stages=[]
    used=0
    def solve(start,temperature,warm,limit,*,unaccelerated=False):
        nonlocal used
        opts=native|dict(negative_ion_temperature=temperature,warm=float(warm),max_iterations=limit)
        if unaccelerated:opts["anderson"]=0
        def notify(i,v):
            progress(i+used,v|dict(continuation_Tminus=temperature))
        try:
            engine=mesh.kernel.coupled_plasma if coupled else mesh.kernel.general_plasma
            out=engine(opts,[x.numeric() for x in model.materials],network.native,start,
                                           provider,notify if progress else None)
        except (ValueError,RuntimeError) as exc:
            if any(k in str(exc) for k in ("inverse sheath","closure_invalid","branch_conflict","needs_refinement")):
                raise ClosureInvalid(str(exc)) from exc
            raise
        stats=out["stats"]
        limiter={k:v for k,v in stats.items() if k.startswith("limiter_")}
        if limiter:
            if "limiter_wall_mixed" in limiter:
                limiter["limiter_wall_mixed"]=bool(limiter["limiter_wall_mixed"])
            kinds=("unknown","potential_floor","density_floor","Te_floor","density_change",
                   "Te_change","Te_table_min","Te_table_max","neutral_inventory")
            tags=("interior","wafer","side","window","inlet","exit")
            variables=("potential","ne",*provider.ions,"Te","unknown")
            limiter["limiter_kind"]=kinds[int(stats["limiter_kind"])]
            limiter["limiter_var"]=variables[int(stats["limiter_var"])]
            if "limiter_wall_tag" in limiter:
                limiter["limiter_wall_tag"]=tags[int(stats["limiter_wall_tag"])]
        count=int(stats["iterations"])
        stages.append(dict(Tminus_K=temperature,iterations=count,converged=bool(stats.get("converged")),
                           warm=warm,unaccelerated=unaccelerated,**limiter,eta=stats["eta"],
                           residual=stats["residual"],alpha_s_max=stats["alpha_s_max"],
                           timing={k:v for k,v in stats.items() if k.startswith("seconds_")}))
        used+=count
        return out
    requested=dict(kind="cold" if initial is None else "continuation",
                   parent_solution_id=None if initial is None else initial.solution_id())
    effective=requested["kind"]
    start_hash=initial_hash(mesh,p,init)
    target=p.negative_ion_temperature
    limit=p.max_iterations
    retry=p.mode=="icp" and not target and p.gas[molecule]>0 and limit>=260
    raw=solve(init,target,initial is not None,72 if retry else limit)
    # If a warm solve stalls inside the Anderson activation region,
    # retry from the same parent before changing any continuation parameter.
    # Neither a failed iterate nor its history becomes a new initial state.
    if (retry and initial is not None and not raw["stats"].get("converged")
            and raw["stats"].get("anderson_accepted") and raw["stats"]["residual"]<.05):
        raw=solve(init,target,True,limit-used,unaccelerated=True)
    if retry and not raw["stats"].get("converged") and used<limit:
        start={"K0":init["K0"]}
        ladder=(3481.,1600.,900.,650.,500.,400.,350.,target)
        for i,tminus in enumerate(ladder):
            if used>=limit:break
            trial=solve(start,tminus,i>0,min(limit-used,64))
            if tminus==target:
                raw=trial
                effective="temperature_ladder_restart"
                start_hash=initial_hash(mesh,p,start)
            if not trial["stats"].get("converged"):break
            start.update({k:trial["nodes"][k][mesh.kernel.gas_nodes] for k in
                         ("ne",*network.names[1:],"Te","Tg","potential","O2_equivalent")})
    for level in range(4):
        if not raw["stats"].get("converged"):break
        provider.finish_icp(raw,mesh)
        if not provider.failed_points:break
        stages[-1]["witness_failure"]=provider.worst
        if level==3 or used>=limit:break
        provider.refine_failed()
        warm={"K0":init["K0"]}
        warm.update({k:raw["nodes"][k][mesh.kernel.gas_nodes] for k in
                     ("ne",*network.names[1:],"Te","Tg","potential",molecule+"_equivalent")})
        raw=solve(warm,target,True,limit-used)
    s=raw["stats"]
    if p.mode=="swp" and "tm_fraction" not in s:
        raise RuntimeError("Rebuild the native module for GeneralPlasma SWP")
    s["iterations"]=used
    for k in list(s):
        if k.startswith("seconds_"):s[k]=sum(stage["timing"].get(k,0.) for stage in stages)
    s["converged"]=s.get("converged",0.)
    provider.stats["seconds_lookup"]+=s["seconds_lookup"]
    s.update(provider.stats)
    s["c2_peak_bytes"]=sum(s[k] for k in ("moment_cache_peak_bytes","index_peak_bytes",
                                "transport_scratch_peak_bytes","reconstruction_peak_bytes","temporary_peak_bytes"))
    if s["c2_peak_bytes"]>320*2**20:raise MemoryError("Oxygen moment subsystem exceeded 320 MiB")
    positive=provider.ions if nitrogen else provider.ions[:-1]
    status=classify(s["ne_avg"],sum(s[k+"_avg"] for k in positive),s.get(provider.atom+"_minus_avg",0.),s["converged"])
    s["extinct"]=float(status=="extinct")
    if not s["converged"]:raw["warnings"].append("not_converged")
    if p.mode=="swp" and s.get("step_failed"):
        ids=mesh.kernel.gas_nodes
        fields=raw["nodes"]
        if np.min(fields["potential"][ids])<1.e-7:
            raw["warnings"].append("potential_limit")
    if nitrogen:
        raw["warnings"].append("helium_nitrogen")
    else:
        if s["alpha_s_max"]>=1.:raw["warnings"].append("electronegative_edge")
        raw["warnings"].append("hydrogen_transport" if hydro else "oxygen_transport")
        if hydro and s["H2_excited_fraction"]>.05:raw["warnings"].append("hydrogen_excitation")
        if helium and not hydro:raw["warnings"].append("helium_oxygen")
    discarded=initial is not None and effective=="temperature_ladder_restart"
    return raw,dict(plasma_model="CoupledDriver" if coupled else "GeneralPlasma",chemistry_digest=network.digest,
        general_drive="tm" if p.mode=="swp" else "inductive",
        chemistry=sources,
        requested_initial=requested,effective_initial=effective,parent_discarded=discarded,
        effective_initial_hash=start_hash,branch_independent=effective!="temperature_ladder_restart",
        moment_witness_worst=getattr(provider,"worst",None),
        rate_model_key=provider.model_key,continuation_stages=stages,discharge_state=status,mobility=mobility,
        K0_cm2_Vs=coefficients.tolist(),excluded_reactions=excluded,
        rates_validity=HEAVY_RANGE,temperature_closure="T+ = Tg" if nitrogen else "T+ = Tg, T- = negative_ion_temperature or Tg")

def local_eedf(result,r,z):
    """Re-evaluate the same high-field branch at a gas point."""
    p=result.model.parameters
    atom="N" if "N2" in p.gas else "H" if "H2" in p.gas else "O"
    names=["Te","ne","Tg","He" if "He" in p.gas else "Ar",atom,atom+"2","ion_z2_density"]
    values=result.sample([[r,z]],names,material=0)
    if values["cell"][0]<0:raise ValueError("Specify a point in the plasma")
    te,ne,tg,ar,o,o2,z2=(float(values[k][0]) for k in names)
    cache=OxygenCache(p,_chemistry(p,result.model.physics),result.model.physics)
    point=[(o+o2)/(ar+o+o2),o/(o+o2) if o+o2 else 0.,tg]
    if p.coulomb!="off":
        point.extend((ne*KB*tg/p.pressure,z2*KB*tg/p.pressure))
    state=cache.state(point,te)
    gas=cache._gas(state)
    opts=cache._options(state)
    curve,_,_=cache.build((0,point),te,te,None)
    i=max(1,np.searchsorted(curve.knots,te))
    lo,hi=curve.row(i-1)[0],curve.row(i)[0]
    for _ in range(38):
        td=math.sqrt(lo*hi)
        a=gas.direct(td,**opts,retain=True)
        if a["status"]!="ok":raise ValueError(a["status"])
        if a["temperature"]>te:hi=td
        else:lo=td
    y=np.sqrt(gas.u)*a["F"]
    return dict(r_m=r,z_m=z,Te_eV=te,Tg_K=tg,Tv_K=None,cold_extension=False,ne_m3=ne,
                targets=dict(zip(cache.targets,state.x)),closure=p.eedf,coulomb=p.coulomb,reduced_field_Td=td,
                energy_ev=gas.u,eedf=y,integral=float(y.sum()*gas.du),mean_energy_ev=float(y@gas.u*gas.du),
                rates_m3_s=a["rates"],losses_ev_m3_s=a["costs"])
