"""Binary He/H2 and Ar/H2 SWP chemistry. SI except electron energies in eV.

Reduced model for sensitivity studies only. See docs/mixtures.md for
cross-section provenance, loss partition and gas/wall approximations.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .chem_model import Chemistry, Reaction, Species
from .chemistry import GAMMA
from .collision_data import Block, attachment_average, builtin
from .mixtures import DATABASES, PINS, PROVENANCE, _external, data_directory
from .oxygen import DIGEST, IAA, MOBILITY_SOURCES, XS_RANGE

JANEV="https://www.eirene.de/Documentation/report_4105.pdf"
ELASTIC="https://arxiv.org/pdf/1509.00927#page=22"
ION="https://doi.org/10.1063/1.5120180"
MUTUAL="https://medialibrary.uantwerpen.be/oldcontent/container2642/files/papers/jpcc2020plasmacatalytic-SI.pdf#page=7"
DETACH="https://doi.org/10.1088/0004-637X/705/2/L172"
HE_QUENCH="https://dspace.cuni.cz/bitstream/handle/20.500.11956/184890/140112680.pdf#page=24"
AR_QUENCH="https://pubs.aip.org/aip/jcp/article-abstract/59/6/3323/778681/Quenching-cross-sections-for-electronic-energy"
OMISSIONS=("Vibrational levels v>=3 are not transported", "no surface H- production",
           "vibrationally excited H2 is a trace target in the electron moments",
           "simplified quenching branches and hydride wall return", "noble gas dimer ions",
           "no Penning electron birth energy", "atomic H excitation above n=5",
           "no secondary reaction heating or radiation trapping")
TRACE_KEYS=("k/Hminus/detach","k/v1/attach","k/v2/attach","k/v1/down","k/v2/down",
            "loss/v1","loss/v2")


def noble(p):
    return "He" if "He" in p.gas else "Ar"


def names(p):
    a=noble(p)
    return ("ne",a+"_plus","H2_plus","H_plus","H3_plus",a+"H_plus","H_minus",
            a,"H2","H","H2_v1",a+"_meta","H2_v2")


def sources(p):
    gas=noble(p)
    return dict(origin="mixed_literature",dataset_id=gas+"-hydrogen",atomic=JANEV,elastic=ELASTIC,
                molecular=PROVENANCE["H2"],molecular_database=DATABASES["H2"],
                attachment_quadrature="threshold_integrated_v1",ion_reactions=ION,mutual=MUTUAL,
                energy_max_eV=p.h2_energy_max_ev,atomic_elastic_range_eV=[.1,100.],elastic_extension="constant",
                diluent=PROVENANCE.get(gas,IAA),files={k:v for k,v in PINS.items()
                    if k.startswith(("H2_",gas+"_"))}|({"iaa-2023":DIGEST} if gas=="Ar" else {}))


def mobility(p):
    a=noble(p)
    he=a=="He"
    mass=np.array([4.002602 if he else 39.948,1.00794,2.01588])
    ions=np.array([mass[0],mass[2],mass[1],mass[1]*3.,mass[0]+mass[1],mass[1]])[:,None]
    polar=(.208 if he else 1.664,.667,.787)
    metadata=MOBILITY_SOURCES|dict(neutrals=(a,"H","H2"),ions=names(p)[1:7],alpha=polar)
    return metadata,13.88/np.sqrt(np.asarray(polar)*ions*mass/(ions+mass))


def attachment(energy,v=0):
    """Janev et al. eq. 124, table 27. Threshold in eV, peak in m²."""
    threshold,peak=((3.72,3.22e-25),(3.21,5.18e-24),(2.72,4.16e-23))[v]
    e=np.asarray(energy)
    return np.where(e>=threshold,peak*np.exp(-(e-threshold)/.45),0.)


def detachment(energy):
    """Electron removal from H- by electron impact, eq. 58."""
    e=np.maximum(np.asarray(energy),.754)
    return (2.06e-17/e*np.log(np.e+2.335e-4*e)*np.exp(-13.75/e**.868)*(1.-(.754/e)**2))


@lru_cache(maxsize=6)
def atom_blocks(max_ev=120.):
    # Elastic momentum transfer is log-interpolated between samples of
    # the theory curve of Le & Cambier, figure 5. Clamp at the endpoints.
    if not 120.<=max_ev<=240.:
        raise ValueError("Choose a hydrogen energy cutoff from 120 to 240 eV")
    # Preserve all old knots in the validated numerical interval. Evaluate
    # the analytic excitation and ionisation expressions on additional
    # energies. Keep the original, explicitly flagged elastic endpoint.
    extra=np.linspace(120.,max_ev,int(np.ceil((max_ev-120.)*40.))+1)[1:]
    e=np.r_[0.,np.geomspace(.01,120.,8192),extra]
    grid=[.1,.2,.5,1.,2.,3.,5.,7.,10.,15.,20.,30.,45.,65.,100.]
    cross=[40.27,37.01,30.38,24.46,17.86,13.96,8.803,5.881,3.498,1.630,.9165,.4016,.1735,.0732,.02434]
    mt=1.e-20*np.exp(np.interp(np.log(np.maximum(.1,e)),np.log(grid),np.log(cross)))
    rows=[Block("H",0,"ELASTIC","elastic","H elastic momentum",0.,e,mt,1,())]
    # Janev et al. eqs. 4-5 and tables 1-2, summed over l.
    for i,(threshold,exponent,coeff) in enumerate((
           (10.2,0.,[4.4979,1.4182,-20.877,49.735,-46.249,17.442]),
           (12.09,.38277,[.75448,.42956,-.58288,1.0693]),
           (12.75,.41844,[.243,.24846,.19701]),
           (13.06,.45929,[.11508,.13092,.23581])),1):
        u=np.r_[np.linspace(threshold,120.,4096),extra]
        x=threshold/u
        sig=5.984e-20/u*(1.-x)**exponent*(
            -coeff[0]*np.log(x)+np.polynomial.polynomial.polyval(x,coeff[1:]))
        if i==1:
            sig=np.where(u<11.56,(.228+.1865*(u-10.2))*1.e-20,np.where(u<12.23,.5025e-20,sig))
        rows.append(Block("H",i,"EXCITATION","electronic",f"H(1s) -> H(n={i+1})",threshold,u,sig,1,()))
    # Equation 14 and table 3, convert cm² to m².
    u=np.r_[np.linspace(13.6,120.,4096),extra]
    c=[0.,-.032226,-.034539,1.4003,-2.8115,2.2986]
    ion=1.e-17/(13.6*u)*(.1845*np.log(u/13.6)+np.polynomial.polynomial.polyval(1.-13.6/u,c))
    rows.append(Block("H",5,"IONIZATION","ionization","H -> H+",13.6,u,ion,2,("H_plus",)))
    for b in rows:
        b.sigma.setflags(write=False)
        b.energy.setflags(write=False)
    return tuple(rows)


def ground_attachment():
    u=np.linspace(3.72,50.,4096)
    return Block("H2",26,"ATTACHMENT","dissociative_attachment","H2(v=0) -> H- + H",3.72,
                 u,attachment(u),0,("H_minus","H"),integrate_attachment=True)


def collision_blocks(p):
    a=noble(p)
    base=tuple(_external(data_directory(),a)) if a=="He" else builtin(("Ar",))
    return (*base,*atom_blocks(p.h2_energy_max_ev),*_external(data_directory(),"H2"),ground_attachment())


def trace_weights(gas,blocks,sums=None):
    # For trace states, detailed balance on the actual homogeneous
    # distribution. Both vibrational states have unit statistical weight.
    u=gas.u
    kernels=[detachment(u)]
    for v,threshold in ((1,3.21),(2,2.72)):
        kernels.append(attachment_average(u,gas.du,threshold,lambda x:attachment(x,v)))
    for i in (1,2):
        extra=(sums or {}).get(f"H2/{i}",())
        def inverse(b):
            shifted=u+b.threshold
            return shifted/u*np.interp(shifted,b.energy,b.sigma,left=0.,right=0.)
        kernels.append(sum(inverse(b) for b in blocks if b.target=="H2" and
                           (b.index==i or f"H2/{b.index}" in extra)))
    return np.asarray(kernels)*u*(GAMMA*gas.du)


def trace_moments(gas,F,blocks,sums=None):
    if not hasattr(gas,"trace_kernels"):
        gas.trace_kernels=trace_weights(gas,blocks,sums)
    rates=gas.trace_kernels@F
    values=dict(zip(TRACE_KEYS[:5],map(float,rates)))
    # Attachment removes the incident electron's kinetic energy.
    # Superelastic de-excitation returns internal energy to electrons.
    for v,energy in ((1,.516),(2,1.)):
        values[f"loss/v{v}"]=float((gas.trace_kernels[v]*gas.u)@F-rates[v+2]*energy)
    return values


def mechanism(p):
    a=noble(p)
    ion,meta,hydride=a+"_plus",a+"_meta",a+"H_plus"
    atom={a:1}
    h,h2={"H":1},{"H":2}
    composition=(atom,h2,h,{"H":3},atom|h,h,atom,h2,h,h2,atom,h2)
    species=[Species(id="e",charge=-1)]
    for i,(key,atoms) in enumerate(zip(names(p)[1:],composition)):
        energy={"H2_v1":.516,"H2_v2":1.,meta:19.82 if a=="He" else 11.55}.get(key)
        species.append(Species(id=key,composition=atoms,charge=1 if i<5 else -1 if i==5 else 0,
                               formation_ev=energy))
    events=[]
    def impact(channel,target,products,source):
        events.append(Reaction(id="impact_"+channel.replace("/","_"),reactants={"e":1,target:1},
            products=products,temperature="electron",prefactor=1.,moment="k/"+channel,source=source,
            original_units="cross section m2, energy eV",applicability=XS_RANGE))
    if a=="He":
        impact("He/1",a,{"e":1,meta:1},PROVENANCE[a])
        impact("He/43",a,{"e":2,ion:1},PROVENANCE[a])
    else:
        for i in (8,9):
            impact(f"Ar/{i}",a,{"e":1,meta:1},IAA)
        impact("Ar/31",a,{"e":2,ion:1},IAA)
    impact("H/5","H",{"e":2,"H_plus":1},JANEV+" eq. 14, table 3")
    for i in (4,15,16,17,18,19):
        impact(f"H2/{i}","H2",{"e":1,"H":2},PROVENANCE["H2"]+" unit dissociation branch")
    impact("H2/20","H2",{"e":2,"H2_plus":1},PROVENANCE["H2"])
    impact("H2/21","H2",{"e":2,"H_plus":1,"H":1},PROVENANCE["H2"])
    impact("H2/26","H2",{"H_minus":1,"H":1},JANEV+" eq. 124, v=0")
    for v in (1,2):
        target=f"H2_v{v}"
        impact(f"H2/{v}","H2",{"e":1,target:1},PROVENANCE["H2"])
        impact(f"v{v}/down",target,{"e":1,"H2":1},PROVENANCE["H2"]+" detailed balance")
        impact(f"v{v}/attach",target,{"H_minus":1,"H":1},JANEV+f" eq. 124, v={v}")
    impact("Hminus/detach","H_minus",{"H":1,"e":2},JANEV+" eq. 58")

    def event(key,lhs,rhs,k,source,**kw):
        events.append(Reaction(id=key,reactants=lhs,products=rhs,prefactor=k,source=source,**kw,
            original_units="m3/s",applicability="Reduced binary SWP, transfer and products require validation"))

    event("dissociative_recombination",{"H2_plus":1,"e":1},{"H":2},1.6e-14,ION+" I #8",temperature="electron",exponent=-.43)
    event("tri_dr",{"H3_plus":1,"e":1},{"H":1,"H2":1},4.36e-14,ION+" I #9",temperature="electron",exponent=-.52)
    event("proton_transfer",{"H2_plus":1,"H2":1},{"H3_plus":1,"H":1},2.e-15,ION+" I #6")
    if a=="He":
        event("hydride_dr",{hydride:1,"e":1},{a:1,"H":1},1.e-14,ION+" I #14",temperature="electron",exponent=-.6)
        event("exchange_mol",{ion:1,"H2":1},{a:1,"H2_plus":1},1.7e-21,ION+" I #16")
        event("hydride_prod",{"H2_plus":1,a:1},{hydride:1,"H":1},1.3e-16,ION+" I #15")
        event("hydride_recycle",{hydride:1,"H":1},{a:1,"H2_plus":1},9.1e-16,ION+" I #17")
        event("hydride_transfer",{hydride:1,"H2":1},{a:1,"H3_plus":1},1.8e-15,ION+" I #18")
        # The measured total loss does not determine its product yields.
        # Vary only the ionizing fraction, keeping total loss fixed.
        branch=p.he_h2_penning_fraction
        event("quench",{meta:1,"H2":1},{a:1,"H2":1},2.7e-16*(1.-branch),HE_QUENCH+" neutral branch assumed")
        event("penning_mol",{meta:1,"H2":1},{a:1,"H2_plus":1,"e":1},2.7e-16*branch,HE_QUENCH+" ionizing fraction assumed")
    else:
        event("hydride_dr",{hydride:1,"e":1},{a:1,"H":1},1.e-15,ION+" II #18",temperature="electron")
        event("exchange_mol",{ion:1,"H2":1},{a:1,"H2_plus":1},2.e-17,ION+" II #12")
        event("hydride_direct",{ion:1,"H2":1},{hydride:1,"H":1},6.7e-16,ION+" II #13")
        event("hydride_reverse",{"H3_plus":1,a:1},{hydride:1,"H2":1},3.7e-16,ION+" II #14")
        event("exchange_back",{"H2_plus":1,a:1},{ion:1,"H2":1},2.e-16,ION+" II #15")
        event("hydride_prod",{"H2_plus":1,a:1},{hydride:1,"H":1},2.1e-15,ION+" II #16")
        event("hydride_transfer",{hydride:1,"H2":1},{a:1,"H3_plus":1},6.3e-16,ION+" II #17")
        event("quench",{meta:1,"H2":1},{a:1,"H":2},3.e-17,AR_QUENCH+" sensitivity within published range, dissociation assumed")
    event("associative",{"H_minus":1,"H":1},{"H2":1,"e":1},2.e-15,DETACH+" 300 K")
    for name,products in (("H2_plus",{"H":3}),("H3_plus",{"H":2,"H2":1}),
                          ("H_plus",{"H":2}),(ion,{a:1,"H":1}),(hydride,{a:1,"H2":1})):
        source=MUTUAL+(" R154-155" if name in ("H2_plus","H3_plus") else " common-rate sensitivity")
        event("mutual_"+name,{"H_minus":1,name:1},products,2.e-13,source,exponent=-1.)

    def wall(key,initial,products,probability=1.,z=0,count=1):
        if probability:
            events.append(Reaction(id=key,reactants={initial:count},products=products,orders={initial:1},
                prefactor=probability/count,incident=initial,external_flux=True,location="surface",electrode=z,
                source="wall return and neutralization assumption",original_units="events per incident particle"))
    wall("hydrogen_return","H",{"H2":1},p.wall_h_recombination,count=2)
    wall("capture","e",{},z=-1)
    wall("negative_return","H_minus",{"H":1},z=-1)
    for key,products in ((ion,{a:1}),("H2_plus",{"H2":1}),("H_plus",{"H":1}),
                         ("H3_plus",{"H2":1,"H":1}),(hydride,{a:1,"H":1})):
        wall("neutralize_"+key,key,products,1-p.secondary_emission,z=1)
        wall("emit_"+key,key,products|{"e":1},p.secondary_emission,z=2)
    for key in ("H2_v1","H2_v2",meta):
        wall("return_"+key,key,{a if key==meta else "H2":1})
    return Chemistry(elements={a:4.002602 if a=="He" else 39.948,"H":1.00794},species=species,reactions=events)
