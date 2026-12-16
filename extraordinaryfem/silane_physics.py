"""Reduced R1 sensitivity model. Particle SI units, K, Pa and eV.
Measured effective uptake applies per collision, not per free site.
Unknown partitions are intentionally not assigned to the gas.
"""
import math
import numpy as np
from .chem_model import Reaction, Species, AMU
from .chemistry import KB, EV
from .transport_data import R, F, nist_records, r1_properties

AM="https://doi.org/10.1039/A705066F"
NIST="https://kinetics.nist.gov/kinetics/Detail?id=1997ART%2FMIL4259-4264%3A1"
DB="https://doi.org/10.1103/PhysRevE.69.056409"
SURF="https://doi.org/10.1016/0039-6028(90)90390-T"
REVIEW="https://api.pageplace.de/preview/DT0400.9780080533247_A24385891/preview-9780080533247_A24385891.pdf#page=64"
COMSOL="https://doc.comsol.com/6.4/doc/com.comsol.help.models.plasma.icp_pecvd_sih4_ar/icp_pecvd_sih4_ar.html"
TURBAN="https://doi.org/10.1351/pac198456020215"
H3="https://orbi.uliege.be/bitstream/2268/97540/1/these_grodent_2000.pdf#page=153"
POL="https://cccbdb.nist.gov/pollistx.asp"
LANGEVIN="https://doi.org/10.1088/1748-0221/19/06/P06005"
PDG="https://pdg.lbl.gov/2021/reviews/rpp2020-rev-particle-detectors-accel.pdf#page=26"
ATCT="https://atct.anl.gov/Thermochemical%20Data/version%201.128/reaction/?c1=-1&c2=1&c3=1&c4=-1&species_number%5B%5D=173&species_number%5B%5D=238&species_number%5B%5D=266&species_number%5B%5D=351"
FIXTURE="urn:extraordinaryfem:R1:synthetic_ci"
KH=2.e-15
KS=3.e-16
KINDS={"primary_measurement","evaluated_review","kinetic_model","theoretical_estimate","sensitivity_only","synthetic"}


def provenance(kind,url,note,T=None,p=None,axis="Tg"):
    if kind not in KINDS or not url or not note:raise ValueError("Missing provenance")
    return dict(source_kind=kind,source=url,temperature_K=T,pressure_Pa=p,temperature_axis=axis,
                uncertainty=note,range_policy="null means not established, not unlimited")


def abstraction(T,law):
    if law=="arthur_miles":return 1.37e-16*math.exp(-15132./(R*T))
    if law=="de_bleecker":return 2.8e-17*math.exp(-1250./T)
    raise ValueError("Unknown abstraction law")


def insertion(p):
    return 2.e-16*(.0032*p)/(1.+.0032*p)


def surface_split(s,beta,theta,*,vacancy_factor=False):
    if vacancy_factor or not (0<=s<=beta<=1 and 0<=theta<=1):
        raise ValueError("s is effective. Require s <= beta and no extra vacancy factor")
    return dict(incorporation=s,abstraction=(beta-s)*theta,other_loss=(beta-s)*(1-theta),reflection=1-beta)


def verification_network(model):
    # The intermediate belongs to the data manifest, never to Blocks<7>.
    temp=model.model_copy(deep=True)
    temp.species.append(Species(id="H2_plus",composition={"H":2},charge=1))
    return temp.compile()


def compile_physical(model,products,p,library):
    retained=[]
    info={}
    def keep(r,record):
        retained.append(r.model_copy(update={"source":record["source"]}))
        info[r.id]=record|dict(prefactor=r.prefactor,activation_eV=r.activation_ev,
            reactants=r.reactants,products=r.products,orders=r.orders or r.reactants,
            units="incident probability or extent per impact" if r.incident else
                  ("EEDF m3/s" if r.moment else "SI particle mass action"))
    def add(key,a,b,k,record,**kwargs):
        keep(Reaction(id=key,reactants=a,products=b,prefactor=k,source=record["source"],**kwargs),record)
    synthetic=provenance("synthetic",FIXTURE,"Unvalidated retained R1 coefficient")
    qssa=None
    for key,dest in products.items():
        target=key.split("/")[0]
        args=dict(moment="k/"+key,temperature="electron")
        source=provenance("evaluated_review" if target=="Ar" and library["Ar_sha256"]!=library["sha256"]
            else ("synthetic" if library["origin"]=="synthetic_ci" else "sensitivity_only"),
            (library["source"] if library["origin"]!="synthetic_ci" else FIXTURE) if target!="Ar" else "urn:sha256:"+library["Ar_sha256"],
            "Manifest "+library["manifest_digest"]+"; product mapping reduced to R1")
        if target=="Ar" and library["Ar_sha256"]!=library["sha256"]:
            source["source"]="https://doi.org/10.5281/zenodo.8192503"
        if "H2_plus" in dest:
            if qssa is not None or target!="H2" or dest!={"H2_plus":1,"e":2}:raise ValueError("Unsupported H2+ branch")
            qssa=len(retained)
            # H2+ cancels exactly. Production order remains ne*nH2.
            for name,left,right,reference in (
                ("qssa_H2",dict(e=1,H2=2),dict(e=2,H3_plus=1,H=1),H3),
                ("qssa_SiH4",dict(e=1,H2=1,SiH4=1),dict(e=2,H2=1,H=1,SiH3_plus=1),TURBAN)):
                add(name,left,right,1.,source|dict(secondary=reference),orders=dict(e=1,H2=1),**args)
        else:
            add(f"impact_{len(retained)}",{"e":1,target:1},dest,1.,source,**args)
    if qssa is None:raise ValueError("r1_physical requires explicit H2 ionization data")
    for r in model.reactions:
        if r.moment or r.id in ("insert","crack","H_in","H_out","transfer") or r.id.startswith("grow_"):continue
        keep(r,synthetic|dict(exponent=r.exponent,reference_K=r.reference or 300.,
                             incident_energy_reference_eV=r.impact_energy_reference))
    table=provenance("kinetic_model",DB,"Table III, pressure in Pa; model reference point, no validity interval", [400.,400.],[40.,40.])
    am=p.abstraction_rate=="arthur_miles"
    fit=provenance("primary_measurement",AM,"Combined fit incl. earlier work, A ±2.66e-12 cm3/s, Ea ±151 J/mol",
                   [290.,636.],[67000.,67000.])|dict(evaluation=NIST)
    add("H_abstraction",dict(H=1,SiH4=1),dict(SiH3=1,H2=1),1.37e-16 if am else 2.8e-17,fit if am else table,
        activation_ev=15132./F if am else 1250.*KB/EV)
    add("insert",dict(SiH2=1,SiH4=1),dict(Si2H6=1),insertion(p.pressure),table)
    add("insert_H2",dict(SiH2=1,H2=1),dict(SiH4=1),3.e-18*.00023*p.pressure/(1+.00023*p.pressure),table)
    add("disilane_H",dict(Si2H6=1,H=1),dict(SiH3=1,SiH4=1),.8e-16,table,activation_ev=1250*KB/EV)
    add("transfer_H3",dict(H3_plus=1,SiH4=1),dict(SiH3_plus=1,H2=2),KS,
        provenance("theoretical_estimate",TURBAN,"Eq.7 products; order-of-magnitude midpoint, not a measured branch"))
    # Effective SiH3 sticking yields pure Si and H2+H after H elimination.
    # Split non-growth loss between abstraction and pair recombination.
    s,beta=p.silyl_sticking,p.silyl_loss
    surface_split(s,beta,0.)
    eff=provenance("primary_measurement",SURF,"s=.09 ±.02, beta=.26 ±.05 on a-Si:H; H return is a closure",[298.,573.],axis="Tw")
    loss=provenance("sensitivity_only",REVIEW,"Branch allocation by coverage; no measured branching",axis="Tw")
    wall=provenance("sensitivity_only",COMSOL,"Surface topology only, trial probability",axis="Tw")
    def event(key,target,a,b,k,record,inc=False,order=None):
        add(key,a,b,k,record,location="surface",incident=target,event="incorporation" if inc else "capture",orders=order)
    event("grow_SiH3","SiH3",dict(SiH3=1),dict(Si_bulk=1,H2=1,H=1),s,eff,True)
    event("abstract_wall","SiH3",dict(SiH3=1,H_ads=1),dict(SiH4=1,vacant=1),beta-s,loss)
    event("pair_wall","SiH3",dict(SiH3=2,vacant=1),dict(Si2H6=1,vacant=1),.5*(beta-s),loss,
          order=dict(SiH3=1,vacant=1))
    event("passivate","SiH4",dict(SiH4=1,vacant=1),dict(SiH3=1,H_ads=1),.001,wall)
    event("H_in","H",dict(H=1,vacant=1),dict(H_ads=1),.4,wall)
    event("H_out","H",dict(H=1,H_ads=1),dict(H2=1,vacant=1),.4,wall)
    for target,gas,k in (("SiH2","H2",.8),("SiH","H",.95)):
        event("grow_"+target,target,{target:1},{"Si_bulk":1,gas:1},k,
              provenance("evaluated_review",REVIEW,"Assumed s=beta in cited model",axis="Tw"),True)
    model.reactions=retained
    return model.compile(),info,qssa


def mobility(net):
    # Radical polarizabilities use explicit parent proxies. No hidden defaults.
    polar=[1.664,1.664,4.777,4.777,4.777,4.777,.787,.667,9.410]
    m=np.asarray(net.masses[1:15])/AMU
    reduced=m[:5,None]*m[5:]/(m[:5,None]+m[5:])
    K=13.88/np.sqrt(reduced*np.array(polar))
    K[0,0]=1.54
    records={}
    for i,ion in enumerate(net.gas[1:6]):
        for j,k in enumerate(net.gas[6:]):
            proxy={"Ar_meta":"Ar","SiH3":"SiH4","SiH2":"SiH4","SiH":"SiH4"}.get(k)
            if i==0 and j==0:
                entry=provenance("evaluated_review",PDG,"Table 35.6 NTP, resonant CX included, low field only")
            else:
                entry=provenance("sensitivity_only" if proxy else "theoretical_estimate",LANGEVIN,
                    "Polarization limit; no high-field correction",axis="Tg")|dict(
                      polarizability=POL,alpha_A3=polar[j],proxy=proxy)
            records[ion+"/"+k]=entry|dict(K0_cm2_Vs=float(K[i,j]))
    return K*1.e-4,records


def blanc(table,x):
    return 1./((1./np.asarray(table))@np.asarray(x))


def qssa_rates(h2,si,source):
    den=KH*h2+KS*si
    if np.any((den<=0)&(np.asarray(source)>0)):raise ValueError("QSSA without sink")
    n=np.divide(source,den,out=np.zeros_like(den,dtype=float),where=den>0)
    return n,n*KH*h2,n*KS*si

AT="https://atct.anl.gov/Thermochemical%20Data/version%20"
H3ION=AT+"1.226/species/?species_number=2424"
SION=AT+"1.228/species/?species_number=1957"
ARION=AT+"1.122n/species/?species_number=1703"
S2ION=AT+"1.156/species/?species_number=1305"
SMINUS=AT+"1.228/species/?species_number=1021"
H2ION=AT+"1.130/reaction/?c1=1&c2=-1&species_number%5B%5D=1618&species_number%5B%5D=1684"


def energy_audit(net,rates,loss):
    """298.15 K reaction extents. Chemical storage is not translational heat.

    Use a stationary electron at zero enthalpy as the ion formation gauge.
    Electronic residual includes non-threshold, excited, and unknown channels.
    """
    records=nist_records()
    h={k:v.formation for k,v in records.items()}
    h.update(SiH3=199300.,SiH2=269750.,Si2H6=76000.,e=0.,Si_bulk=0.,
             H2_plus=1488480.,H3_plus=1106695.,SiH3_plus=984520.,Ar_plus=1520580.,
             SiH2_plus=1153830.,SiH3_minus=64100.)
    rows={};unknown=[]
    for j,k in enumerate(net.reactions):
        stoich={name:b-a for name,a,b in zip(net.names,net.minus[j],net.plus[j]) if a!=b}
        if not stoich.keys()<=h.keys():
            unknown.append(k)
            continue
        delta=math.fsum(h[s]*v for s,v in stoich.items())
        coupled=k.startswith(("qssa_","impact_","Ar_","silane_"))
        rows[k]=dict(enthalpy_J_mol=delta,extent_mol_s=rates[k],chemical_W=delta*rates[k],
                     electron_impact=coupled)
    assigned=math.fsum(row["chemical_W"] for row in rows.values() if row["electron_impact"])
    # Intermediate H2+ cancels for both branches, including its enthalpy.
    qssa={}
    for k in ("qssa_H2","qssa_SiH4"):
        if k not in rows:continue
        secondary=rows[k]["enthalpy_J_mol"]-h["H2_plus"]
        qssa[k]=dict(primary_eV=h["H2_plus"]/F,secondary_eV=secondary/F,
                     secondary_available_W=-secondary*rates[k],
                     residual_J_mol=h["H2_plus"]+secondary-rows[k]["enthalpy_J_mol"])
    return dict(temperature_K=298.15,formation_J_mol=h,reference="pure Si crystal, electron zero convention",
                sources=[ATCT,H3ION,SION,H2ION,ARION,S2ION,SMINUS]+[v.source for v in records.values()],
                reactions=rows,unknown_reactions=unknown,qssa=qssa,chemical_storage_W=assigned,
                gross_electronic_loss_W=loss,unassigned_energy_W=loss-assigned,
                unknown_heat_W=None,unknown_destinations=["excitation","radiation","wall","thermalization"],
                thermochemistry_complete=False)


def diagnostics(model,mesh,raw,net,events,ions,ledger,rates):
    p=model.parameters
    ids=np.asarray(mesh.kernel.gas_nodes)
    n=raw["nodes"];s=raw["stats"]
    warn=raw["warnings"]
    T=n["Tg"][ids]
    cold,hot=float(T.min()),float(T.max())
    outside={}
    for key,item in events.items():
        bounds=item["temperature_K"]
        t=T if item["temperature_axis"]=="Tg" else np.array([p.wall_temperature])
        failures=int(np.count_nonzero((t<bounds[0])|(t>bounds[1]))) if bounds else 0
        interval=item["pressure_Pa"]
        mismatch=bool(interval and not interval[0]<=p.pressure<=interval[1])
        if mismatch or failures:outside[key]=dict(pressure=mismatch,temperatures_outside=failures)
    if outside:warn.append("r1_extrapolation")
    h2,si,source=[n[k][ids] for k in ("H2","SiH4","H2_plus_source")]
    density,a,b=qssa_rates(h2,si,source)
    volume=np.asarray(mesh.kernel.volumes)
    def integral(v):return float(volume@v)
    source_total=integral(source)
    denominator=KH*h2+KS*si
    active=source>0.
    audit=dict(production_s=source_total,H3_s=integral(a),SiH3_plus_s=integral(b),
               H2_loss=provenance("evaluated_review",H3,"Table 15, Theard et al., 2.0e-9 cm3/s"),
               SiH4_loss=provenance("theoretical_estimate",TURBAN,"Eq.7, 3e-10 cm3/s representative; branch uncertain"),
               k_H2=KH,k_SiH4=KS,criterion="thermal flight / min(gap, source gradient length) < 0.1",
               intermediate_transported=False)
    # Check not only the scalar QSSA identity but also both reaction
    # extents independently accumulated in the coupled volume kernel.
    audit["relative_balance"]=max(abs(audit["H3_s"]+audit["SiH3_plus_s"]-source_total),
        abs(audit["H3_s"]-rates["qssa_H2"]*6.02214076e23),
        abs(audit["SiH3_plus_s"]-rates["qssa_SiH4"]*6.02214076e23))/max(source_total,1.)
    if active.any():
        # Use only gas edges. No gradient across material interfaces.
        tri=mesh.triangles[mesh.material==0]
        edges=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
        ix=np.full(len(mesh.points),-1,int);ix[ids]=np.arange(len(ids))
        i,j=ix[edges].T
        gradient=abs(source[i]-source[j])/np.linalg.norm(mesh.points[edges[:,0]]-mesh.points[edges[:,1]],axis=1)
        grad=np.zeros_like(source)
        for indices in (i,j):np.maximum.at(grad,indices,gradient)
        lifetime=1./denominator[active]
        flight=lifetime*np.sqrt(8*KB*T[active]/(math.pi*2.016*AMU))
        resolution=np.maximum(1./model.geometry.gap,grad[active]/source[active])
        ratio=flight*resolution
        audit.update(lifetime_s_max=float(lifetime.max()),reaction_length_m_max=float(flight.max()),
                     ratio_max=float(ratio.max()),gap_ratio_max=float(flight.max()/model.geometry.gap),
                     damkohler_min=float(1./ratio.max()),valid=bool(ratio.max()<.1),
                     source_weighted_violation=float(volume[active]@(source[active]*(ratio>=.1))/source_total))
    else:audit.update(valid=None,lifetime_s_max=None,ratio_max=None)
    if audit["valid"] is False:warn.append("h2_plus_transport")
    s["h2_plus_qssa_valid"]=float(audit["valid"] is True)
    n["H2_plus_qssa"]=np.zeros(len(mesh.points));n["H2_plus_qssa"][ids]=density
    si_in=ledger["Si"]["actual"]
    k3=4.2e-16*.0033*p.pressure/(1+.0033*p.pressure)
    higher=dict(source=DB,scope="Table III/7 first omitted insertion propensity; diagnostic only",
                Si2H6_exhaust_s=s["exhaust_particles_14"],omitted_insert_s=integral(k3*n["SiH2"][ids]*n["Si2H6"][ids]),
                threshold_fraction=.01)
    higher["fraction"]=max(2.*higher["Si2H6_exhaust_s"],3.*higher["omitted_insert_s"])/si_in if si_in>0 else None
    if (higher["fraction"] or 0.)>.01:warn.append("higher_silane_outflow")
    return dict(reactions=events,ion_mobility_pairs=ions,h2_plus_qssa=audit,higher_silane=higher,
        transport_assumptions=dict(positive_and_negative_temperature="Tg",closure="low-field binary Blanc",
            film_density=dict(value_kg_m3=p.film_density,**provenance("sensitivity_only",COMSOL,"user specified pure-Si thickness convention")),
            pressure_outlet="reverse Ar reservoir, report net and reverse mass separately"),
        application=dict(temperature_K=[cold,hot],pressure_Pa=p.pressure,outside=outside,
          missing_range=[k for k,v in events.items() if v["temperature_K"] is None or v["pressure_Pa"] is None]),
        surface_policy=dict(s=p.silyl_sticking,beta=p.silyl_loss,reflection=1.-p.silyl_loss,
            site_density_m2=net.capacities[0],site_source=provenance("synthetic",FIXTURE,"R1 site count"),
            convention="effective s, no vacancy multiplier; non-growth loss split by H coverage",
            inactive_growth="incident growth channel reflects at non-depositing patches"),
        comparison="blocked_missing_dataset")
