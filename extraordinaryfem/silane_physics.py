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


def surface_split(s,beta,theta,*,vacancy_factor=False,branch="coverage_split"):
    if vacancy_factor or not (0<=s<=beta<=1 and 0<=theta<=1):
        raise ValueError("s is effective. Require s <= beta and no extra vacancy factor")
    if branch not in ("coverage_split","all_abstraction","all_recombination"):raise ValueError("Unknown split")
    if branch!="coverage_split":theta=float(branch=="all_abstraction")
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
    explicit=p.h2_plus_model=="explicit"
    scale=p.h2_plus_rate_scale
    if explicit:
        neg=next(i for i,v in enumerate(model.species) if v.id=="SiH3_minus")
        model.species.insert(neg,Species(id="H2_plus",composition={"H":2},charge=1))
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
        if target!="Ar" and library.get("synthetic"):source["source_kind"]="synthetic"
        if "H2_plus" in dest:
            if qssa is not None or target!="H2" or dest!={"H2_plus":1,"e":2}:raise ValueError("Unsupported H2+ branch")
            qssa=len(retained)
            if explicit:
                add("impact_H2",dict(e=1,H2=1),dest,1.,source,**args)
                continue
            # H2+ cancels exactly. Production order remains ne*nH2.
            for name,left,right,reference in (
                ("qssa_H2",dict(e=1,H2=2),dict(e=2,H3_plus=1,H=1),H3),
                ("qssa_SiH4",dict(e=1,H2=1,SiH4=1),dict(e=2,H2=1,H=1,SiH3_plus=1),TURBAN)):
                add(name,left,right,1.,source|dict(secondary=reference),orders=dict(e=1,H2=1),**args)
        else:
            add(f"impact_{len(retained)}",{"e":1,target:1},dest,1.,source,**args)
    if qssa is None:raise ValueError("r1_physical requires explicit H2 ionization data")
    if explicit:
        add("H2_transfer_H2",dict(H2_plus=1,H2=1),dict(H3_plus=1,H=1),scale*KH,
            provenance("evaluated_review",H3,"Table 15; thermal rate, validation scale recorded"))
        add("H2_transfer_SiH4",dict(H2_plus=1,SiH4=1),dict(SiH3_plus=1,H2=1,H=1),scale*KS,
            provenance("theoretical_estimate",TURBAN,"Eq.7 midpoint proxy; validation scale recorded"))
        add("mutual_H2_plus",dict(H2_plus=1,SiH3_minus=1),dict(H2=1,SiH3=1),1.e-13,
            provenance("sensitivity_only",FIXTURE,"R1 mutual neutralization proxy; intact neutral fragments"))
        add("wall_H2_plus",dict(H2_plus=1),dict(H2=1),1.,
            provenance("kinetic_model",COMSOL,"Unit neutralization; intact H2 return, energy partition unknown",axis="Tw"),
            incident="H2_plus",location="surface",external_flux=True,event="neutralization",electrode=1)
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
    branch=p.silyl_non_growth_branch
    surface_split(s,beta,0.,branch=branch)
    retained_H=p.film_hydrogen_fraction/(1.-p.film_hydrogen_fraction)
    if retained_H:
        model.species.append(Species(id="H_bulk",phase="solid",display_name="H(b)",composition={"H":1}))
    eff=provenance("primary_measurement",SURF,"s=.09 ±.02, beta=.26 ±.05 on a-Si:H; H return is a closure",[298.,573.],axis="Tw")
    loss=provenance("sensitivity_only",REVIEW,"Branch allocation by coverage; no measured branching",axis="Tw")
    wall=provenance("sensitivity_only",COMSOL,"Surface topology only, trial probability",axis="Tw")
    def event(key,target,a,b,k,record,inc=False,order=None):
        add(key,a,b,k,record,location="surface",incident=target,event="incorporation" if inc else "capture",orders=order)
    def grow(target,products,k,source):
        event("grow_"+target,target,{target:1},products,k*(1.-retained_H),source,True)
        if retained_H:
            # Split integer product channels. Retain one incoming radical H
            # per hydrogenated event; return only the remaining H/H2.
            product=dict(Si_bulk=1,H_bulk=1)
            if target=="SiH3":product["H2"]=1
            if target=="SiH2":product["H"]=1
            event("retain_"+target,target,{target:1},product,k*retained_H,
                  provenance("sensitivity_only",FIXTURE,"Prescribed H retention per incorporated Si",axis="Tw"),True)
    grow("SiH3",dict(Si_bulk=1,H2=1,H=1),s,eff)
    event("abstract_wall","SiH3",dict(SiH3=1,H_ads=1),dict(SiH4=1,vacant=1),
          0. if branch=="all_recombination" else beta-s,loss,
          order=dict(SiH3=1) if branch=="all_abstraction" else None)
    event("pair_wall","SiH3",dict(SiH3=2,vacant=1),dict(Si2H6=1,vacant=1),
          0. if branch=="all_abstraction" else .5*(beta-s),loss,
          order=dict(SiH3=1) if branch=="all_recombination" else dict(SiH3=1,vacant=1))
    event("passivate","SiH4",dict(SiH4=1,vacant=1),dict(SiH3=1,H_ads=1),.001,wall)
    event("H_in","H",dict(H=1,vacant=1),dict(H_ads=1),.4,wall)
    event("H_out","H",dict(H=1,H_ads=1),dict(H2=1,vacant=1),.4,wall)
    for target,gas,k in (("SiH2","H2",.8),("SiH","H",.95)):
        grow(target,{"Si_bulk":1,gas:1},k,
             provenance("evaluated_review",REVIEW,"Assumed s=beta in cited model",axis="Tw"))
    model.reactions=retained
    return model.compile(),info,qssa


def mobility(net):
    # Radical polarizabilities use explicit parent proxies. No hidden defaults.
    polar=[1.664,1.664,4.777,4.777,4.777,4.777,.787,.667,9.410]
    ions=[i for i in range(1,len(net.gas)) if net.z[i]]
    neutrals=[i for i in range(len(net.gas)) if not net.z[i]]
    m=np.asarray(net.masses)/AMU
    a,b=m[ions,None],m[neutrals]
    reduced=a*b/(a+b)
    K=13.88/np.sqrt(reduced*np.array(polar))
    K[0,0]=1.54
    records={}
    for i,ix in enumerate(ions):
        ion=net.gas[ix]
        for j,jx in enumerate(neutrals):
            k=net.gas[jx]
            proxy={"Ar_meta":"Ar","SiH3":"SiH4","SiH2":"SiH4","SiH":"SiH4"}.get(k)
            if i==0 and j==0:
                entry=provenance("evaluated_review",PDG,"Table 35.6 NTP, resonant CX included, low field only")
            else:
                entry=provenance("sensitivity_only" if proxy else "theoretical_estimate",LANGEVIN,
                    "Polarization limit; no high-field correction",axis="Tg")|dict(
                      polarizability=POL,alpha_A3=polar[j],proxy=proxy)
            if ion=="H2_plus" and k=="H2":
                # EIRENE report 4105 p85: thermal resonant CX 6.4e-10 cm3/s.
                # Independent velocity reset approximation, not measured K0.
                cx=6.4e-16
                pol=K[i,j]
                K[i,j]=1./(1./pol+1.e-4*net.masses[ix]*2.686780111e25*cx/EV)
                entry.update(source="https://www.eirene.de/Documentation/report_4105.pdf#page=85",
                    k_cx_m3_s=cx,cx_source_kind="evaluated_review",polarization_limit=pol,polarization_source=LANGEVIN,
                    uncertainty="Thermal CX velocity reset added to polarization drag; not measured mobility")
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
    explicit={}
    if "impact_H2" in rows:
        # Chemical potential and incident translational energy are separate.
        # No assumption of complete conversion to heat at the electrode.
        sinks=("H2_transfer_H2","H2_transfer_SiH4","mutual_H2_plus","wall_H2_plus")
        explicit=dict(ionization_storage_W=rows["impact_H2"]["chemical_W"],
            release_W={k:-rows[k]["chemical_W"] for k in sinks},
            wall_heat_W=None,wall_policy="neutral H2 return; kinetic flux already counted in ion wall diagnostics")
    return dict(temperature_K=298.15,formation_J_mol=h,explicit_h2=explicit,reference="pure Si crystal, electron zero convention",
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
    explicit=p.h2_plus_model=="explicit"
    scale=p.h2_plus_rate_scale
    density,a,b=qssa_rates(h2,si,source)
    density/=scale
    volume=np.asarray(mesh.kernel.volumes)
    def integral(v):return float(volume@v)
    source_total=integral(source)
    denominator=scale*(KH*h2+KS*si)
    active=source>0.
    audit=dict(production_s=source_total,H3_s=integral(a),SiH3_plus_s=integral(b),
               H2_loss=provenance("evaluated_review",H3,"Table 15, Theard et al., 2.0e-9 cm3/s"),
               SiH4_loss=provenance("theoretical_estimate",TURBAN,"Eq.7, 3e-10 cm3/s representative; branch uncertain"),
               k_H2=scale*KH,k_SiH4=scale*KS,criterion="thermal flight / min(gap, source gradient length) < 0.1",
               intermediate_transported=False)
    # Check not only the scalar QSSA identity but also both reaction
    # extents independently accumulated in the coupled volume kernel.
    if explicit:
        c=n["H2_plus"][ids]
        audit.update(intermediate_transported=True,H3_s=integral(scale*KH*h2*c),
            SiH3_plus_s=integral(scale*KS*si*c),wall_s=s["H2_plus_wall_s"],
            mutual_s=rates["mutual_H2_plus"]*6.02214076e23,
            QSSA_inventory=integral(density),transported_inventory=integral(c))
        diff=source_total-sum(audit[k] for k in ("H3_s","SiH3_plus_s","mutual_s","wall_s"))
        audit["relative_balance"]=max(abs(diff),
            abs(audit["H3_s"]-rates["H2_transfer_H2"]*6.02214076e23),
            abs(audit["SiH3_plus_s"]-rates["H2_transfer_SiH4"]*6.02214076e23),
            abs(audit["wall_s"]-rates["wall_H2_plus"]*6.02214076e23))/max(source_total,1.)
    else:
        audit["relative_balance"]=max(abs(audit["H3_s"]+audit["SiH3_plus_s"]-source_total),
            abs(audit["H3_s"]-rates["qssa_H2"]*6.02214076e23),
            abs(audit["SiH3_plus_s"]-rates["qssa_SiH4"]*6.02214076e23))/max(source_total,1.)
    if active.any():
        # Use only gas edges. No gradient across material interfaces.
        i,j=(raw["series"][k].astype(int) for k in ("link_i","link_j"))
        gradient=abs(source[i]-source[j])/np.linalg.norm(mesh.points[ids[i]]-mesh.points[ids[j]],axis=1)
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
    if not explicit and audit["valid"] is False:warn.append("h2_plus_transport")
    s["h2_plus_qssa_valid"]=float(audit["valid"] is True)
    n["H2_plus_qssa"]=np.zeros(len(mesh.points));n["H2_plus_qssa"][ids]=density
    si_in=ledger["Si"]["actual"]
    k3=4.2e-16*.0033*p.pressure/(1+.0033*p.pressure)
    higher=dict(source=DB,scope="Table III/7 first omitted insertion propensity; diagnostic only",
                Si2H6_exhaust_s=s[f"exhaust_particles_{net.gas.index('Si2H6')}"],omitted_insert_s=integral(k3*n["SiH2"][ids]*n["Si2H6"][ids]),
                threshold_fraction=.01)
    # Count positive stoichiometric disappearance once per net event.
    k=net.gas.index("SiH2")
    sink=6.02214076e23*math.fsum(max(net.minus[j][k]-net.plus[j][k],0)*rates[name]
                                 for j,name in enumerate(net.reactions))
    production=rates["pair_wall"]+rates["insert"]
    higher.update(Si2H6_exhaust_Si_fraction=2.*higher["Si2H6_exhaust_s"]/si_in if si_in>0 else None,
                  omitted_insertion_propensity_ratio=3.*higher["omitted_insert_s"]/si_in if si_in>0 else None,
                  omitted_insertion_to_SiH2_loss_ratio=higher["omitted_insert_s"]/sink if sink>0 else None,
                  SiH2_loss_s=sink,pair_wall_fraction=rates["pair_wall"]/production if production else None,
                  pair_wall_source_kind=events["pair_wall"]["source_kind"])
    # De Bleecker et al., PRE 69 (2004), Table III rows 2 and 7.
    # Gross propensities at the solved state, never added to the PDE sink.
    to5=integral(1.6e-16*np.exp(-1250./T)*n["H"][ids]*n["Si2H6"][ids])
    j=net.gas.index("Si2H6")
    ext={name:(net.plus[l][j]-net.minus[l][j])*rates[name]*6.02214076e23
         for l,name in enumerate(net.reactions) if net.plus[l][j]!=net.minus[l][j]}
    produced=math.fsum(v for v in ext.values() if v>0)
    consumed=-math.fsum(v for v in ext.values() if v<0)
    def electronic(ion):
        values=[v for name,v in ext.items() if name.startswith("impact_") and v<0
                and (events[name]["products"].get("e")==2)==ion]
        return -math.fsum(values) if values else None
    entry=-math.fsum(raw["series"]["port_"+str(j)])/net.masses[j]
    exit_rate=higher["Si2H6_exhaust_s"]
    higher.update(formation_s=produced,consumption_s=consumed,net_inlet_s=entry,
                  signed_events_s=ext,electron_ionization_s=electronic(True),electron_neutral_breakup_s=electronic(False),
                  omitted_Si2H5_s=to5,omitted_Si3H8_s=higher["omitted_insert_s"],
                  propensity_to_formation=(to5+higher["omitted_insert_s"])/produced if produced else None,
                  disilane_balance_s=entry+produced-consumed-exit_rate,
                  disilane_balance_relative=abs(entry+produced-consumed-exit_rate)/max(1.,produced+abs(entry)),
                  scope="Table III/2 and III/7 at solved densities; competing propensities, not downstream yields")
    higher["higher_silane_model_incomplete"]=any((higher[k] or 0.)>higher["threshold_fraction"] for k in
            ("Si2H6_exhaust_Si_fraction","omitted_insertion_propensity_ratio","omitted_insertion_to_SiH2_loss_ratio",
             "propensity_to_formation"))
    if higher["higher_silane_model_incomplete"]:warn.append("higher_silane_outflow")
    return dict(reactions=events,ion_mobility_pairs=ions,h2_plus_qssa=audit,higher_silane=higher,
        transport_assumptions=dict(positive_temperature="Tg",
            negative_temperature=p.negative_ion_temperature or "Tg",negative_temperature_unit="K",closure="low-field binary Blanc",
            film_density=dict(value_kg_m3=p.film_density,**provenance("sensitivity_only",COMSOL,"user specified pure-Si thickness convention")),
            pressure_outlet=p.outlet_backflow_policy),
        application=dict(temperature_K=[cold,hot],pressure_Pa=p.pressure,outside=outside,
          missing_range=[k for k,v in events.items() if v["temperature_K"] is None or v["pressure_Pa"] is None]),
        surface_policy=dict(s=p.silyl_sticking,beta=p.silyl_loss,reflection=1.-p.silyl_loss,
            site_density_m2=net.capacities[0],site_source=provenance("synthetic",FIXTURE,"R1 site count"),
            convention="effective s, no vacancy multiplier",branch=p.silyl_non_growth_branch,
            inactive_growth="incident growth channel reflects at non-depositing patches"),
        comparison="blocked_missing_dataset")

AUDIT_VERSION="C4b-2.1/1"


def knudsen(model,mesh,raw):
    """Axiswise maximum one-sided slopes on transport links, no diagonal edges."""
    from .silane import NEUTRALS
    n=raw["nodes"];s=raw["stats"];links=raw["series"]
    ids=np.asarray(mesh.kernel.gas_nodes)
    i,j=(links[k].astype(int) for k in ("link_i","link_j"))
    delta=mesh.points[ids[j]]-mesh.points[ids[i]]
    dist=np.linalg.norm(delta,axis=1)
    if not np.all((links["link_weight"]>0)&(dist>0)):raise ValueError("Invalid transport link")
    axis=np.argmax(abs(delta),axis=1)
    total=sum(n[k][ids] for k in NEUTRALS)
    T=n["Tg"][ids]
    lam=KB*T/(math.sqrt(2.)*3.e-19*model.parameters.pressure)
    fields={"gap":lam/model.geometry.gap,"inlet":lam/model.geometry.inlet_height}
    undefined={}
    for k,u in (("rho",n["rho"][ids]),("T",T),("SiH4",n["SiH4"][ids]/total),
                ("SiH3",n["SiH3"][ids]/total)):
        grad=np.zeros((len(ids),2))
        slope=abs(u[j]-u[i])/dist
        for node in (i,j):np.maximum.at(grad,(node,axis),slope)
        magnitude=np.linalg.norm(grad,axis=1)
        fields[k]=np.divide(lam*magnitude,u,out=np.zeros_like(T),where=u>0)
        invalid=(u<=0)&(magnitude>0)
        if invalid.any():
            undefined[k]=int(invalid.sum())
            mask=n["Kn_"+k+"_undefined"]=np.zeros(len(mesh.points))
            mask[ids]=invalid
    report=dict(cross_section_m2=3.e-19,inlet_height_m=model.geometry.inlet_height,
                gap_m=model.geometry.gap,undefined=undefined,maxima={})
    n["mean_free_path"]=np.zeros(len(mesh.points));n["mean_free_path"][ids]=lam
    for key,u in fields.items():
        n["Kn_"+key]=np.zeros(len(mesh.points));n["Kn_"+key][ids]=u
        report["maxima"][key]=None if key in undefined else float(max(u))
        if key not in undefined:s["Kn_"+key+"_max"]=float(max(u))
    peak=max(float(max(u)) for u in fields.values())
    flag=("knudsen_invalid" if undefined or peak>=1 else "knudsen_transition" if peak>=.1
          else "knudsen_slip" if peak>=.01 else None)
    if flag:raw["warnings"].append(flag)
    if s["gas_re"]>5 and "flow_inertia" not in raw["warnings"]:raw["warnings"].append("flow_inertia")
    return report|dict(warning=flag)


def channel_audit(audit,net,cache,s):
    # Use precisely the solver columns, including the two split H2+ slots.
    energy={}
    mapped={}
    for j,ev in enumerate(net.reactions):
        if not ev.startswith(("impact_","silane_","Ar_","qssa_")):continue
        w=s["impact_loss_W_"+str(j)]
        mapped[ev]=w
        name=cache.event_keys[j]
        if not cache.general and name.startswith("Ar/"):
            # Legacy tables only expose the combined Ar loss. There is
            # no per-threshold value in that closure.
            mapped[ev]=None
            continue
        energy[name]=energy.get(name,0.)+w
    for name in cache.targets:
        for kind in ("excitation","attachment"):
            key=kind+"_W_"+name
            if key in s:energy[name+"/"+kind+"_group"]=s[key]
    if not cache.general:
        energy["Ar/combined_inelastic"]=energy.pop("Ar/excitation_group")
    energy["recombination"]=s["cost_recombination_W"]
    gross=audit["gross_electronic_loss_W"]
    audit.update(audit_version=AUDIT_VERSION,channels_W=energy,impact_threshold_W=mapped,
                 secondary_available_W={k:v["secondary_available_W"] for k,v in audit["qssa"].items()},
                 loss_scope="Threshold and kinetic loss; QSSA secondary release is not added to electron loss",
                 unmodeled=["H2 dissociation"] if not cache.h2_dissociation else [],
                 channel_balance=abs(math.fsum(energy.values())-gross)/max(1.,abs(gross)))
    if audit["explicit_h2"]:
        audit["explicit_h2"].update(incident_kinetic_W=s["H2_plus_wall_kinetic_W"],
            electrode_charge_C_s=EV*s["H2_plus_wall_s"])
    group_channels(audit,cache.loss_roles)
    rates=audit["reactions"]
    metastable=[mapped[k] for k,j in zip(net.reactions,net.plus)
                if k in mapped and j[net.gas.index("Ar_meta")] and mapped[k] is not None]
    audit["surface_and_excitation"]=dict(
        Ar_meta_channels_W=math.fsum(metastable) if metastable else None,
        Ar_other_excitation_W=energy.get("Ar/excitation_group"),radiative_fraction=None,
        wall_neutralization_available_W={k:-row["chemical_W"] for k,row in rates.items() if k.startswith("wall_")},
        film_reaction_available_W={k:(-rates[k]["chemical_W"] if k in rates else None) for k in net.reactions
                                    if k.startswith(("grow_","retain_"))},
        H_recombination_available_W=None,
        note="298 K formation differences. Surface H binding, film H enthalpy and accommodation are unresolved.")


def group_channels(audit,loss_roles):
    energy=audit['channels_W']
    # These are views of the exclusive ledger, never extra heat sources.
    def subtotal(ids):
        return math.fsum(energy[k] for k in ids) if ids else None
    groups={}
    for target in ("Ar","H2","SiH4"):
        for category in ("excitation","ionization","attachment","dissociation"):
            keys=[]
            for key in energy:
                if not key.startswith(target+"/"):continue
                kind=loss_roles.get(key)
                if key.endswith("_group"):kind=key.split("/")[-1][:-6]
                if kind==category:keys.append(key)
            groups[target+"_"+category]=subtotal(keys)
    audit["grouped_W"]=groups
    audit["grouped_scope"]="Non-additive views of channels_W, null if not resolved; split QSSA ionization appears once"
