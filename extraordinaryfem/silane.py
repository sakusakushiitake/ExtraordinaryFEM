"""R1 topology with synthetic electron/ion, volume and wall data.

All constants except the bundled IAA Ar cross sections are test inputs.
This fixture models transport and conservation, not calibrated PECVD.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from .chem_model import Chemistry, Species, Reaction, AMU
from .collision_data import (CollisionCatalogue, BranchMap, CollisionDataset, CollisionChannel, ProductBranch,
                             Block, DIGEST, builtin)
from .local_rates import AdaptiveMomentCache, RateState, _curve, _digest
from .chemistry import KB, ME, EV
from .pecvd import Feed, uniformity

IONS=("Ar_plus","SiH3_plus","SiH2_plus","H3_plus","SiH3_minus")
NEUTRALS=("Ar","Ar_meta","SiH4","SiH3","SiH2","SiH","H2","H","Si2H6")
SPECIES=("ne",*IONS,*NEUTRALS)
class SpeciesLayout:
    """Canonical compiled R1 order. Bind by name across archives and grids."""
    def __init__(self,p):
        self.explicit=p.h2_plus_model=="explicit"
        self.positive=IONS[:-1]+(("H2_plus",) if self.explicit else ())
        self.negative=IONS[-1:]
        self.ions=self.positive+self.negative
        self.gas=("e",*self.ions,*NEUTRALS)
        self.fields=("ne",*self.gas[1:])
        self.indices={name:j for j,name in enumerate(self.gas)}
        self.neutral=tuple(self.indices[name] for name in NEUTRALS)
        self.growth={key:"growth_"+str(self.indices[key]) for key in ("SiH3","SiH2","SiH")}

    def y(self,k):
        return "Y"+str(self.indices[k])

    def validate(self,net):
        if net.gas!=self.gas or net.surface!=("vacant","H_ads") or net.solid not in (("Si_bulk",),("Si_bulk","H_bulk")):
            raise ValueError("Compiled gas/site/solid layout differs from R1")


EXCLUDED=["H2+, H+, SiH+, SiH2-: no validated partial cross sections or QSSA closure",
          "Higher silanes beyond disilane and particle nucleation: outside R1",
          "Secondary emission, bias and port ion collection: unbiased screened ports",
          "Spectator inelastic channels: synthetic elastic-family closure"]
SOURCE="R1 synthetic numerical fixture"
# Synthetic threshold, multiplicity, products (including outgoing electrons).
EVENTS=[(13.,2,dict(e=2,SiH3_plus=1,H=1)),(15.,2,dict(e=2,SiH2_plus=1,H2=1)),
        (8.,1,dict(e=1,SiH3=1,H=1)),(9.,1,dict(e=1,SiH2=1,H2=1)),
        (5.,0,dict(SiH3_minus=1,H=1))]


def mechanism(*,deposition=1.,sites=True,dissociation=1.):
    si=lambda h:dict(Si=1,H=h)
    atoms=[{},dict(Ar=1),si(3),si(2),dict(H=3),si(3),
           dict(Ar=1),dict(Ar=1),si(4),si(3),si(2),si(1),dict(H=2),dict(H=1),dict(Si=2,H=6)]
    species=[Species(id=name,composition=comp,charge=z,cv_kb=3. if "Si" in name else 2.5 if name=="H2" else 1.5)
             for name,comp,z in zip(("e",*SPECIES[1:]),atoms,[-1,1,1,1,1,-1]+[0]*9)]
    species.extend([Species(id="vacant",display_name="*",phase="surface",occupancy={"s":1}),
                    Species(id="H_ads",display_name="H*",phase="surface",composition={"H":1},occupancy={"s":1}),
                    Species(id="Si_bulk",display_name="Si(b)",phase="solid",composition={"Si":1})])
    reactions=[]
    def add(name,left,right,rate,**kwargs):
        reactions.append(Reaction(id=name,reactants=left,products=right,prefactor=rate,source=SOURCE,**kwargs))
    for j in (8,9,31):
        add(f"Ar_{j}",dict(e=1,Ar=1),dict(e=2,Ar_plus=1) if j==31 else dict(e=1,Ar_meta=1),
            1.,temperature="electron",moment=f"k/Ar/{j}")
    for j,(_,_,products) in enumerate(EVENTS,1):
        add(f"silane_{j}",dict(e=1,SiH4=1),products,dissociation if j in (3,4) else 1.,temperature="electron",moment=f"k/SiH4/{j}")
    add("quench",dict(Ar_meta=1),dict(Ar=1),1.e4)
    add("transfer",dict(SiH3_plus=1,H2=1),dict(H3_plus=1,SiH2=1),1.e-17)
    add("insert",dict(SiH2=1,SiH4=1),dict(Si2H6=1),1.e-21)
    add("crack",dict(Si2H6=1),dict(SiH3=2),.3)
    add("abstraction",dict(SiH2=1,H=1),dict(SiH=1,H2=1),1.e-20)
    add("detach",dict(SiH3_minus=1,H=1),dict(SiH4=1,e=1),1.e-16)
    products=[dict(Ar=1),dict(SiH3=1),dict(SiH2=1),dict(H2=1,H=1),dict(SiH3=1)]
    for ion,prod in zip(IONS,products):
        z=-1 if ion.endswith("minus") else 1
        add("wall_"+ion,{ion:1},prod,1.,location="surface",incident=ion,external_flux=True,
            event="neutralization",electrode=z)
        if z>0:
            dest=prod.copy()
            dest["SiH3"]=1+dest.get("SiH3",0)
            add("mutual_"+ion,{ion:1,"SiH3_minus":1},dest,1.e-13)
    add("absorb",dict(e=1),{},1.,location="surface",incident="e",external_flux=True,
        event="neutralization",electrode=-1)
    add("meta_wall",dict(Ar_meta=1),dict(Ar=1),.05,location="surface",incident="Ar_meta")
    add("H_in",dict(H=1,vacant=1),dict(H_ads=1),.0003*sites,location="surface",incident="H")
    add("H_out",dict(H=1,H_ads=1),dict(H2=1,vacant=1),.0006*sites,location="surface",incident="H")
    add("thermal",dict(H_ads=1),dict(vacant=1,H=1),2.e18,location="surface",temperature="wall",
        event="thermal_desorption",desorption=True,exponent=.5)
    for ion in IONS[:4]:
        add("assist_"+ion,{ion:1,"H_ads":1},{ion:1,"H":1,"vacant":1},.03*sites,
            location="surface",event="impact_assisted",incident=ion,external_flux=True,impact_energy_reference=10.)
    for k,prod,prob in (("SiH3",dict(Si_bulk=1,H2=1,H_ads=1),.00012),
                        ("SiH2",dict(Si_bulk=1,H2=1,vacant=1),.0002),
                        ("SiH",dict(Si_bulk=1,H_ads=1),.0002)):
        add("grow_"+k,{k:1,"vacant":1},prod,prob*deposition,location="surface",incident=k,event="incorporation")
    return Chemistry(elements={"Ar":39.948,"Si":28.,"H":1.008},species=species,reactions=reactions,sites={"s":6.e18})


def synthetic_dataset(distinct=False,*,qssa=False):
    channels=[];blocks=[]
    for target in NEUTRALS[1:]:
        rows=[(0.,1,None)]+(EVENTS if target=="SiH4" else [])
        if distinct and target in ("H2","SiH3","Si2H6"):
            rows.append(({"H2":.5,"SiH3":2.5,"Si2H6":1.}[target],1,None))
        if qssa and target=="H2":
            # Analytic CI fixture, not a measured ionization cross section.
            rows.append((15.43,2,dict(e=2,H2_plus=1)))
        for j,(eth,m,prod) in enumerate(rows):
            kind="ELASTIC" if not j else {2:"IONIZATION",1:"EXCITATION",0:"ATTACHMENT"}[m]
            u=np.arange(0.,241.)
            if not j:
                sigma=6.e-20/(1.+u/120.)
                if distinct:
                    index=NEUTRALS.index(target)
                    sigma=sigma*(.78+.05*index+.07*np.exp(-u/(index+1)))
            elif target!="SiH4":
                t=np.maximum(u/eth-1.,0.)
                sigma=(2.e-22 if m==1 else 2.e-20)*t/(1.+t)**2
            else:
                t=np.maximum(u/eth-1.,0.)
                sigma=1.e-20*[0.,1.6,.6,.38,.14,.018][j]*t/(1+t)**2
                if not m:sigma*=np.exp(-((u-7.)/3.)**2)
            channels.append(CollisionChannel(id=f"{target}/{j}",target=target,block=j,kind=kind,
                 threshold_ev=eth,source=SOURCE,energy_partition="kinetic" if not m else "equal" if m==2 else "threshold",
                 inclusion="partial" if m==2 else "exclusive",energy_ev=[eth,240.] if prod else [],
                 branches=[ProductBranch(products=prod,probability=[1.,1.])] if prod else []))
            if distinct and target=="SiH4" and j==3:
                channels[-1]=CollisionChannel.model_validate(channels[-1].model_dump()|dict(
                    energy_ev=[eth,20.,240.],branches=[
                    ProductBranch(products=prod,probability=[1.,.9,.8]),
                    ProductBranch(products=dict(e=1,SiH2=1,H2=1),probability=[0.,.1,.2])]))
            samples="\n".join(f"{x:g} {y:.16e}" for x,y in zip(u,sigma))
            blocks.append(f"{kind}\n{target}\n{eth}\nPARAM.: Eth={eth} eV\n-----\n{samples}\n-----\n")
    raw="".join(blocks).encode()
    return CollisionDataset(dataset_id="R1-QSSA-CI" if qssa else "R1-distinct" if distinct else "R1-synthetic",version="1",source=SOURCE,license="project numerical fixture",
        origin="synthetic_ci",sha256=hashlib.sha256(raw).hexdigest(),channels=channels),raw


def collision_library(net,local,distinct=False,*,physical=False,bins=480):
    manifest,raw=synthetic_dataset(distinct,qssa=physical)
    if local is None:
        digest,rows=manifest.compile(net).verify(raw,with_levels=True)
    else:
        manifest,path=local
        digest,rows=manifest.register_local(path,net,with_levels=True)
    cat=CollisionCatalogue(manifest,rows,net,bins=bins)
    actual={c.target for c in manifest.channels}
    if actual-set(NEUTRALS) or set(NEUTRALS[1:])-actual:raise ValueError("Incomplete R1 neutral catalogue")
    if "Ar" not in actual:
        cat.blocks[:0]=builtin(("Ar",))
        cat.products.update({"Ar/8":dict(e=1,Ar_meta=1),"Ar/9":dict(e=1,Ar_meta=1),"Ar/31":dict(e=2,Ar_plus=1)})
    # Use exact two-statistic compression only on the original verified
    # family. External catalogues may differ in shape and reaction count.
    legacy,_=synthetic_dataset()
    exact=(manifest.sha256==legacy.sha256 and manifest.channels==legacy.channels)
    meta=dict(sha256=manifest.sha256,manifest_digest=digest,source=manifest.source,
              origin=manifest.origin,version=manifest.version,license=manifest.license,
              dataset_id=manifest.dataset_id,doi=manifest.doi,Ar_sha256=DIGEST if "Ar" not in actual else manifest.sha256)
    if not exact:meta["products"]=cat.products
    return cat.blocks,meta


def compile_catalogue(model,library):
    # Rebuild the volume impact section with one conservative event per
    # energy-dependent product branch. Keep original wall/heavy chemistry.
    reactions=[]
    for i,(key,products) in enumerate(library["products"].items()):
        target=key.split("/")[0]
        reactions.append(Reaction(id=f"impact_{i}",reactants={"e":1,target:1},products=products,
             prefactor=1.,temperature="electron",moment="k/"+key,source=library["manifest_digest"]))
    model.reactions=reactions+[r for r in model.reactions if not r.moment]
    return model.compile()


class SilaneCache(AdaptiveMomentCache):
    """Three active partners initially. After promotion, the identical
    spectator elastic curves need only sum(x) and sum(x/m), exactly,
    including recoil. Full witnesses never use this transformation.
    """
    def __init__(self,p,net,blocks,source,catalogue=None):
        self.p=p
        self.net=net
        self.masses={k:net.masses[net.gas.index(k)]/AMU for k in NEUTRALS}
        fields=np.geomspace(.85,720.,156)
        if p.r1_min_field_td<fields[0]:
            # Extend by forward evaluations, retaining every baseline knot.
            count=math.ceil(math.log(fields[0]/p.r1_min_field_td)/math.log(fields[1]/fields[0]))
            fields=np.r_[np.geomspace(p.r1_min_field_td,fields[0],count+1)[:-1],fields]
        super().__init__(NEUTRALS,fields,bins=p.energy_cells,max_ev=120.,blocks=blocks,
            source_hash=source,mechanism_hash=net.digest,masses=self.masses,recoil=True)
        self.keys=("field_td","mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N",
                   "recoil_energy_N","ionization_N","attachment_N","loss/Ar","loss/SiH4/5",
                   "k/Ar/8","k/Ar/9","k/Ar/31",*(f"k/SiH4/{j}" for j in range(1,6)))
        self.linear=[3,4]
        self.general=catalogue is not None
        self.threshold_by_id={f"{b.target}/{b.index}":b.threshold for b in self.blocks
            if b.multiplicity and b.threshold>0 and
            (f"{b.target}/{b.index}" in catalogue if self.general else b.target=="SiH4")}
        self.depth=0
        self.extra=[]
        self.aggregates={}
        self.stoich={}
        if self.general:
            self.kernel_targets=[]
            self.threshold=[]
            keys=["field_td","mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N",
                  "recoil_energy_N","ionization_N","attachment_N"]
            lookup={f"{b.target}/{b.index}":b for b in self.blocks}
            for name in catalogue:
                b=lookup[name]
                keys.append("k/"+name)
                self.threshold.append(b.threshold if b.multiplicity else 0.)
                self.kernel_targets.append(net.gas.index(b.target))
            for name,b in lookup.items():
                if b.kind in ("ELASTIC","EFFECTIVE"):continue
                self.stoich[name]=b.multiplicity
                if b.multiplicity==0 or name not in catalogue:
                    group=("unassigned/" if b.multiplicity else "attachment/")+b.target
                    self.aggregates.setdefault(group,[]).append(name)
            self.keys=tuple(keys+sorted(self.aggregates))
        else:
            self.stoich={"Ar/31":2,"SiH4/1":2,"SiH4/2":2,"SiH4/5":0}
        self.model_key=_digest([self.model_key,p.pressure,p.microwave_frequency,self.keys])
        self.axes=[np.unique(np.r_[0.,.005,.01,.025,.05,np.linspace(.1,1.,19)]),
                   np.unique(np.r_[0.,.01,.025,.05,np.linspace(.1,1.,19)]),
                   [100.,200.,250.,300.,350.,425.,550.,700.,900.,1250.,1700.,2500.,5000.]]
        if self.general:self.axes[2]=[100.,200.,250.,300.,325.,350.,400.,450.,550.,700.,900.,1250.,1700.,2500.,5000.]
        self.promoted=False
        self.active_partners=["Ar","SiH4","H2"]
        self.promote_next=[]
        self.history=[]

    def promote(self):
        if self.general:
            new=self.promote_next or [k for k in NEUTRALS if k not in self.active_partners]
            for k in new:
                if k not in self.active_partners:
                    self.active_partners.append(k)
                    self.extra.append(k)
                    self.axes.append([0.,.02,.05,.1,.2,.35,.5,.75,1.])
            self.promote_next=[]
        else:
            if self.promoted:return
            self.axes.append([1./self.masses["Si2H6"],.08,.20,.40,.60,.80,1./self.masses["H"]])
            self.active_partners=list(self.targets)
        self.promoted=True
        self.stats["promotions"]=self.stats.get("promotions",0)+1
        self.witness.clear()

    def state(self,point,te):
        ar,si,t,*inverse=point
        x=dict.fromkeys(self.targets,0.)
        x.update(Ar=ar,SiH4=(1.-ar)*si)
        rest=(1.-ar)*(1.-si)
        if self.general:
            for name,part in zip(self.extra,inverse,strict=True):
                x[name]=rest*part
                rest*=1.-part
            x["H2"]=rest
        elif inverse:
            lo=1./self.masses["Si2H6"];hi=1./self.masses["H"]
            f=(inverse[0]-lo)/(hi-lo)
            if not lo<=inverse[0]<=hi:raise ValueError("Invalid reduced recoil coordinate")
            x.update(H=f*rest,Si2H6=(1-f)*rest)
        else:x.update(H2=rest)
        return self.full_state(x,t,te)

    def full_state(self,x,t,te):
        N=self.p.pressure/(KB*t)
        return RateState(tuple(x[k] for k in self.targets),t,N,2.*math.pi*self.p.microwave_frequency/N,te)

    def record(self,gas,td,retain=False):
        row,raw=self._record(gas,td,self._options_off,retain)
        if self.general:
            for key,ids in self.aggregates.items():
                row[key]=math.fsum(raw["costs"][i] for i in ids)
        else:row["loss/Ar"]=math.fsum(v for k,v in raw["costs"].items() if k.startswith("Ar/"))
        return row,raw

    _options_off={"coulomb":"off","electron_density":0.,"ion_z2_density":None}

    def build(self,key,lo,hi,current):
        point=key[1]
        gas=self._gas(self.state(point,lo))
        rows={};by_log={};calls=0
        grid=self.fields if self.depth==0 else np.geomspace(self.fields[0],self.fields[-1],
                                                           (len(self.fields)-1)*2**self.depth+1)
        # Retain original Td knots exactly (including the 4A2 oracle).
        # BranchMap also evaluates intermediate log-field extrema.
        def forward(td):
            nonlocal calls
            z=math.log(td)
            if z in by_log:return by_log[z]
            calls+=1
            try:r,a=self.record(gas,td)
            except ValueError as exc:
                if "closure_invalid" not in str(exc) and "cutoff" not in str(exc):raise
                return dict(status=str(exc))
            t=a["temperature"]
            rows[z]=(t,r)
            return dict(status="ok",temperature=t)
        scanned=[]
        for td in grid:
            z=math.log(td)
            sample=forward(td);by_log[math.log(math.exp(z))]=sample
            scanned.append(td)
            if sample.get("temperature",0.)>7.5 or "cutoff" in sample["status"]:break
        branch=BranchMap(forward,scanned)
        if not branch.arcs:raise ValueError("closure_invalid: no connected arc")
        arc=branch.arcs[-1]
        signs=tuple(1 if a[-1][1]>a[0][1] else -1 for a in branch.arcs)
        if signs[-1]!=1:raise ValueError("branch_conflict: no increasing high-field arc")
        # Never interpolate across a discontinuity or past the last fold.
        table={}
        for z,t in arc:
            if z not in rows:
                # Rounded exp(log(E)) may own the cached field.
                near=min(rows,key=lambda x:abs(x-z))
                if abs(near-z)>1.e-12:raise ValueError("Missing branch knot")
                z=near
            table[t]=rows[z][1]
        if not min(table)<=lo<=hi<=max(table):
            raise ValueError(f"closure_invalid: requested {lo}..{hi}, valid hot arc {min(table)}..{max(table)}")
        info=(signs,len(branch.folds),min(table),max(table),arc[0][0],arc[-1][0],
              tuple((v["field_td"],v["value"]) for v in branch.folds),len(branch.invalid))
        # Large fixed-trace gradients can require thousands of vertices.
        # Retain the complete branch signature, but only the exact knots
        # bracketing the requested Newton interval and a guard band. Any
        # later interval expansion goes through _publish, never extrapolation.
        if self.p.chemistry_profile=="r1_physical" and self.p.inlet_bc=="fixed_mole_fraction" and self.stats["rejected_steps"]:
            ts=sorted(table)
            margin=.20 if self.stats["rejected_steps"]>=2 else .8
            start=max(0,int(np.searchsorted(ts,lo-margin))-1)
            stop=min(len(ts),int(np.searchsorted(ts,hi+margin))+2)
            table={v:table[v] for v in ts[start:stop]}
        return _curve(table,self.keys),calls,info

    def prepare_icp(self,requests):
        start=perf_counter()
        bounds={tuple(x[:-2]):x[-2:] for x in requests}
        self.stats["temporary_peak_bytes"]=max(self.stats.get("temporary_peak_bytes",0),1024*len(bounds))
        self.stats["seconds_cache_bounds"]=self.stats.get("seconds_cache_bounds",0.)+(perf_counter()-start)
        self.active=self._publish(self.axes,bounds)
        start=perf_counter()
        for key,(lo,hi) in bounds.items():
            signs,count,t0,t1,z0,z1,folds,bad=self.topology[0,key]
            if not (signs[-1]==1 and t0<=lo<=hi<=t1 and z0<z1):
                raise ValueError("branch_conflict: unreachable hot arc")
        self.stats["request_peak_vertices"]=max(len(bounds),self.stats.get("request_peak_vertices",0))
        self.stats["folded_vertices"]=sum(bool(v[1]) for v in self.topology.values())
        self.stats["invalid_field_samples"]=sum(v[-1] for v in self.topology.values())
        self.stats["seconds_cache_topology"]=self.stats.get("seconds_cache_topology",0.)+(perf_counter()-start)
        return self.active

    def solve_witness(self,state,td,slope):
        # Independent inversion, with an explicit bracket on the hot arc
        # whenever the local Newton update cannot establish its orientation.
        gas=self._gas(state)
        t=state.Te
        for _ in range(12):
            try:r,b=self.record(gas,td)
            except ValueError:break
            self.stats["direct_solves"]+=1
            if abs(b["temperature"]-t)<1.e-9*t:
                delta=td*1.e-5
                plus=gas.direct(td+delta,channels=False)
                self.stats["direct_solves"]+=1
                if plus["status"]=="ok" and plus["temperature"]>b["temperature"]:return r,gas
                break
            candidate=td+slope*(t-b["temperature"])
            if not .7*td<candidate<1.3*td:break
            td=candidate
        def forward(v):
            self.stats["direct_solves"]+=1
            return gas.direct(v,channels=False)
        graph=BranchMap(forward,self.fields)
        if not graph.arcs:raise ValueError("closure_invalid: witness arc missing")
        roots=graph.roots(t,len(graph.arcs)-1)
        if len(roots["candidates"])!=1:raise ValueError("branch_conflict: full witness")
        self.stats["direct_solves"]+=1
        return self.record(gas,roots["candidates"][0]["field_td"])[0],gas

    def indicators(self,gas,full,row):
        mt={k:np.zeros_like(gas.u) for k in self.targets}
        for j,_,_,sigma in gas.mcc:mt[gas.targets[j]]+=sigma
        loss=dict.fromkeys(self.targets,0.)
        growth=loss.copy()
        for name,m in self.stoich.items():
            k=name.split("/")[0]
            loss[k]+=abs(row["loss/"+name])*full[k]
            if m!=1:growth[k]+=row["k/"+name]*full[k]
        low=gas.u<=2.
        for k in self.targets:
            impact=full[k]*mt[k]/np.maximum(1.e-35,gas.mt)
            scores=(float(impact.max()),float(impact[low].max()),
                    loss[k]/(sum(loss.values())+1.e-21),growth[k]/(sum(growth.values())+1.e-21))
            self.indicator[k]=[max(a,b) for a,b in zip(self.indicator[k],scores)]

    def compare(self,left,right,full):
        def ac(r):return complex(r["mobility_ac_real_N"],r["mobility_ac_imag_N"])
        def impact(row,sign):
            return math.fsum(full[k.split("/")[0]]*row["k/"+k] for k,m in self.stoich.items() if m==sign)
        for name in ("mobility","diffusion"):
            k=name+"_N"
            yield name,k,left[k],right[k],.01,None
        yield "conductivity","complex",ac(left),ac(right),.01,None
        keys=["recoil_energy_N",*(self.aggregates.keys() if self.general else ["loss/Ar","loss/SiH4/5"])]
        for k in keys:yield "loss",k,left[k],right[k],.02,None
        rates={k:full[k.split("/")[1]]*right[k] for k in self.keys if k.startswith("k/")}
        for k,v in rates.items():
            if not full[k.split("/")[1]]:continue
            major=v>=.01*sum(rates.values())
            yield ("major" if major else "trace"),k,left[k],right[k],(.02 if major else .05),None
        ki,ka,ri,ra=impact(left,2),impact(left,0),impact(right,2),impact(right,0)
        yield "major","ionization",ki,ri,.02,None
        yield "major","attachment",ka,ra,.02,None
        yield "growth","net",ki-ka,ri-ra,.01,ri+ra+1.e-21
        for k in self.targets:
            if not full[k]:continue
            assigned=[name for name in self.threshold_by_id if name.startswith(k+"/")]
            if assigned:
                def cost(row):
                    return math.fsum(row["k/"+name]*self.threshold_by_id[name] for name in assigned)
                yield "loss","threshold/"+k,cost(left),cost(right),.02,None

    def inspect(self,raw,mesh):
        """Witness on the full nine-target composition, including dropped partners."""
        ids=np.asarray(mesh.kernel.gas_nodes)
        nodes=raw["nodes"]
        te=nodes["Te"][ids];tg=nodes["Tg"][ids];ne=nodes["ne"][ids]
        n={k:nodes[k][ids] for k in self.targets}
        spectator=[k for k in NEUTRALS if k not in ("Ar","SiH4")]
        rest=sum(n[k] for k in spectator)
        total=n["Ar"]+(n["SiH4"]+rest)
        points=[n["Ar"]/total,np.divide(n["SiH4"],n["SiH4"]+rest,out=np.zeros_like(rest),where=(n["SiH4"]+rest)>0),tg]
        # Bound the omitted momentum fraction over the complete energy grid
        # with the identical spectator momentum kernel. Omitted spectators
        # have no changing-electron events in the R1 test catalogue.
        omitted=sum(n[k] for k in spectator if k!="H2")/total
        elastic=next(b for b in self.blocks if b.target=="H2" and b.kind in ("ELASTIC","EFFECTIVE"))
        ar=next(b for b in self.blocks if b.target=="Ar" and b.kind in ("ELASTIC","EFFECTIVE"))
        ratio_min=np.min(np.interp(elastic.energy,ar.energy,ar.sigma)/elastic.sigma)
        frac_ar=n["Ar"]/total
        contribution=omitted/((1.-frac_ar)+frac_ar*ratio_min)
        if self.general:
            tail=list(spectator)
            for k in self.extra:
                amount=sum(n[j] for j in tail)
                points.append(np.divide(n[k],amount,out=np.zeros_like(rest),where=amount>0))
                tail.remove(k)
        elif self.promoted:
            moment=sum(n[k]*AMU/self.net.masses[self.net.gas.index(k)] for k in spectator)
            points.append(np.divide(moment,rest,out=np.full_like(rest,1./self.masses["H2"]),where=rest>0))
        self.stats["omitted_fraction_max"]=float(omitted.max())
        self.stats["promotion_indicator"]=float(contribution.max())

        point=np.stack(points,axis=1)
        V=np.asarray(mesh.kernel.volumes)
        frac={k:a/total for k,a in n.items()}
        regions={};knots={}
        ion=np.empty_like(te);att=np.empty_like(te)
        w=np.stack((V/V.sum(),V*ne/(V@ne)),axis=1)
        for i,(x,t) in enumerate(zip(point,te)):
            support=self.active.weights(x,t)
            vertices=tuple(dict.fromkeys(tuple(q) for q,_,_ in support))
            key=(vertices,math.floor(8*math.log(t)))
            if key not in regions:
                arcs=[self.topology[0,v] for v in vertices]
                # Correspondence from the hot end is unambiguous only if
                # all supporting arcs have a common field interval.
                if max(a[4] for a in arcs)>=min(a[5] for a in arcs):
                    self.stats["branch_conflicts"]+=1
                    raise ValueError("branch_conflict: disjoint vertex field intervals")
                regions[key]=i
            approx=self.active.evaluate(x,t,0,False)
            def production(m):
                return ne[i]*math.fsum(n[k.split("/")[0]][i]*approx["k/"+k]
                                       for k,v in self.stoich.items() if v==m)
            ion[i]=production(2)
            att[i]=production(0)
            for v,j,weight in support:
                knots.setdefault((tuple(v),j),np.zeros(2))[:]+=w[i]*weight
        tri=mesh.triangles[mesh.material==0]
        edges=np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]]))
        ix=np.full(len(mesh.points),-1,int);ix[ids]=np.arange(len(ids))
        i,j=ix[edges].T
        ratio=np.divide(n["SiH3"],n["SiH2"],out=np.zeros_like(te),where=n["SiH2"]>0.)
        index=np.argmax(abs(ratio[i]-ratio[j])/np.linalg.norm(mesh.points[ids[i]]-mesh.points[ids[j]],axis=1))
        s=raw["surface"]
        peak=np.argmax(s["deposition_rate"])
        distance=np.linalg.norm(mesh.points[ids]-[s["r"][peak],s["z"][peak]],axis=1)
        tags=dict(omitted_min=omitted.argmin(),omitted_max=omitted.argmax(),ionization=ion.argmax(),
                  attachment=att.argmax(),deposition=distance.argmin(),gradient_a=i[index],gradient_b=j[index],
                  front=np.argmin(abs(nodes["alpha"][ids]-1)),cold=te.argmin(),hot=te.argmax())
        for k in spectator:tags["peak_"+k]=frac[k].argmax()
        self.witness_nodes={k:int(ids[a]) for k,a in tags.items()}
        query=sorted(set(regions.values())|set(tags.values()))
        self.stats["temporary_peak_bytes"]=max(self.stats.get("temporary_peak_bytes",0),
            1024*self.stats["request_peak_vertices"]+sum(v.nbytes for v in (point,w,ion,att,edges,i,j,ix,ratio,omitted,contribution,distance)))
        if self.stats["temporary_peak_bytes"]>self.budget["temporary"]:raise MemoryError("C2 witness workspace")
        self.stats.update(witness_checks=0,witness_regions=len(query),witness_simplexes=len(regions))
        self.worst=None
        self.failures=[]
        self.failure_channels=set()
        errors=dict(mobility=0.,diffusion=0.,conductivity=0.,major=0.,trace=0.,loss=0.,growth=0.)
        pairs=("interpolation","reduction","total")
        peaks={k:dict.fromkeys(errors,0.) for k in pairs}
        self.indicator={k:[0.]*4 for k in self.targets}
        start=perf_counter()
        bad_reduction=False
        for i in query:
            x,t=point[i],te[i]
            full={k:float(frac[k][i]) for k in self.targets}
            state=self.full_state(full,tg[i],t)
            approx=self.active.evaluate(x,t,0,False)
            td=approx["field_td"]
            slope=self.active.evaluate(x,t,0,True)["field_td"]
            ref,gas=self.solve_witness(state,td,slope)
            reduced,_=self.solve_witness(self.state(x,t),td,slope)
            self.indicators(gas,full,ref)
            for pair,A,B in zip(pairs,(approx,reduced,approx),(reduced,ref,ref)):
                for group,key,used,exact,limit,den in self.compare(A,B,full):
                    err=abs(used-exact)/(max(1.e-21,abs(exact)) if den is None else den)
                    if not np.isfinite(err):raise ValueError("Nonfinite full witness")
                    peaks[pair][group]=max(err,peaks[pair][group])
                    errors[group]=max(err,errors[group])
                    if err>limit:
                        if pair=="reduction":bad_reduction=True
                        self.failures.append(x)
                        self.failure_channels.add(key)
                    if not self.worst or err>self.worst["error"]:
                        def actual(a):return [a.real,a.imag] if isinstance(a,complex) else float(a)
                        self.worst=dict(category=group,channel=key,error=float(err),node=int(ids[i]),pair=pair,
                            rz_m=mesh.points[ids[i]].tolist(),composition=full,Te=float(t),Tg=float(tg[i]),
                            reference=actual(exact),candidate=actual(used))
            self.stats["witness_checks"]+=1
        self.stats.update({"witness_"+k+"_error":float(v) for k,v in errors.items()})
        self.stats["seconds_direct"]+=perf_counter()-start
        self.promote_next=[k for k in NEUTRALS if k not in self.active_partners and
                           (max(self.indicator[k][:3])>.005 or self.indicator[k][3]>.01)]
        if bad_reduction and not self.promote_next:
            inactive=[k for k in self.targets if k not in self.active_partners]
            if inactive:self.promote_next=[max(inactive,key=lambda k:max(self.indicator[k]))]
        self.history.append(dict(pairs=peaks,worst=self.worst,scores=self.indicator,
                                 active=list(self.active_partners),promote=self.promote_next))
        if self.promote_next:return "promote"
        if self.failures:return "refine"
        self.knots=knots
        self.mean=w.T@te
        return "ok"

    def refine(self):
        for dim,axis in enumerate(self.axes):
            cuts=set()
            for x in self.failures:
                j=np.searchsorted(axis,x[dim])
                if j and j<len(axis) and axis[j]!=x[dim]:cuts.add(.5*(axis[j]+axis[j-1]))
            if cuts:self.axes[dim]=np.unique(np.r_[axis,sorted(cuts)])
        # Sparse high-dimensional traces: first refine the simplex alone
        # when recoil is the only failing quantity. Do not quadruple every
        # curve for a composition error. Full three-way tests still apply.
        trace_recoil=(self.p.chemistry_profile=="r1_physical" and self.p.inlet_bc=="fixed_mole_fraction"
                      and self.failure_channels=={"recoil_energy_N"} and self.stats["rejected_steps"]<3)
        if self.stats["rejected_steps"] and self.depth<2 and not trace_recoil:
            self.depth+=1
            self.active=None
            self.records.clear();self.age.clear();self.topology.clear()
        self.stats["rejected_steps"]+=1

    def reconstruct_final(self,raw):
        start=perf_counter()
        f=np.zeros((2,self.n));vertex=None
        need=512*len(self.knots)+f.nbytes*6
        if need>self.budget["reconstruction"]:raise MemoryError("Reconstruction budget exceeded")
        for (key,j),w in sorted(self.knots.items()):
            if vertex!=key:
                gas=self._gas(self.state(key,1.))
                vertex=key
            td=self.records[0,key].row(j)[0]
            _,a=self.record(gas,td,True)
            f+=w[:,None]*np.asarray(a["F"])
            self.stats["reconstruction_solves"]+=1
        pdf=f*np.sqrt(gas.u)
        raw["series"].update(energy_ev=gas.u,eedf=pdf[0],eedf_density=pdf[1])
        self.stats.update(eedf_norm_error=float(max(abs(pdf.sum(axis=1)*gas.du-1))),
            moment_reconstruction_error=float(max(abs((pdf@gas.u)*gas.du/(1.5*self.mean)-1))),
            reconstruction_peak_bytes=need,seconds_reconstruction=perf_counter()-start)

def run_native(model,mesh,cache,init=None,*,progress=None,options=None):
    p=model.parameters
    net=cache.net
    x=p.gas["SiH4"]
    feed=Feed(composition=dict(Ar=1-x,SiH4=x),sccm=p.flow_sccm)
    weights=np.array(net.vector(feed.composition,net.gas))*net.masses[:len(net.gas)]
    cfg=model.native()
    cfg.update(radius=model.geometry.radius,stage=model.geometry.stage_height,charge_step=.65,
               attachment=1.,promoted=int(cache.promoted),inlet_kg_s=feed.particles_s*sum(weights),
               film_density=p.film_density,recomb_index=0,fraction_n2=x,reactive_mixture=0.,driver_tol=p.tolerance,neutral_step=p.relaxation)
    cfg.update(options or {})
    cfg.update(fixed_feed=float(p.inlet_bc=="fixed_mole_fraction"),
               wafer_only=float(p.deposition_wall=="wafer_only"))
    data=dict(feed=weights/sum(weights),K0=[1.55e-4,1.7e-4,1.8e-4,5.e-4,1.7e-4],
              thresholds=[0.,0.,0.,*(a if m else 0. for a,m,_ in EVENTS)])
    if cache.general:
        cfg.update(analytic_sheath=1.)
        data.update(active_targets=[net.gas.index(k) for k in cache.extra],
                    collision_targets=cache.kernel_targets,thresholds=cache.threshold)
    if p.chemistry_profile=="r1_physical":
        from .silane_physics import KH,KS
        cfg.update(qssa_h2=KH*p.h2_plus_rate_scale,qssa_si=KS*p.h2_plus_rate_scale)
        cfg["h2_source_index" if cache.layout.explicit else "qssa_index"]=cache.qssa
        data["K0"]=cache.K0.ravel()
        for k in (() if cache.layout.explicit else ("thresholds","collision_targets")):
            v=list(data[k])
            v.insert(cache.qssa+1,v[cache.qssa])
            data[k]=v
    if p.electron_heat_fraction:
        from .silane_physics import F, energy_audit
        thermo=energy_audit(net,dict.fromkeys(net.reactions,0.),0.)["reactions"]
        data["impact_formation"]=[thermo[k]["enthalpy_J_mol"]/F if k in thermo and thermo[k]["electron_impact"]
                                  else 0. for k in net.reactions]
    if p.neutral_transport!="common":
        cfg["ms_transport"]=float(p.neutral_transport=="maxwell_stefan")
        from .transport_data import r1_properties
        data["transport_table"]=r1_properties(net).table
        cfg["analytic_sheath"]=1.
    if init is None and p.chemistry_profile=="r1_physical":
        # Initial iterate only: place dissociated hydrogen in the H2 pool.
        # The actual inlet always retains the requested feed composition.
        guess=np.array(net.vector(dict(Ar=1-x,SiH4=.1*x,H2=1.8*x),net.gas))*net.masses[:len(net.gas)]
        data.update({"Y"+str(k):np.full(len(mesh.kernel.gas_nodes),a/guess.sum())
                     for k,a in enumerate(guess) if k in cache.layout.neutral})
    if init is not None:
        data.update(init)
        cfg["warm"]=1.
    native=mesh.kernel
    raw=native.coupled_plasma(cfg,[a.numeric() for a in model.materials],net.native,data,cache,progress)
    raw["stats"].setdefault("converged",0.)
    raw["surface"]={k[8:]:raw["series"].pop(k) for k in list(raw["series"]) if k.startswith("surface_")}
    return raw

def seed(nodes,mesh,layout,ratio=1.):
    ids=mesh.kernel.gas_nodes
    values={k:nodes[k][ids] for k in ("Te","Tg","potential",*(f"Y{i}" for i in layout.neutral))}
    for k in ("ne",*layout.ions):values[k]=nodes[k][ids]*ratio
    return values


def start_id(mesh,data,p):
    h=hashlib.sha256(mesh.digest.encode())
    if data is None:h.update(repr((p.ne_initial,p.te_initial,p.gas,p.gas_temperature)).encode())
    else:
        for k,v in sorted(data.items()):
            h.update(k.encode());h.update(np.ascontiguousarray(v,dtype="<f8").tobytes())
    return h.hexdigest()


def deposition(surface,p):
    area=surface["area"];tag=surface["patch"]
    wafer=tag==2
    # Gauss order can be reversed on a boundary segment.
    pts=np.zeros((int(wafer.sum()),7))
    pts[:,4]=surface["r"][wafer];pts[:,6]=area[wafer]
    amount=surface["Si_atoms_m2_s"][wafer]
    volume=28.*AMU/p.film_density
    return dict(full=uniformity(pts,amount,volume,0.),
                edge_excluded=uniformity(pts,amount,volume,p.edge_exclusion))


def hydrogenated(f,p):
    wafer=f["patch"]==2
    pts=np.zeros((int(wafer.sum()),7))
    pts[:,4]=f["r"][wafer];pts[:,6]=f["area"][wafer]
    atoms=f["Si_atoms_m2_s"][wafer]
    volume=AMU*(28.+1.008*p.film_hydrogen_fraction/(1.-p.film_hydrogen_fraction))/p.hydrogenated_density
    return dict(full=uniformity(pts,atoms,volume,0.),
                edge_excluded=uniformity(pts,atoms,volume,p.edge_exclusion))


def inlet_silicon(series,layout=None):
    ref=mechanism()
    explicit=layout.explicit if layout is not None else "H2_plus_flux" in series
    if explicit:
        neg=next(k for k,v in enumerate(ref.species) if v.id=="SiH3_minus")
        ref.species.insert(neg,Species(id="H2_plus",composition={"H":2},charge=1))
    net=ref.compile()
    if layout is not None:layout.validate(net)
    atoms=net.A[net.elements.index("Si")]
    return -math.fsum(atoms[k]*math.fsum(series[f"port_{k}"])/net.masses[k]
                      for k in range(len(net.gas)) if not net.z[k] and atoms[k])


def assemble_result(model,mesh,raw):
    p=model.parameters
    s=raw["stats"];f=raw["surface"];series=raw["series"]
    wafer=f["patch"]==2
    order=np.argsort(f["r"][wafer])
    for k in ("r","area","ion_flux","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux",
              "deposition_rate","Si_atoms_m2_s","theta_H_ads","theta_vacant"):
        series[k]=f[k][wafer][order]
    if "H2_plus_flux" in f:series["H2_plus_flux"]=f["H2_plus_flux"][wafer][order]
    rates=deposition(f,p)
    if p.film_hydrogen_fraction:
        series["H_film_atoms_m2_s"]=f["H_film_atoms_m2_s"][wafer][order]
        series["a_Si_H_rate"]=f["a_Si_H_rate"][wafer][order]
        rates["a_Si_H"]=hydrogenated(f,p)
        s["a_Si_H_A_min"]=rates["a_Si_H"]["full"]["mean_A_min"]
    s["deposition_A_min"]=rates["full"]["mean_A_min"]
    if rates["full"]["cv"] is not None:s["deposition_cv"]=rates["full"]["cv"]
    feed=Feed(composition=p.gas,sccm=p.flow_sccm)
    si=feed.particles_s*p.gas["SiH4"]
    actual=inlet_silicon(series,SpeciesLayout(p))
    s["Si_integration_error"]=abs(s["Si_in_s"]-actual)/max(1.,abs(actual))
    mismatch=abs(actual-si)/max(1.,si)
    fixed=p.inlet_bc=="fixed_mole_fraction"
    s["Si_nominal_deviation"]=mismatch
    s["Si_feed_error"]=s["Si_integration_error"] if fixed else mismatch
    s["feed_flux_mismatch"]=float(fixed and (mismatch>1.e-3 or s["Si_wafer_s"]>si))
    if s["feed_flux_mismatch"]:raw["warnings"].append("feed_flux_mismatch")
    s["Si_ledger_error"]=abs(rates["full"]["integral_atoms_s"]-s["Si_wafer_s"])/max(1.,s["Si_wafer_s"])
    ledger={}
    for k in ("Ar","Si","H"):
        ledger[k]=dict(inlet=s[k+"_in_s"],exhaust=s[k+"_exhaust_s"],wafer=s[k+"_wafer_s"],
                       chamber=s[k+"_chamber_s"],storage=0.,residual=s[k+"_balance"])
    for name,line in ledger.items():
        line.update(gross_inlet=s[name+"_gross_in_s"],backflow=s[name+"_backflow_s"])
    for key in ("inlet_backflow","outlet_backflow"):
        if s[key]:raw["warnings"].append(key)
    ledger["Si"].update(nominal=si,nominal_limit_A_min=si*28.*AMU*60.e10/(rates["full"]["area_m2"]*p.film_density))
    fractions=None
    ledger["Si"].update(actual=actual,diffusion_excess=actual-si,
        actual_limit_A_min=actual*28.*AMU*60.e10/(rates["full"]["area_m2"]*p.film_density),
        eta_nominal=s["Si_wafer_s"]/si if si else None,
        eta_actual=s["Si_wafer_s"]/actual if actual>0 else None)
    if actual>0:
        fractions={k:ledger["Si"][k]/actual for k in ("wafer","chamber","exhaust","storage")}
        s["Si_utilization"]=fractions["wafer"]
    ledger["Si"]["fractions"]=fractions
    return ledger,rates


def loss_roles(event_keys,stoich,catalogue):
    general=catalogue is not None
    roles={}
    for key in event_keys:
        target=key.split("/")[0]
        products=catalogue[key] if general else {}
        order=stoich.get(key,1)
        if order==0 or (not general and target=="Ar"):continue
        roles[key]=("ionization" if order==2 else "dissociation" if
            (target=="H2" and products.get("H")==2 or target=="SiH4" and
             (not general or any(k in products for k in ("H","H2")))) else "excitation")
    return roles


def solve(model,mesh,initial,progress,local=None,*,residual_retry=False,registered=None):
    p=model.parameters
    physical=p.chemistry_profile=="r1_physical"
    from . import silane_physics as phys
    net=phys.verification_network(mechanism()) if physical else mechanism().compile()
    if p.h2_plus_model=="explicit" and local is not None:
        raise ValueError("Register external H2+ data and supply a collision pin for mandatory preflight")
    if p.collision_dataset_id:
        if local is not None:raise ValueError("Conflicting collision sources")
        if registered is None:
            from .collision_registry import load_for_model
            registered=load_for_model(model)
        blocks,library=registered
        library=library.copy()
        if (library["sha256"]!=p.collision_raw_sha256 or library["manifest_digest"]!=p.collision_normalized_sha256
                or not library["preflight"]["passed"]):raise ValueError("Invalid collision pin")
    else:blocks,library=collision_library(net,local,p.collision_profile=="distinct",physical=physical,bins=p.energy_cells)
    catalogue=library.pop("products",None)
    if physical:
        if not catalogue:raise ValueError("r1_physical requires H2 ionization")
        net,event_sources,qssa=phys.compile_physical(mechanism(),catalogue,p,library)
    elif catalogue is not None:net=compile_catalogue(mechanism(),library|{"products":catalogue})
    layout=SpeciesLayout(p)
    layout.validate(net)
    cache=SilaneCache(p,net,blocks,library["manifest_digest"],catalogue)
    cache.layout=layout
    cache.event_keys=list(catalogue) if cache.general else ["Ar/8","Ar/9","Ar/31",*(f"SiH4/{i}" for i in range(1,6))]
    cache.loss_roles=loss_roles(cache.event_keys,cache.stoich,catalogue)
    cache.h2_dissociation=any(k.startswith("H2/") and v.get("H")==2 and v.get("e")==1 for k,v in (catalogue or {}).items())
    if physical:
        if not layout.explicit:cache.event_keys.insert(qssa+1,cache.event_keys[qssa])
        cache.K0,ion_data=phys.mobility(net)
        cache.qssa=qssa
    stages=[]
    init=None
    if initial is not None:
        if "SiH4" not in initial.model.parameters.gas:raise ValueError("Incompatible initial solution")
        if residual_retry:
            # Internal same-equation refinement of a rejected numerical
            # iterate. Never advertise it as an admissible continuation.
            old=initial.model.parameters
            expected=initial.model.model_copy(deep=True)
            expected.parameters.tolerance=p.tolerance
            expected.parameters.r1_linear_tolerance=p.r1_linear_tolerance
            if (expected!=model or initial.mesh.digest!=mesh.digest or
                initial.metadata.get("collision_manifest_sha256")!=library["sha256"] or
                not initial.metadata.get("stationary_residual_passed") or
                not initial.metadata.get("element_balance_passed") or
                p.tolerance>=old.tolerance or p.r1_linear_tolerance>=old.r1_linear_tolerance):
                raise ValueError("Residual retry requires identical equations and tighter tolerances")
            init=seed(initial.nodes,mesh,layout)
        else:
            init=initial.initial_state(mesh)
        if initial.model.parameters.h2_plus_model!=p.h2_plus_model:
            raise ValueError("Continuation requires the same charge layout")
        init={k:v for k,v in init.items() if k in ("ne",*layout.ions,"Te","Tg","potential",*(f"Y{i}" for i in layout.neutral))}
        old=initial.model.parameters
        if old.gas["SiH4"]!=p.gas["SiH4"]:
            x=p.gas["SiH4"]
            for k in layout.ions[1:]:
                init[k]=init[k] if x else np.zeros_like(init[k])
            if not x:
                for name in NEUTRALS[2:]:init[layout.y(name)]=np.zeros_like(init[layout.y("Ar")])
                init[layout.y("Ar")]=1.-init[layout.y("Ar_meta")]
            elif not old.gas["SiH4"]:
                init[layout.y("SiH4")]=x*init[layout.y("Ar")];init[layout.y("Ar")]*=1.-x
            init["ne"]=sum(init[k] for k in layout.positive)-init["SiH3_minus"]
        for k in ("ne",*layout.ions):init[k]=init[k]*(p.microwave_power/old.microwave_power)
        previous=initial.metadata.get("active_collision_partners",[])
        if len(previous)>3:
            if physical:cache.promote_next=[k for k in NEUTRALS if k in previous and k not in cache.active_partners]
            cache.promote()
    kind="cold" if init is None else "residual_retry" if residual_retry else "continuation"
    start=start_id(mesh,init,p)
    if physical and init is None:
        kind="dissociated_seed"
        start=_digest([start,kind,.9,p.chemistry_profile])
    remaining=p.max_iterations
    powers=[p.microwave_power]
    if initial is None and p.gas["SiH4"]>.5 and p.microwave_power>120 and remaining>=100:
        powers=[w for w in (50.,100.,200.,350.) if w<p.microwave_power]+powers
    accepted=False
    cumulative={}
    direct_prepare=0.
    for index,w in enumerate(powers):
        if index:
            for k in ("ne",*layout.ions):init[k]=init[k]*(w/powers[index-1])
        for level in range(6):
            if remaining<=0:break
            def cb(i,stats):
                if progress:progress(i+p.max_iterations-remaining,stats|dict(continuation_power=w))
            previous=cache.stats['seconds_direct']
            raw=run_native(model,mesh,cache,init,progress=cb if progress else None,
                    options=dict(power=w,max_iterations=remaining))
            direct_prepare+=cache.stats['seconds_direct']-previous
            s=raw["stats"]
            remaining-=int(s["iterations"])
            for k,v in s.items():
                if k.startswith("seconds_") or k in ("factor_reuses","stokes_reuses","charge_factorizations",
                        "charge_krylov_steps","stokes_factorizations","coupled_fallbacks","charge_double_fallbacks",
                        "prepare_vertices","anderson_resets","front_flips","front_reset_steps","charge_linear_calls",
                        "charge_started_with_factor","charge_retries","charge_repeat_factors","charge_retry_steps",
                        "charge_first_steps","charge_chi_resets","charge_step_resets","charge_true_rejections","charge_breakdowns"):
                    cumulative[k]=cumulative.get(k,0.)+v
            stage=dict(power=w,iterations=int(s["iterations"]),residual=s["residual"],
                       converged=bool(s["converged"]),promoted=cache.promoted)
            stages.append(stage)
            if not s["converged"]:break
            action=cache.inspect(raw,mesh)
            stage["witness"]=action
            init=seed(raw["nodes"],mesh,layout)
            if action=="ok":
                accepted=True
                break
            if action=="promote":cache.promote()
            elif action=="refine":
                stage["worst"]=cache.worst
                cache.refine()
        if not accepted or remaining<=0:break
        if index+1<len(powers):accepted=False
    accepted=accepted and w==p.microwave_power and bool(s["converged"])
    if accepted:cache.reconstruct_final(raw)
    s.update(cumulative)
    cache.stats["seconds_lookup"]+=s["seconds_lookup"]
    s.update(cache.stats)
    # prepare includes Python dispatch and direct evaluations during publication.
    # Retain the old net timer; expose a mutually exclusive decomposition too.
    s["seconds_prepare_direct"]=direct_prepare
    inside=sum(value for key,value in s.items() if key.startswith("seconds_cache_"))
    s["seconds_prepare_bridge"]=s["seconds_prepare_provider"]-inside-direct_prepare
    s["seconds_prepare_other"]=s["seconds_prepare"]-sum(s["seconds_prepare_"+k] for k in
        ("properties","composition","requests","provider","columns","locate"))
    s["seconds_charge_japply"]=s["seconds_j_apply"]
    s["seconds_charge_fallback"]=s["seconds_coupled_fallback"]
    s["charge_fallback_count"]=s.get("coupled_fallbacks",0.)
    s["seconds_charge_other"]=s.get("seconds_linear",0.)-sum(s["seconds_"+k] for k in
        ("charge_factor","charge_solve","j_apply","h_factor","h_solve","gcr_ortho","coupled_fallback"))
    s["seconds_excl_prepare"]-=direct_prepare
    s["seconds_excl_direct"]=s["seconds_direct"]
    s["seconds_excl_reconstruction"]=s["seconds_reconstruction"]
    s["iterations"]=p.max_iterations-remaining
    s["converged"]=float(accepted)
    s["interpolation_hits"]=s["iterations"]*len(mesh.kernel.gas_nodes)
    s["c2_peak_bytes"]=sum(s[k] for k in ("moment_cache_peak_bytes","index_peak_bytes",
                            "transport_scratch_peak_bytes","reconstruction_peak_bytes","temporary_peak_bytes"))
    if not accepted:
        raw["warnings"].append("not_converged")

    ledger,deposition_report=assemble_result(model,mesh,raw)
    raw["warnings"].append("synthetic_plasma")
    if s["alpha_s_max"]>=1.:raw["warnings"].append("electronegative_edge")
    kn=phys.knudsen(model,mesh,raw)
    properties=p.neutral_transport!="common"
    from .transport_data import r1_properties,nist_records,ThermochemistryAudit
    rates={name:s[f"events_s_{j}"]/6.02214076e23 for j,name in enumerate(net.reactions)}
    thermal=ThermochemistryAudit(nist_records(),{}).evaluate(net,s["Tg_avg"],rates)
    provenance={r.heat.name:dict(LJ=r.source,Cp=r.heat.source,valid_K=r.heat.temperature,
                    sigma_angstrom=r.sigma,epsilon_K=r.epsilon) for r in r1_properties(net).records} if properties else {}
    # Gross electronic loss not resolved into chemical states/partitions.
    # Unknown neutral, surface and solid formation terms remain unknown.
    s["unassigned_energy_W"]=s["cost_inelastic_W"]+s["cost_attachment_W"]+s["cost_recombination_W"]
    audit=phys.energy_audit(net,rates,s["unassigned_energy_W"])
    phys.channel_audit(audit,net,cache,s)
    heat=s.get("electronic_to_gas_W",0.)
    audit.update(transfer_fraction=p.electron_heat_fraction,thermalized_W=heat,
        remaining_unassigned_W=audit["unassigned_energy_W"]-heat)
    if "H_out" in rates:
        audit["surface_and_excitation"].update(H2_recombination_events_s=rates["H_out"]*6.02214076e23,
            H2_recombination_free_atom_reference_W=2.*217999.4*rates["H_out"])
    s["Tg_max"]=float(max(raw["nodes"]["Tg"][mesh.kernel.gas_nodes]))
    s["unassigned_energy_W"]=audit["unassigned_energy_W"]
    diagnostics={}
    if physical:
        diagnostics=phys.diagnostics(model,mesh,raw,net,event_sources,ion_data,ledger,rates)
    else:
        record=phys.provenance("synthetic",phys.FIXTURE,"Historical numerical verification profile")
        diagnostics.update(reactions={k:record for k in net.reactions},surface_policy=record,
            fixed_ion_mobility=record|dict(K0_m2_Vs=[1.55e-4,1.7e-4,1.8e-4,5.e-4,1.7e-4]))
    for r in provenance.values():
        r.update(phys.provenance("theoretical_estimate",r["LJ"],"Wilke, WMS/Eucken; explicit Cp approximations",r["valid_K"]))
    hybrid=library.get("hybrid",False)
    synthetic=library.get("synthetic",False) or library["origin"]=="synthetic_ci" or library["sha256"] in {
        synthetic_dataset(False)[0].sha256,synthetic_dataset(True)[0].sha256,synthetic_dataset(True,qssa=True)[0].sha256}
    if physical and not synthetic:
        diagnostics["comparison"]="blocked_unverified_external_coverage"
    if "witness_growth_error" in s:s["witness_net_electron_growth_error"]=s["witness_growth_error"]
    return raw,dict(audit_version=phys.AUDIT_VERSION,effective_parameters=effective_parameters(model),
        surface_growth_species={v:k for k,v in layout.growth.items()},
        species_indices=layout.indices,
        port_species={f"port_{j}":net.gas[j] for j in layout.neutral},
        link_species={f"link_flux_{j}":net.gas[j] for j in layout.neutral},
        flow_definitions=dict(orientation="positive from link_i to link_j, gas-local indices",
          units="link_mass, link_charged and link_flux in kg/s; link_weight = area/distance",
          ports="forward into inlet, out of exhaust; positive reverse magnitudes (kg/s)",
          gas_re="max rho_total |u| gap / mu",pressure_variation_ratio="max |pi| / p0",
          flow_inertia_max="max CV ratio of sum |mass flow| |du| / 2 to sum mu (area/dx) |du|",
          element_local_error="max over elements of CV L1 / gross inlet exchange, particles/s",
          local_signed_s="outward gas transport + film minus net production; positive for excess outflow"),
        witness_quantities={"growth":"net_electron_growth = ionization - attachment"},
        electron_collision_fidelity="hybrid" if hybrid else "synthetic" if synthetic else "user_local_unvalidated",
        heavy_chemistry_fidelity="literature_with_synthetic_remainders" if physical else "synthetic",
        knudsen=kn,chemistry_profile=p.chemistry_profile,inlet_bc=p.inlet_bc,deposition_wall=p.deposition_wall,
        geometry_fidelity="mapped_axisymmetric_surrogate",validation_level="L0",
        design_eligible=False,recommendation_eligible=False,
        feed_flux_mismatch=bool(s["feed_flux_mismatch"]),unassigned_energy_W=s["unassigned_energy_W"],
        thickness_basis="deposition_rate = pure Si equivalent at film_density; a_Si_H_rate includes retained H at hydrogenated_density",
        film=dict(hydrogen_atomic_fraction=p.film_hydrogen_fraction,H_per_Si=p.film_hydrogen_fraction/(1.-p.film_hydrogen_fraction),
                  pure_density=p.film_density,hydrogenated_density=p.hydrogenated_density,
                  closure="one H retained in a fraction of incorporation events; not a measured H stoichiometry"),
        r1_audit=diagnostics,formation_audit=audit,
        surface_kinetics_fidelity=("user_override_with_model_branches" if (p.silyl_sticking,p.silyl_loss)!=(.09,.26)
            else "measured_s_beta_with_model_branches") if physical else "synthetic",transport_fidelity="literature_with_explicit_proxies" if properties else "synthetic",
        transport_records=provenance,thermochemistry_audit=thermal,extent_mol_s=rates,
        unassigned_energy_scope="electronic losses less known 298 K chemical storage; unknown thermal and wall terms separate",
        plasma_model="CoupledDriver",data_fidelity="hybrid_unvalidated" if hybrid else "synthetic",experimentally_validated=False,
        collision_normalized_sha256=library["manifest_digest"],collision_coverage=library.get("collision_coverage"),
        collision_preflight=library.get("preflight"),
        collision_manifest_sha256=library["sha256"],collision_library=library,chemistry_digest=net.digest,
        ledger=ledger,wafer_deposition=deposition_report,requested_initial=dict(kind="cold" if initial is None else "continuation",parent_solution_id=initial.solution_id() if initial is not None else None),
        effective_initial=kind,parent_discarded=False,effective_initial_hash=start,branch_independent=True,
        moment_witness_worst=getattr(cache,"worst",None),witness_nodes=getattr(cache,"witness_nodes",{}),
        witness_comparisons=cache.history,active_collision_partners=cache.active_partners,thermochemistry_complete=thermal["thermochemistry_complete"],
        excluded_reactions=["H+, SiH+, SiH2- excluded; H2+ transported",*EXCLUDED[1:3]] if layout.explicit else ["H+, SiH+, SiH2- and explicit H2+ transport excluded; H2+ in local QSSA",*EXCLUDED[1:3]] if physical else EXCLUDED[:-1] if cache.general else EXCLUDED,continuation_stages=stages,discharge_state="sustained" if accepted else "not_converged",
        ports=p.inlet_bc+"; pressure outlet: "+p.outlet_backflow_policy+"; screened charged particles",
        ion_closure="Blanc, Ar+ resonant mobility plus polarization estimates" if physical else "Synthetic low-field K0, impact energy = local drop plus species Bohm kinetic energy",
        gas_wall_assumptions=dict(velocity="Navier tangential friction; normal Stefan velocity fixed" if p.slip_length_mfp else "no slip",
            slip_mfp=p.slip_length_mfp,temperature_jump_mfp=p.temperature_jump_mfp,
            temperature="1/h_eff = 1/h_kinetic + jump_mfp * mean_free_path / conductivity",
            applicability="First-order sensitivity; transition and kinetic regimes not validated."),
        thermal_closure=(p.neutral_transport+", Wilke, WMS/Eucken, sensible enthalpy with formation audit" if properties else
                         "Common neutral mass diffusivity, sensible enthalpy, elastic recoil and ion work"))


def effective_parameters(model):
    p=model.parameters
    from .config import R1_CONTROLS
    values={k:getattr(p,k) for k in sorted(R1_CONTROLS)}
    if p.chemistry_profile!="r1_physical":
        for k in ("abstraction_rate","silyl_sticking","silyl_loss"):values[k]=None
    if p.neutral_transport!="common":values["binary_diffusion"]=None
    values["materials"]=[a.model_dump(mode="json") for a in model.materials]
    return values|dict(anderson=min(8,p.anderson),neutral_step=p.relaxation,charge_step=.65,
        driver_tol=p.tolerance,energy_max_eV=120.,field_scan_Td=[p.r1_min_field_td,720.,156+math.ceil(math.log(.85/p.r1_min_field_td)*155/math.log(720/.85))],c2_budget_MiB=320,
        internal_SG={"maxwell_stefan":"MS_with_SG_preconditioner","chapman_enskog":"correction_velocity","common":"common"}[p.neutral_transport],
        sheath_closure="local matched Bohm/barrier",inlet_height_m=model.geometry.inlet_height,
        positive_ion_temperature="Tg",negative_temperature_K=p.negative_ion_temperature or "Tg",
        reverse_trial_state="Ar",mesh=model.mesh.model_dump(),geometry=model.geometry.model_dump())


def same_measure(actual,stored):
    if actual is None or stored is None:return actual is None and stored is None
    if isinstance(actual,str):return actual==stored
    return math.isclose(float(actual),float(stored),rel_tol=1.e-11,abs_tol=1.e-30)


def decisions(r,checks):
    """Separate a stationary field from the one-sided bound and operating contract."""
    from .oxygen import STRICT_LIMITS
    from .result import warning_category
    p=r.model.parameters;s=r.stats
    stationary=bool(s.get("residual",math.inf)<p.tolerance and
        all(checks.get(k,False) for k in (*STRICT_LIMITS,"mass_error","continuity_residual","momentum_residual",
                                          "site_error","site","eta","pseudo_inverse_dt","inductive_fraction","power")
            if k not in ("element_error","element_local_error","eedf_norm_error")))
    element=all(checks.get(k,False) for k in ("element_error","element_local_error","element_projection","projection_gap",
                "balance_Ar","balance_H","balance_Si","total_si_balance","Si_ledger_error","feed","raw_feed","wafer","Si_surface_chamber"))
    strict=checks["strict_utilization"];resolved=False;uncertainty=None
    try:
        supply=inlet_silicon(r.series,SpeciesLayout(p))
        wafer=deposition(r.surface,p)["full"]["integral_atoms_s"]
        # Distance to the nearest bound versus the CV L1 defect. This is
        # a diagnostic resolution estimate, never an additive allowance.
        uncertainty=max(s["Si_local_L1_s"],s["Si_transport_L1_s"],s["Si_projection_gap_s"],
                        64.*np.finfo(float).eps*max(supply,1.))
        resolved=bool(supply>0. and min(abs(wafer),abs(supply-wafer))>uncertainty)
    except (KeyError,TypeError,IndexError,ValueError,ArithmeticError):pass
    if r.metadata["certification_status"]["strict_utilization"]=="failed":
        r.warnings.append("silicon_budget")
    reasons=[k for k,v in checks.items() if not v]
    for k in ("feed_flux_mismatch","outlet_backflow","inlet_backflow"):
        if s.get(k):reasons.append(k)
    if p.inlet_bc=="fixed_mole_fraction":reasons.append("comparison_inlet")
    if p.outlet_backflow_policy=="inert_reservoir":reasons.append("comparison_reservoir")
    if not resolved and p.gas["SiH4"]>0:reasons.append("utilization_bound_unresolved")
    if not stationary:reasons.append("stationary_residual")
    if not element:reasons.append("element_balance")
    research=bool(p.h2_plus_rate_scale!=1 or p.r1_signed_potential or p.silyl_non_growth_branch!="coverage_split"
                  or p.electron_heat_fraction or p.slip_length_mfp or p.temperature_jump_mfp or p.film_hydrogen_fraction)
    boundary=bool(p.inlet_bc=="total_species_flux" and p.outlet_backflow_policy=="reject" and
                  all(checks.get(k) for k in ("feed","raw_feed","ports","port_directions","surface","reverse_policy")) and
                  not any(s.get(k) for k in ("feed_flux_mismatch","outlet_backflow","inlet_backflow")))
    if research:reasons.append("research_only")
    if not boundary:reasons.append("boundary_invalid")
    limits={k for k in r.warnings if warning_category(k)=="model_applicability"}
    if not r.metadata.get("thermochemistry_complete"):limits.add("incomplete_thermochemistry")
    r.metadata.update(stationary_residual_passed=stationary,element_balance_passed=element,
        strict_utilization_passed=bool(strict),utilization_bound_resolved=resolved,
        utilization_resolution_atoms_s=None if uncertainty is None else float(uncertainty),
        numerical_certified=bool(all(checks.values()) and s.get("converged") and stationary and element),
        boundary_valid=boundary,research_only=research,within_model_applicability=not limits,
        recommendation_eligible=False,operating_point_valid=not reasons,blocking_reasons=sorted(set(reasons)),model_limitations=sorted(limits))


REQUIRED_DEPOSITION={"mean_A_min","mean_m_s","area_m2","minimum_m_s","maximum_m_s","integral_atoms_s",
                     "edge_exclusion","cv","underflow"}


def _sheath_domain(r):
    # Edge IDs are global boundary rows, even for a multi-region mesh.
    # The native driver excludes the axis and open ports. A corner with
    # both a dielectric and a ground facet remains grounded.
    f=r.surface
    edges=np.asarray(f["edge"])
    ids=edges.astype(np.int64)
    bd=r.mesh.boundary
    if np.any(edges!=ids) or np.any(ids<0) or np.any(ids>=len(bd)):return False
    tags=bd[ids,2]
    patch=np.where(tags==9,6,tags)  # Insulator -> Interface
    if not np.array_equal(patch,f["patch"]) or not np.isin(patch,[2,3,6]).all():return False
    gas=np.isin(bd[:,:2],r.mesh.kernel.gas_nodes).all(axis=1)
    grounded=gas & np.isin(bd[:,2],[2,3])
    if not np.array_equal(np.sort(ids[patch!=6]),np.repeat(np.flatnonzero(grounded),2)):return False
    phi=r.nodes["potential"]
    return bool(np.isfinite(phi).all() and np.all(phi[bd[grounded,:2]]>=0.) and
                np.isfinite(f["drop"]).all() and np.all(f["drop"]>=0.))


def certification(r):
    """Run independent checks; unavailable inputs never count as successful."""
    from contextlib import contextmanager
    from .oxygen import STRICT_LIMITS,CACHE_LIMITS,WITNESS_LIMITS
    from .silane_physics import AUDIT_VERSION
    s=r.stats
    p=r.model.parameters
    m=r.metadata
    f=r.surface
    status=m["certification_status"]={}
    ok={}
    @contextmanager
    def group(*keys):
        try:
            yield
        except (KeyError,TypeError,AttributeError,ValueError,ArithmeticError,IndexError):
            for key in keys:
                if key not in ok:status[key]="error"
        for key in keys:
            if key not in ok:
                status.setdefault(key,"not_evaluated")
                ok[key]=False
            else:
                ok[key]=bool(ok[key])
                status[key]="passed" if ok[key] else "failed"

    history=m.get("witness_comparisons")
    unavailable=not history and ("witness_comparisons" in m or p.collision_profile=="distinct")
    # A witness from an earlier continuation stage cannot certify the last one.
    stages=m.get("continuation_stages")
    if stages and "witness" not in stages[-1]:unavailable=True
    reconstructed=bool(len(r.series.get("energy_ev",[])))
    limits=STRICT_LIMITS|dict(mass_error=1.e-5,Si_feed_error=1.e-8,Si_ledger_error=1.e-8,
        momentum_residual=1.e-6,continuity_residual=1.e-6,site_error=1.e-10,worst_power_error=.01,mass_flux_closure=1.e-8)
    for k,limit in (limits|CACHE_LIMITS).items():
        with group(k):
            if unavailable and k.startswith("witness_"):continue
            if not reconstructed and k in ("moment_reconstruction_error","eedf_norm_error"):continue
            ok[k]=abs(s[k])<=limit if k in CACHE_LIMITS else abs(s[k])<limit
    for k,v in (("eta",1.),("pseudo_inverse_dt",0.),("inductive_fraction",1.)):
        with group(k):ok[k]=s[k]==v
    layout=SpeciesLayout(p)
    for k in layout.fields:
        with group(k):
            ok[k]=len(r.nodes[k])==len(r.mesh.points) and np.isfinite(r.nodes[k]).all() and (r.nodes[k]>=0.).all()
    with group("witness"):
        if not unavailable:
            ok["witness"]=s["witness_checks"]>0 and s["witness_checks"]==s["witness_regions"] and bool(m["moment_witness_worst"])
    if "witness_comparisons" in m or p.collision_profile=="distinct":
        with group("witness_pairs"):
            if not unavailable:
                last=history[-1]["pairs"]
                ok["witness_pairs"]=all(0.<=last[pair][k]<=lim for pair in
                    ("interpolation","reduction","total") for k,lim in WITNESS_LIMITS.items())
    with group("witness_extrema"):
        if not unavailable:
            ok["witness_extrema"]={"omitted_min","omitted_max","ionization","attachment","deposition",
                                    "gradient_a","gradient_b","front"}<=m["witness_nodes"].keys()
    with group("manifest"):
        ok["manifest"]=m["collision_manifest_sha256"]==m["collision_library"]["sha256"]
    if p.collision_dataset_id:
        with group("pinned_collision"):
            lib=r.metadata["collision_library"]
            pin=r.metadata["collision_preflight"]["pin"]
            ok["pinned_collision"]=(lib["dataset_id"]==pin["dataset_id"]==p.collision_dataset_id and
                lib["version"]==pin["version"]==p.collision_dataset_version and
                lib["sha256"]==pin["raw_sha256"]==p.collision_raw_sha256 and
                lib["normalized_sha256"]==r.metadata["collision_normalized_sha256"]==pin["normalized_sha256"]==p.collision_normalized_sha256
                and r.metadata["collision_preflight"]["passed"] and m["collision_preflight"].get("energy_cells",480)==p.energy_cells and lib["collision_coverage"]==r.metadata["collision_coverage"])
    if p.chemistry_profile=="r1_physical":
        with group("h2_balance" if layout.explicit else "qssa"):
            qssa=r.metadata["r1_audit"]["h2_plus_qssa"]
            losses=qssa["H3_s"]+qssa["SiH3_plus_s"]+qssa.get("wall_s",0.)+qssa.get("mutual_s",0.)
            tol=1.e-5 if layout.explicit else 1.e-10
            ok["h2_balance" if layout.explicit else "qssa"]=(
                qssa["intermediate_transported"]==layout.explicit and qssa["relative_balance"]<tol and
                abs(qssa["production_s"]-losses)<tol*max(1.,qssa["production_s"]))
        if layout.explicit:
            with group("H2_wall"):
                ok["H2_wall"]=bool(same_measure(f["area"]@f["H2_plus_flux"],s["H2_plus_wall_s"]) and
                    same_measure(EV*(f["area"]@(f["H2_plus_flux"]*f["H2_plus_energy_eV"])),s["H2_plus_wall_kinetic_W"]) and
                    np.all(f["H2_plus_flux"]>=0.) and np.all(f["H2_plus_energy_eV"]>=f["drop"]))
        with group("formation_audit"):
            audit=r.metadata["formation_audit"]
            ok["formation_audit"]=(
                abs(audit["gross_electronic_loss_W"]-audit["chemical_storage_W"]-s["unassigned_energy_W"])
                <1.e-10*max(1.,audit["gross_electronic_loss_W"]) and
                set(audit["qssa"])==(set() if layout.explicit else {"qssa_H2","qssa_SiH4"}) and
                all(abs(x["residual_J_mol"])<1.e-9 for x in audit["qssa"].values()))
        with group("growth","scope"):
            solids=sum(f[v] for v in layout.growth.values())
            ok["growth"]=np.allclose(solids,f["Si_atoms_m2_s"],rtol=1.e-12,atol=0.)
            active=f["patch"]==2 if p.deposition_wall=="wafer_only" else np.ones(len(solids),bool)
            ok["scope"]=not np.any(solids[~active])
        with group("non_growth","non_growth_branch"):
            extent=r.metadata["extent_mol_s"]
            counted=(extent["abstract_wall"]+2.*extent["pair_wall"])*6.02214076e23
            arrived=float(f["area"]@f["SiH3_flux"])
            ok["non_growth"]=bool(abs(counted-(p.silyl_loss-p.silyl_sticking)*arrived)<=1.e-12*max(1.,arrived))
            ok["non_growth_branch"]=bool(
                (p.silyl_non_growth_branch!="all_abstraction" or extent["pair_wall"]==0.) and
                (p.silyl_non_growth_branch!="all_recombination" or extent["abstract_wall"]==0.))
        with group("effective_sticking"):
            active=f["patch"]==2 if p.deposition_wall=="wafer_only" else slice(None)
            ok["effective_sticking"]=np.allclose(f[layout.growth["SiH3"]][active],
                p.silyl_sticking*f["SiH3_flux"][active],rtol=1.e-12,atol=0.)
    if p.r1_signed_potential:
        with group("sheath_domain"):ok["sheath_domain"]=_sheath_domain(r)
    with group("coverage_bounds"):
        ok["coverage_bounds"]=all(bool(np.all((0.<=f[k])&(f[k]<=1.))) for k in ("theta_vacant","theta_H_ads"))
    with group("site"):
        ok["site"]=float(np.max(abs(f["theta_vacant"]+f["theta_H_ads"]-1)))<1.e-10
    with group("surface"):
        ok["surface"]=bool((f["area"]>0).all() and (f["Si_atoms_m2_s"]>=0.).all() and
            np.allclose(f["deposition_rate"],f["Si_atoms_m2_s"]*28.*AMU/p.film_density,rtol=1.e-12,atol=0.))
    a=si=actual=None
    with group("quadrature"):
        a=deposition(f,p)
        ok["quadrature"]=True
    with group("silicon_ledger"):
        si=m["ledger"]["Si"]
        ok["silicon_ledger"]=True
    with group("wafer"):
        if a and si:ok["wafer"]=abs(a["full"]["integral_atoms_s"]-si["wafer"])<1.e-8*max(si["wafer"],1.)
    with group("inlet_silicon"):
        actual=inlet_silicon(r.series,layout)
        ok["inlet_silicon"]=math.isfinite(actual)
    with group("feed","raw_feed"):
        nominal=Feed(composition=p.gas,sccm=p.flow_sccm).particles_s*p.gas["SiH4"]
        ok["feed"]=abs(si["inlet"]-actual)<1.e-8*max(1.,actual)
        if "inlet_flow" in r.series:
            discrepancy=abs(actual-nominal)/max(1.,nominal)
            mismatch=discrepancy>1.e-3 or si["wafer"]>nominal
            if p.inlet_bc=="total_species_flux":ok["feed"] &= discrepancy<1.e-8
            elif mismatch:ok["feed"] &= "feed_flux_mismatch" in r.warnings and bool(s.get("feed_flux_mismatch"))
            ok["raw_feed"]=si["actual"]==actual and si["nominal"]==nominal and (
                not nominal or abs(si["eta_nominal"]-si["wafer"]/nominal)<1.e-10) and (
                not actual or abs(si["eta_actual"]-si["wafer"]/actual)<1.e-10)
    with group("strict_utilization"):
        if a is not None and si is not None and actual is not None:
            ok["strict_utilization"]=bool(0<=a["full"]["integral_atoms_s"]<=actual and
                0<=si["wafer"]<=actual and (0<=si["eta_actual"]<=1 and
                0<=s["Si_utilization"]<=1 if actual>0 else si["eta_actual"] is None))
    with group("total_si_balance"):
        if si is not None and actual is not None:
            ok["total_si_balance"]=abs(sum(si[k] for k in ("wafer","chamber","exhaust","storage"))-actual)<1.e-5*max(1.,actual)
    with group("utilization"):
        if all(status[k] in ("passed","failed") for k in ("strict_utilization","total_si_balance")):
            ok["utilization"]=ok["strict_utilization"] and ok["total_si_balance"]
    for k in ("Ar","H","Si"):
        with group("balance_"+k):
            l=r.metadata["ledger"][k]
            ok["balance_"+k]=abs(l["inlet"]-l["wafer"]-l["chamber"]-l["storage"]-l["exhaust"])<1.e-5*max(1.,l.get("gross_inlet",l["inlet"]))
    with group("Si_surface_chamber"):
        ok["Si_surface_chamber"]=abs(float(f["area"][f["patch"]!=2]@f["Si_atoms_m2_s"][f["patch"]!=2])-si["chamber"])<1.e-8*max(1.,si["chamber"])
    with group("wafer_area"):
        ok["wafer_area"]=abs(a["full"]["area_m2"]/(math.pi*r.model.geometry.wafer_radius**2)-1)<1.e-12
    with group("stored_deposition"):
        stored=r.metadata["wafer_deposition"]
        ok["stored_deposition"]=all(same_measure(value,stored[part][key])
            for part,report in a.items() for key,value in report.items() if key in stored[part] or key in REQUIRED_DEPOSITION)
    if p.film_hydrogen_fraction:
        with group("film_atoms","film_volume","film_mean","film_series","film_mass"):
            stored=m["wafer_deposition"]
            ratio=p.film_hydrogen_fraction/(1.-p.film_hydrogen_fraction)
            h=f["H_film_atoms_m2_s"]
            ok["film_atoms"]=bool(np.allclose(h,f["Si_atoms_m2_s"]*ratio,rtol=1.e-12,atol=0.))
            ok["film_volume"]=bool(np.allclose(f["a_Si_H_rate"],(28.*f["Si_atoms_m2_s"]+1.008*h)*AMU/p.hydrogenated_density,rtol=1.e-12,atol=0.))
            hd=hydrogenated(f,p)
            ok["film_mean"]=same_measure(s["a_Si_H_A_min"],hd["full"]["mean_A_min"])
            ok["film_series"]=all(same_measure(v,stored["a_Si_H"][key][k]) for key,rpt in hd.items() for k,v in rpt.items() if k in stored["a_Si_H"][key] or k in REQUIRED_DEPOSITION)
            ok["film_mass"]=all(same_measure(float(f["area"][mask]@h[mask]),r.metadata["ledger"]["H"][key])
                    for key,mask in (("wafer",f["patch"]==2),("chamber",f["patch"]!=2)))
    with group("deposition_cv","deposition_rate"):
        ok["deposition_cv"]=same_measure(a["full"]["cv"],s.get("deposition_cv"))
        ok["deposition_rate"]=same_measure(a["full"]["mean_A_min"],s["deposition_A_min"])
    with group("element_projection"):
        ok["element_projection"]=all(same_measure(math.fsum(abs(r.nodes["element_residual_"+k])),s[k+"_local_L1_s"])
            and s[k+"_local_relative"]<1.e-5 for k in ("Ar","H","Si"))
    with group("projection_gap"):
        ok["projection_gap"]=all(0<=s[k+"_projection_gap_s"]<1.e-10*max(1.,s[k+"_gross_in_s"]) for k in ("Ar","H","Si"))
    with group("electron_heat"):
        energy=r.metadata["formation_audit"]
        gross=math.fsum(s[k] for k in ("cost_inelastic_W","cost_attachment_W","cost_recombination_W"))
        ok["electron_heat"]=abs(s.get("electronic_to_gas_W",0.)-p.electron_heat_fraction*energy["unassigned_energy_W"])<1.e-10*max(1.,abs(gross))
    if p.electron_heat_fraction:
        with group("thermal_transfer"):
            energy=m["formation_audit"]
            gross=math.fsum(s[k] for k in ("cost_inelastic_W","cost_attachment_W","cost_recombination_W"))
            ok["thermal_transfer"]=(same_measure(energy["thermalized_W"],s["electronic_to_gas_W"])
                and energy["transfer_fraction"]==p.electron_heat_fraction and
                abs(energy["remaining_unassigned_W"]+s["electronic_to_gas_W"]-energy["unassigned_energy_W"])<1.e-10*max(1.,abs(gross)))
    with group("channel_ledger"):
        energy=m["formation_audit"]
        gross=math.fsum(s[k] for k in ("cost_inelastic_W","cost_attachment_W","cost_recombination_W"))
        ok["channel_ledger"]=(r.metadata["audit_version"]==energy["audit_version"]==AUDIT_VERSION
            and abs(math.fsum(energy["channels_W"].values())-gross)<1.e-10*max(1.,abs(gross))
            and energy["channel_balance"]<1.e-10
            and same_measure(energy["unassigned_energy_W"],s["unassigned_energy_W"])
            and same_measure(r.metadata["unassigned_energy_W"],s["unassigned_energy_W"]))
    with group("ports"):
        ok["ports"]=all(same_measure(math.fsum(np.maximum(0.,sign*r.series[key+"_flow"])),s[key+"_"+direction])
            for key in ("inlet","exhaust") for direction,sign in (("forward",1.),("reverse",-1.)))
    with group("flow_mass_error"):
        ok["flow_mass_error"]=abs(s["flow_mass_error"])<1.e-6 and same_measure(
            math.fsum(abs(r.nodes["mass_residual"]))/s["inlet_kg_s"],s["flow_mass_error"])
    with group("real_flow"):
        ok["real_flow"]=all(same_measure(max(r.nodes[field]),s[key]) for field,key in
            (("Re_gap","gas_re"),("flow_inertia_ratio","flow_inertia_max"))) and same_measure(
            max(abs(r.nodes["pressure_delta"]))/p.pressure,s["pressure_variation_ratio"])
    with group("port_directions"):
        ok["port_directions"]=s["inlet_backflow"]==float(s["inlet_reverse"]>0)
        ok["port_directions"] &= s["outlet_backflow"]==float(s["exhaust_reverse"]>0)
    if actual is not None and actual>0:
        with group("stored_utilization"):
            ok["stored_utilization"]=abs(s["Si_utilization"]-si["wafer"]/actual)<1.e-10 and abs(sum(si["fractions"].values())-1)<1.e-5
    for k in ("eedf","eedf_density"):
        with group(k+"_energy",k):
            if not reconstructed:continue
            ids=r.mesh.kernel.gas_nodes
            weights=np.asarray(r.mesh.kernel.volumes)
            if k=="eedf_density":weights=weights*r.nodes["ne"][ids]
            u=r.series["energy_ev"]
            mean=float(weights@r.nodes["Te"][ids])/weights.sum()
            ok[k+"_energy"]=abs(float(r.series[k]@u)*(u[1]-u[0])/(1.5*mean)-1)<=.01
            ok[k]=abs(float(sum(r.series[k]))*(u[1]-u[0])-1.)<1.e-10
    with group("reverse_policy"):
        ok["reverse_policy"]=p.outlet_backflow_policy=="inert_reservoir" or s["exhaust_reverse"]==0.
    return ok


def certify(r,loading=False):
    from .power import ledger
    s=r.stats
    hybrid=r.metadata.get("collision_library",{}).get("hybrid",False)
    r.metadata.update(data_fidelity="hybrid_unvalidated" if hybrid else "synthetic",experimentally_validated=False,
                      design_eligible=False,recommendation_eligible=False)
    checks=certification(r)
    # Preserve the solver outcome separately from any post-finish downgrade.
    checks["solver"]=s.setdefault("solver_converged",s.get("converged",0.))==1.
    checks["power"]=bool(ledger(s)) and all(abs(row["residual_W"])/max(1.,abs(row["incoming_W"]),abs(row["outgoing_W"]))<.01
                                             for row in ledger(s).values())
    if loading:checks["solution_id"]=r.metadata.get("solution_id")==r.solution_id()
    status=r.metadata["certification_status"]
    for key,value in checks.items():
        status.setdefault(key,"passed" if value else "failed")
    # Recompute these derived warnings even for old archives.
    r.warnings[:]=[w for w in r.warnings if w not in ("silicon_budget","rate_cache_accuracy","witness_unavailable")]
    if status.get("witness_pairs")=="not_evaluated":r.warnings.append("witness_unavailable")
    if any(v=="failed" and (k.startswith(("witness","eedf")) or k=="moment_reconstruction_error")
           for k,v in status.items()):
        r.warnings.append("rate_cache_accuracy")
    decisions(r,checks)
    if not all(checks.values()):
        for k,v in checks.items():
            if not v:s["post_finish_failed_"+k]=1.
        if s.get("converged"):
            s.update(post_finish_check_failed=1.)
            r.warnings.append("post_finish_check_failed")
        s["converged"]=0.
        r.metadata["discharge_state"]="not_converged"
    return checks
