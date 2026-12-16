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
from .collision_data import (CollisionDataset, CollisionChannel, ProductBranch,
                             Block, DIGEST, builtin)
from .local_rates import AdaptiveMomentCache, RateState, _curve, _digest
from .chemistry import KB, ME
from .pecvd import Feed, uniformity

IONS=("Ar_plus","SiH3_plus","SiH2_plus","H3_plus","SiH3_minus")
NEUTRALS=("Ar","Ar_meta","SiH4","SiH3","SiH2","SiH","H2","H","Si2H6")
SPECIES=("ne",*IONS,*NEUTRALS)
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


def synthetic_dataset():
    channels=[];blocks=[]
    for target in NEUTRALS[1:]:
        for j,(eth,m,prod) in enumerate([(0.,1,None)]+(EVENTS if target=="SiH4" else [])):
            kind="ELASTIC" if not j else {2:"IONIZATION",1:"EXCITATION",0:"ATTACHMENT"}[m]
            u=np.arange(0.,241.)
            if not j:sigma=6.e-20/(1.+u/120.)
            else:
                t=np.maximum(u/eth-1.,0.)
                sigma=1.e-20*[0.,1.6,.6,.38,.14,.018][j]*t/(1+t)**2
                if not m:sigma*=np.exp(-((u-7.)/3.)**2)
            channels.append(CollisionChannel(id=f"{target}/{j}",target=target,block=j,kind=kind,
                 threshold_ev=eth,source=SOURCE,energy_partition="kinetic" if not m else "equal" if m==2 else "threshold",
                 inclusion="partial" if m==2 else "exclusive",energy_ev=[eth,240.] if prod else [],
                 branches=[ProductBranch(products=prod,probability=[1.,1.])] if prod else []))
            samples="\n".join(f"{x:g} {y:.16e}" for x,y in zip(u,sigma))
            blocks.append(f"{kind}\n{target}\n{eth}\nPARAM.: Eth={eth} eV\n-----\n{samples}\n-----\n")
    raw="".join(blocks).encode()
    return CollisionDataset(dataset_id="R1-synthetic",version="1",source=SOURCE,license="project numerical fixture",
        origin="synthetic_ci",sha256=hashlib.sha256(raw).hexdigest(),channels=channels),raw


def collision_library(net,local):
    default,raw=synthetic_dataset()
    if local is None:
        manifest=default
        digest,rows=manifest.compile(net).verify(raw)
    else:
        manifest,path=local
        digest,rows=manifest.register_local(path,net)
    entries={c.id:c for c in manifest.channels}
    arrays={key:(u,s) for key,u,s in rows}
    if set(entries)!={c.id for c in default.channels}:raise ValueError("R1 requires its declared collision catalogue")
    data=list(builtin(("Ar",)))
    for ref in default.channels:
        c=entries[ref.id]
        if (c.target,c.block,c.kind,c.threshold_ev,c.branches,c.energy_partition)!=(
                ref.target,ref.block,ref.kind,ref.threshold_ev,ref.branches,ref.energy_partition):
            raise ValueError("Incompatible R1 reaction assignment")
        u,s=arrays[c.id]
        if c.kind=="ELASTIC" and not all(np.array_equal(v,w) for v,w in zip(arrays["H2/0"],(u,s))):
            raise ValueError("The reduced elastic family requires identical momentum curves")
        data.append(Block(c.target,c.block,c.kind,c.kind.lower(),c.id,c.threshold_ev,u,s,
                          {"IONIZATION":2,"ATTACHMENT":0}.get(c.kind,1),(),()))
    return data,dict(sha256=manifest.sha256,manifest_digest=digest,source=manifest.source,
                     origin=manifest.origin,version=manifest.version,license=manifest.license,
                     dataset_id=manifest.dataset_id,doi=manifest.doi,Ar_sha256=DIGEST)

class SilaneCache(AdaptiveMomentCache):
    """Three active partners initially. After promotion, the identical
    spectator elastic curves need only sum(x) and sum(x/m), exactly,
    including recoil. Full witnesses never use this transformation.
    """
    def __init__(self,p,net,blocks,source):
        self.p=p
        self.net=net
        self.masses={k:net.masses[net.gas.index(k)]/AMU for k in NEUTRALS}
        super().__init__(NEUTRALS,np.geomspace(.85,720.,156),bins=480,max_ev=120.,blocks=blocks,
            source_hash=source,mechanism_hash=net.digest,masses=self.masses,recoil=True)
        self.keys=("field_td","mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N",
                   "recoil_energy_N","ionization_N","attachment_N","loss/Ar","loss/SiH4/5",
                   "k/Ar/8","k/Ar/9","k/Ar/31",*(f"k/SiH4/{j}" for j in range(1,6)))
        self.linear=[3,4]
        self.model_key=_digest([self.model_key,p.pressure,p.microwave_frequency,self.keys])
        self.axes=[np.unique(np.r_[0.,.005,.01,.025,.05,np.linspace(.1,1.,19)]),
                   np.unique(np.r_[0.,.01,.025,.05,np.linspace(.1,1.,19)]),
                   [100.,200.,250.,300.,350.,425.,550.,700.,900.,1250.,1700.,2500.,5000.]]
        self.promoted=False
        self.active_partners=["Ar","SiH4","H2"]

    def promote(self):
        if self.promoted:return
        self.axes.append([1./self.masses["Si2H6"],.08,.20,.40,.60,.80,1./self.masses["H"]])
        self.promoted=True
        self.active_partners=list(self.targets)
        self.stats["promotions"]=1
        self.witness.clear()

    def state(self,point,te):
        ar,si,t,*inverse=point
        x=dict.fromkeys(self.targets,0.)
        x.update(Ar=ar,SiH4=(1.-ar)*si)
        rest=(1.-ar)*(1.-si)
        if inverse:
            lo=1./self.masses["Si2H6"];hi=1./self.masses["H"]
            # Exact physical endpoints, no log floors.
            f=(inverse[0]-lo)/(hi-lo)
            if inverse[0]>hi or inverse[0]<lo:raise ValueError("Invalid reduced recoil coordinate")
            x.update(H=f*rest,Si2H6=(1-f)*rest)
        else:x.update(H2=rest)
        return self.full_state(x,t,te)

    def full_state(self,x,t,te):
        N=self.p.pressure/(KB*t)
        return RateState(tuple(x[k] for k in self.targets),t,N,2.*math.pi*self.p.microwave_frequency/N,te)

    def record(self,gas,td,retain=False):
        row,raw=self._record(gas,td,self._options_off,retain)
        row["loss/Ar"]=math.fsum(v for k,v in raw["costs"].items() if k.startswith("Ar/"))
        return row,raw

    _options_off={"coulomb":"off","electron_density":0.,"ion_z2_density":None}

    def build(self,key,lo,hi,current):
        point=key[1]
        gas=self._gas(self.state(point,lo))
        rows={}
        calls=0
        for td in self.fields:
            calls+=1
            try:r,a=self.record(gas,td)
            except ValueError as exc:
                if "cutoff" in str(exc) and rows:break
                raise
            t=a["temperature"]
            if rows and t<=max(rows):rows.clear()
            rows[t]=r
            if t>7.5:break
        if not rows or not min(rows)<=lo<=hi<=max(rows):
            raise ValueError(f"closure_invalid: requested {lo}..{hi}, valid hot arc {min(rows)}..{max(rows)}")
        return _curve(rows,self.keys),calls,((1,),0,min(rows),max(rows))

    def prepare_icp(self,requests):
        bounds={tuple(x[:-2]):x[-2:] for x in requests}
        self.stats["temporary_peak_bytes"]=max(self.stats.get("temporary_peak_bytes",0),1024*len(bounds))
        self.active=self._publish(self.axes,bounds)
        for key,(lo,hi) in bounds.items():
            self.check_branches([self.topology[0,key]],lo,hi)
        self.stats["request_peak_vertices"]=max(len(bounds),self.stats.get("request_peak_vertices",0))
        return self.active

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
        elastic=next(b for b in self.blocks if b.target=="H2" and not b.index)
        ar=next(b for b in self.blocks if b.target=="Ar" and not b.index)
        ratio_min=np.min(np.interp(elastic.energy,ar.energy,ar.sigma)/elastic.sigma)
        frac_ar=n["Ar"]/total
        contribution=omitted/((1.-frac_ar)+frac_ar*ratio_min)
        if self.promoted:
            moment=sum(n[k]*AMU/self.net.masses[self.net.gas.index(k)] for k in spectator)
            points.append(np.divide(moment,rest,out=np.full_like(rest,1./self.masses["H2"]),where=rest>0))
        self.stats["omitted_fraction_max"]=float(omitted.max())
        self.stats["promotion_indicator"]=float(contribution.max())
        if not self.promoted and contribution.max()>.005:return "promote"
        point=np.stack(points,axis=1)
        V=np.asarray(mesh.kernel.volumes)
        frac={k:a/total for k,a in n.items()}
        regions={};knots={}
        ion=np.empty_like(te);att=np.empty_like(te)
        w=np.stack((V/V.sum(),V*ne/(V@ne)),axis=1)
        for i,(x,t) in enumerate(zip(point,te)):
            support=self.active.weights(x,t)
            key=(tuple(dict.fromkeys(tuple(q) for q,_,_ in support)),math.floor(8*math.log(t)))
            regions.setdefault(key,i)
            approx=self.active.evaluate(x,t,0,False)
            ion[i]=ne[i]*(n["Ar"][i]*approx["k/Ar/31"]+n["SiH4"][i]*(approx["k/SiH4/1"]+approx["k/SiH4/2"]))
            att[i]=ne[i]*n["SiH4"][i]*approx["k/SiH4/5"]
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
        errors=dict(mobility=0.,diffusion=0.,conductivity=0.,major=0.,trace=0.,loss=0.,growth=0.)
        start=perf_counter()
        for i in query:
            x,t=point[i],te[i]
            full={k:float(frac[k][i]) for k in self.targets}
            state=self.full_state(full,tg[i],t)
            gas=self._gas(state)
            a=self.active.evaluate(x,t,0,False)
            td=a["field_td"]
            slope=self.active.evaluate(x,t,0,True)["field_td"]
            for _ in range(14):
                ref,b=self.record(gas,td)
                self.stats["direct_solves"]+=1
                if abs(b["temperature"]-t)<1.e-8*t:break
                td+=slope*(t-b["temperature"])
            else:raise ValueError("closure_invalid: full-composition energy inversion")
            def test(group,key,used,exact,limit,den=None):
                err=abs(used-exact)/(max(1.e-21,abs(exact)) if den is None else den)
                if not np.isfinite(err):raise ValueError("Nonfinite full witness")
                errors[group]=max(err,errors[group])
                if err>limit:self.failures.append(x)
                if not self.worst or err>self.worst["error"]:
                    def actual(a):return [a.real,a.imag] if isinstance(a,complex) else float(a)
                    self.worst=dict(category=group,channel=key,error=float(err),node=int(ids[i]),
                        rz_m=mesh.points[ids[i]].tolist(),composition=full,Te=float(t),Tg=float(tg[i]),
                        direct=actual(exact),interpolated=actual(used))
            for k in ("mobility","diffusion"):test(k,k,a[k+"_N"],ref[k+"_N"],.01)
            def ac(row):return complex(row["mobility_ac_real_N"],row["mobility_ac_imag_N"])
            test("conductivity","complex",ac(a),ac(ref),.01)
            for k in ("recoil_energy_N","loss/Ar","loss/SiH4/5"):
                test("loss",k,a[k],ref[k],.02)
            rates={k:full[k.split("/")[1]]*ref[k] for k in self.keys if k.startswith("k/")}
            for k,v in rates.items():
                if not full[k.split("/")[1]]:continue
                major=v>=.01*sum(rates.values())
                test("major" if major else "trace",k,a[k],ref[k],.02 if major else .05)
            def impact(row):
                return (full["Ar"]*row["k/Ar/31"]+full["SiH4"]*(row["k/SiH4/1"]+row["k/SiH4/2"]),
                        full["SiH4"]*row["k/SiH4/5"])
            ki,ka=impact(a)
            ri,ra=ref["ionization_N"],ref["attachment_N"]
            test("major","ionization",ki,ri,.02);test("major","attachment",ka,ra,.02)
            test("growth","net",ki-ka,ri-ra,.01,ri+ra+1.e-21)
            used=sum(a[f"k/SiH4/{k}"]*e for k,(e,_,_) in enumerate(EVENTS[:4],1))
            true=sum(ref[f"loss/SiH4/{k}"] for k in range(1,5))
            test("loss","silane",used,true,.02)
            self.stats["witness_checks"]+=1
        self.stats.update({"witness_"+k+"_error":float(v) for k,v in errors.items()})
        self.stats["seconds_direct"]+=perf_counter()-start
        if self.failures:return "refine" if self.promoted else "promote"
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
               film_density=p.film_density,recomb_index=0,fraction_n2=x,reactive_mixture=0.,driver_tol=4.e-7)
    cfg.update(options or {})
    data=dict(feed=weights/sum(weights),K0=[1.55e-4,1.7e-4,1.8e-4,5.e-4,1.7e-4],
              thresholds=[0.,0.,0.,*(a if m else 0. for a,m,_ in EVENTS)])
    if init is not None:
        data.update(init)
        cfg["warm"]=1.
    native=mesh.kernel
    raw=native.coupled_plasma(cfg,[a.numeric() for a in model.materials],net.native,data,cache,progress)
    raw["stats"].setdefault("converged",0.)
    raw["surface"]={k[8:]:raw["series"].pop(k) for k in list(raw["series"]) if k.startswith("surface_")}
    return raw

def seed(nodes,mesh,ratio=1.):
    ids=mesh.kernel.gas_nodes
    values={k:nodes[k][ids] for k in ("Te","Tg","potential",*(f"Y{i}" for i in range(6,15)))}
    for k in ("ne",*IONS):values[k]=nodes[k][ids]*ratio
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


def assemble_result(model,mesh,raw):
    p=model.parameters
    s=raw["stats"];f=raw["surface"];series=raw["series"]
    wafer=f["patch"]==2
    order=np.argsort(f["r"][wafer])
    for k in ("r","area","ion_flux","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux",
              "deposition_rate","Si_atoms_m2_s","theta_H_ads","theta_vacant"):
        series[k]=f[k][wafer][order]
    rates=deposition(f,p)
    s["deposition_A_min"]=rates["full"]["mean_A_min"]
    if rates["full"]["cv"] is not None:s["deposition_cv"]=rates["full"]["cv"]
    feed=Feed(composition=p.gas,sccm=p.flow_sccm)
    si=feed.particles_s*p.gas["SiH4"]
    s["Si_feed_error"]=abs(s["Si_in_s"]-si)/max(1.,si)
    s["Si_ledger_error"]=abs(rates["full"]["integral_atoms_s"]-s["Si_wafer_s"])/max(1.,s["Si_wafer_s"])
    ledger={}
    for k in ("Ar","Si","H"):
        ledger[k]=dict(inlet=s[k+"_in_s"],exhaust=s[k+"_exhaust_s"],wafer=s[k+"_wafer_s"],
                       chamber=s[k+"_chamber_s"],storage=0.,residual=s[k+"_balance"])
    ledger["Si"].update(nominal=si,nominal_limit_A_min=si*28.*AMU*60.e10/(rates["full"]["area_m2"]*p.film_density))
    fractions=None
    if si:
        fractions={k:ledger["Si"][k]/si for k in ("wafer","chamber","exhaust","storage")}
        s["Si_utilization"]=fractions["wafer"]
    ledger["Si"]["fractions"]=fractions
    return ledger,rates


def solve(model,mesh,initial,progress,local=None):
    p=model.parameters
    net=mechanism().compile()
    blocks,library=collision_library(net,local)
    cache=SilaneCache(p,net,blocks,library["manifest_digest"])
    stages=[]
    init=None
    if initial is not None:
        if "SiH4" not in initial.model.parameters.gas:raise ValueError("Incompatible initial solution")
        init=initial.initial_state(mesh)
        init={k:v for k,v in init.items() if k in ("ne",*IONS,"Te","Tg","potential",*(f"Y{i}" for i in range(6,15)))}
        old=initial.model.parameters
        if old.gas["SiH4"]!=p.gas["SiH4"]:
            x=p.gas["SiH4"]
            for k in ("SiH3_plus","SiH2_plus","H3_plus","SiH3_minus"):
                init[k]=init[k] if x else np.zeros_like(init[k])
            if not x:
                for j in range(8,15):init["Y"+str(j)]=np.zeros_like(init["Y6"])
                init["Y6"]=1.-init["Y7"]
            elif not old.gas["SiH4"]:
                init["Y8"]=x*init["Y6"];init["Y6"]*=1.-x
            init["ne"]=sum(init[k] for k in IONS[:4])-init["SiH3_minus"]
        for k in ("ne",*IONS):init[k]=init[k]*(p.microwave_power/old.microwave_power)
        if len(initial.metadata.get("active_collision_partners",[]))>3:cache.promote()
    kind="cold" if init is None else "continuation"
    start=start_id(mesh,init,p)
    remaining=p.max_iterations
    powers=[p.microwave_power]
    if initial is None and p.gas["SiH4"]>.5 and p.microwave_power>120 and remaining>=100:
        powers=[w for w in (50.,100.,200.,350.) if w<p.microwave_power]+powers
    accepted=False
    cumulative={}
    for index,w in enumerate(powers):
        if index:
            for k in ("ne",*IONS):init[k]=init[k]*(w/powers[index-1])
        for level in range(6):
            if remaining<=0:break
            def cb(i,stats):
                if progress:progress(i+p.max_iterations-remaining,stats|dict(continuation_power=w))
            raw=run_native(model,mesh,cache,init,progress=cb if progress else None,
                    options=dict(power=w,max_iterations=remaining))
            s=raw["stats"]
            remaining-=int(s["iterations"])
            for k,v in s.items():
                if k.startswith("seconds_") or k in ("factor_reuses","stokes_reuses","charge_factorizations",
                        "charge_krylov_steps","stokes_factorizations","coupled_fallbacks","charge_double_fallbacks"):
                    cumulative[k]=cumulative.get(k,0.)+v
            stage=dict(power=w,iterations=int(s["iterations"]),residual=s["residual"],
                       converged=bool(s["converged"]),promoted=cache.promoted)
            stages.append(stage)
            if not s["converged"]:break
            action=cache.inspect(raw,mesh)
            stage["witness"]=action
            init=seed(raw["nodes"],mesh)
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
    s["iterations"]=p.max_iterations-remaining
    s["converged"]=float(accepted)
    s["interpolation_hits"]=s["iterations"]*len(mesh.kernel.gas_nodes)
    s["c2_peak_bytes"]=sum(s[k] for k in ("moment_cache_peak_bytes","index_peak_bytes",
                            "transport_scratch_peak_bytes","reconstruction_peak_bytes","temporary_peak_bytes"))
    if not accepted:
        raw["warnings"].append("not_converged")
        if "witness" in stages[-1]:raw["warnings"].append("rate_cache_accuracy")
    ledger,rates=assemble_result(model,mesh,raw)
    raw["warnings"].append("synthetic_plasma")
    if s["alpha_s_max"]>=1.:raw["warnings"].append("electronegative_edge")
    if max(raw["nodes"]["Kn_gap"])>=.01:raw["warnings"].append("knudsen_slip")
    return raw,dict(plasma_model="CoupledDriver",data_fidelity="synthetic",experimentally_validated=False,
        collision_manifest_sha256=library["sha256"],collision_library=library,chemistry_digest=net.digest,
        ledger=ledger,wafer_deposition=rates,requested_initial=dict(kind=kind,parent_solution_id=initial.solution_id() if initial is not None else None),
        effective_initial=kind,parent_discarded=False,effective_initial_hash=start,branch_independent=True,
        moment_witness_worst=getattr(cache,"worst",None),witness_nodes=getattr(cache,"witness_nodes",{}),
        active_collision_partners=cache.active_partners,thermochemistry_complete=False,
        excluded_reactions=EXCLUDED,continuation_stages=stages,discharge_state="sustained" if accepted else "not_converged",
        ports="neutral Danckwerts inflow, pressure outlet; charged particle screens",
        ion_closure="Synthetic low-field K0, impact energy = local drop plus species Bohm kinetic energy",
        thermal_closure="Common neutral mass diffusivity, sensible enthalpy, elastic recoil and ion work")


def certification(r):
    from .oxygen import STRICT_LIMITS,CACHE_LIMITS
    s=r.stats
    limits=STRICT_LIMITS|dict(mass_error=1.e-5,Si_feed_error=1.e-8,Si_ledger_error=1.e-8,
        momentum_residual=1.e-6,continuity_residual=1.e-6,site_error=1.e-10,worst_power_error=.01,mass_flux_closure=1.e-8)
    ok={k:abs(s.get(k,np.inf))<limit for k,limit in limits.items()}
    ok.update({k:abs(s.get(k,np.inf))<=limit for k,limit in CACHE_LIMITS.items()})
    ok.update({k:s.get(k)==v for k,v in (("eta",1.),("pseudo_inverse_dt",0.),("inductive_fraction",1.))})
    ok["witness"]=bool(s.get("witness_checks") and s["witness_checks"]==s.get("witness_regions") and r.metadata.get("moment_witness_worst"))
    for k in SPECIES:
        ok[k]=k in r.nodes and len(r.nodes[k])==len(r.mesh.points) and bool(np.all(r.nodes[k]>=0.))
    p=r.model.parameters
    try:
        f=r.surface
        a=deposition(f,p)
        si=r.metadata["ledger"]["Si"]
        nominal=Feed(composition=p.gas,sccm=p.flow_sccm).particles_s*p.gas["SiH4"]
        ok["manifest"]=r.metadata["collision_manifest_sha256"]==r.metadata["collision_library"]["sha256"]
        ok["witness_extrema"]=set(("omitted_min","omitted_max","ionization","attachment","deposition",
                                   "gradient_a","gradient_b","front"))<=r.metadata["witness_nodes"].keys()
        ok["site"]=float(np.max(abs(f["theta_vacant"]+f["theta_H_ads"]-1)))<1.e-10
        ok["surface"]=bool((f["area"]>0).all() and (f["Si_atoms_m2_s"]>=0.).all() and
            np.allclose(f["deposition_rate"],f["Si_atoms_m2_s"]*28.*AMU/p.film_density,rtol=1.e-12,atol=0.))
        ok["wafer"]=abs(a["full"]["integral_atoms_s"]-si["wafer"])<1.e-8*max(si["wafer"],1.)
        ok["feed"]=abs(si["inlet"]-nominal)<1.e-8*max(1.,nominal)
        ok["utilization"]=(0<=si["wafer"]<=nominal and
            abs(sum(si[k] for k in ("wafer","chamber","exhaust","storage"))-nominal)<1.e-5*max(1.,nominal))
        for k in ("Ar","H","Si"):
            l=r.metadata["ledger"][k]
            ok["balance_"+k]=abs(l["inlet"]-l["wafer"]-l["chamber"]-l["storage"]-l["exhaust"])<1.e-5*max(1.,l["inlet"])
        ok["Si_surface_chamber"]=abs(float(f["area"][f["patch"]!=2]@f["Si_atoms_m2_s"][f["patch"]!=2])-si["chamber"])<1.e-8*max(1.,si["chamber"])
        ok["wafer_area"]=abs(a["full"]["area_m2"]/(math.pi*r.model.geometry.wafer_radius**2)-1)<1.e-12
        ok["stored_deposition"]=abs(a["full"]["mean_A_min"]-r.metadata["wafer_deposition"]["full"]["mean_A_min"])<1.e-9
        if nominal:
            ok["stored_utilization"]=abs(s["Si_utilization"]-si["wafer"]/nominal)<1.e-10 and abs(sum(si["fractions"].values())-1)<1.e-5
        ids=r.mesh.kernel.gas_nodes
        volumes=np.asarray(r.mesh.kernel.volumes)
        for k,weights in (("eedf",volumes),("eedf_density",volumes*r.nodes["ne"][ids])):
            u=r.series["energy_ev"]
            mean=float(weights@r.nodes["Te"][ids])/weights.sum()
            ok[k+"_energy"]=abs(float(r.series[k]@u)*(u[1]-u[0])/(1.5*mean)-1)<=.01
            ok[k]=abs(float(sum(r.series[k]))*(u[1]-u[0])-1.)<1.e-10
    except (KeyError,ValueError,IndexError,TypeError):ok["complete"]=False
    return ok


def certify(r,loading=False):
    from .power import ledger
    s=r.stats
    r.metadata.update(data_fidelity="synthetic",experimentally_validated=False)
    checks=certification(r)
    checks["solver"]=s.get("converged")==1.
    checks["power"]=bool(ledger(s)) and all(abs(row["residual_W"])/max(1.,abs(row["incoming_W"]),abs(row["outgoing_W"]))<.01
                                             for row in ledger(s).values())
    if loading:checks["solution_id"]=r.metadata.get("solution_id")==r.solution_id()
    if not all(checks.values()):
        for k,v in checks.items():
            if not v:s["post_finish_failed_"+k]=1.
        if any(not v and (k.startswith("witness") or k.startswith("eedf") or k=="moment_reconstruction_error")
               for k,v in checks.items()) and "rate_cache_accuracy" not in r.warnings:
            r.warnings.append("rate_cache_accuracy")
        if s.get("converged"):
            s.update(post_finish_check_failed=1.)
            r.warnings.append("post_finish_check_failed")
        s["converged"]=0.
        r.metadata["discharge_state"]="not_converged"
    return checks
