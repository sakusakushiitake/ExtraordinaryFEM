"""BOLSIG-style data ingestion and EEDF integrals. SI except electron energy (eV)."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from datetime import date
from uuid import uuid4
from threading import Lock
import re
import gzip
import hashlib
import json
import os
import numpy as np

BUILTIN="iaa-2023"
KEY_PATTERN=r"^(iaa-2023|[0-9a-f]{64})(~[0-9]{1,4}(,[0-9]{1,4}){0,31})?$"
DIGEST="a203418d62b3ff62d34f0d1d8ad670df27058bd62bb7d88a8f1405a6bdfa1c1b"
EV=1.602176634e-19
ME=9.1093837139e-31
KB=1.380649e-23
# Same CODATA values and operation order as core/mesh.hpp.
EPS0=1./(1.25663706127e-6*299792458.*299792458.)
GAMMA=np.sqrt(2*EV/ME)
TARGETS=("Ar","N2","N")
MASSES={"Ar":39.948,"N2":28.0134,"N":14.0067}
HEADER=re.compile(r"(?m)^(EFFECTIVE|ELASTIC|EXCITATION|IONIZATION|ROTATION|ATTACHMENT)\s*$")

@dataclass(frozen=True)
class Channel:
    kind:str
    gas:str
    label:str
    threshold:float
    energy:np.ndarray
    sigma:np.ndarray
    level:int=-1
    start_ev:float=0
    degeneracy:float=1

    def interpolate(self,energy):
        energy=np.asarray(energy,dtype=float)
        if self.kind in ("ELASTIC","EFFECTIVE"):
            return np.interp(energy,self.energy,self.sigma)
        return np.where(energy>=self.threshold,np.interp(energy,self.energy,self.sigma,left=0,right=0),0)

    @property
    def info(self):
        return dict(kind=self.kind,target=self.gas,process=self.label,threshold_ev=self.threshold,
                    low_ev=self.energy[0],high_ev=self.energy[-1],points=len(self.energy))

def parse(text):
    """Parse the supported subset and turn malformed headers into data errors."""
    try:
        return _parse(text)
    except (IndexError,TypeError,AttributeError,OverflowError) as ex:
        raise ValueError("Incomplete BOLSIG collision block or malformed threshold") from ex

def _parse(text):
    chunks=re.split(r"(?m)^\s*-{5,}[ \t]*\r?$",text)
    channels=[]
    for header,block in zip(chunks[::2],chunks[1::2]):
        matches=list(HEADER.finditer(header))
        if not matches:continue
        if len(matches)!=1:raise ValueError("Incomplete BOLSIG collision block")
        match=matches[-1]
        kind=match.group(1)
        fields=header[match.end():].strip().splitlines()
        name=fields[0].strip()
        gas=re.split(r"\s|->|<->",name)[0].strip()
        if gas not in TARGETS:continue
        if kind=="ATTACHMENT":raise ValueError("Negative ion transport is required for attachment")
        level=-1;start=0.;deg=1.
        if kind=="ROTATION":
            level=int(re.search(r"J=(\d+)",name)[1])
            start,deg=map(float,fields[1].split()[:2])
            threshold=float(fields[2].split()[0])-start
        elif kind in ("ELASTIC","EFFECTIVE"):
            threshold=0.
        else:
            threshold=float(fields[1].split()[0])
        raw=np.fromstring(block.replace("D","E"),sep=" ").reshape(-1,2)
        if (len(raw)<2 or not np.isfinite(raw).all() or raw.min()<0 or not np.all(np.diff(raw[:,0])>0)
            or not np.isfinite(threshold) or threshold<0 or np.max(raw[:,1])>1e-12):
            raise ValueError(f"Invalid eV / m² data for {name}")
        if not np.isfinite(deg) or not np.isfinite(start) or deg<=0 or start<0:
            raise ValueError("Invalid statistical weight or rotational energy")
        if len(channels)>=1024:raise ValueError("Too many collision channels")
        raw.setflags(write=False)
        channels.append(Channel(kind,gas,name,threshold,raw[:,0],raw[:,1],level,start,deg))
    if not channels:raise ValueError("No valid Ar, N2 or N BOLSIG blocks")
    for gas in sorted({c.gas for c in channels}):
        if sum(c.kind in ("ELASTIC","EFFECTIVE") and c.gas==gas for c in channels)!=1:
            raise ValueError(f"Provide one momentum-transfer set for {gas}")
    return tuple(channels)

def directory():
    return Path(os.getenv("EFEM_HOME","runs")).resolve()/"chemistry"

def register(file,*,source,license_name,version,retrieved=None):
    """Register licensed local data by content hash. Files are never transmitted."""
    return register_bytes(Path(file).read_bytes(),source=source,license_name=license_name,version=version,retrieved=retrieved)


_writes=Lock()


def register_bytes(raw,*,source,license_name,version,retrieved=None):
    if len(raw)>20_000_000:raise ValueError("Cross-section file too large")
    channels=parse(raw.decode("utf-8-sig"))
    if not all(isinstance(x,str) and x.strip() for x in (source,license_name,version)):
        raise ValueError("Missing provenance")
    if retrieved:date.fromisoformat(retrieved)
    digest=hashlib.sha256(raw).hexdigest()
    d=directory();d.mkdir(parents=True,exist_ok=True)
    meta=dict(sha256=digest,source=source,license=license_name,version=version,
              retrieved=retrieved or date.today().isoformat(),units=["eV","m2"],channels=len(channels))
    with _writes:
        record=d/(digest+".json")
        target=d/(digest+".txt")
        if record.exists() and target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
                raise ValueError("Existing collision archive failed its integrity check")
            return digest
        for path,data in ((target,raw),(record,json.dumps(meta,ensure_ascii=False).encode("utf8"))):
            temp=path.with_suffix("."+uuid4().hex+".tmp")
            try:
                temp.write_bytes(data)
                os.replace(temp,path)
            finally:
                temp.unlink(missing_ok=True)
    return digest


def library():
    """List registered sets. The original byte streams stay local."""
    keys=[BUILTIN]+sorted(p.stem for p in directory().glob("*.json") if re.fullmatch("[0-9a-f]{64}",p.stem))
    return [{"key":k,"metadata":metadata(k)} for k in keys]


def duplicate_groups(channels):
    found={}
    for i,c in enumerate(channels):
        found.setdefault((c.gas,c.kind,c.label,c.threshold),[]).append(i)
    return [indices for indices in found.values() if len(indices)>1]

def select(key,omit):
    """Return a portable key excluding specified duplicate indices (zero based)."""
    if not re.fullmatch(KEY_PATTERN,key):raise ValueError("Invalid chemistry identifier")
    base=key.partition("~")[0]
    omit=list(omit)
    if not omit:return base
    if not all(type(i) is int and i>=0 for i in omit) or len(omit)>32 or len(set(omit))!=len(omit):
        raise ValueError("Choose up to 32 distinct collision indices")
    groups=duplicate_groups(load(base))
    if not set(omit).issubset(i for group in groups for i in group) or any(set(group)<=set(omit) for group in groups):
        raise ValueError("Only duplicate channels can be excluded. Keep at least one channel per group.")
    return base+"~"+",".join(map(str,sorted(omit)))


def selection(key):
    if hasattr(key,"rows"):return key,[]
    if not re.fullmatch(KEY_PATTERN,key):raise ValueError("Invalid chemistry identifier")
    base,_,drop=key.partition("~")
    indices=list(map(int,drop.split(","))) if drop else []
    if indices and select(base,indices)!=key:raise ValueError("Non-canonical collision selection")
    return base,indices


def metadata(key=BUILTIN):
    if hasattr(key,"rows"):return dict(sha256=str(key))
    if "~" in key:
        base,omit=selection(key)
        channels=load(base)
        md=metadata(base)
        return md|dict(base=base,omitted=omit,omitted_labels=[channels[i].label for i in omit],
                       channels=len(channels)-len(omit),selection_id=key,origin=md["origin"],dataset_id=key)
    if key==BUILTIN:
        return dict(origin="bundled_literature",dataset_id=BUILTIN,sha256=DIGEST,source="https://doi.org/10.5281/zenodo.8192503",
                    author="Anthony Schmalzried",license="CC BY 4.0",version="v1",
                    retrieved="2026-12-15",units=["eV","m2"])
    if not re.fullmatch("[0-9a-f]{64}",key):raise ValueError("Invalid chemistry identifier")
    path=directory()/(key+".json")
    if not path.is_file() or not path.with_suffix(".txt").is_file():
        raise ValueError("Cross sections are not registered locally. Import the original file or choose iaa-2023.")
    meta=json.loads(path.read_text(encoding="utf8"))
    if meta.get("sha256")!=key:raise ValueError("Cross-section metadata hash mismatch")
    # Provenance is derived on read; the registered JSON on disk is unchanged.
    return meta|{"origin":"user_registered","dataset_id":key}

def load(key=BUILTIN):
    if hasattr(key,"rows"):
        return tuple(Channel(b.kind,b.target,b.label,b.threshold,b.energy,b.sigma,
             *((b.levels[0][0][-1],*b.levels[0][1:]) if b.levels else ())) for b in key.rows)
    return _load(key,"" if key==BUILTIN else str(directory()))


@lru_cache(maxsize=8)
def _load(key,home):
    if "~" in key:
        base,omit=selection(key)
        return tuple(c for i,c in enumerate(load(base)) if i not in omit)
    meta=metadata(key)
    raw=(gzip.decompress(Path(__file__).with_name("data").joinpath("iaa-2023.txt.gz").read_bytes())
         if key==BUILTIN else (directory()/(key+".txt")).read_bytes())
    if hashlib.sha256(raw).hexdigest()!=meta["sha256"]:raise ValueError("Cross-section hash mismatch")
    return parse(raw.decode("utf-8-sig"))

def dissociative_fraction(u):
    def fit(th,a,b,c,d):
        x=np.maximum(1,u/th)
        return a*(1-1/x)**b*(np.log(x)+c+d/x)
    intact=fit(15.57,206.8,2.884,-.6964,2.346)
    frag=fit(24.23,1.829,2.998,99.23,-64.45)
    return frag/np.maximum(intact+frag,1e-60)

def channels_on_grid(key,energy,tg):
    raw=load(key)
    builtin=hasattr(key,"rows") or key.partition("~")[0]==BUILTIN
    if hasattr(key,"rows"):
        from .collision_data import legacy_label
        labels=(legacy_label(b.process) for b in key.rows)
    elif builtin:
        from .collision_data import legacy_labels
        labels=legacy_labels(load(BUILTIN),selection(key)[1])
    weights={x.level:x.degeneracy*np.exp(-x.start_ev*EV/(KB*tg)) for x in raw if x.level>=0}
    weight=sum(weights.values())
    # Pinned keys carry the rows that are genuinely the bundled IAA N2 ionization.
    di_rows=getattr(key,"di_rows",None)
    for i,c in enumerate(raw):
        s=c.interpolate(energy)
        if c.level>=0:s*=weights[c.level]/weight
        if c.gas=="N2" and c.kind=="IONIZATION" and builtin and (di_rows is None or i in di_rows):
            split=dissociative_fraction(energy)
            yield ("N2","IONIZATION","di",24.23,s*split)
            s=s*(1-split)
        if builtin:
            label=next(labels)
        # Registered legacy files have no digest-pinned block manifest.
        elif c.kind=="IONIZATION":
            label="di" if "N+ +" in c.label and c.gas=="N2" else "ion"
        elif "(N + N)" in c.label or re.search(r"->\s*(?:2\s*N|N\s*\+\s*N)",c.label):
            label="diss"
        elif c.gas=="Ar" and c.threshold<12. and ("3P2" in c.label or "3P0" in c.label or "meta" in c.label.lower()):
            label="meta"
        elif "(v=" in c.label:label="vibration"
        elif c.level>=0:label="rotation"
        elif "A3" in c.label:label="A"
        elif c.gas=="N2" and "B3" in c.label:label="B"
        elif c.gas=="N2" and "C3" in c.label:label="C"
        else:label="exc"
        yield c.gas,c.kind,label,c.threshold,s

def swarm_channels(key,energy,tg,ar_replacements=()):
    """Optional Ar substitutions for sensitivity tests, separate from reactor chemistry."""
    kinds={"ELASTIC":"elastic","EFFECTIVE":"elastic","EXCITATION":"excitation","IONIZATION":"ionization"}
    for row in channels_on_grid(key,energy,tg):
        if row[0]=="Ar" and kinds.get(row[1]) in ar_replacements:continue
        yield row
    if ar_replacements:
        from .pic import phelps_ar
        elastic,exc,ion=phelps_ar(energy)
        if "elastic" in ar_replacements:yield "Ar","ELASTIC","elastic",0.,elastic
        if "excitation" in ar_replacements:yield "Ar","EXCITATION","exc",11.55,np.where(energy>=11.55,exc,0.)
        if "ionization" in ar_replacements:yield "Ar","IONIZATION","ion",15.76,np.where(energy>=15.76,ion,0.)


def angular_response(a,omega):
    """First harmonic, exp(+i omega t); no pole regularization."""
    a,omega=np.broadcast_arrays(a,omega)
    if (not np.all(np.isfinite(a)) or not np.all(np.isfinite(omega))
            or np.any((a==0)&(omega==0))):
        raise ValueError("closure_invalid: singular angular response")
    return 1./(a+1j*omega)


class CrossSections:
    def __init__(self,key=BUILTIN,tg=300.,n=1200,max_ev=120.,*,vibrational_temperature=None,ar_replacements=(),
                 n2_predissociation="legacy",ar_resonance_model="off",n_excited_model="off",
                 kinetic_grid="uniform",n2_rotation="forward_only"):
        pinned=hasattr(key,"rows")
        if n2_predissociation!="legacy" and not pinned and key.partition("~")[0]!=BUILTIN:
            raise ValueError("N2 predissociation requires iaa-2023")
        if ar_resonance_model not in ("off","two_state") or n_excited_model not in ("off","state_resolved"):
            raise ValueError("Unknown excited-state model")
        if (ar_resonance_model!="off" or n_excited_model!="off") and not pinned and key.partition("~")[0]!=BUILTIN:
            raise ValueError("Excited-state product moments require iaa-2023")
        if pinned:
            # These moments read IAA target-local block positions.
            iaa=getattr(key,"iaa",frozenset(TARGETS))
            for active,gases,name in ((n2_predissociation!="legacy",{"N2"},"N2 predissociation"),
                                      (ar_resonance_model!="off",{"Ar"},"Ar resonance moments"),
                                      (n_excited_model!="off",{"N","N2"},"N excited-state moments")):
                if active and not gases<=iaa:
                    raise ValueError(f"{name} require the bundled {BUILTIN} data for "
                                     +", ".join(sorted(gases-iaa))+"; a custom dataset replaces it")
        if ar_resonance_model!="off" and "excitation" in ar_replacements:
            raise ValueError("Resolved Ar(4s) moments are incompatible with replaced Ar excitation")
        self.du=max_ev/n
        from .kinetic_grid import grid, rotation_weights, rotation_moment
        if kinetic_grid not in ("uniform","refined") or n2_rotation not in ("forward_only","reversible"):
            raise ValueError("Unknown kinetic grid or rotation model")
        self.refined=kinetic_grid=="refined"
        self.u,self.widths=grid(n,max_ev,self.refined)
        self.edges=np.r_[0.,self.u+.5*self.widths] if self.refined else None
        self.rot=None
        self.pairs=None
        if n2_rotation=="reversible":
            self.rot=rotation_weights(key,self.u,max_ev,tg)
        self.key=key;self.tg=tg
        self.mt={};self.elastic={}
        self.processes=[]
        self.channels={}
        self.gases=set()
        subtract=set()
        self.vibrational_temperature=vibrational_temperature
        data=list(swarm_channels(key,self.u,tg,ar_replacements))
        if vibrational_temperature is not None:
            from .vibration import pairs
            if self.refined:
                from .vibration import refined_pairs
                self.pairs=refined_pairs(key,self.u,self.widths,vibrational_temperature)
                i,j,down,up=self.pairs
                # These two rows only update the effective momentum data
                # and rate moments. The native solver gets sparse jumps.
                replacement=[("N2",kind,label,0.,np.bincount(ids,weights=a,minlength=len(self.u)))
                             for kind,label,ids,a in (("EXCITATION","vibration",i,down),
                                                       ("SUPERELASTIC","superelastic",j,up))]
            else:
                replacement=list(pairs(key,self.u,self.du,vibrational_temperature))
            before=sum(sig for gas,_,label,_,sig in data if gas=="N2" and label=="vibration")
            data=[a for a in data if a[0]!="N2" or a[2]!="vibration"]+replacement
            # Effective N2 momentum data contain ground-target inelastic
            # channels. Preserve the elastic part when replacing the ladder.
            delta=sum(a[4] for a in replacement)-before
        inelastic=[]
        for gas,kind,label,thr,sig in data:
            self.gases.add(gas)
            if kind in ("ELASTIC","EFFECTIVE"):
                self.mt[gas]=sig.copy()
                self.elastic[gas]=sig.copy()
                if kind=="EFFECTIVE":
                    subtract.add(gas)
                    if gas=="N2" and vibrational_temperature is not None:
                        self.mt[gas]+=delta
                        self.elastic[gas]+=delta
            else:
                inelastic.append((gas,sig))
                face=label=="rotation" and self.rot is not None
                sparse=label in ("vibration","superelastic") and self.pairs is not None
                if gas!="N2" or not (face or sparse):
                    self.processes.append((gas,thr,2 if kind=="IONIZATION" else 1,sig))
                self.channels[gas+"_"+label]=self.channels.get(gas+"_"+label,0)+sig
                self.channels[gas+"_loss"]=self.channels.get(gas+"_loss",0)+sig*thr
                cost=gas+"_"+label+"_loss"
                self.channels[cost]=self.channels.get(cost,0)+sig*thr
        for gas,sig in inelastic:
            if gas in subtract:self.elastic[gas]-=sig
            else:self.mt[gas]+=sig
        if self.rot is not None:
            # Retain forward physical channels in momentum accounting only.
            net=rotation_moment(self.u,self.rot,tg)/(self.u*self.widths)
            self.channels["N2_loss"]+=net-self.channels["N2_rotation_loss"]
            self.channels["N2_rotation_loss"]=net
        if self.pairs is not None:
            gap=self.u[i]-self.u[j]
            for label,ids,a in (("vibration",i,down*gap),("superelastic",j,-up*gap)):
                cost=np.bincount(ids,weights=a,minlength=len(self.u))
                self.channels["N2_"+label+"_loss"]=cost
                self.channels["N2_loss"]+=cost
        # Channel order fixes the column layout of the BLAS product below.
        # A hash-dependent layout changes rounding and the nonlinear trajectory.
        for gas in TARGETS:
            if gas not in self.gases:continue
            if pinned and gas in key.policies and np.min(self.elastic[gas]) < -1.e-32:
                if key.policies[gas]=="reject":raise ValueError(f"{gas}: negative elastic reconstruction")
                self.mt[gas]-=np.minimum(self.elastic[gas],0.)
            self.elastic[gas]=np.maximum(self.elastic[gas],0.)
            self.channels[gas+"_mt"]=self.mt[gas]
            self.channels[gas+"_elastic"]=self.elastic[gas]
            if not np.all(self.mt[gas]>0):raise ValueError(f"Missing momentum transfer for {gas}")

        if n2_predissociation!="legacy":
            self._predissociation(n2_predissociation)
        if ar_resonance_model!="off" or n_excited_model!="off":
            self._excited(ar_resonance_model,n_excited_model,n2_predissociation)

    def _excited(self,ar_mode,n_mode,n2_predissociation="legacy"):
        """Append rate-only product moments. Processes, momentum transfer,
        elastic data and every *_loss column stay untouched: the parent
        excitations already belong to <gas>_loss and the EEDF operator."""
        from .collision_data import excited_state_moments,n2_predissociation_table
        base,omit=selection(self.key)
        raw=load(base)
        groups={i:g for g in duplicate_groups(raw) for i in g}
        local={}
        for i,c in enumerate(raw):
            local.setdefault(c.gas,[]).append(i)
        for (gas,index),(name,threshold) in excited_state_moments(ar_mode,n_mode).items():
            if gas not in self.gases:continue
            i=local[gas][index]
            parent=raw[i]
            if parent.kind!="EXCITATION" or abs(parent.threshold-threshold)>1e-9:
                raise ValueError(f"Unexpected block for {name}: {parent.label}")
            # A canonical ~omit selection keeps one member of a duplicate group.
            kept=[j for j in groups.get(i,[i]) if j not in omit]
            self.channels[name]=sum((raw[j].interpolate(self.u) for j in kept),np.zeros_like(self.u))
        if n_mode=="state_resolved" and "N2" in self.gases:
            # Thermodynamic threshold for N2(X,0) -> N(4S) + N(2D) is 9.7537 + 2.384 = 12.1377 eV.
            # Exclude block 20 (a 1Pi_g), which predissociates to 2 N(4S) only.
            diss_2d=np.zeros_like(self.u)
            for index,(eta,gate) in n2_predissociation_table(n2_predissociation).items():
                if index==20:continue
                i=local["N2"][index]
                if i in omit:continue
                thr=max(gate or 0.,12.1377)
                branch=eta*raw[i].interpolate(self.u)
                branch[self.u<thr]=0.
                diss_2d+=branch
            self.channels["N2_diss_2D"]=np.minimum(diss_2d,self.channels["N2_diss"])

    def _predissociation(self,mode):
        """Reconstruct product moments only. Parent collisions retain all energy costs."""
        from .collision_data import n2_predissociation_table
        base,omit=selection(self.key)
        # Number before filtering, ionization splitting or vibration replacement.
        blocks=[(i,c) for i,c in enumerate(load(base)) if c.gas=="N2"]
        events=np.zeros_like(self.u)
        gap=np.zeros_like(self.u)
        for index,(eta,gate) in n2_predissociation_table(mode).items():
            i,parent=blocks[index]
            if i in omit:continue
            branch=eta*parent.interpolate(self.u)
            if gate is not None:
                branch[self.u<gate]=0.
                gap+=branch*(gate-parent.threshold)
            events+=branch
            if index==19:
                self.channels["N2_C"]=np.maximum(self.channels["N2_C"]-branch,0.)
        self.channels["N2_diss"]=events
        self.channels["N2_prediss_gap_ev"]=gap

    def coefficients(self,f):
        # integral v sigma(u) sqrt(u) F(u) du ; energy loss in eV m³/s
        # Keep the energy contraction independent of the BLAS thread partition.
        weights=self.u*np.asarray(list(self.channels.values()))
        # Sum contiguous energy rows pairwise. Avoid a rows x channels x energy
        # temporary, especially for extended or Coulomb grids.
        if self.refined:weights=weights*(self.widths/self.du)
        rows=np.ascontiguousarray(f)
        table=np.stack([np.sum(rows*w,axis=-1) for w in weights],axis=-1)*(GAMMA*self.du)
        return dict(zip(self.channels,np.moveaxis(table,-1,0)))

    def maxwell(self,te):
        f=np.exp(-self.u/np.atleast_1d(te)[:,None])
        if self.refined:return f/(f@(np.sqrt(self.u)*self.widths))[:,None]
        return f/((f@np.sqrt(self.u))*self.du)[:,None]

    def transport(self,mixture,f,omega_n,rates,ei=0.):
        """Complex flux mobility for exp(+iωt), and AC diffusion times N."""
        mt=sum(self.mt[k]*v for k,v in mixture.items())
        growth=sum(v*(rates.get(k+"_ion",0.)+rates.get(k+"_di",0.)-rates.get(k+"_attachment",0.))
                   for k,v in mixture.items())
        growth=np.atleast_1d(growth)[:,None]
        # The first angular harmonic includes temporal growth of the swarm.
        # Evaluate the mobility derivative at faces and diffusion at centres.
        uface=self.edges[1:-1] if self.refined else self.u[1:]-self.du*.5
        complex_rate=(growth+1j*omega_n)/GAMMA
        ei=np.atleast_1d(ei)[:,None]
        sf=.5*(mt[:-1]+mt[1:])+complex_rate/np.sqrt(uface)+ei/(uface*uface)
        sc=mt+complex_rate/np.sqrt(self.u)+ei/(self.u*self.u)
        cells=f*self.widths if self.refined else f
        h=1. if self.refined else self.du
        if any(k+"_attachment" in rates for k in mixture):
            for k,v in mixture.items():
                if k+"_attachment" not in rates:continue
                a=self.channels[k+"_attachment"]
                sf+=.5*v*((a[:-1]*np.sqrt(self.u[:-1])+a[1:]*np.sqrt(self.u[1:]))/np.sqrt(uface)
                          -a[:-1]-a[1:])
            if np.any(sf.real<=0) or np.any(sc.real<=0):
                raise ValueError("closure_invalid: nonpositive angular relaxation")
            return (-GAMMA/3*np.sum(np.diff(f,axis=1)*uface*angular_response(sf.real,sf.imag),axis=1),
                    GAMMA/3*np.sum(cells*self.u*angular_response(sc.real,sc.imag),axis=1)*h)
        mobility=-GAMMA/3*np.sum(np.diff(f,axis=1)*uface/sf,axis=1)
        diffusion=GAMMA/3*np.sum(cells*self.u/sc,axis=1)*h
        return mobility,diffusion

    def _swarm_inputs(self,mixture,omega_n):
        if not set(mixture)<=self.gases or abs(sum(mixture.values())-1)>1e-8:
            raise ValueError("No complete cross sections for the specified gas")
        mt=sum(self.mt[k]*v for k,v in mixture.items())
        recoil=sum(self.elastic[k]*(v*ME/(MASSES[k]*1.6605390666e-27)) for k,v in mixture.items())
        active=[(e,m,s*mixture[g]) for g,e,m,s in self.processes if mixture.get(g,0)>0]
        if not active:raise ValueError("No inelastic channels")
        args=(self.du,self.tg,omega_n,mt,recoil,*zip(*active))
        if not self.refined and self.rot is None:return args
        y=mixture.get("N2",0.)
        pairs=[]
        if y and self.pairs is not None:
            i,j,down,up=self.pairs
            pairs=list(zip(i.tolist(),j.tolist(),(y*down).tolist(),(y*up).tolist()))
        return (*args,self.edges if self.refined else [],self.rot*y if self.rot is not None else [],pairs)

    def _swarm(self,mixture,omega_n):
        from ._core import Swarm
        return Swarm(*self._swarm_inputs(mixture,omega_n))

    def solve(self,mixture,td,omega_n=0):
        sw=self._swarm(mixture,omega_n)
        f=np.array(sw.table(np.atleast_1d(td)))
        return self._moments(mixture,f,omega_n)

    def inverse(self,mixture,te,ionization,neutral_density,omega_n=0,electron_ion=True,*,cold_extension=False,zero_anchor=False):
        """Constrained EEPF and required rms E/N at specified effective Te and ne/N."""
        te,x=[np.atleast_1d(a).ravel() for a in np.broadcast_arrays(te,ionization)]
        sw=self._swarm(mixture,omega_n)
        solve=sw.inverse_grid if cold_extension else sw.inverse
        data=np.array(solve(te,x,neutral_density,electron_ion))
        if np.any(data[:,-1]<0):
            from .vibration import extend_cold
            extend_cold(self,sw,te,x,neutral_density,electron_ion,data,zero_anchor=zero_anchor)
        f=data[:,:-3]
        logl=data[:,-2]
        eps0=EPS0
        ei=np.pi*(EV/(4*np.pi*eps0))**2*logl*x*electron_ion
        return dict(self._moments(mixture,f,omega_n,ei),field_td=data[:,-3],cold_extension=data[:,-1]<0,
                    log_lambda=logl,ionization=x,iterations=data[:,-1],ei=ei)

    def _moments(self,mixture,f,omega_n,ei=0.):
        energy=f@(self.u**1.5*self.widths) if self.refined else f@(self.u**1.5)*self.du
        rates=self.coefficients(f)
        mobility,diffusion=self.transport(mixture,f,omega_n,rates,ei)
        return dict(energy_ev=energy,temperature=energy/1.5,F=f,mobility_N=mobility.real,
                    mobility_imag_N=mobility.imag,diffusion_N=diffusion.real,
                    diffusion_imag_N=diffusion.imag,rates=rates,u=self.u)

def cold_limit(first_center):
    """Minimum mean-energy temperature with margin for a nonnegative tail."""
    return first_center/1.5*1.001


def cold_knots(lo, first_center):
    """Include the fluid floor and its derivative probes when representable."""
    border=cold_limit(first_center)
    points=np.r_[.058,.060,np.geomspace(.064,max(.064,lo),18,endpoint=False)]
    # At a coarse resolution the first representable mean can exceed the
    # fluid floor. Keep that limitation visible through rate_range.
    return np.unique(points[(points>border)&(points<lo)])


@lru_cache(maxsize=12)
def rate_table(key,method,fraction,tg,pressure,frequency,energy_cells=1200,coulomb="off",extended=False,
               n2_predissociation="legacy",ar_resonance_model="off",n_excited_model="off",
               kinetic_grid="uniform",n2_rotation="forward_only",cold_rates="legacy"):
    mixture={k:v for k,v in {"Ar":1-fraction,"N2":fraction}.items() if v>0}
    xs=CrossSections(key,tg,n=energy_cells*(2 if extended else 1),max_ev=240. if extended else 120.,
                     n2_predissociation=n2_predissociation,ar_resonance_model=ar_resonance_model,
                     n_excited_model=n_excited_model,kinetic_grid=kinetic_grid,n2_rotation=n2_rotation)
    cold=cold_rates=="extended"
    for gas in mixture:
        if gas+"_ion" not in xs.channels:raise ValueError(f"Missing {gas} ionization")
    omega_n=2*np.pi*frequency*KB*tg/pressure
    ei=0.
    if coulomb!="off":
        # A common temperature axis avoids jumping between folds of Te(E/N).
        # x is ne/N at each spatial node. The representative gas temperature
        # in omega/N and the logarithm is the specified inlet temperature.
        temperatures=np.geomspace(max(.15 if fraction>=.5 else .55,1.5*KB*tg/EV),9.,104)
        if cold:temperatures=np.r_[cold_knots(temperatures[0],xs.u[0]),temperatures]
        x=np.r_[0.,np.geomspace(1.e-6,.003,10)]
        sol=xs.inverse(mixture,temperatures,x[:,None],pressure/(KB*tg),omega_n,coulomb=="ee_ei",cold_extension=cold)
        f=sol["F"];rates=sol["rates"];ei=sol["ei"]
        if cold:rates["cold_extension"]=sol["cold_extension"].astype(float)
        rates["ionization_grid"]=x
        rates["field_td"]=sol["field_td"]
        # Momentum loss for a small drift of an isotropic F: integrate
        # -2/3 gamma u^2 sigma_ei dF/du using the u=0 boundary limit.
        f0=np.maximum(0.,1.5*f[:,0]-.5*f[:,1])
        rates["ei_momentum_N"]=(2./3.)*GAMMA*ei*f0
    elif method=="maxwellian":
        temperatures=np.geomspace(.12,25,200)
        if cold:temperatures=np.r_[cold_knots(temperatures[0],xs.u[0]),temperatures]
        f=xs.maxwell(temperatures)
        rates=xs.coefficients(f)
    else:
        # Sample the effective heating field on a logarithmic grid.
        ratio=omega_n/1.2e-13
        td=np.concatenate([np.geomspace(.005,.6,25,endpoint=False),
             np.geomspace(.6,1000-580*min(ratio,1),104)])*np.hypot(1,ratio)
        if extended:
            td=np.r_[td,np.geomspace(td[-1],td[-1]*2.15,24)[1:]]
        sol=xs.solve(mixture,td,omega_n)
        temperatures=sol["temperature"];rates=sol["rates"];f=sol["F"]
        # Retain the high-field solution on a folded curve. Keep the cold
        # branch as well below the lowest temperature of the warm branch.
        idx=np.flatnonzero(np.r_[temperatures[:-1]<np.minimum.accumulate(temperatures[:0:-1])[::-1]-1e-8,True])
        temperatures=temperatures[idx];f=f[idx]
        rates={k:v[idx] for k,v in rates.items()}
        if cold:
            # Never insert an independently inverted solution into a
            # covered interval. Keep the selected forward branch on folds.
            extra=cold_knots(min(.15,temperatures[0]-1.e-8),xs.u[0])
            if len(extra):
                low=xs.inverse(mixture,extra,0.,pressure/(KB*tg),omega_n,False,cold_extension=True)
                temp=np.r_[extra,temperatures]
                order=temp.argsort()
                f=np.vstack((low["F"],f))[order]
                rates={k:np.r_[low["rates"][k],v][order] for k,v in rates.items()}
                rates["cold_extension"]=np.r_[low["cold_extension"],np.zeros(len(temperatures))][order]
                temperatures=temp[order]
        if not np.all(np.diff(temperatures)>0):raise ValueError("Non-monotone EEDF branch")
        if cold:
            # Explicit floor and probe knots inside the sweep use its
            # original linear interpolation (including the EEPF).
            for t in (.058,.060):
                j=int(temperatures.searchsorted(t))
                if j==0 or j==len(temperatures) or np.min(abs(temperatures-t))<1.e-8:continue
                w=(t-temperatures[j-1])/(temperatures[j]-temperatures[j-1])
                def insert(a):
                    return np.insert(a,j,(1-w)*a[j-1]+w*a[j],axis=0)
                temperatures=np.insert(temperatures,j,t)
                f=insert(f)
                rates={k:insert(v) for k,v in rates.items()}
    mobility,diffusion=xs.transport(mixture,f,0,rates,ei)
    rates["mobility_N"]=mobility.real
    rates["diffusion_N"]=diffusion.real
    ac,_=xs.transport(mixture,f,omega_n,rates,ei)
    resistivity=EV/(ME*ac)
    rates["ac_collision_N"]=resistivity.real
    rates["ac_inertia"]=resistivity.imag/omega_n if omega_n>0 else np.ones_like(ac.real)
    rates["temperature"]=temperatures
    return rates,xs.u,f

@lru_cache(maxsize=6)
def dc_swarm(key,fraction,tg,pressure,n2_predissociation="legacy",ar_resonance_model="off",n_excited_model="off",
             kinetic_grid="uniform",n2_rotation="forward_only"):
    """Local-field transport. Keep a long tail for the cathode fall."""
    mixture={k:v for k,v in {"Ar":1-fraction,"N2":fraction}.items() if v>0}
    reduced=np.geomspace(.08,5000.,142)
    xs=CrossSections(key,tg,n=4000,max_ev=800.,n2_predissociation=n2_predissociation,
                     ar_resonance_model=ar_resonance_model,n_excited_model=n_excited_model,kinetic_grid=kinetic_grid,n2_rotation=n2_rotation)
    swarm=xs.solve(mixture,reduced)
    ng=pressure/(KB*tg)
    field=reduced*1e-21*ng
    kion=sum(v*(swarm["rates"][k+"_ion"]+swarm["rates"].get(k+"_di",0.)) for k,v in mixture.items())
    mu=swarm["mobility_N"]/ng
    rates=dict(temperature=swarm["temperature"],field=field,electron_mu=mu,
             electron_D=swarm["diffusion_N"]/ng,townsend=kion*ng/(mu*field))
    return rates,xs.u,swarm["F"]

def excited_options(p):
    """Phase 2A/2B keyword arguments, empty at legacy defaults (stable cache keys)."""
    out={}
    if getattr(p,"ar_resonance_model","off")!="off":out["ar_resonance_model"]=p.ar_resonance_model
    if getattr(p,"n_excited_model","off")!="off":out["n_excited_model"]=p.n_excited_model
    if getattr(p,"kinetic_grid","uniform")!="uniform":out["kinetic_grid"]=p.kinetic_grid
    if getattr(p,"n2_rotation","forward_only")!="forward_only":out["n2_rotation"]=p.n2_rotation
    return out

def for_model(model):
    from .physics_db import rate_key,mechanism
    key=rate_key(model)
    p=model.parameters
    extra=excited_options(p)
    if p.mode=="dc_glow" and p.dc_model=="local_field":
        return dc_swarm(key,p.gas.get("N2",0),p.gas_temperature,p.pressure,
                        n2_predissociation=p.n2_predissociation,**extra)
    if model.kinetic_options()["cold_rates"]=="extended":extra["cold_rates"]="extended"
    freq=p.microwave_frequency if p.mode in ("icp","swp","microwave") else (
                          p.bias_frequency if p.mode in ("ccp","rf_fluid") else 0.)
    if p.rate_model=="local" or p.vibration_model=="transport":
        from .local_rates import build_local,axes
        grid=()
        if p.vibration_model=="transport":
            from .vibration import heavy_table
            grid=tuple(p.vibration_grid or [100.,1400.,2400.,3400.,4500.,5500.,7000.,8500.,10500.,13500.,18000.,27000.])
        table,u,f=build_local(key,p.eedf,p.pressure,freq,p.energy_cells,p.coulomb,axes(p),grid,
                              p.rate_model=="local",p.fast_rates,n2_predissociation=p.n2_predissociation,**extra)
        if grid:table=table|heavy_table(key,p.vib_ct_v4_rate,vv_heating=p.vv_heating,
                                   vv_rate_model=p.vv_rate_model,v4=p.vibration_vdf=="two_moment",
                                   pumping=p.vibration_pumping)
    else:
        table,u,f=rate_table(key,p.eedf,p.gas.get("N2",0),p.gas_temperature,p.pressure,
                              freq,p.energy_cells,p.coulomb,p.mode=="rf_fluid",n2_predissociation=p.n2_predissociation,
                              **extra)
    if model.discharge:table=table|mechanism(model).compile()
    return table,u,f
