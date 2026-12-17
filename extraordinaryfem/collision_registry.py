"""User-owned electron collision catalogue. No automatic downloads.

Set EFEM_COLLISION_REGISTRY to a private directory outside the project.
Only this directory contains local paths and raw manifests. Entries reference
a file in place. Projects carry an immutable content pin, never that path.
"""
from __future__ import annotations

from dataclasses import dataclass,replace,asdict
from datetime import date
from pathlib import Path
import hashlib
import json
import math
import os
import re

import numpy as np

from .collision_data import CollisionDataset,CollisionCatalogue,CollisionSet,DIGEST,builtin
from .chemistry import KB
from .chem_model import AMU

ROOT=Path(__file__).resolve().parents[1]
PROCESSES=("momentum","excitation","dissociation","ionization","attachment")
KINDS=("measured","evaluated_review","theoretical","explicit_proxy","missing")
MANDATORY={"Ar":("momentum","ionization"),
           "SiH4":("momentum","dissociation","ionization","attachment"),
           "H2":("momentum","ionization")}


@dataclass(frozen=True)
class Pin:
    dataset_id:str
    version:str
    raw_sha256:str
    normalized_sha256:str

    def parameters(self):
        return {"collision_dataset_id":self.dataset_id,"collision_dataset_version":self.version,
                "collision_raw_sha256":self.raw_sha256,"collision_normalized_sha256":self.normalized_sha256}

    @classmethod
    def from_model(cls,p):
        return cls(p.collision_dataset_id,p.collision_dataset_version,
                   p.collision_raw_sha256,p.collision_normalized_sha256)


@dataclass(frozen=True)
class Preflight:
    passed:bool
    pin:Pin
    samples:list
    issues:list
    max_eV:float
    coverage:dict
    outside_limit:float
    energy_cells:int

    def public(self):return asdict(self)


def component(c):
    if c.kind in ("EFFECTIVE","ELASTIC"):return "momentum"
    if c.kind in ("IONIZATION","ATTACHMENT"):return c.kind.lower()
    if any(sum(n for k,n in b.products.items() if k!="e")>1 for b in c.branches):
        return "dissociation"
    return "excitation"


def coverage(manifest,classes,proxies,bundled_ar):
    """Missing is explicit. Proxies may supply only a momentum curve."""
    from .silane import NEUTRALS
    data={t:dict.fromkeys(PROCESSES,"missing") for t in NEUTRALS}
    if set(classes)!={c.id for c in manifest.channels}:raise ValueError("Classify every source channel")
    for c in manifest.channels:
        if c.target not in data:raise ValueError("Unsupported R1 target")
        origin=classes[c.id]
        if origin not in KINDS[:-1]:raise ValueError("Unknown channel provenance")
        process=component(c)
        old=data[c.target][process]
        data[c.target][process]=origin if old=="missing" else max((origin,old),key=KINDS.index)
    if bundled_ar:
        if any(c.target=="Ar" for c in manifest.channels):raise ValueError("Ambiguous Ar source")
        for process in ("momentum","excitation","ionization"):data["Ar"][process]="evaluated_review"
    for target,donor in proxies.items():
        if (target in MANDATORY or target not in data or donor not in data or
            data[target]["momentum"]!="missing" or data[donor]["momentum"] in ("explicit_proxy","missing")):
            raise ValueError("Invalid or chained momentum proxy")
        data[target]["momentum"]="explicit_proxy"
    return data


def _digest(info,rows):
    # Normalize units and endian representation. Include the classifications,
    # stoichiometry, branch laws and resolved proxy choices in the identity.
    desc={k:v for k,v in info.items() if k not in ("file","manifest","normalized_sha256")}
    model=info["manifest"].copy()
    model.pop("sha256")
    model["channels"]=[dict(c,units="eV,m2") for c in model["channels"]]
    h=hashlib.sha256(json.dumps([model,desc],sort_keys=True,separators=(",",":"),
                                 allow_nan=False).encode())
    for name,u,sigma,levels in rows:
        h.update(json.dumps([name,len(u),levels],allow_nan=False).encode())
        for a in (u,sigma):h.update(np.asarray(a,dtype="<f8").tobytes())
    return h.hexdigest()


def _key(dataset,version):
    if not (re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}",dataset) and
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}",version)):
        raise ValueError("Invalid catalogue ID/version")
    return dataset+"@"+version+".json"


class CollisionRegistry:
    def __init__(self,root=None):
        base=root or os.environ.get("EFEM_COLLISION_REGISTRY")
        if not base:raise ValueError("Set EFEM_COLLISION_REGISTRY for registered runs")
        self.root=Path(base).resolve()
        if self.root.is_relative_to(ROOT):raise ValueError("Registry must be outside the repository")

    def _file(self,dataset,version):
        f=self.root/_key(dataset,version)
        if f.resolve().parent!=self.root or f.is_symlink():raise ValueError("Invalid catalogue entry")
        return f

    def register(self,manifest,file,*,retrieved,classes,proxies=None,bundled_ar=False,synthetic=False):
        if manifest.origin!="user_local" or not manifest.license.strip():raise ValueError("User license required")
        if date.fromisoformat(retrieved)>date.today():raise ValueError("Invalid acquisition date")
        if type(synthetic) is not bool or type(bundled_ar) is not bool:
            raise ValueError("Specify explicit boolean flags")
        target=self._file(manifest.dataset_id,manifest.version)
        path=Path(file).resolve()
        if path.is_relative_to(ROOT) or not path.is_file():raise ValueError("Provide a regular external file")
        info=dict(file=str(path),manifest=manifest.model_dump(mode="json"),
                  retrieved=retrieved,classes=dict(classes),proxies=dict(proxies or {}),
                  bundled_ar=bool(bundled_ar),bundled_sha256=DIGEST if bundled_ar else None,
                  synthetic=bool(synthetic))
        pin,_,_,_=self._resolve(info)
        info["normalized_sha256"]=pin.normalized_sha256
        self.root.mkdir(parents=True,exist_ok=True)
        with target.open("x",encoding="utf8") as out:json.dump(info,out,sort_keys=True)
        return pin

    @staticmethod
    def _resolve(info,*,bins=480):
        from . import silane as si,silane_physics as phys
        manifest=CollisionDataset.model_validate(info["manifest"])
        if info["bundled_ar"] and info["bundled_sha256"]!=DIGEST:raise ValueError("Bundled Ar changed")
        for text in (manifest.source,manifest.doi or "",manifest.license):
            if len(text)>1024 or re.search(r"\b[A-Za-z]:/|(?:^|\s)~?/",text):
                raise ValueError("Use public bibliographic metadata")
            if any(t in text for t in ("\\","file:","\n","\r")) or text.startswith("/"):
                raise ValueError("Local paths are not public provenance")
        audit=coverage(manifest,info["classes"],info["proxies"],info["bundled_ar"])
        missing=[target+"/"+k for target,row in audit.items()
                 for k in MANDATORY.get(target,("momentum",)) if row[k]=="missing"]
        if missing:raise ValueError("Missing collision processes: "+", ".join(missing))
        net=phys.verification_network(si.mechanism())
        try:
            _,rows=manifest.register_local(info["file"],net,with_levels=True)
        except OSError:raise ValueError("Cannot read external collision source") from None
        key=_digest(info,rows)
        pin=Pin(manifest.dataset_id,manifest.version,manifest.sha256,key)
        if info.get("normalized_sha256",key)!=key:raise ValueError("Normalized digest mismatch")
        cat=CollisionCatalogue(manifest,rows,net,bins=bins)
        if info["bundled_ar"]:
            cat.blocks[:0]=builtin(("Ar",))
            cat.products.update({"Ar/8":dict(e=1,Ar_meta=1),"Ar/9":dict(e=1,Ar_meta=1),"Ar/31":dict(e=2,Ar_plus=1)})
        for target,donor in sorted(info["proxies"].items()):
            b=next(b for b in cat.blocks if b.target==donor and b.kind in ("ELASTIC","EFFECTIVE"))
            if b.kind!="ELASTIC":raise ValueError("Proxy must be an explicit elastic cross section")
            cat.blocks.append(replace(b,target=target,index=-1,label="explicit_proxy"))
        kinds=set(info["classes"].values())
        hybrid=bool(info["proxies"] or "explicit_proxy" in kinds or
                    (info["synthetic"] and kinds.intersection(("measured","evaluated_review"))))
        synthetic=info["synthetic"] or manifest.sha256==si.synthetic_dataset(True,qssa=True)[0].sha256
        meta=dict(sha256=pin.raw_sha256,manifest_digest=key,source=manifest.source,origin="user_local",
                  dataset_id=pin.dataset_id,version=pin.version,doi=manifest.doi,license=manifest.license,
                  retrieved=info["retrieved"],normalized_sha256=key,Ar_sha256=info["bundled_sha256"] or manifest.sha256,
                  products=cat.products,collision_coverage=audit,proxies=info["proxies"],synthetic=synthetic,
                  hybrid=hybrid)
        return pin,cat.blocks,meta,net

    def lookup(self,dataset_id,version):
        """Verify a local entry and return its portable pin; never pick latest."""
        path=self._file(dataset_id,version)
        try:
            if path.stat().st_size>16*1024**2:raise ValueError("Oversized manifest")
            info=json.loads(path.read_text(encoding="utf8"))
        except OSError:raise ValueError("Pinned collision dataset unavailable") from None
        pin=self._resolve(info)[0]
        if (pin.dataset_id,pin.version)!=(dataset_id,version):raise ValueError("Entry identity changed")
        return pin

    def resolve(self,pin,*,bins=480):
        try:
            f=self._file(pin.dataset_id,pin.version)
            if f.stat().st_size>16*1024**2:raise ValueError("Oversized manifest")
            entry=json.loads(f.read_text(encoding="utf8"))
        except OSError:raise ValueError("Pinned collision dataset unavailable") from None
        found,*data=self._resolve(entry,bins=bins)
        if found!=pin:raise ValueError("Collision dataset pin mismatch")
        return data

    def preflight(self,pin,model,fields=(10.,40.,80.,120.)):
        return preflight(pin,model,self.resolve(pin,bins=model.parameters.energy_cells),fields)


def preflight(pin,model,data,fields=(10.,40.,80.,120.)):
    """Independent forward signed Boltzmann scan on inlet and H2-rich states."""
    blocks,library,net=data
    from .silane import NEUTRALS
    p=model.parameters
    samples=[];issues=[];limit=1.e-6
    if pin.raw_sha256!=library["sha256"] or pin.normalized_sha256!=library["normalized_sha256"]:
        raise ValueError("Preflight pin mismatch")
    T=p.gas_temperature
    if len(fields)==0 or any(not math.isfinite(t) or t<=0 for t in fields):raise ValueError("Invalid preflight fields")
    for point,gas in (("inlet",p.gas),("hydrogen_rich",{"Ar":.05,"SiH4":.1,"H2":.85}),
                      ("all_targets",dict.fromkeys(NEUTRALS,1./len(NEUTRALS)))):
        swarm=CollisionSet({t:gas.get(t,0.) for t in NEUTRALS},T,bins=p.energy_cells,max_ev=120.,
                   frequency=p.microwave_frequency,density=p.pressure/(KB*T),include_zero=True,
                   blocks=blocks,masses={k:net.masses[net.gas.index(k)]/AMU for k in NEUTRALS})
        outside=np.zeros_like(swarm.u,dtype=bool)
        for b in blocks:
            if gas.get(b.target,0.)==0:continue
            outside|=swarm.u>b.energy[-1]
            if b.kind in ("ELASTIC","EFFECTIVE"):outside|=swarm.u<b.energy[0]
        for td in fields:
            a=swarm.direct(td,retain=True)
            row=dict(case=point,field_td=td,status=a["status"])
            if a["status"]=="ok":
                prob=a["F"]*np.sqrt(swarm.u)*swarm.du
                row.update({k:a[k] for k in ("mobility_N","diffusion_N","ionization_N","attachment_N",
                    "tail_probability","normalization_error","number_error","energy_error","closure_valid")})
                row.update(mean_eV=1.5*a["temperature"],outside_probability=float(prob[outside].sum()))
                ok=(a["closure_valid"] and np.all(np.isfinite(prob)) and min(prob)>=0 and
                    all(math.isfinite(row[k]) and row[k]>0 for k in ("mean_eV","mobility_N","diffusion_N"))
                    and all(math.isfinite(row[k]) and row[k]>=0 for k in ("ionization_N","attachment_N"))
                    and row["outside_probability"]<=limit and row["tail_probability"]<=limit
                    and max(abs(row[k]) for k in ("normalization_error","number_error","energy_error"))<1.e-8)
            else:ok=False
            row["passed"]=bool(ok)
            if not ok:issues.append(f"{point} at {td:g} Td")
            samples.append(row)
    return Preflight(not issues,pin,samples,issues,120.,library["collision_coverage"],limit,p.energy_cells)


def load_for_model(model):
    pin=Pin.from_model(model.parameters)
    data=CollisionRegistry().resolve(pin,bins=model.parameters.energy_cells)
    report=preflight(pin,model,data)
    if not report.passed:raise ValueError("Collision preflight failed: "+", ".join(report.issues))
    blocks,meta,_=data
    return blocks,meta|dict(preflight=report.public())
