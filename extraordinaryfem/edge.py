"""Axisymmetric postprocessor for a *frozen* RF ion sheath and test ions.

The lower plane is the wafer, a flush powered extension, a dielectric
guard and a co-planar ground plane. The edge problem intentionally does
not update the RF circuit, bulk plasma or ion space charge.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Literal

import h5py
import numpy as np
from pydantic import Field,field_validator,model_validator
from . import _core
from .config import Strict,quantity
from .ions import ARN_IONS,CLUSTER_IONS,IONS,ION_SPECS,EPS0,EV,_conditions,_flux_coverage


class EdgeStudy(Strict):
    boundary:Literal["dielectric","linear","planar"]="dielectric"
    density:Literal["average","flux"]="average"
    permittivity:float=Field(default=3.8,ge=1,le=1.e4)
    thickness:float=Field(default=.002,ge=1.e-5,le=.1)
    backing_fraction:float=Field(default=0.,ge=0.,le=1.)
    phases:int=Field(default=32,ge=8,le=512)
    guard_cells:int=Field(default=8,ge=2,le=65)
    axial_cells:int=Field(default=64,ge=12,le=512)
    radial_cells:int=Field(default=64,ge=12,le=512)
    tolerance:float=Field(default=1.e-7,ge=1.e-10,le=1.e-3)
    # Injection is restricted to the footprint of the driven electrode
    # by default. Extension past the electrode is a sensitivity test.
    launch_extension:float=Field(default=0.,ge=0.,le=.5)
    samples:int=Field(default=4096,ge=0,le=500000)
    bins:int=Field(default=60,ge=4,le=512)
    tracks:int=Field(default=24,ge=0,le=128)
    seed:int=Field(default=237,ge=0,le=2**32-1)
    phase_steps:int=Field(default=48,ge=8,le=2048)
    cell_step:float=Field(default=.6,ge=.02,le=1.)
    max_steps:int=Field(default=100000,ge=8,le=1000000)
    ions:list[Literal["Ar_plus","N2_plus","N_plus","N4_plus","N3_plus","ArN_plus","ArN2_plus","Ar2_plus"]]=Field(
        default_factory=lambda:list(IONS),min_length=1,max_length=len(ION_SPECS))
    collisions:Literal["off","constant","phelps"]="phelps"
    thermal:bool=True

    @field_validator("thickness","launch_extension",mode="before")
    @classmethod
    def length(cls,v):
        return quantity("gap",v)

    @model_validator(mode="after")
    def check(self):
        if self.density=="flux" and self.boundary=="planar":
            raise ValueError("Use the average density in the one-dimensional limit")
        if len(set(self.ions))!=len(self.ions):
            raise ValueError("Duplicate ion species")
        return self


def _surface(r,key):
    x,y=r.wafer["r"],r.wafer[key]
    if r.ring.data:
        x=np.r_[x,r.ring["r"][1:]]
        tail=r.ring[key][1:] if key in r.ring.data else np.zeros(len(r.ring["r"])-1)
        y=np.r_[y,tail]
    return x,y


def _grid(g,o,height):
    # Monotone spacing toward electrode edge. Split at both ring
    # boundaries and keep a distinct cell even with very narrow rings.
    w=g.wafer_radius
    rp=g.powered_radius
    rg=rp+g.guard
    if not w>0 or not g.radius>rg:
        raise ValueError("The guard must lie between powered and outer radii")
    x=np.linspace(0.,1.,o.radial_cells+1)
    a=w*(1-(1-x)*(.18+.82*(1-x)))
    dr=w*.18/o.radial_cells
    if rp>w:
        n=max(1,min(128,int(np.ceil((rp-w)/dr))))
        a=np.r_[a[:-1],np.linspace(w,rp,n+1)]
    guard=np.linspace(rp,rg,o.guard_cells+1)
    n=max(8,min(128,int(np.ceil((g.radius-rg)/dr/3))))
    x=np.linspace(0.,1.,n+1)
    b=rg+(g.radius-rg)*x*(.20+.80*x)
    r=np.r_[a,guard[1:-1],b]
    z=height*np.linspace(0,1,o.axial_cells+1)
    return r,z,len(a)


def _prepare(res,o):
    s=res.series
    p=res.model.parameters
    g=res.model.geometry
    if "sheath_wafer_ni" not in s or "sheath_ground_ni" not in s:
        raise ValueError('Solve with sheath_model="periodic_ions" and an enabled RF bias first')
    if not res.convergence["converged"] or res.convergence["extinct"]:
        raise ValueError("A converged, sustained discharge is required")
    if len(s["wafer_drop"])%o.phases:
        raise ValueError("Edge phases must divide the saved waveform length")
    if g.powered_radius+o.launch_extension>g.radius:
        raise ValueError("Ion injection exceeds chamber radius")
    te,tg,_=_conditions(res)
    x,flux=_surface(res,"ion_flux")
    if abs(x[-1]-g.powered_radius)>1.e-8 or abs(x[0])>1.e-8:
        raise ValueError("Requires a single circular driven electrode")
    flux_mean=np.dot(s.get("electrode_area",s["area"])[np.argsort(s.get("electrode_r",s["r"]))],flux)/(np.pi*g.powered_radius**2)
    if flux_mean<=0:raise ValueError("Positive ion flux required")
    height=s["sheath_wafer_x"][-1]
    if o.boundary!="planar":height=max(height,s["sheath_ground_x"][-1])
    if o.density=="flux":
        if flux.min()<=0:raise ValueError("Debye rescaling requires positive incident flux at every radius")
        height=max(height,s["sheath_wafer_x"][-1]*np.sqrt(flux_mean/flux.min()))
    if height>g.gap:raise ValueError("Edge sheath is taller than the plasma gap")
    r,z,first=_grid(g,o,height)
    m=o.guard_cells-1 if o.boundary=="dielectric" else 0
    if len(r)*len(z)*(m+5)*o.phases>140_000_000:
        raise ValueError("Edge grid exceeds the working memory limit. Reduce grid size or phase count")
    stride=len(s["wafer_drop"])//o.phases
    vw,vg=s["wafer_drop"][::stride,None],s["ground_drop"][::stride,None]
    blend=np.clip((r-g.powered_radius)/g.guard,0,1)
    if o.boundary=="planar":blend[:]=0.
    blend_v=blend.copy()
    if m:blend_v[first:first+m]=1.-o.backing_fraction
    u=vw+(vg-vw)*blend_v
    a=np.ones_like(r) if o.density=="average" else np.interp(r,x,flux)/flux_mean
    nw=np.interp(z[:,None]*np.sqrt(a),s["sheath_wafer_x"],s["sheath_wafer_ni"])*a
    ng=np.interp(z,s["sheath_ground_x"],s["sheath_ground_ni"])
    ni=nw*(1.-blend)+ng[:,None]*blend
    Ji=EV*(1+p.secondary_emission)*((1.-blend)*s["sheath_wafer_ni"][-1]*s["sheath_wafer_speed"][-1]*a+
                                        blend*s["sheath_ground_ni"][-1]*s["sheath_ground_speed"][-1])
    params=dict(first=first,dielectric=m,phases=o.phases,Te=te,Tg=tg,
                capacitance=EPS0*o.permittivity/o.thickness,frequency=p.bias_frequency,tolerance=o.tolerance)
    fields=dict(r=r,z=z,ni=ni.ravel(),ns=ni[-1],Ji=Ji,voltage=u.ravel())
    return params,fields


def _sample(res,o,p,f,drop,species):
    if species+"_flux" not in res.wafer.data:return None
    cfg=res.model.parameters
    g=res.model.geometry
    i=ION_SPECS[species]["index"]
    x,flux=_surface(res,species+"_flux")
    if flux.max()<=0:return None
    # Radial stratification with explicit statistical weights avoids
    # very low counts in the central annulus. An extended source holds
    # the edge flux fixed outside the powered boundary.
    step=(g.powered_radius+o.launch_extension)/o.samples
    seed=(o.seed+i*5287)%(2**32)
    launch=(np.arange(o.samples)+np.random.default_rng(seed).random(o.samples))*step
    weight=2*np.pi*launch*step*np.interp(launch,x,flux)
    param=p|dict(pressure=cfg.pressure if o.collisions!="off" else 0.,
                 Ti=p["Tg"] if o.thermal else 0.,seed=seed,species=i,
                 fraction_n2=cfg.gas.get("N2",0.),iso=cfg.ion_elastic_cross_section,
                 cx=cfg.ion_cx_cross_section,phelps=float(o.collisions=="phelps"),
                 phase_steps=o.phase_steps,cell_step=o.cell_step,max_steps=o.max_steps,tracks=min(o.tracks,o.samples))
    a=_core.edge_trace(param,dict(r=f["r"],z=f["z"],launch=launch,drop=drop))
    a.update(launch=launch,weight=weight)
    return a


def _bins(g,o):
    edges=np.linspace(0,g.wafer_radius,o.bins+1)
    for radius in (g.powered_radius,g.powered_radius+g.guard,g.radius):
        if radius<=edges[-1]:continue
        n=min(o.bins,max(1,int(np.ceil((radius-edges[-1])*o.bins/g.wafer_radius))))
        edges=np.r_[edges,np.linspace(edges[-1],radius,n+1)[1:]]
    return edges


def _binned(histories,edges):
    mid=.5*(edges[1:]+edges[:-1])
    if not histories:return {}
    area=np.pi*np.diff(edges**2)
    def array(k):return np.concatenate([h[k] for h in histories])
    ok=array("status")==1
    weight=array("weight")[ok]
    radius=array("radius")[ok]
    idx=np.clip(np.searchsorted(edges,radius,side="right")-1,0,len(mid)-1)
    def sum_by_bin(w):
        return np.bincount(idx,weights=w,minlength=len(mid))
    total=sum_by_bin(weight)
    def ratio(v,w):return np.divide(v,w,out=np.zeros_like(total),where=w>0)
    eff=ratio(total**2,sum_by_bin(weight**2))
    data=dict(r=mid,area=area,hits=sum_by_bin(None),effective_hits=eff,impact_flux=total/area)
    for key in ("energy","angle","radial_angle","azimuth_angle","time","cx","launch"):
        y=array(key)[ok]
        data[key]=ratio(sum_by_bin(y*weight),total)
        var=ratio(sum_by_bin(weight*(y-data[key][idx])**2),total)
        data[key+"_std"]=np.sqrt(var)
        data[key+"_se"]=np.sqrt(ratio(var,eff))
    data["heat_flux"]=EV*data["impact_flux"]*data["energy"]
    return data


def _collection(h,meta):
    a=h["status"]
    r=h["radius"]
    w=h["weight"]
    rw,rp,rg=meta["wafer_m"],meta["powered_m"],meta["guard_m"]
    ok=a==1
    wafer=ok & (r<=rw)
    total=w.sum()
    destinations=dict(wafer=wafer,ring=ok & (r>rw) & (r<=rp),
                      guard=ok & (r>rp) & (r<=rg),ground=ok & (r>rg),
                      returned=a==-1,escaped=a==-2,unresolved=a==0)
    out={name:float(w[mask].sum()/total) for name,mask in destinations.items()}
    out["launched_s"]=float(total)
    out["wafer_power_w"]=float(EV*w[wafer]@h["energy"][wafer])
    return out


class EdgeResult:
    """field['drop'][phase,z,r] in V, positive from bulk towards wall.

    Standard errors are conditional on the sampled source and frozen fields.
    A radial bin with zero hits has no energy or angle estimate. The numeric
    arrays use zero as a placeholder in such bins; check hits before plotting.
    """
    def __init__(self,study,meta,stats,field,history,edges,warnings):
        self.study=study
        self.metadata=meta
        self.stats=stats
        self.field=field
        self.history=history
        self.edges=edges
        self.warnings=warnings
        self.profiles={k:_binned([h],edges) for k,h in history.items()}
        if history:self.profiles["all"]=_binned(list(history.values()),edges)
        self.collection={k:_collection(h,meta) for k,h in history.items()}

    def iead(self,r_min=0.,r_max=None,*,ion="all",signed=True,energy_bins=80,angle_bins=90):
        """Weighted empirical probability in energy and signed radial or polar angle bins."""
        if r_max is None:r_max=self.metadata["wafer_m"]
        if not 0<=r_min<r_max<=self.edges[-1]:raise ValueError("Invalid annulus")
        if ion not in self.profiles:raise ValueError("Species has no histories")
        if not 1<=energy_bins<=1024 or not 1<=angle_bins<=1024:raise ValueError("Invalid histogram resolution")
        h=list(self.history.values()) if ion=="all" else [self.history[ion]]
        def array(key):return np.concatenate([y[key] for y in h])
        r=array("radius")
        mask=(array("status")==1) & (r>=r_min) & (r<=r_max)
        if not np.any(mask):raise ValueError("No impacts in the requested interval")
        w=array("weight")[mask]
        en=array("energy")[mask]
        theta=array("radial_angle" if signed else "angle")[mask]
        hist,e,a=np.histogram2d(en,theta,bins=(energy_bins,angle_bins),
                                range=((0.,np.nextafter(en.max(),np.inf)),(-90. if signed else 0.,90.)),weights=w)
        return dict(probability=hist/w.sum(),energy_edges=e,angle_edges=a,hits=int(mask.sum()),
                    effective_hits=float(w.sum()**2/(w@w)),flux=float(w.sum()/(np.pi*(r_max**2-r_min**2))))

    def summary(self,preview=True):
        d=dict(study=self.study.model_dump(),metadata=self.metadata,stats=self.stats,
               collection=self.collection,warnings=self.warnings,edges=self.edges.tolist(),
               profiles={key:{name:v.tolist() for name,v in data.items()} for key,data in self.profiles.items()})
        if preview:
            f=self.field
            # Uniform index thinning for the interactive overview only.
            z=np.unique(np.linspace(0,len(f["z"])-1,min(129,len(f["z"]))).round().astype(int))
            r=np.unique(np.r_[np.linspace(0,len(f["r"])-1,min(240,len(f["r"]))).round().astype(int),
                              np.flatnonzero((f["r"]>=self.metadata["powered_m"]) &
                                             (f["r"]<=self.metadata["guard_m"]))])
            phase=np.arange(0,len(f["drop"]),max(1,int(np.ceil(len(f["drop"])/16))))
            d["preview"]=dict(r=f["r"][r].tolist(),z=f["z"][z].tolist(),
                phase=f["phase"][phase].tolist(),mean=f["drop"].mean(axis=0)[np.ix_(z,r)].tolist(),
                drop=f["drop"][np.ix_(phase,z,r)].tolist(),guard_r=f["guard_r"].tolist(),
                current=f["net_current"].tolist(),charge=f["charge"].tolist(),
                tracks={k:[a[:,:2].tolist() for a in np.split(h["tracks"].reshape(-1,3),np.cumsum(h["lengths"].astype(int))[:-1]) if len(a)]
                        for k,h in self.history.items()})
        return d

    def export(self,path):
        path=Path(path)
        if path.suffix.lower()==".json":
            path.write_text(json.dumps(self.summary(),ensure_ascii=False,allow_nan=False),encoding="utf8")
        elif path.suffix.lower()==".csv":
            import csv
            if not self.profiles:raise ValueError("No sampled impacts to export")
            with path.open("w",encoding="utf-8-sig",newline="") as out:
                w=csv.writer(out)
                w.writerow(["species",*self.profiles["all"]])
                for name,profile in self.profiles.items():
                    for row in zip(*profile.values()):w.writerow([name,*row])
        elif path.suffix.lower() in (".h5",".hdf5"):
            with h5py.File(path,"w") as h:
                header=self.summary(False)
                for key in ("profiles","collection","edges"):header.pop(key)
                h.attrs["format"]="ExtraordinaryFEM.edge/1"
                h.attrs["header"]=json.dumps(header,allow_nan=False)
                h["edges"]=self.edges
                for name,data in [("field",self.field),*[(f"history/{k}",v) for k,v in self.history.items()],
                                  *[(f"profiles/{k}",v) for k,v in self.profiles.items()]]:
                    group=h.create_group(name)
                    for k,v in data.items():group.create_dataset(k,data=v,compression="lzf" if v.size else None)
        else:raise ValueError("Choose .h5, .json or .csv")
        return path

    @classmethod
    def load(cls,path):
        with h5py.File(path,"r") as h:
            if h.attrs.get("format")!="ExtraordinaryFEM.edge/1":raise ValueError("Unsupported edge result")
            header=json.loads(h.attrs["header"])
            def read(group):return {k:x[...] for k,x in group.items()}
            return cls(EdgeStudy.model_validate(header["study"]),header["metadata"],header["stats"],
                       read(h["field"]),{k:read(v) for k,v in h.get("history",{}).items()},
                       h["edges"][...],header["warnings"])


def solve(result,study:EdgeStudy,notify=None):
    start=time.perf_counter()
    o=study
    if "ions" not in study.model_fields_set and result.model.parameters.cluster_ions=="ar2":
        o=study.model_copy(update={"ions":["Ar_plus","Ar2_plus"]})
    elif "ions" not in study.model_fields_set and result.model.parameters.arn_ions is not None:
        o=study.model_copy(update={"ions":list(IONS+ARN_IONS)})
    g=result.model.geometry
    p,f=_prepare(result,o)
    N=1+(len(o.ions) if o.samples else 0)
    if notify:notify(0,N,{})
    out=_core.edge_field(p,f)
    fields=out["series"]
    stats=out["stats"]
    stats["field_seconds"]=time.perf_counter()-start
    if notify:notify(1,N,stats)
    history={}
    if o.samples:
        for k,ion in enumerate(o.ions):
            data=_sample(result,o,p,f,fields["drop"],ion)
            if data is not None:history[ion]=data
            if notify:notify(k+2,N,stats)
    meta=dict(wafer_m=g.wafer_radius,powered_m=g.powered_radius,guard_m=g.powered_radius+g.guard,
              source_model=result.model.name,Te_eV=float(p["Te"]),Tg_K=float(p["Tg"]),
              frequency_hz=p["frequency"],pressure_pa=result.model.parameters.pressure,
              guard_capacitance_f_m2=p["capacitance"] if p["dielectric"] else 0.,
              source_warnings=result.warnings,
              model="Frozen positive ion profile, Boltzmann electrons, harmonic-periodic surface charge, 2D3V test ions",
              weighting="Stratified annular source on the flat top plane. Positive signed angle points outward.")
    nt=o.phases
    nr,nz=len(f["r"]),len(f["z"])
    guard=slice(p["first"],p["first"]+p["dielectric"])
    fields["drop"]=fields["drop"].reshape(nt,nz,nr)
    fields.update(r=f["r"],z=f["z"],ni=f["ni"].reshape(nz,nr),ns=f["ns"],Ji=f["Ji"],
                  voltage=f["voltage"].reshape(nt,nr),phase=np.arange(nt)*360/nt,guard_r=f["r"][guard])
    for key in ("charge","net_current"):
        fields[key]=fields.get(key,np.empty(0)).reshape(nt,p["dielectric"])
    warnings=["edge_frozen","edge_coplanar"]
    stats.update(min_drop_v=float(fields["drop"].min()),max_drop_v=float(fields["drop"].max()),
                 wall_mean_residual_a_m2=float(np.max(np.abs(fields["net_current"].mean(axis=0)),initial=0.)))
    if p["dielectric"]:warnings.append("edge_local_capacitance")
    if g.stage_height:warnings.append("edge_step_omitted")
    if o.launch_extension:warnings.append("edge_extended")
    if o.samples:
        # _surface joins the shared endpoint for interpolation. Integrate the two
        # sides separately so both quadrature weights at the junction are used.
        def rate(key):
            return float(sum(s["area"]@s[key] for s in (result.wafer,result.ring) if key in s.data))
        keys=result.wafer.data.keys() | result.ring.data.keys()
        meta.update(_flux_coverage(result.model,keys,rate,{k:rate(k+"_flux") for k in history},rate("ion_flux")))
        if meta["partial_result"]:warnings.append("ion_species_omitted")
    if o.collisions!="off" and (result.model.parameters.gas.get("N2",0) or any(k in history for k in CLUSTER_IONS)):
        warnings.append("ion_mix")
    if stats["min_drop_v"]<-.5*p["Te"]:warnings.append("edge_reverse")
    if max(np.diff(f["z"]))>result.stats.get("sheath_wafer_debye",np.inf):warnings.append("edge_debye")
    r=EdgeResult(o,meta,stats,fields,history,_bins(g,o),warnings)
    if any(v["unresolved"]>.005 for v in r.collection.values()):warnings.append("ion_sampling")
    if any(v["returned"]>.05 for v in r.collection.values()):warnings.append("ion_return")
    if history and np.min(r.profiles["all"]["effective_hits"][:o.bins])<30:warnings.append("edge_counts")
    stats.update(seconds=time.perf_counter()-start,nodes=nr*nz)
    return r
