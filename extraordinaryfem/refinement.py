"""Goal checks on successive meshes with optional field-driven local refinement."""
from __future__ import annotations
import math
import time
from typing import Literal
import numpy as np
from pydantic import Field,model_validator
from .config import Model,Strict,changed
from .mapped import orthogonal
from .geometry import topology
from .project import Project
from .result import FLUX_ABS, numerically_acceptable
from .studies import lookup

class Refinement(Strict):
    model:Model
    levels:int=Field(default=4,ge=2,le=9)
    ratio:float=Field(default=1.45,ge=1.1,le=3)
    tolerance:float=Field(default=.02,ge=1.e-6,le=.5)
    strategy:Literal["local","global"]="local"
    metrics:list[str]=Field(default_factory=list,max_length=30)
    continuation:bool=True
    min_spacing:float=Field(default=4.e-5,ge=1.e-6,le=.1)
    required_passes:int=Field(default=1,ge=1,le=4)
    @model_validator(mode="after")
    def valid(self):
        p=self.model.parameters
        if p.mode=="pic":raise ValueError("Use a particle, time step and PIC cell sweep for the planar case")
        if self.required_passes>=self.levels:raise ValueError("No room for the required mesh comparisons")
        if self.min_spacing>=self.model.mesh.size:raise ValueError("Minimum spacing must be smaller than mesh size")
        return self

def mesh_error(coarse,fine,relative,absolute=0.):
    """Normalized so error <= relative iff |delta| <= absolute + relative*|fine|."""
    change=abs(coarse-fine)
    denominator=abs(fine)+absolute/relative
    return change/denominator if denominator else (0. if not change else np.finfo(float).max)


def defaults(r):
    """Quantities to compare are determined once and held fixed over the study."""
    s=r.stats
    mode=r.model.parameters.mode
    fields=dict(swp=["ne_avg","absorbed"],icp=["ne_avg","absorbed"],ccp=["ne_avg","bias_voltage_fundamental"],
        rf_fluid=["ne_avg","ion_arrival_m2s","bias_power","bias_voltage","rf_amplitude","rf_current_amplitude"],
        dc_glow=["ne_avg","current"],microwave=["reflected","transmitted","absorbed"],edge=["reflected","transmitted"],
        conduction=["current"],electrostatic=["electric_energy"],cavity_tm=["resonance_hz"],
        cavity_te=["resonance_hz"],surface_mode=["surface_density"],magnetic=["magnetic_energy"])
    keys=["stats."+k for k in fields[mode] if k in s and abs(s[k])>1.e-16]
    if mode in ("swp","icp","ccp") and r.model.parameters.bias_mode!="off" and abs(s.get("dc_bias",0))>.01:
        keys.append("stats.dc_bias")
    if "SiH4" in r.model.parameters.gas:
        keys.extend(["stats.alpha_inventory","stats.deposition_A_min","wafer.SiH3_flux.mean","wafer.SiH2_flux.mean"])
        if r.model.parameters.h2_plus_model=="explicit":
            keys.extend(["stats.H2_plus_avg","wafer.H2_plus_flux.mean"])
        if "deposition_cv" in s:keys.append("stats.deposition_cv")
    if "O2" in r.model.parameters.gas:
        keys.extend(["stats.alpha_inventory","stats.alpha_0","stats.alpha_s_max","stats.O_avg","wafer.O_flux.mean"])
    for name,v in r.wafer.summary().items():
        if name not in ("ion_flux","N_flux","Ar_meta_flux") or not v["mean"]:continue
        keys.extend(("wafer."+name+".mean","profile."+name))
        if v["cv"] and v["cv"]>1.e-8:keys.append("wafer."+name+".cv")
        if r.wafer.edge>0.:
            keys.extend(("wafer_full."+name+".mean","profile_full."+name))
            if (r.wafer.uniformity(name,edge_exclusion=0.)["cv"] or 0.)>1.e-8:
                keys.append("wafer_full."+name+".cv")
    if r.model.parameters.wave_pressure:
        for key in ("wave_modulation_max","pressure_redistribution_W","phase_mixing_W"):
            if abs(s.get(key,0))>1.e-10:keys.append("stats."+key)
    if mode in ("microwave","edge"):
        for label in ("s11","s21","s22"):
            if math.hypot(s.get(label+"_re",0.),s.get(label+"_im",0.))>1.e-5:
                keys.append("complex."+label)
    if not keys:
        for field in ("B","E_rms","E","ne","q_mw"):
            if field in r.cells or field in r.nodes:return ["rms."+field]
        raise ValueError("Specify the quantities to compare")
    return keys

def integrals(mesh):
    points=mesh.points[mesh.triangles]
    delta=points[:,1:,:]-points[:,:1,:]
    return points,np.pi*(delta[:,0,0]*delta[:,1,1]-delta[:,0,1]*delta[:,1,0])*points[:,:,0].mean(axis=1)

def values(result,keys):
    out={}
    info=result.summary()
    for key in keys:
        if key.startswith(("profile.","profile_full.")):
            name=key.split(".",1)[1]
            out[key]=result.wafer.uniformity(name,0. if key.startswith("profile_full.") else None)["mean"]
        elif key.startswith("complex."):
            name=key[8:]
            out[key]=[lookup(info,"stats."+name+part) for part in ("_re","_im")]
        elif key.startswith("rms."):
            _,w=integrals(result.mesh)
            name=key[4:]
            if name in result.cells:f=result.cells[name]**2
            elif name in result.nodes:f=(result.nodes[name][result.mesh.triangles]**2).mean(axis=1)
            else:raise ValueError("Unknown field "+name)
            out[key]=float(np.sqrt(np.average(f,weights=w)))
        else:out[key]=float(lookup(info,key))
    return out

def profile_change(a,b,name,full=False,tolerance=.02):
    """Weighted L² over the common wafer. Two Gauss points integrate r Δf² exactly."""
    x1,x2=a.wafer["r"],b.wafer["r"]
    def trace(w,x):
        if w.discretization=="nodal_p1":return x,lambda r:np.interp(r,x,w[name])
        midpoint=.5*(x[::2]+x[1::2])
        halfwidth=np.sqrt(3.)*.5*(x[1::2]-x[::2])
        edges=np.r_[midpoint[0]-halfwidth[0],midpoint+halfwidth]
        def at(r):
            j=2*np.searchsorted(edges[1:],r,side="left")
            return w[name][j]+(r-x[j])*(w[name][j+1]-w[name][j])/(x[j+1]-x[j])
        return edges,at
    x1,u=trace(a.wafer,x1)
    x2,v=trace(b.wafer,x2)
    left=max(x1[0],x2[0])
    right=min(x1[-1],x2[-1]) if full else min(x1[-1]-a.wafer.edge,x2[-1]-b.wafer.edge)
    if right<=left:raise ValueError("No common wafer extent")
    x=np.union1d(x1,x2)
    x=np.r_[left,x[(x>left)&(x<right)],right]
    half=np.diff(x)/2
    mid=x[:-1]+half
    sample=np.concatenate((mid-half/np.sqrt(3),mid+half/np.sqrt(3)))
    w=sample*np.tile(half,2)
    ref=v(sample)
    diff=ref-u(sample)
    if name.endswith("_flux"):
        def rms(u):
            scale=float(np.abs(u).max())
            return scale*math.sqrt(float(np.average((u/scale)**2,weights=w))) if scale else 0.
        return rms(diff)/(rms(ref)+FLUX_ABS/tolerance)
    return math.sqrt((w@(diff*diff))/max(1.e-60,w@(ref*ref)))

def changes(previous,current,old,new,tolerance=.02):
    out={}
    for name in new:
        if name.startswith(("profile.","profile_full.")):
            out[name]=profile_change(previous,current,name.split(".",1)[1],full=name.startswith("profile_full."),tolerance=tolerance)
        else:
            x,y=np.asarray(old[name]),np.asarray(new[name])
            if "_flux.mean" in name:
                out[name]=mesh_error(float(x),float(y),tolerance,FLUX_ABS)
            else:out[name]=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1.e-30))
    return out

def indicator(result):
    """Positive, volume-weighted variation scores. These mark elements and
    are not used as an estimate of the actual error in a design quantity.
    Discontinuous material interfaces contribute only on their own side.
    """
    mesh=result.mesh
    pt,w=integrals(mesh)
    tri=mesh.triangles
    score=np.zeros(len(tri))
    def add(y):
        total=float(y.sum())
        if total>0:score[:]+=y/total
    for name in ("ne","Te","N","O","O_minus","alpha","Tg","potential","mode_Hphi","mode_Ephi","Aphi_re","Hphi_inner_re","Hphi_outer_re"):
        if name not in result.nodes:continue
        a=result.nodes[name][tri]
        d=np.ptp(a,axis=1)
        wi=w.copy()
        if name in ("ne","Te","N","O","O_minus","alpha","Tg"):wi[mesh.material!=0]=0
        if d.max()>1.e-14*max(1.,np.abs(a).max()):add(wi*d*d)
    for name in ("q_mw","q_bias_bulk","E_rms","B","E"):
        if name in result.cells:
            q=np.abs(result.cells[name])
            add(w*(q if name.startswith("q_") else q*q))
        elif name in result.nodes:
            add(w*np.abs(result.nodes[name][tri]).mean(axis=1))
    if result.model.parameters.wave_pressure:
        for key in ("q_phase_mixing","q_em_work"):
            if key in result.cells:add(w*np.abs(result.cells[key]))
        if "longitudinal_step" in result.cells and "q_mw" in result.cells:
            step=result.cells["longitudinal_step"]/(np.pi/5.)
            add(w*np.abs(result.cells["q_mw"])*np.clip(step**2-1.,0.,50.))
    if "critical_density" in result.stats and "ne" in result.nodes:
        n=result.nodes["ne"][tri]
        nc=result.stats["critical_density"]
        mark=(n.min(axis=1)<=nc)&(n.max(axis=1)>=nc)&(mesh.material==0)
        add(w*mark)
    if not score.any():score=w
    return pt,score/score.sum()

def next_mesh(result,spec):
    model=result.model
    if model.parameters.mode=="rf_fluid":
        p=model.parameters
        cells=min(2048,math.ceil(p.rf_cells*spec.ratio))
        steps=min(8192,2*math.ceil(p.rf_samples*spec.ratio/2.))
        if (cells+1)*steps>2200000:return {}
        return dict(rf_cells=cells,rf_samples=steps)
    control=model.mesh
    h=control.size
    h2=max(spec.min_spacing,h/spec.ratio)
    if h2>=h:raise ValueError("Minimum mesh spacing reached")
    opts={"size":h2}
    local=spec.strategy=="local"
    def reduce(a):
        return min(a,max(spec.min_spacing,a/spec.ratio)) if a else 0.
    for key in ("wafer_spacing","interface_spacing"):
        value=getattr(control,key)
        if value:opts[key]=reduce(value)
    for key in ("refine","radial_bands","axial_bands"):
        a=getattr(control,key)
        opts[key]=[(*entry[:-1],reduce(entry[-1])) for entry in a]
    if not local:return opts
    pts,score=indicator(result)
    mapped=control.generator=="mapped" or (control.generator=="auto" and not control.refine and
                                           orthogonal(*topology(model)[:2]))
    if mapped:
        # Resolve the entrance to each matched bulk sheath and both sides
        # of the dielectric. Extra directional bands follow voltage, species
        # and absorbed power variation. They do not refine a whole cross
        # section in the perpendicular direction.
        if model.discharge:
            for tag,key,factor in ((2,"wafer_spacing",.15),(6,"interface_spacing",.18)):
                if np.any(result.mesh.boundary[:,2]==tag):
                    target=max(spec.min_spacing,h2*factor)
                    opts[key]=min(opts.get(key,target),target)
        for axis,key in enumerate(("radial_bands","axial_bands")):
            if len(opts[key])>=125:continue
            a,b=pts[:,:,axis].min(axis=1),pts[:,:,axis].max(axis=1)
            x,idx=np.unique((a+b)*.5,return_inverse=True)
            width=np.bincount(idx,weights=b-a)/np.bincount(idx)
            strength=np.bincount(idx,weights=score)
            for count in range(3):
                j=int(strength.argmax())
                if strength[j]<.02:break
                # Keep each new band local. Existing bands are refined
                # geometrically and do not need a duplicate.
                if not any(abs(center-x[j])<=radius+.6*h2 for center,radius,_ in opts[key]):
                    small=max(spec.min_spacing,min(.58*h2,.6*width[j]))
                    if small<h2:opts[key].append((float(x[j]),float(.7*width[j]),float(small)))
                strength[np.abs(x-x[j])<2*h2]=0.
    else:
        # Gmsh uses isotropic balls with a graded transition to the global
        # maximum size. A separation threshold bounds the number of fields.
        x=pts.mean(axis=1)
        width=np.ptp(pts,axis=1).max(axis=1)
        pool=score.copy()
        limit=min(24,500-len(opts["refine"]))
        for _ in range(limit):
            j=int(pool.argmax())
            if not pool[j]:break
            radius=float(max(h2,width[j]))
            small=float(max(spec.min_spacing,min(.55*h2,.54*width[j])))
            if small<h2:opts["refine"].append((float(x[j,0]),float(x[j,1]),radius,small))
            pool[np.sum((x-x[j])**2,axis=1)<(1.75*radius)**2]=0.
    return opts

def solve(spec:Refinement,progress=None,store=None):
    model=spec.model.model_copy(deep=True)
    t0=time.perf_counter()
    history=[]
    prev=None
    keys=spec.metrics
    passes=0
    stop="level_limit"
    for level in range(spec.levels):
        p=Project(model)
        def announce(i,v):
            if progress:progress(i,v|dict(refinement_level=level,refinement_levels=spec.levels))
        row={"level":level,"controls":model.mesh.model_dump(mode="json")}
        if model.parameters.mode=="rf_fluid":
            row["controls"]=dict(rf_cells=model.parameters.rf_cells,rf_samples=model.parameters.rf_samples)
        warm=prev if (prev and spec.continuation and model.parameters.mode in ("swp","ccp","icp","rf_fluid")) else None
        try:
            p.validate()
            mesh=p.mesh()
        except ValueError as e:
            if level and "budget" in str(e).lower():
                stop="node_limit"
                break
            raise
        if prev is not None and mesh.digest==prev.mesh.digest:
            stop="identical_mesh"
            break
        announce(0,dict(nodes=len(mesh.points)))
        if warm is not None:
            try:
                current=p.solve(initial=warm,progress=announce)
                if not numerically_acceptable(current.assessment):raise ValueError("Continuation failed")
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                row["cold_retry"]=str(exc)
                current=p.solve(progress=announce)
        else:current=p.solve(progress=announce)
        row.update(nodes=len(current.mesh.points),hash=current.mesh.digest,convergence=current.convergence,
                   warnings=current.warnings.copy(),seconds=current.metadata["total_seconds"])
        if model.parameters.collision_dataset_id:
            row["collision_pin"]=current.metadata["collision_preflight"]["pin"]
        if store:store(level,current)
        history.append(row)
        if not numerically_acceptable(current.assessment):
            stop="solver_failure"
            break
        if not keys:keys=defaults(current)
        row["values"]=values(current,keys)
        if prev is not None:
            diffs=changes(prev,current,history[-2]["values"],row["values"],spec.tolerance)
            row["changes"]=diffs
            row["maximum"]=max(diffs.values())
            passes=passes+1 if row["maximum"]<=spec.tolerance else 0
            if passes>=spec.required_passes:
                stop="tolerance"
                break
        if level+1<spec.levels:
            if model.mesh.size<=spec.min_spacing:
                stop="minimum_spacing"
                break
            # Carry the converged sheath position as well as the local metric.
            following=next_mesh(current,spec)
            if not following:
                stop="space_time_limit"
                break
            model=changed(current.model,following)
            prev=current
    current.metadata["refinement"]=dict(strategy="space_time" if model.parameters.mode=="rf_fluid" else spec.strategy,converged=stop=="tolerance",
        stop=stop,tolerance=spec.tolerance,metrics=keys,history=history,passed=passes,
        required_passes=spec.required_passes,elapsed=time.perf_counter()-t0)
    current.stats["mesh_levels"]=len(history)
    current.stats["mesh_converged"]=int(stop=="tolerance")
    if "maximum" in history[-1]:current.stats["mesh_change"]=history[-1]["maximum"]
    if stop!="tolerance":current.warnings.append("mesh_unconverged")
    return current
