"""Screen nested coaxial annular launchers against several frozen SWP loads.

Only the vacuum structure above the dielectric is changed. Two separate
50 ohm (or user specified) air TEM impedances are enforced analytically.
Promising designs must be re-solved with the nonlinear plasma attached.
"""
from __future__ import annotations

from typing import Callable,Literal
from time import perf_counter
from math import pi, exp

import numpy as np
from pydantic import Field, model_validator

from .config import Strict,Model,changed
from .spectra import drude


class LauncherSpace(Strict):
    """Geometric bounds in mm, expressed at manufacturing resolution."""
    slots_mm:list[tuple[float,float]]=Field(default_factory=lambda:[(36.,103.),(145.,216.)],min_length=2,max_length=12)
    divider_mm:tuple[float,float]=(102.,166.)
    width_mm:tuple[float,float]=(8.,31.)
    lower_height_mm:tuple[float,float]=(3.,16.)
    upper_height_mm:tuple[float,float]=(5.,28.)
    standoff_mm:tuple[float,float]=(0.,0.)
    center_mm:tuple[float,float]=(7.,18.)
    conductor_mm:tuple[float,float]=(2.,7.)
    impedance:float=Field(default=50.,gt=0,le=120.)
    step_mm:float=Field(default=.25,gt=0,le=10.)

    @property
    def intervals(self):
        return self.slots_mm+[self.divider_mm,self.width_mm,self.lower_height_mm,
            self.upper_height_mm,self.standoff_mm,self.center_mm,self.conductor_mm]

    @model_validator(mode="after")
    def limits(self):
        for lo,hi in self.intervals:
            if lo<0. or hi<lo or hi>5000.:
                raise ValueError("Require bounded nonnegative launcher dimensions in mm")
            if np.ceil(lo/self.step_mm-1.e-10)>np.floor(hi/self.step_mm+1.e-10):
                raise ValueError("No admissible dimension at the requested manufacturing resolution")
        return self

    def quantize(self,x):
        d=self.step_mm
        bounds=np.asarray(self.intervals)/d
        if np.shape(x)!=(len(bounds),) or not np.isfinite(x).all():
            raise ValueError("Invalid launcher coordinate array")
        q=np.clip(np.rint(np.asarray(x)/d),np.ceil(bounds[:,0]-1.e-10),np.floor(bounds[:,1]+1.e-10))
        return tuple(map(float,q*d))

    def geometry(self,model,x):
        *slots,divider,width,lower,upper,standoff,a,wall=np.array(self.quantize(x))*.001
        ratio=exp(2*pi*self.impedance/376.730313412)
        b=ratio*a+wall
        return dict(feed_layout="coaxial",divider=divider,slot_radii=[slots[0],slots[-1]],
            slot_width=width,rings=slots if len(slots)>2 else [],window_standoff=standoff,
            inner_cavity_height=lower,cavity_height=lower+upper+model.geometry.separator,
            feed_width=(ratio-1.)*a,outer_feed_width=(ratio-1.)*b,
            feed_radii=[(1.+ratio)*.5*a,(1.+ratio)*.5*b])


class LauncherOptions(Strict):
    screening:Literal['full','window']='full'
    window_mm:float|None=Field(default=None,ge=.25,le=25.)
    space:LauncherSpace=Field(default_factory=LauncherSpace)
    generations:int=Field(default=35,ge=1,le=300)
    population:int=Field(default=7,ge=4,le=32)
    seed:int=Field(default=390,ge=0)
    start_mm:list[float]|None=None
    coarse_mm:float=Field(default=4.5,ge=.25,le=25)
    fine_mm:float=Field(default=2.5,ge=.25,le=25)
    finalists:int=Field(default=12,ge=1,le=80)
    robustness:float=Field(default=.55,ge=0.,le=1.)
    crosstalk:float=Field(default=.3,ge=0.,le=5.)
    target_inner_absorption:float|None=Field(default=None,ge=0.,le=1.)
    target_radius_mm:float=Field(default=110.,gt=0.)

class LauncherStudy(LauncherOptions):
    model:Model

    @model_validator(mode="after")
    def compatible(self):
        g=self.model.geometry
        p=self.model.parameters
        if g.template!="swp_300mm" or g.regions or g.boundaries or self.model.mesh.generator=="gmsh":
            raise ValueError("Screening requires the unobstructed SWP template with a fixed gas domain")
        if p.mode not in ("swp","microwave") or p.inner_mode or p.outer_mode:
            raise ValueError("Select TEM launch modes")
        if self.screening=="window" and p.wave_refinements:
            raise ValueError("Use full screening with nested wave grids")
        if self.screening=="window" and p.wave_pressure:
            raise ValueError("Use full screening for a spatially dispersive load")
        if self.screening=="window" and p.port_model!="modal":
            raise ValueError("Window screening requires modal ports")
        if self.window_mm is not None and self.screening!="window":
            raise ValueError("window_mm requires window screening")
        if self.start_mm is not None:
            if any(not a<=v<=b for (a,b),v in zip(self.space.intervals,self.start_mm)):
                raise ValueError("Starting dimensions outside bounds")
            changed(self.model,self.space.geometry(self.model,self.start_mm))
        if self.fine_mm>self.coarse_mm:raise ValueError("Final resolution must be at least as fine")
        return self


class FrozenLoad:
    def __init__(self,model,r):
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import cKDTree
        p=r.model.parameters
        if not r.convergence["converged"] or p.mode!="swp" or r.convergence["extinct"]:
            raise ValueError("Load inputs must be converged, non-extinct SWP results")
        if p.microwave_frequency!=model.parameters.microwave_frequency:
            raise ValueError("Frozen load frequency must match the launcher")
        g=r.model.geometry
        for name in ("radius","gap","guard","stage_height","wafer_radius","powered_ring_width","sheath_height","template","regions","boundaries"):
            if getattr(g,name)!=getattr(model.geometry,name):
                raise ValueError("Frozen load gas domain mismatch: "+name)
        d=drude(r)
        self.coords=r.mesh.points[r.mesh.kernel.gas_nodes]
        if model.parameters.wave_pressure!=p.wave_pressure:
            raise ValueError("Frozen load pressure closure mismatch")
        self.data=np.column_stack([d[k] for k in ("ne","nu","Te") if k in d])
        self.values=LinearNDInterpolator(self.coords,self.data)
        self.nearest=cKDTree(self.coords)
        self.summary=dict(mesh_hash=r.mesh.digest,ne_avg=r.stats["ne_avg"],ne_peak=r.stats["ne_max"],
            absorbed_W=r.stats["absorbed"],frequency_Hz=p.microwave_frequency)

    def sample(self,mesh):
        x=mesh.points[mesh.kernel.gas_nodes]
        a=self.values(x)
        unknown=~np.isfinite(a).all(axis=1)
        if unknown.any():
            dist,ids=self.nearest.query(x[unknown])
            if np.max(dist)>1.e-8:raise ValueError("Interpolation outside frozen plasma")
            a[unknown]=self.data[ids]
        fields=dict(ne=np.maximum(a[:,0],0.),nu=np.maximum(a[:,1],0.))
        if a.shape[1]==3:fields["Te"]=a[:,2]
        return fields

def _loss(study,values):
    """Report fractions per unit incident power summed over independent ports."""
    v=dict(values)
    loss=.55*(1.-v["absorption"])+.45*(1.-v["worst_absorption"])+study.crosstalk*v["coupling"]
    if study.target_inner_absorption is not None:
        loss+=abs(v["radial_fraction"]-study.target_inner_absorption)
    return v|dict(objective=loss)


def _project(model):
    return changed(model,dict(mode="microwave",matching="off",microwave_reference="incident",
        microwave_power=1.,inner_power_fraction=.5,coherent=False,sheath_domain="fixed",
        ion_transport="drift_diffusion",vibration_model="off",electron_samples=0,ion_samples=0,
        hybrid_iterations=0,gas_model="reservoir",rate_model="inlet",coulomb="off"))


class WindowResponse:
    """Fix the chamber and compute its FEM Green operator on the window surface.

    screen() regenerates the upper mesh only. aligned() makes the split using a
    supplied whole-device mesh, useful to distinguish condensation error from
    a change in discretization. The source is always a pair of independent
    ports with equal incident power and no tuner.
    """
    def __init__(self,model,loads,*,target_radius_mm=110.,size_mm=None):
        from . import _core
        from .project import Project
        if model.parameters.wave_refinements:raise ValueError("Use full screening with nested wave grids")
        if model.parameters.wave_pressure:
            raise ValueError("Use full screening for a spatially dispersive load")
        if model.geometry.template!="swp_300mm" or model.geometry.boundaries or model.geometry.regions:
            raise ValueError("Use a chamber with a planar, uninterrupted dielectric window")
        self.model=_project(model)
        if size_mm is not None:self.model=changed(self.model,dict(size=size_mm*.001))
        profiles=[r if isinstance(r,FrozenLoad) else FrozenLoad(self.model,r) for r in loads]
        mesh=Project(self.model).mesh()
        g=self.model.geometry
        self.window=_core.WindowMap(mesh.kernel,g.gap+g.window,self.model.native(),
            [x.numeric() for x in self.model.materials],[p.sample(mesh) for p in profiles],target_radius_mm*.001)
        self.stats=self.window.stats|{"hash":mesh.digest,"size_m":self.model.mesh.size}

    def screen(self,geometry=None,*,size_mm=None):
        """Evaluate a nested launcher without reassembling the lower domain."""
        g=self.model.geometry if geometry is None else geometry
        if g.feed_layout!="coaxial":raise ValueError("Select the nested coaxial feed layout")
        if self.model.geometry.radius!=g.radius:raise ValueError("Chamber radius changed")
        shape={k:v for k,v in g.model_dump().items() if isinstance(v,(float,int))}
        shape.update(inner_radius=g.feed_radii[0],outer_radius=g.feed_radii[1],
                     outer_feed_width=g.outer_feed_width or g.feed_width)
        h=self.model.mesh.size if size_mm is None else size_mm*.001
        return self.window.screen_shape(shape,g.rings or g.slot_radii,h)

    def aligned(self,mesh):return self.window.screen(mesh.kernel)


def _full(study,model,profiles,params,h):
    from .project import Project
    p=Project(changed(model,params|dict(size=h*.001)))
    mesh=p.mesh()
    loads=[]
    for profile in profiles:
        response=p.microwave_response(profile.sample(mesh))
        if response.error>1.e-5:raise ValueError("Port response failed passivity check")
        core=response.scan(.5,coherent=False,profiles=True)
        absorbed=float(core["absorbed"])
        cross=float(abs(response.S[0,1])**2)
        x=core["radial_edges_m"]
        cut=study.target_radius_mm*.001
        inside=float(np.interp(cut,x,np.r_[0.,np.cumsum(core["radial_W"])])/max(absorbed,1.e-24))
        loads.append(_loss(study,dict(absorption=absorbed,worst_absorption=float(min(response.loss["absorbed"].diagonal().real)),
            reflected=float(core["reflected"]),coupling=cross,radial_fraction=inside)))
    return len(mesh.points),loads

def search(study:LauncherStudy,results,progress:Callable|None=None):
    """Run a differential-evolution screen and re-rank on a finer grid."""
    from scipy.optimize import differential_evolution
    from .project import Project
    model=study.model
    space=study.space
    started=perf_counter()
    profiles=[FrozenLoad(model,r) for r in results]
    if not 1<=len(profiles)<=12:raise ValueError("Specify 1 to 12 frozen loads")
    base=_project(model)
    window=None
    if study.screening=="window":
        window=WindowResponse(model,profiles,target_radius_mm=study.target_radius_mm,size_mm=study.window_mm or study.coarse_mm)
    cache={}
    failed=[]
    def evaluate(x,h,final=False):
        vector=space.quantize(x)
        split=window is not None and not final
        key=(vector,h,split)
        if key in cache:return cache[key]
        params=space.geometry(model,vector)
        try:
            if split:
                g=changed(base,params).geometry
                loads=[_loss(study,v) for v in window.screen(g,size_mm=h)]
                nodes=int(window.stats["lower_nodes"]+loads[0]["upper_nodes"])
            else:
                nodes,loads=_full(study,base,profiles,params,h)
            losses=[v["objective"] for v in loads]
            cost=study.robustness*max(losses)+(1.-study.robustness)*float(np.mean(losses))
            row=dict(cost=cost,dimensions_mm=vector,parameters=params,nodes=nodes,loads=loads)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            if len(failed)<4:failed.append(str(e)[:350])
            row=dict(cost=10.,dimensions_mm=vector,invalid=True)
        cache[key]=row
        return row

    generation=0
    def report(x,convergence=None):
        nonlocal generation
        generation+=1
        if progress:
            progress(generation,dict(evaluations=len(cache),best=evaluate(x,study.coarse_mm),
                       elapsed_s=perf_counter()-started))
    differential_evolution(lambda x:evaluate(x,study.coarse_mm)["cost"],space.intervals,
        popsize=study.population,maxiter=study.generations,rng=study.seed,x0=study.start_mm,
        polish=False,callback=report,tol=1.e-5)
    candidates=sorted((v for v in cache.values() if "invalid" not in v),key=lambda v:v["cost"])
    fine=[]
    for row in candidates[:study.finalists]:
        sol=evaluate(row["dimensions_mm"],study.fine_mm,True)
        if not sol.get("invalid"):
            fine.append(sol|dict(coarse_cost=row["cost"],coarse_loads=row["loads"]))
    fine.sort(key=lambda item:item["cost"])
    if not fine:raise ValueError("No admissible apertures. "+str(failed))
    return dict(frozen_load=True,calibrated=False,objective="0.55 mean absorption deficit + 0.45 worst port deficit + cross coupling + optional radial penalty",
        study=study.model_dump(mode="json"),loads=[p.summary for p in profiles],candidates=fine,
        generations=generation,unique_evaluations=len(cache),invalid=sum(bool(x.get("invalid")) for x in cache.values()),
        elapsed_s=perf_counter()-started,window=window.stats if window else None,finalists_verified_with_full_mesh=True,
        limitations="Delaunay interpolation of frozen Drude data, equal independent incident powers, no tuner. Verify selected candidates with the fully coupled nonlinear model.")
