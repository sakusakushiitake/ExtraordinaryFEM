"""Prescribed-plasma axisymmetric C4a-1 reference. SI, particles and eV.

The R0 mechanism is synthetic. Its rates, thermodynamic data and wall
yields are numerical fixtures only. It is never eligible for design.
"""
from __future__ import annotations
from typing import Literal
from pathlib import Path
import math
import json
import numpy as np
from pydantic import Field, model_validator
from . import _core
from .config import Strict
from .chemistry import KB
from .chem_model import Chemistry, Species, Reaction, Channels, Positive, Nonnegative, AMU
from .mesh import Mesh
from .result import FLUX_ABS

PATCH={1:"axis",2:"wafer",3:"side",4:"inlet",5:"exit",6:"window"}
NA=6.02214076e23


class Feed(Strict):
    composition: dict[str,Nonnegative]=Field(default_factory=lambda:dict(SiH4=.9,Ar=.1))
    sccm: Positive=5.
    standard_K: Positive=273.15
    standard_Pa: Positive=101325.
    temperature: Positive=300.
    condition: Literal["total_species_flux","fixed_mole_fraction"]="total_species_flux"

    @model_validator(mode="after")
    def valid(self):
        if abs(math.fsum(self.composition.values())-1)>1.e-12:raise ValueError("Invalid feed fractions")
        return self

    @property
    def particles_s(self):
        return self.sccm*1.e-6/60*self.standard_Pa/(KB*self.standard_K)

    def silicon_s(self,net):
        return self.particles_s*np.dot(net.A[net.elements.index("Si")][:len(net.gas)],
                                       net.vector(self.composition,net.gas))


class Outlet(Strict):
    pressure: Positive=6.6661
    backflow: Literal["reject","feed_composition"]="reject"


class SurfaceMaterial(Strict):
    name: str
    temperature: Positive=300.
    heat_transfer: Positive=8.  # W m^-2 K^-1
    heating_W: Nonnegative=0.
    density: Positive=2329.  # kg/m³ for the Si-equivalent benchmark
    coverage: dict[str,Nonnegative]=Field(default_factory=dict)


class PrescribedPlasma(Strict):
    mode: Literal["catalytic","balanced","external"]="catalytic"
    Te: Positive | list[Positive]=3.
    ne: Nonnegative | list[Nonnegative]=1.e16
    potential: Nonnegative | list[Nonnegative]=15.
    ion_flux: Nonnegative=1.e17
    ion_energy: Nonnegative=15.
    moments: dict[str,Nonnegative|list[Nonnegative]]=Field(default_factory=lambda:{"diss":4.e-17})
    ion: str="SiH3_plus"
    trigger: str="Ar_plus"
    # Per ion pair: net volume change from ionization. Validation is
    # independent of the prescribed flux amplitude.
    pair: dict[str,int]=Field(default_factory=lambda:dict(SiH4=-1,SiH3_plus=1,H=1,e=1))


def r0():
    """Synthetic conservation problem. Rounded mass 28 u defines the fixture."""
    src="analytic synthetic R0, not calibrated"
    species=[]
    for k,a,z,D,cv in [
        ("Ar",dict(Ar=1),0,.25,1.5),("SiH4",dict(Si=1,H=4),0,.22,3.),
        ("SiH3",dict(Si=1,H=3),0,.26,3.),("H",dict(H=1),0,1.2,1.5),
        ("H2",dict(H=2),0,.9,2.5),("Ar_plus",dict(Ar=1),1,None,1.5),
        ("SiH3_plus",dict(Si=1,H=3),1,None,3.),("e",{},-1,None,1.5)]:
        species.append(Species(id=k,composition=a,charge=z,diffusion=D,cv_kb=cv))
    species.extend([Species(id="vacant",display_name="*",phase="surface",occupancy={"s":1}),
                    Species(id="H_ads",display_name="H*",phase="surface",composition={"H":1},occupancy={"s":1}),
                    Species(id="Si_bulk",display_name="Si(b)",phase="solid",composition={"Si":1})])
    reactions=[Reaction(id="dissociate",reactants={"SiH4":1,"e":1},products={"SiH3":1,"H":1,"e":1},
                        temperature="electron",prefactor=1.,moment="diss",energy=Channels(gas_heat=.1),source=src)]
    def wall(name,lhs,rhs,a,kind,incident=None,**kw):
        reactions.append(Reaction(id=name,reactants=lhs,products=rhs,prefactor=a,incident=incident,
                                  location="surface",event=kind,source=src,**kw))
    for material,prob in (("wafer",.0002),("side",.000035),("window",.000018)):
        wall("grow_"+material,dict(SiH3=1,vacant=1),dict(Si_bulk=1,H_ads=1,H2=1),
             prob,"incorporation","SiH3",materials=(material,))
    wall("hydrogenate",dict(H=1,vacant=1),dict(H_ads=1),.00015,"capture","H")
    wall("abstract",dict(H=1,H_ads=1),dict(H2=1,vacant=1),.0003,"capture","H")
    wall("release",dict(H_ads=1),dict(H=1,vacant=1),1.e18,"thermal_desorption",
         temperature="wall",exponent=.5,desorption=True)
    wall("assist",dict(Ar_plus=1,H_ads=1),dict(Ar_plus=1,H=1,vacant=1),.15,
         "impact_assisted","Ar_plus",external_flux=True,impact_energy_reference=10.)
    wall("collect",dict(SiH3_plus=1),dict(Si_bulk=1,H2=1,H=1),1.,
         "neutralization","SiH3_plus",external_flux=True,electrode=1)
    wall("electron",dict(e=1),{},1.,"neutralization","e",external_flux=True,electrode=-1)
    return Chemistry(elements={"Si":28.,"H":1.008,"Ar":39.948},sites={"s":6.e18},
                     species=species,reactions=reactions)


def cylinder(nr=12,nz=8,radius=.18,gap=.06,wafer=.15,normal=False):
    """Uniform P1 meridian. Bottom wafer, central inlet and annular top pump."""
    if nr<3 or nz<2 or min(radius,gap,wafer)<=0 or wafer>radius:raise ValueError("Invalid chamber")
    if not math.isclose(nr*wafer/radius,round(nr*wafer/radius),abs_tol=1.e-10):
        raise ValueError("Wafer edge must be a mesh line")
    x=[];tri=[];bd=[]
    for k in range(nz+1):
        for j in range(nr+1):
            i=len(x)
            x.append([j*radius/nr,k*gap/nz])
            if j<nr:
                if k<nz:tri.extend([[i,i+1,i+nr+1],[i+1,i+nr+2,i+nr+1]])
                if not k:bd.append([i,i+1,2 if j<round(nr*wafer/radius) else 3])
                if k==nz:bd.append([i,i+1,5 if normal or j>=nr-max(1,nr//6) else 4 if j<nr//3 else 6])
            if k<nz and j in (0,nr):bd.append([i,i+nr+1,3 if j else 1])
    return Mesh(np.array(x),np.array(tri,np.int32),np.zeros(len(tri),np.int32),np.array(bd,np.int32))


def supply_limit(feed,net,area,density):
    return float(feed.silicon_s(net)*net.masses[net.names.index("Si_bulk")]/(area*density)*60.e10)


def _array(value,n):
    x=np.broadcast_to(np.asarray(value,float),(n,))
    if not np.isfinite(x).all():raise ValueError("Invalid prescribed field")
    return x


class PECVD(Strict):
    mechanism: Chemistry=Field(default_factory=r0)
    feed: Feed=Field(default_factory=Feed)
    outlet: Outlet=Field(default_factory=Outlet)
    plasma: PrescribedPlasma=Field(default_factory=PrescribedPlasma)
    wafer: SurfaceMaterial=Field(default_factory=lambda:SurfaceMaterial(name="wafer"))
    side: SurfaceMaterial=Field(default_factory=lambda:SurfaceMaterial(name="side"))
    window: SurfaceMaterial=Field(default_factory=lambda:SurfaceMaterial(name="window"))
    gas_heat: bool=False
    surface_dt: Nonnegative=0.
    edge_exclusion: Nonnegative=.003
    viscosity: Positive=2.e-5
    conductivity: Positive=.025
    species_conductivity: dict[str,Positive]=Field(default_factory=dict)
    cross_section: Positive=3.e-19
    tolerance: Positive=Field(default=2.e-11,le=1.e-8)
    max_iterations: int=Field(default=120,ge=1,le=1000)
    relaxation: float=Field(default=.75,gt=0,le=1)
    carrier: str | None=None

    def solve(self,mesh=None,*,normal=False):
        if normal and self.gas_heat:raise ValueError("The C1c reservoir limit is isothermal")
        mesh=cylinder() if mesh is None else mesh
        mats=[self.wafer,self.side,self.window]
        nets=[self.mechanism.compile(a.name) for a in mats]
        s=nets[0]
        phi=self.plasma
        n=len(mesh.points)
        g=len(s.gas)
        slot={2:0,3:1,6:2}
        materials=[slot.get(int(t),0) for a,b,t in mesh.boundary]
        edge=[j for j,(_,_,tag) in enumerate(mesh.boundary) if tag!=1 for _ in range(2)]
        tags=mesh.boundary[edge,2]
        wafer_area=0.
        for a,b,t in mesh.boundary:
            if t==2:wafer_area+=math.pi*sum(mesh.points[[a,b],0])*np.linalg.norm(mesh.points[a]-mesh.points[b])
        if not wafer_area:raise ValueError("Wafer required")
        if self.wafer.heating_W and not self.gas_heat:raise ValueError("Wafer gas heating requires gas_heat")
        if self.side.heating_W or self.window.heating_W:raise ValueError("Only the wafer accepts imposed power")
        mdot=self.feed.particles_s*np.dot(s.vector(self.feed.composition,s.gas),s.masses[:g])
        pair=np.zeros(g)
        if phi.mode!="catalytic":
            ion=s.gas.index(phi.ion)
            if s.z[ion]!=1:raise ValueError("Expected positive singly charged ion")
            if phi.mode=="balanced":
                pair=np.array(s.vector(phi.pair,s.gas))
                if (pair[ion]!=1 or pair[s.gas.index("e")]!=1 or
                    any(v and k not in ("e",phi.ion) and s.z[i] for i,(k,v) in enumerate(zip(s.gas,pair))) or
                    any(sum(a*b for a,b in zip(row,pair))!=0 for row in s.A+[s.z])):
                    raise ValueError("Pair source violates element or charge balance")
        else:ion=-1
        diffusivity=[]
        for j,d in enumerate(s.diffusivities):
            if not s.z[j] and not d:raise ValueError("Missing neutral diffusivity")
            diffusivity.append(d or 0.)
        p=dict(Tin=self.feed.temperature,pressure=self.outlet.pressure,mu=self.viscosity,flow=mdot,
               normal=normal,thermal=self.gas_heat,fixed=self.feed.condition=="fixed_mole_fraction",
               mode=("catalytic","balanced","external").index(phi.mode),dt=self.surface_dt,ion=ion,
               limit=self.max_iterations,tol=self.tolerance,relax=self.relaxation,conductivity=self.conductivity)
        if self.species_conductivity.keys()-set(s.gas):raise ValueError("Unknown thermal species")
        p["carrier"]=s.gas.index(self.carrier) if self.carrier else -1
        data=dict(feed=s.vector(self.feed.composition,s.gas),D=diffusivity,pair=pair,
                  conductivities=[self.species_conductivity.get(k,self.conductivity) for k in s.gas],
                  ne=_array(phi.ne,n),Te=_array(phi.Te,n),phi=_array(phi.potential,n))
        for k,v in phi.moments.items():data["k_"+k]=_array(v,n)
        for name in ("temperature","h","power","coverage","incident","energy"):data[name]=[]
        for j,t in zip(edge,tags):
            a=mats[materials[j]]
            data["coverage"].extend(s.vector(a.coverage,s.surface))
            data["temperature"].append(a.temperature)
            data["h"].append(a.heat_transfer)
            data["power"].append(a.heating_W/wafer_area if t==2 else 0.)
            flux=np.zeros(g);energy=np.zeros(g)
            if t==2 and phi.ion_flux:
                if phi.mode=="catalytic":
                    k=s.gas.index(phi.trigger)
                    flux[k]=phi.ion_flux;energy[k]=phi.ion_energy
                else:
                    flux[ion]=phi.ion_flux;energy[ion]=phi.ion_energy
                    if phi.mode=="balanced":flux[s.gas.index("e")]=phi.ion_flux
            data["incident"].extend(flux)
            data["energy"].extend(energy)
        raw=_core.reacting_flow_2d(mesh.kernel,[a.native for a in nets],p,data,materials)
        return DepositionResult(self,mesh,s,{k:np.asarray(v) for k,v in raw.items()},normal)

def uniformity(pts,flux,atom_volume,edge):
    """Annular Gauss integration. Only a cut facet needs local interpolation."""
    stop=float(np.max(pts[:,4])) if not len(pts)%2 else 0.
    if stop<=0:raise ValueError("Wafer trace requires two points per edge")
    # On radial segments the two quadrature radii determine both endpoints.
    ends=[(.5*(a+b),.5*math.sqrt(3.)*abs(a-b)) for a,b in pts[:,4].reshape(-1,2)]
    stop=max(c+h for c,h in ends)-edge
    if stop<=0:raise ValueError("Edge exclusion exceeds wafer radius")
    weights=[];values=[]
    for f,(c,h) in enumerate(ends):
        if c-h>=stop:continue
        t=pts[2*f:2*f+2];u=flux[2*f:2*f+2]
        if edge==0 or c+h<=stop:
            weights.extend(t[:,6]);values.extend(u)
        else:
            a=c-h;half=.5*(stop-a)
            r=a+half*(1.+np.array([-1.,1.])/math.sqrt(3.))
            weights.extend(2*math.pi*r*half)
            values.extend(u[0]+(u[1]-u[0])*(r-t[0,4])/(t[1,4]-t[0,4]))
    w=np.array(weights);v=np.array(values)
    peak=float(np.max(np.abs(v)))
    unit=v/peak if peak else v
    avg=float(w@unit/w.sum());std=float(np.sqrt(w@(unit-avg)**2/w.sum()))
    tiny=bool(np.max(np.abs(flux))<FLUX_ABS)
    return dict(integral_atoms_s=float(w@v),area_m2=float(w.sum()),mean_m_s=avg*peak*atom_volume,
                mean_A_min=avg*peak*atom_volume*60.e10,minimum_m_s=float(v.min()*atom_volume),
                maximum_m_s=float(v.max()*atom_volume),cv=std/abs(avg) if not tiny and avg else None,
                underflow=tiny,edge_exclusion=edge)


class DepositionResult:
    """Prescribed-field result. SurfacePoint is authoritative for deposition."""
    def __init__(self,model,mesh,s,raw,normal):
        self.model,self.mesh,self.raw=model,mesh,raw
        if not all(np.isfinite(v).all() for v in raw.values()):raise FloatingPointError("Nonfinite C4 result")
        self.warnings=[]
        self.metadata=dict(mechanism_hash=s.digest,mesh_hash=mesh.digest,
            display_names=s.display_names,data_fidelity="synthetic",plasma_mode=model.plasma.mode,
            geometry="normal_reservoir" if normal else "open",thermochemistry_complete=s.thermo_complete)
        self.nodes=dict(Tg=raw["Tg"],rho=raw["rho"],pressure_delta=raw["pressure_delta"])
        n=len(mesh.points)
        self.nodes.update({"X_"+k:v for k,v in zip(s.gas,raw["mole"].reshape(n,-1).T)})
        pts=raw["points"].reshape(-1,14)
        self.surface=dict(points=pts,stefan_velocity=raw["stefan_velocity"],coverage=raw["coverage"].reshape(len(pts),-1),
                          mass=raw["mass"].reshape(len(pts),4),net_gas_flux=raw["net_gas_flux"].reshape(len(pts),-1),
                          solid=raw["solid"].reshape(len(pts),-1))
        diags=raw["diagnostics"].reshape(-1,5)
        if diags[:,2].any():self.warnings.append("surface_nonunique")
        if raw["outlet"].min()<0 and not normal:
            if model.outlet.backflow=="reject":raise ValueError("outlet_backflow")
            self.warnings.append("outlet_backflow")
        self.ledger={}
        for j,key in enumerate([*s.elements,"charge","mass"]):
            row={k[6:]:float(v[j]) for k,v in raw.items() if k.startswith("audit_")}
            row["actual_inlet"]=row["advective"]+row["diffusive"]
            row["external_atoms_s" if key not in ("mass","charge") else "external_rate"]=row["external"]
            row["input"]=row["actual_inlet"]+row["external"]+row["backflow"]
            scale=max(abs(row["input"]),abs(row["nominal"]),abs(row["wafer"])+abs(row["chamber"]),
                      abs(row["advective"]),abs(row["diffusive"]),
                      abs(row["electrode"]),abs(row["ads_storage"]),abs(row["exhaust"]),1.e-100)
            row["relative_error"]=abs(row["residual"])/scale
            row["interface_error"]=abs(row["interface"])/scale
            row["identity_error"]=abs(row["identity"])/scale
            self.ledger[key]=row
        if model.gas_heat:
            self.ledger["gas_heat_W"]=dict(zip(("local_error","balance_error","volume_reaction","heater",
                    "wall_transfer","port_enthalpy","stefan_enthalpy","surface_reaction"),map(float,raw["thermal"])))
            self.nodes["conductivity"]=raw["conductivity"]
        self._knudsen()
        self.wafer_full=self.wafer={}
        self.projections={}
        if "Si_bulk" in s.solid:self._silicon(s,pts,normal)
        mass=self.surface["mass"]
        scale=np.maximum(np.sum(abs(mass),axis=1),1.e-100)
        step,res,thermal,_,carrier,_=raw["solver"]
        self.metadata.update(carrier=s.gas[int(carrier)],point_columns=[
            "index","edge","patch","material","r","z","area","Tw","a","b","Na","Nb","normal_r","normal_z"])
        self.metadata["material_mechanisms"]={name:model.mechanism.compile(m.name).digest
            for name,m in (("wafer",model.wafer),("side",model.side),("window",model.window))}
        self.stats=dict(iterations=int(step),species_residual=float(res),energy_local_residual=float(thermal),
            diffusion_closure=float(raw["algebra"][0]),flux_closure=float(raw["algebra"][1]),
            momentum_residual=float(raw["mechanical"][0]),continuity_residual=float(raw["mechanical"][1]),
            gas_energy_error=abs(float(raw["thermal"][1])) if model.gas_heat else None,
            mass_error=self.ledger["mass"]["relative_error"],
            element_error=max(self.ledger[k]["relative_error"] for k in s.elements),
            surface_mass_error=float(np.max(abs(mass[:,0]-mass[:,1:].sum(axis=1))/scale)),
            site_error=float(diags[:,0].max()),history_dependent=bool(diags[:,3].any()),
            outlet_kg_s=float(raw["outlet"].sum()),inlet_kg_s=float(raw["inlet"].sum()))
        a=self.stats
        passed=(max(a["momentum_residual"],a["continuity_residual"])<1.e-6 and
                max(a["species_residual"],a["mass_error"],a["element_error"],a["energy_local_residual"])<1.e-8
                and a["site_error"]<1.e-11 and a["surface_mass_error"]<1.e-10
                and abs(a["gas_energy_error"] or 0.)<1.e-8 and "surface_nonunique" not in self.warnings)
        self.convergence=dict(converged=passed,iterations=int(step),residual=float(res))
        if not passed:self.warnings.append("not_converged")
        self.assessment=dict(numerical_converged=passed,conservation_passed=passed,
            within_model_applicability=False,design_eligible=False,experimentally_validated=False,
            recommendation_eligible=False,data_fidelity="synthetic",thermochemistry_complete=s.thermo_complete)

    def _silicon(self,s,pts,normal):
        model=self.model
        k=s.names.index("Si_bulk")
        if any(row[k]!=int(e=="Si") for e,row in zip(s.elements,s.A)):raise ValueError("Expected pure Si bulk")
        m=s.masses[k]
        volume=m/model.wafer.density
        flux=self.surface["solid"][:,s.solid.index("Si_bulk")]
        densities=np.array([model.wafer.density,model.side.density,model.window.density])
        rates=flux*m/densities[pts[:,3].astype(int)]
        self.surface.update(deposition_rate=rates,Si_atoms_m2_s=flux)
        # Never merge values across a corner. Projections are for plotting.
        for tag,mat in sorted(set(map(tuple,pts[:,2:4].astype(int)))):
            select=(pts[:,2]==tag)&(pts[:,3]==mat)
            area=np.zeros(len(self.mesh.points));load=area.copy()
            for p,v in zip(pts[select],rates[select]):
                for i,shape in zip(p[8:10].astype(int),p[10:12]):
                    area[i]+=p[6]*shape;load[i]+=p[6]*shape*v
            ids=np.where(area>0)[0]
            self.projections[PATCH[tag]]=dict(nodes=ids,deposition_rate=load[ids]/area[ids])
        wafer=pts[:,2]==2
        self.wafer_full=uniformity(pts[wafer],flux[wafer],volume,0.)
        self.wafer=uniformity(pts[wafer],flux[wafer],volume,model.edge_exclusion)
        row=self.ledger["Si"]
        if not normal and abs(row["actual_inlet"]-row["nominal"])>1.e-8*max(abs(row["nominal"]),1.):
            self.warnings.append("feed_flux_mismatch")
        area=self.wafer_full["area_m2"]
        factor=volume/area*60.e10
        steady=not (model.surface_dt or row["gas_storage"] or row["ads_storage"] or normal)
        available=row["input"]
        # External ions are a second source. A nominal-feed-only efficiency
        # would be misleading, even for an arbitrarily small external beam.
        comparable=steady and not row["external"] and not row["backflow"]
        row.update(nominal_limit_A_min=None if normal else supply_limit(model.feed,s,area,model.wafer.density),
                   actual_limit_A_min=row["actual_inlet"]*factor,total_limit_A_min=available*factor,
                   utilization_nominal=row["wafer"]/row["nominal"] if comparable and row["nominal"] else None,
                   utilization_actual=row["wafer"]/available if steady and available>0. else None,
                   utilization_certified=False)
        if steady and available>0.:
            fractions={k:row[k]/available for k in ("wafer","chamber","exhaust","gas_storage","ads_storage")}
            row["fractions"]=fractions
            row["utilization_certified"]=bool(0<=fractions["wafer"]<=1 and
                    abs(math.fsum(fractions.values())-1)<1.e-5 and
                    (row["utilization_nominal"] is None or 0<=row["utilization_nominal"]<=1) and
                    "feed_flux_mismatch" not in self.warnings and "outlet_backflow" not in self.warnings)
        if not row["utilization_certified"] and available>0 and steady:self.warnings.append("silicon_budget")

    def _knudsen(self):
        t=self.nodes["Tg"];rho=self.nodes["rho"]
        p=self.model
        lam=KB*t/(math.sqrt(2.)*p.cross_section*p.outlet.pressure)
        gap=float(self.mesh.points[:,1].max())
        self.nodes.update(mean_free_path=lam,Kn_gap=lam/gap)
        nr=len(np.unique(self.mesh.points[:,0]))
        dr=self.mesh.points[1,0];dz=self.mesh.points[nr,1]
        for key,field in (("rho","rho"),("T","Tg"),("SiH4","X_SiH4"),("SiH3","X_SiH3")):
            if field not in self.nodes:continue
            u=self.nodes[field]
            grad=np.hypot(*np.gradient(u.reshape(-1,nr),dz,dr)).ravel()
            self.nodes["Kn_"+key]=np.divide(lam*grad,u,out=np.zeros(len(t)),where=u>0.)
            if ((u==0)&(grad>0)).any():self.warnings.append("knudsen_invalid")
        maximum=max(v.max() for k,v in self.nodes.items() if k.startswith("Kn_"))
        if maximum>=1:self.warnings.append("knudsen_invalid")
        elif maximum>=.1:self.warnings.append("knudsen_transition")
        elif maximum>=.01:self.warnings.append("knudsen_slip")
        self.warnings=list(dict.fromkeys(self.warnings))

    def summary(self):
        return dict(metadata=self.metadata,assessment=self.assessment,convergence=self.convergence,
                    stats=self.stats,ledger=self.ledger,wafer=self.wafer,wafer_full=self.wafer_full,
                    warnings=self.warnings,mesh_hash=self.mesh.digest)

    def save(self,file):
        """Portable C4 reference archive. No user collision data are exported."""
        with Path(file).open("wb") as f:
            np.savez_compressed(f,**{"raw_"+k:v for k,v in self.raw.items()},**self.mesh.arrays(),
                                model=self.model.model_dump_json(),summary=json.dumps(self.summary(),allow_nan=False))
        return Path(file)

    @classmethod
    def load(cls,file):
        with np.load(file,allow_pickle=False) as z:
            model=PECVD.model_validate_json(str(z["model"]))
            mesh=Mesh(*(z[k] for k in ("points","triangles","material","boundary")))
            raw={k[4:]:z[k] for k in z if k.startswith("raw_")}
            meta=json.loads(str(z["summary"]))["metadata"]
        net=model.mechanism.compile(model.wafer.name)
        if mesh.digest!=meta["mesh_hash"] or net.digest!=meta["mechanism_hash"]:
            raise ValueError("Inconsistent C4 archive")
        return cls(model,mesh,net,raw,meta["geometry"]=="normal_reservoir")
