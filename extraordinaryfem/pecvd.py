"""Shared PECVD feed, material, geometry and deposition utilities."""
from __future__ import annotations
from typing import Literal
import math
import numpy as np
from pydantic import Field, model_validator
from .config import Strict
from .chemistry import KB
from .chem_model import Positive, Nonnegative
from .mesh import Mesh
from .result import gauss_uniformity

PATCH={1:"axis",2:"wafer",3:"side",4:"inlet",5:"exit",6:"window"}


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


def uniformity(pts,flux,atom_volume,edge):
    raw=gauss_uniformity(pts[:,4],pts[:,6],flux,edge,True)
    u=gauss_uniformity(pts[:,4],pts[:,6],np.asarray(flux)*atom_volume,edge)
    u.update(integral_atoms_s=raw["integral"],mean_m_s=u["mean"],mean_A_min=u["mean"]*60.e10,
             minimum_m_s=u["minimum"],maximum_m_s=u["maximum"],edge_exclusion=edge,
             underflow=raw["underflow"],cv=raw["cv"],discretization="boundary_gauss_quadrature")
    return u
