"""Electron transport from Becker et al. PSST 26 (2017) 044001, Ar supplement."""
from functools import lru_cache
import hashlib

import numpy as np

from .primitives import AMU, DATA_DIR, KB, ME, EV

TABLE=DATA_DIR/"argon-becker-2017.csv"
DIGEST="96d1650ec7b8378cc2f706577873f76bbfb2a28de7ee0c865c43a2f2d949704b"


def tabulate(tables,name,energy,values,method="pchip"):
    """Pack a local cubic in increasing powers of energy. Energies are in eV."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    if method=="spline":
        coeff=CubicSpline(energy,values,bc_type="natural").c
    elif method=="pchip":
        coeff=PchipInterpolator(energy,values).c
    else:
        raise ValueError("Unknown RF interpolation method")
    tables[name+"_energy"]=np.asarray(energy,dtype=float)
    tables[name+"_coefficients"]=np.ascontiguousarray(coeff[::-1].T).ravel()


@lru_cache(maxsize=1)
def read():
    if hashlib.sha256(TABLE.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=DIGEST:
        raise ValueError("Becker Ar coefficient hash mismatch")
    data=np.loadtxt(TABLE,delimiter=",")
    data.flags.writeable=False
    return data.T


def tables(pressure,closure):
    """Tabulate drift, diffusion, reactions and energy losses in SI."""
    ng=pressure/(KB*300.)
    u,kex,kion,kel,nu,nuw,xi0,xi2,w0,w2,nd,nb=read()
    t={}
    if closure=="dda53":
        tabulate(t,"mobility",u,nb/ng)
        tabulate(t,"diffusion",u,nd/ng)
    elif closure=="ddan":
        # The zero-field row has 0/0 flux-weighted frequencies.
        # Use the first nonzero field row to extend to the thermal limit.
        be=EV/ME/ng/np.r_[nu[1],nu[1:]]
        dw=EV/ME/ng/np.r_[nuw[1],nuw[1:]]
        tabulate(t,"mobility",u,be)
        tabulate(t,"diffusion",u,be*(xi0+xi2))
        tabulate(t,"pressure",u,xi0+xi2)
        tabulate(t,"energy_pressure",u,w0+w2)
        tabulate(t,"energy_mobility",u,dw*(5./3.+(2./3.)*xi2/xi0))
        tabulate(t,"energy_diffusion",u,dw)
    else:
        raise ValueError("Expected ddan or dda53 closure")
    tabulate(t,"ionization",u,kion*ng)
    tabulate(t,"loss",u,ng*(11.55*kex+15.76*kion+kel))
    return t


def frost_mobility(pressure,temperature):
    """Weak field drift limit of Khrapak 2019 Eq. (4) and Table I."""
    speed=np.sqrt(KB*temperature/(39.948*AMU))
    return .0168*speed*1.e21*KB*temperature/pressure


def metadata():
    return dict(origin="bundled_literature",dataset_id="becker-2017-ar",
                source="https://iopscience.iop.org/article/10.1088/1361-6595/aa5cce/data",
                doi="10.1088/1361-6595/aa5cce",sha256=DIGEST,license="CC BY 3.0",
                gas_temperature_K=300.,interval_eV=read()[0,[0,-1]].tolist())
