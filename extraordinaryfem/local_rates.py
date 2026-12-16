"""Thermochemical coefficient grids shared by the fluid and MCC closures.

Flattening order (slow to fast) is gas temperature, nitrogen fraction of
the reactive ground-state reservoir, dissociation, vibrational energy,
ionization and Te.
The two-term solve at fixed energy avoids interpolation across folds in E/N.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from .chemistry import CrossSections, EV, KB, ME, GAMMA, EPS0

GRID_KEYS=("tg_grid","fraction_grid","dissociation_grid","vibration_energy_grid","ionization_grid","temperature")

def gas_mixture(fraction,dissociation):
    f,d=fraction,dissociation
    unnormalized={"Ar":1-f,"N2":f*(1-d),"N":2*f*d}
    return {k:v/(1+f*d) for k,v in unnormalized.items() if v>0}

def axes(p):
    f=p.gas.get("N2",0.)
    if f==0 or f==1:
        fractions=(f,)
    else:
        width=min(.04,.25*min(f,1-f))
        fractions=(f-width,f,f+width)
    temperatures=(p.gas_temperature,)
    if p.gas_heat:
        lo=min(p.gas_temperature,p.wall_temperature)
        hi=max(p.gas_temperature,p.wall_temperature)
        temperatures=(lo,max(lo+100.,hi),max(600.,1.5*hi,lo+200.))
    diss=(0.,.05,.20,.60) if f else (0.,)
    if p.rate_model=="inlet":return (p.gas_temperature,),(f,),(0.,)
    if p.vibration_model=="transport" and p.coulomb!="off":
        # Keep the default joint EEPF table within 512 MB. The axes are
        # recorded in results and may be overridden explicitly.
        if len(temperatures)>1:temperatures=(temperatures[0],temperatures[-1])
        if len(fractions)>1:fractions=(fractions[0],fractions[-1])
        if f:diss=(0.,.2)
    return tuple(tuple(custom or default) for custom,default in [
        (p.rate_tg_grid,temperatures),(p.rate_fraction_grid,fractions),(p.rate_dissociation_grid,diss)])

@lru_cache(maxsize=2)
def build_local(key,method,pressure,frequency,cells,coulomb,gas_axes,vibration_grid=(),local=True,fast=True):
    from .vibration import mean_energy
    tg_grid,f_grid,d_grid=gas_axes
    x=np.array([0.,1.e-5,1.e-4,5.e-4,.003] if coulomb!="off" else [0.])
    # Below the cold limit some mixtures require negative field heating.
    lo=max(.55 if min(f_grid)<.5 else .25,1.5*KB*max(tg_grid)/EV)
    te=np.geomspace(lo,9.,104)
    block=len(x)*len(te)
    tv_grid=vibration_grid or (None,)
    rows=block*len(tg_grid)*len(f_grid)*len(d_grid)*len(tv_grid)
    if rows*cells>64_000_000:
        raise ValueError("Reduce rate grid sizes or energy_cells. The EEDF alone would exceed 512 MB.")
    f=np.empty((rows,cells))
    tables={}
    from . import _core
    # Vibration tables use the reversible low-energy solver and its cold
    # continuation. Keep the established per-temperature parallelism there.
    batch=fast and not vibration_grid and method!="maxwellian"
    targets,ratios=[a.ravel() for a in np.broadcast_arrays(te,x[:,None])]
    def compute(job):
        i,xs,fraction,diss=job
        tg=xs.tg
        mixture=gas_mixture(fraction,diss)
        if not all(gas+"_ion" in xs.channels for gas in mixture):
            raise ValueError("Local EEDF requires cross sections for each ground-state constituent")
        N=pressure/(KB*tg)
        omega_n=2*np.pi*frequency/N
        ei=0.
        if method=="maxwellian":
            F=xs.maxwell(te)
            rates=xs.coefficients(F)
        else:
            if batch:
                args=xs._swarm_inputs(mixture,omega_n)
                F,field,logl=_core.local_inverse(*args[:-1],np.asarray(args[-1]),targets,ratios,N,coulomb=="ee_ei")
                ei=np.pi*(EV/(4*np.pi*EPS0))**2*logl*ratios*(coulomb=="ee_ei")
                names=list(xs.channels)
                growth=[(v,names.index(k+"_ion"),names.index(k+"_di") if k+"_di" in names else -1)
                        for k,v in mixture.items()]
                coeff,trans=_core.local_moments(F,xs.u*np.asarray(list(xs.channels.values())),
                    xs.u,xs.u[1:]-xs.du*.5,args[3],growth,ei,omega_n,GAMMA,xs.du)
                rates=dict(zip(names,coeff.T))
                rates["field_td"]=field
            else:
                sol=xs.inverse(mixture,te,x[:,None],N,omega_n,coulomb=="ee_ei",cold_extension=bool(vibration_grid))
                F=sol["F"]
                rates=sol["rates"]
                ei=sol["ei"]
                rates["field_td"]=sol["field_td"]
                if vibration_grid:rates["cold_extension"]=sol["cold_extension"]
            rates["ei_momentum_N"]=(2./3.)*GAMMA*ei*np.maximum(0.,1.5*F[:,0]-.5*F[:,1])
        if batch:
            mu,dif=trans[:,0],trans[:,1]
            ac=trans[:,2]+1j*trans[:,3]
        else:
            mu,dif=xs.transport(mixture,F,0,rates,ei)
            ac,_=xs.transport(mixture,F,omega_n,rates,ei)
        rates["mobility_N"]=mu.real
        rates["diffusion_N"]=dif.real
        z=EV/(ME*ac)
        rates["ac_collision_N"]=z.real
        rates["ac_inertia"]=z.imag/omega_n
        sl=slice(i*block,(i+1)*block)
        f[sl]=F
        return sl,rates

    def jobs():
        nonlocal xs
        for i,(tg,fraction,diss,tv) in enumerate(product(tg_grid,f_grid,d_grid,tv_grid)):
            if not i%(len(f_grid)*len(d_grid)*len(tv_grid)):cache={}
            if tv not in cache:cache[tv]=CrossSections(key,tg,n=cells,vibrational_temperature=tv)
            xs=cache[tv]
            yield i,xs,fraction,diss

    def collect(results):
        for sl,rates in results:
            for k,data in rates.items():
                if k not in tables:tables[k]=np.empty(rows)
                tables[k][sl]=data

    xs=None
    workers=min(6,_core.rate_threads(),rows//block)
    if batch and workers>1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(compute,jobs()))
    else:
        collect(map(compute,jobs()))
    vv=mean_energy(vibration_grid,key) if vibration_grid else None
    for k,axis in zip(GRID_KEYS,(*gas_axes,vv,x,te)):
        if axis is None or (not local and k in GRID_KEYS[:3]):continue
        tables[k]=np.asarray(axis,dtype=float)
    return tables,xs.u,f

def weights(table,values):
    """Yield (flat row indices, interpolation weights) for one or more points."""
    te,ionization,Tg,Ar,N2,N,ev=[np.asarray(x) for x in values]
    nit=N2+.5*N
    coords=(Tg,nit/np.maximum(1.,Ar+nit),.5*N/np.maximum(1.,nit),ev,ionization,te)
    choices=[]
    for key,value in zip(GRID_KEYS,coords):
        axis=table.get(key)
        if axis is None or len(axis)<2:continue
        j=np.clip(np.searchsorted(axis,value),1,len(axis)-1)
        a=np.clip((value-axis[j-1])/(axis[j]-axis[j-1]),0,1)
        choices.append(((len(axis),j-1,1-a),(len(axis),j,a)))
    for case in product(*choices):
        row=0
        weight=1.
        for n,k,w in case:
            row=row*n+k
            weight=weight*w
        yield row,weight

def coordinates(nodes,ids=slice(None)):
    te=nodes["Te"][ids]
    def get(name):
        return nodes[name][ids] if name in nodes else np.zeros_like(te)
    return te,get("ionization_fraction"),get("Tg"),get("Ar"),get("N2"),get("N"),get("vibration_energy")

def average_distributions(table,f,nodes,kernel):
    ids=kernel.gas_nodes
    w=np.asarray(kernel.volumes)
    ns=nodes["ne"][ids]*w
    volume=np.zeros(len(f))
    population=np.zeros(len(f))
    for j,a in weights(table,coordinates(nodes,ids)):
        volume+=np.bincount(j,weights=a*w,minlength=len(f))
        population+=np.bincount(j,weights=a*ns,minlength=len(f))
    return (volume/volume.sum())@f,(population/population.sum())@f
