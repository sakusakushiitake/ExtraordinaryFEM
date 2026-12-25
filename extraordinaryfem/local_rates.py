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

from .chemistry import CrossSections, EV, KB, ME, GAMMA, EPS0, excited_options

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

EEPF_VALUES = 64_000_000


class DistributionBlocks:
    """Recompute only supported EEPF rows for a large, fixed moment table."""
    def __init__(self, rows, block, cells, reconstruct):
        self.shape=(rows,cells)
        self.block=block
        self.reconstruct=reconstruct

    def __len__(self):
        return self.shape[0]

    def average(self, weights):
        out=np.zeros((len(weights),self.shape[1]))
        for start in range(0,len(self),self.block):
            w=weights[:,start:start+self.block]
            ids=np.flatnonzero(np.any(w,axis=0))
            if ids.size:
                rows=self.reconstruct(start//self.block,ids)
                out+=w[:,ids]@rows
        return tuple(out)


@lru_cache(maxsize=2)
def build_local(key,method,pressure,frequency,cells,coulomb,gas_axes,vibration_grid=(),local=True,fast=True,
                n2_predissociation="legacy",ar_resonance_model="off",n_excited_model="off",
                kinetic_grid="uniform",n2_rotation="forward_only",cold_rates="legacy"):
    from .kinetic_grid import grid
    from .vibration import mean_energy
    tg_grid,f_grid,d_grid=gas_axes
    x=np.array([0.,1.e-5,1.e-4,5.e-4,.003] if coulomb!="off" else [0.])
    # Below the cold limit some mixtures require negative field heating.
    lo=max(.55 if min(f_grid)<.5 else .25,1.5*KB*max(tg_grid)/EV)
    te=np.geomspace(lo,9.,104)
    native,_=grid(cells,120.,kinetic_grid=="refined")
    cold=cold_rates=="extended"
    if cold:te=np.r_[chemistry.cold_knots(lo,native[0]),te]
    block=len(x)*len(te)
    tv_grid=vibration_grid or (None,)
    rows=block*len(tg_grid)*len(f_grid)*len(d_grid)*len(tv_grid)
    stream=rows*len(native)>EEPF_VALUES
    if stream and ((not cold and kinetic_grid=="uniform") or rows*128>EEPF_VALUES or block*len(native)>EEPF_VALUES):
        raise ValueError("Reduce rate grid sizes or energy_cells. The EEDF alone would exceed 512 MB.")
    f=None if stream else np.empty((rows,len(native)))
    tables={}
    from . import _core
    # Vibration tables use the reversible low-energy solver and its cold
    # continuation. Keep the established per-temperature parallelism there.
    batch=(fast and not vibration_grid and method!="maxwellian" and
           kinetic_grid=="uniform" and n2_rotation=="forward_only")
    targets,ratios=[a.ravel() for a in np.broadcast_arrays(te,x[:,None])]
    def compute(job,ids=None):
        i,xs,fraction,diss=job
        tg=xs.tg
        mixture=gas_mixture(fraction,diss)
        if not all(gas+"_ion" in xs.channels for gas in mixture):
            raise ValueError("Local EEDF requires cross sections for each ground-state constituent")
        N=pressure/(KB*tg)
        omega_n=2*np.pi*frequency/N
        ei=0.
        if method=="maxwellian":
            F=xs.maxwell(te if ids is None else targets[ids])
            if ids is not None:return F
            rates=xs.coefficients(F)
        else:
            if batch:
                args=xs._swarm_inputs(mixture,omega_n)
                marked=np.zeros(block)
                try:
                    F,field,logl=_core.local_inverse(*args[:-1],np.asarray(args[-1]),targets,ratios,N,coulomb=="ee_ei")
                except RuntimeError as exc:
                    if not cold or "below accessible zero-field branch" not in str(exc):raise
                    sol=xs.inverse(mixture,te,x[:,None],N,omega_n,coulomb=="ee_ei",cold_extension=True)
                    F,field,logl,marked=sol["F"],sol["field_td"],sol["log_lambda"],sol["cold_extension"]
                if ids is not None:return F[ids]
                ei=np.pi*(EV/(4*np.pi*EPS0))**2*logl*ratios*(coulomb=="ee_ei")
                names=list(xs.channels)
                growth=[(v,names.index(k+"_ion"),names.index(k+"_di") if k+"_di" in names else -1)
                        for k,v in mixture.items()]
                coeff,trans=_core.local_moments(F,xs.u*np.asarray(list(xs.channels.values())),
                    xs.u,xs.u[1:]-xs.du*.5,args[3],growth,ei,omega_n,GAMMA,xs.du)
                rates=dict(zip(names,coeff.T))
                rates["field_td"]=field
                if cold:rates["cold_extension"]=marked
            else:
                # A cold extension depends on its nearest warmer anchor.
                # Reuse the complete block when any requested row needs it.
                subset=ids is not None and (cold or "cold_extension" not in tables or
                                            not np.any(tables["cold_extension"][i*block:(i+1)*block]))
                try:
                    sol=xs.inverse(mixture,targets[ids] if subset else te,ratios[ids] if subset else x[:,None],
                                   N,omega_n,coulomb=="ee_ei",cold_extension=bool(vibration_grid) or cold,zero_anchor=cold)
                except RuntimeError as exc:
                    raise RuntimeError(f"Rate table Tg={tg}, N2={fraction}, dissociation={diss}, "
                                       f"Tv={xs.vibrational_temperature}: {exc}") from exc
                if ids is not None:return sol["F"] if subset else sol["F"][ids]
                F=sol["F"]
                rates=sol["rates"]
                ei=sol["ei"]
                rates["field_td"]=sol["field_td"]
                if vibration_grid or cold:rates["cold_extension"]=sol["cold_extension"]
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
        rates["ac_inertia"]=z.imag/omega_n if omega_n else np.ones_like(ac.real)
        sl=slice(i*block,(i+1)*block)
        if not stream:f[sl]=F
        return sl,rates

    def cross(tg,tv):
        return CrossSections(key,tg,n=cells,vibrational_temperature=tv,n2_predissociation=n2_predissociation,
                             ar_resonance_model=ar_resonance_model,n_excited_model=n_excited_model,
                             kinetic_grid=kinetic_grid,n2_rotation=n2_rotation)
    def jobs():
        for i,(tg,fraction,diss,tv) in enumerate(product(tg_grid,f_grid,d_grid,tv_grid)):
            if not i%(len(f_grid)*len(d_grid)*len(tv_grid)):cache={}
            if tv not in cache:
                cache[tv]=cross(tg,tv)
            yield i,cache[tv],fraction,diss

    def collect(results):
        for sl,rates in results:
            for k,data in rates.items():
                if k not in tables:tables[k]=np.empty(rows)
                tables[k][sl]=data

    workers=min(32,_core.rate_threads(),rows//block,max(1,EEPF_VALUES//(block*len(native))))
    if batch and workers>1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(compute,jobs()))
    else:
        collect(map(compute,jobs()))
    vv=mean_energy(vibration_grid,key) if vibration_grid else None
    for k,axis in zip(GRID_KEYS,(*gas_axes,vv,x,te)):
        if axis is None or (not local and k in GRID_KEYS[:3]):continue
        tables[k]=np.asarray(axis,dtype=float)
    if stream:
        points=tuple(product(tg_grid,f_grid,d_grid,tv_grid))
        def reconstruct(i,ids):
            tg,fraction,diss,tv=points[i]
            return compute((i,cross(tg,tv),fraction,diss),ids)
        f=DistributionBlocks(rows,block,len(native),reconstruct)
    return tables,native,f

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
    if isinstance(f,DistributionBlocks):return f.average(np.stack((volume/volume.sum(),population/population.sum())))
    return (volume/volume.sum())@f,(population/population.sum())@f

# C2. No process-global cache. Keys in this module are exact tuples of
# physical coordinates. Only the interpolation cells have finite resolution.
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import weakref
from time import perf_counter

from . import _core, chemistry
from .collision_data import MAP, CollisionSet

MIB = 1 << 20
BUDGET = dict(records=96*MIB,index=32*MIB,scratch=256*MIB,reconstruction=32*MIB,temporary=32*MIB)
POLICY = "temporal/equal/isotropic/pairwise-v1/linear-remap/Kuhn-log-T-v1"


def _digest(data):
    return sha256(json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _identity(key,channels,mechanism,grid,options):
    from .physics.resolve import ResolvedRates
    selection=key.digest if isinstance(key,ResolvedRates) else key
    return _digest(dict(sha=chemistry.metadata(key)["sha256"],selection=selection,classification=MAP,
                        mechanism=mechanism,channels=channels,grid=grid,policy=POLICY,options=options))


def _transport(row,omega_N):
    ac=complex(row["mobility_ac_real_N"],row["mobility_ac_imag_N"])
    if ac==0 or row["mobility_N"]<=0 or row["diffusion_N"]<=0:
        raise ValueError("closure_invalid: invalid transport moment")
    z=EV/(ME*ac)
    row.update(ac_collision_N=z.real,ac_inertia=z.imag/omega_N if omega_N else 1.)
    return row


def _curve(points,keys):
    times=sorted(points)
    values=np.asarray([[points[t][k] for k in keys] for t in times],dtype=float)
    if not np.all(np.isfinite(values)):raise ValueError("closure_invalid: nonfinite vertex")
    return _core.MomentCurve(times,len(keys),values.ravel())


def growth_error(a,b):
    return abs((a["ionization_N"]-a["attachment_N"])-(b["ionization_N"]-b["attachment_N"])) / (
        b["ionization_N"]+b["attachment_N"]+1.e-21)


def _midpoints(rows,keys,step):
    """Test a directly solved interior knot against its two neighbours.
    Return exact bisection requests on high curvature intervals.
    """
    ts=sorted(rows)
    if len(ts)<3:return []
    t=np.log(ts)
    y=np.asarray([[rows[v][k] for k in keys] for v in ts])
    ok=np.all(y>0.,axis=0)
    y[:,ok]=np.log(y[:,ok])
    w=((t[1:-1]-t[:-2])/(t[2:]-t[:-2]))[:,None]
    error=np.abs(y[1:-1]-(1.-w)*y[:-2]-w*y[2:])
    error[:,~ok]/=np.maximum(np.abs(y[1:-1,~ok]),1.e-21)
    selected=set()
    for i in np.flatnonzero(error.max(axis=1)>.006):
        for j in (i,i+1):
            if t[j+1]-t[j]>step:selected.add(math.sqrt(ts[j]*ts[j+1]))
    return sorted(selected)


class _Store:
    """Commit jobs in key order. Surviving views keep immutable curves alive."""
    def __init__(self,model_key,keys,worker_bytes,budget=None):
        self.model_key=model_key
        self.keys=tuple(keys)
        self.linear=[i for i,k in enumerate(keys) if k.startswith("mobility_ac_")]
        self.budget=BUDGET | (budget or {})
        if any(not 0<v<=BUDGET[k] for k,v in self.budget.items()):raise ValueError("Invalid moment budget")
        self.worker_bytes=int(worker_bytes)
        self.workers=min(32,_core.rate_threads(),self.budget["scratch"]//self.worker_bytes)
        if self.workers<1:raise MemoryError("Direct solve exceeds scratch budget")
        self.records={}
        self.age={}
        self.generation=0
        self.snapshots=weakref.WeakValueDictionary()
        self.witness=set()
        self.topology={}
        self.surface_generation=0
        self.publications=sha256(self.model_key.encode())
        self.stats={k:0 for k in ("moment_cache_bytes","moment_cache_peak_bytes","transport_scratch_peak_bytes",
                    "direct_solves","interpolation_hits","refinement_requests","rejected_steps","evictions",
                    "branch_conflicts","reconstruction_solves","seconds_direct","seconds_lookup",
                    "seconds_reconstruction","index_peak_bytes","reconstruction_peak_bytes")}
        self.stats["scratch_per_worker_bytes"]=self.worker_bytes
        self.stats["worker_limit"]=self.workers

    def _jobs(self,jobs,fn,offset):
        # Ordered retrieval also selects the lowest failed job ID. Do not
        # publish partial results or change eviction order from worker threads.
        def job(item):
            idx,args=item
            try:return fn(*args)
            except Exception as e:raise ValueError(f"Moment job {idx} {args[:3]}: {e}") from e
        workers=min(self.workers,len(jobs))
        if not workers:return []
        self.stats["transport_scratch_peak_bytes"]=max(self.stats["transport_scratch_peak_bytes"],
                                                       workers*self.worker_bytes)
        start=perf_counter()
        try:
            if workers==1:return list(map(job,enumerate(jobs,offset)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(job,enumerate(jobs,offset)))
        finally:self.stats["seconds_direct"]+=perf_counter()-start

    def _publish(self,axes,requests,branch=0):
        start=perf_counter()
        def lap(key):
            nonlocal start
            now=perf_counter()
            self.stats[key]=self.stats.get(key,0.)+(now-start)
            start=now
        vertices=sorted(requests)
        ids=[(branch,x) for x in vertices]
        live=set(ids)
        pinned={c for view in self.snapshots.values() for c in view.curves}
        index=(1024*(len(self.records)+len(ids)+len(pinned)+len(self.witness))
               +sum(len(a)*16 for a in axes))
        if index>self.budget["index"]:raise MemoryError("Moment index budget exceeded")
        self.stats["index_peak_bytes"]=max(self.stats["index_peak_bytes"],index)
        lap("seconds_cache_index")
        jobs=[]
        for key in ids:
            lo,hi=requests[key[1]]
            cur=self.records.get(key)
            if cur is None or lo<cur.knots[0] or hi>cur.knots[-1]:
                jobs.append((key,lo,hi,cur))
        lap("seconds_cache_lookup")
        # Pending curves are counted as well as old snapshots. Eviction
        # never changes an already published Newton surface.
        self.stats["refinement_requests"]+=len(jobs)
        used=sum(x.bytes for x in set(self.records.values())|pinned)
        oldest=sorted((k for k in self.records if k not in live and self.records[k] not in pinned),key=lambda k:(self.age[k],k))
        lap("seconds_cache_eviction_plan")
        for offset in range(0,len(jobs),self.workers):
            batch=jobs[offset:offset+self.workers]
            built=self._jobs(batch,self.build,offset)
            # _jobs includes direct evaluation, measured separately.
            start=perf_counter()
            for (key,*_), item in zip(batch,built):
                curve,solves=item[:2]
                if len(item)>2:self.topology[key]=item[2]
                self.stats["direct_solves"]+=solves
                while used+curve.bytes>self.budget["records"] and oldest:
                    victim=oldest.pop(0)
                    used-=self.records.pop(victim).bytes
                    del self.age[victim]
                    self.topology.pop(victim,None)
                    self.stats["evictions"]+=1
                if used+curve.bytes>self.budget["records"]:raise MemoryError("Moment record budget exceeded")
                self.stats["moment_cache_peak_bytes"]=max(self.stats["moment_cache_peak_bytes"],used+curve.bytes)
                # jobs holds replaced curves until this publication ends.
                # Keep them in the temporary high water estimate.
                self.records[key]=curve
                self.age[key]=self.generation+1
                used+=curve.bytes
            lap("seconds_cache_store")
        if jobs:
            self.witness.clear()
            self.surface_generation+=1
        self.generation+=1
        for key in ids:self.publications.update(repr(key).encode()+b"\0")
        self.age.update(dict.fromkeys(ids,self.generation))
        self.stats["moment_cache_bytes"]=sum(c.bytes for c in set(self.records.values())|pinned)
        lap("seconds_cache_publish")
        view=_core.FrozenRateView(axes,vertices,[self.records[k] for k in ids],self.keys,self.linear,branch)
        lap("seconds_cache_view")
        return view

    def fingerprint(self):
        h=sha256(self.model_key.encode())
        for key,curve in sorted(self.records.items()):
            h.update(repr(key).encode())
            h.update(np.asarray(curve.knots,dtype="<f8").tobytes())
            for i in range(len(curve.knots)):h.update(np.asarray(curve.row(i),dtype="<f8").tobytes())
        return h.hexdigest()


def _limits(axes,rows):
    return {tuple(x[:-2]):tuple(x[-2:]) for x in _core.moment_requests(axes,rows)}


def _scratch(n,channels,reversible):
    # Worst-case two gain destinations/channel, three concurrent copies of
    # tabulated cross sections, local Landau vectors and reversible block.
    return 2*MIB+n*(80*channels+1024)+(8*min(3501,n)**2 if reversible else 0)

class _ArNOracle:
    """Ar/N closure including the legacy dissociative split and vibrational
    ladder. Invert for the field and independently solve the temporal problem
    at that field; never call extend_cold. Temporary, local to one worker.
    """
    def __init__(self,cache,point):
        from .vibration import temperature
        tg,y,d,x,ev=point
        self.N=cache.pressure/(KB*tg)
        self.omega=cache.omega/self.N
        self.x=x
        self.ei=cache.coulomb=="ee_ei"
        self.mix=gas_mixture(y,d)
        tv=float(temperature(ev,cache.key)) if ev else None
        self.xs=xs=CrossSections(cache.key,tg,n=cache.n,vibrational_temperature=tv,
                                 n2_predissociation=cache.n2_predissociation,**cache.excited)
        args=xs._swarm_inputs(self.mix,self.omega)
        self.sw=_core.Swarm(*args)
        self.mt=args[3]
        self.channels=tuple(xs.channels)
        self.weights=xs.u*np.asarray(list(xs.channels.values()))
        self.growth=[(v,self.channels.index(k+"_ion"),self.channels.index(k+"_di") if k+"_di" in self.channels else -1)
                     for k,v in self.mix.items()]
        self.tv=tv

    def solve(self,t):
        raw=self.sw.inverse([t],[self.x],self.N,self.ei)[0]
        td=raw[-3]
        ne=self.x*self.N
        direct=self.sw.direct(td,self.N,ne,ne if self.ei else 0.,True)
        s=direct.stats
        if direct.status!="ok" or abs(s["temperature"]/t-1.)>=1.e-6:
            raise ValueError(f"closure_invalid at {t} eV: {direct.status}")
        F=np.asarray(direct.F)
        record=self.integrate(F,s["ei"],td)
        record.update(mean_energy=1.5*s["temperature"],branch_id=0,closure_valid=1.,row_error=s["row_error"])
        return record,F

    def integrate(self,f,ei,td):
        xs=self.xs
        if xs.refined:
            rates=xs.coefficients(f[None,:])
            mu,diff=xs.transport(self.mix,f[None,:],0.,rates,ei)
            ac,_=xs.transport(self.mix,f[None,:],self.omega,rates,ei)
            b=np.array([[mu[0].real,diff[0].real,ac[0].real,ac[0].imag]])
            r={k:v[0] for k,v in rates.items()}
        else:
            a,b=_core.local_moments(f[None,:],self.weights,xs.u,xs.u[1:]-.5*xs.du,
                                    self.mt,self.growth,np.array([ei]),self.omega,GAMMA,xs.du)
            r=dict(zip(self.channels,a[0]))
        r.setdefault("N2_superelastic_loss",0.)
        r.setdefault("N2_superelastic",0.)
        r.update(mobility_N=b[0,0],diffusion_N=b[0,1],mobility_ac_real_N=b[0,2],
                 mobility_ac_imag_N=b[0,3],field_td=td,attachment_N=0.,attachment_energy_N=0.,
                 ei_momentum_N=2./3.*GAMMA*ei*max(0.,1.5*f[0]-.5*f[1]))
        r["ionization_N"]=sum(x*(r[k+"_ion"]+r.get(k+"_di",0.)) for k,x in self.mix.items())
        return _transport(r,self.omega)


class PlasmaCache(_Store):
    """Solve-scoped provider. Coordinates are a factored simplex (nitrogen
    feed fraction and dissociation), Tg, ionization and vibrational energy.
    The fixed pressure and drive determine N and omega/N at every vertex.
    """
    def __init__(self,model):
        p=model.parameters
        from .physics.resolve import rate_key
        self.key=rate_key(model)
        self.n=p.energy_cells
        self.pressure=p.pressure
        self.coulomb=p.coulomb
        self.omega=2*math.pi*(p.bias_frequency if p.mode=="ccp" else p.microwave_frequency)
        self.vib=p.vibration_model=="transport"
        self.n2_predissociation=p.n2_predissociation
        # Phase 2A/2B rate-only moments; empty at legacy defaults.
        self.excited=excited_options(p)
        seed=CrossSections(self.key,p.gas_temperature,n=self.n,n2_predissociation=self.n2_predissociation,**self.excited)
        self.u=seed.u
        self.widths=seed.widths
        self.boundaries={}
        keys=sorted(set(seed.channels)|{"mean_energy","branch_id","closure_valid","row_error","N2_superelastic","N2_superelastic_loss","ionization_N",
            "attachment_N","attachment_energy_N","mobility_N","diffusion_N","mobility_ac_real_N",
            "mobility_ac_imag_N","field_td","ei_momentum_N","ac_collision_N","ac_inertia"})
        # Use dyadic local cells. Endpoints are physical boundaries, not
        # density floors. No tensor product is populated.
        self.axes=[tuple(range(100,5026,25)),np.linspace(0,1,257).tolist(),np.linspace(0,1,65).tolist(),
                   [0.,*np.geomspace(1.e-12,1.,101)],np.linspace(0,3,97).tolist()]
        if p.rate_model=="inlet":
            self.axes[:3]=[[p.gas_temperature],[p.gas.get("N2",0.)],[0.]]
        options=[self.pressure,self.omega,self.coulomb,self.vib,p.rate_model,self.axes,self.n2_predissociation]
        if model.physics:
            from .physics_db import provenance_report
            options.append(provenance_report(model)["physics_digest"])
        if self.excited:options.append(sorted(self.excited.items()))
        if model.kinetic_options()["cold_rates"]=="extended":options.append("extended")
        model_key=_identity(self.key,keys,[model.mechanism.catalog(),model.mechanism.model_dump(mode="json")],[self.n,120.],
                    options)
        super().__init__(model_key,keys,_scratch(len(self.u),280 if self.vib else 160,self.vib))
        self.active=None

    def build(self,key,lo,hi,current):
        _,point=key
        oracle=_ArNOracle(self,point)
        rows={} if current is None else {t:dict(zip(self.keys,current.row(j))) for j,t in enumerate(current.knots)}
        # Cover Newton probes and retain a halo to avoid repeated extensions.
        first=math.floor(math.log(lo)*32)-2
        last=math.ceil(math.log(hi)*32)+2
        requested=[math.exp(i/32) for i in range(first,last+1)]
        if oracle.tv or lo<.6 or oracle.xs.rot is not None:
            if key not in self.boundaries:
                ne=oracle.x*oracle.N
                zero=oracle.sw.direct(0.,oracle.N,ne,ne if oracle.ei else 0.)
                if zero.status!="ok":raise ValueError(f"unreachable_energy: {zero.status}")
                self.boundaries[key]=zero.stats["temperature"]
            lower=self.boundaries[key]
            requested=[x for x in requested if x>lower*1.00001]
            if lo<=lower*1.00001:requested.insert(0,lower*1.00001)
        if len(requested)<2:raise ValueError("unreachable_energy: cold kinetic branch")
        count=0
        for level in range(4):
            for t in requested:
                if t not in rows:
                    rows[t]=oracle.solve(t)[0]
                    count+=1
            requested=_midpoints(rows,("Ar_ion","N2_ion","N_ion","N2_diss","Ar_meta","N2_A",
                                      "Ar_loss","N2_loss","N_loss","mobility_N","diffusion_N"),.008)
            if not requested:break
        return _curve(rows,self.keys),count

    def prepare(self,requests):
        self.active=None
        if len(requests)*1024>self.budget["temporary"]:raise MemoryError("Moment staging budget exceeded")
        self.last=requests
        bounds=_limits(self.axes,requests)
        self.active=self._publish(self.axes,bounds)
        return self.active

    def finish(self,raw,kernel):
        self.stats["interpolation_hits"]+=raw["stats"].get("interpolation_hits",0.)
        self.stats["seconds_lookup"]+=raw["stats"].get("seconds_lookup",0.)
        self.stats["rejected_steps"]+=raw["stats"].get("rejected_steps",0.)
        if raw["stats"].get("converged") and not raw["stats"].get("extinct"):
            self.reconstruct(raw,kernel)
            s=raw["stats"]
            if (s["moment_direct_error"]>.05 or s["reconstruction_normalization_error"]>=1.e-10
                    or s["reconstruction_temperature_error"]>.01):
                raw["warnings"].append("rate_cache_accuracy")
                s.update(converged=0.,post_finish_check_failed=1.,post_finish_failed_rate_cache=1.)
        raw["stats"].update(self.stats)

    def reconstruct(self,raw,kernel):
        start=perf_counter()
        ids=kernel.gas_nodes
        t=raw["nodes"]["Te"][ids]
        V=np.asarray(kernel.volumes)
        population=V*raw["nodes"]["ne"][ids]
        weights=np.stack([V/V.sum(),population/population.sum()],axis=1)
        # Aggregate in mesh order and solve only knots with nonzero support.
        totals={}
        spots=set(np.linspace(0,len(t)-1,min(5,len(t)),dtype=int).tolist())
        spotF={i:np.zeros(len(self.u)) for i in spots}
        for i,(row,te) in enumerate(zip(self.last,t)):
            for key,j,w in self.active.weights(row[:-2],te):
                knots=totals.setdefault(tuple(key),{})
                if j not in knots:knots[j]=(np.zeros(2),[])
                value,where=knots[j]
                value+=weights[i]*w
                if i in spots:where.append((i,w))
        need=8*len(self.u)*(len(spots)+8)+sum(map(len,totals.values()))*512
        if need>self.budget["reconstruction"]:raise MemoryError("Reconstruction budget exceeded")
        self.stats["reconstruction_peak_bytes"]=max(self.stats["reconstruction_peak_bytes"],need)
        f=np.zeros((2,len(self.u)))
        for vertex,knots in sorted(totals.items()):
            oracle=_ArNOracle(self,vertex)
            curve=self.records[0,vertex]
            for j,(a,where) in sorted(knots.items()):
                td=curve.row(j)[self.keys.index("field_td")]
                ne=oracle.N*oracle.x
                solved=oracle.sw.direct(td,oracle.N,ne,ne if oracle.ei else 0.,True)
                if solved.status!="ok":raise ValueError(solved.status)
                row=np.asarray(solved.F)
                self.stats["reconstruction_solves"]+=1
                for l in range(2):f[l]+=a[l]*row
                for i,w in where:spotF[i]+=w*row
        diagnostics=[]
        for i in sorted(spots):
            point=self.last[i][:-2]
            used=self.active.evaluate(point,t[i],0,False)
            oracle=_ArNOracle(self,point)
            direct,_=oracle.solve(t[i])
            self.stats["reconstruction_solves"]+=1
            restored=oracle.integrate(spotF[i],0. if not (oracle.ei and oracle.x) else
                np.pi*(EV/(4*np.pi*EPS0))**2*math.log(math.hypot(1.,12*math.pi*EPS0*t[i]*
                math.sqrt(EPS0*t[i]/(EV*oracle.N*oracle.x))/EV))*oracle.x,used["field_td"])
            keys=("mobility_N","diffusion_N","Ar_ion","N2_ion","N2_diss","N_ion","Ar_meta","N2_A","N2_vibration_loss")
            if oracle.xs.rot is not None:keys+=("N2_rotation_loss","N2_loss","N2_superelastic_loss")
            diagnostics.append(dict(node=i,temperature=float(t[i]),point=point,
                    used={k:used[k] for k in keys},direct={k:direct[k] for k in keys},
                    reconstructed={k:restored[k] for k in keys}))
        def discrepancy(key):
            def scale(d,k,v):
                if k in ("N2_rotation_loss","N2_loss","N2_superelastic_loss"):
                    # Signed transfers can vanish at detailed balance.
                    return max(1.e-21,abs(v),abs(d[key][k]),
                               sum(abs(d["used"].get(name,0.)) for name in
                                   ("N2_rotation_loss","N2_vibration_loss","N2_superelastic_loss")))
                return max(abs(v),1.e-21)
            return max(abs(d[key][k]-v)/scale(d,k,v) for d in diagnostics for k,v in d["used"].items())
        self.diagnostics=diagnostics
        pdf=f*np.sqrt(self.u)
        raw["series"].update(energy_ev=self.u,eedf=pdf[0],eedf_density=pdf[1])
        if len(self.u)!=self.n:raw["series"]["energy_width_ev"]=self.widths
        target=np.array([np.sum(weights[:,i]*t) for i in range(2)])
        raw["stats"].update(Te_volume_average=float(target[0]),Te_electron_average=float(target[1]),
             moment_reconstruction_error=discrepancy("reconstructed"),moment_direct_error=discrepancy("direct"),
             reconstruction_normalization_error=float(np.max(abs(pdf@self.widths-1.))),
             reconstruction_temperature_error=float(np.max(abs((pdf*self.u)@self.widths/1.5/target-1.))))
        self.stats["seconds_reconstruction"]+=perf_counter()-start


def plasma_provider(model):
    from .vibration import heavy_table
    cache=PlasmaCache(model)
    # The legacy Rates constructor needs an interval for its reporting
    # guards. All actual coefficients come from the frozen native view.
    from .physics_db import mechanism
    table=dict(temperature=np.array([.05,25.]))|mechanism(model).compile()
    if cache.vib:table.update(heavy_table(cache.key,vv_heating=model.parameters.vv_heating,
        vv_rate_model=model.parameters.vv_rate_model,v4=model.parameters.vibration_vdf=="two_moment",
        pumping=model.parameters.vibration_pumping))
    return table,cache.u,cache

@dataclass(frozen=True)
class RateState:
    """Mole fractions follow the model's sorted target IDs. All units SI except Te (eV)."""
    x: tuple[float,...]
    Tg: float
    N: float
    omega_N: float
    Te: float
    ne_N: float=0.
    nz2_N: float=0.
    Tv: float=0.
    branch: int=0

    def point(self):
        values=(*self.x,self.Tg,self.N,self.omega_N,self.ne_N,self.nz2_N,self.Tv,self.Te)
        if (not all(math.isfinite(x) and x>=0 for x in values) or min(self.N,self.Tg,self.Te)<=0
            or abs(math.fsum(self.x)-1.)>1.e-13 or type(self.branch)!=int or self.branch<0):
            raise ValueError("Invalid physical state")
        # Ordered cumulative coordinates are the standard simplex. They
        # never generate a negative mole fraction, including at pure vertices.
        return tuple(math.fsum(self.x[:i]) for i in range(1,len(self.x)))+values[len(self.x):-1]


def _decode(q,te,branch):
    cuts=(0.,*q[:-6],1.)
    return RateState(tuple(b-a for a,b in zip(cuts,cuts[1:])),q[-6],q[-5],q[-4],te,*q[-3:],branch)


@dataclass(frozen=True)
class FrozenRateView:
    """A query cannot insert, evict, clamp, retry or amend counters."""
    native: object
    model_key: str
    branch: int
    generation: int
    keys: tuple
    vertices: tuple
    curves: tuple
    regions: tuple

    def covers(self,point):
        return any(len(box)==len(point) and all(a<=x<=b for (a,b),x in zip(box,point)) for box in self.regions)

    def _get(self,state,derivative):
        if state.branch!=self.branch:
            return dict(status="needs_refinement",reason="branch_conflict")
        if not self.covers(state.point()):
            return dict(status="needs_refinement",reason="outside prepared cells")
        try:
            r=self.native.evaluate(state.point(),state.Te,state.branch,derivative)
        except ValueError as e:
            if not str(e).startswith("needs_refinement"):raise
            return dict(status="needs_refinement",reason=str(e))
        ac=complex(r["mobility_ac_real_N"],r["mobility_ac_imag_N"])
        if derivative:
            value=self.native.evaluate(state.point(),state.Te,state.branch,False)
            zero=complex(value["mobility_ac_real_N"],value["mobility_ac_imag_N"])
            z=-EV/ME*ac/(zero*zero)
        else:
            z=EV/(ME*ac)
        r.update(ac_collision_N=z.real,ac_inertia=z.imag/state.omega_N if state.omega_N else float(not derivative))
        return dict(r,status="ok",branch_id=self.branch,closure_valid=True)

    def evaluate(self,state):
        return self._get(state,False)

    def derivative(self,state):
        return self._get(state,True)

    def weights(self,state):
        if state.branch!=self.branch:raise ValueError("needs_refinement: branch conflict")
        if not self.covers(state.point()):raise ValueError("needs_refinement: coordinate")
        return self.native.weights(state.point(),state.Te)


def _axis(values,step):
    # Zero has its own face. Do not use a log floor. Each nonzero knot
    # belongs to a nested dyadic grid in log space.
    axis=set()
    for x in values:
        if x==0:
            axis.add(0.)
        else:
            k=math.floor(math.log(x)/step)
            axis.update(math.exp(step*i) for i in (k,k+1))
    return sorted(axis)


def _summary(rec):
    r={k:rec[k] for k in ("field_td","ionization_N","attachment_N","attachment_energy_N",
                          "mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N",
                          "momentum_N","ei","ei_momentum_N","ac_collision_N","ac_inertia")}
    r.update({"k/"+k:v for k,v in rec["rates"].items()})
    r.update({"loss/"+k:v for k,v in rec["costs"].items()})
    return r


class AdaptiveMomentCache(_Store):
    """Prepare local, immutable energy curves on a specified temporal branch.
    The continuation interval and channel catalogue are part of model identity.
    """
    def __init__(self,targets,fields,*,bins=1200,max_ev=120.,coulomb="off",reversible=False,
                 mechanism_hash="",budget=None,level=0,blocks=None,source_hash=None,masses=None,vibration=False,recoil=False):
        from .collision_data import builtin
        self.targets=tuple(sorted(targets))
        if not self.targets or len(set(self.targets))!=len(self.targets):raise ValueError("Invalid target catalogue")
        self.fields=tuple(map(float,fields))
        if (len(self.fields)<3 or min(self.fields)<=0 or not all(math.isfinite(t) for t in self.fields)
                or not all(x<y for x,y in zip(self.fields,self.fields[1:]))):
            raise ValueError("Ordered positive continuation grid required")
        self.n=bins
        self.max_ev=max_ev
        self.coulomb=coulomb
        self.reversible=reversible
        self.level=level
        self.mass=masses
        self.vibration=vibration
        self.recoil=recoil
        if vibration and ("N2" not in targets or blocks is not None):
            raise ValueError("Vibrational closure requires the built-in N2 ladder")
        if blocks is not None and not source_hash:raise ValueError("Specify the collision source SHA-256")
        self.blocks=builtin(self.targets) if blocks is None else tuple(blocks)
        # Channel IDs follow the stable source mapping, not encounter order.
        dummy=RateState((1.,)+(0.,)*(len(targets)-1),300.,1.e21,0.,1.,Tv=300. if vibration else 0.)
        def catalogue(gas):
            return [k for k in gas.channels if not k.startswith(("N2/vibration/","N2/superelastic/"))]
        self.catalogue=catalogue
        channels=catalogue(self._gas(dummy))
        if vibration:channels.extend(("N2/vibration","N2/superelastic"))
        if not mechanism_hash:mechanism_hash=_digest([(b.target,b.index,b.process,b.multiplicity,b.products) for b in self.blocks])
        keys=("field_td","mean_energy","branch_id","closure_valid","row_error","ionization_N","attachment_N","attachment_energy_N","mobility_N","diffusion_N",
              "mobility_ac_real_N","mobility_ac_imag_N","momentum_N","ei","ei_momentum_N",
              "ac_collision_N","ac_inertia",*("k/"+k for k in channels),*("loss/"+k for k in channels))
        if recoil:keys+=("recoil_energy_N",)
        self.channels=channels
        model_key=_identity(chemistry.BUILTIN,keys,mechanism_hash,[bins,max_ev],
                           [self.targets,coulomb,reversible,self.fields,level,source_hash,masses,vibration,recoil])
        super().__init__(model_key,keys,_scratch(bins,len(channels)+(100 if vibration else 0),reversible or vibration),budget)

    def _gas(self,state):
        if len(state.x)!=len(self.targets):raise ValueError("Composition dimension mismatch")
        if bool(state.Tv)!=self.vibration:raise ValueError("Tv must agree with the selected vibrational model")
        return CollisionSet(dict(zip(self.targets,state.x)),temperature=state.Tg,bins=self.n,max_ev=self.max_ev,
                    frequency=state.omega_N*state.N/(2*math.pi),density=state.N,reversible=self.reversible,
                    blocks=self.blocks,include_zero=True,masses=self.mass,vibration_temperature=state.Tv or None,
                    target_policies=getattr(self,"target_policies",None),
                    thermal_rotation=getattr(self,"thermal_rotation",()))

    def state_key(self,state):
        state.point()
        return (self.model_key,tuple(state.x),state.Tg,state.N,state.omega_N,state.ne_N,state.nz2_N,
                state.Tv,state.Te,state.branch)

    def _options(self,state):
        if self.coulomb=="off" and (state.ne_N or state.nz2_N):raise ValueError("Conflicting Coulomb inputs")
        if not state.ne_N and state.nz2_N:raise ValueError("Ion scattering requires electron screening")
        mode=self.coulomb if state.ne_N else "off"
        return dict(coulomb=mode,electron_density=state.N*state.ne_N,
                    ion_z2_density=state.N*state.nz2_N if mode=="ee_ei" else None)

    def _record(self,gas,td,opts,retain=False,*,sample=None):
        if sample is not None:
            a=dict(status=sample.status,field_td=float(td),**sample.stats)
            if sample.rates:
                a["rates"]=dict(zip(gas.channels,sample.rates))
                a["costs"]=dict(zip(gas.channels,sample.costs))
            if self.recoil or retain:a["F"]=np.asarray(sample.F)
        else:a=gas.direct(td,**opts,retain=retain or self.recoil or opts["coulomb"]=="ee_ei")
        if a["status"]!="ok" or not a["closure_valid"]:raise ValueError(a["status"])
        if a["ei"]:
            f=a["F"]
            a["ei_momentum_N"]=2./3.*GAMMA*a["ei"]*max(0.,1.5*f[0]-.5*f[1])
        else:a["ei_momentum_N"]=0.
        if self.vibration:
            for values in (a["rates"],a["costs"]):
                for name in ("N2/vibration","N2/superelastic"):
                    values[name]=math.fsum(values.pop(k) for k in list(values) if k.startswith(name+"/"))
        record=_summary(_transport(a,gas.omega_N))
        if self.recoil:
            f=a["F"]
            u=gas.u[1:]-.5*gas.du
            # Two-term elastic recoil and neutral thermal diffusion at faces.
            weight=u*u*(gas.recoil[1:]+gas.recoil[:-1])
            record["recoil_energy_N"]=float(GAMMA*gas.du*np.sum(weight*(
                .5*(f[1:]+f[:-1])+(KB*gas.temperature/EV)*np.diff(f)/gas.du)))
        if not retain:a.pop("F",None)
        return record,a

    def direct(self,state,*,retain=False,monitor=False):
        """Independent reference at the unquantized state, no cache read/write."""
        return self._direct(state,retain,self.stats if monitor else None)

    def _direct(self,state,retain,counters):
        self.state_key(state)
        gas=self._gas(state)
        opts=self._options(state)
        from .collision_data import BranchMap
        def sample(td):
            if counters is not None:counters["direct_solves"]+=1
            return gas.direct(td,channels=False,**opts)
        r=BranchMap(sample,self.fields).roots(state.Te,state.branch)
        if len(r["candidates"])!=1:raise ValueError(r["status"])
        if counters is not None:counters["direct_solves"]+=1
        row,raw=self._record(gas,r["candidates"][0]["field_td"],opts,retain)
        row.update(mean_energy=1.5*raw["temperature"],net_N=row["ionization_N"]-row["attachment_N"],
                   closure_valid=True,branch_id=state.branch,status="ok")
        if retain:row["F"]=raw["F"]
        return row

    def build(self,key,lo,hi,current):
        branch,point=key
        state=_decode(point,lo,branch)
        gas=self._gas(state)
        opts=self._options(state)
        if self.catalogue(gas)!=self.channels[:len(self.catalogue(gas))]:raise ValueError("Collision channel layout changed")
        calls=0
        from .collision_data import BranchMap
        def forward(td):
            nonlocal calls
            calls+=1
            return gas.direct(td,channels=False,**opts)
        curve=BranchMap(forward,self.fields)
        if branch>=len(curve.arcs):
            raise ValueError("closure_invalid" if curve.invalid else "branch_conflict")
        arc=sorted((t,math.exp(z)) for z,t in curve.arcs[branch])
        if lo<arc[0][0] or hi>arc[-1][0]:raise ValueError("unreachable_energy on requested branch")
        i=max(0,np.searchsorted([t for t,_ in arc],lo)-1)
        j=np.searchsorted([t for t,_ in arc],hi)
        rows={} if current is None else {t:dict(zip(self.keys,current.row(k))) for k,t in enumerate(current.knots)}
        def solve(td):
            nonlocal calls
            r,raw=self._record(gas,td,opts)
            calls+=1
            t=raw["temperature"]
            r.update(mean_energy=1.5*t,branch_id=branch,closure_valid=1.,row_error=raw["row_error"])
            rows[t]=r
            return t
        for t,td in arc[i:j+1]:
            if t not in rows:solve(td)
        # Bisect in log field on this arc, using actual (not prescribed)
        # temperatures. Only refine segments intersecting the requested halo.
        def refine(a,b,depth):
            if math.log(b/a)<.00008:return
            if depth>=16:raise ValueError("needs_refinement: unresolved temperature curvature")
            x,y=rows[a],rows[b]
            mid=solve(math.sqrt(x["field_td"]*y["field_td"]))
            if not a<mid<b:raise ValueError("branch_conflict: non-monotone energy segment")
            w=math.log(mid/a)/math.log(b/a)
            def interp(k):
                l,h=x[k],y[k]
                return math.exp((1-w)*math.log(l)+w*math.log(h)) if l>0 and h>0 else (1-w)*l+w*h
            z=rows[mid]
            growth={k:interp(k) for k in ("ionization_N","attachment_N")}
            err=growth_error(growth,z)
            for k,v in z.items():
                if k.startswith(("loss/","k/")) or k in ("mobility_N","diffusion_N"):
                    err=max(err,abs(interp(k)-v)/max(abs(v),1.e-21))
            # Even with excellent value accuracy, near an extremum two
            # adjacent secants can give quite different temperature slopes.
            scale=max(sum(v for k,v in z.items() if k.startswith("k/"))*.005,1.e-21)
            slope_error=0.
            for k,v in z.items():
                if ((k.startswith("k/") and v>=scale) or
                    (k in ("attachment_N","ionization_N","diffusion_N","mobility_N") and v>1.e-21)):
                    if min(x[k],v,y[k])>0:
                        left=math.log(v/x[k])/math.log(mid/a)
                        right=math.log(y[k]/v)/math.log(b/mid)
                        slope_error=max(slope_error,abs(right-left)/max(abs(right+left)*.5,.01))
            if err>2.e-4 or math.log(b/a)>.012 or slope_error>.03:
                if mid>lo:refine(a,mid,depth+1)
                if mid<hi:refine(mid,b,depth+1)
        knots=sorted(rows)
        for a,b in zip(knots,knots[1:]):
            if b>lo and a<hi:refine(a,b,0)
        signs=tuple(1 if a[-1][1]>a[0][1] else -1 for a in curve.arcs)
        topology=(signs,len(curve.folds),arc[0][0],arc[-1][0])
        return _curve(rows,self.keys),calls,topology

    @staticmethod
    def check_branches(signatures,lo,hi):
        if not signatures or len({s[:2] for s in signatures})!=1 or any(
                not (a<=lo and hi<=b) for _,_,a,b in signatures):
            raise ValueError("branch_conflict: incompatible folds or reachable temperatures")

    def prepare(self,states,*,halo=.012,level=None,front=(),fixed_coordinates=False):
        unique={self.state_key(s):s for s in states}
        if len(unique)*1024>self.budget["temporary"]:raise MemoryError("Moment request budget exceeded")
        states=[unique[k] for k in sorted(unique)]
        if not states or not .002<=halo<1:raise ValueError("Expected states and a finite Newton halo")
        branch=states[0].branch
        if any(x.branch!=branch for x in states):
            self.stats["branch_conflicts"]+=1
            raise ValueError("branch_conflict: separate views required")
        level=self.level if level is None else level
        if not 0<=level<=10:raise ValueError("Invalid refinement depth")
        n=128<<level
        step=.015625/(1<<level)
        points=[s.point() for s in states]
        # All cumulative mole fractions use exactly the same subdivision.
        cuts={0.,1.}
        for row,state in zip(points,states):
            # Grade the simplex near trace species. A positive trace must
            # not share a wide segment with a vanishing reaction partner.
            trace=min(x for x in state.x if x>0)
            depth=max(0,min(51,3-math.floor(math.log2(trace))))
            count=max(n,1<<depth)
            for x in row[:-6]:
                a=math.floor(count*x)
                cuts.update([a/count,min(count,a+1)/count])
        axes=[sorted(cuts)]*(len(self.targets)-1)
        for values in zip(*(q[-6:] for q in points)):
            axes.append(_axis(values,step))
        if fixed_coordinates:
            if any(q!=points[0] for q in points):raise ValueError("Fixed coordinates require a uniform reservoir")
            axes=[[x] for x in points[0]]
        requests=[(*q,s.Te*(1-halo),s.Te*(1+halo)) for s,q in zip(states,points)]
        bounds=_limits(axes,requests)
        native=self._publish(axes,bounds,branch)
        vertices=tuple(sorted(bounds))
        # Disjoint cells may share the same snapshot. Never bridge an
        # unsampled gap by connecting the last and first available vertices.
        from bisect import bisect_left
        def span(axis,x):
            j=bisect_left(axis,x)
            return (x,x) if axis[j]==x else (axis[j-1],axis[j])
        boxes=tuple(tuple(span(axis,x) for axis,x in zip(axes,q)) for q in points)
        view=FrozenRateView(native,self.model_key,branch,self.generation,self.keys,vertices,
                            tuple(self.records[branch,v] for v in vertices),boxes)
        # A disjoint interior witness checks non-temperature curvature. Do
        # not inspect the requested state's direct answer or store it as a knot.
        from dataclasses import replace
        regions={}
        front=set(front)
        knots={key:c.knots for key,c in zip(vertices,view.curves)}
        for s in states:
            support=[]
            for key,_,_ in native.weights(s.point(),s.Te):
                vertex=tuple(key)
                if not support or vertex!=support[-1]:support.append(vertex)
            try:self.check_branches([self.topology[branch,x] for x in support],s.Te*(1-halo),s.Te*(1+halo))
            except ValueError:
                self.stats["branch_conflicts"]+=1
                raise
            segment=tuple((q,bisect_left(knots[q],s.Te)) for q in support)
            identifier=(self.model_key,branch,level,segment,self.surface_generation)
            approx=native.evaluate(s.point(),s.Te,branch,False)
            ratio=approx["net_N"]/(approx["ionization_N"]+approx["attachment_N"]+1.e-21)
            tags=["cell"]
            if abs(ratio)<.05:tags.append("crossover")
            if any(0<x<1.e-4 for x in s.x):tags.append("trace")
            if self.state_key(s) in front:tags.append("front")
            for tag in tags:
                rank=abs(ratio) if tag=="crossover" else min(x for x in s.x if x>0) if tag=="trace" else -s.Te if tag=="front" else s.Te
                ident=identifier+(tag,)
                if ident not in regions or rank<regions[ident][0]:regions[ident]=(rank,s)
        self.stats["witness_regions"]=len(regions)
        pending=[(key,replace(s,Te=s.Te*(1+.375*halo))) for key,(_,s) in regions.items()
                 if key not in self.witness]
        def check(item):
            identifier,probe=item
            counts={"direct_solves":0}
            try:
                ref=self._direct(probe,False,counts)
            except Exception as exc:
                return False,exc
            return True,(identifier,probe,ref,counts["direct_solves"])
        workers=min(self.workers,len(pending))
        start=perf_counter()
        if workers>1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                checked=list(pool.map(check,pending))
        else:checked=list(map(check,pending))
        self.stats["seconds_direct"]+=perf_counter()-start
        # An earlier refinement invalidates all later speculative probes.
        for ok,result in checked:
            if not ok:raise result
            identifier,probe,ref,calls=result
            approx=view.evaluate(probe)
            self.stats["direct_solves"]+=calls
            self.stats["witness_checks"]=self.stats.get("witness_checks",0)+1
            worst=max(growth_error(approx,ref),
                      *(abs(approx[k]-v)/max(abs(v),1.e-21) for k,v in ref.items()
                        if k.startswith(("k/","loss/")) or k in ("mobility_N","diffusion_N")))
            if worst>.005:
                self.stats["rejected_steps"]+=1
                if level>=7:raise ValueError("needs_refinement: exhausted simplex depth")
                del view,native
                return self.prepare(states,halo=halo,level=level+1,front=front,fixed_coordinates=fixed_coordinates)
            if len(self.witness)>=self.budget["index"]//4096:self.witness.clear()
            self.witness.add(identifier)
        self.snapshots[self.generation]=view
        return view

    def evaluate_many(self,view,states,*,derivative=False):
        """Observer outside Newton. A failed batch never changes the view."""
        if self.model_key!=view.model_key:raise ValueError("Mismatched model key")
        start=perf_counter()
        result=[(view.derivative if derivative else view.evaluate)(s) for s in states]
        self.stats["seconds_lookup"]+=perf_counter()-start
        self.stats["interpolation_hits"]+=sum(r["status"]=="ok" for r in result)
        self.stats["branch_conflicts"]+=sum(r.get("reason")=="branch_conflict" for r in result)
        self.stats["rejected_steps"]+=int(any(r["status"]!="ok" for r in result))
        return result

    def reconstruct(self,view,state):
        if view.model_key!=self.model_key:raise ValueError("Mismatched model key")
        start=perf_counter()
        need=8*self.n*6
        if need>self.budget["reconstruction"]:raise MemoryError("Reconstruction budget exceeded")
        self.stats["reconstruction_peak_bytes"]=max(self.stats["reconstruction_peak_bytes"],need)
        f=np.zeros(self.n)
        for q,j,w in view.weights(state):
            t=view.curves[view.vertices.index(tuple(q))].knots[j]
            v=_decode(q,t,state.branch)
            gas=self._gas(v)
            td=view.curves[view.vertices.index(tuple(q))].row(j)[0]
            a=gas.direct(td,**self._options(v),retain=True,channels=False)
            if a["status"]!="ok":raise ValueError(a["status"])
            f+=w*a["F"]
            self.stats["reconstruction_solves"]+=1
        self.stats["seconds_reconstruction"]+=perf_counter()-start
        return f
