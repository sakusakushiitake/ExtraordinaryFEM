"""Planar 1D3V RF particle-in-cell verification cases."""
from functools import lru_cache
import numpy as np

from . import _core
from .mesh import Mesh,checked
from .kinetics import collision_table

def phelps_ar(energy):
    """Phelps & Petrović (1999), Appendix B, fits B5–B7. Returns SI m²."""
    u=np.asarray(energy,float)
    a=6/(1+u/.1+(u/.6)**2)**3.3
    b=1.1*u**1.4/(1+(u/15)**1.2)/np.sqrt(1+(u/5.5)**2.5+(u/60)**4.1)
    elastic=np.abs(a-b)+.05/(1+u/10)**2+.01*u**3/(1+(u/12)**6)
    x=np.maximum(0,u-11.5);y=np.maximum(0,u-15.8)
    excitation=.034*x**1.1*(1+(u/15)**2.8)/(1+(u/23)**5.5)+.023*x/(1+u/80)**1.9
    ion=970*y/(70+u)**2+.06*y*y*np.exp(-u/9)
    return np.array([elastic,excitation,ion])*1.e-20

@lru_cache(maxsize=2)
def becker_table(bins=20000,maximum=200.):
    """Electron loss thresholds from Table 4 of Becker et al. (2017)."""
    step=maximum/bins
    xs=phelps_ar((np.arange(bins)+.5)*step)
    return _core.ElectronTable(step,[0,0,0],[0,1,6],[0.,11.55,15.76],xs)

def slab(model,z=None):
    """A radial extrusion for visualization. No radial degrees of freedom."""
    g=model.geometry
    r=g.wafer_radius
    if z is None:z=np.linspace(0,g.gap,model.parameters.pic_cells+1)
    n=len(z)
    if 2*n>model.mesh.max_nodes:
        raise ValueError(f"Mesh node budget exceeded: slab requires {2*n} output nodes, above max_nodes={model.mesh.max_nodes}")
    points=np.column_stack([np.repeat([0.,r],n),np.tile(z,2)])
    a=np.arange(n-1,dtype=np.int32);b=a+n
    tri=np.vstack([np.column_stack([a,b,b+1]),np.column_stack([a,b+1,a+1])])
    side=np.vstack([np.column_stack([a,a+1,np.ones_like(a)]),
                    np.column_stack([b,b+1,np.full_like(b,9)]),
                    np.array([[0,n,2],[n-1,2*n-1,3]],np.int32)])
    return checked(Mesh(points,tri,np.zeros(len(tri),np.int32),side))

def solve(model,state,progress):
    p=model.parameters
    cfg=model.native()
    fit=p.pic_cross_sections=="becker"
    cfg["pic_phelps"]=float(fit)
    cfg["pic_ion_1994"]=float(p.pic_ion_fit=="phelps_1994")
    table=(becker_table(p.electron_energy_bins,p.electron_max_ev) if fit else
        collision_table(model.chemistry,p.gas_temperature,p.electron_energy_bins,p.electron_max_ev))
    raw=_core.pic(cfg,state,table,progress)
    s=raw["series"]
    for key,name in (("ne","pic_ne"),("Te","pic_Te"),("Ar_plus","pic_ni"),
                     ("potential","pic_potential"),("Ez","pic_field"),("ionization","pic_ionization")):
        if name in s:raw["nodes"][key]=np.tile(s[name],2)
    if "ne" not in raw["nodes"]:raw["nodes"]["ne"]=np.zeros(2*(p.pic_cells+1))
    raw["warnings"].append("pic_planar")
    return raw


def transfer(model,checkpoint):
    """Seed a *new* calculation from a phase-zero particle checkpoint.

    The gap, physical inputs, and weight convention are held fixed. Clone
    each marker an integer number of times and divide its weight by the same
    factor. Use independent collision draws and a fresh burn-in interval.
    Exact restart at the same resolution uses Project.solve(resume=True).
    """
    from .config import Model
    from .chemistry import EV,EPS0,ME
    p=model.parameters
    with np.load(checkpoint,allow_pickle=False) as saved:
        previous=Model.model_validate_json(saved["model"].item())
        if "pic_ion_fit" not in previous.parameters.model_fields_set:
            raise ValueError("PIC seed predates the revised collision model")
        old=previous.parameters
        a=previous.model_dump()
        b=model.model_dump()
        for data in (a,b):
            for key in ("pic_particles","pic_phases","pic_average","pic_steps","pic_cells","pic_ion_stride",
                        "pic_limit","pic_cycles","random_seed"):
                data["parameters"].pop(key)
            data.pop("name")
            data.pop("mesh")
        if a!=b or p.mode!="pic":raise ValueError("PIC transfer requires identical physical inputs")
        if p.pic_cycles<=p.pic_average:raise ValueError("Allow relaxation after transferring PIC markers")
        multiple,rest=divmod(p.pic_particles,old.pic_particles)
        if rest or multiple<1:raise ValueError("Use an integer multiple of the initial PIC marker count")
        ions=np.array(saved["pic_ions"],float).reshape(-1,4)
        electrons=np.array(saved["pic_electrons"],float).reshape(-1,4)
        cycle,charge,*_=saved["pic_cycle"]
    if max(len(ions),len(electrons))*multiple>p.pic_limit:raise ValueError("Increase pic_limit")
    # Reconstruct the old phase-zero field at the old marker locations.
    # This is the same CIC flux sum as in PIC::poisson.
    cells=old.pic_cells
    def deposit(a):
        if not np.isfinite(a).all() or (a[:,0]<0).any() or (a[:,0]>=cells).any():
            raise ValueError("Invalid initial particle coordinates")
        k=a[:,0].astype(int)
        f=a[:,0]-k
        return np.bincount(k,1-f,minlength=cells+1)+np.bincount(k+1,f,minlength=cells+1)
    diff=deposit(ions)-deposit(electrons)
    gap=model.geometry.gap
    q=EV*old.ne_initial*gap/old.pic_particles
    induced=diff@np.arange(cells,-1,-1)*q/cells
    cap=old.blocking_capacitance/(np.pi*model.geometry.wafer_radius**2) if old.pic_blocking else 0.
    voltage=(cap*old.voltage+charge+induced)/(cap+EPS0/gap) if cap else old.voltage
    sigma=EPS0*voltage/gap-induced
    field=(sigma+q*(np.cumsum(diff)-.5*diff))/EPS0
    field[0]=sigma/EPS0
    field[-1]=(sigma+q*diff.sum())/EPS0
    interval=.5*(1./old.pic_steps-1./p.pic_steps)/p.bias_frequency
    # Electron velocities are staggered by half a timestep. For subcycled
    # ions the stored velocity spans a block of field averages and its
    # phase shift is left for the relaxation interval.
    electrons[:,3]-=EV/ME*interval*np.interp(electrons[:,0],np.arange(cells+1),field)
    def resample(a):
        a[:,0]*=p.pic_cells/cells
        return np.tile(a.ravel(),multiple)
    return dict(pic_ions=resample(ions),pic_electrons=resample(electrons),
                pic_cycle=np.array([0.,charge,0.,p.random_seed]))
