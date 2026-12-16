"""Diagnostics for cold critical-density surfaces, in SI units.

The transport and electromagnetic solutions are not modified. Thin-layer
linear estimates use Ganachev (2004), equations 4--8, with v_th defined
here as the most probable Maxwell speed. Density is the effective Drude
density, including electron inertia corrections.
"""
from __future__ import annotations
import numpy as np
from .chemistry import ME, EV, EPS0


def segments(x,tri,scalar):
    """Zero contours of P1 data. Treat zero as on the dense side."""
    y=scalar[tri]
    cand=(y.min(axis=1)<0.)&(y.max(axis=1)>=0.)
    indices=np.flatnonzero(cand)
    cells=tri[indices]
    z=y[indices]
    v=x[cells]
    j,k=np.where((z<0.)!=(np.roll(z,-1,axis=1)<0.))
    l=(k+1)%3
    w=z[j,k]/(z[j,k]-z[j,l])
    bary=np.zeros((len(j),3))
    bary[np.arange(len(j)),k]=1.-w
    bary[np.arange(len(j)),l]=w
    ends=bary.reshape(-1,2,3)
    xy=ends@v
    length=np.linalg.norm(xy[:,0]-xy[:,1],axis=1)
    use=(length>1.e-13)&(xy[:,:,0].sum(axis=1)>0.)
    # A whole edge at the threshold can be touched from both sides.
    # Keep one copy in that case. A cell exactly flat is unresolvable.
    double=np.flatnonzero(use&(np.sum(z==0.,axis=1)==2))
    if len(double):
        pairs=cells[double][z[double]==0.].reshape(-1,2)
        _,first=np.unique(np.sort(pairs,axis=1),axis=0,return_index=True)
        use[double]=False
        use[double[first]]=True
    indices=indices[use]
    mid=ends[use].mean(axis=1)
    return indices,mid,xy[use],length[use]


def gradients(points):
    a,b,c=points.transpose(1,0,2)
    u=b-a;v=c-a
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    diff=np.roll(points,-1,axis=1)-np.roll(points,1,axis=1)
    return np.stack((diff[:,:,1],-diff[:,:,0]),axis=2)/det[:,None,None]


def curl_normal(mesh,tri,bary,grad,normal,radial):
    """Weights mapping nodal H_phi to n dot curl(H) at the midpoint."""
    rr=mesh.points[tri,0]
    radius=(rr*bary).sum(axis=1)
    if radial:
        den=rr[:,:,None]+rr[:,None,:]
        C=np.divide(2.*rr[:,:,None]*rr[:,None,:],den,out=np.zeros_like(den),where=den>0.)
    else:C=rr[:,:,None]*(rr[:,None,:]>0.)
    value=(C@bary[:,:,None])
    derivative=(value*grad+bary[:,:,None]*(C@grad))/radius[:,None,None]
    return derivative[:,:,0]*normal[:,1,None]-derivative[:,:,1]*normal[:,0,None]


def diagnose(r):
    from .spectra import drude
    p=r.model.parameters
    if p.mode not in ("microwave","swp"):
        raise ValueError("A cold resonance diagnostic requires a microwave or SWP field")
    mesh=r.mesh
    material=r.model.materials[0]
    if "Hphi_inner_re" not in r.nodes:return {},{}
    gas=mesh.kernel.gas_nodes
    omega=2.*np.pi*p.microwave_frequency
    nc=EPS0*material.epsilon_r*ME*(omega/EV)**2
    plasma=drude(r)
    if not plasma:return {},{"resonance_segments":0.}
    def global_field(values):
        out=np.zeros(len(mesh.points));out[gas]=values
        return out
    density=global_field(plasma["ne"])/nc-1.
    elems=np.flatnonzero(mesh.material==0)
    idx,bary,ends,length=segments(mesh.points,mesh.triangles[elems],density)
    if not len(idx):return {},{"resonance_segments":0.}
    idx=elems[idx]
    triangles=mesh.triangles[idx]
    pt=mesh.points[triangles]
    grad=gradients(pt)
    norm=np.einsum("ij,ijk->ik",density[triangles],grad)
    inv_L=np.linalg.norm(norm,axis=1)
    normal=norm/inv_L[:,None]
    center=ends.mean(axis=1)
    area=2*np.pi*center[:,0]*length
    def at_nodes(field):
        return np.einsum("ij,ij->i",field[triangles],bary)
    nu=at_nodes(global_field(plasma["nu"]))
    if "Te" in r.nodes:temp=at_nodes(r.nodes["Te"])
    elif "physical_Te" in plasma:temp=at_nodes(global_field(plasma["physical_Te"]))
    elif "Te" in plasma:temp=at_nodes(global_field(plasma["Te"]))
    else:temp=np.full(len(area),p.te_initial)
    v=np.sqrt(2.*EV*temp/ME)
    # Local scale L = n_crit / |grad n|, in the increasing-density direction.
    nu_conv=omega*(v*inv_L/omega)**(2./3.)
    width=nu/(omega*inv_L)
    effective=np.maximum(nu,nu_conv)
    delta=effective/(omega*inv_L)
    h=np.ptp(np.einsum("ijk,ik->ij",pt,normal),axis=1)
    weights=curl_normal(mesh,triangles,bary,grad,normal,bool(r.model.native()["radial_basis"]))
    def field(which):
        def component(key):
            return np.sum(r.nodes["Hphi_"+which+"_"+key][triangles]*weights,axis=1)
        return component("re")+1j*component("im")
    ratio=p.inner_power_fraction
    x=np.sqrt(ratio)*field("inner")
    y=np.sqrt(1.-ratio)*field("outer")*np.exp(1j*np.deg2rad(p.phase_deg))
    norm2=abs(x+y)**2 if p.coherent else abs(x)**2+abs(y)**2
    current=np.sqrt(.5*r.stats["incident"]*norm2)
    e0=current/(EPS0*material.epsilon_r*effective)
    transit=delta/v
    kick=2.*np.pi*EV/ME*e0*transit*np.exp(-omega*transit)/v
    column=dict(r1=ends[:,0,0],z1=ends[:,0,1],r2=ends[:,1,0],z2=ends[:,1,1],
        r=center[:,0],z=center[:,1],nr=normal[:,0],nz=normal[:,1],area=area,cell=idx.astype(float),
        ne_critical=np.full(len(area),nc),Te=temp,nu=nu,nu_conv=nu_conv,
        density_scale=1./inv_L,collision_width=width,width=delta,h=h,normal_current_rms=current,
        cold_field_rms=e0,transit_speed=v,transit_ratio=transit*omega,kick_fraction=kick)
    total=float(area.sum())
    def share(mask):return float(area[mask].sum()/total)
    def average(x):return float(area@x/total)
    report=dict(resonance_segments=float(len(area)),resonance_area=total,resonance_density=nc,
        resonance_convective_fraction=share(nu_conv>nu),resonance_width=average(delta),
        resonance_collision_width=average(width),resonance_min_width=float(np.min(delta)),
        resonance_unresolved_fraction=share(h>delta/3.),resonance_wide_fraction=share(effective>.25*omega),
        resonance_kick_fraction=share(kick>.2),resonance_peak_kick=float(np.max(kick)))
    return {"resonance_"+k:v for k,v in column.items()},report


def attach(result):
    lines,report=diagnose(result)
    result.series.update(lines)
    result.stats.update(report)
    if not lines:return
    result.metadata["resonance_mesh"]="transport" if "wave_marks" in result.series else "electromagnetic"
    if report["resonance_unresolved_fraction"]>.01:result.warnings.append("resonance_thin")
    if report["resonance_kick_fraction"]>.01:result.warnings.append("transit_kick")
