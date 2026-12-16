"""Check the longitudinal response against a standing cosine expansion.

The reference is evaluated twice, with the rational compressibility and
with the Maxwellian dielectric. Collision damping is in the bulk momentum
balance only. The latter comparison isolates the moment approximation.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.constants import e,m_e,mu_0,epsilon_0
from .fields import rectangle,VACUUM
from .pole_table import FITS,poles,inverse_gamma

FITTED={int(n):poles(x) for n,x in json.loads(FITS.read_text()).items()}


def modal(k,n):
    t,b,d=FITTED[n]
    z=b/(1.-t*k[:,None]**2)
    return 1.-z@b,k**2*abs(z@d)**2


def transfer(n):
    k=np.geomspace(.005,200.,20001)
    exact=inverse_gamma(k)
    model,diss=modal(k,n)
    err=abs(model/exact-1.)
    return dict(poles=n,loss_min=float(np.min(diss)),passivity_error=float(np.max(abs(model.imag+diss))),
        relative_k_005_1p5=float(np.max(err[k<=1.5])),relative_k_005_200=float(np.max(err)),
        high_k_example=float(err[-1]),worst_k=float(k[np.argmax(err)]))


def column(n=6,m=24,hz=915.e6,ratio=.6,nu_ratio=.08,te=3.,length=.0012,radius=.0008,schur=True):
    w=2*np.pi*hz
    D=ratio*w*w*m_e/te/e
    density=ratio*w*w*m_e*epsilon_0/e**2
    mesh=rectangle(np.linspace(0.,radius,m+1),np.linspace(0.,length,m*2+1))
    r,z=mesh.points.T
    ht=r/radius
    index=np.where(r==radius)[0]
    gas=dict(ne=np.full(len(r),density),nu=np.full(len(r),nu_ratio*w),Te=np.full(len(r),te))
    p=dict(frequency=hz,wave_pressure=3.,pressure_poles=n,radial_basis=1.,pressure_schur=float(schur))
    out=mesh.kernel.driven_tm(p,[VACUUM],gas,-1j*w*mu_0*ht,index,ht[index])
    obs=out["nodes"]
    x=obs["chi_re"]+1j*obs["chi_im"]
    xi=obs["density_potential_re"]+1j*obs["density_potential_im"]
    h=obs["Hphi_re"]+1j*obs["Hphi_im"]
    V=np.array(mesh.kernel.volumes)
    def error(u,v):return float(np.sqrt((V@np.abs(u-v)**2)/(V@np.abs(v)**2)))
    # Weak derivative data at both ends drive odd cosine modes. Subtract
    # the linear function carrying that derivative to accelerate the sum.
    vz2=te*e/m_e
    B=2j/(radius*w*epsilon_0)
    q=np.arange(1,4002,2)*np.pi/length
    k=q*np.sqrt(vz2)/w
    linear=B*(z-length*.5)
    zz,idx=np.unique(z,return_inverse=True)
    modes=np.cos(np.outer(zz,q))
    def reference(f):
        modes0=-4.*B/(length*q*q)
        c=modes0/(1.-(1.-ratio-1j*nu_ratio)*f/(k*k))
        chi=linear+(modes@(c-modes0))[idx]
        prop=linear+(modes@(f*c-modes0))[idx]
        mix=-.25*w*epsilon_0*D*np.pi*radius**2*length*(f.imag@(abs(c)**2))
        return chi,prop,mix
    local=reference(modal(k,n)[0])
    exact=reference(inverse_gamma(k))
    # Density response and pressure are available as nodal fields. For
    # the integral of phase mixing also test the imaginary weak product.
    pt=mesh.points[mesh.triangles]
    a,b,c=(pt[:,i,:] for i in range(3))
    area=.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
    # Four-point degree-three rule for r*conj(chi)*xi.
    mix=0.
    for bary,weight in [([1/3]*3,-27./48)]+[(np.roll([.2,.2,.6],i),25./48) for i in range(3)]:
        coef=2*np.pi*area*(pt[:,:,0]@bary)
        xx=x[mesh.triangles]@bary
        yy=xi[mesh.triangles]@bary
        mix-=.5*w*epsilon_0*D*weight*float(coef@np.imag(np.conj(xx)*yy))
    return dict(poles=n,schur=schur,iterations=out["stats"].get("pressure_iterations"),frequency_hz=hz,density_ratio=ratio,nu_over_omega=nu_ratio,
        radius_m=radius,length_m=length,Te_eV=te,radial_cells=m,nodes=len(r),
        linear_residual=out["stats"]["linear_residual"],magnetic_error=error(h,ht),
        pressure_discretization=error(x,local[0]),density_discretization=error(xi,local[1]),
        pressure_maxwellian=error(x,exact[0]),density_maxwellian=error(xi,exact[1]),
        weak_mixing_W=mix,modal_mixing_W=local[2],maxwellian_mixing_W=exact[2],
        mixing_discretization=abs(mix/local[2]-1.),mixing_maxwellian=abs(mix/exact[2]-1.))


def run():
    result=dict(assumptions="Exp(+i omega t), collisionless Maxwellian compressibility and Drude momentum friction. Column reference is a linear manufactured field, not a measured heating power.",
                transfer=[transfer(n) for n in FITTED],columns=[])
    for f in [915.e6,2.e9,2.45e9]:
        for n in FITTED:
            for m in ((8,16,32,64,96,128) if n==10 else (8,16,32,64)):
                item=column(n,m,f)
                print(f,n,m,*(round(item[k],7) for k in ["pressure_discretization","pressure_maxwellian","mixing_discretization"]),flush=True)
                result["columns"].append(item)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":run()
