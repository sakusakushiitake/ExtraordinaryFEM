"""Longitudinal pressure response with a current-blocking gas boundary.

Force H_phi=A*r with impressed M_phi=-i*w*mu0*A*r and a prescribed
lateral magnetic trace. In a uniform column the pressure solution is an
odd sine about the midplane. No data from the coupled solver enter the
reference other than the mesh coordinates.
"""
import json
from pathlib import Path
import numpy as np
from scipy.constants import e,m_e,mu_0,epsilon_0
from .fields import rectangle,VACUUM

def column(n=32,ratio=.6,hz=915e6,te=3.,gamma=3.,nu_ratio=.08,basis="radial"):
    L=.0012
    radius=.0008
    w=2*np.pi*hz
    density=ratio*w*w*m_e*epsilon_0/e**2
    mesh=rectangle(np.linspace(0.,radius,n+1),np.linspace(0.,L,n*2+1))
    r,z=mesh.points.T
    ht=r/radius
    index=np.where(r==radius)[0]
    gas=dict(ne=np.full(len(r),density),nu=np.full(len(r),nu_ratio*w),Te=np.full(len(r),te))
    p=dict(frequency=hz,wave_pressure=gamma,radial_basis=float(basis=="radial"))
    out=mesh.kernel.driven_tm(p,[VACUUM],gas,-1j*w*mu_0*ht,index,ht[index])
    obs=out["nodes"]
    x=obs["chi_re"]+1j*obs["chi_im"]
    h=obs["Hphi_re"]+1j*obs["Hphi_im"]
    k=w*np.sqrt((1.-ratio-1j*nu_ratio)*m_e/(gamma*te*e))
    target=2j*np.sin(k*(z-L/2.))/(radius*w*epsilon_0*k*np.cos(k*L/2.))
    V=np.asarray(mesh.kernel.volumes)
    def error(u,v):return float(np.sqrt(np.sum(V*np.abs(u-v)**2)/np.sum(V*np.abs(v)**2)))
    return dict(basis=basis,radius_m=radius,length_m=L,temperature_ev=te,closure=gamma,nu_rad_s=nu_ratio*w,
            frequency_Hz=hz,density_ratio=ratio,radial_cells=n,nodes=len(r),magnetic_error=error(h,ht),
            pressure_error=error(x,target),linear_residual=out["stats"]["linear_residual"])


def run():
    a=[]
    for hz in [915e6,2.e9,2.45e9]:
        for ratio in [.6,1.,1.4]:
            for n in [12,24,48,96]:
                row=column(n,ratio,hz)
                print(hz,ratio,n,row["magnetic_error"],row["pressure_error"],flush=True)
                a.append(row)
    Path(__file__).with_suffix(".json").write_text(json.dumps(a,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":run()
