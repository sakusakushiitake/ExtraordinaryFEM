"""Independent axisymmetric field checks against closed-form solutions."""
from __future__ import annotations
import json
import numpy as np
from scipy.special import jn_zeros
from scipy.optimize import brentq
from scipy.constants import mu_0,epsilon_0,c,e,m_e
from extraordinaryfem import _core, Project
from extraordinaryfem.mesh import Mesh

VACUUM=[1,0,0,1,0]
AXIS,WAFER,GROUND,INLET,EXHAUST,INTERFACE,INNER,OUTER,INSULATOR,TERMINAL,FLOAT=range(1,12)

def rectangle(r,z,tags=(AXIS,INSULATOR,WAFER,GROUND),mat=None):
    """Conforming rectangular triangles. Tags in order r0, r1, z0, z1."""
    r=np.array(r);z=np.array(z)
    nr,nz=len(r),len(z)
    pts=np.column_stack((np.repeat(r,nz),np.tile(z,nr)))
    v=np.arange(nr*nz).reshape(nr,nz)
    a=v[:-1,:-1].ravel();b=a+nz
    tri=np.concatenate([np.column_stack([a,b,b+1]),np.column_stack([a,b+1,a+1])])
    boundary=np.concatenate([np.column_stack([row[:-1],row[1:],np.full(len(row)-1,tag)])
                    for row,tag in zip((v[0],v[-1],v[:,0],v[:,-1]),tags) if tag])
    material=np.zeros(len(tri),dtype="int32") if mat is None else mat(pts[tri].mean(axis=1)).astype("int32")
    return Mesh(pts,tri.astype("int32"),material,boundary.astype("int32"))

def coax(n=24,terminated=True):
    return rectangle(np.linspace(.02,.04,n+1),np.linspace(0,.10,5*n+1),
                    (GROUND,GROUND,GROUND if terminated else OUTER,INNER))

def reflection(n,freq,engine):
    res=coax(n).kernel.field(engine,dict(power=500,frequency=freq),[VACUUM])
    s=res["stats"]
    meas=complex(s["s11_re"],s["s11_im"])
    exact=-np.exp(-2j*2*np.pi*.1*freq/c)
    return dict(s11_abs_error=abs(meas-exact),power_error=abs(s["em_error"]),magnitude=abs(meas))

def electrodes(n=80):
    r=.075;h=.05;v=80.
    mesh=rectangle(np.linspace(0,r,n+1),np.linspace(0,h,n+1))
    z=mesh.points[:,1]
    res=mesh.kernel.field("scalar",dict(voltage=v),[VACUUM])
    phi=res["nodes"]["potential"]
    error=np.max(np.abs(phi/v+z/h-1))
    ref=.5*epsilon_0*np.pi*r**2/h*v*v
    rho=4.e-7
    ref_phi=(h-z)*z*rho/(2*epsilon_0)
    charge=mesh.kernel.field("scalar",dict(voltage=0),[[1,0,0,1,rho]])
    sigma=5.;rc=.006
    cond=mesh.kernel.field("scalar",dict(voltage=v,contact_resistivity=rc,dc=1),[[1,0,sigma,1,0]])
    current=np.pi*r**2*v/(h/sigma+rc)
    return dict(potential_error=error,energy_error=abs(res["stats"]["electric_energy"]/ref-1),
        charge_error=np.max(np.abs(charge["nodes"]["potential"]-ref_phi))/np.max(ref_phi),
        contact_current_error=abs(cond["stats"]["current"]/current-1))

def magnet(n=100):
    # Natural z end planes, A_phi=0 on axis and PEC cylinder. J_phi constant.
    r=.1;j=1e6
    mesh=rectangle(np.linspace(0,r,n+1),np.linspace(0,.025,n//4+1),(AXIS,GROUND,INSULATOR,INSULATOR))
    res=mesh.kernel.field("te",dict(frequency=0),[[1.,0,0,1.,j]])
    a=mesh.points[:,0]
    exact=mu_0*j*a*(r-a)/3.
    bexact=mu_0*j*(2*r-3*a[mesh.triangles].mean(axis=1))/3.
    weight=a[mesh.triangles].mean(axis=1)
    energy=np.pi*.025*mu_0*j*j*r**4/36.
    return dict(A_error=np.max(abs(res["nodes"]["Aphi_re"]-exact))/np.max(exact),
        B_l2_error=np.sqrt(weight@((res["cells"]["Bz_re"]-bexact)**2)/(weight@(bexact**2))),
        energy_error=abs(res["stats"]["magnetic_energy"]/energy-1))

def cavity(mode):
    tm=mode=="cavity_tm"
    actual=Project.from_template("cavity").set_parameters(mode=mode,microwave_frequency=1.2e9 if tm else 2.6e9).solve()
    radial=jn_zeros(0 if tm else 1,1)[0]/.1
    expected=np.hypot(radial,0 if tm else np.pi/.08)*c/(2*np.pi)
    return dict(predicted_hz=actual.stats['resonance_hz'],expected_hz=expected,
                 error=abs(actual.stats['resonance_hz']/expected-1),residual=actual.stats["residual"])

def surface(freq=915e6,order=4,h=.002):
    # Hphi ~ J1(k_r r); E_z=0 at outer conductor. PEC-backed finite plasma
    # and quartz slabs support opposite-slope evanescent solutions.
    R=.235;a=.13;b=.020;er=3.78;k0=2*np.pi*freq/c
    kr=jn_zeros(0,order)[-1]/R
    kd=np.sqrt(kr**2-er*k0**2)
    def dispersion(eps):
        kp=np.sqrt(kr**2-eps*k0**2)
        return kp*np.tanh(a*kp)/eps + kd*np.tanh(b*kd)/er
    eps=brentq(dispersion,-1e7,-1e-6)
    nc=epsilon_0*m_e*(2*np.pi*freq/e)**2
    expected=(1-eps)*nc
    mesh=rectangle(np.linspace(0,R,int(np.ceil(R/h))+1),
                   np.r_[np.linspace(0,a,int(np.ceil(a/h))+1),np.linspace(a,a+b,int(np.ceil(b/h))+1)[1:]],
                   (AXIS,GROUND,GROUND,GROUND),lambda p:p[:,1]>a)
    out=mesh.kernel.field("surface_mode",dict(frequency=freq,surface_eigen=1,ne_initial=expected*.985),
                                  [VACUUM,[er,0,0,1,0]])
    s=out["stats"]
    return dict(n_r=order,frequency_hz=freq,h=h,expected_m3=expected,predicted_m3=s["surface_density"],
          error=abs(s["surface_density"]/expected-1),residual=s["residual"],nodes=len(mesh.points))

def circular(n=100,freq=915e6,mode=0,radius=.15,length=.09):
    """Two PEC circular waveguide ports connected by a uniform guide."""
    z=np.linspace(0,length,round(n*length/radius)+1)
    domain=rectangle(np.linspace(0.,radius,n+1),z,(AXIS,GROUND,OUTER,INNER))
    s=domain.kernel.field("tm",dict(power=500.,frequency=freq,modal_port=1,
                          inner_mode=mode,outer_mode=mode),[VACUUM])["stats"]
    kc=jn_zeros(0,mode+1)[-1]/radius
    cutoff=kc*c/(2*np.pi)
    beta=np.sqrt((2*np.pi*freq/c)**2-kc**2)
    return dict(n=n,frequency_hz=freq,mode=mode,cutoff_hz=s["cutoff_inner"],
                cutoff_error=abs(s["cutoff_inner"]/cutoff-1),
                s21_error=abs(complex(s["s21_re"],s["s21_im"])-np.exp(-1j*beta*length)),
                reflected_amplitude=abs(complex(s["s11_re"],s["s11_im"])),
                other_power=s["mode_conversion"],power_error=abs(s["em_error"]))

def evaluate():
    yield ("electrostatic_and_conduction",electrodes())
    yield ("magnetostatic",magnet(512))
    for freq in (915e6,2e9,2.45e9):
        for engine in (["tm","mfem"] if _core.mfem else ["tm"]):
            yield (f"coax_{freq/1e6:g}MHz_{engine}",reflection(32,freq,engine))
    for f,idx in [(915e6,0),(2e9,0),(2.45e9,1)]:
        yield (f"circular_TM0{idx+1}_{f/1e6:g}MHz",circular(180,f,idx))
    for mode in ("cavity_tm","cavity_te"):
        yield (mode,cavity(mode))
    for freq,k in [(915e6,4),(2e9,8),(2.45e9,10)]:
        yield (f"surface_{freq/1e6:g}MHz",surface(freq,k,.001))

if __name__=="__main__":
    report={}
    for name,row in evaluate():
        print(name,row,flush=True)
        report[name]=row
    with open("validation/fields.json","w",encoding="utf-8") as fp:
        json.dump(report,fp,indent=2)
