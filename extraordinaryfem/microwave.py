"""Exact power recombination for a frozen linear axisymmetric TM load.

Both generator and guide amplitudes use sqrt(W). With an input covariance
C and scattering map T, the dissipated power is tr(Q T C T^H). Each loss
form Q includes the same quadrature, material interfaces and wall losses
as the field solver. A changed plasma load always needs a new solve.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field,model_validator

from .config import Strict


class FeedScan(Strict):
    fractions:list[float]=Field(default_factory=lambda:[.5],min_length=1,max_length=1024)
    phases:list[float]=Field(default_factory=lambda:[0.],min_length=1,max_length=1024)
    coherent:bool=False
    power:float|None=Field(default=None,ge=0,le=1.e12)
    reference:Literal["incident","net","absorbed"]|None=None
    matching:Literal["current","off","automatic","fixed"]="current"
    rho:tuple[tuple[float,float],tuple[float,float]]|None=None
    profiles:bool=False

    @model_validator(mode="after")
    def validate_controls(self):
        if self.matching=="fixed" and self.rho is None:
            raise ValueError("Supply the fixed complex reflection pair as [[re,im],[re,im]]")
        if self.rho is not None and self.matching!="fixed":
            raise ValueError("Set matching=fixed for custom reflection coefficients")
        if len(self.fractions)*len(self.phases)>(2048 if self.profiles else 50000):
            raise ValueError("Limit scans to 50000 points, 2048 with spatial profiles")
        return self


def _matrix(x):
    a,b,u,v=np.asarray(x,dtype=float)
    return np.array([[a,u+1j*v],[u-1j*v,b]])


def _hermitian(c):
    return np.swapaxes(c.conj(),-1,-2)


def _real_pair(c):
    return [(float(a.real),float(a.imag)) for a in c]


class MicrowaveResponse:
    """A passive two-port at one frequency and fixed material state."""

    @classmethod
    def load(cls,path):
        """Read only two-port data, independent of field and mesh size."""
        from types import SimpleNamespace
        from .config import Model
        from .result import RESULT_VERSION
        import h5py
        import json
        with h5py.File(path) as h:
            if h.attrs.get("version")!=RESULT_VERSION:raise ValueError("Unsupported result version")
            report=json.loads(h.attrs["summary"])
            view=SimpleNamespace(model=Model.model_validate_json(h.attrs["model"]),
                stats=report["stats"],convergence=report["convergence"],
                series={k:a[:] for k,a in h["series"].items() if k.startswith("mw_")})
            return cls(view)

    def __init__(self, result):
        self.parameters=result.model.parameters
        s=result.stats
        if "mw_form_absorbed" not in result.series:
            raise ValueError("Recompute the TM field or SWP to obtain microwave response integrals")
        def read(k):
            return complex(s[k+"_re"],s[k+"_im"])
        self.S=np.array([[read("device_s"+str(i)+str(j)) for j in (1,2)] for i in (1,2)])
        self.active=np.array([s.get("port_impedance_"+k,0.)>0 for k in ("inner","outer")])
        self.rho=np.array([read("rho1"),read("rho2")])
        self.loss={k:_matrix(result.series["mw_form_"+name]) for k,name in (
            ("absorbed","absorbed"),("conductor_loss","conductor"),
            ("dielectric_loss","dielectric"),("out_inner","inner"),("out_outer","outer"))}
        self.profiles={k:(result.series["mw_"+k+"_edges"],
                            result.series["mw_"+k+"_form"].reshape(-1,4))
                       for k in ("radial","axial") if "mw_"+k+"_form" in result.series}
        self.error=float(np.linalg.norm(sum(self.loss.values())-np.diag(self.active.astype(float)),ord=2))
        self.source_converged=result.convergence["converged"]

    def reflection(self,matching="current",rho=None):
        if matching=="current":return self.rho
        if matching=="off":return np.zeros(2,complex)
        if matching=="automatic":
            diag=self.S.diagonal().conj()
            if self.parameters.matching_limit==0:return np.zeros(2,complex)
            return diag/np.maximum(1.,np.abs(diag)/self.parameters.matching_limit)
        if matching=="fixed" and rho is not None:
            out=np.asarray(rho)
            if out.shape==(2,2) and np.isrealobj(out):out=out[:,0]+1j*out[:,1]
            if out.shape==(2,) and np.isfinite(out).all() and np.all(np.abs(out)<1.):
                return out.astype(complex)
        raise ValueError("Expected a pair of complex tuner coefficients with magnitude < 1")

    def _network(self,rho):
        t=np.sqrt(1.-np.abs(rho)**2)
        eye=np.eye(2,dtype=complex)
        A=np.linalg.solve(eye-rho[..., :,None]*self.S,t[..., :,None]*eye)
        B=t[..., :,None]*(self.S@A)-rho[..., :,None].conj()*eye
        return A,B

    def _source(self,fraction,phase,coherent):
        f,t=np.broadcast_arrays(np.asarray(fraction,dtype=float),np.asarray(phase,dtype=float))
        if not (np.isfinite(f).all() and np.isfinite(t).all() and np.all((0<=f)&(f<=1))):
            raise ValueError("Require finite phases and an inner power fraction in [0,1]")
        if (not self.active[0] and (f>0).any()) or (not self.active[1] and (f<1).any()):
            raise ValueError("Power assigned to a missing or cut-off port")
        C=np.zeros(f.shape+(2,2),dtype=complex)
        C[...,0,0]=f
        C[...,1,1]=1.-f
        if coherent:
            C[...,1,0]=np.sqrt(f*(1.-f))*np.exp(1j*np.deg2rad(t))
            C[...,0,1]=C[...,1,0].conj()
        return C

    @staticmethod
    def _trace(M,D):
        return np.maximum(0.,M[0,0].real*D[...,0,0].real+M[1,1].real*D[...,1,1].real+
                         2.*(M[0,1]*D[...,1,0]).real)

    def scan(self,fraction=None,phase_deg=None,*,coherent=None,power=None,reference=None,
             matching="current",rho=None,profiles=False):
        """Broadcast fraction, phase and power, returning NumPy arrays in W.
        Power uses the source project's incident/net/absorbed reference
        unless overridden. Pass reference="incident" for forward watts.
        For profiles, bins contain W integrated per annulus or slab, using cell centroids.
        """
        p=self.parameters
        if fraction is None:fraction=p.inner_power_fraction
        if phase_deg is None:phase_deg=p.phase_deg
        if power is None:power=p.microwave_power
        if reference is None:reference=p.microwave_reference
        if coherent is None:coherent=p.coherent
        if reference not in ("incident","net","absorbed"):raise ValueError("Unknown power reference")
        f,phase,target=np.broadcast_arrays(*[np.asarray(x,dtype=float) for x in (fraction,phase_deg,power)])
        if not np.isfinite(target).all() or (target<0.).any():raise ValueError("Invalid power")
        C=self._source(f,phase,coherent)
        A,B=self._network(self.reflection(matching,rho))
        D=A@C@_hermitian(A)
        G=B@C@_hermitian(B)
        selected=self.S@D@_hermitian(self.S)
        values={k:self._trace(q,D) for k,q in self.loss.items()}
        values["reflected"]=np.zeros_like(f)
        values["transmitted"]=np.zeros_like(f)
        values["port_non_tem"]=np.zeros_like(f)
        for j,name in enumerate(("inner","outer")):
            other=np.maximum(values["out_"+name]-selected[...,j,j].real,0.)
            returning=G[...,j,j].real
            values["generator_return_"+name]=returning
            values["port_non_tem"]+=other
            values["forward_"+name]=D[...,j,j].real
            passive=C[...,j,j].real==0.
            values["transmitted"]+=np.where(passive,returning+other,0.)
            values["reflected"]+=np.where(passive,0.,returning+other)
        values["feed_forward"]=values["forward_inner"]+values["forward_outer"]
        values["feed_backward"]=values["out_inner"]+values["out_outer"]
        values["net_power"]=1.-values["reflected"]-values["transmitted"]
        factor={"incident":np.ones_like(f),"absorbed":values["absorbed"],"net":values["net_power"]}[reference]
        if ((factor<=1.e-9)&(target!=0.)).any():raise ValueError("Requested load power unavailable")
        incident=np.divide(target,factor,out=np.zeros_like(target),where=factor>1.e-9)
        result={key:value*incident for key,value in values.items()}
        result.update(incident=incident,inner_power_fraction=f,phase_deg=phase,efficiency=values["absorbed"],
                      em_error=values["net_power"]-values["absorbed"]-values["conductor_loss"]-values["dielectric_loss"])
        if profiles:
            terms=np.stack((D[...,0,0].real,D[...,1,1].real,2.*D[...,1,0].real,-2.*D[...,1,0].imag),axis=-1)
            for k,(edges,forms) in self.profiles.items():
                result[k+"_W"]=np.maximum((terms@forms.T)*incident[...,None],0.)
                result[k+"_edges_m"]=edges.copy()
        return result

    def grid(self,request:FeedScan):
        """Cartesian sweep on a frozen load. Rows correspond to the phase."""
        data=self.scan(np.asarray(request.fractions)[None,:],np.asarray(request.phases)[:,None],
                       **request.model_dump(exclude={"fractions","phases"}))
        return dict(frozen_load=True,source_converged=self.source_converged,
                    frequency_Hz=self.parameters.microwave_frequency,
                    power_form_error=self.error,coherent=request.coherent,
                    rho=_real_pair(self.reflection(request.matching,request.rho)),
                    values={k:v.tolist() for k,v in data.items()})

    def best_drive(self,coherent=True,matching="current",rho=None):
        """Maximize absorbed power for a fixed tuner and unit generator power."""
        A,_=self._network(self.reflection(matching,rho))
        Q=A.conj().T@self.loss["absorbed"]@A
        if coherent and self.active.all():
            w,v=np.linalg.eigh(Q)
            a=v[:,-1]
        else:
            j=int(np.argmax(np.where(self.active,Q.diagonal().real,-np.inf)))
            a=np.eye(2)[j]
        f=float(np.clip(abs(a[0])**2,0.,1.))
        phase=float(np.angle(a[1]*a[0].conj(),deg=True)) if coherent else 0.
        return dict(inner_power_fraction=f,phase_deg=phase,coherent=coherent,
                    efficiency=float(np.vdot(a,Q@a).real))

    def match(self,fraction=None,phase_deg=None,*,coherent=None,forward_limit=2.,reflection_limit=.95):
        """Local constrained optimization for a pair of lossless reciprocal tuners.

        The bound on total forward power is relative to the two generators'
        total incident power. The second bound applies to each |rho|. The
        objective is plasma absorption divided by incident power.
        """
        from scipy.optimize import minimize
        p=self.parameters
        f=p.inner_power_fraction if fraction is None else float(fraction)
        phase=p.phase_deg if phase_deg is None else float(phase_deg)
        sync=p.coherent if coherent is None else bool(coherent)
        cap=float(forward_limit)
        rmax=float(reflection_limit)
        if not (1.<=cap<=1.e5 and 0.<rmax<1.):
            raise ValueError("Use forward_limit >= 1 and 0 < reflection_limit < 1")
        C=self._source(f,phase,sync)
        # Select feasible seeds, including both one-port matches. A total
        # forward-power limit often excludes simultaneous conjugate matching.
        from scipy.stats import qmc
        grid=qmc.Sobol(4,scramble=True,seed=7407).random_base2(10)
        angle=np.angle(self.S.diagonal().conj())
        grid[:,:2]*=rmax
        grid[:,2:]=angle+(grid[:,2:]-.5)*2.*np.pi
        diag=np.minimum(rmax,abs(self.S.diagonal()))
        paths=np.linspace(0.,1.,41)
        seeds=np.vstack([np.zeros(4),np.r_[np.minimum(rmax,abs(self.rho)),np.angle(self.rho)],
            *[np.column_stack((paths[:,None]*diag*mask,np.tile(angle,(len(paths),1))))
              for mask in ([1.,1.],[1.,0.],[0.,1.])],grid])
        def coeff(x):return x[..., :2]*np.exp(1j*x[...,2:])*self.active
        A,_=self._network(coeff(seeds))
        D=A@C@_hermitian(A)
        score=self._trace(self.loss["absorbed"],D)
        forward=D[:,0,0].real+D[:,1,1].real
        ids=np.argsort(-np.where(forward<=cap+1.e-11,score,-1.))
        best=seeds[ids[0]]
        peak=score[ids[0]]
        count=len(seeds)
        selected_status="sampled"
        # dA = (I-RS)^-1 (dR S A + dT) for two real magnitudes and
        # two phases. Analytic derivatives avoid noisy feasibility tests.
        def metrics(x):
            u=coeff(x)
            a,b=self._network(u)
            v=np.sqrt(1.-np.abs(u)**2)
            inv=a/v[None,:]
            sa=self.S@a
            dr=np.exp(1j*x[2:])*self.active
            dmag=dr[:,None]*sa-np.diag(x[:2]*self.active/v)
            dphase=1j*u[:,None]*sa
            deriv=np.vstack([inv.T[:,:,None]*d[:,None,:] for d in (dmag,dphase)])
            grad=[]
            for q in (self.loss["absorbed"],np.eye(2)):
                grad.append(2.*np.sum((q@a@C).conj()*deriv,axis=(1,2)).real)
            d=a@C@a.conj().T
            return float(self._trace(self.loss["absorbed"],d)),float(np.trace(d).real),grad[0],grad[1]
        bounds=[(0.,rmax)]*2+[(None,None)]*2
        chosen=[]
        for j in ids:
            if forward[j]>cap+1.e-11:continue
            x0=seeds[j]
            if any(np.linalg.norm(coeff(x0)-coeff(u))<.15 for u in chosen):continue
            chosen.append(x0)
            opt=minimize(lambda x:-metrics(x)[0],x0,method="SLSQP",
                bounds=bounds,jac=lambda x:-metrics(x)[2],
                constraints={"type":"ineq","fun":lambda x:cap-metrics(x)[1],
                             "jac":lambda x:-metrics(x)[3]},options={"maxiter":70,"ftol":5.e-11})
            count+=opt.nfev
            if np.isfinite(opt.fun) and -opt.fun>peak and metrics(opt.x)[1]<=cap+1.e-9:
                best=opt.x
                peak=-opt.fun
                selected_status="local_optimum" if opt.success else "feasible_candidate"
            if len(chosen)>=5:break
        u=coeff(best)
        prediction=self.scan(f,phase,coherent=sync,power=1.,reference="incident",matching="fixed",rho=u)
        return dict(frozen_load=True,source_converged=self.source_converged,rho=_real_pair(u),
                    matching_inner=_real_pair(u)[0],matching_outer=_real_pair(u)[1],
                    forward_limit=cap,reflection_limit=rmax,evaluations=count,status=selected_status,
                    values_per_W={k:float(v) for k,v in prediction.items()})
