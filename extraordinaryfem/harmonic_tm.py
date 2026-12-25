"""Driven axisymmetric Maxwell harmonics and warm-electron rectification.

The carrier and all generated AC orders use the same TM test functions,
guide operators and pressure mass as the stationary solve. The plasma is
frozen on the slow time scale. In the longitudinal approximation we keep
the potential-flow part of convective acceleration, neglect magnetic
forcing and hold the effective collision rate fixed over the cycle.
"""
from __future__ import annotations

import numpy as np
from time import perf_counter
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import LinearOperator, gmres, splu

from . import _core
from .axis_harmonics import _coefficients, _samples
from .chemistry import EV, EPS0, ME
from .nonlinear import _require_source
from .resonance import gradients
from .spectra import drude


def _complex(data,key):
    return data[key+"_re"]+1j*data[key+"_im"]


class DrivenTM:
    """A frozen ion background, with one reusable factorization per harmonic."""

    def __init__(self, source, spec):
        _require_source(source)
        mesh=source.mesh
        params=source.model.native()
        p=source.model.parameters
        if (p.wave_pressure not in (1.,3.) or p.pressure_poles or p.port_model!="modal"
                or not params["radial_basis"] or p.matching!="off"):
            raise ValueError("Driven harmonics require modal ports, radial basis, fluid pressure 1 or 3 and no tuner")
        if len(mesh.points)>spec.max_nodes:
            raise ValueError("2D Maxwell mesh exceeds max_nodes")
        self.spec=spec
        self.source=source
        self.orders=spec.harmonics+1
        self.gamma=p.wave_pressure
        self.frequency=p.microwave_frequency
        self.w=2.*np.pi*self.frequency
        self.vref=np.sqrt(EV/ME)
        self.gas=ids=np.asarray(mesh.kernel.gas_nodes)
        self.mask=np.flatnonzero(mesh.material==0)
        self.phases=max(24,6*spec.harmonics+4)
        self.count=len(ids)
        if len(self.mask)*7*self.phases>4_000_000:
            raise ValueError("Reduce the number of gas cells or Maxwell harmonics")
        load=drude(source)
        if not load or not all(k in load for k in ("ne","nu","Te")):
            raise ValueError("A nonempty pressure-wave solution is required")
        self.te=np.asarray(load["Te"])
        self.blocks=_core.HarmonicTM(mesh.kernel,params,[a.numeric() for a in source.model.materials],load,spec.harmonics)
        rule=np.asarray(self.blocks.quadrature)
        self.width=len(rule)
        self.n=len(self.mask)*self.width
        self.density=np.repeat(self.blocks.density,self.width)
        self.nu=np.repeat(self.blocks.collision,self.width)
        tri=mesh.triangles[self.mask]
        pos=mesh.points[tri]
        self.quad_rz=rule[:,:3]@pos
        radial=pos[:,:,0]@rule[:,:3].T
        grad=gradients(pos)
        a,b=pos[:,1]-pos[:,0],pos[:,2]-pos[:,0]
        area=.5*np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])
        self.vol=(2*np.pi*area[:,None]*radial*rule[:,3]).ravel()
        index=np.full(len(mesh.points),-1)
        index[ids]=np.arange(self.count)
        local=index[tri]
        self.B=coo_matrix((np.tile(rule[:,:3],(len(tri),1)).ravel(),
                           (np.repeat(np.arange(self.n),3),np.repeat(local,self.width,axis=0).ravel())),
                          shape=(self.n,self.count)).tocsr()
        self.G=vstack([coo_matrix((grad[:,:,j].ravel(),(np.repeat(np.arange(len(tri)),3),local.ravel())),
                           shape=(len(tri),self.count)) for j in range(2)],format="csr")
        # n0*d = eps0/e k_s^2 chi exactly at each quadrature point. Thus
        # continuity and the nonlinear pressure work use the same P1 mass.
        screen=self.B@(EV*load["ne"]/(EPS0*self.gamma*load["Te"]))
        self.screen_element=(EV*load["ne"]/(EPS0*self.gamma*load["Te"]))[local].mean(axis=1)
        self.longest_edge=np.linalg.norm(pos-np.roll(pos,1,axis=1),axis=2).max(axis=1)
        self.background=source.model.materials[0].epsilon_r
        self.inverse=EPS0*screen/(EV*self.density)
        self.projection=(self.B.T@diags(self.vol*screen)).tocsr()
        self.mass=(self.projection@self.B).tocsc()
        self.mass_lu=splu(self.mass)
        def stiffness(weight):
            v=(weight*self.vol).reshape(-1,self.width).sum(axis=1)
            return (self.G.T@diags(np.tile(v,2))@self.G).tocsc()
        self.K=stiffness(source.model.materials[0].epsilon_r)
        self.charge_lu=splu(self.mass+self.K)
        self.static_lu=splu(stiffness(self.vref*self.density/self.nu)[1:,1:])
        self.nv=np.tile(self.vol*self.density,2)
        self.rate=(np.tile(self.nu,2)+1j*self.w*np.arange(self.orders)[:,None])/self.vref
        self.factorizations=self.orders+2

    def gradient(self, potentials):
        return np.repeat((self.G@potentials.T).T,self.width,axis=-1)

    def divergence(self, current):
        """Return the weak integral of grad(test) dot n0 * current."""
        integrated=(self.nv*current).reshape(-1,self.width).sum(axis=1)
        return self.G.T@integrated

    def _fields(self, incident, energy, flux):
        grad=self.gradient(energy)
        u=np.empty_like(flux)
        chi=np.empty_like(energy)
        # DC current has zero divergence and no wall flux. Solve for
        # psi = phi - chi - energy, with one reference for its constant.
        psi=np.zeros(self.count)
        psi[1:]=self.static_lu.solve(-self.divergence(flux[0].real)[1:])
        chi[0]=self.charge_lu.solve(-self.K@(psi+energy[0].real))
        u[0]=self.gradient(psi)/self.rate[0]
        dc=psi+energy[0].real+chi[0].real
        powers=[]
        force=grad-self.rate*flux
        for h in range(1,self.orders):
            wave=self.blocks.solve(h,incident if h==1 else 0.,force[h])
            chi[h]=_complex(wave["nodes"],"chi")
            u[h]=-(_complex(wave["cells"],"E")+self.gradient(chi[h])+grad[h])/self.rate[h]
            powers.append(dict(order=h,**wave["stats"]))
        return chi,u,dc,powers

    def linear(self, incident):
        zero=np.zeros((self.orders,self.count),complex)
        flux=np.zeros((self.orders,2*self.n),complex)
        return self._fields(incident,zero,flux)

    def products(self, chi, u, *, check=False, diagnostic=None):
        delta=self.inverse*_samples((self.B@chi.T).T,self.phases)
        if diagnostic is not None:
            phase,point=divmod(int(delta.argmin()),self.n)
            cell,q=divmod(point,self.width)
            ratio=float(1.+delta[phase,point])
            diagnostic.update(min_density_ratio=ratio if np.isfinite(ratio) else None,
                              min_density_phase=phase,min_density_cell=int(self.mask[cell]),
                              min_density_rz=self.quad_rz[cell,q].tolist())
        if not np.all(np.isfinite(delta)) or delta.min()<=-.98:
            raise ArithmeticError("density_limit")
        v=_samples(u,self.phases)
        velocity2=v[:,:self.n]**2+v[:,self.n:]**2
        if self.gamma==3.:
            enthalpy=.5*delta*delta/self.inverse
        else:
            enthalpy=(np.log1p(delta)-delta)/self.inverse
        # Galerkin projection is the adjoint of continuity for the work
        # of grad(kinetic energy) and grad(nonlinear specific enthalpy).
        work=self.projection@(.5*velocity2+enthalpy).T
        stress=_coefficients(self.mass_lu.solve(work).T)
        flux=_coefficients(v*np.tile(delta,(1,2)))
        if check:return stress,flux,delta,velocity2
        return stress[:self.orders],flux[:self.orders]

    def tangent(self, chi, u):
        """Derivative of the nonlinear field map in peak Fourier coordinates.

        The DC unknowns and all phasor components participate. A tangent
        solve has zero incident wave, including at the fundamental.
        """
        d=self.inverse*_samples((self.B@chi.T).T,self.phases)
        v=_samples(u,self.phases)
        pressure=d if self.gamma==3. else -d/(1.+d)
        def apply(dc,du):
            dw=_samples(du,self.phases)
            change=_samples((self.B@dc.T).T,self.phases)
            flux=dw*np.tile(d,(1,2))+v*np.tile(self.inverse*change,(1,2))
            work=pressure*change+dw[:,:self.n]*v[:,:self.n]+dw[:,self.n:]*v[:,self.n:]
            energy=self.mass_lu.solve(self.projection@work.T).T
            return self._fields(0.,_coefficients(energy)[:self.orders],_coefficients(flux)[:self.orders])[:2]
        return apply

    def newton(self, incident, seed, *, steps=10, width=24, gmres_maxiter: int = 1):
        """Globalized Newton solve of both continuity and velocity residuals."""
        if type(gmres_maxiter) is not int or not 1<=gmres_maxiter<=6:
            raise ValueError("gmres_maxiter must be an integer in 1..6")
        chi,u=seed[:2]
        sx=max(np.max(abs(chi)),1.e-16)
        sy=max(np.max(abs(u)),1.e-16)
        def pack(a,b):
            return np.concatenate((a.ravel()/sx,b.ravel()/sy)).view(float)
        def unpack(x):
            z=np.ascontiguousarray(x).view(complex)
            return z[:chi.size].reshape(chi.shape)*sx,z[chi.size:].reshape(u.shape)*sy
        def residual(c,v,diagnostic):
            energy,flux=self.products(c,v,diagnostic=diagnostic)
            image=self._fields(incident,energy,flux)
            return pack(image[0]-c,image[1]-v),image
        trace=[]
        initial={}
        try:
            rhs,trial=residual(chi,u,initial)
        except ArithmeticError:
            return None,dict(reason="density_limit",newton_trace=trace,**initial)
        for it in range(steps+1):
            norm=np.linalg.norm(rhs)
            err=float(np.max(abs(rhs.view(complex))))
            row=dict(step=it,residual=err,norm=float(norm),trials=[],true_linear_residual=None,**initial)
            trace.append(row)
            if err<=self.spec.tolerance:
                return trial,dict(iterations=it,residual=err,newton_trace=trace)
            if it==steps:break
            derivative=self.tangent(chi,u)
            def action(x):
                return x-pack(*derivative(*unpack(x)))
            operator=LinearOperator((rhs.size,)*2,matvec=action,dtype=float)
            convergence=[]
            step,flag=gmres(operator,rhs,restart=width,maxiter=gmres_maxiter,atol=0.,
                rtol=np.clip(.1*np.sqrt(err),.001,.12),callback_type="pr_norm",callback=convergence.append)
            row.update(krylov=len(convergence),linear_flag=int(flag),linear_residual=float(convergence[-1]))
            row["true_linear_residual"]=float(np.linalg.norm(action(step)-rhs)/norm)
            dc,du=unpack(step)
            scale=1.
            for _ in range(10):
                a,b=chi+scale*dc,u+scale*du
                attempt=dict(weight=scale,admissible=False)
                row["trials"].append(attempt)
                try:
                    f,test=residual(a,b,attempt)
                except ArithmeticError:
                    pass
                else:
                    attempt.update(admissible=True,norm=float(np.linalg.norm(f)))
                    if attempt["norm"]<norm*(1.-1.e-4*scale):
                        chi,u,rhs,trial=a,b,f,test
                        initial={k:v for k,v in attempt.items() if k.startswith("min_density_")}
                        row["weight"]=scale
                        break
                scale*=.5
            else:
                count=sum(t["admissible"] for t in row["trials"])
                reason="density_limit" if not count else "line_search" if count==10 else "mixed_line_search"
                return None,dict(reason=reason,iterations=it+1,residual=err,newton_trace=trace)
        return None,dict(reason="iteration_limit",iterations=steps,residual=err,newton_trace=trace)

    def _iteration(self, incident, initial):
        chi,u=initial[:2]
        # Near a strongly compressed layer the first Picard image can
        # already be outside the positive-density domain. Linearize about
        # the supplied admissible field before taking an extrapolation.
        peak=float(np.max(np.abs(chi[1]/(self.gamma*self.te))))
        used=0
        if self.spec.max_iterations>=12 and peak>.25 and not np.any(chi[0]):
            trial,diag=self.newton(incident,initial,steps=12)
            if trial is not None:return trial,diag
            if diag.get("reason")=="density_limit" and not diag["newton_trace"]:return None,diag|dict(iterations=0)
            used=diag["iterations"]
            if used>=self.spec.max_iterations:return None,diag
        history=[]
        residual=1.
        norm_chi=max(np.max(np.abs(chi)),1.e-18)
        norm_u=max(np.max(np.abs(u)),1.e-18)
        best=np.inf
        start=initial
        def correct(done):
            state,record=self.newton(incident,start,steps=min(12,self.spec.max_iterations-done))
            record["iterations"]=record.get("iterations",0)+done
            record["initial_iterations"]=done
            return state,record
        for it in range(used+1,self.spec.max_iterations+1):
            try:
                energy,flux=self.products(chi,u)
            except ArithmeticError:
                if history and it<self.spec.max_iterations:return correct(it)
                return None,dict(reason="density_limit",iterations=it)
            trial=self._fields(incident,energy,flux)
            a,b=trial[:2]
            error=np.concatenate(((a-chi)/norm_chi,(b-u)/norm_u),axis=1).ravel()
            current=float(np.max(np.abs(error)))
            if not np.isfinite(current):
                return None,dict(reason="nonfinite_iteration",iterations=it)
            if current<=self.spec.tolerance:
                return trial,dict(iterations=it,residual=current)
            if current<best:
                best=current
                start=chi,u
            if it<self.spec.max_iterations and (it-used>=28 and current>=.85*residual
                                                or it-used>=16 and current>.05):
                return correct(it)
            # Damped Anderson on real and imaginary parts together. Only
            # real coefficients preserve the real zeroth harmonic.
            if current>2.*residual:history.clear()
            residual=current
            relax=.6
            x=chi+relax*(a-chi)
            y=u+relax*(b-u)
            history.append((error,x,y))
            if len(history)>6:history.pop(0)
            if len(history)==1:
                chi,u=x,y
                continue
            scale=np.linalg.norm(error)
            diffs=np.asarray([(prev[0]-error)/scale for prev in history[:-1]])
            gram=(diffs.conj()@diffs.T).real
            gram.flat[::len(gram)+1]+=1.e-12*max(1.,np.trace(gram))
            weights=np.linalg.solve(gram,(diffs.conj()@(error/scale)).real)
            if np.linalg.norm(weights)>4.:
                chi,u=x,y
                continue
            chi,u=x.copy(),y.copy()
            for alpha,(_,prior_x,prior_y) in zip(weights,history[:-1]):
                chi-=alpha*(prior_x-x)
                u-=alpha*(prior_y-y)
        return None,dict(reason="iteration_limit",iterations=it,residual=current)

    def solve(self,incident,*,nonlinear=True,fields=False,seed=None):
        if not np.isfinite(incident) or incident<=0.:
            raise ValueError("Use a positive input power")
        state=self.linear(incident) if seed is None or not nonlinear else seed
        info=dict(converged=False,nonlinear=nonlinear,warnings=[],incident_W=float(incident),
                  field_scale=float(np.sqrt(incident/self.source.stats["incident"])),
                  cells=len(self.mask),gas_nodes=self.count,factorizations=self.factorizations)
        if nonlinear:
            state,record=self._iteration(incident,state)
            info.update(record)
            if state is None:return info,None
        chi,u,dc,powers=state
        if nonlinear:
            try:
                stress,flux,delta,velocity2=self.products(chi,u,check=True)
            except ArithmeticError:
                return info|dict(reason="density_limit"),None
        else:
            delta=_samples((self.B@chi.T).T,self.phases)*self.inverse
            v=_samples(u,self.phases)
            velocity2=v[:,:self.n]**2+v[:,self.n:]**2
            stress,flux=np.zeros_like(chi),np.zeros_like(u)
        drag=EV*self.nu*self.density*np.mean(velocity2*(1.+delta if nonlinear else 1.),axis=0)
        self.heating=drag
        heat=float(drag@self.vol)
        work=sum(row["plasma_work"] for row in powers)
        loss=sum(row["conductor_loss"]+row["dielectric_loss"] for row in powers)
        outgoing=sum(row["outgoing"] for row in powers)
        emitted=sum(row["outgoing"] for row in powers[1:])
        power_error=abs(work-heat)/max(abs(work),abs(heat),1.e-30)
        balance=abs(incident-outgoing-loss-heat)/incident
        charge=EPS0/EV*(self.mass@chi.T).T
        total=self.density@self.vol
        charge_error=float(abs(np.sum(charge,axis=1)).max()/total)
        norm=max(self.w*np.linalg.norm(charge[1]),1.e-20)
        spectrum=[]
        excess=continuity=0.
        count=self.orders
        absolute=unresolved=0.
        densities=(self.B@chi.T).T*self.inverse
        electric=-self.rate*u-self.gradient(chi+stress[:count])
        for h in range(count):
            current=u[h]+flux[h]
            defect=1j*self.w*h*charge[h]-self.vref*self.divergence(current)
            continuity=max(continuity,float(np.linalg.norm(defect)/norm))
            parts=EV*self.nv*np.tile(self.nu,2)*(current*u[h].conj()).real*(.5 if h else 1.)
            drag_h=parts.sum()
            magnitude=abs(parts.reshape(2,-1).sum(axis=0)).reshape(-1,self.width).sum(axis=1)
            coarse=0.
            if h:
                # Same fluid dispersion and propagating criterion as Wave::tm.
                nu=self.nu[::self.width]
                density=self.density[::self.width]
                sigma=EV**2/ME*density/(nu+1j*h*self.w)
                alpha=sigma/(sigma+1j*h*self.w*EPS0*self.background)
                k=np.sqrt(-self.screen_element/(self.background*alpha))
                mask=(abs(k.real)>abs(k.imag)) & (abs(k.real)*self.longest_edge>np.pi/5.)
                coarse=float(magnitude[mask].sum())
                absolute+=float(magnitude.sum())
                unresolved+=coarse
            spectrum.append(dict(order=h,frequency_Hz=h*self.frequency,drag_W=float(drag_h),
                coarse_absolute_drag_W=coarse,absolute_drag_W=float(magnitude.sum()),
                coarse_fraction=float(coarse/magnitude.sum()) if h and magnitude.sum()>0. else None,
                induced_field_peak_v_m=float(np.max(np.linalg.norm(electric[h].reshape(2,-1),axis=0))),
                density_peak_fraction=float(np.max(abs(densities[h]))),
                outgoing_W=powers[h-1]["outgoing"] if h else 0.,
                field_work_W=powers[h-1]["plasma_work"] if h else 0.))
        if abs(sum(s["drag_W"] for s in spectrum)-heat)>1.e-8*max(abs(heat),1.e-18):
            raise ArithmeticError("Harmonic drag disagrees with the time average")
        if nonlinear:
            driving=max(np.linalg.norm(self.rate[1]*u[1]),1.e-20)
            excess=float(np.linalg.norm(self.gradient(stress[count:]))/driving)
            for q in flux[count:]:
                excess=max(excess,float(self.vref*np.linalg.norm(self.divergence(q))/norm))
        peak=float(np.max(abs(delta)))
        info.update(converged=True,input_W=work,absorbed_W=heat,outgoing_W=outgoing,
                    unresolved_drag_fraction=unresolved/max(absolute,1.e-30),
                    harmonic_outgoing_W=emitted,fundamental_outgoing_W=powers[0]["outgoing"],
                    passive_loss_W=loss,em_balance_error=balance,port_powers=powers,spectrum=spectrum,
                    power_error=power_error,charge_error=charge_error,continuity_residual=continuity,
                    peak_modulation=peak,peak_dc_fraction=float(np.max(abs(densities[0]))),
                    rectified_voltage_span_V=float(np.ptp(dc)),min_density_ratio=float(1.+delta.min()),
                    discarded_harmonics=excess)
        if "longitudinal_step" in self.source.cells and heat>0.:
            coarse=self.source.cells["longitudinal_step"][self.mask]>np.pi/5.
            info["fundamental_coarse_fraction"]=float((self.vol*drag).reshape(-1,self.width)[coarse].sum()/heat)
        for key,failed in (("power_balance",max(power_error,balance)>.005 or heat<0.),
                           ("charge_balance",charge_error>1.e-9 or continuity>1.e-5),
                           ("harmonic_truncation",excess>.01),("large_modulation",peak>.2)):
            if failed:info["warnings"].append(key)
        if fields:
            weights=self.vol.reshape(-1,self.width)
            cell=np.sum(weights*drag.reshape(weights.shape),axis=1)/weights.sum(axis=1)
            info["fields"]=dict(gas_nodes=self.gas.tolist(),gas_cells=self.mask.tolist(),
                heat_w_m3=cell.tolist(),rectified_potential_V=(dc-dc[0]).tolist(),
                dc_density_fraction=(chi[0].real/(self.gamma*self.te)).tolist(),
                first_density_fraction=(abs(chi[1])/(self.gamma*self.te)).tolist(),
                fundamental_field_v_m=np.linalg.norm(electric[1].reshape(2,-1,self.width)[:,:,0],axis=0).tolist())
        return info,state

    def recover(self, state, incident):
        """Recover full-domain fields only after accepting a plasma iterate."""
        chi,u=state[:2]
        energy,flux=self.products(chi,u)
        force=self.gradient(energy)-self.rate*flux
        return [self.blocks.solve(h,incident if h==1 else 0.,force[h],True) for h in range(1,self.orders)]


def _publish(r,system,state,report):
    """Replace the linear predictor output by the actual AC fields and port ledger."""
    from .power import audit
    s=r.stats
    chi,u,dc,ports=state
    incident=report["incident_W"]
    p=r.model.parameters
    waves=system.recover(state,incident)
    # The per-port basis, S matrix and quadratic response forms are only
    # meaningful for the linear material. wave_solution() reconstructs them
    # for the final plasma without overwriting any nonlinear diagnostics.
    for store,patterns in (
        (r.nodes,("Hphi_inner","Hphi_outer","chi_inner","chi_outer")),
        (r.cells,("Er_inner","Er_outer","Ez_inner","Ez_outer","pressure_flux_","phase_k_")),
        (r.series,("mw_","inner_mode_","outer_mode_","wave_power_","resonance_")),
        (s,("device_","s11_","s12_","s21_","s22_","s_reciprocity","rho1_","rho2_",
            "generator_return_","port_non_tem","resonance_","pressure_redistribution_"))):
        for key in list(store):
            if key.startswith(patterns):del store[key]
    r.metadata.pop("resonance_mesh",None)
    def gas(x):
        values=np.zeros(len(r.mesh.points))
        values[system.gas]=x
        return values
    for h,field in enumerate(waves,1):
        suffix="" if h==1 else "_h"+str(h)
        for part in ("re","im"):
            r.nodes["Hphi"+suffix+"_"+part]=field["nodes"]["H_"+part]
            for axis in ("Er","Ez"):
                r.cells[axis+suffix+"_"+part]=field["cells"][axis+"_"+part]
        for port in ("inner","outer"):
            r.series[port+suffix+"_mode_power"]=field["series"][port+"_mode_W"]
    # AC RMS and Poynting flux sum orthogonal harmonics. The static
    # potential and density rectification are reported separately.
    def sum_field(key):return sum(t["cells"][key] for t in waves)
    r.cells["E_rms"]=np.sqrt(sum_field("E2"))
    r.cells["J_mw_rms"]=np.sqrt(sum_field("J2"))
    r.cells["q_em_work"]=sum_field("work")
    for name in ("r","z"):
        r.cells["Poynting_"+name]=sum_field("S"+name+"_re")
        r.cells["reactive_"+name]=sum_field("S"+name+"_im")
    r.cells["Poynting"]=np.hypot(r.cells["Poynting_r"],r.cells["Poynting_z"])
    r.nodes["wave_potential_dc"]=gas(dc-dc[0])
    r.nodes["wave_density_dc"]=gas(chi[0].real/(system.gamma*system.te))
    for k in range(1,system.orders):
        r.nodes["wave_density_h"+str(k)]=gas(abs(chi[k])/(system.gamma*system.te))
    rms=np.sqrt(.5*np.sum(abs(chi[1:])**2,axis=0))
    r.nodes["chi_rms"]=gas(rms)
    r.nodes["wave_modulation"]=gas(rms/(system.gamma*system.te))
    s["wave_modulation_max"]=float(max(r.nodes["wave_modulation"]))
    for key,name in (("drag_W","drag_W"),("density_peak_fraction","density_peak"),
                     ("outgoing_W","outgoing_W"),("field_work_W","field_work_W")):
        r.series["nonlinear_"+name]=np.array([v[key] for v in report["spectrum"]])
    principal=ports[0]
    incoming=incident*p.inner_power_fraction
    # Reflected and transmitted include the outward higher modes on
    # active and passive ports respectively, as for the original TM solve.
    inner=sum(a["inner_W"] for a in ports)
    outer=sum(a["outer_W"] for a in ports)
    outgoing=inner+outer
    through=outer if p.inner_power_fraction==1. else inner if not p.inner_power_fraction else 0.
    s.update(incident=incident,power_setpoint=incident,feed_forward=incident,
             incident_inner=incoming,incident_outer=incident-incoming,out_inner=inner,out_outer=outer,
             transmitted=through,reflected=outgoing-through,net_power=incident-outgoing,
             feed_backward=outgoing,efficiency=s["absorbed"]/incident,
             conductor_loss=sum(v["conductor_loss"] for v in ports),
             dielectric_loss=sum(v["dielectric_loss"] for v in ports),
             nonlinear_harmonic_outgoing_W=report["harmonic_outgoing_W"],
             fundamental_outgoing_W=principal["outgoing"],
             pressure_work_W=report["input_W"],pressure_global_error=report["power_error"],
             linear_residual=max(v["linear_residual"] for v in ports))
    s["em_error"]=(incident-outgoing-s["absorbed"]-s["dielectric_loss"]-s["conductor_loss"])/incident
    volume=system.vol.reshape(-1,system.width).sum(axis=1)
    transfer=float(volume@r.cells["q_em_work"][system.mask])
    s["harmonic_work_error"]=abs(transfer-report["input_W"])/incident
    if s["harmonic_work_error"]>1.e-5:
        raise ArithmeticError("Final Maxwell recovery differs from the converged power")
    s["harmonic_coarse_fraction"]=report["unresolved_drag_fraction"]
    if max(s["nonlinear_coarse_fraction"],s["harmonic_coarse_fraction"])>.01 and "longitudinal_resolution" not in r.warnings:
        r.warnings.append("longitudinal_resolution")
    if report["peak_modulation"]>.2 and "wave_nonlinear" not in r.warnings:
        r.warnings.append("wave_nonlinear")
    audit(r)


def coupled(project, *, progress=None, initial=None, pulse=None, shared=None):
    """Converge transport and the driven harmonic response at fixed incident power.

    A carrier with a prescribed integrated absorption acts as an inner
    transport preconditioner. Each outer step corrects both its total
    plasma power and its heat ratio at every quadrature point. In a pulse
    the old state is invariant through all these corrections.
    """
    from .axis_harmonics import AxisStudy,heating_diagnostics,collect_history,join_history
    from .config import changed
    from .project import Project
    start=perf_counter()
    model=project.model
    p=model.parameters
    carrier=Project(changed(model,dict(wave_response="linear")))
    mesh=carrier.mesh()
    spec=AxisStudy(solver="maxwell",harmonics=p.wave_harmonics)
    if len(mesh.points)>spec.max_nodes:
        raise ValueError("Driven SWP feedback exceeds max_nodes")
    history=[]
    traces={}
    total=0
    if shared is None:shared={}
    shape=previous=seed=None
    damping=.7
    reason="outer_iteration_limit"
    for outer in range(32):
        remaining=p.max_iterations-total
        if remaining<1:
            reason="transport_iteration_limit"
            break
        carrier.set_parameters(max_iterations=remaining)
        def inform(i,stats):
            progress(total+i,dict(stats,nonlinear_pass=outer+1))
        r=carrier._single(initial=initial,heating=shape,progress=inform if progress else None,
                          mesh_override=mesh,pulse=pulse,shared=shared)
        total+=int(r.convergence["iterations"])
        collect_history(traces,r,outer+1)
        record=dict(iterations=r.convergence["iterations"],inner_converged=r.assessment["numerical_converged"],
                    transport_tolerance=carrier.model.parameters.tolerance)
        history.append(record)
        if not record["inner_converged"] or r.convergence["extinct"] or not r.assessment["conservation_passed"]:
            reason="transport_not_converged"
            break
        system=DrivenTM(r,spec)
        # Same load as the linear predictor, at its own (possibly
        # different) generator input. This ratio determines the exact
        # physical heating seen by the inner solve.
        linear=system.linear(r.stats["incident"])
        v=linear[1][1]
        base=.5*EV*system.density*system.nu*(abs(v[:system.n])**2+abs(v[system.n:])**2)
        applied=base.copy() if shape is None else base*shape.reshape(-1,system.width)[system.mask].ravel()
        applied*=r.stats["absorbed"]/(applied@system.vol)
        projection=system.B.T@(applied*system.vol)
        native=r.nodes["q_mw"][system.gas]*np.asarray(mesh.kernel.volumes)
        record["projection_error"]=float(abs(projection-native).sum()/r.stats["absorbed"])
        if record["projection_error"]>1.e-7:
            raise ArithmeticError("The applied quadrature profile disagrees with electron heating")
        response,seed=system.solve(p.microwave_power,seed=seed)
        record["response"]={k:v for k,v in response.items() if k not in ("port_powers","spectrum","newton_trace")}
        if seed is None:
            reason=response["reason"]
            break
        invalid=set(response["warnings"])-{"large_modulation"}
        if invalid:
            reason=sorted(invalid)[0]
            break
        target=system.heating
        if np.any((target>0.) & (base<=0.)):
            reason="zero_carrier_cell"
            break
        difference=(target-applied)*system.vol
        norm=response["absorbed_W"]
        shift=float(.5*abs(difference).sum()/norm)
        mismatch=float(abs(difference.sum())/norm)
        record.update(redistribution_residual=shift,absorbed_residual=mismatch)
        if shape is not None and max(shift,mismatch)<=min(.001,2*p.tolerance):
            reason=None
            r.stats.update(nonlinear_heat_residual=shift,nonlinear_power_error=response["power_error"],
                           nonlinear_field_scale=response["field_scale"],nonlinear_peak_modulation=response["peak_modulation"],
                           nonlinear_discarded=response["discarded_harmonics"],nonlinear_absorbed_W=norm,
                           nonlinear_absorbed_residual=mismatch,**heating_diagnostics(r))
            r.metadata["harmonic_tm"]=dict(response=response,linear_incident_W=r.stats["incident"],
                                            linear_absorbed_W_at_input=linear[3][0]["plasma_work"]*p.microwave_power/r.stats["incident"])
            _publish(r,system,seed,response)
            if not r.assessment["conservation_passed"]:reason="power_balance"
            break
        if previous is not None:
            change=difference-previous
            if change@change>1.e-30:
                damping=float(np.clip(-damping*(previous@change)/(change@change),.1,.85))
        previous=difference
        record["relaxation"]=damping
        desired=applied+damping*(target-applied)
        shape=np.ones((len(mesh.triangles),system.width))
        shape[system.mask]=np.divide(desired,base,out=np.ones_like(base),where=base>0.).reshape(-1,system.width)
        shape=shape.ravel()
        # Small changes in the density profile move a narrow resonance.
        # Tighten the transport tolerance progressively to avoid a spurious
        # two-cycle at the outer heat convergence threshold.
        tol=min(carrier.model.parameters.tolerance,max(.005*p.tolerance,.003*max(shift,mismatch)))
        carrier.set_parameters(microwave_reference="absorbed",microwave_power=float(desired@system.vol),
                               tolerance=max(1.e-10,tol))
        initial=r
    r.model=model.model_copy(deep=True)
    join_history(traces,r,total)
    r.stats.update(iterations=total,nonlinear_passes=len(history),nonlinear_converged=float(reason is None))
    r.metadata["total_seconds"]=perf_counter()-start
    r.metadata["nonlinear_swp"]=dict(history=history,reason=reason,fixed_absorbed_power=False,
        port_response="coupled_maxwell" if reason is None else "incomplete",harmonic_radiation=reason is None)
    r.warnings.append("maxwell_harmonics")
    if reason:
        r.metadata["nonlinear_swp"]["last_predictor"]=dict(incident_W=r.stats.get("incident"),
            absorbed_W=r.stats.get("absorbed"),reference=carrier.model.parameters.microwave_reference)
        r.stats["converged"]=0.
        r.warnings.append("nonlinear_incomplete")
    return r


def analyze(original,source,spec,*,fields=False):
    system=DrivenTM(source,spec)
    incident=source.stats["incident"]*spec.field_scale**2
    linear,seed=system.solve(incident,nonlinear=False,fields=fields)
    actual,_=system.solve(incident,fields=fields,seed=seed)
    out=dict(schema="axis-harmonics-v1",frozen_tm_drive=False,frozen_plasma=True,feedback=False,
             source=original.origin(),source_warnings=original.warnings,carrier_warnings=source.warnings,
             carrier_absorbed_W=source.stats["absorbed"],configuration=spec.model_dump(),
             projection_error=abs(linear["absorbed_W"]/spec.field_scale**2/source.stats["absorbed"]-1.),
             linear=linear,nonlinear=actual,experimentally_validated=False,recommendation_eligible=False)
    if actual["converged"]:
        out["relative_absorption"]=actual["absorbed_W"]/linear["absorbed_W"]-1.
    out["numerically_verified"]=bool(actual["converged"] and not actual["warnings"] and actual["unresolved_drag_fraction"]<=.01
        and out["projection_error"]<1.e-7 and actual.get("fundamental_coarse_fraction",1.)<=.01)
    return out
