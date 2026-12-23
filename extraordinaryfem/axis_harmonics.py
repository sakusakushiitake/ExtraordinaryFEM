"""Axisymmetric nonlinear longitudinal reference with a frozen TM source.

Forcing is extracted from an existing TM solution. The longitudinal electric
field is coupled to the density at every retained harmonic by Poisson's
equation. This local-response experiment does not recompute the ports.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field
from scipy.sparse import bmat, coo_matrix, diags, vstack
from scipy.sparse.linalg import splu

from .chemistry import EV, EPS0, ME
from .config import Strict
from .nonlinear import _require_source
from .refinement import integrals
from .resonance import gradients
from .spectra import drude


class AxisStudy(Strict):
    solver: Literal["electrostatic","maxwell"] = "electrostatic"
    field_scale: float = Field(default=1., gt=0., le=5.)
    harmonics: int = Field(default=3, ge=1, le=7)
    tolerance: float = Field(default=1.e-7, ge=1.e-10, le=.001)
    max_iterations: int = Field(default=80, ge=3, le=400)
    max_nodes: int = Field(default=20000, ge=100, le=120000)


def _samples(z, count):
    """Fourier coefficients in peak-amplitude convention."""
    padded = z.copy()
    padded[1:] *= .5
    return np.fft.irfft(padded, n=count, axis=0, norm="forward")


def _coefficients(y):
    z = np.fft.rfft(y, axis=0, norm="forward")
    z[1:] *= 2.
    return z


class AxisResponse:
    def __init__(self, r, spec):
        _require_source(r)
        mesh = r.mesh
        nodes = np.asarray(mesh.kernel.gas_nodes)
        n = len(nodes)
        if len(mesh.points) > spec.max_nodes:
            raise ValueError("2D harmonic mesh exceeds max_nodes")
        plasma = drude(r)
        if not plasma:
            raise ValueError("A nonempty gas load is required")
        p = r.model.parameters
        self.spec = spec
        self.frequency = p.microwave_frequency
        w = 2*np.pi*self.frequency
        eps = EPS0*r.model.materials[0].epsilon_r
        nc = eps*ME*(w/EV)**2
        self.vref = np.sqrt(EV/ME)
        self.scale_E = ME*w*self.vref/EV
        self.ncrit = nc
        self.omega = w
        self.gas = nodes
        self.count = n
        self.mask = np.flatnonzero(mesh.material == 0)
        self.cells = m = len(self.mask)
        self.phases = max(32, 6*spec.harmonics+4)
        if m*self.phases > 4_000_000:
            raise ValueError("Reduce the mesh or harmonic order for the 2D response")
        self.vol = integrals(mesh)[1][self.mask]
        self.gamma = p.wave_pressure or 3.
        if p.pressure_poles:
            raise ValueError("The nonlinear reference uses a fluid pressure law. Supply a zero-pole TM field.")
        density = np.asarray(plasma["ne"])/nc
        if p.mode == "swp":
            te = r.nodes["Te"][nodes]/r.nodes["ac_inertia"][nodes]
        elif "Te" in plasma:
            te = plasma["Te"]
        elif "drude_effective_Te" in r.nodes:
            te = r.nodes["drude_effective_Te"][nodes]
        else:
            te = np.full(n, p.te_initial)
        if np.any(density <= 0) or np.any(plasma["nu"] <= 0) or np.any(te <= 0):
            raise ValueError("Positive density, damping and temperature are required")
        self.te = np.asarray(te)
        tri = mesh.triangles[self.mask]
        inv = np.full(len(mesh.points), -1)
        inv[nodes] = np.arange(n)
        local = inv[tri]
        pos = mesh.points[tri]
        grad = gradients(pos)
        row = np.repeat(np.arange(m), 3)
        parts = [coo_matrix(((g*self.vref/w).ravel(),(row,local.ravel())),shape=(m,n))
                 for g in (grad[:,:,0],grad[:,:,1])]
        self.G = vstack(parts,format="csr")
        # Exact integral of a P1 function with cylindrical measure. Use the
        # same mass projection and its adjoint in both nonlinear products.
        radii = pos[:,:,0]
        weights = (radii+radii.sum(axis=1)[:,None])/(4.*radii.sum(axis=1)[:,None])
        B = coo_matrix((weights.ravel(),(row,local.ravel())),shape=(m,n)).tocsr()
        self.damping = np.tile(B@plasma["nu"]/w, 2)
        self.cell_n = B@density
        self.C = (diags(1./self.cell_n)@B@diags(density)).tocsr()
        self.mass = (B.T@self.vol)*density
        if np.any(self.mass <= 0.):
            raise ValueError("The gas mesh contains an isolated vertex")
        self.weight = np.tile(self.vol*self.cell_n,2)
        self.adjoint = (diags(1./self.mass)@self.C.T@diags(self.vol*self.cell_n)).tocsr()
        self.S = (self.G.T@diags(self.weight)).tocsr()
        self.M = diags(self.mass)
        self.K = (self.G.T@diags(np.tile(self.vol,2))@self.G).tocsr()
        self.drive = self._applied(r)
        self.factors = [self._factor(h) for h in range(spec.harmonics+1)]

    def _applied(self, r):
        """Project the solved carrier onto the discrete fluid phase space.

        Keep its complex velocity direction and cell-integrated linear
        dissipation. Reconstruct the forcing from that velocity and the
        continuity/Poisson equations of this mesh. Prescribing curl H on
        its own would change the linear absorbed power in the new basis.
        """
        p = r.model.parameters
        fraction = p.inner_power_fraction
        def field(name):
            return (r.cells[name+"_re"]+1j*r.cells[name+"_im"])[self.mask]
        force = -np.r_[field("Er"),field("Ez")]/self.scale_E
        if p.wave_pressure:
            def component(port):
                name = "chi_"+port
                return (r.nodes[name+"_re"]+1j*r.nodes[name+"_im"])[self.gas]
            chi = np.sqrt(r.stats["incident"])*(np.sqrt(fraction)*component("inner")
                  +np.sqrt(1.-fraction)*np.exp(1j*np.deg2rad(p.phase_deg))*component("outer"))
            force -= self.G@chi
        velocity = force/(self.damping+1j)
        shape = velocity.reshape(2,-1)
        norm = np.linalg.norm(shape,axis=0)
        q = r.cells.get("q_tm_carrier", r.cells["q_mw"])[self.mask]
        if not np.isfinite(q).all() or np.any(q<0.) or np.any((q>0.) & (norm==0.)):
            raise ValueError("No usable carrier current direction")
        target = np.sqrt(2.*q/(self.ncrit*EV*self.omega*self.cell_n*self.damping[:self.cells]))
        shape *= np.divide(target,norm,out=np.zeros_like(norm),where=norm>0.)
        self.linear_velocity = velocity
        delta = (self.S@velocity)/(1j*self.mass)
        phi = np.zeros(len(delta),complex)
        rhs = -self.mass*delta
        phi[1:] = splu(self.K[1:,1:].tocsc().astype(complex)).solve(rhs[1:])
        return (self.damping+1j)*velocity-self.G@(phi-self.gamma*self.te*delta)

    def _factor(self,h):
        # i*h*M*d - S*v = S*(d*v), M*d + K*phi = 0.
        # The integrated continuity equation follows from Poisson neutrality.
        # Replace only that redundant row with a potential gauge.
        inv = 1./(self.damping+1j*h)
        A = self.S@diags(inv)@self.G
        system = bmat([[1j*h*self.M+A@diags(self.gamma*self.te), -A],
                       [self.M, self.K]],format="lil")
        system.rows[0] = [self.count]
        system.data[0] = [1.]
        return splu(system.tocsc())

    def _products(self,d,u):
        delta = _samples(d,self.phases)
        if not np.isfinite(delta).all() or delta.min() <= -.98:
            raise ArithmeticError("density_limit")
        velocity = _samples(u,self.phases)
        kinetic = .5*(velocity[:,:self.cells]**2+velocity[:,self.cells:]**2)
        cell = (self.C@delta.T).T
        flux = np.tile(cell,(1,2))*velocity
        exponent = self.gamma-1.
        enthalpy = (np.log1p(delta) if abs(exponent) < 1.e-12 else
                    np.expm1(exponent*np.log1p(delta))/exponent)
        energy = (self.adjoint@kinetic.T).T+self.gamma*self.te*(enthalpy-delta)
        return _coefficients(energy), _coefficients(flux), delta, velocity, cell

    def _solve(self, scale, energy, flux):
        d = np.empty((len(self.factors),self.count),complex)
        u = np.empty((len(self.factors),2*self.cells),complex)
        potential = np.empty_like(d)
        for h, factor in enumerate(self.factors):
            inverse = 1./(self.damping+1j*h)
            accel = -(self.G@energy[h])
            if h == 1:
                accel += scale*self.drive
            rhs = np.zeros(2*self.count,complex)
            rhs[:self.count] = self.S@(inverse*accel+flux[h])
            rhs[0] = 0.
            answer = factor.solve(rhs)
            d[h], potential[h] = answer[:self.count], answer[self.count:]
            u[h] = inverse*(accel+self.G@(potential[h]-self.gamma*self.te*d[h]))
        return d, u, potential

    def solve(self, *, nonlinear=True, fields=False, seed=None):
        order = len(self.factors)
        scale = self.spec.field_scale
        zero = np.zeros((order,self.count),complex)
        zflux = np.zeros((order,2*self.cells),complex)
        d,u,phi = self._solve(scale,zero,zflux) if seed is None else seed
        stats = dict(nonlinear=nonlinear, converged=False, warnings=[], field_scale=scale,
                     cells=self.cells, gas_nodes=self.count)
        if nonlinear:
            for i in range(1,self.spec.max_iterations+1):
                try:
                    en,flux,_,_,_ = self._products(d,u)
                except ArithmeticError as e:
                    return stats | dict(reason=str(e)), None
                nd,nu,npot = self._solve(scale,en,flux)
                residual = max(np.linalg.norm(nd-d)/max(np.linalg.norm(nd),1.e-20),
                               np.linalg.norm(nu-u)/max(np.linalg.norm(nu),1.e-20))
                stats.update(residual=float(residual),iterations=i)
                if not np.isfinite(residual):
                    return stats | dict(reason="nonfinite_iteration"), None
                if residual <= self.spec.tolerance:
                    d,u,phi = nd,nu,npot
                    break
                d,u,phi = (a+.55*(b-a) for a,b in zip((d,u,phi),(nd,nu,npot)))
            else:
                return stats | dict(reason="iteration_limit"), None
            try:
                en,flux,delta,velocity,cell = self._products(d,u)
            except ArithmeticError as e:
                return stats | dict(reason=str(e)), None
        else:
            delta = _samples(d,self.phases)
            velocity = _samples(u,self.phases)
            cell = np.zeros((self.phases,self.cells))
            en,flux = zero,zflux
        current = (1.+np.tile(cell,(1,2)))*velocity
        work = (np.mean(current*_samples(np.stack((np.zeros_like(self.drive),self.drive*scale)),
                                         self.phases),axis=0)*self.weight)
        drag = np.mean(current*velocity,axis=0)*self.damping*self.weight
        watt = self.ncrit*EV*self.omega
        power = float(watt*work.sum())
        heat = float(watt*drag.sum())
        # Parseval for the *particle flux* times the velocity. The density
        # modulation mixes harmonics, so a velocity-squared spectrum would
        # not recover the dissipated power. Terms are signed, in peak
        # convention (DC has no factor of 1/2).
        harmonics = _coefficients(current)[:order]
        drag_W = watt*((harmonics*u.conj()).real @ (self.weight*self.damping))
        drag_W[1:] *= .5
        if not np.isclose(drag_W.sum(),heat,rtol=1.e-10,atol=1.e-20):
            raise ArithmeticError("Harmonic work does not sum to the time-domain dissipation")
        errors = []
        for h in range(order):
            residual = 1j*h*self.mass*d[h]-self.S@(u[h]+flux[h])
            errors.append(np.linalg.norm(residual))
        # Residual of the omitted momentum and continuity harmonics.
        excess = 0.
        if nonlinear:
            omitted = self.G@en[order:].T
            ratio_k = np.linalg.norm(omitted)/max(np.linalg.norm(scale*self.drive), 1.e-20)
            ratio_n = np.linalg.norm(self.S@flux[order:].T)/max(np.linalg.norm(self.mass*d[1]),1.e-20)
            excess = float(max(ratio_k,ratio_n))
        peak = float(np.max(abs(delta)))
        stats.update(converged=True, input_W=power, absorbed_W=heat,
                     power_error=abs(heat-power)/max(heat,abs(power),1.e-30),
                     peak_modulation=peak, min_density_ratio=float(1.+delta.min()),
                     peak_dc_fraction=float(np.abs(d[0]).max()),
                     discarded_harmonics=excess,
                     continuity_residual=float(max(errors)/max(np.linalg.norm(self.mass*d[1]),1.e-20)),
                     charge_error=float(np.abs(d@self.mass).max()/self.mass.sum()),
                     spectrum=[dict(order=h, drag_W=float(drag_W[h]),induced_field_peak_v_m=float(np.linalg.norm(
                         (self.G@phi[h]).reshape(2,-1),axis=0).max()*self.scale_E),
                                    density_peak_fraction=float(np.abs(d[h]).max())) for h in range(order)])
        for key, check in (("power_balance",stats["power_error"]>.005),
                           ("charge_balance",stats["charge_error"]>1.e-9 or stats["continuity_residual"]>1.e-5),
                           ("harmonic_truncation",excess>.01),("large_modulation",peak>.2)):
            if check:
                stats["warnings"].append(key)
        if fields:
            stats["fields"] = dict(gas_nodes=self.gas.tolist(), gas_cells=self.mask.tolist(),
                dc_density_fraction=d[0].real.tolist(), first_density_fraction=np.abs(d[1]).tolist(),
                fundamental_field_v_m=(np.linalg.norm((self.G@phi[1]-scale*self.drive).reshape(2,-1),
                                                       axis=0)*self.scale_E).tolist(),
                heat_w_m3=(watt*drag.reshape(2,-1).sum(axis=0)/self.vol).tolist())
        return stats, (d,u,phi)


def analyze(result,spec,*,fields=False):
    original = result
    _require_source(original)
    if result.model.parameters.wave_response=="maxwell":
        result=result.wave_solution()
    if not result.model.parameters.wave_pressure:
        result = result.wave_solution(wave_pressure=3.,pressure_poles=0,tm_basis="radial")
    if spec.solver=="maxwell":
        from .harmonic_tm import analyze as driven
        return driven(original,result,spec,fields=fields)
    system = AxisResponse(result,spec)
    linear,_ = system.solve(nonlinear=False, fields=fields)
    actual,_ = system.solve(fields=fields)
    out = dict(schema="axis-harmonics-v1", frozen_tm_drive=True, feedback=False,
               source=original.origin(), source_warnings=original.warnings,
               carrier_warnings=result.warnings, carrier_absorbed_W=result.stats["absorbed"],
               projection_error=abs(linear["absorbed_W"]/spec.field_scale**2/result.stats["absorbed"]-1.),
               configuration=spec.model_dump(), linear=linear, nonlinear=actual,
               experimentally_validated=False, recommendation_eligible=False)
    if actual["converged"] and linear["absorbed_W"] > 0.:
        out["relative_absorption"] = actual["absorbed_W"]/linear["absorbed_W"]-1.
    return out


def at_absorbed_power(system, target, *, continuation=True):
    """Adjust the applied carrier amplitude, without scaling the harmonics.

    A linear initial iterate can violate the density bound even when the
    nonlinear branch at the required absorbed power is regular. Retreat to
    a resolved smaller drive, then continue in log power. Failed iterates
    never seed a new amplitude or count as a delivered heating profile.
    """
    if not np.isfinite(target) or target<=0:
        raise ValueError("Expected positive finite absorbed power")
    factor = system.spec.field_scale
    seed = None
    attempts = []
    accepted = []
    recovering = False
    try:
        for i in range(16 if continuation else 12):
            scale=system.spec.field_scale
            report, trial = system.solve(fields=True, seed=seed)
            attempts.append({k:report[k] for k in ("field_scale","iterations","absorbed_W","reason",
                             "min_density_ratio") if k in report})
            if not report["converged"]:
                if not continuation or report.get("reason") not in ("density_limit","iteration_limit"):
                    return report|dict(amplitude_history=attempts), None
                recovering=True
                # Bisect the *drive*, keeping all state variables from the
                # last admissible solution. Do not clip any densities.
                anchor=accepted[-1][0] if accepted else 0.
                scale=.5*(anchor+scale)
                if abs(scale-anchor)<factor/1024:
                    return report|dict(amplitude_history=attempts), None
                system.spec.field_scale=scale
                continue
            seed=trial
            ratio = report["absorbed_W"]/target
            if not np.isfinite(ratio) or ratio <= 0.:
                return dict(converged=False,reason="zero_nonlinear_absorption",amplitude_history=attempts),None
            if abs(ratio-1.) < 1.e-5:
                report.update(amplitude_iterations=i+1,amplitude_continued=recovering)
                if recovering:
                    report["amplitude_history"]=attempts
                return report, seed
            if continuation and i>=8:
                recovering=True
            step=-.5*np.log(ratio)
            if recovering:
                if accepted:
                    s0,p0=accepted[-1]
                    if abs(scale-s0)>1.e-12*factor:
                        slope=np.log(ratio/p0)/np.log(scale/s0)
                        if .5<slope<8.:
                            step=-np.log(ratio)/slope
                step=float(np.clip(step,-np.log(1.5),np.log(1.5)))
            accepted.append((scale,ratio))
            proposed=scale*np.exp(step) if recovering else scale/np.sqrt(ratio)
            if not 0.<proposed<=5.:
                break
            system.spec.field_scale=proposed
        return dict(converged=False,reason="amplitude_iteration_limit",amplitude_history=attempts),None
    finally:
        system.spec.field_scale = factor


def heating_diagnostics(result):
    """Contrast applied heat with the TM carrier on the *same* plasma.

    The resolution mask uses the carrier wavelength only. It does not
    certify the shorter longitudinal wavelengths at higher harmonics.
    """
    cells=result.cells
    vol=integrals(result.mesh)[1]
    base=vol*cells["q_tm_carrier"]
    power=vol*cells["q_mw"]
    coarse=cells["longitudinal_step"]>np.pi/5
    total=power.sum()
    if total<=0 or not np.isclose(total,base.sum(),atol=0.,rtol=1.e-8):
        raise ArithmeticError("Nonlinear and TM heating integrals must agree")
    return dict(nonlinear_coarse_fraction=float(power[coarse].sum()/total),
                nonlinear_heat_shift=float(.5*abs(power-base).sum()/total))


def collect_history(data,r,outer):
    """Final energy-only corrections consume budget but have no full residual row."""
    n=len(r.series.get("history_residual",()))
    data.setdefault("final_energy_corrections",[]).append(int(r.stats.get("final_energy_corrections",0)))
    for k,v in r.series.items():
        if k.startswith("history_") and len(v)==n:
            data.setdefault(k,[]).append(v)
    data.setdefault("history_nonlinear_pass",[]).append(np.full(n,float(outer)))


def join_history(data,r,total):
    r.stats["final_energy_corrections"]=sum(data.pop("final_energy_corrections"))
    rows=sum(map(len,data["history_nonlinear_pass"]))
    r.stats["outer_iterations"]=rows
    if rows+r.stats["final_energy_corrections"]>total:
        raise ArithmeticError("Inconsistent nonlinear iteration budget")
    for k,parts in data.items():
        if sum(map(len,parts))==rows:
            r.series[k]=np.concatenate(parts)
        else:
            r.series.pop(k,None)


def coupled(project, progress=None, initial=None, *, pulse=None, shared=None, amplitude_continuation=True):
    """Iterate nonlinear heating and the complete steady SWP transport system.

    The gas state determines a new linear TM carrier at every inner iteration.
    Keep the ratio of nonlinear to carrier heat fixed within that solve. Recompute
    the ratio on the converged state and verify it against the applied cell load.
    """
    import time
    from .project import Project
    from .config import changed
    start = time.perf_counter()
    model = project.model
    p = model.parameters
    if p.wave_response=="maxwell":
        from .harmonic_tm import coupled as maxwell
        return maxwell(project,progress=progress,initial=initial,pulse=pulse,shared=shared)
    carrier = Project(changed(model, dict(wave_response="linear")))
    mesh = carrier.mesh()
    if len(mesh.points) > 20000:
        raise ValueError("Nonlinear SWP feedback supports at most 20000 mesh nodes")
    total = 0
    history = []
    traces = {}
    if shared is None:
        shared = {}
    shape = None
    reason = "outer_iteration_limit"
    previous = None
    relaxation = .65
    for iteration in range(24):
        remaining = p.max_iterations-total
        if remaining < 1:
            reason = "transport_iteration_limit"
            break
        carrier.set_parameters(max_iterations=remaining)

        def monitor(i, stats):
            progress(i+total, dict(stats, nonlinear_pass=iteration+1))

        r = carrier._single(progress=monitor if progress else None, initial=initial, heating=shape, pulse=pulse,
                            shared=shared, mesh_override=mesh)
        total += int(r.convergence["iterations"])
        collect_history(traces,r,iteration+1)
        item = dict(iterations=r.convergence["iterations"], inner_converged=r.assessment["numerical_converged"])
        history.append(item)
        if not item["inner_converged"] or r.convergence["extinct"] or not r.assessment["conservation_passed"]:
            reason = "transport_not_converged"
            break
        if shape is not None and "q_tm_carrier" not in r.cells:
            raise RuntimeError("Rebuild the native module for nonlinear SWP feedback")
        system = AxisResponse(r, AxisStudy(harmonics=p.wave_harmonics))
        response, solution = at_absorbed_power(system,p.microwave_power,continuation=amplitude_continuation)
        item["response"] = {k:v for k,v in response.items() if k not in ("fields","spectrum")}
        if solution is None:
            reason = response["reason"]
            break
        invalid = set(response["warnings"])-{"large_modulation"}
        if invalid:
            reason = sorted(invalid)[0]
            break
        target = np.asarray(response["fields"]["heat_w_m3"])
        base = r.cells.get("q_tm_carrier",r.cells["q_mw"])[system.mask]
        applied = r.cells["q_mw"][system.mask]
        if np.any((target>0.) & (base<=0.)):
            reason = "zero_carrier_cell"
            break
        difference = (target-applied)*system.vol
        mismatch = float(.5*abs(difference).sum()/p.microwave_power)
        item["redistribution_residual"] = mismatch
        if shape is not None and mismatch <= min(.001, 2*p.tolerance):
            reason = None
            r.stats.update(nonlinear_heat_residual=mismatch, nonlinear_power_error=response["power_error"],
                           nonlinear_field_scale=response["field_scale"],
                           nonlinear_peak_modulation=response["peak_modulation"],
                           nonlinear_discarded=response["discarded_harmonics"],
                           nonlinear_absorbed_W=response["absorbed_W"],**heating_diagnostics(r))
            if r.stats["nonlinear_coarse_fraction"]>.01 and "longitudinal_resolution" not in r.warnings:
                r.warnings.append("longitudinal_resolution")
            d = solution[0]
            for k in range(min(4,len(d))):
                values = np.zeros(len(mesh.points))
                values[system.gas] = d[0].real if k == 0 else abs(d[k])
                r.nodes["wave_density_dc" if k == 0 else f"wave_density_h{k}"] = values
            r.series["nonlinear_density_peak"] = np.array([s["density_peak_fraction"]
                                                           for s in response["spectrum"]])
            r.series["nonlinear_drag_W"] = np.array([s["drag_W"] for s in response["spectrum"]])
            break
        weights = np.divide(target,base,out=np.ones_like(target),where=base>0.)
        if previous is not None:
            # Aitken relaxation on integrated cell powers. Alternating
            # corrections near resonance can otherwise form a two-cycle.
            change = difference-previous
            if change@change > 1.e-30:
                relaxation = float(np.clip(-relaxation*(previous@change)/(change@change),.08,.85))
        previous = difference
        item["relaxation"] = relaxation
        old = np.divide(applied,base,out=np.ones_like(base),where=base>0.)
        shape = np.ones(len(mesh.triangles))
        shape[system.mask] = old+relaxation*(weights-old)
        initial = r
    r.model = model.model_copy(deep=True)
    join_history(traces,r,total)
    r.stats["iterations"] = total
    r.stats["nonlinear_passes"] = len(history)
    r.stats["nonlinear_converged"] = float(reason is None)
    r.metadata["total_seconds"] = time.perf_counter()-start
    r.metadata["nonlinear_swp"] = dict(history=history, reason=reason, fixed_absorbed_power=True,
                                       port_response="linear_carrier", harmonic_radiation=False)
    r.warnings.append("nonlinear_swp")
    if reason:
        r.stats["converged"] = 0.
        r.warnings.append("nonlinear_incomplete")
    return r
