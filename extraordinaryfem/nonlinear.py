"""Planar, warm-electron longitudinal response near a critical layer.

The numerical coordinate is the initial electron sheet position divided
by the layer length. Time is omega*t. Sheets are pinned at the two ends.
See docs/phase6.md for the equilibrium, drive and normalization.
"""
from __future__ import annotations

from typing import Literal
import math
import numpy as np
from pydantic import Field, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve

from .chemistry import EV, EPS0, ME
from .config import Strict


class Layer(Strict):
    frequency_hz: float = Field(default=915e6, gt=0, le=1.e11)
    length_m: float = Field(default=.002, gt=0, le=1.)
    te_ev: float = Field(default=3., gt=0, le=1.e3)
    nu_s: float = Field(default=8.e8, gt=0)
    epsilon_r: float = Field(default=1., gt=0)
    density_ratio: float = Field(default=1., gt=0)
    density_span: float = Field(default=1., ge=0)
    gamma: Literal[1, 3] = 3
    drive_v_m: float = Field(default=100., ge=0., le=1.e10, description="Peak imposed electric field, V/m")
    drive_shape: Literal["uniform", "sine"] = "uniform"
    cells: int = Field(default=64, ge=8, le=1024)
    harmonics: int = Field(default=3, ge=1, le=31)
    phases: int = Field(default=64, ge=16, le=512)

    @model_validator(mode="after")
    def valid(self):
        if self.density_ratio <= .5*self.density_span:
            raise ValueError("The equilibrium density must be positive everywhere")
        if self.phases < 4*self.harmonics+4:
            raise ValueError("Increase phase quadrature for this harmonic order")
        if self.cells*(2*self.harmonics+1)**2 > 1024*31**2:
            raise ValueError("Reduce cells or harmonics for the tangent matrix budget")
        return self

    @property
    def omega(self):
        return 2.*math.pi*self.frequency_hz

    @property
    def ncrit(self):
        return self.epsilon_r*EPS0*ME*(self.omega/EV)**2

    def solve(self, *, method: Literal["linear", "balance", "time"]="balance",
              max_cycles=160, tolerance=1e-8):
        """Solve an independent local problem. No state is written to a chamber."""
        return _Sheets(self).solve(method, max_cycles, tolerance)

    def kinetic(self, *, velocity_bins=96, vmax=7., max_cycles=200, tolerance=1.e-7,
                max_steps=500000, distribution=False):
        """Specular 1D1V Vlasov-Poisson, number-conserving BGK bath at te_ev.

        The kinetic calculation does not use the fluid pressure coefficient.
        Last-cycle data are diagnostic only if convergence or power checks fail.
        """
        from . import _core
        vth = math.sqrt(EV*self.te_ev/ME)
        result = _core.longitudinal_kinetic(dict(
            cells=self.cells, velocity_bins=velocity_bins, vmax=vmax, cycles=max_cycles,
            phases=self.phases, max_steps=max_steps, speed=vth/(self.omega*self.length_m),
            drive=EV*self.drive_v_m/(ME*self.omega*vth), mean=self.density_ratio,
            gradient=self.density_span, damping=self.nu_s/self.omega, tolerance=tolerance,
            sine=float(self.drive_shape == "sine")))
        scale = self.ncrit*ME*vth**2*self.omega*self.length_m
        power, heat = (float(result[k][-1]*scale) for k in ("input", "heat"))
        zero = self.drive_v_m == 0.
        balance = abs(power-heat)/max(abs(power), abs(heat), 1e-12*scale)
        x = (np.arange(self.cells)+.5)/self.cells-.5
        n = self.density_ratio+x*self.density_span
        field = result["field"].reshape(self.phases, -1)*(ME*self.omega**2*self.length_m/EV)
        density = result["density"].reshape(self.phases, -1)/n-1.
        phase = np.arange(self.phases)*2*np.pi/self.phases
        spectrum = []
        for k in range(self.harmonics+1):
            factors = np.exp(-1j*k*phase)*(2. if k else 1.)/self.phases
            spectrum.append(dict(order=k, field_peak_v_m=float(abs(factors@field).max()),
                                 density_peak_fraction=float(abs(factors@density).max())))
        warnings = []
        if not result["converged"][0]:
            warnings.append("cycle_limit")
        if result["tail"][0] > 1.e-6:
            warnings.append("velocity_boundary")
        if result["charge"][0] > 1.e-9:
            warnings.append("particle_balance")
        if (not zero and (balance > .02 or power <= 0.)) or (zero and abs(heat) > 1e-10*scale):
            warnings.append("kinetic_energy_balance")
        out = dict(method="vlasov_bgk", layer=self.model_dump(), velocity_bins=velocity_bins,
                   vmax=vmax, warnings=warnings, converged=bool(result["converged"][0]),
                   cycles=len(result["history"]), cycle_error=float(result["history"][-1]),
                   steps=int(result["steps"][0]), input_w_m2=power, bath_w_m2=heat,
                   particle_error=float(result["charge"][0]), power_error=balance,
                   velocity_tail=float(result["tail"][0]), harmonics=spectrum,
                   experimentally_validated=False, recommendation_eligible=False,
                   profile=dict(x_m=(x*self.length_m).tolist(), density_dc_fraction=density.mean(axis=0).tolist(),
                                field_dc_v_m=field.mean(axis=0).tolist()))
        if distribution:
            out["velocity_m_s"] = (vth*result["velocity"]).tolist()
            out["density_per_bin_m3"] = (self.ncrit*result["distribution"].reshape(self.cells,-1)).tolist()
        return out

    def compare(self, *, time_reference=True, max_cycles=160):
        """Convergence and power checks, independent of physical applicability."""
        def modified(**changes):
            return Layer.model_validate(self.model_dump() | changes)

        if self.cells > 512 or self.harmonics > 29:
            raise ValueError("Reserve room to double cells and add two harmonics")
        data = {"linear": self.solve(method="linear"), "balance": self.solve(),
                "fine": modified(cells=2*self.cells).solve(),
                "higher": modified(harmonics=self.harmonics+2,
                                   phases=max(self.phases, 4*self.harmonics+12)).solve()}
        if time_reference:
            data["time"] = self.solve(method="time", max_cycles=max_cycles)
        checks = {}
        for name, row in data.items():
            checks[name+"_balance"] = bool(row["converged"] and row.get("power_error", 1.) <= .005
                                           and row.get("particle_error", 1.) <= 1.e-10)
        ref = data["balance"]
        comparisons = {}
        if ref["converged"]:
            for name, row in data.items():
                if name == "balance" or not row["converged"]:
                    continue
                a, b = ref["profile"], row["profile"]
                x = np.array(a["x_m"])
                y = np.interp(x, b["x_m"], b["field_1_peak_v_m"])
                diff = np.linalg.norm(y-a["field_1_peak_v_m"])/max(np.linalg.norm(y), 1.e-30)
                power = (ref["absorbed_w_m2"]-row["absorbed_w_m2"])/max(row["absorbed_w_m2"], 1.e-30)
                comparisons[name] = dict(relative_power=power, field_1_l2=float(diff))
                if name != "linear":
                    checks[name+"_agreement"] = bool(abs(power) <= .02 and diff <= .05)
        checks["harmonic_residual"] = all(data[k].get("full_residual", 1.) <= .01
                                            for k in ("balance", "fine", "higher"))
        checks["time_reference"] = bool(time_reference)
        return dict(solutions=data, checks=checks, comparison=comparisons,
                    numerically_verified=all(checks.values()), experimentally_validated=False,
                    recommendation_eligible=False)


class _CompressionError(RuntimeError):
    pass


def _basis(order, count):
    phase = np.arange(count)*2.*np.pi/count
    k = np.arange(1, order+1)
    c = np.cos(phase[:, None]*k)
    s = np.sin(phase[:, None]*k)
    b = np.column_stack((np.ones(count), c, s))
    first = np.column_stack((np.zeros(count), -s*k, c*k))
    second = np.column_stack((np.zeros(count), -c*k**2, -s*k**2))
    project = b.T*(2./count)
    project[0] *= .5
    return phase, b, first, second, project


class _Sheets:
    def __init__(self, layer):
        self.l = layer
        self.h = 1./layer.cells
        self.x = np.linspace(-.5, .5, layer.cells+1)
        self.a = self.x[1:-1]
        self.g = layer.density_span
        self.n = layer.density_ratio+self.g*self.a
        self.faces = layer.density_ratio+self.g*(self.x[1:]+self.x[:-1])*.5
        self.speed = layer.omega*layer.length_m
        self.field = ME*layer.omega*self.speed/EV
        self.beta = layer.te_ev*EV/(ME*self.speed**2)
        self.damping = layer.nu_s/layer.omega
        self.shape = np.ones_like(self.n) if layer.drive_shape == "uniform" else np.cos(np.pi*self.a)
        self.force = -layer.drive_v_m/self.field*self.shape
        self.theta, self.B, self.D, self.D2, self.P = _basis(layer.harmonics, layer.phases)
        self.k = self.B.shape[1]
        self.zero = np.zeros((len(self.a), self.k))

    def _geometry(self, u):
        # u: internal sheets x time. No density clipping or crossing sheets.
        stretch = 1.+np.diff(u, axis=0, prepend=0., append=0.)/self.h
        if not np.isfinite(stretch).all() or stretch.min() <= .02:
            raise _CompressionError("sheet_compression")
        return stretch

    def _restoring(self, u, stretch):
        # Exact electrostatic restoring force plus adiabatic pressure and
        # the equilibrium force evaluated at the *displaced* sheet position.
        n = self.n[:, None]
        pressure = self.faces[:, None]*(stretch**(-self.l.gamma)-1.)
        return (n+.5*self.g*u)*u + self.beta*(np.diff(pressure, axis=0)/self.h
                  +self.g**2*u/(n+self.g*u))/n

    def _linear_force(self, u):
        n = self.n[:, None]
        pressure = -self.l.gamma*self.faces[:, None]*np.diff(u, axis=0, prepend=0., append=0.)/self.h
        return n*u+self.beta*(np.diff(pressure, axis=0)/self.h+self.g**2*u/n)/n

    def _system(self, coeff, amplitude, tangent=False):
        u = coeff@self.B.T
        stretch = self._geometry(u)
        total = (coeff@(self.D2+self.damping*self.D).T+self._restoring(u, stretch)
                 -amplitude*self.force[:, None]*self.B[:, 1])
        residual = total@self.P.T
        if not tangent:
            return residual, total
        stiff = self.beta*self.l.gamma/self.h**2*self.faces[:, None]*stretch**(-self.l.gamma-1)
        n = self.n[:, None]
        moved = n+self.g*u
        diag = moved+self.beta*self.g**2/moved**2+(stiff[1:]+stiff[:-1])/n

        def project(values):
            return (values[:, None, :]*self.P)@self.B

        blocks = project(diag)+self.P@(self.D2+self.damping*self.D)
        links = project(-stiff[1:-1])
        size = len(self.n)
        # Only adjacent sheets interact. The phase coupling is dense
        # within each block, including the static displacement equation.
        i = np.arange(size)
        row = np.r_[i, i[1:], i[:-1]]
        col = np.r_[i, i[:-1], i[1:]]
        order = np.argsort(row, kind="stable")
        indptr = np.r_[0, np.cumsum(np.bincount(row))]
        values = np.concatenate((blocks, links/n[1:, :, None], links/n[:-1, :, None]))
        jac = bsr_matrix((values[order], col[order], indptr),
                         shape=(coeff.size, coeff.size)).tocsc()
        return residual, jac

    def _newton(self, start, amplitude, tolerance):
        z = start
        scale = max(np.linalg.norm(self.force)*amplitude, 1.e-15)
        for it in range(32):
            residual, jac = self._system(z, amplitude, True)
            norm = np.linalg.norm(residual)
            if norm/scale < tolerance:
                return z, it
            step = spsolve(jac, -residual.ravel()).reshape(z.shape)
            for attempt in range(14):
                trial = z+step*(.5**attempt)
                try:
                    new = self._system(trial, amplitude)[0]
                except _CompressionError:
                    continue
                if np.linalg.norm(new) < norm:
                    z = trial
                    break
            else:
                raise _CompressionError("no_admissible_descent")
        raise _CompressionError("newton_limit")

    def _balance(self, tolerance):
        z = self.zero
        amplitude, step, count = 0., 1., 0
        attempts = []
        for _ in range(48):
            target = min(1., amplitude+step)
            try:
                trial, its = self._newton(z, target, tolerance)
            except _CompressionError as exc:
                attempts.append(dict(fraction=target, rejected=str(exc)))
                step *= .5
                if step < 1./2048:
                    break
                continue
            z = trial
            attempts.append(dict(fraction=target, iterations=its))
            amplitude = target
            count += its
            if amplitude == 1.:
                return z, dict(iterations=count, continuation=attempts)
            step *= 1.5
        return None, dict(reason="continuation_incomplete", reached=amplitude, continuation=attempts)

    def _march(self, max_cycles, tolerance):
        # Independently integrate the first-order displacement and velocity
        # system. No harmonic coefficients seed the time-domain calculation.
        from scipy.integrate import solve_ivp
        size = len(self.n)
        y = np.zeros(2*size)
        n, g = self.n, self.g
        omega_max = np.sqrt(n.max()+self.beta*(g/n.min())**2+
                            4.*self.beta*self.l.gamma/self.h**2)
        max_step = min(2.*np.pi/32, 1.5/(omega_max+self.damping))
        if 2*np.pi*max_cycles/max_step > 2.e6:
            raise ValueError("Time integration exceeds the step budget")
        scale = max(np.linalg.norm(self.force), 1.e-15)
        ends = np.r_[self.theta, 2.*np.pi]
        periods = 0
        evaluations = 0

        def rhs(t, state):
            x, v = state[:size], state[size:]
            # Direct pressure and static force, algebraically equivalent to
            # the rest-state subtracted finite-volume harmonic residual.
            J = self._geometry(x)
            pressure = self.faces*J**(-self.l.gamma)
            force = (self.force*math.cos(t)-self.damping*v-(n+.5*g*x)*x
                     +self.beta*(g/(n+g*x)-np.diff(pressure)/(self.h*n)))
            return np.r_[v, force]

        for j in range(max_cycles):
            sol = solve_ivp(rhs, (0., 2.*np.pi), y, method="DOP853", t_eval=ends,
                            max_step=max_step, rtol=min(2e-9, tolerance*.1),
                            atol=max(1e-18, min(1.e-11, scale*tolerance*.001)))
            evaluations += sol.nfev
            if not sol.success or evaluations > 3000000:
                return None, dict(reason="integration_failed", evaluations=evaluations)
            change = np.linalg.norm(sol.y[:, -1]-y)/max(np.linalg.norm(sol.y[:, -1]), 1.e-9*scale)
            y = sol.y[:, -1]
            periods = periods+1 if change < tolerance else 0
            if periods == 3:
                return (sol.y[:size, :-1], sol.y[size:, :-1]), dict(
                    cycles=j+1, cycle_error=float(change), evaluations=evaluations)
        return None, dict(reason="cycle_limit", cycle_error=float(change), cycles=max_cycles)

    def solve(self, method, max_cycles, tolerance):
        if method not in ("linear", "balance", "time"):
            raise ValueError("Unknown layer method")
        if not 1.e-12 <= tolerance <= .001 or not isinstance(max_cycles, int) or not 3 <= max_cycles <= 2000:
            raise ValueError("Invalid cycle limit or tolerance")
        out = dict(method=method, layer=self.l.model_dump(), recommendation_eligible=False,
                   experimentally_validated=False, converged=False, warnings=[])
        try:
            if self.l.drive_v_m == 0:
                u = v = np.zeros((len(self.n), self.l.phases))
                out.update(zero_drive=True)
            elif method == "time":
                solution, info = self._march(max_cycles, tolerance)
                out.update(info)
                if solution is None:
                    return out
                u, v = solution
            else:
                if method == "linear":
                    residual, jac = self._system(self.zero, 1., True)
                    z = spsolve(jac, -residual.ravel()).reshape(self.zero.shape)
                else:
                    z, info = self._balance(tolerance)
                    out.update(info)
                    if z is None:
                        return out
                u, v = z@self.B.T, z@self.D.T
                total = z@(self.D2+self.damping*self.D).T-self.force[:, None]*self.B[:, 1]
                total += self._linear_force(u) if method == "linear" else self._restoring(u, self._geometry(u))
                scale = max(np.linalg.norm(self.force), 1.e-30)
                out.update(projected_residual=float(np.linalg.norm(total@self.P.T)/scale),
                           full_residual=float(np.linalg.norm(total)*math.sqrt(2./self.l.phases)/scale))
                if out["full_residual"] > .01:
                    out["warnings"].append("harmonic_truncation")
            out.update(self._diagnostics(u, v, method == "linear"))
        except _CompressionError as exc:
            out["reason"] = str(exc)
            return out
        if out["min_stretch"] < .5:
            out["warnings"].append("strong_compression")
        if out["power_error"] > .005:
            out["warnings"].append("power_balance")
        out["converged"] = True
        return out

    def _diagnostics(self, u, v, linear):
        J = 1.+np.diff(u, axis=0, prepend=0., append=0.)/self.h
        if not linear:
            self._geometry(u)
        # Conservative projection to a fixed Eulerian grid. Integrate the
        # initial density between inverse-map coordinates, not sampled peaks.
        if linear:
            mass = np.zeros_like(u)
            mass[:] = self.n[:, None]*u
        else:
            mass = np.empty_like(u)
            for j in range(self.l.phases):
                labels = PchipInterpolator(np.r_[-.5, self.a+u[:, j], .5], self.x)(self.a)
                mass[:, j] = (self.a-labels)*(self.l.density_ratio+.5*self.g*(self.a+labels))
        density_delta = -np.diff(mass, axis=0, prepend=0., append=0.)/self.h
        # Integrated self-field (positive for displaced electrons).
        self_E = self.field*mass
        total_E = self_E+self.shape[:, None]*self.l.drive_v_m*np.cos(self.theta)
        v_si = self.speed*v
        weight = self.n*self.l.ncrit*self.l.length_m*self.h
        losses = ME*self.l.nu_s*weight
        heat = float(losses@np.mean(v_si**2, axis=1))
        power = float(-EV*self.l.drive_v_m*(weight*self.shape)@(v_si@np.cos(self.theta))/self.l.phases)
        fundamental = (total_E@self.P.T)[:, [1, 1+self.l.harmonics]]
        # Perturbative ponderomotive diagnostic; never fed back a second time.
        grad = np.gradient(np.sum(fundamental**2, axis=1), self.h*self.l.length_m)
        fp = -EV**2*grad/(4.*ME*(self.l.omega**2+self.l.nu_s**2))
        spectrum = []
        for k in range(self.l.harmonics+1):
            def component(data):
                multiplier = (2. if k else 1.)/self.l.phases
                return multiplier*(data@np.exp(-1j*k*self.theta))
            field = component(self_E)
            density = component(density_delta)
            vel = component(v_si)
            spectrum.append(dict(order=k, field_peak_v_m=float(np.abs(field).max()),
                density_peak_fraction=float(np.max(np.abs(density)/self.faces)),
                drag_w_m2=float((1. if k==0 else .5)*losses@np.abs(vel)**2)))
        shift = np.mean(density_delta, axis=1)/self.faces
        return dict(input_w_m2=power, absorbed_w_m2=heat,
                    power_error=abs(power-heat)/max(abs(power), heat, 1.e-30),
                    particle_error=float(np.max(np.abs(density_delta.sum(axis=0)))/self.faces.sum()),
                    min_stretch=float(J.min()), peak_speed_m_s=float(np.max(np.abs(v_si))),
                    peak_thermal_ratio=float(np.max(np.abs(v_si))/np.sqrt(2*EV*self.l.te_ev/ME)),
                    harmonics=spectrum, profile=dict(x_m=(self.a*self.l.length_m).tolist(),
                    x_cell_m=((self.x[1:]+self.x[:-1])*.5*self.l.length_m).tolist(),
                    density_dc_fraction=shift.tolist(), field_dc_v_m=self_E.mean(axis=1).tolist(),
                    displacement_dc_m=(u.mean(axis=1)*self.l.length_m).tolist(),
                    field_1_peak_v_m=np.linalg.norm(fundamental, axis=1).tolist(),
                    ponderomotive_N=fp.tolist()))


class LayerStudy(Strict):
    """One local normal slice driven by the total high-frequency current."""
    segment: int | None = Field(default=None, ge=0)
    cells: int = Field(default=64, ge=8, le=512)
    harmonics: int = Field(default=3, ge=1, le=29)
    phases: int = Field(default=64, ge=16, le=512)
    gamma: Literal[1, 3] = 3
    span_widths: float = Field(default=8., gt=0., le=40.)
    field_scale: float = Field(default=1., gt=0., le=5.)
    time_reference: bool = True
    kinetic_reference: bool = False
    velocity_bins: int = Field(default=96, ge=16, le=1024, multiple_of=2)
    vmax: float = Field(default=8., ge=4., le=16.)
    max_cycles: int = Field(default=160, ge=3, le=2000)

    @model_validator(mode="after")
    def valid(self):
        if self.phases < 4*self.harmonics+4:
            raise ValueError("Increase phase quadrature for this harmonic order")
        if self.cells*max(2*(2*self.harmonics+1)**2,(2*self.harmonics+5)**2)>1024*31**2:
            raise ValueError("Reduce cells or harmonics to allow a refined tangent matrix")
        return self


def _require_source(result):
    p = result.model.parameters
    if p.mode not in ("swp", "microwave"):
        raise ValueError("A SWP or prescribed microwave source is required")
    if not p.coherent and 0 < p.inner_power_fraction < 1:
        raise ValueError("Choose a single driven port or coherent feeds for nonlinear response")
    if not result.assessment["numerical_converged"] or not result.assessment["conservation_passed"]:
        raise ValueError("The source must be converged and power balanced")
    if result.convergence.get("extinct") or result.convergence.get("unpowered"):
        raise ValueError("A powered, sustained source is required")
    if "wave_marks" in result.series:
        raise ValueError("Restore the fine electromagnetic mesh with wave_solution() first")


def extract_layer(result, spec):
    """Use the normal Ampere current as the imposed displacement-current drive."""
    _require_source(result)
    from .resonance import diagnose
    from .spectra import drude
    columns, _ = diagnose(result)
    if not columns:
        raise ValueError("No critical-density surface in the source")
    current = columns["resonance_normal_current_rms"]
    i = int(np.argmax(current)) if spec.segment is None else spec.segment
    if i >= len(current):
        raise ValueError("Unknown resonance segment")
    values = {k.removeprefix("resonance_"): float(v[i]) for k,v in columns.items()}
    p = result.model.parameters
    eps = result.model.materials[0].epsilon_r
    field = np.sqrt(2.)*values["normal_current_rms"]/(2*np.pi*p.microwave_frequency*EPS0*eps)
    scale = values["density_scale"]
    length = min(spec.span_widths*values["width"], 1.8*scale)
    # Longitudinal pressure uses Te divided by the effective electron inertia.
    te = values["Te"]
    if p.mode == "swp":
        field_keys = ["Te", "ac_inertia"]
        if all(k in result.nodes for k in field_keys):
            nodes = result.mesh.kernel.gas_nodes
            effective = result.nodes["Te"][nodes]/result.nodes["ac_inertia"][nodes]
        else:
            raise ValueError("No effective electron temperature")
    else:
        effective = drude(result).get("Te")
        if effective is None and "drude_effective_Te" in result.nodes:
            effective = result.nodes["drude_effective_Te"][result.mesh.kernel.gas_nodes]
    if effective is not None:
        tri = result.mesh.triangles[int(values["cell"])]
        weights = np.linalg.solve(np.vstack((result.mesh.points[tri].T, np.ones(3))),
                                  np.array([values["r"], values["z"], 1.]))
        temp = np.zeros(len(result.mesh.points))
        temp[result.mesh.kernel.gas_nodes] = effective
        te = float(temp[tri]@weights)
    layer = Layer(frequency_hz=p.microwave_frequency, te_ev=te, nu_s=values["nu"], epsilon_r=eps,
                  density_span=length/scale, length_m=length, drive_v_m=spec.field_scale*field,
                  cells=spec.cells, harmonics=spec.harmonics, gamma=spec.gamma, phases=spec.phases)
    return layer, dict(segment=i, count=len(current), **values, imposed_peak_v_m=float(field),
                       width_limited=bool(length < spec.span_widths*values["width"]))


def from_result(result, spec):
    layer, location = extract_layer(result, spec)
    report = layer.compare(time_reference=spec.time_reference, max_cycles=spec.max_cycles)
    if spec.kinetic_reference:
        try:
            report["kinetic"] = layer.kinetic(velocity_bins=spec.velocity_bins, vmax=spec.vmax,
                                                max_cycles=spec.max_cycles)
        except (RuntimeError, ValueError) as exc:
            report["kinetic"] = dict(converged=False, reason=str(exc))
    report.update(schema="nonlinear-layer-v1", source=result.origin(), source_warnings=result.warnings,
                  local_only=True, configuration=spec.model_dump(), location=location)
    return report
