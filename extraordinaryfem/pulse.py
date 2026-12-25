"""Microwave envelope transients with implicit particle and energy storage."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from pydantic import Field, model_validator

from .chemistry import EV
from .config import Strict, changed
from .result import Result, Wafer, usable_for_step


class Pulse(Strict):
    frequency: float = Field(ge=1.e-3, le=1.e8, description="Envelope repetition frequency in Hz")
    duty: float = Field(gt=0., le=1., description="ON fraction including rise and fall")
    power_on: float = Field(gt=0., le=1.e8, description="Plateau power in W")
    power_off: float = Field(default=0., ge=0., le=1.e8)
    rise_s: float = Field(default=0., ge=0.)
    fall_s: float = Field(default=0., ge=0.)
    bias_power_on: float | None = Field(default=None, ge=0., le=1.e8)
    bias_power_off: float | None = Field(default=None, ge=0., le=1.e8)
    bias_duty: float | None = Field(default=None, gt=0., le=1.)
    bias_phase_deg: float | None = Field(default=None, ge=0., lt=360.)
    bias_rise_s: float | None = Field(default=None, ge=0.)
    bias_fall_s: float | None = Field(default=None, ge=0.)
    cycles: int = Field(default=1, ge=1, le=256)
    steps_per_cycle: int = Field(default=16, ge=4, le=512)
    max_steps: int = Field(default=2048, ge=4, le=16384)
    max_subdivisions: int = Field(default=7, ge=0, le=12)
    edge_refinements: int = Field(default=0,ge=0,le=10,
        description="Geometric halvings of the first time interval after each waveform edge")
    stop_when_periodic: bool = False
    compare_cw: bool = False
    compare_0d: bool = Field(default=False,description="Run a closed Ar/N2 reference reactor on the final cycle")
    reuse_preconditioner: bool = Field(default=False,description="Reuse charge-block factors for iterative solves on the same grid")
    verify_timestep: bool = False

    @model_validator(mode="after")
    def valid(self):
        if any(getattr(self,k) is not None for k in type(self).model_fields if k.startswith("bias_")):
            if not self.bias_modulated:
                raise ValueError("Specify bias_power_on for bias modulation")
            off,duty,_,rise,fall=self._bias()
            if off>self.bias_power_on or (rise+fall)*self.frequency>duty+4*math.ulp(duty):
                raise ValueError("Require bias OFF <= ON and ramps inside bias duty")
        span = (self.rise_s+self.fall_s)*self.frequency
        if self.power_off>self.power_on or span>self.duty+4*math.ulp(self.duty):
            raise ValueError("Require OFF <= ON and both ramps inside the ON interval")
        if self.nominal_steps(equilibrium=True)>self.max_steps:
            raise ValueError("Pulse exceeds max_steps including switching edges")
        if self.verify_timestep and self.steps_per_cycle>256:
            raise ValueError("Reserve enough steps to halve the timestep")
        return self

    @property
    def constant(self):
        microwave=self.power_on==self.power_off or (self.duty==1. and self.rise_s==self.fall_s==0.)

        if not self.bias_modulated:
            return microwave
        off,duty,_,rise,fall=self._bias()
        return microwave and (off==self.bias_power_on or (duty==1. and rise==fall==0.))

    @property
    def bias_modulated(self):
        return self.bias_power_on is not None

    def _bias(self):
        return (self.bias_power_off or 0., self.bias_duty or self.duty,
                (self.bias_phase_deg or 0.)/360./self.frequency,
                self.bias_rise_s or 0., self.bias_fall_s or 0.)

    def bias_power(self,t):
        if not self.bias_modulated:
            return None
        off,duty,offset,rise,fall=self._bias()
        tau=(t-offset)%(1./self.frequency)
        on=duty/self.frequency
        if tau>=on:
            return off
        if tau<rise:
            return off+(self.bias_power_on-off)*tau/rise
        if tau>on-fall:
            return off+(self.bias_power_on-off)*(on-tau)/fall
        return self.bias_power_on

    @property
    def mean_bias_power(self):
        if not self.bias_modulated:
            return None
        off,duty,_,rise,fall=self._bias()
        return off+(self.bias_power_on-off)*(duty-.5*self.frequency*(rise+fall))

    def nominal_steps(self, *, equilibrium=False):
        grids=3 if self.verify_timestep and not (equilibrium and self.constant) else 1
        return grids*self.cycles*len(self.intervals())

    @property
    def mean_power(self):
        weight = self.duty-.5*self.frequency*(self.rise_s+self.fall_s)
        return self.power_off+weight*(self.power_on-self.power_off)

    def power(self,t):
        on = self.duty/self.frequency
        if t>=on:
            return self.power_off
        if self.rise_s and t<self.rise_s:
            a = t/self.rise_s
        elif self.fall_s and t>on-self.fall_s:
            a = (on-t)/self.fall_s
        else:
            a = 1.
        return self.power_off+a*(self.power_on-self.power_off)

    def intervals(self):
        # Midpoints integrate each piecewise linear segment exactly. Never
        # average across an edge, even for sub-grid pulse widths.
        on = self.duty/self.frequency
        rise = min(self.rise_s,on)
        plateau_end = on-self.fall_s
        if abs(plateau_end-rise)<=4*math.ulp(on):
            plateau_end=rise
        points = [0.,rise,plateau_end,on,1./self.frequency]
        if self.bias_modulated:
            _,duty,offset,up,down=self._bias()
            span=duty/self.frequency
            period=1./self.frequency
            for edge in (0.,up,span-down,span):
                t=(offset+edge)%period
                if all(abs(t-x)>1.e-12*period for x in points):
                    points.append(t)
            points.sort()
        parts = []
        for a,b in zip(points,points[1:]):
            if b <= a:
                continue
            count = max(1,math.ceil((b-a)*self.frequency*self.steps_per_cycle-1.e-12))
            grid = np.linspace(a,b,count+1)
            if self.edge_refinements:
                extra = a+(grid[1]-a)*np.exp2(-np.arange(self.edge_refinements,0,-1))
                grid = np.r_[grid[0], extra, grid[1:]]
            if np.any(np.diff(grid)<=0.):
                raise ValueError("Pulse edge is below the time resolution")
            parts.extend((float(l),float(r),0) for l,r in zip(grid,grid[1:]))
        return parts


class PulseStepError(RuntimeError):
    """No failed or extinct state can seed a following time interval."""
    def __init__(self, message, time_s, last_result=None):
        super().__init__(f"Pulse stopped at {time_s:.9g} s: {message}")
        self.time_s = time_s
        self.last_result = last_result


def afterglow(n0, wall_frequency, recombination, time_s):
    """Exact 0D density for dn/dt=-wall_frequency*n-recombination*n²."""
    if not all(math.isfinite(v) and v>=0 for v in (n0, wall_frequency, recombination, time_s)):
        raise ValueError("Expected finite nonnegative loss parameters")
    decay = math.exp(-wall_frequency*time_s)
    exposure = -math.expm1(-wall_frequency*time_s)/wall_frequency if wall_frequency else time_s
    return n0*decay/(1.+n0*recombination*exposure)


def response_times(spec, time_s, ne, initial_ne):
    """Crossings in the final cycle, interpolated between accepted states.

    Restart delay is the time from the rising power edge to 10% recovery
    of the established plasma. No delay is inferred from a decreasing
    envelope. An unsampled or incomplete e-fold decay is left unknown.
    """
    time=np.asarray(time_s,dtype=float)
    density=np.asarray(ne,dtype=float)
    if (time.ndim!=1 or not len(time) or density.shape!=time.shape or np.any(np.diff(time)<=0.)
            or not np.isfinite(time).all() or not np.isfinite(density).all() or np.any(density<0.)):
        raise ValueError("Invalid pulse history")
    period=1./spec.frequency
    origin=time[-1]-period
    t_on=spec.duty*period
    tol=8*math.ulp(float(time[-1]))
    first=int(np.searchsorted(time,origin+tol))
    t=np.r_[0.,time[first:]-origin]
    values=np.r_[density[first-1] if first else initial_ne,density[first:]]
    if abs(t[-1]-period)>tol:
        raise ValueError("Expected a complete final pulse cycle")
    edge=int(np.argmin(abs(t-t_on)))
    if abs(t[edge]-t_on)>tol:
        raise ValueError("Missing pulse edge state")

    def crossing(begin,end,limit,up):
        for i in range(begin+1,end+1):
            a,b=values[i-1:i+1]
            if (up and a<limit<=b) or (not up and a>limit>=b):
                return float(t[i-1]+(t[i]-t[i-1])*(limit-a)/(b-a)-t[begin])
        return None

    peak=float(np.max(values[:edge+1]))
    rise=peak-values[0]
    delay=None
    if rise>.01*peak and spec.power_on>spec.power_off and spec.duty<1.:
        delay=crossing(0,edge,values[0]+.1*rise,True)
    decay=None
    if spec.power_off==0. and edge<len(t)-1:
        decay=crossing(edge,len(t)-1,values[edge]/math.e,False)
    return dict(restart_delay_s=delay,afterglow_efold_s=decay)


def _usable(r):
    return usable_for_step(r)


def _drive(power,bp):
    settings=dict(microwave_power=power)
    if bp is not None:
        settings.update(bias_power=bp,bias_mode="power" if bp else "off")
    return settings


def _step(model, previous, dt, power, shared, bp=None):
    from .project import Project
    settings = _drive(power,bp)
    if power==0.:
        settings["wave_response"]="linear"
    case = Project(changed(model,settings))
    gas = previous.mesh.kernel.gas_nodes
    prior = previous.initial_state()
    prior.update(ne=previous.nodes["ne"][gas],N2=previous.nodes["N2"][gas])
    if case.model.parameters.wave_response!="linear":
        from .axis_harmonics import coupled
        r = coupled(case,initial=previous,pulse=(dt,prior),shared=shared)
    else:
        r = case._single(initial=previous,pulse=(dt,prior),shared=shared,mesh_override=previous.mesh)
    if not r.convergence.get("extinct") and "pulse_dt_s" not in r.stats:
        raise RuntimeError("Rebuild the native module for physical pulse integration")
    return r


def _change(a,b):
    """Control-volume relative L2 change between corresponding cycle boundaries."""
    if a.mesh.digest!=b.mesh.digest:
        raise ValueError("Time stepping requires matching gas meshes")
    g = a.mesh.kernel.gas_nodes
    w = np.asarray(a.mesh.kernel.volumes)
    fields = ("ne","Te","Tg","N","Ar_meta","N2_A","N2_B","N2_C","vibration_energy",
              "vibration_energy_hi","Ar_plus","N2_plus","N_plus","N3_plus","N4_plus",
              "N_2D","N_2P","N2_ap","Ar_res4","Ar_res2","ArN_plus","ArN2_plus","Ar2_plus")
    changes = {}
    for k in fields:
        if k not in a.nodes:
            continue
        u,v = a.nodes[k][g],b.nodes[k][g]
        changes[k] = math.sqrt((w@(u-v)**2)/max(w@u**2,w@v**2,1.e-60))
    return changes


def _sample(r):
    g = r.mesh.kernel.gas_nodes
    w = np.asarray(r.mesh.kernel.volumes)
    n = r.nodes["ne"][g]
    s = r.stats
    out = {k:float(s.get(k,0.)) for k in (
        "absorbed","incident","reflected","bias_power","electron_storage_W","gas_storage_W",
        "vibration_storage_W","particle_error","energy_error","worst_power_error",
        "recombination_s","wall_ions_s","ion_storage_s","production_s")}
    out["electron_count"] = float(w@n)
    out["Te_mean"] = float((w*n)@r.nodes["Te"][g]/out["electron_count"])
    out["electron_energy_J"] = 1.5*EV*out["electron_count"]*out["Te_mean"]
    for k in ("ne","Tg","N","Ar_meta","N2_A","N2_B","N2_C","Ar_plus","N2_plus",
               "N_plus","N4_plus","N3_plus","ArN_plus","ArN2_plus","Ar2_plus","vibration_energy","vibration_energy_hi"):
        if k in r.nodes:
            out[k] = float(np.average(r.nodes[k][g],weights=w))
    for k in ("ion_flux","N_flux","Ar_meta_flux","N2_A_flux"):
        if k in r.series:
            out[k] = float(r.wafer.uniformity(k)["mean"])
    p=r.model.parameters
    # The lumped wafer sheath has one plasma-to-wall drop at each RF phase.
    drop=float(np.mean(r.series["wafer_drop"]))
    out.update(bias_setpoint_W=p.bias_power if p.bias_mode=="power" else 0.,
               bias_dc=float(s["dc_bias"]),sheath_drop_V=drop,
               estimated_ion_energy_flux_W_m2=EV*out["ion_flux"]*max(0.,drop))
    return out


def _validate_model(p, spec):
    if spec.bias_modulated:
        off,duty,_,rise,fall=spec._bias()
        if (off!=spec.bias_power_on and not (duty==1. and rise==fall==0.)) and p.bias_frequency/spec.frequency<20.:
            raise ValueError("Modulated RF bias requires at least 20 bias carrier cycles per pulse period")
    if spec.bias_modulated and p.bias_mode!="power":
        raise ValueError("Bias modulation requires bias_mode='power'")
    if (p.mode!="swp" or p.sheath_domain!="fixed" or p.gas_model!="reservoir" or
        p.rate_cache!="off" or p.ion_transport!="drift_diffusion" or p.electron_samples or
        p.ion_samples or p.hybrid_iterations or p.wave_refinements or p.electron_wave_refinements):
        raise ValueError("Pulse integration requires SWP, fixed mesh/sheath, reservoir, drift-diffusion, "
                         "fixed rates and no trajectory feedback")
    if p.microwave_frequency/spec.frequency < 20.:
        raise ValueError("The microwave envelope needs at least 20 carrier cycles per period")
    if spec.reuse_preconditioner and (not p.charge_stage_reuse or p.transport_model!="poisson" or
                                     p.charge_solver!="mixed"):
        raise ValueError("Pulse preconditioner reuse requires mixed Poisson transport and charge_stage_reuse")


def integrate(project, spec, *, initial=None, progress=None, store=None):
    """Optionally compare the same physical cycles with half steps."""
    from .project import Project
    if initial is not None:
        prev=initial.metadata.get("pulse",{})
        restore={}
        if spec.bias_modulated and project.model.parameters.bias_mode=="off":
            if prev.get("bias_mode")=="power" or (prev.get("settings") or {}).get("bias_power_on") is not None:
                restore.update(bias_mode="power",bias_power=spec.bias_power_on)
        if prev.get("wave_response") in ("nonlinear","maxwell") and project.model.parameters.wave_response=="linear":
            restore.update(wave_response=prev["wave_response"],wave_harmonics=prev["wave_harmonics"],
                           microwave_power=spec.power_on)
        if restore:
            project=Project(changed(project.model,restore))
    _validate_model(project.model.parameters,spec)
    budget=_Budget(spec.max_steps)
    def single():
        trajectory=_trajectory(project,spec,budget,initial=initial,progress=progress,store=store)
        return _advance([trajectory],spec)[0]
    if not spec.verify_timestep:
        return single()
    if initial is None and spec.constant and project.model.parameters.gas.keys() <= {"Ar","N2"}:
        cw = single()
        cw.metadata["pulse"].update(timestep_verified=True, time_grid_change={},
                                    verification_method="exact_constant_drive")
        cw.stats["pulse_grid_error"] = 0.
        return cw
    base = spec.model_dump() | dict(verify_timestep=False)
    fine_spec = Pulse(**(base | dict(steps_per_cycle=2*spec.steps_per_cycle,stop_when_periodic=False)))
    fine_intervals = []
    for a,b,_ in spec.intervals():
        mid = .5*(a+b)
        fine_intervals.extend(((a,mid,0),(mid,b,0)))
    if spec.nominal_steps()>spec.max_steps:
        raise ValueError("Both time grids together exceed max_steps")
    started = perf_counter()
    started_on_plateau = initial is None
    if started_on_plateau:
        initial = Project(changed(project.model,_drive(spec.power_on,spec.bias_power_on))).solve()
    coarse,fine=_advance([
        _trajectory(project,Pulse(**(base | dict(compare_cw=False,compare_0d=False))),budget,
                    initial=initial,progress=progress,grid="coarse"),
        _trajectory(project,fine_spec,budget,initial=initial,progress=progress,store=store,
                    intervals=fine_intervals,grid="fine"),
    ],spec)
    first,last=coarse.metadata["pulse"],fine.metadata["pulse"]
    changes = {}
    for k in ("absorbed","ne","Te_mean","Tg","N","ion_flux","N_flux","Ar_meta","N2_A") + (
            ("bias_power","bias_dc") if spec.bias_modulated else ()):
        a,b = first["last_cycle_mean"].get(k),last["last_cycle_mean"].get(k)
        if a is not None and b is not None:
            changes[k] = abs(a-b)/max(abs(a),abs(b),1.e-30)
    changes["residual_ne"] = abs(first["residual_ne_m3"]-last["residual_ne_m3"])/max(last["residual_ne_m3"],1.)
    last.update(time_grid_change=changes,timestep_verified=max(changes.values())<=.02,
                verification_method="bisected_intervals", coarse_retries=first["retries"],
                coarse_periodic=first["periodic"],coarse_cycles=first["cycles"],total_attempts=budget.attempts,
                coarse_steps=first["steps"],requested_settings=spec.model_dump())
    if started_on_plateau:
        last["initialization"]="on_equilibrium"
    if not first["periodic"] and last["periodic"]:
        last["fine_periodic"]=True
        last["periodic"]=False
        fine.stats["pulse_periodic"]=0.
        fine.warnings.append("pulse_not_periodic")
    fine.metadata["total_seconds"] = perf_counter()-started
    fine.stats["pulse_grid_error"]=max(changes.values())
    if not last["timestep_verified"]:
        fine.warnings.append("pulse_timestep")
    return fine


@dataclass
class _Budget:
    limit: int
    attempts: int = 0
    accepted: int = 0


def _advance(trajectories,spec):
    """March independent trajectories to the same physical time.

    Each generator pauses at a cycle boundary with its periodicity check.
    Sending True requests finalization without advancing an extra step.
    """
    for _ in range(spec.cycles):
        checks=[next(path) for path in trajectories]
        if spec.stop_when_periodic and all(checks):
            break
    return [path.send(True) for path in trajectories]


def _accept_step(candidate,time_s,previous):
    if candidate.convergence["extinct"]:
        raise PulseStepError("discharge extinguished; no artificial reseeding",time_s,previous)
    if not _usable(candidate):
        raise ArithmeticError("step failed: "+", ".join(candidate.warnings))


def _advance_interval(interval,last,spec,budget,*,offset,trial,accept,discard,failed):
    """Yield accepted substeps in time order. A trial owns its writable inventories."""
    queue=deque([interval])
    while queue:
        start,end,depth=queue.popleft()
        dt=end-start
        t=offset+start
        power=spec.power(.5*(start+end))
        if budget.attempts>=budget.limit:
            raise PulseStepError("max_steps reached",t,last)
        budget.attempts+=1
        bp=spec.bias_power(.5*(start+end))
        try:
            candidate=trial(last,dt,power,bp)
            accept(candidate,t,last)
        except PulseStepError:
            raise
        except (ArithmeticError,ValueError,RuntimeError) as exc:
            failed.append(dict(t_s=t,dt_s=dt,reason=str(exc)))
            discard()
            if depth>=spec.max_subdivisions:
                raise PulseStepError(str(exc),t,last) from exc
            mid=.5*(start+end)
            queue.extendleft(((mid,end,depth+1),(start,mid,depth+1)))
            continue
        last=candidate
        budget.accepted+=1
        yield start,end,dt,power,last


def _trajectory(project, spec, budget, *, initial=None, progress=None, store=None, intervals=None,grid="single"):
    """Start on an established discharge and evolve every pulse interval."""
    from .project import Project
    started = perf_counter()
    model = project.model
    p = model.parameters
    plateau = Project(changed(model,_drive(spec.power_on,spec.bias_power_on)))
    if initial is not None:
        if not isinstance(initial, Result) or initial.model.geometry!=model.geometry or initial.mesh.digest!=plateau.mesh().digest:
            raise ValueError("Pulse continuation requires the same geometry and mesh")
        if initial.model.parameters.mode!="swp":
            raise ValueError("An initial SWP discharge is required")
        if initial.model.parameters.gas!=p.gas or initial.model.parameters.pressure!=p.pressure:
            raise ValueError("Gas and pressure must match the pulse initial condition")
        if (initial.model.parameters.transport_model!=p.transport_model or
                initial.model.parameters.vibration_vdf!=p.vibration_vdf or
                initial.model.parameters.vibration_model!=p.vibration_model or
                initial.model.parameters.cluster_ions!=p.cluster_ions or initial.model.parameters.arn_ions!=p.arn_ions
                or initial.model.mechanism!=model.mechanism):
            raise ValueError("Match transported species and equations for pulse continuation")
    last = plateau.solve() if initial is None else initial
    if not _usable(last):
        raise PulseStepError("Initial discharge failed convergence or conservation",0.)
    intervals = intervals or spec.intervals()
    period = 1./spec.frequency
    shared = {}
    if spec.reuse_preconditioner:
        from . import _core
        shared["cache"]=_core.StageCache()
    reused=0
    factorizations=0
    failed = []
    history = []
    periodic = 0
    # Prior time-grid and cycle checks belong to the previous trajectory.
    warnings = {code for code in last.warnings if not code.startswith("pulse_")}
    current = _sample(last)
    initial_state = current.copy()
    attempts = 0
    equilibrated = initial is None and model.parameters.gas.keys() <= {"Ar","N2"}
    cycles = []
    step_count = 0

    def trial(previous,dt,power,bp):
        nonlocal attempts,equilibrated
        attempts+=1
        equilibrated = equilibrated and power==spec.power_on and bp==spec.bias_power_on
        if equilibrated:
            return previous
        return _step(model,previous,dt,power,shared,**({} if bp is None else dict(bp=bp)))

    def discard():
        # Only the numerical factors depend on the rejected trial. The rate
        # tables remain fixed for this trajectory.
        if spec.reuse_preconditioner:
            shared["cache"]=_core.StageCache()

    for cycle in range(spec.cycles):
        beginning = last
        averages = {k:0. for k in current}
        profiles = {k:np.zeros_like(last.series[k]) for k in ("ion_flux","N_flux","Ar_meta_flux","N2_A_flux")
                    if k in last.series}
        period_energy = 0.
        afterglow_start = None
        start_index = len(history)
        for interval in intervals:
            for start,end,dt,power,candidate in _advance_interval(
                    interval,last,spec,budget,offset=cycle*period,trial=trial,
                    accept=_accept_step,discard=discard,failed=failed):
                if power==0. and afterglow_start is None:
                    afterglow_start = (start,current["ne"],current["wall_ions_s"]/current["electron_count"],
                                       current["recombination_s"]/(current["electron_count"]*current["ne"]))
                last = candidate
                if not equilibrated:
                    reused+=int(last.stats.get("charge_stage_reused",0))
                    factorizations+=int(last.stats.get("charge_factorizations",0))
                current = _sample(last)
                warnings.update(last.warnings)
                for k,value in current.items():
                    averages[k] += value*dt/period
                for k in profiles:
                    profiles[k] += last.series[k]*dt/period
                period_energy += current["absorbed"]*dt
                step_count += 1
                zero_d = current["ne"]
                if power==0.:
                    begin,n0,wall,alpha = afterglow_start
                    zero_d = afterglow(n0,wall,alpha,end-begin)
                history.append(dict(time_s=cycle*period+end,dt_s=dt,power_W=power,cycle=cycle+1,
                                    reference_ne=zero_d,**current))
                if store is not None:
                    store(step_count,cycle*period+end,last)
                if progress:
                    progress(budget.accepted,dict(time_s=cycle*period+end,cycle=cycle+1,time_grid=grid,
                                            ne_avg=current["ne"],absorbed=current["absorbed"]))
        dose=sum(row["ion_flux"]*row["dt_s"] for row in history[start_index:])
        changes = _change(beginning,last)
        error = max(changes.values())
        periodic = periodic+1 if error<.01 else 0
        cycles.append(dict(cycle=cycle+1,change=error,integrated_absorption_J=period_energy,
                           cycle_ion_dose_m2=dose,mean_bias_dc_V=averages["bias_dc"],
                           mean_density=averages["ne"],mean_ion_flux=averages["ion_flux"]))
        if (yield periodic>=3 or equilibrated):
            break

    # Keep a caller-provided Result immutable even for a constant drive.
    if last is initial:
        raise PulseStepError("No physical time step completed",0.,last)
    last.warnings = sorted(warnings|{"pulse_envelope"})
    if periodic<3 and not equilibrated:
        last.warnings.append("pulse_not_periodic")
    for k in history[0]:
        name = k+"_mean" if k.endswith("_flux") else k
        last.series["pulse_"+name] = np.array([row[k] for row in history])
    for k,y in profiles.items():
        last.series["pulse_avg_"+k] = y
    last.wafer = Wafer(last.series,p.edge_exclusion)
    on = history[start_index:]
    # Times are sampled crossings of the last cycle's 10%--90% range.
    curve = np.array([r["ne"] for r in on])
    dynamic = np.ptp(curve) > .01*curve.max()
    high = curve.min()+.9*np.ptp(curve)
    low = curve.min()+.1*np.ptp(curve)
    t_on = spec.duty*period
    def first(condition):
        return next((float(r["time_s"]-cycle*period) for r in on if condition(r)),None)
    rise = first(lambda row: row["time_s"]-cycle*period<=t_on and row["ne"]>=high) if dynamic else None
    fall = first(lambda row: row["time_s"]-cycle*period>t_on and row["ne"]<=low) if dynamic else None
    report = dict(schema="pulse-v1",settings=spec.model_dump(),cycles=cycles,last_cycle_mean=averages,
                  bias_mode=p.bias_mode,bias_power=p.bias_power,
                  initial=initial_state,initialization="continued" if initial is not None else "on_equilibrium",
                  average_setpoint_W=spec.mean_power, reference=p.microwave_reference,
                  wave_response=p.wave_response, wave_harmonics=p.wave_harmonics,
                  charge_blocks_reused=reused,charge_factorizations=factorizations,
                  carrier_frequency_hz=p.microwave_frequency,steps=len(history),attempts=attempts,retries=failed,
                  periodic=periodic>=3 or equilibrated, cycle_errors=changes,
                  timestep_verified=None, rise90_s=rise, fall10_s=None if fall is None else fall-t_on,
                  residual_ne_m3=float(curve[-1]), experimentally_validated=False)
    report.update(response_times(spec,last.series["pulse_time_s"],last.series["pulse_ne"],initial_state["ne"]))
    report.update(cycle_ion_dose_m2=dose,mean_bias_dc_V=averages["bias_dc"],
                  mean_bias_power_W=averages["bias_power"],mean_bias_setpoint_W=averages["bias_setpoint_W"],
                  mean_sheath_drop_V=averages["sheath_drop_V"],
                  estimated_ion_energy_flux_W_m2=averages["estimated_ion_energy_flux_W_m2"],
                  ion_energy_flux_model="analytical_sheath_drop_estimate")
    report["peak_setpoint_W"]=spec.power_on
    report["peak_absorbed_W"]=max(row["absorbed"] for row in on)
    if spec.compare_cw:
        try:
            cw = Project(changed(model,_drive(spec.mean_power,spec.mean_bias_power))).solve()
            report["continuous"] = dict(usable=bool(_usable(cw)), warnings=cw.warnings)
            if _usable(cw):
                report["continuous"]["values"] = _sample(cw)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            report["continuous"] = dict(usable=False, error=str(exc))
    last.metadata["pulse"] = report
    if spec.compare_0d:
        try:
            comparison=last.pulse_kinetics(substeps=2)
        except (RuntimeError,ValueError,ArithmeticError) as exc:
            report["reactor"]=dict(error=str(exc),balances_passed=False)
        else:
            densities=comparison.pop("series")
            last.series["reactor_time_s"]=np.asarray(comparison.pop("time_s"))
            for key,values in densities.items():
                last.series["reactor_"+("ne" if key=="e" else key)]=np.asarray(values)
            comparison.pop("source")  # Contains the parent snapshot before adding this diagnostic.
            report["reactor"]=comparison
    last.stats.update(pulse_steps=len(history),pulse_periodic=float(report["periodic"]),
                      pulse_cycle_error=error,pulse_mean_absorbed_W=averages["absorbed"],
                      pulse_absorbed_J=period_energy,pulse_mean_ne=averages["ne"],
                      pulse_mean_ion_flux=averages["ion_flux"])
    last.metadata["total_seconds"] = perf_counter()-started
    last.metadata["solution_id"] = last.solution_id()
    yield last
