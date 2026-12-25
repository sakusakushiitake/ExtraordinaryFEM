"""Storage, phase edges and persistence of microwave envelope trajectories."""
import math

import numpy as np
import pytest

from extraordinaryfem import Project, Pulse, PulseStepError, Result
from extraordinaryfem.pulse import afterglow, response_times, _step
from extraordinaryfem.field_metadata import units
from validation.phase7_pulse import make_project


@pytest.mark.parametrize("duty, rise, fall", [(1.,0.,0.), (.3, .01, .02), (.012, .001, .0002)])
def test_edges_and_power(duty,rise,fall):
    p = Pulse(frequency=10.,duty=duty,power_on=500.,power_off=40.,rise_s=rise,fall_s=fall,
              steps_per_cycle=13)
    bins = p.intervals()
    assert bins[0][0]==0 and bins[-1][1]==.1
    assert all(a<b and not a<duty/p.frequency<b for a,b,_ in bins)
    mean = sum(p.power((a+b)/2)*(b-a) for a,b,_ in bins)*p.frequency
    assert mean == pytest.approx(p.mean_power,rel=1e-12)


def test_invalid_controls_and_budget():
    with pytest.raises(ValueError):
        Pulse(frequency=1.e3, duty=.5, rise_s=.001,power_on=1.)
    with pytest.raises(ValueError):
        Pulse(frequency=1.e3,duty=.5,power_on=100.,cycles=256,steps_per_cycle=512)
    with pytest.raises(ValueError,match="SWP"):
        Project.from_template("kang_2011").solve_pulsed(frequency=1.e3,duty=.5,power_on=100.)


def test_rejected_trial_preserves_accepted_inventories(monkeypatch):
    from types import SimpleNamespace
    from extraordinaryfem.pulse import _advance_interval, _accept_step, _Budget

    model=Project.from_template("swp_300mm").model
    mesh=SimpleNamespace(kernel=SimpleNamespace(gas_nodes=np.array([0,1])))
    keys="Ar_plus N2_plus N_plus Te Tg N Ar_meta N2_A ne N2 vibration_energy".split()

    def result(nodes,ok=True):
        stats=dict(converged=ok,energy_error=0.,pulse_dt_s=1.)
        return Result(model,mesh,dict(nodes=nodes,cells={},series={},stats=stats,warnings=[]))

    seed=result({k:np.array([1.,2.]) for k in keys})
    seen=[]
    cache={}

    def solve(self,*,initial,pulse,shared,mesh_override):
        dt,prior=pulse
        assert "rejected" not in shared
        seen.append((dt,prior["ne"][0]))
        reject=len(seen)==1
        if reject:
            shared["rejected"]=True
        for key,values in prior.items():
            assert not np.shares_memory(values,initial.nodes[key])
            values+=100. if reject else 1.
        return result(prior,ok=not reject)

    monkeypatch.setattr(Project,"_single",solve)

    def trial(previous,dt,power,bp):
        return _step(model,previous,dt,power,cache,bp)

    spec=Pulse(frequency=1.,power_on=500.,duty=1.,steps_per_cycle=4,max_subdivisions=1)
    budget=_Budget(3)
    failed=[]
    steps=list(_advance_interval((0.,1.,0),seed,spec,budget,offset=0.,trial=trial,
                                 accept=_accept_step,discard=cache.clear,failed=failed))
    assert (budget.attempts,budget.accepted,len(failed))==(3,2,1)
    assert seen==[(1.,1.),(.5,1.),(.5,2.)]
    assert [step[:2] for step in steps]==[(0.,.5),(.5,1.)]
    for i,state in enumerate((seed,steps[0][-1],steps[1][-1])):
        for key in keys:
            np.testing.assert_array_equal(state.nodes[key],[1.+i,2.+i])


def test_paired_grids_wait_for_both_limits():
    from extraordinaryfem.pulse import _advance
    def path(steady_after):
        for i in range(1,10):
            if (yield i>=steady_after):
                yield i
                return
    spec=Pulse(frequency=1000,duty=.5,power_on=100,cycles=8,stop_when_periodic=True)
    assert _advance([path(3),path(5)],spec)==[5,5]
    assert _advance([path(4),path(9)],spec)==[8,8]


def test_validate_before_steady_and_triangular_pulse(monkeypatch):
    def unexpected(*args,**kwargs):
        pytest.fail("Invalid pulse must be rejected before initialization")
    monkeypatch.setattr(Project,"solve",unexpected)
    with pytest.raises(ValueError,match="SWP"):
        Project.from_template("kang_2011").solve_pulsed(
            frequency=1.e3,duty=.5,power_on=100.,verify_timestep=True)
    pulse=Pulse(frequency=1.,duty=.3,power_on=100.,rise_s=.1,fall_s=.2,edge_refinements=3)
    parts=pulse.intervals()
    assert all(a<b and b==c for (a,b,_),(c,_,_) in zip(parts,parts[1:]))
    assert sum((b-a)*pulse.power(.5*(a+b)) for a,b,_ in parts)==pytest.approx(15.)


def test_uniform_limit():
    assert afterglow(4.,0.,0.,1.) == 4.
    assert afterglow(4.,0.,.5,1.) == pytest.approx(4./3.)
    assert afterglow(4.,.5,0.,2.) == pytest.approx(4./math.e)
    half = afterglow(1.e16,5.e3,1.e-13,1e-5)
    assert afterglow(half,5.e3,1.e-13,1e-5)==pytest.approx(afterglow(1.e16,5.e3,1.e-13,2e-5))


def test_restart_and_afterglow_crossings():
    spec=Pulse(frequency=1.,duty=.5,power_on=5.)
    crossing=response_times(spec,np.arange(1,9)/4,[3,4,3,2,4,6,2,1],5.)
    assert crossing["restart_delay_s"]==pytest.approx(.05)
    assert crossing["afterglow_efold_s"]==pytest.approx(.25*(6.-6./math.e)/4.)
    none=response_times(spec,np.arange(1,5)/4,[4,4,3,3],4.)
    assert none==dict(restart_delay_s=None,afterglow_efold_s=None)


@pytest.fixture(scope="module")
def on():
    return make_project("fast").solve()


@pytest.mark.slow
def test_full_duty_equals_steady(on):
    r = make_project("fast").solve_pulsed(frequency=1.e3,duty=1.,power_on=500.,
                                          steps_per_cycle=4,verify_timestep=True,compare_0d=True)
    for k in on.nodes:
        np.testing.assert_array_equal(on.nodes[k], r.nodes[k])
    assert r.stats["pulse_mean_absorbed_W"] == pytest.approx(on.stats["absorbed"])
    assert r.metadata["pulse"]["periodic"] and r.metadata["pulse"]["timestep_verified"]
    assert r.assessment["verification"]["timestep"] == "passed"
    assert r.metadata["pulse"]["reactor"]["balances_passed"]
    assert len(r.series["reactor_ne"])==4
    assert units("reactor_time_s")=="s" and units("reactor_N2_A")=="m⁻³"
    assert not r.assessment["provenance"]["experimentally_validated"]


@pytest.mark.slow
def test_storage_and_afterglow(on, tmp_path):
    source_id = on.solution_id()
    sampled = []
    p = Project(on.model)
    r = p.solve_pulsed(frequency=1.e5, duty=.5, power_on=500.,steps_per_cycle=4,initial=on,
                       store=lambda i,t,v:sampled.append((i,t,v.stats.get("electron_storage_W",0.))))
    assert on.solution_id()==source_id and "pulse" not in on.metadata
    assert r.assessment["balances"]["passed"]
    assert r.metadata["pulse"]["wave_response"]=="linear"
    assert not r.assessment["provenance"]["experimentally_validated"]
    assert "pulse_not_periodic" in r.warnings
    s = r.series
    assert len(sampled)==len(s["pulse_time_s"])
    assert s["pulse_time_s"][-1]==pytest.approx(1.e-5)
    assert s["pulse_absorbed"][-1] == 0.
    assert 0. < s["pulse_ne"][-1] < s["pulse_ne"][1]
    assert s["pulse_electron_storage_W"][2]<0.
    w0 = r.metadata["pulse"]["initial"]["electron_energy_J"]
    actual = np.diff(np.r_[w0,s["pulse_electron_energy_J"]])/s["pulse_dt_s"]
    np.testing.assert_allclose(actual, s["pulse_electron_storage_W"], rtol=2.e-7, atol=1.e-9)
    assert not r.convergence["unpowered"]
    assert r.wafer.uniformity("pulse_avg_ion_flux")["mean"] == pytest.approx(r.stats["pulse_mean_ion_flux"])
    saved = Result.load(r.export(tmp_path/"pulse.h5"))
    assert saved.solution_id()==r.solution_id()
    assert saved.metadata["pulse"]==r.metadata["pulse"]
    zero=saved.pulse_kinetics(substeps=2)
    assert zero["balances_passed"] and zero["chamber_mean_ne_m3"]==pytest.approx(saved.stats["pulse_mean_ne"])
    assert zero["source"]==saved.solution_id()
    assert all(np.min(x)>=0. for x in zero["series"].values())
    with pytest.raises(ValueError,match="cycle"):
        saved.pulse_kinetics(cycle=2)
    assert units("pulse_N_flux_mean")=="m⁻² s⁻¹" and units("pulse_time_s")=="s"


@pytest.mark.slow
def test_bisected_time_grid_and_cw(on):
    p = Project(on.model)
    a = p.solve_pulsed(initial=on,frequency=1.e5,power_on=500.,power_off=200.,duty=.4,
                       steps_per_cycle=4,verify_timestep=True,compare_cw=True)
    meta = a.metadata["pulse"]
    assert meta["steps"]==2*meta["coarse_steps"]
    assert meta["total_attempts"]==meta["steps"]+meta["coarse_steps"]
    assert len(meta["coarse_cycles"])==len(meta["cycles"])
    assert meta["average_setpoint_W"] == pytest.approx(320.)
    assert "continuous" in meta
    assert meta["timestep_verified"]==(a.stats["pulse_grid_error"]<=.02)


@pytest.mark.slow
def test_reusing_charge_block_factors_keeps_time_inventories(on):
    p=Project(on.model)
    args=dict(initial=on,frequency=1.e5,power_on=500.,power_off=0.,duty=.5,steps_per_cycle=4)
    a=p.solve_pulsed(**args)
    b=p.solve_pulsed(**args,reuse_preconditioner=True)
    assert b.metadata["pulse"]["charge_blocks_reused"]>0
    assert b.assessment["balances"]["passed"]
    for k in ("ne","Te_mean","absorbed","ion_flux_mean"):
        np.testing.assert_allclose(a.series["pulse_"+k],b.series["pulse_"+k],rtol=.001)
    with pytest.raises(ValueError,match="preconditioner"):
        p.set_parameters(charge_stage_reuse=False).solve_pulsed(**args,reuse_preconditioner=True)


@pytest.mark.slow
def test_failed_steps_never_reseed(on,monkeypatch):
    import extraordinaryfem.pulse as pulse
    calls=[]
    def fail(model,previous,dt,power,shared):
        calls.append(previous)
        raise ArithmeticError("injected failure")
    monkeypatch.setattr(pulse,"_step",fail)
    with pytest.raises(PulseStepError) as err:
        Project(on.model).solve_pulsed(initial=on,frequency=1.e4,duty=.5,power_on=500.,max_subdivisions=2)
    assert calls==[on]*3 and err.value.last_result is on and err.value.time_s==0.


@pytest.mark.slow
def test_vibrational_storage():
    p = make_project("vibrational")
    seed = p.solve()
    r = _step(p.model, seed, 2.e-7, 0., {})
    assert r.assessment["balances"]["passed"]
    expected = (r.stats["vibration_J"]-seed.stats["vibration_J"])/2.e-7
    assert r.stats["vibration_storage_W"] == pytest.approx(expected, rel=1.e-6,abs=1.e-7)
    assert abs(r.stats["vibration_error"]) < .001


def test_bias_edges_and_legacy():
    args=dict(frequency=1000.,duty=.4,power_on=500.)
    legacy=Pulse(**args)
    defaults=legacy.model_dump(mode="json")
    assert all(defaults[k] is None for k in Pulse.model_fields if k.startswith("bias_"))
    assert not legacy.bias_modulated
    assert Pulse(**args,bias_power_on=None).model_dump_json()==legacy.model_dump_json()
    for invalid in [dict(bias_duty=.5),dict(bias_power_on=2,bias_power_off=3),
                    dict(bias_power_on=2,bias_fall_s=.001)]:
        with pytest.raises(ValueError):
            Pulse(**args,**invalid)
    p=Pulse(**args,bias_power_on=40,bias_phase_deg=270,bias_rise_s=.0001,
            bias_fall_s=.00008,edge_refinements=2)
    assert p.bias_power(0)==p.bias_power(.001)==40
    for edge in (.00075,.00085,.00007,.00015,.0004):
        assert min(abs(a-edge) for a,b,_ in p.intervals())<1.e-16
    assert sum(p.bias_power((a+b)/2)*(b-a)*p.frequency for a,b,_ in p.intervals())==pytest.approx(p.mean_bias_power)


@pytest.mark.slow
def test_bias_envelopes():
    p=make_project("fast").set_parameters(size=.012,bias_mode="power",bias_power=25.)
    common=dict(frequency=1.e5,power_on=500.,steps_per_cycle=4,verify_timestep=True)
    cw=p.solve_pulsed(**common,duty=1.,bias_power_on=25.)
    assert cw.stats["ne_avg"]==pytest.approx(p.solve().stats["ne_avg"])
    assert cw.metadata["pulse"]["periodic"]
    reports=[]
    for phase in (0,180,None):
        r=p.solve_pulsed(**common,duty=.5,power_off=400.,cycles=3,
                         bias_power_on=50. if phase is not None else 25.,
                         bias_phase_deg=phase,bias_duty=.5 if phase is not None else 1.)
        meta=r.metadata["pulse"]
        reports.append(meta)
        assert r.assessment["balances"]["passed"]
        assert {"bias_power","bias_dc"}<=meta["time_grid_change"].keys()
        assert meta["steps"]==2*meta["coarse_steps"]
        assert meta["cycle_ion_dose_m2"]==pytest.approx(meta["last_cycle_mean"]["ion_flux"]/1.e5)
        assert meta["mean_bias_setpoint_W"]==pytest.approx(25.)
        assert r.model.parameters.bias_mode==("off" if phase==0 else "power")
    for key in ("cycle_ion_dose_m2","mean_bias_dc_V","estimated_ion_energy_flux_W_m2"):
        assert len({m[key] for m in reports})==3


@pytest.mark.slow
@pytest.mark.parametrize("phase,terminal",[(0,"off"),(180,"power")])
def test_bias_restart(tmp_path,phase,terminal):
    p=make_project("fast").set_parameters(size=.012,bias_mode="power",bias_power=25.)
    drive=dict(frequency=1.e5,duty=.5,power_on=500.,power_off=0.,steps_per_cycle=4)
    options=dict(drive,bias_power_on=50.,bias_phase_deg=phase)
    r=p.solve_pulsed(**options)
    saved=Result.load(r.export(tmp_path/"resume.h5"))
    assert saved.metadata["pulse"]["bias_power"]==25.
    assert saved.metadata["pulse"]["bias_mode"]=="power"
    resumed=Project(saved.model).solve_pulsed(initial=saved,**options)
    assert resumed.metadata["pulse"]["mean_bias_setpoint_W"]==pytest.approx(25.)
    assert resumed.model.parameters.bias_mode==saved.model.parameters.bias_mode==terminal
    if not phase:
        disabled=Project(saved.model).solve_pulsed(initial=saved,**drive)
        assert disabled.metadata["pulse"]["mean_bias_setpoint_W"]==0.
        assert disabled.model.parameters.bias_mode=="off"


def test_bias_carrier():
    from extraordinaryfem.pulse import _validate_model
    p=make_project("fast").set_parameters(bias_mode="power",bias_frequency=13.56e6)
    opts=dict(duty=.5,power_on=500.,bias_power_on=50.)
    _validate_model(p.model.parameters,Pulse(frequency=1.e5,**opts))
    # Equal ON/OFF bias power is constant even when bias_duty < 100%.
    _validate_model(p.model.parameters,Pulse(frequency=1.e6,duty=.5,power_on=500.,
                                             bias_power_on=50.,bias_power_off=50.,bias_duty=.5))
    with pytest.raises(ValueError,match="20 bias carrier"):
        _validate_model(p.model.parameters,Pulse(frequency=1.e6,**opts))
    with pytest.raises(ValueError,match="requires bias_mode"):
        _validate_model(p.set_parameters(bias_mode="off").model.parameters,Pulse(frequency=1.e5,**opts))


def test_python_continuation_restores_wave_response(monkeypatch):
    import extraordinaryfem.pulse as pulse_mod
    from types import SimpleNamespace
    p=Project.from_template("swp_50ohm").set_parameters(
        sheath_domain="fixed",inner_power_fraction=1.,coherent=True,tm_basis="radial",
        microwave_reference="incident",wave_pressure=3.,pressure_poles=0,wave_response="linear")
    fake=SimpleNamespace(model=p.model,metadata={"pulse":{"wave_response":"maxwell","wave_harmonics":5}})
    seen={}
    def stop(project,spec,*args,**kwargs):
        seen["wave_response"]=project.model.parameters.wave_response
        seen["wave_harmonics"]=project.model.parameters.wave_harmonics
        seen["microwave_power"]=project.model.parameters.microwave_power
        raise RuntimeError("captured")
    monkeypatch.setattr(pulse_mod,"_trajectory",stop)
    with pytest.raises(RuntimeError,match="captured"):
        pulse_mod.integrate(p,Pulse(frequency=1.e5,duty=.5,power_on=420.,power_off=0.),initial=fake)
    assert seen==dict(wave_response="maxwell",wave_harmonics=5,microwave_power=420.)
