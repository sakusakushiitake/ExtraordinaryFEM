"""Independent checks of layer physics, tracers and high-level reconstruction."""
import json

import numpy as np
import pytest
from scipy.constants import electron_mass, elementary_charge

from extraordinaryfem import ArNRates, ArNState, Layer, LayerStudy, Project, Result
from extraordinaryfem import arn
from extraordinaryfem.cli import main
from extraordinaryfem.nonlinear import _Sheets
from validation import benchmark_vdf_46level as ref
from validation.phase6_tail import conditional_tail
from extraordinaryfem.studies import selectable


@pytest.mark.parametrize("gamma", [1, 3])
@pytest.mark.parametrize("frequency", [915e6, 2.45e9])
def test_uniform_mode_analytic(gamma, frequency):
    p = Layer(frequency_hz=frequency, density_span=0, drive_shape="sine", drive_v_m=100.,
              density_ratio=.85, gamma=gamma, cells=32)
    sol = p.solve(method="linear")
    # Pinned half sine: use the exact eigenvalue of the second difference.
    k = 2*p.cells*np.sin(np.pi/(2*p.cells))/p.length_m
    omega_sq = p.density_ratio*p.omega**2+gamma*p.te_ev*elementary_charge/electron_mass*k*k
    v = p.omega*elementary_charge*p.drive_v_m/electron_mass/abs(omega_sq-p.omega**2+1j*p.nu_s*p.omega)
    expected = .25*p.length_m*p.ncrit*p.density_ratio*electron_mass*p.nu_s*v*v
    assert sol["absorbed_w_m2"] == pytest.approx(expected, rel=1e-8)
    assert sol["power_error"] < 1e-9


def test_tangent_includes_static_component():
    solver = _Sheets(Layer(cells=18, harmonics=4))
    rng = np.random.default_rng(83)
    x = rng.normal(size=solver.zero.shape)*1e-4
    direction = rng.normal(size=x.shape)
    _, jac = solver._system(x, .4, True)
    h = 1e-8
    difference = (solver._system(x+h*direction, .4)[0]-solver._system(x-h*direction, .4)[0])/(2*h)
    np.testing.assert_allclose(jac@direction.ravel(), difference.ravel(), rtol=2e-6, atol=2e-8)


def test_harmonics_and_integrator():
    p = Layer(cells=32, nu_s=1.8e9, drive_v_m=500.)
    study = p.compare()
    assert study["numerically_verified"], study["checks"]
    assert study["experimentally_validated"] is False
    assert abs(study["comparison"]["time"]["relative_power"]) < .001
    hb = study["solutions"]["balance"]
    assert hb["particle_error"] < 1e-10 and hb["min_stretch"] > 0
    assert hb["harmonics"][2]["drag_w_m2"] > hb["harmonics"][3]["drag_w_m2"] > 0
    assert sum(h["drag_w_m2"] for h in hb["harmonics"]) == pytest.approx(hb["absorbed_w_m2"])
    assert np.max(np.abs(hb["profile"]["density_dc_fraction"])) > 1.e-6
    assert np.max(np.abs(hb["profile"]["ponderomotive_N"])) > 0
    json.dumps(study, allow_nan=False)


def test_small_signal_and_dc_scaling():
    p = Layer(cells=32, drive_v_m=2.)
    a, b = p.solve(), p.model_copy(update={"drive_v_m": 4.}).solve()
    assert a["absorbed_w_m2"]/p.solve(method="linear")["absorbed_w_m2"] == pytest.approx(1., rel=.01)
    for h in (0, 2):
        assert b["harmonics"][h]["field_peak_v_m"]/a["harmonics"][h]["field_peak_v_m"] == pytest.approx(4., rel=.01)


@pytest.mark.parametrize("method", ["linear", "balance", "time"])
def test_zero_field(method):
    out = Layer(drive_v_m=0.).solve(method=method)
    assert out["absorbed_w_m2"] == 0 and out["min_stretch"] == 1.
    assert out["particle_error"] < 1.e-12


def test_incomplete_time_integration_is_not_an_answer():
    x = Layer(cells=16, nu_s=1.e8).solve(method="time", max_cycles=3)
    assert not x["converged"] and x["reason"] == "cycle_limit"
    assert "absorbed_w_m2" not in x
    with pytest.raises(ValueError):
        Layer(density_span=2.)
    with pytest.raises(ValueError):
        LayerStudy(velocity_bins=37)
    with pytest.raises(ValueError):
        Layer(harmonics=9, phases=32)
    with pytest.raises(ValueError,match="matrix"):
        LayerStudy(harmonics=29,phases=128,cells=512)
    high=Layer(harmonics=21,phases=128,cells=16,drive_v_m=1.)
    assert high.solve()["absorbed_w_m2"]==pytest.approx(high.solve(method="linear")["absorbed_w_m2"],rel=.01)


def test_kinetic_quiet_and_forced():
    quiet = Layer(cells=16, drive_v_m=0.).kinetic(velocity_bins=48, distribution=True)
    np.testing.assert_allclose(np.sum(quiet["density_per_bin_m3"], axis=1),
                               Layer().ncrit*(.5+(np.arange(16)+.5)/16), rtol=1.e-12)
    assert abs(quiet["input_w_m2"]) < 1.e-12 and quiet["particle_error"] < 1.e-11
    p = Layer(cells=24, drive_v_m=1000., nu_s=1.8e9)
    a = p.kinetic(velocity_bins=64, tolerance=1.e-6, max_cycles=40, distribution=True)
    assert a["converged"] and a["input_w_m2"] > 0
    assert a["power_error"] < .02 and a["particle_error"] < 1.e-10
    assert np.min(a["density_per_bin_m3"]) >= 0
    assert not p.kinetic(velocity_bins=32, max_cycles=1)["converged"]
    with pytest.raises(ValueError, match="budget"):
        p.kinetic(velocity_bins=32, max_steps=16)


def state():
    return ArNState(Ar=1.e21, N=1.e19, N2=1.e20, Ar_meta=1.e17, Ar_plus=1.e16, N2_plus=1.e16,
                    ne=2.e16, Te=2., Tg=400., radius_m=.235, gap_m=.13)


def rates():
    return ArNRates(arn2_assoc_m6_s=1.e-43, arn_assoc_m6_s=2.e-43, arn_exc_assoc_m6_s=2.e-44,
                    arn_radiation_s=1.e5, arn_plus_ct_m3_s=1.e-21, arn2_break_m3_s=2.e-18,
                    arn2_to_arn_s=3.e4, arn_to_arn2_m6_s=2.e-43, arn_plus_dr_m3_s=2.e-14,
                    arn2_plus_dr_m3_s=1.e-13, arn_ionize_m3_s=1e-16, n2_b_exc_m3_s=1.e-16)


def test_arn_chemistry_native_independent():
    s, r = state(), rates()
    chem = arn.chemistry(s, r).compile()
    bath = {k:np.array([v]) for k,v in s.model_dump().items()}
    a, b, _ = arn._chemistry(bath, r)
    n = np.linspace(1.e11, 1.e14, len(arn.TRACERS))
    values = {k:v for k,v in s.model_dump().items() if k in chem.names}
    native = chem.evaluate(values|dict(zip(arn.TRACERS, n))|{"e": s.ne}, Tg=s.Tg, Te=s.Te)
    idx = [chem.names.index(k) for k in arn.TRACERS]
    np.testing.assert_allclose(np.array(native["source"])[idx], a[:,:,0]@n+b[:,0], rtol=1.e-12)
    np.testing.assert_allclose(np.array(native["jacobian"]).reshape(len(chem.names),-1)[np.ix_(idx,idx)],
                               a[:,:,0], rtol=1.e-12)
    assert np.max(np.abs(np.array(chem.A+[chem.z])@np.array(native["source"]))) < 1.e-13*max(abs(np.array(native["source"])))


def test_arn_rate_assumptions_and_transient():
    s = state()
    assert s.solve()["density_m3"]["ArN_plus"] is None
    with pytest.raises(ValueError):
        ArNRates(arn2_assoc_m6_s=-1e-43)
    y = s.solve(rates())
    assert y["residual"] < 1e-10
    assert max(s.solve(rates(),time_s=0.)["density_m3"].values()) == 0.
    z = s.solve(rates(),time_s=.02)
    for key, value in y["density_m3"].items():
        assert z["density_m3"][key] == pytest.approx(value, rel=1e-7)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    r = Project.from_template("swp_50ohm").set_parameters(tm_basis="radial", inner_power_fraction=1.,
        coherent=True, max_iterations=700, compute_device="cpu").solve()
    assert r.convergence["converged"] and r.assessment["balances"]["passed"]
    path = tmp_path_factory.mktemp("layer")/"source.h5"
    r.export(path)
    return path


@pytest.mark.slow
def test_frozen_transport_and_threshold(source):
    r = Result.load(source)
    digest = r.solution_id()
    a = r.screen_arn()
    assert a["transport_verified"] and a["experimentally_validated"] is False
    assert a["wafer_ion_ratio"]["ArN2_plus"] is None
    b = r.screen_arn({"arn2_assoc_m6_s":a["critical_arn2_association_m6_s"]}, fields=True)
    assert b["wafer_ion_ratio"]["ArN2_plus"] == pytest.approx(.05)
    assert b["feedback_required"] and np.min(b["density_m3"]["ArN2_plus"]) >= 0.
    assert max(b["residuals"].values()) < 1.e-7
    assert digest == r.solution_id()


@pytest.mark.slow
def test_layer_selection(source, tmp_path):
    r = Result.load(source)
    digest = r.solution_id()
    data = r.nonlinear_response(cells=24, time_reference=False, field_scale=.01)
    assert data["location"]["normal_current_rms"] == pytest.approx(max(r.series["resonance_normal_current_rms"]))
    assert data["local_only"] and not data["numerically_verified"]
    assert data["solutions"]["balance"]["converged"] and r.solution_id()==digest
    opts = tmp_path/"opts.json"
    opts.write_text('{"cells":24, "time_reference":false, "field_scale":0.01}',encoding="utf-8")
    target = tmp_path/"out.json"
    assert main(["nonlinear-layer",str(source),"--settings",str(opts),"-o",str(target)]) == 3
    assert json.loads(target.read_text())["comparison"] == data["comparison"]
    assert main(["arn-screen",str(source),"-o",str(target)]) == 0
    assert json.loads(target.read_text())["transport_verified"]
    r.model.parameters.coherent = False
    r.model.parameters.inner_power_fraction = .5
    with pytest.raises(ValueError, match="coherent"):
        r.nonlinear_response()


@pytest.mark.slow
def test_axis_projection_and_discrete_power(source):
    r = Result.load(source)
    out = r.nonlinear_swp(field_scale=.01, fields=True)
    linear = out["linear"]
    actual = out["nonlinear"]
    assert out["projection_error"] < 1.e-9
    assert actual["converged"] and not actual["warnings"]
    assert abs(out["relative_absorption"]) < .01
    assert actual["charge_error"] < 1.e-11 and actual["power_error"] < 1.e-7
    assert actual["spectrum"][2]["density_peak_fraction"] > 0
    assert len(actual["fields"]["heat_w_m3"]) == (r.mesh.material == 0).sum()
    assert np.min(actual["fields"]["heat_w_m3"]) >= 0
    assert linear["peak_dc_fraction"] == 0. and actual["peak_dc_fraction"] > 0.
    for response in (actual,linear):
        assert sum(h["drag_W"] for h in response["spectrum"]) == pytest.approx(response["absorbed_W"],rel=1.e-10)
    assert linear["spectrum"][1]["drag_W"]==pytest.approx(linear["absorbed_W"])
    assert abs(actual["spectrum"][2]["drag_W"])>0.
    assert not out["feedback"] and out["experimentally_validated"] is False
    assert not r.nonlinear_swp(max_iterations=3)["nonlinear"]["converged"]
    with pytest.raises(ValueError, match="max_nodes"):
        r.nonlinear_swp(max_nodes=100)


@pytest.mark.parametrize("attainable",[True,False])
def test_positive_amplitude_continuation(attainable):
    from extraordinaryfem.axis_harmonics import AxisStudy,at_absorbed_power
    class Response:
        spec=AxisStudy(field_scale=1.)
        def solve(self,*,fields,seed):
            a=self.spec.field_scale
            if seed is not None:
                assert isinstance(seed,float)
            if a>.5 and (not attainable or seed is None):
                return dict(converged=False,field_scale=a,reason="density_limit"),None
            return dict(converged=True,field_scale=a,absorbed_W=100.*a**3),float(a)
    s=Response()
    report,solution=at_absorbed_power(s,75.)
    assert s.spec.field_scale==1. and report["converged"]==attainable
    assert report["amplitude_history"][0]["reason"]=="density_limit"
    if attainable:
        assert report["amplitude_continued"] and report["absorbed_W"]==pytest.approx(75.,rel=1.e-5)
        assert solution==pytest.approx(.75**(1./3.),rel=1.e-5)
    else:
        assert solution is None and "absorbed_W" not in report


@pytest.mark.slow
def test_coupled_absorbed_power_and_hdf5(tmp_path):
    from extraordinaryfem.refinement import integrals
    p = Project.from_template("swp_50ohm").set_parameters(
        inner_power_fraction=1., wave_pressure=3., microwave_reference="absorbed",
        microwave_power=50., pressure=100., max_iterations=600, compute_device="cpu")
    r = p.solve(wave_response="nonlinear")
    assert p.model.parameters.wave_response == "linear"
    assert r.convergence["converged"], r.metadata["nonlinear_swp"]
    assert r.assessment["balances"]["passed"] and not r.assessment["provenance"]["experimentally_validated"]
    assert r.model.parameters.wave_response == "nonlinear"
    assert "nonlinear_swp" in r.warnings and r.stats["nonlinear_passes"] >= 2
    assert r.stats["nonlinear_heat_residual"] <= .001 and r.stats["nonlinear_power_error"] <= .005
    gas = r.mesh.kernel.gas_nodes
    assert r.nodes["q_mw"][gas]@r.mesh.kernel.volumes == pytest.approx(50., rel=1.e-9)
    vol = integrals(r.mesh)[1]
    for field in ("q_tm_carrier", "q_mw"):
        assert vol@r.cells[field] == pytest.approx(50., rel=1.e-9)
    assert not np.array_equal(r.cells["q_tm_carrier"], r.cells["q_mw"])
    mask=r.cells["longitudinal_step"]>np.pi/5
    assert r.stats["nonlinear_coarse_fraction"]==pytest.approx(vol[mask]@r.cells["q_mw"][mask]/50.)
    assert r.stats["pressure_coarse_fraction"]==pytest.approx(vol[mask]@r.cells["q_tm_carrier"][mask]/50.)
    assert r.stats["nonlinear_heat_shift"]==pytest.approx(vol@abs(r.cells["q_tm_carrier"]-r.cells["q_mw"])/100.)
    assert r.series["nonlinear_drag_W"].sum()==pytest.approx(r.stats["nonlinear_absorbed_W"],rel=1.e-10)
    assert r.stats["nonlinear_absorbed_W"]==pytest.approx(50.,rel=1.e-5)
    assert np.max(r.nodes["wave_density_h2"]) > 0
    assert r.metadata["nonlinear_swp"]["port_response"] == "linear_carrier"
    assert r.solution_id() == r.metadata["solution_id"]
    saved = Result.load(r.export(tmp_path/"nonlinear.h5"))
    assert saved.solution_id() == r.solution_id()
    assert saved.wave_solution().model.parameters.wave_response == "linear"


def test_feedback_rejects_unsupported_modes_and_incomplete_results():
    base = Project.from_template("swp_50ohm")
    with pytest.raises(ValueError, match="Nonlinear SWP"):
        base.solve(wave_response="nonlinear")
    p = base.set_parameters(wave_pressure=3., inner_power_fraction=1., microwave_reference="absorbed",
                            wave_response="nonlinear", pressure=100., microwave_power=50., max_iterations=2)
    with pytest.raises(ValueError, match="Nonlinear SWP"):
        Project(p.model).set_parameters(pressure_poles=4)
    r = p.solve()
    assert not r.convergence["converged"]
    assert "nonlinear_incomplete" in r.assessment["warnings"]["numerical_invalid"]
    assert not selectable(r.assessment,r.convergence)
    assert "nonlinear_density_peak" not in r.series


@pytest.mark.slow
def test_local_tail_preserves_chamber_state():
    from extraordinaryfem.vibration_tail import BANDS
    p = Project.from_template("swp_50ohm").with_ar_n2_physics("high_pressure",
        gas={"Ar":.5,"N2":.5}, pressure="2 Torr", size=.006, vibration_products=True, max_iterations=600)
    r = p.solve()
    digest = r.solution_id()
    t = r.vibration_tail()
    assert t["v4_diss_m3_s"] == pytest.approx(max(r.nodes["vibration_diss_rate"]), rel=1.e-10)
    assert t["local_only"] and t["conditional_diss_m3_s"] >= 0
    assert np.sum(t["conditional"]) == pytest.approx(1.)
    np.testing.assert_allclose(np.asarray(t["conditional"])@BANDS,[t["lo_ev"],t["hi_ev"]], atol=1.e-12)
    assert r.solution_id() == digest


@pytest.mark.parametrize("case", [ref.MW, ref.DC, ref.WAVE])
def test_conditional_tail(case):
    p = ref.solve(case)
    target = p@ref.BANDS
    y, count = conditional_tail(case, *target)
    assert count < 200 and y.min()>=0. and y.sum()==pytest.approx(1.)
    np.testing.assert_allclose(y@ref.BANDS, target, atol=1.e-12)
    assert y[-1]==pytest.approx(p[-1],rel=.02,abs=1.e-65)
