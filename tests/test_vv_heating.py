"""Single-Tv anharmonic N2 V–V exchange and coupled power balances."""
import numpy as np
import pytest

from extraordinaryfem import Project, vibration
from extraordinaryfem.chemistry import BUILTIN, EV, KB
from extraordinaryfem.network import ar_n2_mechanism
from extraordinaryfem.studies import VARIABLE_CLASSES
from extraordinaryfem.vibration import heavy_table, vv_coefficient, vv_kernel


def test_controls_and_legacy_tables():
    project = Project.from_template("kang_2011")
    assert VARIABLE_CLASSES["vv_heating"] == "uncertainty"
    assert "vv_heating" not in project.model.parameters.model_dump()
    assert project.model.native()["vv_heating"] == 0
    for template in ("icp_ar_o2", "icp_sih4_ar", "kang_2011"):
        with pytest.raises(ValueError, match="vv_heating"):
            Project.from_template(template).set_parameters(vv_heating=True)
    with pytest.raises(ValueError, match="requires N2"):
        project.set_parameters(gas={"Ar": 1.}, vibration_model="transport", vv_heating=True)
    enabled = project.set_parameters(vibration_model="transport", vv_heating=True)
    assert enabled.model.native()["vv_heating"] == 1
    assert enabled.model.parameters.model_dump()["vv_heating"]
    legacy = heavy_table(BUILTIN)
    off = heavy_table(BUILTIN, vv_heating=False)
    assert "rx_vib_phi_vv" not in legacy
    assert legacy.keys() == off.keys()
    for key in legacy:
        assert legacy[key].tobytes() == off[key].tobytes()


@pytest.mark.parametrize("model", ["legacy_surrogate", "ssh_resonant", "ssh_suppressed"])
def test_balance_and_sign(model):
    table = heavy_table(BUILTIN, vv_heating=True, vv_rate_model=model)
    knots = table["rx_vib_T"]
    diagonal = np.r_[knots, .5*(knots[1:] + knots[:-1])]
    assert np.all(vv_coefficient(diagonal, diagonal, vv_rate_model=model) == 0.)
    assert np.all(table["rx_vib_phi_vv"] > 0.)
    T = np.linspace(200., 3000., 29)[:, None]
    Tv = np.geomspace(300., 15000., 57)
    np.testing.assert_array_equal(np.sign(vv_coefficient(T, Tv, vv_rate_model=model)), np.sign(Tv-T))
    for fn in (vv_kernel, vv_coefficient):
        assert np.all(fn(T, Tv, levels=np.arange(16)*.289, vv_rate_model=model) == 0.)


@pytest.mark.parametrize("model", ["legacy_surrogate", "ssh_resonant", "ssh_suppressed"])
def test_single_pair_limit_and_density(model):
    # Only (1,1) -> (0,2), so the incoming pair count is halved.
    levels = np.array([0., .29, .57])
    T = 1200.
    weights = np.exp(-levels*EV/(KB*T))
    p1 = weights[1]/weights.sum()
    limit = .5*(vibration._vv_rate(T, 1, 2, model))*p1**2*.01**2*EV/KB
    for tv in (T, T+1.e-7, T-1.e-7):
        assert vv_kernel(T, tv, levels=levels, vv_rate_model=model) == pytest.approx(limit, rel=1.e-9, abs=0.)
    pressure = np.array([0., 1., 2., 4.])
    density = pressure/(KB*T)
    heat = EV*density**2*vv_coefficient(T, 4500., vv_rate_model=model)
    np.testing.assert_array_equal(heat, heat[1]*np.array([0., 1., 4., 16.]))


@pytest.mark.parametrize("offset", [-1., 0., 1.])
def test_native_affinity(monkeypatch, offset):
    # Pin the native energy -> Tv lookup to isolate the affinity from
    # the evolving energy solution. Tg is between gas table knots.
    T = 337.25
    def pinned(*args, **kwargs):
        data = heavy_table(*args, **kwargs)
        return dict(data, rx_vib_Tv=np.full_like(data["rx_vib_Tv"], T+offset),
                    rx_vib_phi_vv=np.full_like(data["rx_vib_phi_vv"], 1.e-20))
    monkeypatch.setattr(vibration, "heavy_table", pinned)
    r = Project.from_template("kang_2011").set_parameters(
        size=.006, gas_temperature=T, gas_heat=False, vibration_model="transport",
        vv_heating=True, max_iterations=2).solve()
    nodes = r.mesh.kernel.gas_nodes
    assert np.all(r.nodes["Tv"][nodes] == T+offset)
    assert np.all(np.sign(r.nodes["q_vv"][nodes]) == offset)
    expected = EV*r.nodes["N2"][nodes]**2*(1./T-1./(T+offset))*1.e-20
    np.testing.assert_allclose(r.nodes["q_vv"][nodes], expected, rtol=1.e-12, atol=0.)


@pytest.mark.parametrize("pressure,cache", [(50, "off"), (50, "adaptive"), (2000, "off")])
@pytest.mark.parametrize("model", ["legacy_surrogate", "ssh_resonant", "ssh_suppressed"])
def test_chamber(pressure, cache, monkeypatch, model):
    options = dict(tolerance=1.e-5) if pressure == 50 else dict(
        max_iterations=800, relaxation=.25, n2_predissociation="iaa_full",
        n2_plus_closure="two_group",
        mechanism=ar_n2_mechanism(fix_n_plus=True, pooling_heat="pintassilgo_2017"))
    fraction = .2 if pressure == 50 else .5
    p = Project.from_template("kang_2011").set_parameters(
        size=.006, pressure=f"{pressure} mTorr", gas={"Ar": 1-fraction, "N2": fraction},
        gas_heat=True, vibration_model="transport", rate_cache=cache, **options)
    before = p.solve()
    assert before.convergence["converged"]
    assert "vibration_vv_W" not in before.stats and "q_vv" not in before.nodes
    if pressure == 50 and cache == "off":
        off = p.set_parameters(vv_heating=False).solve()
        for key in before.nodes:
            assert before.nodes[key].tobytes() == off.nodes[key].tobytes()
    def report(label, stats):
        print(pressure, cache, label, *(stats.get(k, 0.) for k in (
            "Tg_max", "vibration_vv_W", "gas_vv_W", "vibration_error", "gas_energy_error")))

    report("off", before.stats)
    monkeypatch.setattr(vibration, "heavy_table",
                        lambda *a, **kw: heavy_table(*a, **kw, vv_rate_model=model))
    r = p.set_parameters(vv_heating=True).solve()
    assert r.convergence["converged"]
    s = r.stats
    report(model, s)
    assert abs(s["vibration_error"]) < 1.e-3
    assert abs(s["gas_energy_error"]) < 1.e-2
    assert s["worst_power_error"] < .01
    assert s["vibration_vv_W"] > 0
    assert s["vibration_vv_W"] == pytest.approx(s["gas_vv_W"], rel=1.e-10, abs=1.e-12)
    assert s["Tg_max"] > before.stats["Tg_max"]
    nodes = r.mesh.kernel.gas_nodes
    np.testing.assert_array_equal(np.sign(r.nodes["q_vv"][nodes]),
                                  np.sign((r.nodes["Tv"]-r.nodes["Tg"])[nodes]))


def test_ssh_normalization_and_mismatch():
    for T in (300., 1000., 3000.):
        w = np.arange(2, 46)
        k = vibration._vv_rate(T, 1, w, "ssh_resonant")
        np.testing.assert_allclose(k, 8e-21*(T/300)**1.5*w, atol=0)
        np.testing.assert_allclose(vibration._vv_rate(T, 1, w, "legacy_surrogate")/k, 3.125)
        expected = np.exp(-.28*(np.hypot(w-1, 6)-6)*np.cbrt(300/T))
        np.testing.assert_allclose(vibration._vv_rate(T, 1, w)/k, expected)
    with pytest.raises(ValueError):
        vv_kernel(300, 1000, vv_rate_model="unknown")
