import numpy as np
import pytest
from extraordinaryfem.chemistry import BUILTIN, CrossSections, KB, rate_table
from extraordinaryfem.local_rates import build_local

REFINED = dict(kinetic_grid="refined", n2_rotation="reversible")


@pytest.mark.parametrize("tg", [300., 600., 800.])
@pytest.mark.parametrize("cells", [600, 800, 1200, 2400])
@pytest.mark.parametrize("fraction", [0., .01, .1, .49, .5, .9, 1.])
def test_cold_inverse(cells, tg, fraction):
    xs = CrossSections(tg=tg, n=cells, **REFINED)
    mix = {k: v for k, v in {"N2": fraction, "Ar": 1.-fraction}.items() if v}
    density = 50./(KB*tg)
    targets = np.array([.04, .058, .060, .08, .15, .25, .55])
    for freq, ei in [(0., False), (915.e6, True)]:
        omega = 2*np.pi*freq/density
        sol = xs.inverse(mix, targets, np.array([0., 1.e-6, 1.e-4, .003])[:, None],
                         density, omega, ei, cold_extension=True)
        np.testing.assert_allclose(sol["temperature"], np.tile(targets, 4), rtol=1.e-8)
        assert np.isfinite(sol["F"]).all() and np.min(sol["F"]) >= -1.e-16
        assert not sol["cold_extension"].reshape(-1, len(targets))[:, -2:].any()
        assert np.all(sol["field_td"][sol["cold_extension"]] == 0.)


@pytest.mark.slow
@pytest.mark.parametrize("method, coulomb", [("two_term", "off"), ("maxwellian", "off"),
                                              ("two_term", "ee"), ("two_term", "ee_ei")])
def test_rate_tables(method, coulomb):
    kw = dict(**REFINED, cold_rates="extended")
    inlet = rate_table(BUILTIN, method, .5, 300., 50., 915.e6, 600, coulomb, **kw)
    local = build_local(BUILTIN, method, 50., 915.e6, 600, coulomb, ((300.,), (.5,), (0.,)), **kw)
    for rates, u, f in (inlet, local):
        assert .058 in rates["temperature"] and .060 in rates["temperature"]
        assert np.all(np.diff(rates["temperature"]) > 0)
        assert np.isfinite(rates["N2_loss"]).all()
        assert len(u) == f.shape[1] > 600


@pytest.mark.slow
@pytest.mark.parametrize("fraction", [.1, .5, 1.])
def test_uniform_coulomb_inlet_and_zero_field(fraction):
    table, u, f = rate_table(BUILTIN, "two_term", fraction, 300., 10., 915.e6,
                             1200, "ee_ei", cold_rates="extended")
    x = table["ionization_grid"]
    assert x[-1] == .003
    assert not np.any(table["cold_extension"])
    assert np.all(np.isfinite(f)) and np.min(f) >= 0.
    np.testing.assert_allclose(f@(u**1.5)*.1/1.5, np.tile(table["temperature"], len(x)), rtol=1.e-8)
    density = 10./(KB*300.)
    mix = {"N2": fraction, "Ar": 1.-fraction}
    sw = CrossSections()._swarm(mix, 2*np.pi*915.e6/density)
    for ratio in x:
        obs = sw.direct(0., density, density*ratio, density*ratio)
        assert obs.status == "ok", (ratio, obs.status)
        assert obs.stats["row_error"] < 1.e-8 and obs.stats["temperature"] < .058


@pytest.mark.slow
@pytest.mark.parametrize("cells", [600, 800, 1200])
def test_production_grid_fast_and_slow(cells):
    args = (BUILTIN, "two_term", 10., 915.e6, cells, "ee_ei", ((300.,), (.1,), (0.,)))
    fast, u, f = build_local(*args, fast=True, cold_rates="extended")
    slow, _, g = build_local(*args, fast=False, cold_rates="extended")
    assert np.all(1.5*fast["temperature"] > u[0])
    assert (.06 in fast["temperature"]) == (cells != 600)
    np.testing.assert_allclose(f, g, rtol=1.e-12, atol=1.e-25)
    for key in ("N2_loss", "N2_rotation_loss", "Ar_ion", "mobility_N", "diffusion_N"):
        np.testing.assert_allclose(fast[key], slow[key], rtol=1.e-11, atol=1.e-28)


@pytest.mark.parametrize("refined", [False, True])
def test_streamed_reconstruction(monkeypatch, refined):
    from extraordinaryfem import local_rates
    args = (BUILTIN, "two_term", 50., 915.e6, 800, "off", ((300., 450.), (.5,), (0., .05)))
    kw = REFINED if refined else {}
    full, u, f = build_local(*args, cold_rates="extended", **kw)
    local_rates.build_local.cache_clear()
    monkeypatch.setattr(local_rates, "EEPF_VALUES", f.size//2)
    try:
        table, _, blocks = build_local(*args, cold_rates="extended", **kw)
        assert isinstance(blocks, local_rates.DistributionBlocks)
        for name in full:
            np.testing.assert_array_equal(table[name], full[name])
        w = np.zeros((2, len(f)))
        w[0, [0, 10, 11, -1]] = .25
        w[1, [20, -20]] = .5
        np.testing.assert_allclose(blocks.average(w), w@f, rtol=1.e-13, atol=1.e-26)
    finally:
        local_rates.build_local.cache_clear()


def test_inlet_warm_branch_preserved():
    args = (BUILTIN, "two_term", .1, 300., 10., 915.e6)
    old, _, f = rate_table(*args)
    new, _, g = rate_table(*args, cold_rates="extended")
    indices = np.searchsorted(new["temperature"], old["temperature"])
    np.testing.assert_array_equal(new["temperature"][indices], old["temperature"])
    np.testing.assert_array_equal(g[indices], f)
    np.testing.assert_array_equal(new["N2_loss"][indices], old["N2_loss"])


@pytest.mark.parametrize("fraction, d, tv, x, target", [
    (.46, .2, 3400., .003, .07212387), (.54, 0., 5500., .0005, .43307649)])
def test_near_thermal_boundary(fraction, d, tv, x, target):
    from extraordinaryfem.local_rates import gas_mixture
    xs = CrossSections(vibrational_temperature=tv)
    n = 50./(KB*300)
    omega = 2*np.pi*915.e6/n
    mixture = gas_mixture(fraction, d)
    sw = xs._swarm(mixture, omega)
    zero = sw.direct(0., n, x*n, x*n)
    assert zero.status == "ok"
    assert .058 < zero.stats["temperature"] < target
    sol = xs.inverse(mixture, [.058, target], x, n, omega, cold_extension=True, zero_anchor=True)
    assert sol["cold_extension"].tolist() == [True, False]
    np.testing.assert_allclose(sol["temperature"], [.058, target], rtol=1.e-8)
    assert sol["field_td"][1] > 0.


@pytest.mark.slow
def test_adaptive_identity_and_refined_reconstruction():
    from extraordinaryfem import Project
    from extraordinaryfem.local_rates import PlasmaCache
    project = Project.from_template("kang_2011").set_parameters(size=.012, rate_cache="adaptive")
    before = PlasmaCache(project.model)
    refined = project.set_parameters(**REFINED)
    after = PlasmaCache(refined.model)
    assert before.model_key != after.model_key
    r = refined.solve()
    assert r.convergence["converged"]
    assert r.stats["reconstruction_normalization_error"] < 1.e-8
    assert r.series["eedf"]@r.series["energy_width_ev"] == pytest.approx(1.)
    assert "cold_eedf" not in r.warnings
