"""Klein–Rosseland reference on the original data, independent of kinetic bins."""
import numpy as np
import pytest

from extraordinaryfem.chemistry import BUILTIN, EV, KB, load
from extraordinaryfem.kinetic_grid import grid, rotation_moment, rotation_weights


def reference(tg, temperatures):
    g = KB*tg/EV
    channels = [c for c in load() if c.level >= 0]
    pops = {c.level: c.degeneracy*np.exp(-c.start_ev/g) for c in channels}
    points, weights = np.polynomial.legendre.leggauss(8)
    result = np.zeros(len(temperatures))
    for c in channels:
        eps = c.threshold
        a, b = max(c.energy[0], eps), min(c.energy[-1], 120.)
        knots = np.unique(np.clip(np.r_[c.energy, np.geomspace(a, b, 100)], a, b))
        d = np.diff(knots)[:, None]*.5
        x = knots[:-1, None]+d*(1+points)
        w = x*c.interpolate(x)*d*weights*eps*pops[c.level]/sum(pops.values())
        for i, t in enumerate(temperatures):
            # At thermal equilibrium compare the derivative, not two vanishing rates.
            factor = eps/g**2 if t == g else -np.expm1(eps*(1/t-1/g))
            result[i] += np.sum(w*np.exp(-x/t))*factor
    return result


@pytest.mark.parametrize("tg", [300., 450., 600., 800.])
def test_thermal_work(tg):
    g = KB*tg/EV
    ts = [g, .04, .05, .06, .08, .10, .15, 1., 2., 5.]
    exact = reference(tg, ts)
    for low, split in ((.02, 1.), (.01, 1.), (.005, 1.), (.01, 2.)):
        u, widths = grid(1200, 120., True, low, split)
        weights = rotation_weights(BUILTIN, u, 120., tg)
        moment = rotation_moment(u, weights, tg)
        assert np.all(weights >= 0)
        f = np.exp(-u/g)
        assert abs(moment @ f) < 1.e-14*(abs(moment) @ f)
        actual = np.array([moment @ (np.exp(-u/t)*(u/t**2 if t == g else 1.)) for t in ts])
        assert np.all(actual*exact > 0)
        errors = abs(actual/exact-1.)
        if low <= .01:
            assert max(errors[:-3]) < .05
            assert max(errors[-3:]) < .005


def test_nonuniform_landau_direct_pairs():
    from extraordinaryfem import _core
    e = np.r_[np.linspace(0., 1., 101), np.linspace(1.1, 4., 30)]
    u = (e[1:]+e[:-1])/2
    f = .6*np.exp(-u/.5)+.4*np.exp(-u/1.5)
    ds = np.diff(u)
    slope = -np.diff(f)/ds
    mean = np.diff(f)/np.diff(np.log(f))
    kernel = np.minimum.outer(e[1:-1], e[1:-1])**1.5
    exact = (kernel*(np.outer(slope, mean)-np.outer(mean, slope)))@ds
    observed = np.asarray(_core.landau_flux(f, e))
    assert observed[0] == observed[-1] == 0.
    np.testing.assert_allclose(observed[1:-1], exact, atol=2.e-14)
    assert abs(ds@observed[1:-1]) < 1.e-14
    assert np.max(np.abs(_core.landau_flux(np.exp(-u/.4), e))) < 1.e-14


@pytest.mark.parametrize("tv", [None, 1200.])
def test_native_work_and_vibration(tv):
    from extraordinaryfem.chemistry import CrossSections
    xs = CrossSections(tg=400., n=800, kinetic_grid="refined", n2_rotation="reversible",
                       vibrational_temperature=tv)
    mix = {"Ar": .1, "N2": .9}
    N = 50./(KB*xs.tg)
    omega = 2*np.pi*915.e6/N
    sw = xs._swarm(mix, omega)
    assert bool(sw.last_up) == bool(tv)
    if tv:
        i, j, down, up = xs.pairs
        assert np.any((xs.u[j]<1.) & (xs.u[i]>1.))
        eq = xs.widths*xs.u*np.exp(-xs.u/(KB*tv/EV))
        np.testing.assert_allclose(eq[i]*down, eq[j]*up, rtol=1.e-12, atol=1.e-80)
    else:
        assert sw.direct(0., N).status == "ok"
    f = np.random.default_rng(2).random(len(xs.u))
    for field in [None, .5, 45.]:
        if field:
            state = sw.direct(field, N, N*1.e-6, N*1.e-6, True)
            assert state.status == "ok"
            assert state.stats["row_error"] < 1.e-8
            f = np.asarray(state.F)
        reported = xs.coefficients(f)["N2_rotation_loss"]*.9
        assert sw.rotational_work(f) == pytest.approx(reported, rel=1.e-12, abs=1.e-32)
        with pytest.raises(ValueError):
            sw.rotational_work(f[:-1])
