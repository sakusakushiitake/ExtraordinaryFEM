"""Offline state-to-state invariants and Phase 3A cross-checks."""
from dataclasses import replace
import json

import numpy as np
import pytest

from validation import benchmark_vdf_46level as bench


def test_morse_and_electron_balance():
    assert len(bench.E) == 46
    assert np.max(abs(bench.E[:16] - bench.IAA)) < .0012
    assert bench.E[-1] == pytest.approx(9.483, abs=.001)
    rates = bench.electrons(.66)
    flux = np.exp(-bench.E[:, None]/.66) * rates
    np.testing.assert_allclose(flux, flux.T, rtol=1e-13)


@pytest.mark.parametrize("model", ["A", "B", "C"])
def test_simplex_and_energy_ledger(model):
    for case in bench.cases():
        p = bench.solve(case, model)
        assert p.shape == (46,)
        assert np.all(p >= 0)
        assert abs(p.sum()-1) < 5e-16
        vt, vv = bench.escape(case, model)
        loss = p[-1]*(vt*bench.E[-1] + (p[1:]*vv) @ (bench.E[-1]+np.diff(bench.E)))
        power = (p @ bench.linear(case) @ bench.E - loss)*case.n2*bench.EV*.001
        assert power == pytest.approx(bench.heat(case, p, model=model), rel=1e-8)


@pytest.mark.parametrize("base", [bench.MW, bench.WAVE])
def test_thermal_equilibrium_from_warmer_start(base):
    c = replace(base, ne=0, gamma=0)
    expected = np.exp(-bench.E/(bench.K*c.Tg))
    p = bench.solve(c, initial=expected**(1/1.1))
    np.testing.assert_allclose(p, expected/expected.sum(), atol=1e-10, rtol=0)
    assert abs(bench.heat(c, p)) < np.finfo(float).eps


def test_harmonic_zero_and_phase3a():
    c = bench.WAVE
    assert bench.heat(c, bench.solve(c), np.arange(46)*.288) == 0
    tv = 6972
    q = bench.vib.populations(tv)
    expected = bench.vib.vv_coefficient(c.Tg, tv)*c.n2**2*bench.EV*.001
    assert bench.heat(c, q, bench.IAA, "A") == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("T,peak", [(300, 2.5e-20), (600, 9e-20)])
def test_fig1(T, peak):
    w = np.arange(2, 46)
    rate = bench.vv_rate(T, 1, w)
    assert 6 <= w[rate.argmax()] <= 9
    assert max(rate) == pytest.approx(peak, rel=.25, abs=0)
    assert rate[-1] < max(rate)/100
    assert np.all(np.diff(bench.vv_rate(T, 1, w, "B")) > 0)


def test_guerra_microwave_flattening_and_falloff():
    p = bench.solve(bench.MW)
    assert bench.metrics(bench.MW, p)[1] == pytest.approx(6200, rel=.02)
    assert p[40] < .1*p[30] < p[15]
    np.testing.assert_allclose(p[[8, 20, 30]], [.01, .001, .00001], rtol=.5)
    old = replace(bench.MW, Te=.8, atom_scale=.2)
    assert bench.solve(old, open_top=False)[30] == pytest.approx(.000926, rel=.001)
    assert bench.solve(old)[30] > .0009
    assert bench.solve(replace(bench.MW, Te=.8))[30] < .00004


def test_v4_equilibrium_and_energy():
    for c in bench.cases():
        eq = bench.thermal(c.Tg)
        state = eq @ bench.BANDS
        np.testing.assert_array_equal(bench.reconstruct(c, *state), eq)
        assert all(x == 0 for x in bench.sources(c, *state).values())
        state = bench.solve(c) @ bench.BANDS
        p = bench.reconstruct(c, *state)
        s = bench.sources(c, *state)
        assert s["Q_VV"] == pytest.approx(bench.heat(c, p)*1e3/(c.n2*bench.EV), rel=1e-12)
        i, j, _, k, r = bench.exchanges(c.Tg, bench.E, "A")
        net = c.n2*(k*p[i+1]*p[j]-r*p[i]*p[j+1])
        dp = np.zeros_like(p)
        for level, sign in [(i, 1), (i+1, -1), (j, -1), (j+1, 1)]:
            np.add.at(dp, level, sign*net)
        np.testing.assert_allclose(dp @ bench.BANDS, [s["VV_lo"], s["VV_hi"]], rtol=1e-11)
        residual = s["VV_lo"] + s["VV_hi"] + s["Q_VV"]
        assert abs(residual) <= 4*np.finfo(float).eps*max(map(abs, s.values()))


def test_tables_and_simplex():
    tables = [bench.LOW, bench.TREANOR, bench.HIGH, bench.TAIL, (bench.H_AXIS, bench.FULL[1])]
    assert sum(a.nbytes+p.nbytes for a, p in tables) < 550000
    for axis, rows in tables:
        assert np.all(np.diff(axis) > 0)
        assert np.all(rows >= 0)
    states = np.vstack((np.eye(3), np.random.default_rng(5).dirichlet([.4]*3, 300)))
    for state in states[:, :2]*bench.E[[7, 45]]:
        p = bench.reconstruct(bench.MW, *state)
        assert p.min() >= 0
        assert abs(p.sum()-1) < 2e-15
        np.testing.assert_allclose(p @ bench.BANDS, state, atol=5e-15, rtol=0)


def test_limited_vv_transfer():
    for c in bench.cases():
        state = bench.solve(c) @ bench.BANDS
        rates = bench.sources(c, *state)
        final, scale = bench.limited_step(state, [rates["VV_lo"], rates["VV_hi"]])
        assert 0 <= scale <= 1
        assert np.all(bench.reconstruct(c, *final) >= 0)
        assert final.sum()+scale*rates["Q_VV"] == pytest.approx(state.sum(), abs=1e-14)


def test_summary():
    raw = bench.OUTPUT.read_bytes()
    assert len(raw) < 35000
    data = json.loads(raw)
    assert data["schema"] == "vdf46-v2"
    assert len(data["rows"]) == len(list(bench.cases())) == 38
    assert data == bench.summary()
    v4 = np.array(data["MAPE"]["V4"])
    assert np.all(v4 < data["MAPE"]["V2"])
    assert np.all(v4 < [2, 6, 1, 6])
