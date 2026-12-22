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


@pytest.mark.parametrize("model", ["A", "B"])
def test_simplex_and_energy_ledger(model):
    for case in bench.cases():
        p = bench.solve(case, model)
        assert p.shape == (46,)
        assert np.all(p >= 0)
        assert abs(p.sum()-1) < 5e-16
        power = p @ bench.linear(case) @ bench.E * case.n2 * bench.EV * .001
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
    assert bench.heat(c, q, bench.IAA, "B") == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("T,peak", [(300, 2.5e-20), (600, 9e-20)])
def test_fig1(T, peak):
    w = np.arange(2, 46)
    rate = bench.vv_rate(T, 1, w)
    assert 6 <= w[rate.argmax()] <= 9
    assert max(rate) == pytest.approx(peak, rel=.25, abs=0)
    assert rate[-1] < max(rate)/100
    assert np.all(np.diff(bench.vv_rate(T, 1, w, "B")) > 0)


def test_guerra_microwave_flattening_and_falloff():
    row = bench.compare(bench.MW)
    assert row["Tv_01"] == pytest.approx(6200, rel=.1)
    assert row["Tv_high"] > 2*row["Tv_eff"]
    p = bench.solve(bench.MW)
    assert p[40] < .1*p[30] < p[15]


def test_summary():
    raw = bench.OUTPUT.read_bytes()
    assert len(raw) < 30000
    data = json.loads(raw)
    assert data["schema"] == "vdf46-v1"
    assert len(data["rows"]) == len(list(bench.cases())) == 38
    assert data["phase4"]["10-60Pa"] and data["phase4"]["2-3Torr"]
    for row in data["rows"]:
        assert {"Tv_eff", "Tv_01", "treanor_vstar", "Q_VV_V3_mW",
                "Q_VV_V3_surrogate_mW", "Q_VV_V2_surrogate_mW",
                "Q_VV_V2_suppressed_mW", "p_15_ratio"} <= row.keys()
        ratios = [row[k+"_ratio"] for k in ("Q", "p_vge4", "p_4_6", "p_14_24")]
        assert row["trigger"] == any(abs(1/r-1) > .1 for r in ratios)
