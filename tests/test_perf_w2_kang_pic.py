"""Wave 2 solver certification, ordered probes and sharded PIC regressions."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest

from extraordinaryfem import Project, _core
from validation.phase2b_2b import CASES_C2, settings

pytestmark = pytest.mark.perf


@pytest.fixture
def threads():
    old = _core.rate_threads()
    try:
        yield _core.set_omp_threads
    finally:
        _core.set_omp_threads(old)


def kang(limit, tolerance=.001):
    return Project.from_template("kang_2011").with_ar_n2_physics(
        "high_pressure", pressure="2000 mTorr", gas={"Ar": .5, "N2": .5},
        gas_heat=True, size=.006, max_iterations=limit, tolerance=tolerance, relaxation=.25)


def test_unfinished_strict_newton_is_not_certified(threads):
    threads(6)
    result = kang(185, tolerance=.1).solve()
    stats = result.stats
    assert stats["residual"] < .1
    assert stats["vibration_newton_residual"] > 1.e-9
    assert stats["vibration_newton_exhausted"] > 0
    assert not result.convergence["converged"]


def test_kang_certification(threads):
    threads(6)
    start = perf_counter()
    result = kang(800).solve()
    stats = result.stats
    print("Kang 6 mm", stats["iterations"], perf_counter() - start)
    assert result.convergence["converged"]
    assert stats["vibration_newton_residual"] <= 1.e-9
    assert stats["anderson_restarts"] == 1
    assert "anderson_fallback_iteration" not in stats
    for key, target in dict(Tg_max=717.02491, vibration_T_max=6287.01852,
                            vibration_T_high_max=25372.968, vibration_vv_W=7.641569).items():
        assert stats[key] == pytest.approx(target, rel=.001)
    for key in ("vibration_error", "vibration_lo_error", "vibration_hi_error",
                "gas_energy_error", "energy_error", "particle_error"):
        assert abs(stats[key]) < .001


def test_ordered_witness_refinement(monkeypatch, threads):
    threads(2)
    cache, state = settings(CASES_C2[0])
    states = sorted([state, replace(state, Te=1.927)], key=cache.state_key)
    prepare = cache.prepare
    raised = []

    def probe(s, retain, counters):
        if s.Te == states[1].Te * (1 + .375 * .012):
            raised.append(True)
            raise RuntimeError("later witness")
        counters["direct_solves"] += 1
        return dict(ionization_N=1., attachment_N=0., mobility_N=1.)

    monkeypatch.setattr(cache, "_direct", probe)
    monkeypatch.setattr(cache, "prepare", lambda states, **kw: kw["level"])
    assert prepare(states) == cache.level + 1
    assert raised and cache.stats["witness_checks"] == 1
    assert cache.stats["rejected_steps"] == 1


@pytest.mark.parametrize("splitting,blocking", [
    ("centered", False), ("end", False), ("centered", True), ("end", True)])
def test_sharded_pic(threads, tmp_path, splitting, blocking):
    project = Project.from_template("pic_ar_20pa").set_parameters(
        pic_particles=8192, pic_cycles=12, pic_average=4, pic_steps=512,
        ne_initial=8.e14, pic_cells=48, pic_splitting=splitting,
        pic_blocking=blocking, secondary_emission=.25 if blocking else 0.)
    threads(4)
    path = tmp_path / "pic.npz"
    result = project.solve(checkpoint=path)
    resumed = project.solve(checkpoint=path, resume=True)
    assert resumed.metadata["resumed_at"] == 8
    s = result.series
    for key in s:
        if key.startswith("pic_"):
            assert s[key].tobytes() == resumed.series[key].tobytes(), key
    stats = result.stats
    assert stats["particle_error"] == 0
    assert abs(stats["pic_charge_error"]) < 1.e-12
    if blocking:
        assert stats["pic_secondary_count"] > 0
    for key, axis in (("pic_eedf", "energy_ev"), ("pic_iedf", "pic_ion_energy")):
        assert s[key].sum() * np.diff(s[axis])[0] == pytest.approx(1.)
    voltage = .5 * (s["pic_voltage"] + np.roll(s["pic_voltage"], -1))
    # A blocking capacitor adds cycle-to-cycle covariance absent from the phase means.
    assert np.mean(voltage * s["pic_current"]) == pytest.approx(
        stats["pic_W_m2"], rel=1.e-5 if blocking else 1.e-12)
    threads(1)
    serial = project.solve().stats
    for key, tol in (("ne_avg", .1), ("pic_W_m2", .25)):
        assert stats[key] == pytest.approx(serial[key], rel=tol)
