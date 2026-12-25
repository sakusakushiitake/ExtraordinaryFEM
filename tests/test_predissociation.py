"""Phase 1A changes product moments only, including on adaptive rate curves."""
import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem.chemistry import BUILTIN, CrossSections, duplicate_groups, load, rate_table, select
from extraordinaryfem.collision_data import N2_PREDISSOCIATION_MODES as MODES, n2_predissociation_table
from extraordinaryfem.local_rates import PlasmaCache, build_local

GAP = "N2_prediss_gap_ev"


@pytest.mark.parametrize("template", ["icp_sih4_ar", "icp_ar_o2"])
def test_controls(template):
    p = Project.from_template(template)
    assert p.model.parameters.n2_predissociation == "legacy"
    assert p.model.parameters.model_dump()["n2_predissociation"] == "legacy"
    for mode in MODES[1:]:
        with pytest.raises(ValueError, match="n2_predissociation"):
            p.set_parameters(n2_predissociation=mode)
    with pytest.raises(ValueError, match="Hybrid MCC"):
        Project.from_template("kang_2011").set_parameters(
            n2_predissociation="iaa_full", electron_samples=256, hybrid_iterations=1)


@pytest.mark.parametrize("mode", MODES[1:])
def test_manifest(mode):
    with pytest.raises(ValueError, match="iaa-2023"):
        CrossSections("a"*64, n2_predissociation=mode)
    key = select(BUILTIN, [group[0] for group in duplicate_groups(load())])
    full = CrossSections(n2_predissociation=mode)
    filtered = CrossSections(key, n2_predissociation=mode)
    for k in ("N2_diss", "N2_C", GAP):
        np.testing.assert_array_equal(filtered.channels[k], full.channels[k])


def test_gates_and_operator():
    legacy = CrossSections()
    assert GAP not in legacy.channels
    blocks = [c for c in load() if c.gas == "N2"]
    u = legacy.u
    for mode in MODES[1:]:
        xs = CrossSections(n2_predissociation=mode)
        np.testing.assert_equal(xs.mt, legacy.mt)
        np.testing.assert_equal(xs.elastic, legacy.elastic)
        np.testing.assert_equal(xs.processes, legacy.processes)
        gap = np.zeros_like(u)
        surviving = legacy.channels["N2_C"].copy()
        for index, (eta, gate) in n2_predissociation_table(mode).items():
            if gate is None:
                continue
            branch = eta * blocks[index].interpolate(u) * (u >= gate)
            gap += branch * (gate - blocks[index].threshold)
            if index == 19:
                surviving -= branch
        np.testing.assert_array_equal(xs.channels["N2_C"], surviving)
        np.testing.assert_array_equal(xs.channels[GAP], gap)
        assert np.any(gap) == (mode == "iaa_full")


def test_maxwellian_ratios():
    # 5 meV midpoint grid resolves the incident gates to the precision of §3.2.
    def rates(mode):
        xs = CrossSections(n=24000, n2_predissociation=mode)
        return xs.coefficients(xs.maxwell([1.5, 2., 2.5, 3., 4., 5.]))["N2_diss"]

    residual = rates("legacy")
    for mode, expected in [
        ("core4", [2.245, 2.085, 2.003, 1.955, 1.903, 1.876]),
        ("iaa_full", [4.144, 3.046, 2.642, 2.441, 2.246, 2.151]),
    ]:
        ratio = rates(mode) / residual
        print(mode, ratio)
        np.testing.assert_allclose(ratio, expected, atol=.0005, rtol=0)


@pytest.mark.parametrize("method", ["two_term", "maxwellian"])
@pytest.mark.parametrize("local", [False, True])
def test_fixed_composition(method, local):
    def table(mode):
        if local:
            return build_local(BUILTIN, method, 6.666, 13.56e6, 1200, "off",
                               ((400.,), (.05,), (0.,)), n2_predissociation=mode)
        return rate_table(BUILTIN, method, .05, 400., 6.666, 13.56e6, n2_predissociation=mode)

    results = list(map(table, MODES))
    assert len({id(r) for r in results}) == 3
    reference, grid, eedf = results[0]
    assert GAP not in reference
    for mode, (rates, u, f) in zip(MODES[1:], results[1:]):
        np.testing.assert_array_equal(u, grid)
        np.testing.assert_array_equal(f, eedf)
        assert rates.keys() == reference.keys() | {GAP}
        for k in reference.keys() - {"N2_diss", "N2_C"}:
            np.testing.assert_array_equal(rates[k], reference[k], err_msg=k)
        assert np.any(rates[GAP]) == (mode == "iaa_full")
    assert results[0][0]["N2_diss"][-1] < results[1][0]["N2_diss"][-1] < results[2][0]["N2_diss"][-1]


@pytest.mark.slow
@pytest.mark.parametrize("cache", ["off", "adaptive"])
def test_kang(cache):
    nitrogen = []
    identities = set()
    for mode in MODES:
        p = Project.from_template("kang_2011").set_parameters(
            pressure="50 mTorr", size=.006, rate_cache=cache, n2_predissociation=mode, **{"gas.N2": .05})
        if cache == "adaptive":
            provider = PlasmaCache(p.model)
            identities.add(provider.model_key)
            assert (GAP in provider.keys) == (mode != "legacy")
        r = p.solve()
        assert r.convergence["converged"]
        assert abs(r.stats["cost_error"]) < 1e-4
        costs = {k for k in r.stats if k.startswith("cost_") and k.endswith("_W")}
        if mode == "legacy":
            baseline = costs
        assert costs == baseline
        assert not any("prediss" in k for k in costs)
        nitrogen.append(float(np.mean(r.nodes["N"][r.mesh.kernel.gas_nodes])))
        print(cache, mode, nitrogen[-1], r.stats["cost_error"])
    if cache == "adaptive":
        assert len(identities) == 3
    assert nitrogen[0] < nitrogen[1] < nitrogen[2]
