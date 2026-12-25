"""Phase 4 native general positive-ion transport: N4+ and N3+ cluster ions
(Blocks<6>/<7> Poisson, coupled ambipolar block), exact conservation, species-
resolved wafer fluxes and bit-for-bit legacy 3-ion invariance."""
import hashlib

import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem.config import CLUSTER_DEFAULTS, Model, ar_n2_physics
from extraordinaryfem.network import ar_n2_mechanism
from extraordinaryfem.studies import variable_class
from validation import screen_cluster_ions as sci

EXCITED = dict(mechanism=ar_n2_mechanism(fix_n_plus=True, n_excited=True), n_excited_model="state_resolved")
IONS = ("Ar_plus", "N2_plus", "N_plus", "N4_plus", "N3_plus")


def kang(**kw):
    return Project.from_template("kang_2011").set_parameters(size=.012, **kw)


# ------------------------------------------------------------------ legacy invariance
# sha256 of nodal fields and wafer fluxes from main @ e216709 (3-ion Blocks<5>).
KEYS = ("ne", "Te", "Tg", "Ar_plus", "N2_plus", "N_plus", "N", "N2_A", "Ar_meta", "potential")
MAIN = {
    "poisson": ({}, "354fc79ed90615ea06a9592adc963d8aa71c998dc20e9ce3cfb076eba0ce66cd", 96),
    "ambipolar": (dict(transport_model="ambipolar"), "2dbd43d67385b5cda7416a5df45b229b962e9e2ac021315585979e90eaf8203d", 254),
    "mixture": (dict(gas_model="mixture"), "168249753b9d377d02200ce4ab1032d9969a2059a5f6605c37795bb6116f1f66", 96),
    "momentum": (dict(ion_transport="momentum"), "43ccc973e246df22547fc91f53f45def6a16054a2108a39649e7c355741a0ba6", 112),
    "two_group": (dict(vibration_model="transport", n2_plus_closure="two_group"),
                  "3790951638f912c5ccdc4754e0dbc607d13abc90ad00cff5f305c48844e41ecc", 108),
}


def digest(r):
    h = hashlib.sha256()
    for k in KEYS:
        h.update(k.encode())
        h.update(np.ascontiguousarray(r.nodes[k], dtype="<f8").tobytes())
    for k in ("ion_flux", "N2_plus_flux", "N_flux"):
        h.update(np.ascontiguousarray(r.wafer.data[k], dtype="<f8").tobytes())
    return h.hexdigest()


@pytest.mark.slow
@pytest.mark.parametrize("case", list(MAIN))
def test_legacy_three_ion_bit_for_bit(case):
    params, expected, iterations = MAIN[case]
    r = kang(cold_rates="legacy", kinetic_grid="uniform", n2_rotation="forward_only",
             triplet_solver="scalar", **params).solve()
    assert r.convergence["converged"] and r.stats["iterations"] == iterations
    assert "N4_plus" not in r.nodes and "N4_plus_flux" not in r.wafer.data and "cluster_ions" not in r.stats
    assert digest(r) == expected


def test_controls_serialized_validated_and_classified():
    m = Model()
    dump = m.parameters.model_dump()
    assert CLUSTER_DEFAULTS.items() <= dump.items()
    assert not set(CLUSTER_DEFAULTS) & m.native().keys()
    p = kang(cluster_ions="n3_n4", n4_ar_efficiency=1., n4_b4=.9, n4_breakup_law="thorsteinsson_r29").model
    native = p.native()
    assert native["cluster_ions"] == 2. and native["n4_ar_efficiency"] == 1. and native["n4_b4"] == .9
    assert native["n4_breakup_law"] == 1.
    assert kang(cluster_ions="n4").model.native()["cluster_ions"] == 1.
    for key in ("cluster_ions", "n4_breakup_law"):
        assert variable_class(key) == "uncertainty"
    for key in ("n4_ar_efficiency", "n4_b4"):
        assert variable_class(key) == "calibration"
    with pytest.raises(ValueError, match="requires cluster_ions"):
        kang(n4_b4=.9)
    with pytest.raises(ValueError):
        kang(cluster_ions="n4", n4_b4=1.5)
    with pytest.raises(ValueError, match="Ar/N2 or N2"):
        kang(cluster_ions="n4", **{"gas.N2": 0.})
    for template in ("icp_ar_o2", "icp_sih4_ar"):
        with pytest.raises(ValueError):
            Project.from_template(template).set_parameters(cluster_ions="n4")
    with pytest.raises(ValueError, match="swp, icp or ccp"):
        Project.from_template("kang_2011").set_parameters(mode="dc_glow", cluster_ions="n4")


def test_preset_downgrade_resets_stale_flags():
    full = Project.from_template("kang_2011").with_ar_n2_physics("full", cluster_ions="n3_n4", n4_b4=.9)
    q = full.model.parameters
    assert (q.cluster_ions, q.n4_b4, q.vv_heating, q.n_excited_model) == ("n3_n4", .9, True, "state_resolved")
    p = full.with_ar_n2_physics("validated").model.parameters
    assert (p.ar_resonance_model, p.n_excited_model, p.vv_heating, p.cluster_ions, p.n4_b4) == \
        ("off", "off", False, "off", .5)
    v = ar_n2_physics("validated")
    assert v["cluster_ions"] == "off" and v["ar_resonance_model"] == "off" and v["vv_heating"] is False


# ------------------------------------------------------------------ conservation
CONSERVATION = {
    (cl, tm, gm): dict(cluster_ions=cl, transport_model=tm, gas_model=gm, tolerance=1e-4, max_iterations=600, **EXCITED)
    for cl in ("n4", "n3_n4") for tm in ("poisson", "ambipolar") for gm in ("reservoir", "mixture")}


@pytest.fixture(scope="module")
def solved():
    # The coarse ambipolar cold start has a slow plateau (also in legacy 3-ion
    # runs); continue each ambipolar solve from the matching Poisson state.
    out = {}
    for key, params in CONSERVATION.items():
        seed = out.get((key[0], "poisson", key[2])) if key[1] == "ambipolar" else None
        out[key] = kang(**params).solve(initial=seed)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("key", list(CONSERVATION))
def test_exact_conservation(solved, key):
    cl, tm, gm = key
    r = solved[key]
    s = r.stats
    assert r.convergence["converged"], key
    n_ions = 4 if cl == "n4" else 5
    assert s["cluster_ions"] == n_ions-3
    assert abs(s["particle_error"]) < 1e-3 and abs(s["N_balance_error"]) < 1e-3
    assert abs(s["cost_error"]) < 1e-12
    assert abs(s["energy_error"]) < 1e-4
    if gm == "mixture":
        assert abs(s["element_error"]) < 1e-9 and s["element_local_error"] < 1e-3
    if tm == "poisson":
        assert s["poisson_error"] < 1e-4 and s["current_divergence"] < 1e-6 and s["ion_local_error"] < 1e-3
    present = IONS[:n_ions]
    for ion in present:
        assert ion in r.nodes and ion+"_flux" in r.wafer.data and np.all(r.nodes[ion] >= 0)
    assert "N3_plus" not in r.nodes if n_ions == 4 else "N3_plus" in r.nodes
    # Species-resolved Bohm fluxes add up to the charge flux used by the balance.
    walls = sum(s[ion+"_wall_flux_s"] for ion in present)
    assert walls == pytest.approx(s["wall_ions_s"], rel=1e-12)
    wafer = sum(s[ion+"_wafer_flux_s"] for ion in present)
    area = r.wafer.data["area"]
    assert wafer == pytest.approx(float(np.sum(r.wafer.data["ion_flux"]*area)), rel=1e-9)
    for ion in present[3:]:
        assert s[ion+"_wafer_flux_s"] == pytest.approx(float(np.sum(r.wafer.data[ion+"_flux"]*area)), rel=1e-9)
        assert s[ion+"_fraction_avg"] > 0 and 0 < s[ion+"_wafer_flux_fraction"] < 1
    inventory = sum(s[ion+"_inventory"] for ion in present)
    assert s["N4_plus_fraction_avg"] == pytest.approx(s["N4_plus_inventory"]/inventory, rel=1e-3)
    # Pair creation by N2(A)/N2(a') associative ionization and cluster recombination.
    assert s["associative_ionization_s"] > 0 and s["N4_plus_recomb_s"] > 0
    assert ("N3_plus_recomb_s" in s) == (n_ions == 5)
    if tm == "ambipolar":
        ne = sum(r.nodes[ion] for ion in present)
        assert np.allclose(r.nodes["ne"], ne, rtol=1e-12, atol=0.)


@pytest.mark.slow
def test_poisson_and_ambipolar_agree(solved):
    for cl in ("n4", "n3_n4"):
        a, p = solved[(cl, "ambipolar", "reservoir")].stats, solved[(cl, "poisson", "reservoir")].stats
        assert a["N4_plus_fraction_avg"] == pytest.approx(p["N4_plus_fraction_avg"], rel=.3)


@pytest.mark.slow
def test_weak_cluster_limit_matches_legacy():
    """At 10 Pa without N2(a') the N4+ share is ~1e-5: the general transfer-edge
    layout must reproduce the legacy 3-ion solution of the same equations."""
    legacy = kang().solve().stats
    r = kang(cluster_ions="n4").solve()
    s = r.stats
    assert r.convergence["converged"] and s["N4_plus_fraction_avg"] < 1e-4 and s["associative_ionization_s"] == 0.
    for key in ("ne_avg", "Te_max", "absorbed"):
        assert s[key] == pytest.approx(legacy[key], rel=2e-3), key


@pytest.mark.slow
def test_continuation_momentum_and_stage_cache():
    p = kang(cluster_ions="n3_n4", charge_solver="mixed", **EXCITED)
    r = p.solve()
    assert r.convergence["converged"] and r.stats["charge_factor_precision"] == 32.
    init = r.initial_state()
    assert {"N4_plus", "N3_plus"} <= init.keys()
    again = p.solve(initial=r)
    assert again.convergence["converged"] and again.stats["iterations"] < 10
    assert again.stats["N4_plus_fraction_avg"] == pytest.approx(r.stats["N4_plus_fraction_avg"], rel=1e-3)
    m = kang(cluster_ions="n3_n4", ion_transport="momentum", **EXCITED).solve()
    assert m.convergence["converged"] and "N4_plus_ur" in m.nodes and "N3_plus_uz" in m.nodes
    assert m.stats["ion_momentum_residual"] < 1e-3 and abs(m.stats["particle_error"]) < 1e-3
    c = kang(cluster_ions="n4", sheath_domain="mean", charge_solver="mixed").solve()
    assert c.convergence["converged"] and c.stats["charge_stage_reused"] == 1.


# ------------------------------------------------------------------ 2D ICP benchmarks
BY = {c["label"]: c for c in sci.CASES}


def bench(label, cluster="n3_n4"):
    case = BY[label]
    r = sci.make_project(case, dict(cluster_ions=cluster)).solve()
    s = r.stats
    point = sci.probe_point(case)
    names = [k for k in ("ne", "N2_plus", "N_plus", "N3_plus", "N4_plus") if k in r.nodes]
    pr = {k: float(v[0]) for k, v in r.sample([point], names, material=0).items()}
    return r, s, pr


@pytest.mark.slow
def test_singh_30mtorr_n2_table2():
    r, s, pr = bench("singh_30mT_N2_400Wabs")
    assert r.convergence["converged"] and abs(s["cost_error"]) < 1e-12
    n3_wafer = s["N3_plus_wafer_flux_s"]/s["N2_plus_wafer_flux_s"]
    n_bulk, n3_bulk = pr["N_plus"]/pr["N2_plus"], pr["N3_plus"]/pr["N2_plus"]
    print(dict(N_N2p_probe=n_bulk, N3_N2p_probe=n3_bulk, N3_N2p_wafer=n3_wafer,
               N3_N2p_vol=s["N3_plus_inventory"]/s["N2_plus_inventory"],
               N4_ne_vol=s["N4_plus_fraction_avg"], N4_ne_probe=pr["N4_plus"]/pr["ne"]))
    # Singh & Graves (2000) Table II at 400 W (net): N+/N2+ = 0.11, N3+/N2+ = 0.08.
    assert .05 < n_bulk < .5 and .01 < n3_bulk < .15 and .01 < n3_wafer < .15
    assert s["N4_plus_fraction_avg"] < .05


@pytest.mark.slow
def test_scan_450mtorr_90n2_matches_screening():
    r, s, pr = bench("scan_60Pa_90N2")
    assert r.convergence["converged"] and abs(s["particle_error"]) < 1e-3
    print(dict(N4_ne_vol=s["N4_plus_fraction_avg"], N4_wafer=s["N4_plus_wafer_flux_fraction"], Tg_max=s["Tg_max"]))
    # Phase 3B post-solve screening (nominal volume N4+/ne = 0.142).
    assert s["N4_plus_fraction_avg"] == pytest.approx(.142, rel=.3)
    assert s["N4_plus_wafer_flux_fraction"] > s["N4_plus_fraction_avg"]


@pytest.mark.slow
def test_2torr_self_consistent_n4():
    r, s, pr = bench("2000mT_N2_50", "n4")
    assert r.convergence["converged"] and abs(s["particle_error"]) < 1e-3 and abs(s["N_balance_error"]) < 1e-3
    print(dict(N4_ne_vol=s["N4_plus_fraction_avg"], N4_wafer=s["N4_plus_wafer_flux_fraction"],
               Tg_max=s["Tg_max"], iterations=s["iterations"]))
    # Phase 3B screening: 27.5 % volume / 45.7 % wafer; the self-consistent
    # transport depletes N2+ further (N4+ is the dominant cold-edge ion).
    assert s["N4_plus_fraction_avg"] > .2 and s["N4_plus_wafer_flux_fraction"] > .457


@pytest.mark.slow
def test_combined_n3n4_and_v4_with_stage_cache():
    """Wave 6/7 combined high_pressure preset (Blocks<7> + V4 Blocks<2>) and
    mixed-precision StageCache reuse (empty-factor guard)."""
    from extraordinaryfem import ar_n2_physics
    p = Project.from_template("kang_2011").set_parameters(
        **ar_n2_physics("high_pressure", pressure="450 mTorr", gas={"Ar": .1, "N2": .9},
                        gas_heat=True, size=.006, max_iterations=800, relaxation=.25))
    r = p.solve()
    s = r.stats
    assert r.convergence["converged"]
    assert abs(s["particle_error"]) < 1e-3 and abs(s["N_balance_error"]) < 1e-3
    assert abs(s["vibration_error"]) < 1e-3 and abs(s["gas_energy_error"]) < 1e-3
    assert abs(s["cost_error"]) < 1e-12
    assert abs(s["vibration_vv_W"] - s["gas_vv_W"]) < 1e-12
    assert s["N4_plus_fraction_avg"] > .1 and s["N3_plus_fraction_avg"] > .05
    c = kang(cluster_ions="n3_n4", sheath_domain="mean", charge_solver="mixed").solve()
    assert c.convergence["converged"] and c.stats["charge_stage_reused"] == 1.
    assert c.stats["charge_factor_precision"] in (32., 64.)
