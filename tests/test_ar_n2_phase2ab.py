"""Phase 2A two-state Ar(4s) resonance trapping and Phase 2B state-resolved
N(2D), N(2P) and N2(a') kinetics (design 2026-12-22 §6, §8)."""
import math

import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem import chemistry
from extraordinaryfem.chemistry import CrossSections, load
from extraordinaryfem.collision_data import excited_state_moments
from extraordinaryfem.config import Model, R1_CONTROLS
from extraordinaryfem.network import ar_n2_mechanism, Mechanism
from extraordinaryfem.studies import VARIABLE_CLASSES
from validation import ar_n2_kinetics_benchmark as bench

CONTROLS = dict(ar_resonance_model=("off", "two_state"), ar_trapping_mode=("continuous", "asymptotic"),
                n_excited_model=("off", "state_resolved"))
NEW = {"Ar_res4", "Ar_res2", "N_2D", "N_2P", "N2_ap"}
NEW_MOMENTS = NEW | {"N2_diss_2D"}
FULL = ar_n2_mechanism(fix_n_plus=True, ar_resonance=True, n_excited=True)
AR_ONLY = ar_n2_mechanism(fix_n_plus=False, ar_bc_split=False, pooling_heat="legacy", ar_resonance=True)


# ---------------------------------------------------------------- controls
def test_controls_hidden_and_registered():
    p = Project.from_template("kang_2011")
    dump = p.model.parameters.model_dump()
    native = p.model.native()
    assert not CONTROLS.keys() & dump.keys()
    assert not {"ar_res_two_state", "ar_trapping", "n_exc_resolved", "chamber_radius", "rx_N_step",
                "rx_N_step_scale", "ar_res_coupled", "ar_res_dt_scale"} & native.keys()
    assert not {"n_excited_stepwise", "n_excited_stepwise_scale"} & p.model.mechanism.model_dump().keys()
    assert not CONTROLS.keys() & R1_CONTROLS
    for key in CONTROLS:
        assert VARIABLE_CLASSES[key] == "uncertainty"
    q = p.set_parameters(mechanism=FULL, ar_resonance_model="two_state", ar_trapping_mode="thin",
                         n_excited_model="state_resolved")
    native = q.model.native()
    assert native["ar_res_two_state"] == 1 and native["ar_trapping"] == 1 and native["n_exc_resolved"] == 1
    assert native["chamber_radius"] == q.model.geometry.radius
    assert q.model.parameters.model_dump()["ar_trapping_mode"] == "thin"
    for mode, code in (("continuous", 0), ("asymptotic", 2)):
        assert q.set_parameters(ar_trapping_mode=mode).model.native()["ar_trapping"] == code


@pytest.mark.parametrize("key", list(CONTROLS))
def test_controls_rejected(key):
    value = CONTROLS[key][1]
    for template in ("icp_sih4_ar", "icp_ar_o2"):
        with pytest.raises(ValueError, match=key):
            Project.from_template(template).set_parameters(**{key: value})
    p = Project.from_template("kang_2011").set_parameters(mechanism=FULL)
    extra = {"ar_resonance_model": "two_state"} if key == "ar_trapping_mode" else {}
    with pytest.raises(ValueError, match="Hybrid MCC"):
        p.set_parameters(electron_samples=256, hybrid_iterations=1, **extra, **{key: value})
    if key == "ar_trapping_mode":
        with pytest.raises(ValueError, match="ar_trapping_mode requires"):
            p.set_parameters(**{key: value})
        return
    with pytest.raises(ValueError, match="requires tracers"):
        Project.from_template("kang_2011").set_parameters(**{key: value})
    data = p.set_parameters(**{key: value}).model.model_dump()
    data["chemistry"] = "a"*64
    with pytest.raises(ValueError, match="requires iaa-2023"):
        Model.model_validate(data)


def test_native_require_without_tracers(monkeypatch):
    native = Model.native
    p = Project.from_template("kang_2011").set_parameters(size=.006, pressure="50 mTorr")
    for flag, match in (("ar_res_two_state", "Ar_res4"), ("n_exc_resolved", "N_2D")):
        monkeypatch.setattr(Model, "native", lambda m, f=flag: dict(native(m), **{f: 1.}))
        with pytest.raises(ValueError, match=match):
            p.solve()


# ------------------------------------------------------------ rate moments
def test_rate_only_moments_invariance():
    base = CrossSections(n=1200)
    xs = CrossSections(n=1200, ar_resonance_model="two_state", n_excited_model="state_resolved")
    assert set(xs.channels) - set(base.channels) == NEW_MOMENTS
    assert list(xs.channels)[:len(base.channels)] == list(base.channels)
    assert not any(k.endswith("_loss") for k in NEW_MOMENTS)
    for k in base.channels:
        np.testing.assert_array_equal(xs.channels[k], base.channels[k])
    for name in ("mt", "elastic"):
        a, b = getattr(base, name), getattr(xs, name)
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
    assert len(base.processes) == len(xs.processes)
    for a, b in zip(base.processes, xs.processes):
        assert a[:3] == b[:3]
        np.testing.assert_array_equal(a[3], b[3])
    # Exact parent blocks, unfiltered target-local indices.
    raw = load()
    blocks = {g: [c for c in raw if c.gas == g] for g in ("Ar", "N", "N2")}
    for (gas, index), (name, threshold) in excited_state_moments("two_state", "state_resolved").items():
        parent = blocks[gas][index]
        assert parent.threshold == threshold and parent.kind == "EXCITATION"
        np.testing.assert_array_equal(xs.channels[name], parent.interpolate(xs.u))
    # EEDF and swarm untouched.
    mix = {"Ar": .8, "N2": .2}
    a, b = base.solve(mix, np.array([30., 100.])), xs.solve(mix, np.array([30., 100.]))
    np.testing.assert_array_equal(a["F"], b["F"])
    for k in a["rates"]:
        np.testing.assert_array_equal(a["rates"][k], b["rates"][k])
    assert all(b["rates"][k].max() > 0 for k in NEW)


def test_rate_table_and_selection():
    ref, _, f0 = chemistry.rate_table("iaa-2023", "two_term", .2, 400., 6.67, 13.56e6)
    table, _, f1 = chemistry.rate_table("iaa-2023", "two_term", .2, 400., 6.67, 13.56e6,
                                        ar_resonance_model="two_state", n_excited_model="state_resolved")
    np.testing.assert_array_equal(f0, f1)
    assert set(table) - set(ref) == NEW_MOMENTS
    for k in ref:
        np.testing.assert_array_equal(table[k], ref[k])
    # Canonical ~omit selection keeps one duplicate; moments are unaffected.
    key = chemistry.select("iaa-2023", [129])
    sel = CrossSections(key, n=1200, ar_resonance_model="two_state", n_excited_model="state_resolved")
    full = CrossSections(n=1200, ar_resonance_model="two_state", n_excited_model="state_resolved")
    for k in NEW:
        np.testing.assert_array_equal(sel.channels[k], full.channels[k])
    with pytest.raises(ValueError, match="iaa-2023"):
        CrossSections("a"*64, ar_resonance_model="two_state")
    with pytest.raises(ValueError, match="Unknown"):
        excited_state_moments("bogus")


# ------------------------------------------------------- trapping formulae
LAMBDA = (106.666e-9, 104.822e-9)
A = (1.19e8, 5.10e8)
M_AR = 39.948*1.66053906660e-27
KB = 1.380649e-23


def k0(level, n_ar, tg):
    return LAMBDA[level]**3/(8*math.pi)*3.*A[level]*n_ar*math.sqrt(M_AR/(2*math.pi*KB*tg))


def eta(tau, mode):
    if mode == "thin":
        return 1.
    if mode == "asymptotic":
        return min(1., 1.60/(max(tau, 1e-12)*math.sqrt(math.pi*math.log(max(tau, 1.0001)))))
    return 1./(1.+tau*math.sqrt(math.pi*math.log(1.+tau))/1.60)


def test_trapping_formulae():
    ratio = k0(1, 1e21, 400.)/k0(0, 1e21, 400.)
    assert ratio == pytest.approx(4.067, abs=1e-3)
    assert eta(0., "continuous") == eta(0., "thin") == 1.
    for tau in (1e2, 1e3, 1e4, 1e6):
        # The continuous fit stays below the Holstein asymptote (thin >
        # asymptotic > continuous) and approaches it at large tau.
        assert eta(tau, "thin") > eta(tau, "asymptotic") > eta(tau, "continuous")
    assert eta(1e8, "continuous")/eta(1e8, "asymptotic") > .95
    assert eta(1e3, "continuous") < 1e-3


def test_mechanism_partition_and_conservation():
    names = [t.name for t in FULL.states]
    assert names[:2] == ["N2_B", "N2_C"] and NEW <= set(names)
    rx = {r.name: r for r in FULL.reactions}
    up = [rx[f"{s}_mix_up"] for s in ("Ar_res4", "Ar_res2")]
    down = [rx[f"{s}_mix_down"] for s in ("Ar_res4", "Ar_res2")]
    assert sum(r.prefactor for r in up) == pytest.approx(2.0e-13)   # Kimura total, not duplicated
    for u, d, gap in zip(up, down, (.07, .28)):
        assert d.prefactor/u.prefactor == 2. and u.activation_ev == pytest.approx(gap)
        assert u.electron_loss_ev == -d.electron_loss_ev == pytest.approx(gap)
        # Detailed balance k_up/k_down = (g_j/g_m) exp(-dE/Te)
        assert u.rate(1.5)/d.rate(1.5) == pytest.approx(.5*math.exp(-gap/1.5))
    k = {s: rx[f"{s}_to_B"].prefactor+rx[f"{s}_to_C"].prefactor for s in ("Ar_res4", "Ar_res2")}
    assert k["Ar_res4"] == pytest.approx(.8e-17) and k["Ar_res2"] == pytest.approx(5.4e-17)
    assert k["Ar_res2"]/k["Ar_res4"] == pytest.approx(6.75)
    # Trapped radiation is native only.
    assert not any(r.radiation_ev and set(r.reactants) & {"Ar_res4", "Ar_res2"} for r in FULL.reactions)
    assert rx["N2D_quench_N2"].activation_ev == pytest.approx(510*8.617333262145e-5)
    assert rx["N2D_quench_N2"].gas_heat_ev == rx["N2P_quench_N2"].gas_heat_ev == 0.
    assert rx["N2ap_rad"].radiation_ev == 8.398 and "N4_plus" not in FULL.elements
    assert Mechanism.model_validate(FULL.model_dump()) == FULL
    m = ar_n2_mechanism(n_excited=True, base=Mechanism(n_excited_stepwise=3e-15))
    assert m.controls(Project.from_template("kang_2011").model.parameters)["rx_N_step"] == 3e-15
    # Default: Kimura & Kasugai k43/k44 (no legacy prefactor), scale hidden at 1.
    ctl = FULL.controls(Project.from_template("kang_2011").model.parameters)
    assert FULL.n_excited_stepwise is None and not {"rx_N_step", "rx_N_step_scale"} & ctl.keys()


# ------------------------------------------------------- end-to-end solves
def check_nodes(r, mode):
    nodes = r.mesh.kernel.gas_nodes
    t4, t2 = r.nodes["tau_ar_res4"][nodes], r.nodes["tau_ar_res2"][nodes]
    np.testing.assert_allclose(t2/t4, k0(1, 1, 1)/k0(0, 1, 1), rtol=1e-12)
    for t, key in ((t4, "eta_ar_res4"), (t2, "eta_ar_res2")):
        np.testing.assert_allclose(r.nodes[key][nodes], [eta(x, mode) for x in t], rtol=1e-12)


@pytest.fixture(scope="module")
def pure_ar():
    out = {}
    for mode in ("continuous", "thin"):
        p = Project.from_template("kang_2011").set_parameters(
            pressure="50 mTorr", size=.006, **{"gas.N2": 0.}, mechanism=AR_ONLY,
            ar_resonance_model="two_state", ar_trapping_mode=mode)
        out[mode] = p.solve()
    return out


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["continuous", "thin"])
def test_pure_ar(pure_ar, mode):
    r = pure_ar[mode]
    s = r.stats
    assert r.convergence["converged"]
    assert s["ar_res_coupled"] == 1.   # coupled (Ar_meta, Ar_res4, Ar_res2) block solve
    assert abs(s["cost_error"]) < 1e-12
    assert abs(s["particle_error"]) < 1e-3
    assert s["ar_resonance_radiation_W"] > 0 and s["event_ar_res4_step_s"] > 0
    assert s["tau_ar_res2_avg"]/s["tau_ar_res4_avg"] == pytest.approx(4.067, abs=1e-3)
    for key in ("Ar_res4", "Ar_res2", "Ar_meta"):
        assert abs(s[f"{key}_balance_error"]) < 1e-2
    check_nodes(r, mode)
    print(mode, {k: s[k] for k in ("ar_resonance_radiation_W", "tau_ar_res4_avg", "tau_ar_res2_avg",
                                   "eta_ar_res4_avg", "eta_ar_res2_avg", "ar_res_voigt_a_max")})
    if mode == "thin":
        trapped = pure_ar["continuous"]
        nodes = r.mesh.kernel.gas_nodes
        assert s["eta_ar_res4_avg"] == 1.
        assert trapped.stats["eta_ar_res4_avg"] < 1e-2
        # Untrapped resonance decay drains Ar_meta through electron mixing.
        assert np.mean(r.nodes["Ar_meta"][nodes]) < .6*np.mean(trapped.nodes["Ar_meta"][nodes])
        assert np.mean(r.nodes["Ar_res2"][nodes]) < 1e-2*np.mean(trapped.nodes["Ar_res2"][nodes])


def full_stack(case, **extra):
    params = dict(size=.006, vibration_model="transport", n2_predissociation="iaa_full",
                  n2_plus_closure="two_group", ar_resonance_model="two_state",
                  n_excited_model="state_resolved", mechanism=FULL, **extra)
    if case == "kang_2011":
        return Project.from_template(case).set_parameters(pressure="50 mTorr", **{"gas.N2": .2}, **params)
    return bench.build_singh_2000_model(power_W=400., **params)


def ratios(r, case):
    point = r.sample([bench.PROBES[case]], ["N_plus", "N2_plus", "N", "N2"], material=0)
    ion = float(point["N_plus"][0]/point["N2_plus"][0])
    atom = float(point["N"][0]/point["N2"][0])
    return ion, atom, ion/atom


@pytest.mark.slow
@pytest.mark.parametrize("case", ["kang_2011", "singh_2000"])
def test_full_stack(case, monkeypatch):
    r = full_stack(case).solve()
    s = r.stats
    assert r.convergence["converged"]
    assert abs(s["cost_error"]) < 1e-12
    assert abs(s["particle_error"]) < 1e-3
    assert abs(s["N_balance_error"]) < 1e-2
    assert abs(s["vibration_error"]) < 1e-2
    for key in ("N_2D", "N_2P", "N2_ap", "Ar_res4", "Ar_res2", "N2_A", "Ar_meta"):
        assert abs(s[f"{key}_balance_error"]) < 1e-2
    assert s["cost_N_step_W"] > 0 and s["event_N_excited_step_s"] > 0
    # Surface ledger: quenched N(2D,2P) return as N except gamma_N (uniform here).
    gamma = r.model.parameters.wall_n_recombination
    lost = sum(s[f"{x}_{side}_loss_s"] for x in ("N_2D", "N_2P") for side in ("wafer", "wall", "window"))
    assert s["N_excited_return_s"] == pytest.approx((1-gamma)*lost, rel=1e-12)
    assert s["N_excited_return_s"] <= s["N_wall_source_s"]
    nodes = r.mesh.kernel.gas_nodes
    atoms = {k: float(np.mean(r.nodes[k][nodes])) for k in ("N", "N_2D", "N_2P")}
    if case == "kang_2011":
        assert s["ar_resonance_radiation_W"] > 0
        assert s["tau_ar_res2_avg"]/s["tau_ar_res4_avg"] == pytest.approx(4.067, abs=1e-3)
        check_nodes(r, "continuous")
    ion, atom, double = ratios(r, case)
    print(case, f"N+/N2+={ion:.4g} N/N2={atom:.4g} (N+/N2+)/(N/N2)={double:.4g}", atoms)

    # Without the excited-state wall return the atoms quenched at the walls
    # are lost from the N budget and ground N collapses.
    native = Model.native
    monkeypatch.setattr(Model, "native", lambda m: dict(native(m), n_exc_wall_return=0.))
    off = full_stack(case).solve()
    assert off.convergence["converged"]
    assert off.stats["N_excited_return_s"] == 0.
    assert np.mean(off.nodes["N"][nodes]) < .5*atoms["N"]
    print(case, "no wall return", "N+/N2+={:.4g} N/N2={:.4g} double={:.4g}".format(*ratios(off, case)))


def test_p0_n2_diss_2d_threshold_and_n2ap_vib():
    """Wave 3 Advisor P0 regressions: no subthreshold N(2D) and N2(a') vib sink active."""
    from extraordinaryfem.chemistry import CrossSections
    xs_full = CrossSections(n2_predissociation="iaa_full", n_excited_model="state_resolved")
    xs_core = CrossSections(n2_predissociation="core4", n_excited_model="state_resolved")
    u = xs_full.u
    assert np.all(xs_full.channels["N2_diss_2D"][u < 12.1377] == 0.)
    assert np.all(xs_full.channels["N2_diss_2D"] <= xs_full.channels["N2_diss"])
    assert np.all(xs_full.channels["N2_diss_2D"] >= 0.)
    # Block 20 (a 1Pi_g) yields 2 N(4S) only, so below 12.1377 eV iaa_full == core4 == 0.
    assert np.all(xs_core.channels["N2_diss_2D"][u < 12.1377] == 0.)
    assert np.any(xs_full.channels["N2_diss_2D"][u > 13.0] > 0.)
    # Combined state-resolved + V-V heating closes vibrational balance.
    r = full_stack("singh_2000", vv_heating=True, wall_n_recombination=.20).solve()
    assert r.convergence["converged"]
    assert abs(r.stats["vibration_error"]) < 1e-3
    assert abs(r.stats["cost_error"]) < 1e-12
    assert r.stats["vibration_vv_W"] == pytest.approx(r.stats["gas_vv_W"], rel=1e-10, abs=1e-12)
