"""Wave 5 refinements: Kimura & Kasugai (2010) N(2D,2P) stepwise ionization,
coupled Ar(4s) neutral block and the Ar/N2 physical preset API."""
import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem.config import AR_N2_LEVELS, Model, ar_n2_physics
from extraordinaryfem.network import Mechanism, ar_n2_mechanism
from validation import ar_n2_kinetics_benchmark as bench

QE = 1.602176634e-19
STACK = dict(n2_predissociation="iaa_full", n2_plus_closure="two_group", vib_ct_v4_rate=1e-16)


def full_mechanism(**base):
    return ar_n2_mechanism(fix_n_plus=True, ar_bc_split=True, pooling_heat="pintassilgo_2017",
                           ar_resonance=True, n_excited=True, base=Mechanism(**base))


# ------------------------------------------------------- stepwise ionization
def test_stepwise_controls_hidden_and_legacy():
    m = Mechanism()
    assert "n_excited_stepwise" not in m.model_dump() and "n_excited_stepwise_scale" not in m.model_dump()
    assert m.model_dump_json() == Mechanism.model_validate_json(m.model_dump_json()).model_dump_json()
    p = Project.from_template("kang_2011").model.parameters
    assert not {"rx_N_step", "rx_N_step_scale"} & m.controls(p).keys()
    assert Mechanism(n_excited_stepwise_scale=0.).controls(p)["rx_N_step_scale"] == 0.
    legacy = Mechanism(n_excited_stepwise=9e-15)
    assert legacy.controls(p)["rx_N_step"] == 9e-15 and "rx_N_step_scale" not in legacy.controls(p)
    assert Mechanism.model_validate(legacy.model_dump()).n_excited_stepwise == 9e-15
    with pytest.raises(ValueError, match="n_excited_stepwise_scale"):
        Mechanism(n_excited_stepwise=3e-15, n_excited_stepwise_scale=.5)
    with pytest.raises(ValueError):
        Mechanism(n_excited_stepwise_scale=-1.)


def singh(power, **base):
    return bench.build_singh_2000_model(power_W=power, size=.006, n_excited_model="state_resolved",
                                        vv_heating=True, mechanism=full_mechanism(**base), **STACK)


@pytest.fixture(scope="module")
def singh_400():
    return {key: singh(400., **base).solve() for key, base in
            (("kimura", {}), ("off", dict(n_excited_stepwise_scale=0.)),
             ("double", dict(n_excited_stepwise_scale=2.)), ("legacy", dict(n_excited_stepwise=9e-15)))}


@pytest.mark.slow
def test_kimura_stepwise_energy_and_scale(singh_400):
    for key, r in singh_400.items():
        s = r.stats
        assert r.convergence["converged"], key
        assert abs(s["cost_error"]) < 1e-13, key
    off = singh_400["off"].stats
    assert off["cost_N_step_W"] == 0. and off["event_N_excited_step_s"] == 0.
    for key in ("kimura", "double", "legacy"):
        s = singh_400[key].stats
        assert s["event_N_excited_step_s"] > 0
        # Physical thresholds (12.15 eV for N(2D), 10.96 eV for N(2P)) are
        # charged per event, never the fitted activation energies 13.07/11.25.
        mean_ev = s["cost_N_step_W"]/(QE*s["event_N_excited_step_s"])
        assert 10.96-1e-9 <= mean_ev <= 12.15+1e-9, (key, mean_ev)
    assert singh_400["double"].stats["cost_N_step_W"] > singh_400["kimura"].stats["cost_N_step_W"]
    ratio = {k: r.sample([bench.PROBES["singh_2000"]], ["N_plus", "N2_plus"], material=0) for k, r in singh_400.items()}
    ion = {k: float(v["N_plus"][0]/v["N2_plus"][0]) for k, v in ratio.items()}
    # Kimura k43/k44 exceed the legacy shared 9e-15 estimate at Te ~ 2.5-3 eV.
    assert ion["off"] < ion["legacy"] < ion["kimura"] < ion["double"]
    print({k: round(v, 4) for k, v in ion.items()})


# ------------------------------------------------------- coupled Ar(4s) block
def pure_ar(pressure, mode="continuous", **extra):
    return Project.from_template("kang_2011").set_parameters(
        pressure=pressure, size=.006, **{"gas.N2": 0.}, ar_resonance_model="two_state",
        ar_trapping_mode=mode, mechanism=full_mechanism(), **STACK, **extra)


def solve_native(project, **native_extra):
    if not native_extra:
        return project.solve()
    orig = Model.native
    Model.native = lambda m: dict(orig(m), **native_extra)
    try:
        return project.solve()
    finally:
        Model.native = orig


def check_ar(r, tol=1e-3):
    s = r.stats
    assert r.convergence["converged"]
    assert s["ar_res_coupled"] == 1.
    assert abs(s["particle_error"]) < tol
    for key in ("Ar_meta", "Ar_res4", "Ar_res2"):
        assert abs(s[f"{key}_balance_error"]) < tol, key
    assert abs(s["cost_error"]) < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("pressure", ["20 mTorr", "50 mTorr"])
def test_coupled_block_same_fixed_point(pressure):
    """Coupled and uncoupled updates share the discrete fixed point."""
    a = solve_native(pure_ar(pressure, tolerance=1e-7, max_iterations=3000), ar_res_coupled=0.)
    b = solve_native(pure_ar(pressure, tolerance=1e-7, max_iterations=3000))
    assert a.convergence["converged"] and b.convergence["converged"]
    assert "ar_res_coupled" not in a.stats or a.stats["ar_res_coupled"] == 0.
    check_ar(b, 1e-6)
    nodes, w = a.mesh.kernel.gas_nodes, a.mesh.kernel.volumes
    for f in ("Ar_meta", "Ar_res4", "Ar_res2", "ne", "Te"):
        x, y = a.nodes[f][nodes], b.nodes[f][nodes]
        assert np.sum(w*abs(x-y))/np.sum(w*abs(x)) < 1e-5, f


@pytest.mark.slow
@pytest.mark.parametrize("pressure,mode,limit", [("20 mTorr", "continuous", 360), ("200 mTorr", "thin", 360),
                                                 ("200 mTorr", "continuous", 700)])
def test_coupled_block_pure_ar(pressure, mode, limit):
    r = pure_ar(pressure, mode, max_iterations=limit).solve()
    check_ar(r)
    print(pressure, mode, int(r.stats["iterations"]), r.stats.get("ar_res_stiffness"))


@pytest.mark.slow
def test_coupled_block_yasaka():
    r = Project.from_template("yasaka_2013").set_parameters(
        ar_resonance_model="two_state", mechanism=full_mechanism(), **STACK).solve()
    check_ar(r)


@pytest.mark.slow
def test_coupled_block_element_transport():
    """Element (gas_model="mixture") fluxes of the block members are still
    accumulated; both updates reach the same mixture fixed point."""
    def kang(**extra):
        return Project.from_template("kang_2011").set_parameters(
            pressure="50 mTorr", size=.006, **{"gas.N2": .2}, gas_model="mixture",
            ar_resonance_model="two_state", mechanism=full_mechanism(), **STACK, **extra)
    a = solve_native(kang(tolerance=1e-6, max_iterations=2000), ar_res_coupled=0.)
    b = solve_native(kang(tolerance=1e-6, max_iterations=2000))
    check_ar(b)
    for r in (a, b):
        assert r.convergence["converged"]
        assert abs(r.stats["element_error"]) < 1e-3 and abs(r.stats["element_local_error"]) < 1e-3
    nodes, w = a.mesh.kernel.gas_nodes, a.mesh.kernel.volumes
    for f in ("Ar_meta", "Ar_res4", "Ar_res2", "N", "ne"):
        x, y = a.nodes[f][nodes], b.nodes[f][nodes]
        assert np.sum(w*abs(x-y))/np.sum(w*abs(x)) < 1e-4, f


# ------------------------------------------------------------- preset API
def test_preset_levels():
    from extraordinaryfem import ar_n2_physics as exported
    assert exported is ar_n2_physics
    assert AR_N2_LEVELS == ("validated", "full", "high_pressure")
    assert Model().model_dump_json() == Model.model_validate(Model().model_dump()).model_dump_json()
    default = Project.from_template("kang_2011").model
    v = Project.from_template("kang_2011").with_ar_n2_physics().model
    p = v.parameters
    assert (p.vibration_model, p.n2_predissociation, p.n2_plus_closure, p.vib_ct_v4_rate) == \
        ("transport", "iaa_full", "two_group", 1e-16)
    assert p.ar_resonance_model == "off" and p.n_excited_model == "off" and not p.vv_heating
    assert p.cluster_ions == "off" and p.vibration_vdf == "boltzmann"
    assert v.mechanism == ar_n2_mechanism(fix_n_plus=True, ar_bc_split=True, pooling_heat="pintassilgo_2017")
    f = Project.from_template("kang_2011").with_ar_n2_physics("full").model
    q = f.parameters
    assert (q.ar_resonance_model, q.ar_trapping_mode, q.n_excited_model, q.vv_heating) == \
        ("two_state", "continuous", "state_resolved", True)
    assert q.cluster_ions == "off" and q.vibration_vdf == "boltzmann"
    assert {t.name for t in f.mechanism.tracers} == {"Ar_res4", "Ar_res2", "N_2D", "N_2P", "N2_ap"}
    assert f.mechanism == full_mechanism()
    hp = Project.from_template("kang_2011").with_ar_n2_physics("high_pressure").model
    hq = hp.parameters
    assert (hq.cluster_ions, hq.vibration_vdf, hq.vv_heating) == ("n3_n4", "two_moment", True)
    # Clean downgrade high_pressure -> full -> validated leaves no stale flags.
    back_full = Project(hp).with_ar_n2_physics("full").model.parameters
    assert (back_full.cluster_ions, back_full.vibration_vdf) == ("off", "boltzmann")
    back_val = Project(hp).with_ar_n2_physics("validated").model.parameters
    assert (back_val.ar_resonance_model, back_val.n_excited_model, back_val.vv_heating,
            back_val.cluster_ions, back_val.vibration_vdf, back_val.vv_rate_model) == \
        ("off", "off", False, "off", "boltzmann", "ssh_suppressed")
    # Legacy defaults untouched; overrides applied last.
    assert Project.from_template("kang_2011").model == default and Mechanism() == Model().mechanism
    o = Project.from_template("kang_2011").with_ar_n2_physics("full", vv_heating=False, pressure="20 mTorr").model
    assert not o.parameters.vv_heating and o.parameters.pressure == pytest.approx(20*.133322368421)
    assert ar_n2_physics("full", mechanism=Mechanism())["mechanism"] == Mechanism()


def test_preset_rejections():
    with pytest.raises(ValueError, match="level"):
        ar_n2_physics("bogus")
    with pytest.raises(ValueError, match="Unknown parameter"):
        ar_n2_physics(not_a_control=1)
    for template in ("icp_ar_o2", "icp_sih4_ar"):
        for level in AR_N2_LEVELS:
            with pytest.raises(ValueError):
                Project.from_template(template).with_ar_n2_physics(level)
    with pytest.raises(ValueError, match="N2 vibration transport"):
        Project.from_template("yasaka_2013").with_ar_n2_physics()
