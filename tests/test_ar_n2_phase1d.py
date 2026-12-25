"""Phase 1B/1D charge transfer, molecular ion closure and balance checks."""
import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem.chemistry import BUILTIN
from extraordinaryfem.config import Model
from extraordinaryfem.studies import VARIABLE_CLASSES
from extraordinaryfem.vibration import charge_transfer, heavy_table, populations, transitions
from validation import ar_n2_kinetics_benchmark as bench


DEFAULTS = dict(n2_plus_closure="off", vib_ct_v4_rate=1.2e-17,
                n2_plus_k_rc=9.2e-18, n2_plus_k_rh=3.83e-16, n2_plus_k_hc=5.2e-16,
                n2_plus_k_ch_eff=4.15e-16, n2_plus_k_hc_ar=0.,
                n2_plus_beta_f=.95, n2_plus_beta_e_offset=0.)


def test_controls():
    p = Project.from_template("kang_2011")
    assert not DEFAULTS.keys() & p.model.parameters.model_dump().keys()
    native = p.model.native()
    assert native["n2_plus_two_group"] == 0
    for key, value in DEFAULTS.items():
        closure = key == "n2_plus_closure"
        assert VARIABLE_CLASSES[key] == ("uncertainty" if closure else "calibration")
        if not closure and key != "vib_ct_v4_rate":
            assert native[key] == value
        changed = {key: "two_group" if closure else .1 if "beta" in key else 1e-16}
        assert p.set_parameters(**changed).model.parameters.model_dump()[key] == changed[key]
        for template in ("icp_sih4_ar", "icp_ar_o2"):
            with pytest.raises(ValueError, match=key):
                Project.from_template(template).set_parameters(**changed)


@pytest.mark.parametrize("rate", [0., 1.2e-17, 1.e-16, 7.6e-16])
def test_table(rate):
    table = heavy_table(BUILTIN, rate)
    tv = table["rx_vib_Tv"]
    p = populations(tv)
    e = transitions()[0]
    k = np.full_like(e, rate)
    k[:4] = [1.2e-17, 3.e-16, 7.6e-16, 7.6e-16]
    for name, expected in dict(p1=p[:, 1], p46=p[:, 4:7].sum(axis=1),
                               e46=(p[:, 4:7]*e[4:7]).sum(axis=1), E1=e[1:2],
                               ct=p@k, ctv=p@(k*e)).items():
        np.testing.assert_array_equal(table["rx_vib_"+name], expected)
    if rate == 1.2e-17:
        np.testing.assert_array_equal(charge_transfer(tv), [p@k, p@(k*e)])


def fraction(A, B, delta):
    if A+B <= 0:
        return 0.
    if delta < 0:
        return 1-fraction(B, A, -delta)
    return 2*A/(A+B+delta+np.sqrt((A+B-delta)**2+4*B*delta))


def test_scaled_balance():
    assert fraction(0, 0, -1) == fraction(0, 0, 1) == 0
    assert fraction(0, 5, 1) == 0
    assert fraction(5, 0, 1) == 1
    assert fraction(3, 2, 0) == .6
    for delta in (-3., 0., 3.):
        f = fraction(3., 2., delta)
        assert 3*(1-f)-2*f == pytest.approx(delta*f*(1-f))
        assert fraction(3.e20, 2.e20, delta*1.e20) == pytest.approx(f)

    def split(k_hc=5.2e-16, k_ch_eff=4.15e-16, beta_f=.95, beta_e_offset=0.):
        p0, p1 = .8, .15
        sh = beta_f*2.e21+np.clip(1-.917*p0-.083*p1+beta_e_offset, 0, 1)*1.e21
        return fraction(sh+1.e37*(1-p0)*k_ch_eff, 3.e21-sh+1.e37*p0*k_hc, 3.e21)

    assert split(k_hc=6.2e-16) < split() < split(k_hc=3.32e-16)
    assert split(k_ch_eff=0.) < split() < split(k_ch_eff=8.3e-16)
    assert split(beta_f=.9) < split() < split(beta_f=1.)
    assert split(beta_e_offset=-.1) < split() < split(beta_e_offset=.1)


@pytest.mark.parametrize("offset", [-.5, 0., .5])
def test_native_electron_yield(offset):
    # No Ar, no vibration and no relaxation leaves the electron yield alone.
    p = bench.build_singh_2000_model(size=.006, vibration_model="off", n2_plus_closure="two_group",
                                     n2_plus_k_hc=0., n2_plus_k_ch_eff=0., n2_plus_beta_e_offset=offset)
    r = p.solve()
    assert r.convergence["converged"]
    hot = r.nodes["n2plus_hot_fraction"][r.mesh.kernel.gas_nodes]
    np.testing.assert_allclose(hot, max(0., .083+offset))


@pytest.mark.slow
def test_adaptive_tail_and_negative_delta():
    p = Project.from_template("kang_2011").set_parameters(
        size=.006, pressure="50 mTorr", rate_cache="adaptive", vibration_model="transport",
        vib_ct_v4_rate=1e-16, n2_plus_closure="two_group", n2_plus_k_rc=2e-16,
        n2_plus_k_rh=1e-16, **{"gas.N2": .2})
    r = p.solve()
    assert r.convergence["converged"]
    nodes = r.mesh.kernel.gas_nodes
    table = heavy_table(BUILTIN, 1e-16)
    expected = np.interp(r.nodes["Tv"][nodes], table["rx_vib_Tv"], table["rx_vib_ct"])
    np.testing.assert_allclose(r.nodes["k_Ar_charge"][nodes], expected, rtol=1e-12)
    hot = r.nodes["n2plus_hot_fraction"][nodes]
    assert np.all((0 <= hot) & (hot <= 1))
    np.testing.assert_allclose(r.nodes["k_N2_reverse_ct"][nodes], (2-hot)*1e-16)


def probe(r, case):
    fields = ["N_plus", "N2_plus", "n2plus_hot_fraction", "k_N2_reverse_ct", "Da_h"]
    point = r.sample([bench.PROBES[case]], [x for x in fields if x in r.nodes], material=0)
    ratio = float(point["N_plus"][0]/point["N2_plus"][0])
    print(case, r.model.parameters.microwave_power, ratio, {x: float(point[x][0]) for x in fields if x in point},
          {x: r.stats[x] for x in ("particle_error", "N_balance_error", "vibration_error",
                                    "Da_h_min", "Da_h_low_fraction") if x in r.stats})
    return ratio


@pytest.mark.slow
@pytest.mark.parametrize("transport", ["poisson", "ambipolar"])
def test_legacy(transport, monkeypatch):
    from extraordinaryfem import chemistry

    p = Project.from_template("kang_2011").set_parameters(
        pressure="50 mTorr", size=.006, transport_model=transport,
        vibration_model="transport", **{"gas.N2": .2})
    current = p.set_parameters(**DEFAULTS).solve()
    assert current.convergence["converged"]

    # Recreate the old native inputs, including a pre-1B thermal table.
    native, rates = Model.native, chemistry.for_model

    def legacy_table(model):
        table, u, f = rates(model)
        drop = {"rx_vib_"+x for x in ("p1", "p46", "e46", "E1", "v4", "tail", "tail_energy")}
        return {k: v for k, v in table.items() if k not in drop}, u, f

    monkeypatch.setattr(chemistry, "for_model", legacy_table)
    monkeypatch.setattr(Model, "native", lambda model: {
        k: v for k, v in native(model).items() if not k.startswith("n2_plus_")})
    legacy = p.solve()
    assert legacy.nodes.keys() == current.nodes.keys()
    for key in legacy.nodes:
        np.testing.assert_array_equal(legacy.nodes[key], current.nodes[key])


@pytest.mark.slow
@pytest.mark.parametrize("case,power", [("kang_2011", None), ("singh_2000", 100.), ("singh_2000", 400.)])
@pytest.mark.parametrize("transport", ["poisson", "ambipolar"])
def test_icp(case, power, transport, monkeypatch):
    params = dict(size=.006, transport_model=transport, vibration_model="transport",
                  n2_predissociation="iaa_full")
    if case == "kang_2011":
        if transport == "ambipolar":
            params["relaxation"] = .25
        p = Project.from_template(case).set_parameters(
            pressure="50 mTorr", **{"gas.N2": .2}, **params)
    else:
        p = bench.build_singh_2000_model(power_W=power, **params)
    baseline = p.solve()
    before = probe(baseline, case)
    assert baseline.convergence["converged"]
    assert "Da_h" not in baseline.nodes

    # Supply native controls independently of the network schema until Wave 2 merge.
    native = Model.native
    monkeypatch.setattr(Model, "native", lambda model: dict(
        native(model), rx_R25=7.2e-19, rx_R26=2e-17, rx_R27=2e-17, rx_N_charge=0.))
    r = p.set_parameters(n2_plus_closure="two_group", vib_ct_v4_rate=1.e-16).solve()
    after = probe(r, case)
    assert r.convergence["converged"]
    for key in ("particle_error", "N_balance_error"):
        assert abs(r.stats[key]) < 1e-3
    assert abs(r.stats["vibration_error"]) < .01
    assert 0 <= r.stats["Da_h_low_fraction"] <= 1
    assert r.stats["Da_h_min"] > 0
    for event in ("R25", "R26", "R27"):
        assert r.stats[f"event_{event}_s"] > 0
    assert (r.stats["event_reverse_ct_s"] > 0) == (case == "kang_2011")
    nodes = r.mesh.kernel.gas_nodes
    hot = r.nodes["n2plus_hot_fraction"][nodes]
    assert np.all((0 <= hot) & (hot <= 1))
    np.testing.assert_allclose(r.nodes["k_N2_reverse_ct"][nodes], 9.2e-18+(3.83e-16-9.2e-18)*hot)
    if case == "kang_2011":
        assert after > 3*before
    elif power == 100.:
        assert after > (60 if transport == "poisson" else 20)*before
    else:
        # Screening only. Absorbed W and density ratios differ from the
        # experimental generator W and IEDF-integrated flux ratios.
        assert after > 9*before
        assert .11 < after < .27


def test_combined_wave2_cold_start():
    """Full Wave 2 stack via ar_n2_mechanism() (no monkeypatch) closes rx.vib + R25-R27."""
    from extraordinaryfem.network import ar_n2_mechanism

    mech = ar_n2_mechanism(fix_n_plus=True, pooling_heat="pintassilgo_2017")
    p = bench.build_singh_2000_model(
        power_W=400., size=.006, gas_heat=True, vibration_model="transport",
        n2_predissociation="iaa_full", n2_plus_closure="two_group",
        vib_ct_v4_rate=1.e-16, mechanism=mech)
    r = p.solve()
    assert r.convergence["converged"]
    assert r.stats["reaction_vib_W"] > 0.
    assert r.stats["reaction_heat_W"] > 0.
    assert abs(r.stats["vibration_error"]) < 1e-3
    assert abs(r.stats["cost_error"]) < 1e-10
    assert abs(r.stats["gas_energy_error"]) < 1e-2
    assert abs(r.stats["particle_error"]) < 1e-3
    for event in ("R25", "R26", "R27"):
        assert r.stats[f"event_{event}_s"] > 0.
    ratio = probe(r, "singh_2000")
    assert .10 < ratio < .35
