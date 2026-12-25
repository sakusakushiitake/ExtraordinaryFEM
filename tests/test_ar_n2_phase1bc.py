"""Ar/N2 Phase 1B/1C: B/C branching, pooling heat, vib channel, N+ fix, energy ledger."""
import pytest

from extraordinaryfem import Project
from extraordinaryfem.config import Model
from extraordinaryfem.network import (AR_TO_B_HEAT_EV, BUILTINS, LEVEL_EV, Mechanism, Reaction,
                                      ar_n2_mechanism, unresolved_energy_ledger)

ARN2 = {"Ar_meta": 1, "N2": 1}
SRC = "constructed test"


def total(m, lhs):
    return sum(r.prefactor*m.multipliers.get(r.name, 1.) for r in m.processes if r.reactants == lhs)


def test_reaction_vib_field_and_compile_layout():
    r = Reaction(name="V", reactants={"N2_A": 1}, products={"N2": 1}, prefactor=1., vib_energy_ev=.5, source=SRC)
    assert r.vib_energy_ev == .5 and Reaction(**r.model_dump()|{"vib_energy_ev": 0.}).vib_energy_ev == 0.
    for bad in (-200.1, 200.1, float("nan")):
        with pytest.raises(ValueError):
            Reaction(**r.model_dump()|{"vib_energy_ev": bad})
    # A vib-only self event is a non-trivial process.
    selfvib = dict(name="SelfVib", reactants={"N2": 1, "e": 1}, products={"N2": 1, "e": 1},
                   prefactor=1.e-20, vib_energy_ev=.3, source=SRC)
    Mechanism(reactions=[selfvib])
    with pytest.raises(ValueError, match="no effect"):
        Mechanism(reactions=[selfvib|{"vib_energy_ev": 0.}])
    m = Mechanism(reactions=[r])
    n = len(m.elements)
    data = m.compile()
    assert all(len(v) == 9+2*n for k, v in data.items() if k.startswith("rx_event_"))
    a = data["rx_event_V"]
    assert a[:9] == [1., 0., 300., 0., 0., 0., 0., 0., .5]
    assert a[9:] == [x for s in m.elements for x in (r.reactants.get(s, 0), r.products.get(s, 0))]
    assert data["rx_event_Ar_to_C"][6:9] == [.52, 0., 0.]


def test_legacy_defaults_unchanged():
    m = Mechanism()
    assert m == Mechanism() and m.reactions == [] and m.multipliers == {}
    assert (m.ar_charge_transfer, m.n_charge_transfer) == (7.e-17, 1.e-16)
    assert (m.n2_plus_n_charge_transfer, m.n_plus_n2_vib_charge_transfer, m.n_plus_n2a_charge_transfer) == (0., 0., 0.)
    assert all(r.vib_energy_ev == 0. for r in BUILTINS)
    # Hidden defaults keep saved models and result digests byte-identical.
    text = Model().model_dump_json()
    for key in ("vib_energy_ev", "n2_plus_n_charge_transfer", "n_plus_n2_vib_charge_transfer",
                "n_plus_n2a_charge_transfer"):
        assert key not in text
    assert all("vib_energy_ev" not in r for r in m.catalog()["reactions"])
    p = Project.from_template().model.parameters
    c = m.controls(p)
    assert {k: c[k] for k in ("rx_R25", "rx_R26", "rx_R27")} == {"rx_R25": 0., "rx_R26": 0., "rx_R27": 0.}
    assert c["rx_N_charge"] == 1.e-16 and c["rx_Ar_charge"] == 7.e-17
    for template in ("icp_ar_o2", "icp_sih4_ar"):
        proj = Project.from_template(template)
        assert proj.model.mechanism == Mechanism()
        with pytest.raises(ValueError, match="mechanism"):
            proj.set_parameters(mechanism=ar_n2_mechanism())


@pytest.mark.parametrize("pooling", ["pintassilgo_2017", "guerra_2004"])
@pytest.mark.parametrize("heat", AR_TO_B_HEAT_EV)
@pytest.mark.parametrize("b_to_a", [0., .18, .86])
def test_ar_n2_mechanism_variants(pooling, heat, b_to_a):
    m = ar_n2_mechanism(ar_to_b_heat_ev=heat, pooling_heat=pooling, b_to_a_heat_ev=b_to_a)
    names = {r.name for r in m.processes}
    rx = {r.name: r for r in m.processes}
    assert total(m, ARN2) == pytest.approx(3.20e-17, rel=1e-14)
    assert m.multipliers["Ar_to_C"] == .5 and rx["Ar_to_C"].prefactor == 1.60e-17*2 and rx["Ar_to_C"].gas_heat_ev == .52
    assert rx["Ar_to_B"].prefactor == 1.60e-17 and rx["Ar_to_B"].gas_heat_ev == heat
    assert "Ar_to_2N" not in names
    assert m.multipliers["A_pool_B"] == m.multipliers["A_pool_C"] == 0.
    hb, vb = (4.0, .573) if pooling == "pintassilgo_2017" else (2.0, 2.211)
    assert (rx["A_pool_B_phys"].prefactor, rx["A_pool_B_phys"].gas_heat_ev, rx["A_pool_B_phys"].vib_energy_ev) == (7.7e-17, hb, vb)
    assert (rx["A_pool_C_phys"].prefactor, rx["A_pool_C_phys"].gas_heat_ev, rx["A_pool_C_phys"].vib_energy_ev) == (1.5e-16, .4, .573)
    assert total(m, {"N2_A": 2}) == pytest.approx(7.7e-17+1.5e-16, rel=1e-14)
    if b_to_a:
        assert m.multipliers["B_to_A"] == 0. and rx["B_to_A_phys"].gas_heat_ev == b_to_a
    else:
        assert "B_to_A" not in m.multipliers and "B_to_A_phys" not in names
    assert total(m, {"N2_B": 1, "N2": 1}) == pytest.approx(2.85e-17+1.5e-18, rel=1e-14)
    # N+ correction is implicit in native controls only.
    assert m.n_charge_transfer == 0.
    c = m.controls(Project.from_template("kang_2011").model.parameters)
    assert (c["rx_N_charge"], c["rx_R25"], c["rx_R26"], c["rx_R27"]) == (0., 7.2e-19, 2.e-17, 2.e-17)
    assert not any(n.startswith(("R25", "R26", "R27")) for n in names)
    lhs = [dict(sorted(r.reactants.items())) for r in m.processes]
    for pair in ({"N": 1, "N2_plus": 1}, {"N2": 1, "N_plus": 1}, {"N2_A": 1, "N_plus": 1}):
        assert pair not in lhs
    # Element and charge conservation of every process.
    z = m.elements
    for r in m.processes:
        for i in range(3):
            assert sum(z[s][i]*v for s, v in r.reactants.items()) == sum(z[s][i]*v for s, v in r.products.items())
    # The defaults and builtins are untouched.
    assert Mechanism() == Mechanism() and Mechanism().multipliers == {}
    assert {r.name for r in BUILTINS}.isdisjoint(r.name for r in m.reactions)


def test_ar_n2_mechanism_options():
    legacy = ar_n2_mechanism(pooling_heat="legacy", fix_n_plus=False, ar_bc_split=False)
    assert legacy.reactions == [] and legacy.multipliers == {} and legacy == Mechanism()
    assert ar_n2_mechanism(ar_to_b_heat_ev=3.3).processes[-3].gas_heat_ev == 3.3  # sweep value
    for bad in (dict(ar_to_b_heat_ev=-.1), dict(ar_to_b_heat_ev=float("inf")), dict(b_to_a_heat_ev=-1.),
                dict(pooling_heat="nope"), dict(ar_to_b_heat_ev=True)):
        with pytest.raises(ValueError):
            ar_n2_mechanism(**bad)
    base = Mechanism(multipliers={"Ar_to_C": .8}, include_rate_fields=True)
    m = ar_n2_mechanism(base=base, fix_n_plus=False)
    assert m.include_rate_fields and m.multipliers["Ar_to_C"] == pytest.approx(.4)
    assert m.n_charge_transfer == 1.e-16 and m.n2_plus_n_charge_transfer == 0.
    assert base.reactions == [] and base.multipliers == {"Ar_to_C": .8}
    with pytest.raises(ValueError, match="Duplicate"):
        ar_n2_mechanism(base=ar_n2_mechanism())
    # Round trip through a saved model.
    again = Model.model_validate_json(Model(mechanism=ar_n2_mechanism(pooling_heat="guerra_2004")).model_dump_json())
    assert again.mechanism == ar_n2_mechanism(pooling_heat="guerra_2004")


def test_legacy_network_accepts_vib_events():
    from extraordinaryfem.chem_model import legacy_network
    chem = legacy_network(ar_n2_mechanism(b_to_a_heat_ev=.18))
    rx = {r.id: r for r in chem.reactions}
    assert rx["A_pool_B_phys"].energy.gas_heat == 4.0 and rx["A_pool_B"].prefactor == 0.
    assert rx["Ar_to_C"].prefactor == pytest.approx(1.6e-17)
    chem.compile()
    assert legacy_network(Mechanism()).model_dump() == legacy_network(Mechanism()).model_dump()


def test_ledger_synthetic():
    m = ar_n2_mechanism(ar_to_b_heat_ev=2.10)
    stats = {f"event_{r.name}_s": 1.e18 for r in m.processes}
    led = unresolved_energy_ledger(stats, mechanism=m)
    rows = {r["name"]: r for r in led["reactions"]}
    assert led["skipped"] == [] and len(rows) == len(m.processes)
    b = rows["Ar_to_B"]
    assert b["delta_E_ev"] == pytest.approx(11.55-7.353) and b["unresolved_ev"] == pytest.approx(4.197-2.10)
    assert rows["Ar_to_C"]["unresolved_ev"] == pytest.approx(11.55-11.032-.52)
    p = rows["A_pool_B_phys"]
    assert p["delta_E_ev"] == pytest.approx(2*6.169-7.353) and p["unresolved_ev"] == pytest.approx(2*6.169-7.353-4.573)
    assert rows["N_pair_N2"]["delta_E_ev"] == pytest.approx(9.7537-7.353)
    assert LEVEL_EV["N"] == pytest.approx(4.877, abs=1e-3)
    assert rows["A_radiative"]["unresolved_ev"] == pytest.approx(0.)
    tracer = Mechanism(tracers=[dict(name="N2_x", nitrogen=2)], reactions=[dict(
        name="to_x", reactants={"N2_A": 1}, products={"N2_x": 1}, prefactor=1., source=SRC)])
    led = unresolved_energy_ledger({"event_to_x_s": 1.}, mechanism=tracer)
    assert led["skipped"] == ["to_x"] and led["reactions"] == []
    led = unresolved_energy_ledger({"event_to_x_s": 1.}, mechanism=tracer, levels={"N2_x": 6.})
    assert led["reactions"][0]["unresolved_ev"] == pytest.approx(.169)


def closes(led):
    for r in [*led["reactions"], led["totals"]]:
        parts = r["gas_heat_W"]+r["radiation_W"]+r["vib_W"]+r["electron_W"]+r["unresolved_W"]
        assert r["available_W"] == pytest.approx(parts, rel=1e-12, abs=1e-15)


def kang(mechanism):
    return Project.from_template("kang_2011").set_parameters(
        gas={"Ar": .8, "N2": .2}, gas_heat=True, mechanism=mechanism)


# R25-R27 are consumed natively by the Track 2-Astra plasma/space-charge
# closure. Without it, n_charge_transfer=0 removes the N+ volume sink and a cold
# kang_2011 start does not converge, so the sweep below runs without the N+ fix
# and the fixed variant is checked as a continuation only.
NATIVE_N_PLUS = dict(fix_n_plus=False)


@pytest.fixture(scope="module")
def solutions():
    out = {}
    seed = None
    for key, kw in [("b052", {}), ("b210", dict(ar_to_b_heat_ev=2.10)), ("b4197", dict(ar_to_b_heat_ev=4.197)),
                    ("guerra", dict(pooling_heat="guerra_2004"))]:
        r = kang(ar_n2_mechanism(**NATIVE_N_PLUS|kw)).solve(initial=seed)
        seed = seed or r
        out[key] = r
    return out


@pytest.mark.slow
def test_end_to_end_solve(solutions):
    for key, r in solutions.items():
        s = r.stats
        assert r.convergence["converged"], key
        assert s["reaction_vib_W"] > 0., key
        assert s["event_Ar_to_B_s"] > 0. and s["event_A_pool_B_phys_s"] > 0. and s["event_A_pool_B_s"] == 0.
        assert s["event_Ar_to_B_s"] == pytest.approx(s["event_Ar_to_C_s"], rel=1e-12)
        led = unresolved_energy_ledger(r)
        closes(led)
        t = led["totals"]
        assert t["gas_heat_W"] == pytest.approx(s["reaction_heat_W"], rel=1e-9)
        assert t["vib_W"] == pytest.approx(s["reaction_vib_W"], rel=1e-9)
        assert t["radiation_W"] == pytest.approx(s["reaction_radiation_W"], rel=1e-9)
        assert all(x["rate_s"] >= 0 for x in led["reactions"])
    heat = [solutions[k].stats["reaction_heat_W"] for k in ("b052", "b210", "b4197")]
    assert heat[0] < heat[1] < heat[2]
    assert solutions["b052"].stats["reaction_heat_W"] > solutions["guerra"].stats["reaction_heat_W"]
    assert solutions["b052"].stats["reaction_vib_W"] < solutions["guerra"].stats["reaction_vib_W"]
    # Ar_to_B unresolved energy shrinks to zero at full thermalization.
    rows = {x["name"]: x for x in unresolved_energy_ledger(solutions["b4197"])["reactions"]}
    assert rows["Ar_to_B"]["unresolved_W"] == pytest.approx(0., abs=1e-12*rows["Ar_to_B"]["available_W"])


@pytest.mark.slow
def test_legacy_header_matches(solutions, monkeypatch):
    """The native reader accepts the pre-Phase-1B 8-float header with vib_ev=0."""
    m = Mechanism()
    r9 = kang(m).solve(initial=solutions["b052"])
    compile9 = Mechanism.compile

    def compile8(self):
        n = 9+2*len(self.elements)
        return {k: (v[:8]+v[9:] if k.startswith("rx_event_") and len(v) == n else v)
                for k, v in compile9(self).items()}
    monkeypatch.setattr(Mechanism, "compile", compile8)
    assert all(len(v) == 8+2*len(m.elements) for k, v in m.compile().items() if k.startswith("rx_event_"))
    r8 = kang(m).solve(initial=solutions["b052"])
    assert r8.convergence["converged"] and r9.convergence["converged"]
    assert r8.stats["reaction_vib_W"] == r9.stats["reaction_vib_W"] == 0.
    for k in ("reaction_heat_W", "reaction_radiation_W", "event_Ar_to_C_s", "Tg_max", "ne_avg"):
        if k in r9.stats:
            assert r8.stats[k] == pytest.approx(r9.stats[k], rel=1e-10), k


@pytest.mark.slow
def test_fixed_n_plus_continuation(solutions):
    r = kang(ar_n2_mechanism()).solve(initial=solutions["b052"])
    assert r.convergence["converged"] and not r.convergence.get("extinct")
    assert r.stats["reaction_vib_W"] > 0.
    closes(unresolved_energy_ledger(r))
