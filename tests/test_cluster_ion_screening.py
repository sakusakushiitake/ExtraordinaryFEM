"""Phase 3B reduced N3+/N4+ cluster-ion screening (design 2026-12-22 Sec. 7)."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from extraordinaryfem.chem_model import Chemistry, Reaction
from validation import screen_cluster_ions as sci

R = sci.R


def state(**kw):
    base = dict(Ar=2e21, N2=1.5e22, N=5e18, N2_A=4e18, N2_ap=3e16, Ar_plus=4e15, N_plus=1e14,
                N2_plus=6e15, ne=1e16, Te=1.0, Tg=700.)
    return base | kw


def alpha(a300, te):
    return a300*math.sqrt(300./(te*sci.K_PER_EV))


# ----------------------------------------------------------- compilation & conservation
@pytest.mark.parametrize("knobs", [sci.NOMINAL, sci.Knobs("cap400", 0., 1., "thorsteinsson_R29", True),
                                   sci.Knobs("headley_original", 1., .9, "guerra_C51", False)])
@pytest.mark.parametrize("Tg", [300., 900.])
def test_chemistry_compiles_and_conserves(knobs, Tg):
    model = sci.build_chemistry(Tg, knobs, 1e4, 9e3)
    c = model.compile()
    ids = {r.id for r in model.reactions}
    assert set(c.reactions) == ids and len(ids) == 16
    assert {"N3_form_R23", "N3_rev_R24", "N4_assoc", "N4_breakup", "AI_C41_N4", "AI_C42_N4", "N4_dr",
            "N3_dr", "N4_wall", "N3_wall"} <= ids
    rows = c.A+[c.z]
    for minus, plus in zip(c.minus, c.plus):
        for row in rows:  # Ar, N and charge
            assert sum(a*(p-m) for a, p, m in zip(row, plus, minus)) == 0
    assert c.elements == ["Ar", "N"]


def test_unbalanced_reaction_rejected():
    model = sci.build_chemistry(500.)
    bad = Reaction(id="bad", reactants={"N2_A": 1, "N2_ap": 1}, products={"N4_plus": 1}, prefactor=1e-17, source="x")
    with pytest.raises(ValueError, match="charge"):
        Chemistry(elements=model.elements, species=model.species, reactions=[*model.reactions, bad]).compile()
    bad = Reaction(id="bad", reactants={"N2_plus": 1, "N2": 1}, products={"N3_plus": 1}, prefactor=1., source="x")
    with pytest.raises(ValueError, match="N conservation"):
        Chemistry(elements=model.elements, species=model.species, reactions=[*model.reactions, bad]).compile()


# ----------------------------------------------------------- rate laws & brackets
def test_rate_law_brackets():
    assert sci.k3n(300.) == pytest.approx(6.8e-41, rel=1e-14)
    assert sci.k3n(300., "headley_original") == pytest.approx(4.5e-41, rel=1e-14)
    assert sci.k3n(300., "guthrie_R51") == pytest.approx(1.7e-41, rel=1e-14)
    k400 = 6.8e-41*(.75)**1.64
    for law in ("headley_T3.8_matched400", "cap400", "bohringer_T1.64"):
        assert sci.k3n(400., law) == pytest.approx(k400, rel=1e-14)        # continuous at 400 K
        assert sci.k3n(350., law) == pytest.approx(sci.k3n(350.), rel=1e-14)
    assert sci.k3n(800., "cap400") == pytest.approx(k400, rel=1e-14)
    assert sci.k3n(800., "headley_T3.8_matched400") == pytest.approx(k400*.5**3.8, rel=1e-14)
    assert sci.k_breakup(121.) == pytest.approx(2.1e-22*math.e, rel=1e-14)
    assert sci.k_breakup(300., "thorsteinsson_R29") == pytest.approx(8.67e-23*math.exp(3.), rel=1e-14)
    assert sci.k_breakup(600., "thorsteinsson_R29") == pytest.approx(8.67e-23*2**6.45*math.exp(1.5), rel=1e-14)
    assert alpha(2e-12, 1.) == pytest.approx(3.22e-13, rel=2e-3)            # Thorsteinsson R20 form
    assert alpha(2e-13, 1.) == pytest.approx(3.22e-14, rel=2e-3)            # Thorsteinsson R19 form


@pytest.mark.parametrize("law", list(sci.K3_LAWS))
@pytest.mark.parametrize("breakup", list(sci.BREAKUP_LAWS))
@pytest.mark.parametrize("Tg", [300., 400., 450., 900., 1200.])
def test_native_matches_closed_form(law, breakup, Tg):
    rng = np.random.default_rng(int(Tg)+len(law)+len(breakup))
    for xi, b4 in ((0., .5), (.3, 1.), (1., .9)):
        knobs = sci.Knobs(law, xi, b4, breakup, bool(rng.integers(2)))
        st = state(Tg=Tg, Te=float(rng.uniform(.5, 3.)), N2_A=float(rng.uniform(1e17, 1e19)),
                   N2_ap=float(rng.uniform(1e14, 1e17)), N=float(rng.uniform(1e17, 1e19)))
        nu3, nu4 = rng.uniform(1e2, 3e4, 2)
        x = sci.solve_native(st, knobs, nu3, nu4)
        n2, n3, n4 = sci.solve_analytic(st, knobs, nu3, nu4)
        assert x["N2_plus"] == pytest.approx(float(n2), rel=1e-11)
        assert x["N3_plus"] == pytest.approx(float(n3), rel=1e-11)
        assert x["N4_plus"] == pytest.approx(float(n4), rel=1e-11)
        # Steady state: native residual vanishes relative to the gross N4+ production.
        prod = sum(v for k, v in x["rates"].items() if k in ("N4_assoc", "AI_C41_N4", "AI_C42_N4", "AI_R22_N4"))
        assert abs(x["residual"][1]) <= 1e-9*max(prod, 1.)


# ----------------------------------------------------------- exact analytic limits
@pytest.mark.parametrize("xi", sci.XI_AR)
def test_xi_ar_three_body_limit(xi):
    st = state(N2_A=0., N2_ap=0., N=0.)  # pure three-body / breakup / DR / wall balance
    knobs = replace(sci.NOMINAL, xi_ar=xi)
    nu4 = 500.
    x = sci.solve_native(st, knobs, 0., nu4, partition=False)
    M = st["N2"]+xi*st["Ar"]
    k3 = 6.8e-41*(300./st["Tg"])**1.64
    kb = 2.1e-22*math.exp(st["Tg"]/121.)
    expect = k3*st["N2_plus"]*st["N2"]*M/(kb*M+alpha(2e-12, st["Te"])*st["ne"]+nu4)
    assert x["N4_plus"] == pytest.approx(expect, rel=1e-12)
    if xi == 0.:
        assert sci.solve_native(state(N2_A=0., N2_ap=0., N=0., Ar=0.), knobs, 0., nu4,
                                partition=False)["N4_plus"] == pytest.approx(expect, rel=1e-12)


def test_breakup_equilibrium_limit_independent_of_xi():
    # Without electron/wall losses the ratio is the equilibrium constant k3 nN2 / kb for any xi_Ar.
    st = state(N2_A=0., N2_ap=0., N=0., ne=1e-30)
    vals = [sci.solve_native(st, replace(sci.NOMINAL, xi_ar=xi), partition=False)["N4_plus"] for xi in (.1, .3, 1.)]
    expect = st["N2_plus"]*float(sci.k3n(st["Tg"])/sci.k_breakup(st["Tg"]))*st["N2"]
    assert vals == pytest.approx([expect]*3, rel=1e-9)


def test_b4_zero_and_ai_only():
    st = state(N2_plus=0., N=0.)
    assert sci.solve_native(st, replace(sci.NOMINAL, b4=0.), 1e3, 1e3)["N4_plus"] == 0.
    for b4 in sci.B4:
        k = replace(sci.NOMINAL, b4=b4)
        x = sci.solve_native(st|{"N2_plus": 1e30}, k, 1e3, 2e3, partition=False)  # large lumped pool: no cap
        x0 = sci.solve_native(st, k, 1e3, 2e3, partition=False)
        M = st["N2"]+k.xi_ar*st["Ar"]
        l4 = sci.k_breakup(st["Tg"])*M+alpha(2e-12, st["Te"])*st["ne"]+2e3
        ai = b4*(1e-17*st["N2_A"]*st["N2_ap"]+5e-17*st["N2_ap"]**2)/l4
        assert x0["N4_plus"] == pytest.approx(ai, rel=1e-12)
        assert x["N4_plus"] > x0["N4_plus"]
    # b4 = 0 with three-body only reproduces the pure association balance.
    full = sci.solve_native(state(), replace(sci.NOMINAL, b4=0.), 1e3, 2e3, partition=False)["N4_plus"]
    nai = sci.solve_native(state(N2_ap=0.), sci.NOMINAL, 1e3, 2e3, partition=False)["N4_plus"]
    assert full == pytest.approx(nai, rel=1e-12)


@pytest.mark.parametrize("breakup", list(sci.BREAKUP_LAWS))
def test_high_tg_breakup_kills_n4(breakup):
    k = sci.Knobs("cap400", 1., 1., breakup, True)
    vals = [sci.solve_native(state(Tg=T), k, 500., 500.)["N4_plus"]/state()["ne"]
            for T in (300., 1200., 3000., 6000.)]
    assert vals[0] > .1 and vals[2] < 1e-2 and vals[3] < 1e-4
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_n3_steady_state_and_bohm_factor():
    st = state()
    nu3 = 4e3
    x = sci.solve_native(st, sci.NOMINAL, nu3, 1e3, partition=False)
    M = st["N2"]+sci.NOMINAL.xi_ar*st["Ar"]
    p3 = 5.5e-17*st["N2_A"]+9e-42*math.exp(400./st["Tg"])*st["N"]*M
    l3 = 6.6e-17*st["N"]+alpha(2e-13, st["Te"])*st["ne"]+nu3
    assert x["N3_plus"] == pytest.approx(st["N2_plus"]*p3/l3, rel=1e-12)
    assert sci.BOHM_N3 == pytest.approx(math.sqrt(28./42.), rel=1e-15)
    n2, n3, n4 = sci.solve_analytic(st, sci.NOMINAL, nu3, 1e3)
    m = sci.metrics(st, n2, n3, n4, R_ion=1e20)
    assert m["n3_n2_flux"] == pytest.approx(m["n3_n2"]*math.sqrt(28./42.), rel=1e-15)
    assert m["n3_n2"] == pytest.approx(float(n3/n2), rel=1e-14)


def test_charge_partition_and_cap():
    st = state()
    for knobs in sci.FACTORIAL[::17]:
        x = sci.solve_native(st, knobs, 2e3, 1e3)
        assert x["N2_plus"]+x["N3_plus"]+x["N4_plus"] == pytest.approx(st["N2_plus"], rel=1e-12)
    # Associative ionization alone exceeding the lumped charge: N2+ depleted, N4+ capped at the lumped charge.
    big = state(N2_ap=1e19, N2_plus=1e14)
    x = sci.solve_native(big, sci.NOMINAL, 1e3, 1e3)
    n = sci.solve_analytic(big, sci.NOMINAL, 1e3, 1e3)
    assert x["N2_plus"] == 0. and x["N4_plus"] == pytest.approx(1e14) and float(n[2]) == pytest.approx(1e14)
    m = sci.metrics(big, *n, R_ion=1e20)
    assert m["n2_depleted"] and m["ai_ion_frac"] > 0


def test_metric_definitions():
    st = state(Ar_plus=0., N_plus=0., N2_A=0., N2_ap=0.)
    L = st["N2_plus"]
    n2, n3, n4 = .5*L, .2*L, .3*L
    R_ion = 3e20
    m = sci.metrics(st, n2, n3, n4, R_ion=R_ion)
    a2, a3, a4 = (alpha(a, st["Te"]) for a in (4.8e-13, 2e-13, 2e-12))
    assert m["recomb_sink_shift"] == pytest.approx(st["ne"]*((a3-a2)*n3+(a4-a2)*n4)/R_ion, rel=1e-12)
    mass = (n2*math.sqrt(28.0134)+n3*math.sqrt(42.0201)+n4*math.sqrt(56.0268))/(L*math.sqrt(28.0134))-1
    assert m["wafer_flux_shift"] == pytest.approx(mass, rel=1e-12)
    assert m["n3_ne"] == pytest.approx(n3/st["ne"]) and m["n4_ne"] == pytest.approx(n4/st["ne"])
    sc = sci.trigger_scores(m)
    assert sc["N4"] == max(m["n4_ne"], abs(m["rs4"]), abs(m["fs4"]))


def test_wall_frequency_mass_scaling():
    for n_gas in (5e20, 4e22):  # ~4 Pa and ~2-3 Torr
        nu = {k: float(sci.wall_frequency(sci.MASS[k], R=.1, L=.05, n_gas=n_gas, Tg=600., Te=1.5))
              for k in ("N2_plus", "N3_plus")}
        assert nu["N3_plus"]/nu["N2_plus"] == pytest.approx(math.sqrt(28.0134/42.0201), rel=1e-12)
    lo = sci.wall_frequency(28., R=.1, L=.1, n_gas=1e19, Tg=300., Te=3.)
    hi = sci.wall_frequency(28., R=.1, L=.1, n_gas=1e23, Tg=300., Te=3.)
    assert lo > 1e4 > 1e3 > hi


def test_decide_rule():
    assert sci.decide(.11, .11)[:2] == (True, "GO")
    assert sci.decide(.06, .12)[:2] == (True, "GO")
    assert sci.decide(.06, .09)[:2] == (False, "WATCH")
    assert sci.decide(.01, .06)[:2] == (False, "WATCH")
    assert sci.decide(.01, .04)[:2] == (False, "NO-GO")


# ----------------------------------------------------------- committed JSON
@pytest.fixture(scope="module")
def summary():
    assert sci.OUT.exists()
    return sci.OUT.stat().st_size, json.loads(sci.OUT.read_text(encoding="utf8"))


def test_json_schema_and_size(summary):
    size, d = summary
    assert size < 40000
    assert d["schema"] == sci.SCHEMA
    for key in ("rates", "k3_laws", "breakup_laws", "law_tables", "knobs", "sweep_2_3Torr", "triggers",
                "recommendation", "headline", "cases", "provenance"):
        assert key in d
    assert set(d["k3_laws"]) == set(sci.K3_LAWS) and set(d["breakup_laws"]) == set(sci.BREAKUP_LAWS)
    assert d["rates"]["k23"]["k"] == 5.5e-17 and d["rates"]["k24"]["k"] == 6.6e-17
    assert d["knobs"]["xi_ar"] == [0.0, 0.1, 0.3, 1.0] and d["knobs"]["b4"] == [0.5, 0.9, 1.0]
    labels = {c["label"] for c in d["cases"]}
    for need in ("singh_30mT_N2_100Wabs", "singh_30mT_N2_200Wabs", "singh_30mT_N2_400Wabs", "kang_50mT_5N2",
                 "kang_50mT_20N2", "kang_50mT_50N2", "kimura_60mT_Ar50_200W", "kimura_60mT_Ar70_200W",
                 "kimura_60mT_Ar90_200W", "scan_10Pa_50N2", "scan_30Pa_50N2", "scan_60Pa_50N2",
                 "scan_60Pa_90N2", "500mT_Ar10", "500mT_Ar50", "500mT_Ar90", "2000mT_N2_50", "3000mT_N2_50"):
        assert need in labels
    sw = d["sweep_2_3Torr"]
    npts = math.prod(len(v) for v in sw["axes"].values())
    assert npts == 108 and len(sw["n4_ne_nominal"]) == npts == len(sw["n4_ne_worst"])
    assert sw["axes"]["Tg"] == [600., 900., 1200.] and sw["axes"]["Te"] == [.7, 1., 1.5]
    assert sw["chem_model_max_rel_dev"] < 1e-10
    for c in d["cases"]:
        if not c["converged"]:
            assert c["used_for_trigger"] is False and len(c["attempts"]) >= 1
            continue
        assert c["chem_model_max_rel_dev"] < 1e-10
        v = c["nominal"]["volume"]
        assert v["n3_n2_flux"] == pytest.approx(v["n3_n2"]*sci.BOHM_N3, rel=2e-2)
        assert 0 <= v["n4_ne"] <= 1 and 0 <= v["n3_ne"] <= 1
        for ion in ("N3", "N4"):
            assert c["worst"][ion][0] >= v["score"][ion]*(1-1e-2)
        if c["group"] == "singh_2000":
            assert c["singh_table2"]["target_n3_n2"] == [0.05, 0.08]
            assert c["singh_table2"]["flux_proxy"]["volume"] == v["n3_n2_flux"]


def test_trigger_consistency(summary):
    _, d = summary
    trig = d["triggers"]
    assert d["trigger_N3_4_8Pa"] is trig["N3_4_8Pa"]["trigger"]
    assert d["trigger_N4_4_8Pa"] is trig["N4_4_8Pa"]["trigger"]
    assert d["trigger_N3_10_60Pa"] is trig["N3_10_60Pa"]["trigger"]
    assert d["trigger_N4_10_60Pa"] is trig["N4_10_60Pa"]["trigger"]
    assert d["trigger_N3_2_3Torr"] is trig["N3_2_3Torr"]["trigger"]
    assert d["trigger_N4_2_3Torr"] is trig["N4_2_3Torr"]["trigger"]
    for key, t in trig.items():
        if t["nominal"] is None:
            continue
        flag, status, flags = sci.decide(t["nominal"], t["worst"])
        assert (flag, status, flags) == (t["trigger"], t["status"], t["flags"]), key
    # Regime nominal/worst recomputed from the per-case records (4-8 Pa and 10-60 Pa have no sweep contribution).
    for regime in ("4_8Pa", "10_60Pa"):
        for ion in ("N3", "N4"):
            recs = [c for c in d["cases"] if c["regime"] == regime and c["converged"]]
            nom = max(max(c["nominal"]["volume"]["score"][ion], c["nominal"]["wafer"]["score"][ion]) for c in recs)
            wst = max(c["worst"][ion][0] for c in recs)
            assert trig[f"{ion}_{regime}"]["nominal"] == pytest.approx(nom, rel=1e-2)
            assert trig[f"{ion}_{regime}"]["worst"] == pytest.approx(wst, rel=1e-2)
    hp = [c for c in d["cases"] if c["regime"] == "2_3Torr" and c["converged"]]
    assert trig["N4_2_3Torr"]["worst"] >= max(d["sweep_2_3Torr"]["n4_ne_worst"])*(1-2e-2)
    assert trig["N4_2_3Torr"]["nominal"] >= max(c["nominal"]["volume"]["score"]["N4"] for c in hp)*(1-1e-2)
    assert ("verdict: GO" in d["recommendation"]) == any(t["trigger"] for k, t in trig.items() if "bridge" not in k)
