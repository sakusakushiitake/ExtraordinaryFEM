"""Phase 0 Ar/N2 kinetics: reference CSV schema, frozen baseline JSON, Singh geometry."""
import csv
import json
import math
from pathlib import Path

import pytest

from validation import ar_n2_kinetics_benchmark as bench

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/"validation"/"reference"
BASELINE = ROOT/"validation"/"ar_n2_phase0_baseline.json"
COLUMNS = ["dataset", "gas", "pressure_mTorr", "power_W", "Ar_fraction", "observable", "value", "unit",
           "source_loc", "notes"]
DATASETS = ("singh_2000", "kimura_2010", "henriques_2002")
GASES = {"Ar", "N2", "Ar/N2", "O2"}


def rows(name):
    with (REF/(name+".csv")).open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS
        return list(reader)


@pytest.mark.parametrize("name", DATASETS)
def test_reference_csv_schema(name):
    data = rows(name)
    assert len(data) >= 40
    assert (REF/(name+".csv")).stat().st_size < 40_000
    for r in data:
        assert r["dataset"] == name
        assert r["gas"] in GASES
        assert r["observable"] and r["unit"] and r["source_loc"] and r["notes"]
        assert math.isfinite(float(r["value"]))
        if r["pressure_mTorr"]:
            assert float(r["pressure_mTorr"]) > 0
        if r["power_W"]:
            assert float(r["power_W"]) > 0
        if r["Ar_fraction"]:
            assert 0. <= float(r["Ar_fraction"]) <= 1.
        if r["gas"] == "N2":
            assert r["Ar_fraction"] in ("", "0.0", "0")
        if r["source_loc"].startswith("Fig."):
            # Every figure value carries its provenance class.
            assert "FIGURE-READ" in r["notes"] or "VECTOR-EXTRACTED" in r["notes"]
        if r["observable"].startswith("model_"):
            assert "model" in r["notes"]


def lookup(data, **match):
    hits = [r for r in data if all(r[k] == v for k, v in match.items())]
    assert len(hits) == 1, match
    return float(hits[0]["value"])


def test_singh_tables_transcribed():
    s = rows("singh_2000")
    for p, t in (("2", 3.17), ("10", 2.22), ("20", 1.73), ("40", 1.55)):
        assert lookup(s, pressure_mTorr=p, observable="T_tail_measured") == t
    for P, a, b, n, tw in (("400", .11, .08, .012, 300), ("550", .16, .07, .013, 353), ("700", .27, .05, .016, 387)):
        assert lookup(s, power_W=P, observable="N_plus_over_N2_plus") == a
        assert lookup(s, power_W=P, observable="N3_plus_over_N2_plus") == b
        assert lookup(s, power_W=P, observable="N_over_N2") == n
        assert lookup(s, power_W=P, gas="N2", observable="T_neutral_wall") == tw
    o2 = [r for r in s if r["gas"] == "O2"]
    assert len(o2) == 9 and all(r["source_loc"] == "Table III" for r in o2)
    d3 = [r for r in s if r["observable"] == "D3_vibrational_dip"]
    assert {r["source_loc"] for r in d3} == {"Fig. 9", "Fig. 10"}
    assert all(r["pressure_mTorr"] == "60" and r["power_W"] == "350" for r in d3 if r["source_loc"] == "Fig. 10")


def test_kimura_and_henriques_coverage():
    k = rows("kimura_2010")
    for obs in ("ne", "Te_bulk_Tb", "Te_tail_Th", "Tr_rotational", "Tv_vibrational", "N_density_actinometry"):
        assert {r["pressure_mTorr"] for r in k if r["observable"] == obs} == {"30", "60", "110"}
    assert {r["pressure_mTorr"] for r in k if r["observable"] == "N2plus_rel_I391_over_ne"} == {"30", "110"}
    assert all(r["power_W"] == "200" for r in k if not r["observable"].startswith("model_"))
    h = rows("henriques_2002")
    for obs in ("Tg_rotational_dz12cm", "N2plus_rel_I391", "N_over_N2_rel_actinometry", "Ar_3P2_density"):
        assert {r["pressure_mTorr"] for r in h if r["observable"] == obs} == {"500", "2000"}


@pytest.fixture(scope="module")
def baseline():
    assert BASELINE.exists(), "run: python validation/ar_n2_kinetics_benchmark.py --phase phase0"
    assert BASELINE.stat().st_size < 35_000
    return json.loads(BASELINE.read_text(encoding="utf8"))


def test_baseline_groups_and_ledger(baseline):
    assert baseline["phase"] == "phase0" and baseline["schema"] == bench.SCHEMA
    groups = baseline["groups"]
    expected = {}
    for c in bench.cases():
        expected.setdefault(c["group"], []).append(c["label"])
    assert set(groups) == set(expected) == {"kang_2011", "shin_2022", "yasaka_2013", "singh_2000"}
    for g, labels in expected.items():
        assert [x["label"] for x in groups[g]] == labels
        for item in groups[g]:
            assert "converged" in item and "post_finish_check_failed" in item
            if "error" in item:
                continue
            ledger = item["ledger"]
            assert set(bench.LEDGER) <= set(ledger)
            assert any(k.startswith("cost_") and k.endswith("_W") for k in ledger)
            for key in ("Te", "ne", "N", "N_over_N2", "Ar_plus", "N2_plus", "N_plus", "Ar_meta", "N2_A", "Tg"):
                assert key in item["probe"]
    for item in groups["shin_2022"]:
        assert item["ledger"]["vibration_input_W"] is not None
    kang = {x["label"]: x for x in groups["kang_2011"]}
    assert len(kang) == 13 and kang["kang_50mT_20N2"]["reference"]["Te_eV"] == 2.386
    assert all(x["controls"]["power_W"] in (100.0, 200.0) for x in groups["singh_2000"])


def test_singh_model_geometry():
    p = bench.build_singh_2000_model()
    m = p.model
    g, prm = m.geometry, m.parameters
    assert (g.template, g.radius, g.gap, g.window) == ("icp_300mm", .100, .100, .0095)
    assert g.rings == [.025, .050, .075] and g.wafer_radius == .075
    assert m.materials[1].epsilon_r == 9.8 and "Alumina" in m.materials[1].name
    assert prm.mode == "icp" and prm.microwave_frequency == 13.56e6
    assert prm.icp_power_plane == "absorbed" and prm.microwave_power == 100.
    assert prm.pressure == pytest.approx(30*.133322368421)
    assert prm.gas == {"N2": 1.0} and prm.vibration_model == "transport"
    assert bench.SINGH_PROBE == pytest.approx((0.0, 0.024))
    assert p.validate()["valid"]
    mesh = p.mesh()
    zmax = max(pt[1] for pt in mesh.points)
    assert zmax >= g.gap
    ar = bench.build_singh_2000_model(20., {"Ar": 2.}, 150.)
    assert ar.model.parameters.gas == {"Ar": 1.0} and ar.model.parameters.vibration_model == "off"
    assert ar.model.parameters.microwave_power == 150.


def test_cli_controls():
    args = type("A", (), dict(parameters={}, gamma_n=.01, predissociation="legacy"))()
    assert bench.overrides_from(args) == {"wall_n_recombination": .01}
    args.predissociation = "iaa_full"
    if "n2_predissociation" not in bench.Controls.model_fields:
        with pytest.raises(SystemExit):
            bench.overrides_from(args)
    else:
        assert bench.overrides_from(args) == {"wall_n_recombination": .01, "n2_predissociation": "iaa_full"}
    assert {c["group"] for c in bench.cases(["shin_2022"])} == {"shin_2022"}
    with pytest.raises(SystemExit):
        bench.cases(["nope"])
