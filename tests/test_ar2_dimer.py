"""Pure Ar with the native Ar2+ dimer ion (cluster_ions="ar2").

Inventory, coupled SWP solves, trajectories, CLI / REST catalog, pulsed
transport and the rules that keep the dimer separate from Ar/N2 chemistry.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from extraordinaryfem import Project, Result
from extraordinaryfem.api import create_app

ROOT = Path(__file__).resolve().parents[1]
NITROGEN_IONS = ("N2_plus", "N_plus", "N4_plus", "N3_plus", "ArN_plus", "ArN2_plus")
TOKEN = "0123456789abcdefghijklmno"


def dimer(pressure=10., **params):
    return Project.from_template("swp_50ohm").set_parameters(**dict(size=.01, pressure=pressure, gas={"Ar": 1.},
        gas_heat=False, gas_temperature=500., tm_basis="radial", bias_mode="off", inner_power_fraction=1.,
        microwave_reference="absorbed", microwave_power=200., max_iterations=700, cold_rates="extended",
        cluster_ions="ar2", compute_device="cpu") | params)


def check_inventory(table):
    rx = {r["id"]: r for r in table["reactions"]}
    ions = {s["id"] for s in table["species"] if s["charge"] > 0}
    assert "Ar2_plus" in ions and not {"N4_plus", "N3_plus", "ArN_plus", "ArN2_plus"} & ions
    assert not [k for k in rx if k.startswith(("cluster_", "candidate_", "return_N"))]
    assert rx["return_Ar2_plus"]["products"] == {"Ar": 2} and rx["return_Ar2_plus"]["incident"] == "Ar2_plus"
    assert (rx["ar2_assoc"]["reactants"], rx["ar2_assoc"]["products"]) == ({"Ar_plus": 1, "Ar": 2},
                                                                             {"Ar2_plus": 1, "Ar": 1})
    assert rx["ar2_assoc"]["units"] == "m⁶/s" and rx["ar2_assoc"]["reference_rate"]["value"] == 2.5e-43
    assert rx["ar2_dr"]["products"] == {"Ar_meta": 1, "Ar": 1} and rx["ar2_dr"]["units"] == "m³/s"
    assert rx["ar2_dr"]["temperature"] == "electron"
    assert rx["ar2_dr"]["reference_rate"]["value"] == pytest.approx(8.5e-13*(1./.025852)**-.67)
    meta = table["sources"]["arn_ions"]
    assert meta["model"] == "argon-dimer-v1" and meta["ions"] == meta["evaluated"] == ["Ar2_plus"]


def test_species_catalog_lists_only_the_dimer():
    table = dimer().species_catalog()   # compiles the mechanism: element and charge conservation
    check_inventory(table)
    off = dimer().set_parameters(cluster_ions="off").species_catalog()
    assert "Ar2_plus" not in {s["id"] for s in off["species"]}
    assert off["mechanism_digest"] != table["mechanism_digest"]


@pytest.fixture(scope="module")
def solved():
    return {pressure: dimer(pressure).solve() for pressure in (10., 100.)}


@pytest.mark.slow
@pytest.mark.parametrize("pressure", (10., 100.))
def test_pure_argon_swp_solve(solved, pressure, tmp_path):
    r = solved[pressure]
    assert r.convergence["converged"] and r.assessment["numerical_converged"]
    assert r.assessment["conservation_passed"]
    assert r.stats["Ar2_plus_fraction_avg"] > 0. and r.stats["Ar2_plus_source_s"] > 0.
    assert abs(r.stats["arn_balance_error"]) < .01
    assert r.metadata["arn_ions"]["model"] == "argon-dimer-v1" and "argon_dimer" in r.warnings
    assert np.max(r.nodes["Ar2_plus"]) > 0.
    for k in NITROGEN_IONS:
        np.testing.assert_array_equal(r.nodes[k], 0.)
    saved = Result.load(r.export(tmp_path/"ar2.h5"))
    assert saved.solution_id() == r.solution_id()
    np.testing.assert_array_equal(saved.nodes["Ar2_plus"], r.nodes["Ar2_plus"])
    assert saved.model.parameters.cluster_ions == "ar2"


@pytest.mark.slow
def test_dimer_fraction_grows_with_pressure(solved):
    assert solved[100.].stats["Ar2_plus_fraction_avg"] > 10.*solved[10.].stats["Ar2_plus_fraction_avg"]


@pytest.mark.slow
def test_trajectories_and_edge_sheath():
    r = Project.from_template("swp_50ohm").set_parameters(size=.007, powered_ring_width=.008, gas={"Ar": 1.},
        cluster_ions="ar2", ion_samples=200, compute_device="cpu").solve()
    assert r.assessment["numerical_converged"] and r.assessment["conservation_passed"]
    transport = r.metadata["ion_transport"]
    assert transport["tracked_species"] == ["Ar_plus", "Ar2_plus"]
    assert transport["omitted_species"] == [] and not transport["partial_result"]
    assert "ion_species_omitted" not in r.warnings
    assert r.series["Ar2_plus_iedf"].sum() > 0.
    y = r.edge_sheath(samples=64, phases=16, bins=12, axial_cells=28, radial_cells=18, guard_cells=6)
    assert y.study.ions == ["Ar_plus", "Ar2_plus"] and set(y.history) == {"Ar_plus", "Ar2_plus"}
    assert y.metadata["omitted_species"] == []


@pytest.mark.slow
def test_cli_and_rest_catalog(tmp_path):
    done = subprocess.run([sys.executable, "-m", "extraordinaryfem", "species", "swp_50ohm",
                           "--set", 'gas={"Ar":1}', "--set", "cluster_ions=ar2"],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf8", timeout=300)
    assert done.returncode == 0, done.stderr
    check_inventory(json.loads(done.stdout))
    project = Project.from_template("swp_50ohm").set_parameters(gas={"Ar": 1.}, cluster_ions="ar2")
    service = create_app(tmp_path, TOKEN, workers=1, memory_mb=1536, timeout=120)
    with TestClient(service, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        response = client.post("/v1/species", json=project.model.model_dump())
    assert response.status_code == 200, response.text
    assert response.json() == project.species_catalog()
    check_inventory(response.json())


@pytest.mark.slow
def test_short_pulse_keeps_dimer(solved):
    on = solved[10.]
    r = Project(on.model).solve_pulsed(initial=on, frequency=1.e5, duty=.5, power_on=200., steps_per_cycle=4,
                                       verify_timestep=False)
    assert r.assessment["conservation_passed"]
    assert r.model.parameters.cluster_ions == "ar2"
    assert np.max(r.nodes["Ar2_plus"]) > 0. and np.max(r.series["pulse_Ar2_plus"]) > 0.
    for k in NITROGEN_IONS:
        np.testing.assert_array_equal(r.nodes[k], 0.)


@pytest.mark.slow
def test_rejected_combinations(solved):
    for params in (dict(gas={"Ar": .5, "N2": .5}), dict(arn_ions={}), dict(n4_ar_efficiency=.5),
                   dict(n4_breakup_law="thorsteinsson_r29"), dict(hybrid_iterations=1, electron_samples=256)):
        with pytest.raises(ValueError):
            dimer(**params)
    with pytest.raises(ValueError):
        Project.from_template("kang_2011_ar").set_parameters(cluster_ions="ar2")   # ar_newton=True
    Project.from_template("kang_2011_ar").set_parameters(ar_newton=False, cluster_ions="ar2")
    with pytest.raises(ValueError):
        solved[10.].screen_arn()
