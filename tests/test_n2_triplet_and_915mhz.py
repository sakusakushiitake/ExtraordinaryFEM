import hashlib

import numpy as np
import pytest

from extraordinaryfem import Project, Result, _core
from extraordinaryfem.config import ar_n2_physics
from extraordinaryfem.power import ledger


def test_tight_triplet_fixed_point():
    p = Project.from_template("kang_2011").set_parameters(
        size=.012, gas={"N2": .5, "Ar": .5}, cold_rates="extended", tolerance=1.e-7, max_iterations=900)
    a = p.set_parameters(triplet_solver="scalar").solve()
    b = p.set_parameters(triplet_solver="coupled").solve()
    assert a.convergence["converged"] and b.convergence["converged"]
    assert b.stats["triplet_local_residual"] < 1.e-7
    assert b.stats["triplet_global_residual"] < 1.e-7
    for key in ("N2_A", "N2_B", "N2_C", "Ar_meta", "N", "ne", "Te", "Tg", "Ar_plus",
                "N_plus", "N2_plus", "potential"):
        ref = np.nan_to_num(a.nodes[key])
        diff = np.nan_to_num(b.nodes[key])-ref
        assert np.linalg.norm(diff) < 1.e-5*max(1., np.linalg.norm(ref)), key


@pytest.mark.slow
@pytest.mark.parametrize("advanced", [False, True])
def test_thread_determinism(advanced):
    prev = _core.rate_threads()
    results = set()
    options = ar_n2_physics("high_pressure", gas_heat=True) if advanced else {}
    options.update(cold_rates="extended", triplet_solver="coupled", gas_model="mixture", size=.012)
    try:
        for team in (1, 2, 4, 8):
            _core.set_omp_threads(team)
            r = Project.from_template("kang_2011").set_parameters(**options).solve()
            assert r.convergence["converged"]
            assert r.stats["triplet_coupled"]
            assert ("N4_plus" in r.nodes) == advanced
            digest = hashlib.sha256()
            for key in sorted(r.nodes):
                digest.update(key.encode())
                digest.update(np.ascontiguousarray(r.nodes[key], dtype="<f8").tobytes())
            results.add((digest.digest(), r.stats["iterations"], r.stats["residual"]))
    finally:
        _core.set_omp_threads(prev)
    assert len(results) == 1


@pytest.mark.parametrize("vibr", [False, True])
@pytest.mark.parametrize("power", [-1., 0., 1.])
def test_heat_marker_and_historical_routing(vibr, power):
    s = dict(cost_error=0., gas_walls_W=0., cost_N2_rotation_W=power)
    if vibr:
        s["vibration_vt_W"] = .5
    before = ledger(s)
    assert ("cost_N2_rotation_W" in before["gas"]["input_W"]) == vibr
    s["gas_rotation_W"] = power
    new = ledger(s)
    assert new["gas"]["input_W"]["gas_rotation_W"] == power
    assert new["modeled_total"]["output_W"]["rotation_mismatch_W"] == 0.
    s["gas_rotation_W"] += .25
    assert ledger(s)["modeled_total"]["residual_W"] == pytest.approx(
        new["modeled_total"]["residual_W"]+.25)
    del s["gas_walls_W"]
    assert "gas" not in ledger(s)
    assert ledger(s)["modeled_total"]["output_W"]["cost_N2_rotation_W"] == power


def test_refined_result_and_gas_ledger(tmp_path):
    p = Project.from_template("kang_2011").set_parameters(
        size=.012, gas_heat=True, kinetic_grid="refined", n2_rotation="reversible",
        cold_rates="extended", triplet_solver="coupled")
    r = p.solve()
    assert r.convergence["converged"]
    assert r.stats["gas_rotation_W"] == pytest.approx(r.stats["cost_N2_rotation_W"], rel=1.e-11)
    assert r.series["eedf"]@r.series["energy_width_ev"] == pytest.approx(1.)
    path = tmp_path/"reversible.h5"
    r.save(path)
    rr = Result.load(path)
    assert rr.power_ledger == r.power_ledger
    assert rr.metadata["ar_n2_kinetics"]["kinetic_grid"] == "refined"
    sample = rr.eedf_at(0., .025)
    assert sample["integral"] == pytest.approx(1.)
    assert sample["mean_energy_ev"] == pytest.approx(1.5*sample["Te_eV"])


@pytest.mark.slow
@pytest.mark.parametrize("template", ["swp_50ohm", "swp_915_ring"])
def test_swp_915_cold_pure_nitrogen(template):
    r = Project.from_template(template).set_parameters(
        gas={"N2": 1.}, pressure=200., microwave_power=50., microwave_reference="net",
        cold_rates="extended", triplet_solver="coupled", tolerance=.001).solve()
    assert r.convergence["converged"]
    assert r.assessment["conservation_passed"]
    assert "rate_range" not in r.warnings
    assert r.stats["energy_local_residual"] < 2.e-6
    assert r.stats["triplet_local_residual"] < .001
    assert r.stats["floor_absolute_W"] < 1.e-4


def test_n2_option_constraints_and_classification():
    from extraordinaryfem.studies import variable_class
    for name, value in {"kinetic_grid": "refined", "n2_rotation": "reversible",
                        "triplet_solver": "coupled", "cold_rates": "extended"}.items():
        assert variable_class(name)
        for template in ("icp_ar_o2", "icp_sih4_ar"):
            with pytest.raises(ValueError, match="Ar/N2"):
                Project.from_template(template).set_parameters(**{name: value})
        with pytest.raises(ValueError, match="Ar/N2"):
            Project.from_template("swp_50ohm").set_parameters(hybrid_iterations=1, **{name: value})


def test_effective_defaults_and_explicit_legacy():
    from extraordinaryfem.config import Model
    project = Project.from_template("swp_50ohm")
    legacy = dict(cold_rates="legacy", triplet_solver="scalar",
                  kinetic_grid="uniform", n2_rotation="forward_only")
    enabled = dict(legacy, cold_rates="extended", triplet_solver="coupled")
    assert project.model.kinetic_options() == enabled
    for params in (dict(energy_cells=690), dict(gas={"Ar": 1.}), dict(hybrid_iterations=1, electron_samples=256),
                   dict(coulomb="ee_ei", vibration_model="transport"), dict(vibration_model="transport"),
                   dict(eedf="maxwellian")):
        assert Project(project.model).set_parameters(**params).model.kinetic_options() == legacy
    assert Project(project.model).set_parameters(energy_cells=691).model.kinetic_options() == enabled
    for name in ("kang_2011", "icp_ar_o2", "icp_sih4_ar", "ccp_300mm"):
        assert Project.from_template(name).model.kinetic_options() == legacy
    saved = project.set_parameters(**legacy).model.model_dump_json()
    assert Model.model_validate_json(saved).kinetic_options() == legacy


@pytest.mark.slow
def test_pre_upgrade_results_keep_legacy_semantics(tmp_path):
    import h5py
    import json
    p = Project.from_template("swp_50ohm").set_parameters(size=.009, **{
        "triplet_solver": "scalar", "cold_rates": "legacy"})
    r = p.solve()
    path = tmp_path/"prior.h5"
    r.save(path)
    with h5py.File(path, "r+") as h:
        model = json.loads(h.attrs["model"])
        for name in ("cold_rates", "triplet_solver"):
            model["parameters"].pop(name, None)
        h.attrs["model"] = json.dumps(model)
        summary = json.loads(h.attrs["summary"])
        summary["metadata"].pop("ar_n2_kinetics", None)
        h.attrs["summary"] = json.dumps(summary)
    old = Result.load(path)
    assert old.model.kinetic_options() == p.model.kinetic_options()
    assert old.power_ledger == r.power_ledger
    assert old.solution_id() == r.solution_id()
