"""V4 particle/energy coupling and paired sensitivity regressions."""
import json

import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.api import field_metadata
from extraordinaryfem.field_metadata import units
from extraordinaryfem.vibration import pumping_tables
from extraordinaryfem.wave_study import WaveSensitivity, classify
from validation import benchmark_vdf_46level as reference
from validation import run_ar_n2_phase4_validation as phase4
from validation.phase5_clusters import retention
from validation.phase5_report import records


def test_gate_needs_explicit_conservation():
    row = dict(label="a", converged=True, post_finish_failed=False)
    data = dict(schema=phase4.SCHEMA, rows=[row])
    assert phase4.evaluate_gate(data, ["a"])["conservation_failed"] == ["a"]
    row["assessment"] = {"conservation_passed": True}
    assert phase4.evaluate_gate(data, ["a"])["passed"]
    data["rows"].append(row)
    assert not phase4.evaluate_gate(data, ["a"])["passed"]


def test_v4_field_units_and_domain():
    expected = {"q_ev_hi": "W/m³", "q_vibration_diss": "W/m³", "vibration_diss_rate": "m⁻³ s⁻¹",
                "ev_hi": "eV", "ev_lo": "eV", "Tv_high": "K", "p14_24": "1", "drude_effective_Te": "eV"}
    assert {name: units(name) for name in expected} == expected
    fields = field_metadata({"fields": {"nodes": expected, "cells": {}}})
    assert all(fields[k]["domain"] == "plasma_gas" for k in expected)
    assert not fields["q_ev_hi"]["nonnegative"]
    assert fields["vibration_diss_rate"]["quantity"] == "volumetric_rate"


def test_screening_uses_competing_probabilities():
    trace = dict(status=np.array([1, 1, 1, -1]), scattering=np.array([0., 1., 2., 3.]),
                 energy=np.array([9., 6., 3., 0.]))
    assert retention(trace, 0., 0.)["parent_energy_fraction"] == 1.
    row = retention(trace, .25, .25)
    assert row["surviving_fraction"] == pytest.approx(1.75/3.)
    assert row["parent_energy_fraction"] == pytest.approx(12.75/18.)
    assert row["transfer_fraction"] == row["dissociation_fraction"]
    with pytest.raises(ValueError):
        retention(trace, .8, .3)
    trace["status"][1] = 0
    with pytest.raises(ValueError):
        retention(trace, .1, .1)


def test_wave_report_rejects_partial_success(tmp_path):
    folder = tmp_path/"paired"
    folder.mkdir()
    meta = dict(index=0, template="swp_50ohm", input=dict(mesh={"size":.005}, parameters=dict(
        microwave_frequency=915e6, pressure=10., gas={"N2": .1}, microwave_power=500.)))
    output = folder/"wave-00.json"
    output.write_text(json.dumps(meta | dict(rows=[], error="No branch")))
    assert list(records(tmp_path))[0]["error"] == "No branch"
    row = dict(mode="frozen", reference="incident", levels=1, closure="local")
    output.write_text(json.dumps(meta | dict(rows=[row])))
    with pytest.raises(ValueError, match="primary comparison"):
        list(records(tmp_path))


@pytest.mark.parametrize("index", [49, 163, 245])
def test_state_resolved_coefficients(index):
    tables = pumping_tables()
    temperature = tables["rx_vib_up_total_axis"][index]
    k = reference.electrons(temperature)
    for band, e in (("high", reference.BANDS[:, 1]), ("total", reference.E)):
        delta = e[None, :]-e[:, None]
        for direction, sign in (("up", 1), ("down", -1)):
            expected = (k*np.maximum(0., sign*delta)).sum(axis=1)
            got = tables[f"rx_vib_{direction}_{band}"].reshape(-1, 46)[index]
            np.testing.assert_allclose(got, expected, rtol=1.e-10, atol=1.e-36)


def test_switches_are_explicit():
    model = Project.from_template("swp_50ohm")
    for change in (dict(vibration_products=True), dict(vibration_pumping="state_resolved")):
        with pytest.raises(ValueError, match="two_moment"):
            model.set_parameters(**change)
    model.with_ar_n2_physics("high_pressure", vibration_products=True, vibration_pumping="state_resolved")
    assert model.model.native()["vibration_products"] == 1.
    model.with_ar_n2_physics("full")
    params = model.model.parameters.model_dump()
    assert params["vibration_pumping"] == "low" and params["vibration_products"] is False
    assert "vibration_products" not in model.model.native()


@pytest.mark.slow
@pytest.mark.parametrize("level", ["validated", "full", "high_pressure"])
def test_frozen_discharge_presets(level, tmp_path):
    v4 = level == "high_pressure"
    options = (dict(size=.008, gas={"Ar": .5, "N2": .5}, pressure="2 Torr",
                    vibration_products=True, vibration_pumping="state_resolved") if v4 else
               dict(size=.006, gas={"Ar": .8, "N2": .2}, pressure=30., relaxation=.12,
                    cold_rates="extended", triplet_solver="coupled"))
    p = Project.from_template("swp_50ohm").with_ar_n2_physics(level, max_iterations=600, **options)
    r = p.solve()
    assert r.convergence["converged"] and r.assessment["balances"]["passed"]
    parent = r.model.model_dump_json()
    frozen = r.wave_solution(wave_pressure=0, tm_basis="radial", additional_levels=1)
    assert r.model.model_dump_json() == parent
    assert frozen.model.parameters.n2_plus_closure == frozen.model.parameters.cluster_ions == "off"
    assert frozen.model.parameters.vibration_model == "off"
    assert not frozen.model.parameters.vibration_products
    loaded = Result.load(frozen.export(tmp_path/"wave.h5"))
    warm = loaded.wave_solution(wave_pressure=3, pressure_poles=4)
    assert warm.mesh.digest == frozen.mesh.digest
    np.testing.assert_array_equal(warm.nodes["drude_Te"], loaded.nodes["drude_effective_Te"])
    assert abs(warm.stats["pressure_global_error"]) < 1.e-6
    if v4:
        gas = r.mesh.kernel.gas_nodes
        volumes = np.asarray(r.mesh.kernel.volumes)
        s = r.stats
        assert "vibration_reconstruction" in r.assessment["warnings"]["model_applicability"]
        assert not r.assessment["provenance"]["experimentally_validated"]
        assert s["vibration_N_share"] == pytest.approx(s["vibration_N_source_s"]/s["N_production_s"])
        assert s["vibration_N2_loss_s"] > 0
        assert s["vibration_N_source_s"] == 2.*s["vibration_N2_loss_s"]
        assert s["vibration_N_source_s"] <= s["N_production_s"]
        for field, key in (("vibration_diss_rate", "vibration_N2_loss_s"),
                           ("q_vibration_diss", "vibration_diss_W"), ("q_ev_hi", "vibration_pump_hi_W")):
            assert volumes@r.nodes[field][gas] == pytest.approx(s[key], rel=1.e-10, abs=0.)
        assert s["vibration_pump_hi_W"] != 0
        assert s["vibration_pump_lo_W"]+s["vibration_pump_hi_W"] == pytest.approx(
            s["cost_N2_vibration_W"]+s["cost_N2_superelastic_W"], rel=1.e-10)
        old = Project(p.model).set_parameters(vibration_products=False).solve()
        assert "vibration_N_source_s" not in old.stats
        assert not np.array_equal(old.nodes["N"], r.nodes["N"])


def test_wave_thresholds_and_invalid_studies():
    assert [classify(x, .01, []) for x in (.04, -.05, .149, -.15)] == ["small","medium","medium","large"]
    for uncertainty, issues in ((.2, []), (None, []), (.01, ["wave_nonlinear"])):
        assert classify(.15, uncertainty, issues) == "unresolved"
    for options in (dict(closures=["adiabatic"]), dict(closures=["local", "unknown"]),
                    dict(closures=["local", "local"]), dict(references=[]), dict(levels=8)):
        with pytest.raises(ValueError):
            WaveSensitivity(**options)
    with pytest.raises(ValueError, match="SWP"):
        Project.from_template("kang_2011").wave_sensitivity()


@pytest.mark.slow
def test_paired_reference_and_grid(monkeypatch):
    from extraordinaryfem import wave_study
    p = Project.from_template("swp_50ohm").set_parameters(size=.008, max_iterations=600)
    before = p.model.model_dump_json()
    result = p.wave_sensitivity(closures=["local", "kinetic4"], levels=0, check_seed=False, coupled=False)
    assert p.model.model_dump_json() == before
    json.dumps(result, allow_nan=False)
    assert len(result["rows"]) == 8
    assert not result["experimentally_validated"]
    for row in result["rows"]:
        metric = row["reference"]
        assert row["values"][metric] == pytest.approx(result["targets_W"][metric], rel=1e-6)
        assert "ne_avg" not in row["values"]
        assert len({t["mesh"] for t in result["rows"] if t["levels"] == row["levels"]}) == 1
        if row["closure"] != "local" and row["levels"] == 1:
            assert row["effect"]["absorbed"]["band"] == "unresolved"
            assert "branch_unverified" in row["issues"]
            assert "grid" in row and "contrast" in row
    # A completed pressure solve cannot give an effect relative to an
    # unbalanced local reference, even when the solver returned fields.
    original = wave_study.describe

    def failed_reference(r):
        info = original(r)
        if r.model.parameters.mode == "microwave" and not r.model.parameters.wave_pressure:
            info["conservation"] = False
        return info

    monkeypatch.setattr(wave_study, "describe", failed_reference)
    failed = p.wave_sensitivity(closures=["local", "isothermal"], references=["incident"],
                                levels=0, check_seed=False, verify_grid=False, coupled=False)
    last = failed["rows"][-1]
    assert "invalid_pair" in last["issues"] and "effect" not in last and "contrast" not in last
