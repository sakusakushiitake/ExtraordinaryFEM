"""Offline checks of the saved Ar/N2 Phase 4 validation report and its gate."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from validation import run_ar_n2_phase4_validation as phase4


def campaign():
    return dict(schema=phase4.SCHEMA, rows=[
        dict(label=label, tier="required", converged=True, post_finish_failed=False,
             assessment=dict(conservation_passed=True))
        for label in phase4.REQUIRED_LABELS
    ])


def test_required_gate():
    data = campaign()
    assert len(set(phase4.REQUIRED_LABELS)) == 21
    assert phase4.evaluate_gate(data) == dict(
        passed=True, missing=[], unconverged=[], post_finish_failed=[], conservation_failed=[], reasons=[])
    failure = dict(converged=False, post_finish_failed=True, assessment=dict(conservation_passed=False))
    data["rows"].append(dict(label="uncertified", tier="exploratory", **failure))
    data["rows"].append(dict(label="outside_gate", tier="required", **failure))
    assert phase4.evaluate_gate(data)["passed"]
    first = data["rows"][0]
    first["tier"] = "exploratory"
    assert phase4.evaluate_gate(data)["missing"] == [first["label"]]


@pytest.mark.parametrize("change,reason", [
    (None, "missing"),
    (dict(converged=False), "unconverged"),
    (dict(post_finish_failed=True), "post_finish_failed"),
    (dict(assessment=dict(conservation_passed=False)), "conservation_failed"),
])
def test_required_failure(change, reason):
    data = campaign()
    row = data["rows"].pop()
    if change:
        data["rows"].append(row | change)
    gate = phase4.evaluate_gate(data)
    assert not gate["passed"] and gate["reasons"]
    assert gate[reason] == [row["label"]]


def test_case_metadata():
    assessment = dict(converged=True, balances=dict(passed=True, failed=[], residuals={}),
                      warnings=dict(numerical_invalid=[], model_applicability=["thick_sheath"], advisory=[]),
                      verification=dict(mesh="unchecked", timestep="unchecked", branch="unchecked"),
                      provenance=dict(data_source="verified_literature", experimentally_validated=False, datasets=[]))
    params = SimpleNamespace(mode="swp", pressure=30., gas={"Ar": .8, "N2": .2})
    model = SimpleNamespace(parameters=params, mesh=SimpleNamespace(size=.008))
    r = SimpleNamespace(model=model, stats={"Tg_max": 420.}, warnings=["thick_sheath", "ion_mix"],
                        assessment=assessment,
                        convergence=dict(converged=True, iterations=37))
    row = phase4.metrics("test", "swp", r, template="swp_300mm", preset="high_pressure")
    assert row == dict(label="test", group="swp", template="swp_300mm", mode="swp",
                       pressure_Pa=30., gas=params.gas, mesh_size_m=.008, preset="high_pressure",
                       tier="required", warnings=["ion_mix", "thick_sheath"],
                       assessment=dict(numerical_converged=True, conservation_passed=True, failed_balances=[],
                                       within_model_applicability=False),
                       Tg_max=420., converged=True, iterations=37, post_finish_failed=False)


def test_check_existing(tmp_path):
    cmd = [sys.executable, phase4.__file__, "--check-existing"]
    saved = phase4.OUT.read_bytes()
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert report["passed"] and report["schema"] == phase4.SCHEMA
    assert phase4.OUT.read_bytes() == saved
    data = campaign()
    last = data["rows"].pop()
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(data), encoding="utf8")
    proc = subprocess.run([*cmd, path], cwd=tmp_path, capture_output=True)
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["missing"] == [last["label"]]
