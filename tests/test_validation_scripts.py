"""Offline checks of saved validation reports and archive preflights."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from validation import run_ar_n2_phase4_validation as phase4
from validation._historical import HistoricalInputMissingError, require_historical_inputs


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
    assessment = dict(numerical_converged=True, conservation_passed=True, failed_balances=[],
                      within_model_applicability=False, design_eligible=False)
    params = SimpleNamespace(mode="swp", pressure=30., gas={"Ar": .8, "N2": .2})
    model = SimpleNamespace(parameters=params, mesh=SimpleNamespace(size=.008))
    r = SimpleNamespace(model=model, stats={"Tg_max": 420.}, warnings=["thick_sheath", "ion_mix"],
                        assessment=assessment | {"mesh_verified": False},
                        convergence=dict(converged=True, iterations=37))
    row = phase4.metrics("test", "swp", r, template="swp_300mm", preset="high_pressure")
    assert row == dict(label="test", group="swp", template="swp_300mm", mode="swp",
                       pressure_Pa=30., gas=params.gas, mesh_size_m=.008, preset="high_pressure",
                       tier="required", warnings=["ion_mix", "thick_sheath"], assessment=assessment,
                       Tg_max=420., converged=True, iterations=37, post_finish_failed=False)


def test_check_existing(tmp_path):
    cmd = [sys.executable, phase4.__file__, "--check-existing"]
    saved = phase4.OUT.read_bytes()
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert report["passed"]
    if report["schema"] == "arn2-phase4-final-v1":
        assert "Legacy" in report["note"]
    assert phase4.OUT.read_bytes() == saved
    data = campaign()
    last = data["rows"].pop()
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(data), encoding="utf8")
    proc = subprocess.run([*cmd, path], cwd=tmp_path, capture_output=True)
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["missing"] == [last["label"]]


def test_historical_inputs(tmp_path):
    present = tmp_path / "present.json"
    present.touch()
    require_historical_inputs("check", [present])
    missing = [tmp_path / "first.json", tmp_path / "second.json"]
    with pytest.raises(HistoricalInputMissingError) as caught:
        require_historical_inputs("check", [*missing, present])
    error = caught.value
    assert error.missing == missing and error.script == "check" and error.commit == "354cb16~1"
    assert error.commands == [f"git show 354cb16~1:validation/{p.name} > validation/{p.name}" for p in missing]
    assert all(str(p) in str(error) for p in missing)
    assert "Do NOT regenerate" in str(error)
    assert "validation/historical_phase_summary.json" in str(error)


PHASE1 = ["phase1_baseline.json", "phase1_1_results.json", "phase1_2a_results.json", "phase1_2b_results.json"]
PHASE4 = ["phase4_baseline.json", "phase2b_4c2_results.json"]


@pytest.mark.parametrize("name,args,expected", [
    ("bench_phase1", ["--output", "unused.json"], PHASE1[:1]),
    ("bench_phase1_2a", ["suite", "unused.json"], PHASE1[:2]),
    ("bench_phase1_2a", ["isa", "unused.json"], PHASE1[:1]),
    ("bench_phase1_2b", ["suite", "unused.json"], PHASE1[:3]),
    ("bench_phase1_3a", ["suite", "unused.json"], PHASE1),
    ("phase4_baseline", [], PHASE4[1:]),
    ("phase4a_validate", [], PHASE4),
    ("phase4a_validate", ["--isolated-bench"], PHASE4[:1]),
])
@pytest.mark.parametrize("module", [False, True])
def test_archive_preflight(tmp_path, name, args, expected, module):
    # Isolate the script even on a checkout with restored historical files.
    folder = tmp_path / "validation"
    folder.mkdir()
    source = Path(phase4.__file__).parent
    for script in ("__init__", "_historical", "bench_phase1", "bench_phase1_2a", "bench_phase1_2b", name):
        shutil.copyfile(source / (script + ".py"), folder / (script + ".py"))
    entry = ["-m", "validation." + name] if module else [folder / (name + ".py")]
    proc = subprocess.run([sys.executable, *entry, *args], cwd=tmp_path,
                          capture_output=True, text=True, timeout=10)
    assert proc.returncode != 0 and "HistoricalInputMissingError" in proc.stderr, proc.stderr
    assert proc.stderr.count("git show 354cb16~1:") == len(expected)
    for filename in expected:
        assert f"git show 354cb16~1:validation/{filename} > validation/{filename}" in proc.stderr
    assert not (tmp_path / "unused.json").exists()
    assert not (tmp_path / "runs").exists()
