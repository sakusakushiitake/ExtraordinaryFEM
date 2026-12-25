import json
from pathlib import Path

import pytest

from extraordinaryfem import Result
from extraordinaryfem.agent import BudgetExhausted, Experiment, Plan, run_plan
from extraordinaryfem.cli import main


@pytest.mark.slow
def test_cli_example(tmp_path, capsys):
    example = Path(__file__).parents[1] / "examples" / "agent.json"
    assert main(["agent", str(example), "--root", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["jobs"] == 2 and report["ok"]
    first, second = report["results"]
    assert second["stats"]["electric_energy"] == pytest.approx(4 * first["stats"]["electric_energy"])
    assert not first["assessment"]["provenance"]["experimentally_validated"]
    assert Result.load(first["result"]).model.parameters.voltage == 50
    saved = Path(report["directory"]) / "plan.json"
    assert Plan.model_validate_json(saved.read_bytes()).cases[1].changes == {"voltage": 100}


def test_preflight(tmp_path):
    for case in ({"changes": {"bad": 1}}, {"retry_iterations": 2}, {"typo": True}):
        with pytest.raises(ValueError):
            run_plan({"model": "parallel_plate", "cases": [{}, case]}, root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.slow
def test_refinement_budget(tmp_path):
    with Experiment("parallel_plate", root=tmp_path, budget={"max_jobs": 1}) as experiment:
        result = experiment.run({"refine_levels": 2})
        assert result["assessment"]["verification"]["mesh"]=="passed" and result["ok"]
        with pytest.raises(BudgetExhausted):
            experiment.run({})


@pytest.mark.slow
def test_retry_consumes_budget(tmp_path):
    report = run_plan(
        {
            "model": "swp_300mm",
            "budget": {"max_jobs": 2},
            "cases": [{"changes": {"pressure": 10, "max_iterations": 1}, "retry_iterations": 2}, {}],
        },
        root=tmp_path,
    )
    assert report["stop_reason"] == "budget_exhausted" and not report["ok"]
    assert report["jobs"] == 2 and report["results"][0]["retry"]
    history = json.loads((Path(report["directory"]) / "history.json").read_text(encoding="utf8"))
    assert [row["ok"] for row in history["attempts"]] == [False, False]


def test_worker_limit(tmp_path):
    report = run_plan(
        {"model": "parallel_plate", "budget": {"memory_mb": 1}, "cases": [{}, {}]}, root=tmp_path
    )
    assert report["stop_reason"] == "memory_limit" and report["jobs"] == 1
    assert not report["complete"] and not report["ok"]
