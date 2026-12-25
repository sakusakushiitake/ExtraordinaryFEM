"""Phase S3 verification tests:
1. Pure Ar forward Landau convergence under adaptive rate_cache + coulomb=ee_ei.
2. Canonical five-field assessment across EM and discharge modes.
3. Project.with_lxcat() local BOLSIG+/LXCat import helper.
4. Project.solve(auto_continue=True) automatic continuation metadata & convergence.
5. Strict auto_continue: intermediate stages never stand in for the requested condition.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from extraordinaryfem import AutoContinuationError, Project
from extraordinaryfem.studies import selectable

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_pure_ar_adaptive_coulomb_landau_converges():
    """Regression for forward Landau stall at low Te / high ionization in pure Ar."""
    p = Project.from_template("kang_2011").set_parameters(
        pressure="20 mTorr",
        **{"gas.N2": 0.0},
        coulomb="ee_ei",
        electron_transport="eedf",
        rate_model="local",
        rate_cache="adaptive",
    )
    r = p.solve()
    assert r.convergence["converged"] is True
    a = r.assessment
    assert a["converged"] is True
    assert a["provenance"]["data_source"] == "verified_literature"
    assert a["provenance"]["experimentally_validated"] is False


def test_assessment_em_and_summary_dict():
    p = Project.from_template("cavity")
    r = p.solve()
    s = r.summary()
    a = s["assessment"]
    assert set(a) == {"converged", "balances", "warnings", "verification", "provenance"}
    assert set(a["balances"]) == {"passed", "failed", "residuals"}
    assert set(a["warnings"]) == {"numerical_invalid", "model_applicability", "advisory"}
    assert set(a["verification"]) == {"mesh", "timestep", "branch"}
    assert set(a["provenance"]) == {"data_source", "datasets", "experimentally_validated"}
    assert a["converged"] is True
    assert a["provenance"]["data_source"] == "not_applicable"


@pytest.mark.slow
def test_project_with_lxcat_local_import(tmp_path, monkeypatch):
    monkeypatch.setenv("EFEM_HOME", str(tmp_path / "efem_home"))
    ar_file = REPO / "benchmarks" / "comsol_pack" / "inputs" / "iaa2023_Ar_bolsig.txt"
    assert ar_file.is_file()
    p = Project.from_template("kang_2011").set_parameters(**{"gas.N2": 0.0})
    p.with_lxcat(ar_file, source="Local LXCat Test", license_name="CC BY 4.0", version="test-1")
    assert len(p.model.chemistry) == 64
    r = p.solve()
    assert r.convergence["converged"] is True
    assert r.assessment["provenance"]["data_source"] == "user_supplied"


def test_project_auto_continue_on_discharge():
    p = Project.from_template("kang_2011").set_parameters(
        pressure="20 mTorr",
        **{"gas.N2": 0.0},
        size=0.005,
    )
    r = p.solve(auto_continue=True)
    assert r.convergence["converged"] is True
    assert "auto_continuation" in r.metadata
    assert isinstance(r.metadata["auto_continuation"]["used"], bool)


def test_auto_continue_review_repro_raises_with_partial_result():
    """Review repro: a non-converged 50 Pa stage must not be returned as the 100 Pa result."""
    p = Project.from_template("kang_2011").set_parameters(pressure=100., size=.006, max_iterations=1)
    with pytest.raises(AutoContinuationError) as info:
        p.solve(auto_continue=True)
    exc = info.value
    assert exc.requested == {"pressure_Pa": 100.0, "mesh_size_m": 0.006}
    assert exc.reached["pressure_Pa"] == 50.0
    assert exc.reason == "stage_not_converged"
    assert exc.direct_attempt["attempted"] is True
    partial = exc.partial_result
    assert partial.model.parameters.pressure == 50.0
    assert "continuation_incomplete" in partial.warnings
    meta = partial.metadata["auto_continuation"]
    assert meta["target_reached"] is False
    assert meta["completed"] is False
    assert meta["requested_pressure_Pa"] == 100.0
    assert meta["reached_pressure_Pa"] == 50.0
    assert meta["stages"] == exc.stages and exc.stages[-1]["pressure_Pa"] == 50.0
    assert "continuation_incomplete" in partial.assessment["warnings"]["numerical_invalid"]
    assert not selectable(partial.assessment, partial.convergence)
    # The project itself still describes the requested condition.
    assert p.model.parameters.pressure == 100.0


class _Stage:
    """Stand-in for a Result returned by one continuation stage."""
    def __init__(self, model, converged=True, extinct=False):
        self.model = model
        self.convergence = {"converged": converged, "extinct": extinct, "iterations": 3}
        self.stats = {}
        self.metadata = {}
        self.warnings = []


def _record_solves(monkeypatch, outcome):
    """Patch Project.solve below auto_continue; outcome(call_index) -> converged flag or exception."""
    original = Project.solve
    calls = []

    def solve(self, *, progress=None, checkpoint=None, resume=False, initial=None, fields=None, auto_continue=False):
        if auto_continue:
            return original(self, progress=progress, checkpoint=checkpoint, resume=resume, initial=initial,
                            fields=fields, auto_continue=True)
        calls.append(dict(pressure=float(self.model.parameters.pressure), size=float(self.model.mesh.size),
                          checkpoint=checkpoint, fields=fields, initial=initial))
        state = outcome(len(calls) - 1)
        if isinstance(state, Exception):
            raise state
        return _Stage(self.model, converged=state)

    monkeypatch.setattr(Project, "solve", solve)
    return calls


@pytest.mark.parametrize("size,plan", [
    (.006, [(50.0, .006), (90.0, .006), (100.0, .006)]),               # coarse == target mesh
    (.004, [(50.0, .005), (90.0, .005), (100.0, .005), (100.0, .004)]),  # extra refinement stage
])
def test_auto_continue_checkpoint_and_fields_only_on_final_stage(monkeypatch, tmp_path, size, plan):
    checkpoint = tmp_path / "state.npz"
    fields = ["ne", "Te"]
    # Direct attempt does not converge, every ladder stage does.
    calls = _record_solves(monkeypatch, lambda i: i > 0)
    p = Project.from_template("kang_2011").set_parameters(pressure=100., size=size)
    r = p.solve(auto_continue=True, checkpoint=checkpoint, fields=fields)
    direct, stages = calls[0], calls[1:]
    assert (direct["pressure"], direct["size"]) == (100.0, size)
    assert direct["checkpoint"] == checkpoint and direct["fields"] == fields
    assert [(c["pressure"], c["size"]) for c in stages] == plan
    for c in stages[:-1]:
        assert c["checkpoint"] is None and c["fields"] is None
    assert stages[-1]["checkpoint"] == checkpoint and stages[-1]["fields"] == fields
    assert stages[0]["initial"] is None and all(c["initial"] is not None for c in stages[1:])
    meta = r.metadata["auto_continuation"]
    assert meta["used"] is True and meta["completed"] is True and meta["target_reached"] is True
    assert meta["failure_reason"] is None
    assert (meta["reached_pressure_Pa"], meta["reached_mesh_size_m"]) == (100.0, size)
    assert meta["direct_attempt"] == {"attempted": True, "succeeded": True, "converged": False,
                                      "extinct": False, "error": None}
    assert [s["stage"] for s in meta["stages"]] == list(range(1, len(plan) + 1))
    assert "continuation_incomplete" not in r.warnings


def test_auto_continue_stage_error_keeps_last_reached_stage(monkeypatch):
    # Direct attempt raises, stage 1 (50 Pa) converges, stage 2 (90 Pa) raises.
    def outcome(i):
        if i == 0:
            return RuntimeError("direct failed")
        if i == 2:
            return FloatingPointError("stage blew up")
        return True
    calls = _record_solves(monkeypatch, outcome)
    p = Project.from_template("kang_2011").set_parameters(pressure=100., size=.006)
    with pytest.raises(AutoContinuationError) as info:
        p.solve(auto_continue=True)
    exc = info.value
    assert len(calls) == 3
    assert exc.direct_attempt == {"attempted": True, "succeeded": False, "converged": False, "extinct": False,
                                  "error": "RuntimeError: direct failed"}
    assert exc.reason == "stage_error: FloatingPointError: stage blew up"
    assert exc.reached == {"pressure_Pa": 50.0, "mesh_size_m": .006}
    assert isinstance(exc.__cause__, FloatingPointError)
    assert exc.stages[-1]["error"] == "FloatingPointError: stage blew up"
    assert "continuation_incomplete" in exc.partial_result.warnings
    assert exc.partial_result.metadata["auto_continuation"]["failure_reason"] == exc.reason


def test_auto_continue_invalid_model_raises_before_continuation(monkeypatch):
    calls = _record_solves(monkeypatch, lambda i: True)
    p = Project.from_template("kang_2011").set_parameters(pressure=100., size=.006, max_nodes=100)
    with pytest.raises(ValueError, match="budget"):
        p.solve(auto_continue=True)
    assert calls == []
