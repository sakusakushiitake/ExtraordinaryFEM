"""FMG continuation, cold inverse tables, and branch checks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from extraordinaryfem import Project, chemistry
from extraordinaryfem.sheath_domain import coarse_sizes
from validation.helpers import field_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
@pytest.mark.parametrize("template,size,settings", [
    ("swp_50ohm", .007, dict(gas_model="mixture", vibration_model="transport")),
    ("swp_2ghz", .003, {}),
    ("swp_915_ring", .00195, {}),
    ("swp_915_ring", .0011, {}),
])
def test_fmg_branch(template, size, settings, tmp_path, monkeypatch):
    calls = []
    original = chemistry.for_model

    def record(model):
        calls.append(model.mesh.size)
        return original(model)

    monkeypatch.setattr(chemistry, "for_model", record)
    p = Project.from_template(template).set_parameters(size=size, **settings)
    ref = tmp_path / "cold.npz"
    cold = p.set_parameters(fmg=False).solve()
    assert cold.convergence["converged"] and not cold.convergence["extinct"]
    assert len(calls) == 1
    field_data(cold, ref, True)
    calls.clear()
    warm = p.set_parameters(fmg=True).solve()
    assert len(calls) == 1
    assert warm.convergence["converged"] and not warm.convergence["extinct"]
    assert abs(warm.stats["gas_energy_error"]) <= p.model.parameters.tolerance
    assert warm.stats["bias_field_exact"] == warm.stats["rf_exact_at_exit"] == warm.stats["energy_exact_at_exit"] == 1
    errors = field_data(warm, ref, False)["relative_l2"]
    assert max(errors.values()) < .005, errors
    if template != "swp_50ohm":
        if template == "swp_2ghz":
            assert 4000 <= len(warm.mesh.points) <= 8000
        assert warm.metadata["fmg_levels"][0]["converged"]
        steps = warm.metadata["sheath_domain"]["history"]
        assert steps[0]["inner_tolerance"] > steps[-1]["inner_tolerance"] == p.model.parameters.tolerance
        assert steps[-1]["residual"] <= p.model.parameters.sheath_tolerance
        assert warm.stats["rf_profile_transferred"] == 1
    else:
        assert "fmg_levels" not in warm.metadata
        assert warm.convergence == cold.convergence


def test_no_fmg_for_explicit_seeds_or_small_mesh(monkeypatch):
    from extraordinaryfem import sheath_domain
    p = Project.from_template("swp_915_ring")
    assert not coarse_sizes(p.model)
    p.set_parameters(size=.0011)
    assert len(coarse_sizes(p.model)) == 2
    class Stop(Exception):
        pass
    def stage(*args):
        assert not args[6]["transfer"]
        raise Stop
    monkeypatch.setattr(sheath_domain, "_level", stage)
    for kw in (dict(initial={}), dict(resume=True)):
        with pytest.raises(Stop):
            sheath_domain.solve(p, **kw)


@pytest.mark.slow
def test_rate_tables_are_deterministic():
    results = []
    for threads, seed in ((1, 5), (6, 19)):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONHASHSEED=str(seed),
                   OPENBLAS_NUM_THREADS="1")
        results.append(json.loads(subprocess.check_output(
            [sys.executable, "-m", "tests.support.rates", "rates"], cwd=ROOT, env=env)))
    assert results[0]["hashes"] == results[1]["hashes"]
    assert all(r["max_relative"] < 1e-12 for r in results)
