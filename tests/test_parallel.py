"""Controlled process-level tests for the coupled OpenMP path."""
import pytest

from tests.support.phase1 import measure, same_solution

pytestmark = pytest.mark.perf


def test_mixed_fields_and_parallel_reproducibility(tmp_path):
    reference = tmp_path / "fp64.npz"
    # A fresh FP64 Krylov solve is the reference for the physics gate.
    fp64 = measure("B0", 1, "krylov", reference)
    serial = measure("B0", 1, "mixed", reference, reference=fp64)
    parallel = measure("B0", 6, "default", reference=fp64)
    assert all(s["gate"]["passed"] for s in (fp64, serial, parallel))
    assert set(fp64["factor_precision"]) == {64}
    assert parallel["charge_solver"] == "mixed"
    assert set(serial["factor_precision"]) == set(parallel["factor_precision"]) == {32}
    assert serial["metrics"]["charge_double_fallbacks"] == 0
    assert serial["metrics"]["charge_refined"] == serial["metrics"]["newton_steps"]
    assert max(serial["relative_l2"].values()) < .001
    assert same_solution(serial, parallel)
    assert serial["metrics"]["neutral_workers"] == serial["metrics"]["bias_workers_max"] == 1
    metrics = parallel["metrics"]
    # Both pools now use all six requested threads on this mesh. Verify
    # the requested team is actually exercised, as well as the byte limit.
    assert metrics["neutral_workers"] == metrics["bias_workers_max"] == parallel["omp"] == 6
    assert metrics["parallel_workspace_estimate"] <= 64 * 2**20
    assert metrics["bias_field_reuse"] > 0


def test_frontal_allocation_order(monkeypatch):
    """Exercise the large-mesh factor path on a small fixed number of steps."""
    import numpy as np
    from extraordinaryfem import Project

    monkeypatch.setenv("EFEM_FACTOR", "front")
    project = Project.from_template("swp_915_ring").set_parameters(
        size=.005, sheath_domain="fixed", max_iterations=10)
    buffers = []
    reference = None
    for i in range(8):
        # Retain unequal allocations across solves to perturb heap placement.
        buffers.append(np.empty(4096+i))
        result = project.solve()
        if reference is None:
            reference = result.nodes["Te"].copy()
        np.testing.assert_array_equal(result.nodes["Te"], reference)
