"""Exercise the opt-in Schur solver and its verified mixed recovery path."""
import pytest

from tests.support.schur import child, compare, same_solution

pytestmark = pytest.mark.slow


def test_schur_true_residual_and_fallback(tmp_path):
    fields = tmp_path / "amd.npz"
    ref = child("B0", "amd", 6, fields)
    direct = child("B0", "nd", 6, fields)
    one = child("B0", "schur", 1, fields)
    six = child("B0", "schur", 6, fields)
    assert same_solution(one, six)
    for run in (one, six):
        assert run["charge_solver"] == "schur_amg"
        assert compare(run, ref)["passed"]
        assert compare(run, direct)["passed"]
        assert max(run["relative_l2"].values()) < .005
        m = run["metrics"]
        assert m["schur_setups"] > 0 and m["schur_iterations"] > 0
        assert m["schur_amg_bytes"] > 0 and m["schur_grid_complexity"] >= 1
        assert m["schur_true_max"] <= 1
        assert m["charge_refined"] == m["newton_steps"]
        assert m["schur_accepted"] + m["schur_fallbacks"] > 0
        if m["schur_fallbacks"]:
            assert m["charge_factorizations"] > 0
        for stage in run["stages"]:
            trace = stage["traces"]
            if stage["schur_attempts"]:
                assert trace["schur_check_step"]
                assert len(trace["schur_current"]) == len(trace["schur_ions"]) == len(trace["schur_gauss"])
