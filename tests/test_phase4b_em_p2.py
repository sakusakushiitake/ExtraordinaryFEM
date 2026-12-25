"""Phase 4B-1 pytest suite for standalone C++20 axisymmetric TE/A_phi P1 vs P2 prototype."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation import phase4b_em_p2 as runner  # noqa: E402


@pytest.fixture(scope="module")
def compiled_driver(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("phase4b_em_p2_build")
    exe, comp_info = runner.compile_driver(build_dir)
    return exe, comp_info, build_dir


@pytest.fixture(scope="module")
def live_results(compiled_driver):
    exe, _comp_info, build_dir = compiled_driver
    # Fast live run with ref_subdiv=8 (~2 s) covering all 4 benchmark cases
    return runner.run_json_cmd(exe, ["--ref-subdiv", "8"], build_dir)


@pytest.fixture(scope="module")
def saved_results():
    path = ROOT / "validation" / "phase4b_em_p2_results.json"
    assert path.is_file(), "validation/phase4b_em_p2_results.json must exist"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.slow
def test_compilation_zero_warnings(compiled_driver):
    exe, comp_info, _build_dir = compiled_driver
    assert exe.is_file()
    assert comp_info["exit_code"] == 0
    assert comp_info["warning_count"] == 0, f"Unexpected compiler warnings:\n{comp_info['stderr']}"


@pytest.mark.slow
def test_case1_cavity_te011_convergence_and_axis_regularity(live_results):
    c1 = live_results["case1_cavity_te011"]
    p1 = c1["p1"]
    p2 = c1["p2"]

    p1_l2 = runner.convergence_orders(p1, "L2_E_rel")
    p2_l2 = runner.convergence_orders(p2, "L2_E_rel")
    p1_eb = runner.convergence_orders(p1, "energy_B_rel")
    p2_eb = runner.convergence_orders(p2, "energy_B_rel")
    p1_fr = runner.convergence_orders(p1, "freq_rel_err")
    p2_fr = runner.convergence_orders(p2, "freq_rel_err")

    # P1: O(h^2) L2, O(h) energy, O(h^2) resonance
    assert p1_l2[-1] > 1.9
    assert p1_eb[-1] > 0.95
    assert p1_fr[-1] > 1.9

    # P2: O(h^3) L2 (>2.7), O(h^2) energy (>1.85), O(h^4) resonance (>3.5)
    assert p2_l2[-1] > 2.7
    assert p2_eb[-1] > 1.85
    assert p2_fr[-1] > 3.5

    # Exact power balance and axis regularity (A_phi = 0 on r = 0, smooth A_phi/r near axis)
    for row in p1 + p2:
        assert row["power_balance_rel_err"] < 1.0e-11
        assert row["max_axis_A"] == 0.0
    assert p2[-1]["axis_slope_rel_err"] < 1.0e-4


@pytest.mark.slow
def test_case2_layered_dielectric_interface(live_results):
    c2 = live_results["case2_layered_dielectric"]
    assert c2["dZ_continuity_check"] < 1.0e-12
    p1 = c2["p1"]
    p2 = c2["p2"]

    p1_l2 = runner.convergence_orders(p1, "L2_E_rel")
    p2_l2 = runner.convergence_orders(p2, "L2_E_rel")
    p2_fr = runner.convergence_orders(p2, "freq_rel_err")
    p2_if = runner.convergence_orders(p2, "interface_E_rel_err")

    assert p1_l2[-1] > 1.9
    assert p2_l2[-1] > 2.7
    assert p2_fr[-1] > 3.5
    assert p2_if[-1] > 2.7
    assert p2[-1]["interface_E_rel_err"] < 1.0e-5


@pytest.mark.slow
def test_case3_lossy_wall_power_balance_and_convergence(live_results):
    c3 = live_results["case3_lossy_wall"]
    for sub in ("sidewall_ss_13p56mhz", "sidewall_ss_2ghz", "all_walls_al_13p56mhz"):
        sc = c3[sub]
        for ord_key in ("p1", "p2"):
            for row in sc[ord_key]:
                assert row["power_balance_rel_err"] < 1.0e-11, f"{sub}/{ord_key}: {row['power_balance_rel_err']}"
                assert row["P_wall_W"] > 0.0
        p2_pw_ord = runner.convergence_orders(sc["p2"], "P_wall_rel_err")
        assert p2_pw_ord[-1] > 3.5, f"{sub} P2 P_wall order too low: {p2_pw_ord}"
        if "L2_E_rel" in sc["p2"][0]:
            p2_l2_ord = runner.convergence_orders(sc["p2"], "L2_E_rel")
            assert p2_l2_ord[-1] > 2.7


def test_case4_icp_equal_accuracy_p2_advantage_and_core_crosscheck(saved_results):
    hashes = saved_results["environment"]["sources_sha256"]
    header = runner.HDR_SRC.read_bytes().replace(b"\r\n", b"\n")
    driver = runner.CPP_SRC.read_bytes().replace(b"\r\n", b"\n")
    header_key = "validation/em_p2.hpp"
    if header_key not in hashes:
        # The archived run predates the move. Reproduce only its two path spellings.
        header_key = "core/em_p2.hpp"
        driver = driver.replace(b"-I. ", b"-Icore ", 1).replace(
            b'#include "validation/em_p2.hpp"', b'#include "em_p2.hpp"', 1
        )
    assert hashes[header_key] == hashlib.sha256(header).hexdigest()
    assert hashes["tests/phase4b_em_p2.cpp"] == hashlib.sha256(driver).hexdigest()
    assert saved_results["environment"]["compilation"]["warning_count"] == 0

    c4 = saved_results["case4_icp_frozen_plasma"]
    assert c4["ref_power_balance_rel_err"] < 1.0e-12
    assert c4["lossy_wall_check_balance_err"] < 1.0e-12
    assert c4["lossy_wall_check_P_wall_W"] > 0.0

    for ord_key in ("p1", "p2"):
        for row in c4[ord_key]:
            assert row["power_balance_rel_err"] < 1.0e-11
            assert row["linear_rel_residual"] < 1.0e-11
            assert row["peak_rss_mb"] > 0.0

    # P2 convergence orders in Case 4
    assert c4["orders"]["p2"]["L2_E_plasma_rel"][-1] > 2.7
    assert c4["orders"]["p2"]["L2_Q_plasma_rel"][-1] > 2.7
    assert c4["orders"]["p2"]["dP_abs_rel"][-1] > 3.5

    # Equal-accuracy advantage: P2 requires strictly fewer DOFs, NNZ, and time than P1
    eq1 = c4["equal_accuracy_comparison"]["L2_Q_1pct"]["p2_advantage_ratios_p1_over_p2"]
    eq01 = c4["equal_accuracy_comparison"]["L2_Q_0p1pct"]["p2_advantage_ratios_p1_over_p2"]
    assert eq1["dofs"] > 2.5
    assert eq1["nnz"] > 1.8
    assert eq1["total_ms"] > 2.0
    assert eq01["dofs"] > 5.0
    assert eq01["nnz"] > 3.5
    assert eq01["total_ms"] > 5.0

    # Direct cross-check against extraordinaryfem._core Wave::te
    cc = c4["core_crosscheck"]
    assert cc["nodal_A_phi_rel_l2"] < 1.0e-6
    assert cc["P_in_rel_diff"] < 1.0e-7
    assert cc["P_abs_rel_diff"] < 1.0e-7

    # Honest coupled PECVD Amdahl assessment present and bounded
    assess = c4["coupled_pecvd_assessment"]
    lo, hi = assess["amdahl_max_end_to_end_speedup_range"]
    assert 1.0 < lo < hi < 1.15
    assert math.isfinite(assess["standalone_em_p2_speedup_at_0p1pct_L2Q"])
