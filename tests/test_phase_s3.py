"""Phase S3 verification tests:
1. Pure Ar forward Landau convergence under adaptive rate_cache + coulomb=ee_ei.
2. Universal non-blocking two-layer trust_summary across EM and discharge modes.
3. Project.with_lxcat() local BOLSIG+/LXCat import helper.
4. Project.solve(auto_continue=True) automatic continuation metadata & convergence.
"""
from __future__ import annotations

import os
from pathlib import Path

from extraordinaryfem import Project

REPO = Path(__file__).resolve().parent.parent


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
    t = r.trust
    assert t["numerical_health"]["converged"] is True
    assert t["provenance"]["data_source"] == "verified_literature"
    assert t["provenance"]["validation_tier"] == "L0"


def test_two_layer_trust_summary_em_and_summary_dict():
    p = Project.from_template("cavity")
    r = p.solve()
    s = r.summary()
    assert "trust_summary" in s
    t = s["trust_summary"]
    assert set(t.keys()) == {"numerical_health", "provenance"}
    assert set(t["numerical_health"].keys()) == {
        "converged",
        "conservation_ok",
        "mesh_checked",
        "branch_status",
    }
    assert set(t["provenance"].keys()) == {"data_source", "validation_tier", "advisories"}
    assert t["numerical_health"]["converged"] is True
    assert t["provenance"]["validation_tier"] == "L1"


def test_project_with_lxcat_local_import(tmp_path, monkeypatch):
    monkeypatch.setenv("EFEM_HOME", str(tmp_path / "efem_home"))
    ar_file = REPO / "benchmarks" / "comsol_pack" / "inputs" / "iaa2023_Ar_bolsig.txt"
    assert ar_file.is_file()
    p = Project.from_template("kang_2011").set_parameters(**{"gas.N2": 0.0})
    p.with_lxcat(ar_file, source="Local LXCat Test", license_name="CC BY 4.0", version="test-1")
    assert len(p.model.chemistry) == 64
    r = p.solve()
    assert r.convergence["converged"] is True
    assert r.trust["provenance"]["data_source"] == "user_supplied"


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
